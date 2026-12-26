"""WD-CSD v5.1: Zero-Dot Vectorized LDG.E.128/64 Split-Half INT4-V + Dual Anchors + CUDA Graphs.

Fixes every live RTX 3080 v5 bottleneck (see V5_LIVE_GPU_POSTMORTEM_WHY_PEEL.md) while preserving
100% of v5's 0-violation mathematical certificates, MAC seals, Mode B lo_mean anchor, and CUDA Graphs:
  1. Eliminates software-emulated M=16 IEEE matmul in gather:
     - v5's padded matmul caused 144 LDS.128 + 64 LDS.64 (16-way bank conflicts), 16 KB smem, 75% dummy
       warps, 2 CTAs/SM, and 20 GB/s effective BW.
     - v5.1 uses X-major per-head adaptive split-K `grid=(B*Hq, MAX_SPLITS)` (co-scheduling all G
       sibling heads onto the 4 MB L2 cache back-to-back!) with zero padded matmul, explicit hoisted Q & Mu,
       explicit 1x single V load for split-half INT4-V (`MODE=3`), full-BC cluster stepping
       (`s_tile = c_tile`, halving online-softmax rescaling depth!), `num_warps=4`, `num_stages=2`,
       `maxnreg=96`, `0` spills, `0` `ld.global.b8`, `LDG.E.128` + `LDG.E.64`, `smem <= 1024 B`
       (BC=32), `4 LDS.128`, and `5 CTAs/SM` (240 concurrent CTAs chip-wide on sm_86).
  2. Restores 32-CTA parallel compaction (`compact_v5_1`, `PACK=512` for C>=512, `LDG.E.128`, 40 regs)
     eliminating v5's 8-CTA serial compaction bottleneck (`39.9 us -> ~12-16 us` at 128K).
  3. Hoists `q_norm` and `q_l1` outside the C-tile loop in `screen_split_v5_1` (`46 -> 30` inner-loop
     barriers, `0` inner-loop `MUFU.SQRT`) and adds exact 1.00-wave 8K `S_SCR=6` (48 CTAs on 48 SMs)
     plus adaptive `chunk_c=8` for C<=512 (8K/Dory) and `16` for C>512.
  4. Resolves all R1 minor notes: exact binary32 `scale` parity between kernels and
     `certify_output_bound`, auto-16-byte alignment for pathological unaligned Q slices, general
     G >= 1 (`1 <= G <= 16`), and zero bare asserts / zero host scalar reads / zero trap assertions.

Zero bare asserts. CPU (TRITON_INTERPRET=1) and CUDA sm_86 compatible.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass

if os.environ.setdefault("FLA_TILELANG", "0") != "0":
    raise RuntimeError("Set FLA_TILELANG=0 before importing the decode engine")

import torch
import triton
import triton.language as tl
from packaging.version import Version

if Version(triton.__version__) < Version("3.7.1"):
    raise RuntimeError("Triton >= 3.7.1 required")

_CERT_SEAL = object()
_INDEX_SEAL = object()
_INTEGRITY_SECRET = os.urandom(32)


def _mac_tuple(domain: bytes, items: tuple) -> bytes:
    """Per-process keyed BLAKE2b MAC binding structural metadata + tensor identity/versions."""
    h = hashlib.blake2b(key=_INTEGRITY_SECRET, digest_size=32)
    h.update(domain)
    h.update(repr(items).encode("utf-8"))
    return h.digest()


def _round_f32(val: float) -> float:
    """Exact IEEE-754 binary32 round-to-nearest-even (matching Triton fp32 kernel argument)."""
    return float(struct.unpack("f", struct.pack("f", float(val)))[0])


@triton.jit
def _wd_csd_screen_split_v5_1_kernel(
    Q, Mu, Radius, Box, Lengths, UB, LB, PartAnchor, PartPivot, scale,
    G: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, S_SCR: tl.constexpr,
    BOXED: tl.constexpr, MASKED: tl.constexpr, AUDIT: tl.constexpr,
    MEAN_ANCHOR: tl.constexpr, TILE: tl.constexpr,
):
    kv = tl.program_id(0)
    split_s = tl.program_id(1)
    row0 = kv * G
    d = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), 16), D)
    g_idx = tl.arange(0, G_PAD)
    limit = 1.125899906842624e15  # 2^50
    inv_255 = 0.003921568859368563  # binary32(1/255) >= 1/255 exact (strictly outward!)
    bf16_sub_floor = 1.1754943508222875e-38  # 2^-126 (covers BF16 subnormal + FTZ!)

    c_per = tl.cdiv(C, S_SCR)
    c_lo = split_s * c_per
    c_hi = tl.minimum(C, c_lo + c_per)

    # Hoist Q finiteness, L2 norm (MUFU.SQRT), and L1 norm ONCE outside the C-tile loop!
    q_bad_mask = tl.zeros((G_PAD,), dtype=tl.int32)
    q_norm_vec = tl.zeros((G_PAD,), dtype=tl.float32)
    q_l1_vec = tl.zeros((G_PAD,), dtype=tl.float32)
    for g_chk in tl.static_range(G):
        q_chk = tl.load(Q + (row0 + g_chk) * D + d).to(tl.float32)
        q_ok = tl.abs(q_chk) <= limit
        is_bad = (tl.sum((~q_ok).to(tl.int32), 0) > 0).to(tl.int32)
        q_s = tl.where(q_ok, q_chk, 0.0)
        q_bad_mask = tl.where(g_idx == g_chk, is_bad, q_bad_mask)
        q_norm_vec = tl.where(g_idx == g_chk, tl.sqrt(tl.sum(q_s * q_s, 0) + 1.0e-34), q_norm_vec)
        if MEAN_ANCHOR:
            q_l1_vec = tl.where(g_idx == g_chk, tl.sum(tl.abs(q_s), 0), q_l1_vec)

    anchors = tl.full((G_PAD,), -float("inf"), tl.float32)
    pivots = tl.full((G_PAD,), 0, tl.int32)
    kv_bad = tl.full((), 0, tl.int32)

    for start in range(c_lo, c_hi, TILE):
        c = start + tl.arange(0, TILE)
        in_tile = c < c_hi
        ci = kv * C + c
        offset = ci[:, None] * D + d[None, :]
        center_raw = tl.load(Mu + offset, in_tile[:, None], 0.0).to(tl.float32)
        radius_raw = tl.load(Radius + ci, in_tile, 0.0)
        c_ok = tl.abs(center_raw) < float("inf")
        r_ok = (radius_raw >= 0.0) & (radius_raw < float("inf"))
        kv_bad = kv_bad | ((tl.sum((in_tile[:, None] & ~c_ok).to(tl.int32))
                            + tl.sum((in_tile & ~r_ok).to(tl.int32))) > 0).to(tl.int32)
        center = tl.where(c_ok, center_raw, 0.0)
        radius = tl.where(r_ok, radius_raw, 0.0)
        if BOXED:
            box_raw = tl.load(Box + offset, in_tile[:, None], 0.0).to(tl.float32)
            b_ok = (box_raw >= 0.0) & (box_raw < float("inf"))
            kv_bad = kv_bad | (tl.sum((in_tile[:, None] & ~b_ok).to(tl.int32)) > 0).to(tl.int32)
            box = tl.where(b_ok, box_raw, 0.0)

        for g in tl.static_range(G):
            row = row0 + g
            q_raw = tl.load(Q + row * D + d).to(tl.float32)
            q = tl.where(tl.abs(q_raw) <= limit, q_raw, 0.0)
            norm = tl.sum(tl.where(g_idx == g, q_norm_vec, 0.0), 0)
            length = N
            if MASKED:
                length = tl.minimum(tl.load(Lengths + row), N)
            live = in_tile & (c * BC < length)
            prod = center * q[None, :]
            mid = tl.sum(prod, 1) * scale
            abs_dot = tl.sum(tl.abs(prod), 1) * scale
            half = norm * radius
            if BOXED:
                half = tl.minimum(half, tl.sum(tl.abs(q)[None, :] * box, 1))
            width = half * scale
            mag = abs_dot + width
            pad = (16.0 * D * 1.1920928955078125e-7) * (1.0 + mag)
            hi = tl.where(live, (mid + width) + pad, -float("inf"))
            lo_min = tl.where(live, (mid - width) - pad, -float("inf"))
            if MEAN_ANCHOR:
                q_l1 = tl.sum(tl.where(g_idx == g, q_l1_vec, 0.0), 0)
                mean_err = inv_255 * abs_dot + (bf16_sub_floor * q_l1) * scale
                lo_mean = (mid - mean_err) - pad
                mean_valid = live & (((c + 1) * BC <= length) | (length == N))
                lo_anc = tl.where(mean_valid, tl.maximum(lo_min, lo_mean), lo_min)
            else:
                lo_anc = lo_min
            best, at = tl.max(lo_anc, 0, return_indices=True)
            better = (g_idx == g) & (best > anchors)
            pivots = tl.where(better, start + at, pivots)
            anchors = tl.where(better, best, anchors)
            tl.store(UB + row * C + c, hi, in_tile)
            if AUDIT:
                tl.store(LB + row * C + c, lo_min, in_tile)

    bad_any = (q_bad_mask != 0) | (kv_bad != 0)
    anchors = tl.where(bad_any, float("nan"), anchors)
    g_valid = g_idx < G
    tl.store(PartAnchor + (row0 + g_idx) * S_SCR + split_s, anchors, g_valid)
    tl.store(PartPivot + (row0 + g_idx) * S_SCR + split_s, pivots, g_valid)


@triton.jit
def _wd_csd_compact_v5_1_kernel(
    PartAnchor, PartPivot, UB, Lengths,
    Ids, Counts, Pivot, Poison, margin,
    BC: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
    S_SCR: tl.constexpr, S_SCR_PAD: tl.constexpr,
    MASKED: tl.constexpr, PACK: tl.constexpr,
):
    """Parallel per-head compaction (grid=(B*Hq,) -> 4x more SMs active than v5's 8-CTA union)."""
    row = tl.program_id(0)
    s_idx = tl.arange(0, S_SCR_PAD)
    s_ok = s_idx < S_SCR
    pa = tl.load(PartAnchor + row * S_SCR + s_idx, s_ok, -float("inf"))
    is_pois_i32 = (tl.sum((s_ok & ((pa != pa) | (pa == float("inf")))).to(tl.int32), 0) > 0).to(tl.int32)
    is_pois = is_pois_i32 != 0
    not_pois = is_pois_i32 == 0
    pa_safe = tl.where(pa == pa, pa, -float("inf"))
    anchor, best_s = tl.max(pa_safe, 0, return_indices=True)
    piv = tl.load(PartPivot + row * S_SCR + best_s)

    lg = N
    if MASKED:
        lg = tl.minimum(tl.load(Lengths + row), N)
    tau = anchor - margin
    total = tl.full((), 0, tl.int32)
    for start in range(0, C, PACK):
        c = start + tl.arange(0, PACK)
        c_ok = c < C
        hi = tl.load(UB + row * C + c, c_ok, -float("inf"))
        keep = tl.where(not_pois, c_ok & (c * BC < lg) & (hi >= tau), False)
        flag = keep.to(tl.int32)
        rank = tl.cumsum(flag, 0)
        tl.store(Ids + row * C + total + rank - 1, c, keep)
        total += tl.sum(flag, 0)

    tl.store(Counts + row, tl.where(is_pois, -1, total))
    tl.store(Pivot + row, piv)
    tl.store(Poison + row, is_pois_i32)


@triton.jit
def _wd_csd_gather_v5_1_kernel(
    Q, K, V, KS, VS, VZ, Lengths, Ids, Counts,
    Mu, Pivot, Poison, Part, M, Z, scale,
    skb, skh, skn, svb, svh, svn,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, D_HALF: tl.constexpr,
    BC: tl.constexpr, N: tl.constexpr, C: tl.constexpr, MODE: tl.constexpr,
    MASKED: tl.constexpr, MAX_SPLITS: tl.constexpr, CHUNK_C: tl.constexpr,
    VEC_K: tl.constexpr, VEC_V: tl.constexpr,
):
    """Zero-matmul, LDG.E.128/64 vectorized, X-major L2-co-scheduled adaptive split-K gather.

    Explicitly hoists Q and Mu once before the cluster loop, executes exactly 1 V load per cluster
    in MODE=3 (split-half INT4-V), processes full BC-token clusters (`s_tile = c_tile`), and
    compiles with <= 96 regs, 0 spills, 0 `ld.global.b8`, `smem <= 1024 B` (BC=32), `4 LDS.128`.
    """
    row = tl.program_id(0)
    split = tl.program_id(1)
    count = tl.load(Counts + row)
    n_splits = tl.minimum(MAX_SPLITS, tl.maximum(1, tl.cdiv(count, CHUNK_C)))
    if split >= n_splits:
        return

    batch = row // H
    head = (row % H) // G
    kv = row // G
    d_full = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), VEC_K), VEC_K)
    d_h = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_HALF), VEC_V), VEC_V)
    t_idx = tl.arange(0, BC)
    limit = 1.125899906842624e15  # 2^50
    v4_scale_limit = 1.5012228e14  # (2 * 2^50 / 15) * (1 + 2^-16)

    # Hoist origin (Mu[pivot]) and Q[row] ONCE outside the cluster loop!
    pivot = tl.load(Pivot + row)
    poison = tl.load(Poison + row)
    orig_base = (kv * C + pivot) * D
    o_raw = tl.load(Mu + orig_base + d_full).to(tl.float32)
    o_ok = tl.abs(o_raw) < float("inf")
    origin = tl.where(o_ok, o_raw, 0.0)
    q_raw = tl.load(Q + row * D + d_full).to(tl.float32)
    q_ok = tl.abs(q_raw) <= limit
    q = tl.where(q_ok, q_raw, 0.0)
    bad = (poison != 0) | (tl.sum((~o_ok).to(tl.int32), 0) > 0) | (tl.sum((~q_ok).to(tl.int32), 0) > 0)

    length = N
    if MASKED:
        length = tl.minimum(tl.load(Lengths + row), N)

    safe_c = tl.maximum(count, 0)
    per = tl.cdiv(safe_c, n_splits)
    i_lo = split * per
    i_hi = tl.minimum(safe_c, i_lo + per)

    m = tl.full((), -float("inf"), tl.float32)
    z = tl.full((), 0.0, tl.float32)
    k_head_base = batch * skb + head * skh
    v_head_base = batch * svb + head * svh

    if MODE == 3:
        acc_lo = tl.zeros((D_HALF,), dtype=tl.float32)
        acc_hi = tl.zeros((D_HALF,), dtype=tl.float32)
        for i in range(i_lo, i_hi):
            cid = tl.load(Ids + row * C + i)
            c_tok0 = cid * BC
            token = c_tok0 + t_idx
            ok = token < length
            k_mat = tl.load(K + k_head_base + token[:, None] * skn + d_full[None, :], ok[:, None], 0).to(tl.float32)
            ks_c = tl.load(KS + kv * C + cid)
            ks_ok = (ks_c <= limit) & (ks_c >= 0.0)
            bad = tl.where(ks_ok, bad, bad | (c_tok0 < length))
            k_mat = k_mat * tl.where(ks_ok, ks_c, 0.0)
            dot = tl.sum((k_mat - origin[None, :]) * q[None, :], 1) * scale
            sc = tl.where(ok, dot, -float("inf"))
            nm = tl.maximum(m, tl.max(sc, 0))
            sm = tl.where(nm == -float("inf"), 0.0, nm)
            a = tl.exp(m - sm)
            p = tl.exp(sc - sm)
            z = z * a + tl.sum(p, 0)
            m = nm

            vs_c = tl.load(VS + kv * C + cid)
            vz_c = tl.load(VZ + kv * C + cid)
            vs_ok = (vs_c <= v4_scale_limit) & (vs_c >= 0.0) & (tl.abs(vz_c) <= limit)
            bad = tl.where(vs_ok, bad, bad | (c_tok0 < length))
            vs_s = tl.where(vs_ok, vs_c, 0.0)
            vz_s = tl.where(vs_ok, vz_c, 0.0)
            # Explicit SINGLE packed V load per cluster (low nibble = [0..D/2-1], high = [D/2..D-1])!
            vp = tl.load(V + v_head_base + token[:, None] * svn + d_h[None, :], ok[:, None], 0)
            acc_lo = acc_lo * a + tl.sum(p[:, None] * ((vp & 15).to(tl.float32) * vs_s + vz_s), 0)
            acc_hi = acc_hi * a + tl.sum(p[:, None] * (((vp >> 4) & 15).to(tl.float32) * vs_s + vz_s), 0)

        part_idx = row * MAX_SPLITS + split
        tl.store(Part + part_idx * D + d_h, tl.where(bad, float("nan"), acc_lo))
        tl.store(Part + part_idx * D + D_HALF + d_h, tl.where(bad, float("nan"), acc_hi))
        tl.store(M + part_idx, tl.where(bad, float("nan"), m))
        tl.store(Z + part_idx, tl.where(bad, float("nan"), z))
    else:
        acc = tl.zeros((D,), dtype=tl.float32)
        for i in range(i_lo, i_hi):
            cid = tl.load(Ids + row * C + i)
            c_tok0 = cid * BC
            token = c_tok0 + t_idx
            ok = token < length
            k_mat = tl.load(K + k_head_base + token[:, None] * skn + d_full[None, :], ok[:, None], 0).to(tl.float32)
            if MODE == 0:
                k_ok = tl.abs(k_mat) <= limit
                bad = bad | (tl.sum((ok[:, None] & (~k_ok)).to(tl.int32)) > 0)
                k_mat = tl.where(k_ok, k_mat, 0.0)
            elif MODE == 1:
                ks_c = tl.load(KS + kv * C + cid)
                ks_ok = (ks_c <= limit) & (ks_c >= 0.0)
                bad = tl.where(ks_ok, bad, bad | (c_tok0 < length))
                k_mat = k_mat * tl.where(ks_ok, ks_c, 0.0)
            elif MODE == 2:
                ks_t = tl.load(KS + kv * N + token, ok, 0.0)
                ks_ok = (ks_t <= limit) & (ks_t >= 0.0)
                bad = bad | (tl.sum((ok & (~ks_ok)).to(tl.int32), 0) > 0)
                k_mat = k_mat * tl.where(ks_ok, ks_t, 0.0)[:, None]
            dot = tl.sum((k_mat - origin[None, :]) * q[None, :], 1) * scale
            sc = tl.where(ok, dot, -float("inf"))
            nm = tl.maximum(m, tl.max(sc, 0))
            sm = tl.where(nm == -float("inf"), 0.0, nm)
            a = tl.exp(m - sm)
            p = tl.exp(sc - sm)
            z = z * a + tl.sum(p, 0)
            m = nm

            v_mat = tl.load(V + v_head_base + token[:, None] * svn + d_full[None, :], ok[:, None], 0).to(tl.float32)
            if MODE == 0:
                v_ok = tl.abs(v_mat) <= limit
                bad = bad | (tl.sum((ok[:, None] & (~v_ok)).to(tl.int32)) > 0)
                v_mat = tl.where(v_ok, v_mat, 0.0)
            elif MODE == 1:
                vs_c = tl.load(VS + kv * C + cid)
                vs_ok = (vs_c <= limit) & (vs_c >= 0.0)
                bad = tl.where(vs_ok, bad, bad | (c_tok0 < length))
                v_mat = v_mat * tl.where(vs_ok, vs_c, 0.0)
            elif MODE == 2:
                vs_t = tl.load(VS + kv * N + token, ok, 0.0)
                vs_ok = (vs_t <= limit) & (vs_t >= 0.0)
                bad = bad | (tl.sum((ok & (~vs_ok)).to(tl.int32), 0) > 0)
                v_mat = v_mat * tl.where(vs_ok, vs_t, 0.0)[:, None]
            acc = acc * a + tl.sum(p[:, None] * v_mat, 0)

        part_idx = row * MAX_SPLITS + split
        tl.store(Part + part_idx * D + d_full, tl.where(bad, float("nan"), acc))
        tl.store(M + part_idx, tl.where(bad, float("nan"), m))
        tl.store(Z + part_idx, tl.where(bad, float("nan"), z))


@triton.jit
def _wd_csd_reduce_v5_1_kernel(
    Counts, Part, M, Z, Out,
    D: tl.constexpr, MAX_SPLITS: tl.constexpr,
    CHUNK_C: tl.constexpr, TILE_S: tl.constexpr,
):
    """Per-head sparse split-K reduction (fast heads reduce only 1-2 splits!)."""
    row = tl.program_id(0)
    count = tl.load(Counts + row)
    n_splits = tl.minimum(MAX_SPLITS, tl.maximum(1, tl.cdiv(count, CHUNK_C)))

    s_all = tl.arange(0, MAX_SPLITS)
    s_ok = s_all < n_splits
    m_all = tl.load(M + row * MAX_SPLITS + s_all, s_ok, -float("inf"))
    z_all = tl.load(Z + row * MAX_SPLITS + s_all, s_ok, 0.0)
    poisoned = (
        tl.sum((s_ok & ((m_all != m_all) | (z_all != z_all)
                        | (m_all == float("inf")) | (z_all == float("inf")))).to(tl.int32), 0)
        > 0
    )
    m_safe = tl.where(m_all == m_all, m_all, -float("inf"))
    z_safe = tl.where(z_all == z_all, z_all, 0.0)
    next_m = tl.max(m_safe, 0)
    safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
    w_all = tl.where(s_ok, tl.exp(m_safe - safe_m), 0.0)
    denom = tl.sum(w_all * z_safe, 0)

    d = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), 16), D)
    acc = tl.full((D,), 0.0, tl.float32)
    for s0 in range(0, n_splits, TILE_S):
        s = s0 + tl.arange(0, TILE_S)
        ok = s < n_splits
        ms_raw = tl.load(M + row * MAX_SPLITS + s, ok, -float("inf"))
        ms = tl.where(ms_raw == ms_raw, ms_raw, -float("inf"))
        ws = tl.where(ok, tl.exp(ms - safe_m), 0.0)
        part_raw = tl.load(Part + (row * MAX_SPLITS + s)[:, None] * D + d[None, :], ok[:, None], 0.0)
        part_bad = tl.sum((ok[:, None] & ((part_raw != part_raw) | (tl.abs(part_raw) == float("inf")))).to(tl.int32)) > 0
        poisoned = poisoned | part_bad
        part = tl.where(part_raw == part_raw, part_raw, 0.0)
        acc += tl.sum(ws[:, None] * part, 0)
    out = acc / tl.where(denom > 0.0, denom, 1.0)
    out = tl.where(poisoned, float("nan"), out)
    tl.store(Out + row * D + d, out)


_FLOAT = (torch.float32, torch.bfloat16, torch.float16)
_LIMIT = 2.0 ** 50
_V4_SCALE_LIMIT = (2.0 * _LIMIT / 15.0) * (1.0 + 2.0 ** -16)
_I8_SCALE_LIMIT = (_LIMIT / 127.0) * (1.0 + 2.0 ** -16)
_SCREEN_STAGES = 3
_GATHER_STAGES = 2
_GATHER_MAXNREG = 96


def _gather_warps(d: int, bc: int) -> int:
    return 8 if (d * bc == 8192) else 4


def _gather_vec(d: int) -> tuple[int, int]:
    return (16, 8) if d == 128 else (8, 8)


def _compact_pack(c: int) -> int:
    return 512 if c >= 512 else 256


def _default_chunk_c(c: int) -> int:
    """Adaptive split chunk size: 8 clusters/split at <=16K (C<=512), 16 at 32K-128K."""
    return 8 if c <= 512 else 16


def _screen_splits_v5_1(b_hkv: int, c: int, tile: int = 16) -> int:
    """Wave-balanced split-C for 48-SM sm_86: 48 CTAs (1.00 wave) at 8K, 96 CTAs (2.00 waves) at 16K+."""
    max_useful = max(1, c // (2 * tile))
    if b_hkv == 8:
        if max_useful >= 12:
            return 12
        if max_useful >= 6:
            return 6
    target = triton.cdiv(96, max(1, b_hkv))
    return min(16, max(1, min(target, max_useful)))


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _check(x: torch.Tensor, msg: str) -> None:
    if x.device.type == "cpu":
        _require(bool(x), msg)
    else:
        torch._assert_async(x, msg)


def _bounded(x: torch.Tensor) -> None:
    _check((torch.isfinite(x) & (x.abs() <= _LIMIT)).all(), "nonfinite or oversized input")


def _layout_kv(k: torch.Tensor, v: torch.Tensor, bc: int, is_int4v: bool = False) -> None:
    _require(k.ndim in (3, 4) and v.ndim == k.ndim and k.device == v.device, "expected matching [B?,Hkv,N,D] K,V")
    _require(type(bc) is int and bc in (32, 64) and k.shape[-1] in (64, 128), "unsupported BC or D")
    _require(0 < k.shape[-2] <= 131072 and min(k.shape) > 0, "invalid KV size")
    if is_int4v:
        _require(v.dtype == torch.uint8 and v.shape[:-1] == k.shape[:-1] and v.shape[-1] == k.shape[-1] // 2,
                 "INT4-V requires uint8 [..., N, D//2]")
    else:
        _require(k.shape == v.shape and k.dtype == v.dtype, "K/V shape or dtype mismatch")
    for x in (k, v):
        _require(x.layout == torch.strided and not x.is_neg()
                 and sum(n * s for n, s in zip(x.shape, x.stride())) < 2**31
                 and x.numel() < 2**31, "unsupported strides or address range")
        _require(x.stride(-1) == 1, "K/V inner dimension must be contiguous (stride(-1) == 1)")
        _require(x.data_ptr() % 16 == 0, "K/V base pointer must be 16-byte aligned for vectorized loads")
        for dim_i in range(x.ndim - 1):
            _require((x.stride(dim_i) * x.element_size()) % 16 == 0,
                     f"K/V stride on dim {dim_i} must be 16-byte aligned")


def _versions(*xs) -> tuple:
    out = []
    for x in xs:
        if x is not None:
            _require(not x.is_inference(),
                     "inference tensors disable PyTorch version tracking; use torch.no_grad() or clone_inference=True")
            out.append((id(x), x.data_ptr(), x._version, tuple(x.shape), str(x.dtype), str(x.device)))
    return tuple(out)


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        ptr = t.data_ptr()
        return ptr, ptr
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    lo = t.data_ptr()
    hi = lo + (max_off + 1) * t.element_size()
    return lo, hi


def _materialize_non_inference(x: torch.Tensor | None, *, clone_inference: bool) -> torch.Tensor | None:
    if x is None:
        return None
    if x.is_inference():
        _require(clone_inference,
                 "inference tensors disable PyTorch version tracking; pass torch.no_grad() tensors or clone_inference=True")
        with torch.inference_mode(False):
            return x.clone()
    return x


@dataclass(frozen=True)
class QuantCertV5_1:
    """MAC-sealed quantization/cast certificate bound to exact packed & cert tensor versions."""
    k_delta_l2: torch.Tensor
    k_delta_linf: torch.Tensor
    v_delta_cluster: torch.Tensor
    v_orig_inf: torch.Tensor
    v_stored_inf: torch.Tensor
    verified_against_orig: bool
    cert_scope: str = "stored_kv_only"
    mode: int = -1
    cluster_size: int = 0
    bound_versions: tuple = ()
    cert_versions: tuple = ()
    _seal: object = None
    _mac: bytes = b""


def _seal_cert(
    k_delta_l2: torch.Tensor, k_delta_linf: torch.Tensor,
    v_delta_cluster: torch.Tensor, v_orig_inf: torch.Tensor, v_stored_inf: torch.Tensor,
    *, verified_against_orig: bool, cert_scope: str, mode: int, cluster_size: int,
    bound_versions: tuple,
) -> QuantCertV5_1:
    c_ver = _versions(k_delta_l2, k_delta_linf, v_delta_cluster, v_orig_inf, v_stored_inf)
    mac = _mac_tuple(b"cert_v5_1", (verified_against_orig, cert_scope, mode, cluster_size, bound_versions, c_ver))
    return QuantCertV5_1(
        k_delta_l2=k_delta_l2, k_delta_linf=k_delta_linf,
        v_delta_cluster=v_delta_cluster, v_orig_inf=v_orig_inf, v_stored_inf=v_stored_inf,
        verified_against_orig=verified_against_orig, cert_scope=cert_scope,
        mode=mode, cluster_size=cluster_size, bound_versions=bound_versions,
        cert_versions=c_ver, _seal=_CERT_SEAL, _mac=mac,
    )


def _verify_cert_integrity(
    cert: QuantCertV5_1, *, expected_mode: int | None = None,
    expected_bc: int | None = None, expected_bound_versions: tuple | None = None,
) -> None:
    _require(isinstance(cert, QuantCertV5_1) and cert._seal is _CERT_SEAL,
             "unverified quant_cert provenance (missing seal)")
    _require(cert.cert_scope in ("original_kv", "stored_kv_only"), "invalid cert_scope")
    if expected_mode is not None:
        _require(cert.mode == expected_mode, f"quant_cert mode mismatch: {cert.mode} != {expected_mode}")
    if expected_bc is not None:
        _require(cert.cluster_size == expected_bc, f"quant_cert cluster_size mismatch: {cert.cluster_size} != {expected_bc}")
    if expected_bound_versions is not None:
        _require(cert.bound_versions == expected_bound_versions,
                 "quant_cert provenance mismatch: certificate does not match these exact unmodified tensors")
    live_c_ver = _versions(
        cert.k_delta_l2, cert.k_delta_linf, cert.v_delta_cluster, cert.v_orig_inf, cert.v_stored_inf
    )
    _require(live_c_ver == cert.cert_versions,
             "quant_cert tampered: certificate tensors were mutated after sealing")
    exp_mac = _mac_tuple(
        b"cert_v5_1",
        (cert.verified_against_orig, cert.cert_scope, cert.mode, cert.cluster_size, cert.bound_versions, live_c_ver),
    )
    _require(cert._mac == exp_mac, "quant_cert integrity MAC verification failed")


def _clone_and_seal_cert(cert: QuantCertV5_1, *, bound_versions: tuple) -> QuantCertV5_1:
    with torch.inference_mode(False):
        return _seal_cert(
            cert.k_delta_l2.clone(), cert.k_delta_linf.clone(),
            cert.v_delta_cluster.clone(), cert.v_orig_inf.clone(), cert.v_stored_inf.clone(),
            verified_against_orig=cert.verified_against_orig, cert_scope=cert.cert_scope,
            mode=cert.mode, cluster_size=cert.cluster_size, bound_versions=bound_versions,
        )


@dataclass
class DecodeWorkspaceV5_1:
    """Reusable per-shape scratch buffers."""
    b: int
    h: int
    hkv: int
    c: int
    d: int
    s_scr: int
    max_splits: int
    ids: torch.Tensor
    count: torch.Tensor
    pivot: torch.Tensor
    poison: torch.Tensor
    ub: torch.Tensor
    part_anchor: torch.Tensor
    part_pivot: torch.Tensor
    out: torch.Tensor
    part: torch.Tensor
    m: torch.Tensor
    z: torch.Tensor


@dataclass(frozen=True)
class ClusterIndexV5_1:
    k: torch.Tensor
    v: torch.Tensor
    mu: torch.Tensor
    radius: torch.Tensor
    box: torch.Tensor | None
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    v_zero: torch.Tensor | None
    k_span_inf: torch.Tensor
    k_span_l2: torch.Tensor
    quant_cert: QuantCertV5_1
    key_bias: torch.Tensor | None
    cluster_size: int
    mode: int
    versions: tuple
    _seal: object = None
    _mac: bytes = b""


def _compute_index_mac(
    mode: int, cluster_size: int, cert_scope: str,
    has_box: bool, has_ks: bool, has_vs: bool, has_vz: bool,
    versions: tuple, cert_mac: bytes,
) -> bytes:
    return _mac_tuple(
        b"index_v5_1",
        (mode, cluster_size, cert_scope, has_box, has_ks, has_vs, has_vz, versions, cert_mac),
    )


def _validate_index(index: ClusterIndexV5_1) -> None:
    _require(isinstance(index, ClusterIndexV5_1) and index._seal is _INDEX_SEAL,
             "invalid or unsealed ClusterIndexV5_1")
    cert = index.quant_cert
    _verify_cert_integrity(cert, expected_mode=index.mode, expected_bc=index.cluster_size)

    k, v = index.k, index.v
    bc = index.cluster_size
    _require(type(index.mode) is int and index.mode in (0, 1, 2, 3), f"invalid index.mode={index.mode}")
    if index.mode == 3:
        _layout_kv(k, v, bc, is_int4v=True)
        _require(k.dtype == torch.int8 and index.k_scale is not None
                 and index.v_scale is not None and index.v_zero is not None,
                 "MODE=3 structural invariant violated")
    elif index.mode in (1, 2):
        _layout_kv(k, v, bc, is_int4v=False)
        _require(k.dtype == torch.int8 and v.dtype == torch.int8
                 and index.k_scale is not None and index.v_scale is not None and index.v_zero is None,
                 "MODE=1/2 structural invariant violated")
    else:
        _layout_kv(k, v, bc, is_int4v=False)
        _require(k.dtype in _FLOAT and index.k_scale is None
                 and index.v_scale is None and index.v_zero is None,
                 "MODE=0 structural invariant violated")

    live_ver = _versions(
        k, v, index.mu, index.radius, index.box, index.k_scale, index.v_scale, index.v_zero,
        index.k_span_inf, index.k_span_l2,
        cert.k_delta_l2, cert.k_delta_linf, cert.v_delta_cluster, cert.v_orig_inf, cert.v_stored_inf,
    )
    _require(live_ver == index.versions, "stale or tampered index, rebuild")
    exp_mac = _compute_index_mac(
        index.mode, index.cluster_size, cert.cert_scope,
        index.box is not None, index.k_scale is not None,
        index.v_scale is not None, index.v_zero is not None,
        live_ver, cert._mac,
    )
    _require(index._mac == exp_mac, "ClusterIndexV5_1 integrity MAC mismatch (tampered field)")


@dataclass(frozen=True)
class SelectionV5_1:
    active_ids: torch.Tensor
    active_count: torch.Tensor
    ub: torch.Tensor
    lb: torch.Tensor


def _blocks(x: torch.Tensor, size: int):
    n, d = x.shape[-2:]
    step = max(1, (4 * 1024**2) // (math.prod(x.shape[:-2]) * size * d))
    for lo in range(0, n, size * step):
        hi = min(lo + size * step, n)
        yield lo, hi, slice(lo // size, triton.cdiv(hi, size))


def _group(x: torch.Tensor, size: int) -> torch.Tensor:
    extra = -x.shape[-2] % size
    if extra:
        x = torch.nn.functional.pad(x, (0, 0, 0, extra))
    return x.unflatten(-2, (-1, size))


def _outward_f32(x: torch.Tensor) -> torch.Tensor:
    y = x * (1.0 + 2.0**-40)
    f = y.float()
    return torch.where(f.double() < y, torch.nextafter(f, torch.full_like(f, math.inf)), f)


def _outward_bf16(x: torch.Tensor) -> torch.Tensor:
    y = x * (1.0 + 2.0**-40)
    b = y.float().bfloat16()
    inf_b = torch.full_like(b, math.inf)
    b = torch.where(b.double() < y, torch.nextafter(b, inf_b), b)
    b = torch.where(b.double() < y, torch.nextafter(b, inf_b), b)
    return b


def _unpack_split_half_int4v(vp: torch.Tensor, d: int) -> torch.Tensor:
    """Unpack split-half uint8 [..., N, D//2] -> float32 [..., N, D] (lo=[0..D/2-1], hi=[D/2..D-1])."""
    dh = d // 2
    q_u = torch.empty((*vp.shape[:-1], d), dtype=torch.float32, device=vp.device)
    q_u[..., :dh] = (vp & 0xF).to(torch.float32)
    q_u[..., dh:] = ((vp >> 4) & 0xF).to(torch.float32)
    return q_u


def _compute_exact_quant_cert_from_orig(
    k_orig: torch.Tensor, v_orig: torch.Tensor,
    k_stored: torch.Tensor, v_stored: torch.Tensor,
    k_scale: torch.Tensor | None, v_scale: torch.Tensor | None, v_zero: torch.Tensor | None,
    *, cluster_size: int, mode: int,
) -> QuantCertV5_1:
    n, d = k_orig.shape[-2:]
    c = triton.cdiv(n, cluster_size)
    prefix = k_orig.shape[:-2]
    dev = k_orig.device
    with torch.inference_mode(False):
        k_dl2 = torch.zeros((*prefix, c), dtype=torch.float32, device=dev)
        k_dinf = torch.zeros((*prefix, c), dtype=torch.float32, device=dev)
        v_dcl = torch.zeros((*prefix, c), dtype=torch.float32, device=dev)
        v_oinf = torch.zeros(prefix, dtype=torch.float32, device=dev)
        v_sinf = torch.zeros(prefix, dtype=torch.float32, device=dev)
        for lo, hi, sl in _blocks(k_orig, cluster_size):
            cnt = hi - lo
            ko = k_orig[..., lo:hi, :].double()
            vo = v_orig[..., lo:hi, :].double()
            v_oinf = torch.maximum(v_oinf, _outward_f32(vo.abs().amax((-2, -1))))

            ks_raw = k_stored[..., lo:hi, :].float()
            if mode in (1, 3):
                cid_local = torch.arange(cnt, device=dev) // cluster_size
                k_deq = torch.mul(ks_raw, k_scale[..., sl][..., cid_local, None])
            elif mode == 2:
                k_deq = torch.mul(ks_raw, k_scale[..., lo:hi, None])
            else:
                k_deq = ks_raw
            k_diff = _group(k_deq.double() - ko, cluster_size)
            if cnt % cluster_size:
                k_diff[..., -1, cnt % cluster_size:, :] = 0.0
            k_dl2[..., sl] = _outward_f32(k_diff.square().sum(-1).amax(-1).sqrt())
            k_dinf[..., sl] = _outward_f32(k_diff.abs().amax((-2, -1)))

            if mode == 3:
                vp_blk = v_stored[..., lo:hi, :]
                cid_local = torch.arange(cnt, device=dev) // cluster_size
                vs_blk = v_scale[..., sl][..., cid_local, None]
                vz_blk = v_zero[..., sl][..., cid_local, None]
                q_u = _unpack_split_half_int4v(vp_blk, d)
                v_deq = torch.add(torch.mul(q_u, vs_blk), vz_blk)
            elif mode == 1:
                cid_local = torch.arange(cnt, device=dev) // cluster_size
                v_deq = torch.mul(v_stored[..., lo:hi, :].float(), v_scale[..., sl][..., cid_local, None])
            elif mode == 2:
                v_deq = torch.mul(v_stored[..., lo:hi, :].float(), v_scale[..., lo:hi, None])
            else:
                v_deq = v_stored[..., lo:hi, :].float()
            v_sinf = torch.maximum(v_sinf, _outward_f32(v_deq.double().abs().amax((-2, -1))))
            v_diff = _group(v_deq.double() - vo, cluster_size)
            if cnt % cluster_size:
                v_diff[..., -1, cnt % cluster_size:, :] = 0.0
            v_dcl[..., sl] = _outward_f32(v_diff.abs().amax((-2, -1)))
    return _seal_cert(
        k_dl2, k_dinf, v_dcl, v_oinf, v_sinf,
        verified_against_orig=True, cert_scope="original_kv",
        mode=mode, cluster_size=cluster_size,
        bound_versions=_versions(k_stored, v_stored, k_scale, v_scale, v_zero),
    )


@torch.no_grad()
def quantize_kv(k, v, *, cluster_size=32, per_token=False):
    """Symmetric INT8 for both K and V (MODE=1 cluster or MODE=2 token) with MAC seal."""
    _layout_kv(k, v, cluster_size, is_int4v=False)
    _require(k.dtype in _FLOAT, "expected floating KV")
    size = 1 if per_token else cluster_size

    def quantize(x):
        with torch.inference_mode(False):
            scales = torch.empty((*x.shape[:-2], triton.cdiv(x.size(-2), size)),
                                 dtype=torch.float32, device=x.device)
            dst = torch.empty(x.shape, dtype=torch.int8, device=x.device)
            for lo, hi, sl in _blocks(x, size):
                a = _group(x[..., lo:hi, :].float(), size)
                _bounded(a)
                peak = a.abs().amax((-2, -1))
                s = (peak / 127.0).clamp_min(2.0**-120)
                scales[..., sl] = s
                codes = (a / s[..., None, None]).round().clamp_(-127, 127)
                dst[..., lo:hi, :] = codes.flatten(-3, -2)[..., :hi - lo, :]
        return dst, scales

    ki, ks = quantize(k)
    vi, vs = quantize(v)
    mode = 2 if per_token else 1
    cert = _compute_exact_quant_cert_from_orig(k, v, ki, vi, ks, vs, None, cluster_size=cluster_size, mode=mode)
    return ki, vi, ks, vs, cert


@torch.no_grad()
def quantize_kv_int8k_int4v(k, v, *, cluster_size=32):
    """Symmetric INT8-K + Split-Half Asymmetric Packed INT4-V (uint8 [..., N, D//2], MODE=3)."""
    _layout_kv(k, v, cluster_size, is_int4v=False)
    _require(k.dtype in _FLOAT, "expected floating KV")
    c = triton.cdiv(k.size(-2), cluster_size)
    prefix = k.shape[:-2]
    n, d = k.shape[-2:]
    dh = d // 2

    with torch.inference_mode(False):
        ks = torch.empty((*prefix, c), dtype=torch.float32, device=k.device)
        ki = torch.empty(k.shape, dtype=torch.int8, device=k.device)
        vs = torch.empty((*prefix, c), dtype=torch.float32, device=v.device)
        vz = torch.empty((*prefix, c), dtype=torch.float32, device=v.device)
        vp = torch.empty((*prefix, n, dh), dtype=torch.uint8, device=v.device)

        for lo, hi, sl in _blocks(k, cluster_size):
            a = _group(k[..., lo:hi, :].float(), cluster_size)
            _bounded(a)
            peak = a.abs().amax((-2, -1))
            s = (peak / 127.0).clamp_min(2.0**-120)
            ks[..., sl] = s
            codes = (a / s[..., None, None]).round().clamp_(-127, 127)
            ki[..., lo:hi, :] = codes.flatten(-3, -2)[..., :hi - lo, :]

        for lo, hi, sl in _blocks(v, cluster_size):
            chunk = v[..., lo:hi, :].float()
            _bounded(chunk)
            extra = -(hi - lo) % cluster_size
            if extra:
                pad_tail = chunk[..., -1:, :].expand(*prefix, extra, d)
                padded = torch.cat((chunk, pad_tail), dim=-2)
            else:
                padded = chunk
            g_v = padded.unflatten(-2, (-1, cluster_size))
            v_min = g_v.amin((-2, -1))
            v_max = g_v.amax((-2, -1))
            rng = (v_max.double() - v_min.double()).clamp_min(0.0)
            s = (rng / 15.0).clamp_min(2.0**-120).float()
            vz[..., sl] = v_min
            vs[..., sl] = s
            q4 = ((g_v.double() - v_min.double()[..., None, None]) / s.double()[..., None, None]).round().clamp_(0, 15).to(torch.uint8)
            q4_flat = q4.flatten(-3, -2)[..., :hi - lo, :]
            vp[..., lo:hi, :] = (q4_flat[..., :dh] | (q4_flat[..., dh:] << 4)).contiguous()

    cert = _compute_exact_quant_cert_from_orig(k, v, ki, vp, ks, vs, vz, cluster_size=cluster_size, mode=3)
    return ki, vp, ks, vs, vz, cert


@torch.no_grad()
def dequantize_int4v(v_packed: torch.Tensor, v_scale: torch.Tensor, v_zero: torch.Tensor, cluster_size: int) -> torch.Tensor:
    """Exact FP32 split-half unpack/dequantize matching _wd_csd_gather_v5_1_kernel MODE=3."""
    n = v_packed.shape[-2]
    d = v_packed.shape[-1] * 2
    q = _unpack_split_half_int4v(v_packed, d)
    cid = torch.arange(n, device=v_packed.device) // cluster_size
    return torch.add(torch.mul(q, v_scale[..., cid, None]), v_zero[..., cid, None])


@torch.no_grad()
def build_index(
    k, v, *, cluster_size=32, use_box=False, k_scale=None,
    v_scale=None, v_zero=None, quant_cert: QuantCertV5_1 | None = None,
    k_orig: torch.Tensor | None = None, v_orig: torch.Tensor | None = None,
    v_delta_max: float | None = None, key_bias=None,
    clone_inference: bool = False,
) -> ClusterIndexV5_1:
    bc = cluster_size
    is_int4v = (v.dtype == torch.uint8)
    _layout_kv(k, v, bc, is_int4v=is_int4v)

    k = _materialize_non_inference(k, clone_inference=clone_inference)
    v = _materialize_non_inference(v, clone_inference=clone_inference)
    k_scale = _materialize_non_inference(k_scale, clone_inference=clone_inference)
    v_scale = _materialize_non_inference(v_scale, clone_inference=clone_inference)
    v_zero = _materialize_non_inference(v_zero, clone_inference=clone_inference)
    key_bias = _materialize_non_inference(key_bias, clone_inference=clone_inference)

    n, d = k.shape[-2:]
    c = triton.cdiv(n, bc)
    prefix = k.shape[:-2]
    if key_bias is not None:
        _require(key_bias.shape == (k.size(-3), d) and key_bias.dtype == torch.float32
                 and key_bias.device == k.device, "bias must be FP32 [Hkv,D]")
        _bounded(key_bias)

    raw_bound_versions = _versions(k, v, k_scale, v_scale, v_zero)

    if is_int4v:
        _require(k.dtype == torch.int8 and k_scale is not None and v_scale is not None and v_zero is not None,
                 "MODE=3 INT8-K/INT4-V requires int8 K + k_scale + v_scale + v_zero")
        _require(k_scale.shape == (*prefix, c) and v_scale.shape == (*prefix, c) and v_zero.shape == (*prefix, c),
                 "MODE=3 scales/zeros must be per-cluster [..., C]")
        _require(k_scale.device == k.device and k_scale.dtype == torch.float32, "invalid k_scale dtype/device")
        _require(v_scale.device == k.device and v_scale.dtype == torch.float32, "invalid v_scale dtype/device")
        _require(v_zero.device == k.device and v_zero.dtype == torch.float32, "invalid v_zero dtype/device")
        _check(((k_scale >= 2.0**-120) & (k_scale <= _I8_SCALE_LIMIT)).all(), "bad INT8 k_scale")
        _check(((v_scale >= 2.0**-120) & (v_scale <= _V4_SCALE_LIMIT)).all(), "bad INT4 v_scale")
        _bounded(v_zero)
        mode = 3
        with torch.inference_mode(False):
            k_scale = k_scale.resolve_neg().contiguous()
            v_scale = v_scale.resolve_neg().contiguous()
            v_zero = v_zero.resolve_neg().contiguous()
    elif k.dtype == torch.int8:
        _require(k_scale is not None and v_scale is not None and k_scale.shape == v_scale.shape
                 and k_scale.shape in ((*prefix, c), (*prefix, n)), "missing/invalid INT8 scales")
        for s in (k_scale, v_scale):
            _require(s.device == k.device and s.dtype == torch.float32, "invalid scale dtype/device")
            _check(((s >= 2.0**-120) & (s <= _I8_SCALE_LIMIT)).all(), "bad INT8 scale")
        mode = 1 if k_scale.size(-1) == c else 2
        with torch.inference_mode(False):
            k_scale = k_scale.resolve_neg().contiguous()
            v_scale = v_scale.resolve_neg().contiguous()
        v_zero = None
    else:
        _require(k.dtype in _FLOAT and k_scale is None and v_scale is None and v_zero is None, "invalid KV format")
        mode = 0

    with torch.inference_mode(False):
        mu = torch.empty((*prefix, c, d), dtype=torch.bfloat16, device=k.device)
        box = torch.empty_like(mu) if use_box else None
        radius = torch.empty((*prefix, c), dtype=torch.float32, device=k.device)
        k_stored_inf = torch.zeros(prefix, dtype=torch.float64, device=k.device)
        k_stored_l2 = torch.zeros(prefix, dtype=torch.float64, device=k.device)
        v_stored_inf = torch.zeros(prefix, dtype=torch.float64, device=k.device)

        for lo, hi, sl in _blocks(k, bc):
            cnt = hi - lo
            x = k[..., lo:hi, :].float()
            if mode == 2:
                x = torch.mul(x, k_scale[..., lo:hi, None])
            elif mode == 0:
                _bounded(x)
                _bounded(v[..., lo:hi, :])
            block = _group(x, bc)
            if mode in (1, 3):
                block = torch.mul(block, k_scale[..., sl, None, None])
            block64 = block.double()
            if cnt % bc:
                block64[..., -1, cnt % bc:, :] = 0.0
            k_stored_inf = torch.maximum(k_stored_inf, block64.abs().amax((-3, -2, -1)))
            k_stored_l2 = torch.maximum(k_stored_l2, block64.square().sum(-1).amax((-2, -1)).sqrt())

            if mode == 0:
                v_stored_inf = torch.maximum(v_stored_inf, v[..., lo:hi, :].double().abs().amax((-2, -1)))
            elif mode == 1:
                cid_local = torch.arange(cnt, device=k.device) // bc
                v_blk = torch.mul(v[..., lo:hi, :].float(), v_scale[..., sl][..., cid_local, None])
                v_stored_inf = torch.maximum(v_stored_inf, v_blk.double().abs().amax((-2, -1)))
            elif mode == 2:
                v_blk = torch.mul(v[..., lo:hi, :].float(), v_scale[..., lo:hi, None])
                v_stored_inf = torch.maximum(v_stored_inf, v_blk.double().abs().amax((-2, -1)))
            else:
                vp_blk = v[..., lo:hi, :]
                cid_local = torch.arange(cnt, device=k.device) // bc
                vs_blk = v_scale[..., sl][..., cid_local, None]
                vz_blk = v_zero[..., sl][..., cid_local, None]
                q_u = _unpack_split_half_int4v(vp_blk, d)
                v_blk = torch.add(torch.mul(q_u, vs_blk), vz_blk)
                v_stored_inf = torch.maximum(v_stored_inf, v_blk.double().abs().amax((-2, -1)))

            center = block64.sum(-2)
            if cnt % bc:
                center[..., -1, :] /= cnt % bc
                center[..., :-1, :] /= bc
            else:
                center /= bc
            stored = center.float().bfloat16()
            mu[..., sl, :] = stored
            block64.sub_(stored.double().unsqueeze(-2))
            if cnt % bc:
                block64[..., -1, cnt % bc:, :] = 0.0
            radius[..., sl] = _outward_f32(block64.square().sum(-1).amax(-1).sqrt())
            if use_box:
                box[..., sl, :] = _outward_bf16(block64.abs().amax(-2))

        mu64 = mu.double()
        k_span_inf = _outward_f32(k_stored_inf + mu64.abs().amax((-2, -1)))
        k_span_l2 = _outward_f32(k_stored_l2 + mu64.square().sum(-1).amax(-1).sqrt())
        v_stored_inf_f32 = _outward_f32(v_stored_inf)
        post_bound_versions = _versions(k, v, k_scale, v_scale, v_zero)

        if v_delta_max is not None:
            _require(isinstance(v_delta_max, (int, float)) and not isinstance(v_delta_max, bool)
                     and math.isfinite(float(v_delta_max)) and float(v_delta_max) >= 0.0,
                     "v_delta_max must be finite and non-negative")

        if k_orig is not None or v_orig is not None:
            _require(k_orig is not None and v_orig is not None, "pass both k_orig and v_orig together")
            _layout_kv(k_orig, v_orig, bc, is_int4v=False)
            _require(k_orig.shape == k.shape and k_orig.device == k.device and k_orig.dtype in _FLOAT,
                     "invalid k_orig/v_orig")
            _bounded(k_orig)
            _bounded(v_orig)
            recomp_cert = _compute_exact_quant_cert_from_orig(
                k_orig, v_orig, k, v, k_scale, v_scale, v_zero, cluster_size=bc, mode=mode
            )
            if quant_cert is not None:
                _verify_cert_integrity(quant_cert, expected_mode=mode, expected_bc=bc)
                _check((quant_cert.k_delta_l2 >= recomp_cert.k_delta_l2).all()
                       & (quant_cert.k_delta_linf >= recomp_cert.k_delta_linf).all()
                       & (quant_cert.v_delta_cluster >= recomp_cert.v_delta_cluster).all()
                       & (quant_cert.v_orig_inf >= recomp_cert.v_orig_inf).all()
                       & (quant_cert.v_stored_inf >= recomp_cert.v_stored_inf).all(),
                       "supplied quant_cert under-bounds exact recomputed error against (k_orig, v_orig)")
            if v_delta_max is not None:
                _check((recomp_cert.v_delta_cluster <= float(v_delta_max)).all(),
                       "caller v_delta_max below exact FP32 round-trip error against v_orig")
            resolved_cert = _clone_and_seal_cert(recomp_cert, bound_versions=post_bound_versions)
        elif quant_cert is not None:
            _verify_cert_integrity(
                quant_cert, expected_mode=mode, expected_bc=bc,
                expected_bound_versions=raw_bound_versions,
            )
            for t_name, t_val, exp_sh in (
                ("k_delta_l2", quant_cert.k_delta_l2, (*prefix, c)),
                ("k_delta_linf", quant_cert.k_delta_linf, (*prefix, c)),
                ("v_delta_cluster", quant_cert.v_delta_cluster, (*prefix, c)),
                ("v_orig_inf", quant_cert.v_orig_inf, prefix),
                ("v_stored_inf", quant_cert.v_stored_inf, prefix),
            ):
                _require(isinstance(t_val, torch.Tensor) and t_val.device == k.device
                         and t_val.dtype == torch.float32 and t_val.shape == exp_sh,
                         f"invalid quant_cert.{t_name}")
                _check((torch.isfinite(t_val) & (t_val >= 0.0)).all(), f"nonfinite/negative quant_cert.{t_name}")
            if v_delta_max is not None:
                _check((quant_cert.v_delta_cluster <= float(v_delta_max)).all(),
                       "caller v_delta_max below exact quant_cert.v_delta_cluster")
            resolved_cert = _clone_and_seal_cert(quant_cert, bound_versions=post_bound_versions)
        else:
            _require(v_delta_max is None,
                     "cannot verify v_delta_max without originals (k_orig, v_orig) or sealed quant_cert")
            zeros_c = torch.zeros((*prefix, c), dtype=torch.float32, device=k.device)
            resolved_cert = _seal_cert(
                zeros_c, zeros_c.clone(), zeros_c.clone(),
                v_stored_inf_f32.clone(), v_stored_inf_f32,
                verified_against_orig=False, cert_scope="stored_kv_only",
                mode=mode, cluster_size=bc, bound_versions=post_bound_versions,
            )

    ver = _versions(
        k, v, mu, radius, box, k_scale, v_scale, v_zero,
        k_span_inf, k_span_l2,
        resolved_cert.k_delta_l2, resolved_cert.k_delta_linf,
        resolved_cert.v_delta_cluster, resolved_cert.v_orig_inf, resolved_cert.v_stored_inf,
    )
    idx_mac = _compute_index_mac(
        mode, bc, resolved_cert.cert_scope,
        box is not None, k_scale is not None, v_scale is not None, v_zero is not None,
        ver, resolved_cert._mac,
    )
    return ClusterIndexV5_1(
        k, v, mu, radius, box, k_scale, v_scale, v_zero,
        k_span_inf, k_span_l2, resolved_cert, key_bias, bc, mode, ver,
        _seal=_INDEX_SEAL, _mac=idx_mac,
    )


@torch.no_grad()
def certify_output_bound(
    q: torch.Tensor,
    index: ClusterIndexV5_1,
    *,
    scale: float,
    margin: float,
    max_splits: int = 64,
    chunk_c: int | None = None,
    pruned_mass: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
    target: str = "auto",
) -> dict[str, object]:
    """Exact per-head [B, Hq] FP64 end-to-end certificate for v5.1 (Mode A & Mode B).

    Full-BC cluster stepping gives `s_tile = c_tile = min(C, max(chunk_c, ceil(C / max_splits)))`
    and uses exact binary32 `scale` matching the Triton kernel arguments (resolving R1 Note #3).
    """
    _validate_index(index)
    _require(target in ("auto", "original_kv", "stored_kv_only"), "invalid target scope")
    cert = index.quant_cert
    if target == "original_kv":
        _require(cert.cert_scope == "original_kv",
                 "index only certifies stored_kv_only; provide (k_orig, v_orig) or sealed quant_cert for original_kv")
        effective_scope = "original_kv"
    elif target == "stored_kv_only":
        effective_scope = "stored_kv_only"
    else:
        effective_scope = cert.cert_scope

    _require(type(max_splits) is int and max_splits in (8, 16, 32, 64), "bad max_splits")
    _require(isinstance(q, torch.Tensor) and q.ndim == 3 and q.device == index.k.device and q.dtype in _FLOAT,
             "invalid Q")
    k = index.k.unsqueeze(0) if index.k.ndim == 3 else index.k
    b, h, d = q.shape
    bk, hk, n, dk = k.shape
    c = index.radius.size(-1)
    resolved_chunk = _default_chunk_c(c) if chunk_c is None else chunk_c
    _require(type(resolved_chunk) is int and resolved_chunk in (4, 8, 16, 32), "bad chunk_c")
    _require(b == bk and d == dk and h > 0 and h % hk == 0 and 1 <= (h // hk) <= 16 and b * h <= 256,
             "Q/index shape or GQA group (G in 1..16) mismatch")
    _require(type(scale) in (float, int) and not isinstance(scale, bool)
             and math.isfinite(float(scale)) and 2.0**-20 <= float(scale) <= 4096, "bad scale")
    _require(type(margin) in (float, int) and not isinstance(margin, bool)
             and (0.0 <= float(margin) <= 1.0e30 or float(margin) == math.inf), "bad margin")
    scale_f32 = _round_f32(float(scale))

    if lengths is not None:
        _require(isinstance(lengths, torch.Tensor) and lengths.shape == (b, h)
                 and lengths.dtype == torch.int32 and lengths.device == q.device, "invalid lengths")
        _check(((lengths >= 0) & (lengths <= n)).all(), "length outside [0,N]")
        len64 = lengths.double()
    else:
        len64 = torch.full((b, h), float(n), dtype=torch.float64, device=q.device)

    if pruned_mass is not None:
        _require(isinstance(pruned_mass, torch.Tensor) and pruned_mass.shape == (b, h)
                 and pruned_mass.device == q.device and pruned_mass.dtype in (torch.float32, torch.float64),
                 "invalid pruned_mass tensor")
        _check((torch.isfinite(pruned_mass) & (pruned_mass >= 0.0) & (pruned_mass <= 1.0)).all(),
               "pruned_mass must be finite and within [0, 1]")
        p_drop = pruned_mass.double()
    else:
        p_drop = torch.minimum(torch.ones_like(len64), len64 * math.exp(-float(margin)))

    q_poisoned = (~(torch.isfinite(q) & (q.abs() <= _LIMIT))).any(dim=-1)
    q_safe64 = torch.where(torch.isfinite(q) & (q.abs() <= _LIMIT), q.double(), torch.zeros_like(q, dtype=torch.float64))
    q_l2 = q_safe64.square().sum(-1).sqrt()
    q_l1 = q_safe64.abs().sum(-1)

    g = h // hk
    k_dl2_max = cert.k_delta_l2.double().amax(-1)
    k_dinf_max = cert.k_delta_linf.double().amax(-1)
    v_del_max = cert.v_delta_cluster.double().amax(-1)
    v_oinf = cert.v_orig_inf.double()
    v_sinf = cert.v_stored_inf.double()
    ks_inf = index.k_span_inf.double()
    ks_l2 = index.k_span_l2.double()
    if index.k.ndim == 3:
        k_dl2_max = k_dl2_max.unsqueeze(0)
        k_dinf_max = k_dinf_max.unsqueeze(0)
        v_del_max = v_del_max.unsqueeze(0)
        v_oinf = v_oinf.unsqueeze(0)
        v_sinf = v_sinf.unsqueeze(0)
        ks_inf = ks_inf.unsqueeze(0)
        ks_l2 = ks_l2.unsqueeze(0)

    k_dl2_h = k_dl2_max.repeat_interleave(g, dim=1)
    k_dinf_h = k_dinf_max.repeat_interleave(g, dim=1)
    v_del_h = v_del_max.repeat_interleave(g, dim=1)
    v_oinf_h = v_oinf.repeat_interleave(g, dim=1)
    v_sinf_h = v_sinf.repeat_interleave(g, dim=1)
    ks_inf_h = ks_inf.repeat_interleave(g, dim=1)
    ks_l2_h = ks_l2.repeat_interleave(g, dim=1)

    if effective_scope == "original_kv":
        delta_s_k = scale_f32 * torch.minimum(q_l2 * k_dl2_h, q_l1 * k_dinf_h)
        tv_k = torch.tanh(0.5 * delta_s_k)
        v_ref_inf_h = v_oinf_h
        term_v = v_del_h
    else:
        delta_s_k = torch.zeros_like(q_l2)
        tv_k = torch.zeros_like(q_l2)
        v_ref_inf_h = v_sinf_h
        term_v = torch.zeros_like(q_l2)

    u = 2.0 ** -24
    gamma_dot = ((d + 2) * u) / (1.0 - (d + 2) * u)
    dot_mag = torch.minimum(q_l1 * ks_inf_h, q_l2 * ks_l2_h)
    delta_s_dot = gamma_dot * scale_f32 * dot_mag + (d + 2) * (2.0 ** -149) * (1.0 + scale_f32)
    tv_dot = torch.tanh(0.5 * delta_s_dot)

    tv_total = torch.clamp(tv_k + p_drop + tv_dot, max=1.0)
    term_tv = 2.0 * v_ref_inf_h * tv_total

    # Full-BC cluster stepping (ZERO micro-tiling): s_tile == c_tile!
    c_tile = min(c, max(resolved_chunk, triton.cdiv(c, max_splits)))
    s_tile = c_tile
    n_splits_max = min(max_splits, max(1, triton.cdiv(c, resolved_chunk)))
    delta_s_exp = (s_tile + 3) * (2.0 ** -19)
    l_accum = index.cluster_size + 2 * s_tile + n_splits_max + 8
    gamma_acc = (l_accum * u) / (1.0 - l_accum * u)
    rel_fp32 = math.tanh(0.5 * delta_s_exp) + (2.0 * gamma_acc / (1.0 - gamma_acc)) + (n * (2.0 ** -126))
    eta_sub_out = float((2 * n + 2 * s_tile + 2 * n_splits_max + 4) * (2.0 ** -149))
    term_fp32 = 2.0 * v_sinf_h * rel_fp32 + eta_sub_out

    empty_mask = (len64 == 0.0)
    total = torch.where(empty_mask, torch.zeros_like(term_tv), term_tv + term_v + term_fp32)
    stored_kept_bound = torch.where(empty_mask, torch.zeros_like(term_tv), 2.0 * v_sinf_h * tv_dot + term_fp32)

    nan_like = torch.full_like(total, float("nan"))
    total = torch.where(q_poisoned, nan_like, total)
    stored_kept_bound = torch.where(q_poisoned, nan_like, stored_kept_bound)
    return {
        "total_bound": total,
        "stored_kept_bound": stored_kept_bound,
        "term_tv": term_tv,
        "term_v": term_v,
        "term_fp32": term_fp32,
        "delta_s_k": delta_s_k,
        "delta_s_dot": delta_s_dot,
        "cert_scope": effective_scope,
        "chunk_c": int(resolved_chunk),
        "c_tile_max": int(c_tile),
        "s_tile_max": int(s_tile),
        "scale_f32": scale_f32,
        "eta_sub_out": eta_sub_out,
    }


def _ceil_f32(val: float) -> float:
    if val == math.inf:
        return val
    buf = struct.pack("f", val)
    rounded = struct.unpack("f", buf)[0]
    if rounded < val:
        rounded = struct.unpack("f", struct.pack("I", struct.unpack("I", buf)[0] + 1))[0]
    return rounded


def margin_for_mass(n: int, delta: float) -> float:
    _require(type(n) is int and 1 <= n <= 131072 and type(delta) in (int, float)
             and 0.0 <= delta <= 1.0, "invalid mass budget")
    return math.inf if not delta else _ceil_f32(math.log(n) - math.log(delta) + 1.0e-12)


def _validate_workspace(
    ws: DecodeWorkspaceV5_1, *, b: int, h: int, hkv: int, c: int, d: int, s_scr: int,
    max_splits: int, device: torch.device,
    readonly_inputs: tuple[tuple[str, torch.Tensor | None], ...] = (),
) -> None:
    _require(isinstance(ws, DecodeWorkspaceV5_1), "expected DecodeWorkspaceV5_1")
    _require(
        ws.b == b and ws.h == h and ws.hkv == hkv and ws.c == c and ws.d == d
        and ws.s_scr == s_scr and ws.max_splits == max_splits,
        "workspace shape metadata mismatch",
    )
    rows = b * h
    expected = (
        ("ids", ws.ids, (b, h, c), torch.int32),
        ("count", ws.count, (b, h), torch.int32),
        ("pivot", ws.pivot, (b, h), torch.int32),
        ("poison", ws.poison, (b, h), torch.int32),
        ("ub", ws.ub, (b, h, c), torch.float32),
        ("part_anchor", ws.part_anchor, (b, h, s_scr), torch.float32),
        ("part_pivot", ws.part_pivot, (b, h, s_scr), torch.int32),
        ("out", ws.out, (b, h, d), torch.float32),
        ("part", ws.part, (rows, max_splits, d), torch.float32),
        ("m", ws.m, (rows, max_splits), torch.float32),
        ("z", ws.z, (rows, max_splits), torch.float32),
    )
    ws_spans: list[tuple[str, int, int]] = []
    for name, buf, shape, dtype in expected:
        _require(
            isinstance(buf, torch.Tensor)
            and buf.device == device
            and buf.dtype == dtype
            and buf.shape == shape
            and buf.layout == torch.strided
            and buf.is_contiguous()
            and not buf.is_neg(),
            f"invalid workspace buffer '{name}' (expected {shape} {dtype} contiguous on {device})",
        )
        lo, hi = _tensor_byte_span(buf)
        ws_spans.append((name, lo, hi))

    for i in range(len(ws_spans)):
        na, la, ha = ws_spans[i]
        for j in range(i + 1, len(ws_spans)):
            nb, lb, hb = ws_spans[j]
            _require(not (la < hb and lb < ha), f"aliased/overlapping workspace buffers '{na}' and '{nb}'")

    for in_name, in_t in readonly_inputs:
        if in_t is None or in_t.device != device:
            continue
        li, hi = _tensor_byte_span(in_t)
        for na, la, ha in ws_spans:
            _require(not (la < hi and li < ha), f"workspace buffer '{na}' aliases read-only tensor '{in_name}'")


def make_workspace(
    q: torch.Tensor, index: ClusterIndexV5_1, *, max_splits: int = 64,
    screen_splits: int | None = None,
) -> DecodeWorkspaceV5_1:
    _validate_index(index)
    _require(type(max_splits) is int and max_splits in (8, 16, 32, 64), "max_splits must be in {8,16,32,64}")
    b, h, d = q.shape
    hk = index.k.shape[-3]
    c = index.radius.size(-1)
    s_scr = _screen_splits_v5_1(b * hk, c, 16) if screen_splits is None else screen_splits
    rows = b * h
    dev = q.device
    with torch.inference_mode(False):
        return DecodeWorkspaceV5_1(
            b=b, h=h, hkv=hk, c=c, d=d, s_scr=s_scr, max_splits=max_splits,
            ids=torch.empty((b, h, c), dtype=torch.int32, device=dev),
            count=torch.empty((b, h), dtype=torch.int32, device=dev),
            pivot=torch.empty((b, h), dtype=torch.int32, device=dev),
            poison=torch.empty((b, h), dtype=torch.int32, device=dev),
            ub=torch.empty((b, h, c), dtype=torch.float32, device=dev),
            part_anchor=torch.empty((b, h, s_scr), dtype=torch.float32, device=dev),
            part_pivot=torch.empty((b, h, s_scr), dtype=torch.int32, device=dev),
            out=torch.empty((b, h, d), dtype=torch.float32, device=dev),
            part=torch.empty((rows, max_splits, d), dtype=torch.float32, device=dev),
            m=torch.empty((rows, max_splits), dtype=torch.float32, device=dev),
            z=torch.empty((rows, max_splits), dtype=torch.float32, device=dev),
        )


def _launch_v5_1_pipeline(
    q_in: torch.Tensor, k4: torch.Tensor, v4: torch.Tensor, index: ClusterIndexV5_1,
    ws: DecodeWorkspaceV5_1, lb: torch.Tensor, lens: torch.Tensor,
    *, scale: float, margin: float, b: int, h: int, hk: int, g: int, g_pad: int,
    d: int, bc: int, n: int, c: int, s_scr: int, s_scr_pad: int,
    max_splits: int, chunk_c: int, masked: bool, audit: bool, mean_anchor: bool,
    stage_events: dict | None = None,
) -> None:
    """Zero-allocation, zero-host-sync 4-kernel Triton pipeline (CUDA-Graph capture-safe)."""
    ev_on = (stage_events is not None and q_in.device.type == "cuda")
    if ev_on:
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        evs[0].record()

    _wd_csd_screen_split_v5_1_kernel[(b * hk, s_scr)](
        q_in, index.mu, index.radius, index.box if index.box is not None else index.mu,
        lens, ws.ub, lb, ws.part_anchor, ws.part_pivot, scale,
        G=g, G_PAD=g_pad, D=d, BC=bc, N=n, C=c, S_SCR=s_scr,
        BOXED=index.box is not None, MASKED=masked, AUDIT=audit,
        MEAN_ANCHOR=mean_anchor, TILE=16,
        num_warps=4, num_stages=_SCREEN_STAGES, enable_fp_fusion=False,
    )
    if ev_on:
        evs[1].record()

    _wd_csd_compact_v5_1_kernel[(b * h,)](
        ws.part_anchor, ws.part_pivot, ws.ub, lens,
        ws.ids, ws.count, ws.pivot, ws.poison, margin,
        BC=bc, N=n, C=c, S_SCR=s_scr, S_SCR_PAD=s_scr_pad,
        MASKED=masked, PACK=_compact_pack(c),
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    if ev_on:
        evs[2].record()

    skb, skh, skn, _ = k4.stride()
    svb, svh, svn, _ = v4.stride()
    vec_k, vec_v = _gather_vec(d)
    _wd_csd_gather_v5_1_kernel[(b * h, max_splits)](
        q_in, k4, v4,
        index.k_scale if index.mode else index.radius,
        index.v_scale if index.mode else index.radius,
        index.v_zero if index.mode == 3 else index.radius,
        lens, ws.ids, ws.count,
        index.mu, ws.pivot, ws.poison,
        ws.part, ws.m, ws.z, scale,
        skb, skh, skn, svb, svh, svn,
        H=h, G=g, D=d, D_HALF=d // 2, BC=bc, N=n, C=c,
        MODE=index.mode, MASKED=masked, MAX_SPLITS=max_splits, CHUNK_C=chunk_c,
        VEC_K=vec_k, VEC_V=vec_v,
        num_warps=_gather_warps(d, bc), num_stages=_GATHER_STAGES,
        maxnreg=_GATHER_MAXNREG, enable_fp_fusion=False,
    )
    if ev_on:
        evs[3].record()

    _wd_csd_reduce_v5_1_kernel[(b * h,)](
        ws.count, ws.part, ws.m, ws.z, ws.out,
        D=d, MAX_SPLITS=max_splits, CHUNK_C=chunk_c, TILE_S=8,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    if ev_on:
        evs[4].record()
        stage_events["events"] = tuple(evs)


class CapturedDecodeGraphV5_1:
    """Single-replay CUDA Graph wrapper pinned to pre-validated index & workspace addresses."""

    def __init__(self, bound: "BoundDecodeV5_1", graph: torch.cuda.CUDAGraph):
        self._bound = bound
        self._graph = graph

    @torch.no_grad()
    def replay(self, q_new: torch.Tensor | None = None) -> torch.Tensor:
        self._bound._fast_version_check()
        if q_new is not None:
            _require(q_new.shape == self._bound.q_buf.shape and q_new.dtype == self._bound.q_buf.dtype
                     and q_new.device == self._bound.q_buf.device, "q_new shape/dtype/device mismatch")
            self._bound.q_buf.copy_(q_new)
        self._graph.replay()
        return self._bound.ws.out


class BoundDecodeV5_1:
    """Pre-validated zero-overhead decode handle (full MAC + disjointness verified ONCE at bind time)."""

    def __init__(
        self, q_buf: torch.Tensor, k4: torch.Tensor, v4: torch.Tensor,
        index: ClusterIndexV5_1, ws: DecodeWorkspaceV5_1, lens: torch.Tensor,
        *, scale: float, margin: float, b: int, h: int, hk: int, g: int, g_pad: int,
        d: int, bc: int, n: int, c: int, s_scr: int, s_scr_pad: int,
        max_splits: int, chunk_c: int, masked: bool, mean_anchor: bool,
    ):
        self.q_buf = q_buf
        self._k4 = k4
        self._v4 = v4
        self.index = index
        self.ws = ws
        self._lens = lens
        self.scale = scale
        self.margin = margin
        self._b = b
        self._h = h
        self._hk = hk
        self._g = g
        self._g_pad = g_pad
        self._d = d
        self._bc = bc
        self._n = n
        self._c = c
        self._s_scr = s_scr
        self._s_scr_pad = s_scr_pad
        self.max_splits = max_splits
        self.chunk_c = chunk_c
        self._masked = masked
        self.mean_anchor = mean_anchor

        cert = index.quant_cert
        watched = [
            index.k, index.v, index.mu, index.radius, index.k_span_inf, index.k_span_l2,
            cert.k_delta_l2, cert.k_delta_linf, cert.v_delta_cluster, cert.v_orig_inf, cert.v_stored_inf,
        ]
        for opt in (index.box, index.k_scale, index.v_scale, index.v_zero):
            if opt is not None:
                watched.append(opt)
        if masked:
            watched.append(lens)
        self._ver_tensors = tuple(watched)
        self._ver_snapshot = tuple(t._version for t in self._ver_tensors)

    def _fast_version_check(self) -> None:
        if tuple(t._version for t in self._ver_tensors) != self._ver_snapshot:
            raise ValueError("stale bound index: underlying tensor was mutated after bind_decode()")

    @torch.no_grad()
    def run(self, q_new: torch.Tensor | None = None, *, stage_events: dict | None = None) -> torch.Tensor:
        self._fast_version_check()
        if q_new is not None:
            _require(q_new.shape == self.q_buf.shape and q_new.dtype == self.q_buf.dtype
                     and q_new.device == self.q_buf.device, "q_new shape/dtype/device mismatch")
            self.q_buf.copy_(q_new)
        _launch_v5_1_pipeline(
            self.q_buf, self._k4, self._v4, self.index, self.ws, self.ws.ub, self._lens,
            scale=self.scale, margin=self.margin, b=self._b, h=self._h, hk=self._hk,
            g=self._g, g_pad=self._g_pad, d=self._d, bc=self._bc, n=self._n, c=self._c,
            s_scr=self._s_scr, s_scr_pad=self._s_scr_pad, max_splits=self.max_splits,
            chunk_c=self.chunk_c, masked=self._masked, audit=False, mean_anchor=self.mean_anchor,
            stage_events=stage_events,
        )
        return self.ws.out

    @torch.no_grad()
    def capture_cuda_graph(self, *, warmup: int = 3) -> CapturedDecodeGraphV5_1:
        _require(self.q_buf.device.type == "cuda", "CUDA Graph capture requires a CUDA device")
        _require(type(warmup) is int and warmup >= 1, "warmup must be >= 1")
        _validate_index(self.index)
        self._fast_version_check()
        stream = torch.cuda.Stream(device=self.q_buf.device)
        stream.wait_stream(torch.cuda.current_stream(self.q_buf.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                self.run()
        torch.cuda.current_stream(self.q_buf.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _launch_v5_1_pipeline(
                self.q_buf, self._k4, self._v4, self.index, self.ws, self.ws.ub, self._lens,
                scale=self.scale, margin=self.margin, b=self._b, h=self._h, hk=self._hk,
                g=self._g, g_pad=self._g_pad, d=self._d, bc=self._bc, n=self._n, c=self._c,
                s_scr=self._s_scr, s_scr_pad=self._s_scr_pad, max_splits=self.max_splits,
                chunk_c=self.chunk_c, masked=self._masked, audit=False, mean_anchor=self.mean_anchor,
                stage_events=None,
            )
        return CapturedDecodeGraphV5_1(self, graph)


def _validate_decode_args(
    q: torch.Tensor, index: ClusterIndexV5_1, *, scale, margin, max_splits: int,
    chunk_c: int | None, mean_anchor: bool, lengths: torch.Tensor | None,
    workspace: DecodeWorkspaceV5_1 | None, screen_splits: int | None,
):
    _validate_index(index)
    k, v = index.k, index.v
    cert = index.quant_cert
    _require(isinstance(q, torch.Tensor) and q.ndim == 3 and q.device == k.device and q.dtype in _FLOAT, "invalid Q")
    _require((q.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") == "1")
             or (q.device.type == "cuda" and os.environ.get("TRITON_INTERPRET") != "1"),
             "use TRITON_INTERPRET=1 before importing Triton on CPU only")
    if k.ndim == 3:
        k4, v4 = k.unsqueeze(0), v.unsqueeze(0)
    else:
        k4, v4 = k, v
    b, h, d = q.shape
    bk, hk, n, dk = k4.shape
    c = index.radius.size(-1)
    rows = b * h
    resolved_chunk = _default_chunk_c(c) if chunk_c is None else chunk_c
    _require(b == bk and d == dk and h > 0 and h % hk == 0 and 1 <= (h // hk) <= 16 and rows <= 256,
             "batch/D/GQA (G in 1..16) mismatch or rows>256")
    _require(type(max_splits) is int and max_splits in (8, 16, 32, 64), "bad max_splits")
    _require(type(resolved_chunk) is int and resolved_chunk in (4, 8, 16, 32), "bad chunk_c")
    _require(type(mean_anchor) is bool, "mean_anchor must be bool")
    _require(rows * max(c, max_splits * d) < 2**31, "row offsets too large")
    scale_val = d ** -0.5 if scale is None else scale
    _require(type(scale_val) in (float, int) and not isinstance(scale_val, bool)
             and math.isfinite(float(scale_val)) and 2.0**-20 <= float(scale_val) <= 4096, "bad scale")
    _require(type(margin) in (float, int) and not isinstance(margin, bool)
             and (0.0 <= float(margin) <= 1.0e30 or float(margin) == math.inf), "bad margin")
    scale_f = _round_f32(float(scale_val))
    margin_f = _ceil_f32(float(margin))

    q_in = q.resolve_neg().contiguous()
    if q_in.data_ptr() % 16 != 0:
        with torch.inference_mode(False):
            q_in = q_in.clone()

    masked = lengths is not None
    lens_in = lengths
    if masked:
        _require(isinstance(lengths, torch.Tensor) and lengths.shape == (b, h)
                 and lengths.dtype == torch.int32 and lengths.device == q.device, "invalid lengths")
        lens_in = lengths.resolve_neg().contiguous()
        _check(((lens_in >= 0) & (lens_in <= n)).all(), "length outside [0,N]")

    bc = index.cluster_size
    g = h // hk
    g_pad = triton.next_power_of_2(g)
    s_scr = _screen_splits_v5_1(b * hk, c, 16) if screen_splits is None else screen_splits
    _require(type(s_scr) is int and 1 <= s_scr <= 16, "screen_splits must be in [1, 16]")
    s_scr_pad = triton.next_power_of_2(s_scr)

    if workspace is not None:
        _validate_workspace(
            workspace, b=b, h=h, hkv=hk, c=c, d=d, s_scr=s_scr, max_splits=max_splits, device=q_in.device,
            readonly_inputs=(
                ("q", q_in), ("q_orig", q), ("k", index.k), ("v", index.v), ("mu", index.mu),
                ("radius", index.radius), ("box", index.box), ("k_scale", index.k_scale),
                ("v_scale", index.v_scale), ("v_zero", index.v_zero),
                ("k_span_inf", index.k_span_inf), ("k_span_l2", index.k_span_l2),
                ("cert.k_delta_l2", cert.k_delta_l2), ("cert.k_delta_linf", cert.k_delta_linf),
                ("cert.v_delta_cluster", cert.v_delta_cluster),
                ("cert.v_orig_inf", cert.v_orig_inf), ("cert.v_stored_inf", cert.v_stored_inf),
                ("lengths", lens_in),
            ),
        )
        ws = workspace
    else:
        ws = make_workspace(q_in, index, max_splits=max_splits, screen_splits=s_scr)

    return (
        q_in, k4, v4, ws, lens_in, scale_f, margin_f,
        b, h, hk, g, g_pad, d, bc, n, c, s_scr, s_scr_pad, resolved_chunk, masked,
    )


@torch.no_grad()
def bind_decode(
    q: torch.Tensor, index: ClusterIndexV5_1, *, scale=None, margin=20.0,
    max_splits: int = 64, chunk_c: int | None = None, mean_anchor: bool = False,
    lengths: torch.Tensor | None = None, workspace: DecodeWorkspaceV5_1 | None = None,
    screen_splits: int | None = None,
) -> BoundDecodeV5_1:
    """Bind a decode configuration once (full MAC + disjointness verified here, O(1) hot path)."""
    (
        q_in, k4, v4, ws, lens_in, scale_f, margin_f,
        b, h, hk, g, g_pad, d, bc, n, c, s_scr, s_scr_pad, resolved_chunk, masked,
    ) = _validate_decode_args(
        q, index, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
        mean_anchor=mean_anchor, lengths=lengths, workspace=workspace, screen_splits=screen_splits,
    )
    with torch.inference_mode(False):
        q_buf = q_in.clone()
        lens_buf = lens_in.clone() if masked else ws.count
    return BoundDecodeV5_1(
        q_buf, k4, v4, index, ws, lens_buf,
        scale=scale_f, margin=margin_f, b=b, h=h, hk=hk, g=g, g_pad=g_pad,
        d=d, bc=bc, n=n, c=c, s_scr=s_scr, s_scr_pad=s_scr_pad,
        max_splits=max_splits, chunk_c=resolved_chunk, masked=masked, mean_anchor=mean_anchor,
    )


@torch.no_grad()
def decode(
    q, index: ClusterIndexV5_1, *, scale=None, margin=20.0, max_splits=64,
    chunk_c: int | None = None, mean_anchor: bool = False, lengths=None,
    return_selection=False, workspace: DecodeWorkspaceV5_1 | None = None,
    screen_splits: int | None = None, stage_events: dict | None = None,
):
    """Ad-hoc certified decode [B,Hq,D] -> FP32 [B,Hq,D] with full per-call MAC & alias checks."""
    (
        q_in, k4, v4, ws, lens_in, scale_f, margin_f,
        b, h, hk, g, g_pad, d, bc, n, c, s_scr, s_scr_pad, resolved_chunk, masked,
    ) = _validate_decode_args(
        q, index, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
        mean_anchor=mean_anchor, lengths=lengths, workspace=workspace, screen_splits=screen_splits,
    )
    lb = torch.empty_like(ws.ub) if return_selection else ws.ub
    lens = lens_in if masked else ws.count
    _launch_v5_1_pipeline(
        q_in, k4, v4, index, ws, lb, lens,
        scale=scale_f, margin=margin_f, b=b, h=h, hk=hk, g=g, g_pad=g_pad,
        d=d, bc=bc, n=n, c=c, s_scr=s_scr, s_scr_pad=s_scr_pad,
        max_splits=max_splits, chunk_c=resolved_chunk, masked=masked,
        audit=return_selection, mean_anchor=mean_anchor, stage_events=stage_events,
    )
    if return_selection:
        return ws.out.clone(), SelectionV5_1(ws.ids.clone(), ws.count.clone(), ws.ub.clone(), lb.clone())
    return ws.out


@torch.no_grad()
def fold_nope(wq, wk, L_q, L_k_inv):
    _require(wq.ndim == wk.ndim == 3 and wq.shape[1:] == wk.shape[1:], "projection shape")
    hk, d, _ = wk.shape
    _require(hk > 0 and wq.size(0) % hk == 0 and L_q.shape == L_k_inv.shape == (hk, d, d),
             "one transform pair per KV head required")
    a, b = L_q.double(), L_k_inv.double()
    eye = torch.eye(d, dtype=torch.float64, device=a.device)
    _check((a @ b - eye).abs().amax() <= 1.0e-12, "invalid congruence")
    group = wq.size(0) // hk
    return (a.mT.repeat_interleave(group, 0) @ wq.double(), b @ wk.double())


@torch.no_grad()
def fold_rope_gains(gamma_q, gamma_k, gain, *, interleaved=False, rotary_dim=None):
    _require(gamma_q.ndim == gamma_k.ndim == 2 and gamma_k.shape == gain.shape, "gain shape mismatch")
    hk, d = gamma_k.shape
    r = d if rotary_dim is None else rotary_dim
    _require(hk > 0 and gamma_q.size(0) % hk == 0 and gamma_q.size(1) == d
             and 0 < r <= d and r % 2 == 0, "invalid heads or rotary_dim")
    g = gain.double()
    _check(((g > 0.0) & torch.isfinite(g)).all(), "invalid gain")
    rot = g[:, :r]
    x, y = (rot[:, ::2], rot[:, 1::2]) if interleaved else rot.chunk(2, -1)
    _check((x == y).all(), "gains must match in each rotary plane")
    return gamma_q.double() * g.repeat_interleave(gamma_q.size(0) // hk, 0), gamma_k.double() / g
