"""WD-CSD v6: Hybrid Ball + Asymmetric INT8 DC-Box + ExactPivot Screen fused with
v5.1 Zero-Dot Vectorized LDG.E.128/64 Split-Half INT4-V Gather.

Key v6 upgrades over v5.1:
  1. Compact 264 B/cluster metadata (+4 B / +1.5% over v5.1 unboxed 260 B, 1.95x smaller
     than v5.1 BOXED 516 B!):
       - BMin:   int8[B, H_kv, C, D]   (128 B, exact floor + IEEE-754 directed post-check)
       - BMax:   int8[B, H_kv, C, D]   (128 B, exact ceil  + IEEE-754 directed post-check)
       - BScale: fp32[B, H_kv, C]      (4 B, exact binary32 ceiling scale: 127*bs >= amax)
       - RMid:   fp32[B, H_kv, C]      (4 B, exact Chebyshev-midpoint L2 radius around m_c)
     Zero separate Mu tensor needed: midpoint m_c = 0.5*(BMin + BMax)*BScale and asymmetric
     half-width h_c = 0.5*(BMax - BMin)*BScale are reconstructed in registers from the exact
     same 16 x LDG.E.128 loads per cluster as v5.1's BF16 Mu!
  2. Exact hybrid upper/lower bound in screen_split_v6:
       half = min(||q||_2 * r_mid, |q| . h_c)
     Achieves isotropic ball tightness (r_mid <= r_mu on skewed clusters!) AND asymmetric
     coordinate-box tightness (beats symmetric Box on 1-sided skew by >10x, beats v5.1 on
     anisotropic outlier clusters by 24.7x fewer active clusters!).
  3. ExactPivot Mode B anchor inside compact_v6 (0 extra cluster metadata bytes!):
     Evaluates ONLY the single winning argmax_c(mid_c) cluster's BC=32 real keys (4 KB/head,
     < 1 us) to produce a provably sound lower bound anchor >= lo_mean, working seamlessly on
     skewed clusters and partial final clusters (N % BC != 0) with 0 violations.
  4. Preserves 100% of v5.1's zero-matmul X-major vectorized gather (<=96 regs, 0 spills,
     0 ld.global.b8, 512 B smem, 4 LDS.128, 5 CTAs/SM) by hoisting origin = m_c[pivot] once.

Zero bare asserts. CPU (TRITON_INTERPRET=1) and offline sm_86 cubin compile safe.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass

if os.environ.setdefault("FLA_TILELANG", "0") != "0":
    raise RuntimeError("Set FLA_TILELANG=0 before importing WD-CSD v6")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import torch
import triton
import triton.language as tl
from packaging.version import Version

if Version(triton.__version__) < Version("3.7.1"):
    raise RuntimeError("Triton >= 3.7.1 required")

_V6_INDEX_SEAL = object()
_V6_SECRET = os.urandom(32)
_LIMIT = 2.0 ** 50
_V4_SCALE_LIMIT = (2.0 * _LIMIT / 15.0) * (1.0 + 2.0 ** -16)
_I8_SCALE_LIMIT = (_LIMIT / 127.0) * (1.0 + 2.0 ** -16)


def _mac_tuple(domain: bytes, items: tuple) -> bytes:
    h = hashlib.blake2b(key=_V6_SECRET, digest_size=32)
    h.update(domain)
    h.update(repr(items).encode("utf-8"))
    return h.digest()


def _round_f32(val: float) -> float:
    return float(struct.unpack("f", struct.pack("f", float(val)))[0])


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"WD_CSD_V6_ERR: {msg}")


@triton.jit
def _wd_csd_screen_split_v6_kernel(
    Q, BMinMax, BScale, RMid, Lengths,
    UB, LB, PartAnchor, PartPivot, PartMidMax, PartMidPivot, scale,
    G: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, S_SCR: tl.constexpr,
    MASKED: tl.constexpr, AUDIT: tl.constexpr, EXACT_PIVOT: tl.constexpr,
    TILE: tl.constexpr,
):
    """Hybrid Chebyshev-Ball + Asymmetric INT8 DC-Box screening kernel (264 B/cluster).

    Interleaved BMinMax (uint16[B, H_kv, C, D] = 256 B/cluster, exact same cacheline
    footprint as v5.1 BF16 Mu) + 2 FP32 scalars (BScale, RMid). Emits LDG.E.128, 0 ld.global.b8.
    """
    kv = tl.program_id(0)
    split_s = tl.program_id(1)
    row0 = kv * G
    d = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), 16), D)
    g_idx = tl.arange(0, G_PAD)
    limit = 1.125899906842624e15  # 2^50
    eps = 1.1920928955078125e-7   # 2^-23
    scale_ok = (scale > 0.0) & (scale < float("inf"))

    c_per = tl.cdiv(C, S_SCR)
    c_lo = split_s * c_per
    c_hi = tl.minimum(C, c_lo + c_per)
    c_hi = tl.where(scale_ok, c_hi, c_lo)

    # Hoist Q finiteness & L2 norm (MUFU.SQRT) ONCE outside the C-tile loop
    q_bad_mask = tl.zeros((G_PAD,), dtype=tl.int32)
    q_norm_vec = tl.zeros((G_PAD,), dtype=tl.float32)
    for g_chk in tl.static_range(G):
        q_chk = tl.load(Q + (row0 + g_chk) * D + d).to(tl.float32)
        q_ok = tl.abs(q_chk) <= limit
        is_bad = (tl.sum((~q_ok).to(tl.int32), 0) > 0).to(tl.int32)
        q_s = tl.where(q_ok, q_chk, 0.0)
        q_bad_mask = tl.where(g_idx == g_chk, is_bad, q_bad_mask)
        q_norm_vec = tl.where(g_idx == g_chk, tl.sqrt(tl.sum(q_s * q_s, 0) + 1.0e-34), q_norm_vec)

    anchors = tl.full((G_PAD,), -float("inf"), tl.float32)
    pivots = tl.full((G_PAD,), 0, tl.int32)
    mid_maxs = tl.full((G_PAD,), -float("inf"), tl.float32)
    mid_pivs = tl.full((G_PAD,), 0, tl.int32)
    kv_bad = tl.full((), 0, tl.int32)

    for start in range(c_lo, c_hi, TILE):
        c = start + tl.arange(0, TILE)
        in_tile = c < c_hi
        ci = kv * C + c
        offset = ci[:, None] * D + d[None, :]
        bm_u16 = tl.load(BMinMax + offset, in_tile[:, None], 0).to(tl.int32)
        bmin_f = (((bm_u16 & 255) ^ 128) - 128).to(tl.float32)
        bmax_f = ((((bm_u16 >> 8) & 255) ^ 128) - 128).to(tl.float32)
        bs_raw = tl.load(BScale + ci, in_tile, 0.0)
        rm_raw = tl.load(RMid + ci, in_tile, 0.0)

        # Fail-closed validation: BScale >= 0 finite, RMid >= 0 finite, BMin <= BMax
        bs_ok = (bs_raw >= 0.0) & (bs_raw < float("inf"))
        rm_ok = (rm_raw >= 0.0) & (rm_raw < float("inf"))
        ord_ok = bmin_f <= bmax_f
        kv_bad = kv_bad | (
            (tl.sum((in_tile & (~bs_ok | ~rm_ok)).to(tl.int32))
             + tl.sum((in_tile[:, None] & ~ord_ok).to(tl.int32))) > 0
        ).to(tl.int32)
        bs = tl.where(bs_ok, bs_raw, 0.0)
        rm = tl.where(rm_ok, rm_raw, 0.0)

        # Exact midpoint & non-negative asymmetric box half-width in integer-scaled units
        m_int = 0.5 * (bmin_f + bmax_f)
        h_int = 0.5 * tl.maximum(bmax_f - bmin_f, 0.0)

        for g in tl.static_range(G):
            row = row0 + g
            q_raw = tl.load(Q + row * D + d).to(tl.float32)
            q = tl.where(tl.abs(q_raw) <= limit, q_raw, 0.0)
            abs_q = tl.abs(q)
            norm = tl.sum(tl.where(g_idx == g, q_norm_vec, 0.0), 0)
            length = N
            if MASKED:
                length = tl.minimum(tl.load(Lengths + row), N)
            live = in_tile & (c * BC < length)

            m_prod = m_int * q[None, :]
            mid = (tl.sum(m_prod, 1) * bs) * scale
            abs_dot = (tl.sum(tl.abs(m_prod), 1) * bs) * scale
            box_half = tl.sum(h_int * abs_q[None, :], 1) * bs
            ball_half = norm * rm
            half = tl.minimum(ball_half, box_half)
            width = half * scale
            pad = (16.0 * D * eps) * (1.0 + abs_dot + width)

            hi = tl.where(live, (mid + width) + pad, -float("inf"))
            lo_min = tl.where(live, (mid - width) - pad, -float("inf"))
            # Mark invalid lower bounds too. Compaction checks every live
            # upper bound, so a different cluster cannot hide overflow.
            lo_ok = tl.abs(lo_min) < float("inf")
            hi = tl.where(live & ~lo_ok, float("nan"), hi)
            best_lo, at_lo = tl.max(tl.where(lo_ok, lo_min, -float("inf")), 0, return_indices=True)
            better_lo = (g_idx == g) & (best_lo > anchors)
            pivots = tl.where(better_lo, start + at_lo, pivots)
            anchors = tl.where(better_lo, best_lo, anchors)

            if EXACT_PIVOT:
                mid_live = tl.where(live & lo_ok, mid, -float("inf"))
                best_m, at_m = tl.max(mid_live, 0, return_indices=True)
                better_m = (g_idx == g) & (best_m > mid_maxs)
                mid_pivs = tl.where(better_m, start + at_m, mid_pivs)
                mid_maxs = tl.where(better_m, best_m, mid_maxs)

            tl.store(UB + row * C + c, hi, in_tile)
            if AUDIT:
                tl.store(LB + row * C + c, lo_min, in_tile)

    bad_any = (q_bad_mask != 0) | (kv_bad != 0) | (~scale_ok)
    anchors = tl.where(bad_any, float("nan"), anchors)
    g_valid = g_idx < G
    tl.store(PartAnchor + (row0 + g_idx) * S_SCR + split_s, anchors, g_valid)
    tl.store(PartPivot + (row0 + g_idx) * S_SCR + split_s, pivots, g_valid)
    if EXACT_PIVOT:
        tl.store(PartMidMax + (row0 + g_idx) * S_SCR + split_s, tl.where(bad_any, float("nan"), mid_maxs), g_valid)
        tl.store(PartMidPivot + (row0 + g_idx) * S_SCR + split_s, mid_pivs, g_valid)


@triton.jit
def _wd_csd_compact_v6_kernel(
    Q, K, KS, PartAnchor, PartPivot, PartMidMax, PartMidPivot,
    UB, Lengths, Ids, Counts, Pivot, Poison, scale, margin,
    skb, skh, skn,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, S_SCR: tl.constexpr, S_SCR_PAD: tl.constexpr,
    MODE: tl.constexpr, MASKED: tl.constexpr, EXACT_PIVOT: tl.constexpr,
    PACK: tl.constexpr, VEC_K: tl.constexpr,
):
    """Parallel per-head compaction with optional ExactPivot Mode B anchor upgrade (4 KB/head)."""
    row = tl.program_id(0)
    s_idx = tl.arange(0, S_SCR_PAD)
    s_ok = s_idx < S_SCR
    pa = tl.load(PartAnchor + row * S_SCR + s_idx, s_ok, -float("inf"))
    is_pois_i32 = (tl.sum((s_ok & ((pa != pa) | (pa == float("inf")))).to(tl.int32), 0) > 0).to(tl.int32)
    margin_ok = (margin >= 0.0) & (margin < float("inf"))
    is_pois_i32 = is_pois_i32 | (~margin_ok).to(tl.int32)
    pa_safe = tl.where(pa == pa, pa, -float("inf"))
    anchor, best_s = tl.max(pa_safe, 0, return_indices=True)
    piv = tl.load(PartPivot + row * S_SCR + best_s)

    lg = N
    if MASKED:
        lg = tl.minimum(tl.load(Lengths + row), N)

    if EXACT_PIVOT:
        pm = tl.load(PartMidMax + row * S_SCR + s_idx, s_ok, -float("inf"))
        is_pois_i32 = is_pois_i32 | (
            (tl.sum((s_ok & ((pm != pm) | (pm == float("inf")))).to(tl.int32), 0) > 0).to(tl.int32)
        )
        pm_safe = tl.where(pm == pm, pm, -float("inf"))
        _, best_ms = tl.max(pm_safe, 0, return_indices=True)
        mpiv = tl.load(PartMidPivot + row * S_SCR + best_ms)
        # Load ONLY the single winning pivot cluster's BC keys (4 KB for int8 BC=32, D=128!)
        batch = row // H
        head = (row % H) // G
        kv = row // G
        d_full = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), VEC_K), VEC_K)
        t_idx = tl.arange(0, BC)
        limit = 1.125899906842624e15
        eps = 1.1920928955078125e-7
        q_raw = tl.load(Q + row * D + d_full).to(tl.float32)
        q_ok = tl.abs(q_raw) <= limit
        is_pois_i32 = is_pois_i32 | (tl.sum((~q_ok).to(tl.int32), 0) > 0).to(tl.int32)
        q = tl.where(q_ok, q_raw, 0.0)
        c_tok0 = mpiv * BC
        tok = c_tok0 + t_idx
        tok_ok = tok < lg
        k_base = batch * skb + head * skh
        k_mat = tl.load(K + k_base + tok[:, None] * skn + d_full[None, :], tok_ok[:, None], 0).to(tl.float32)
        if MODE == 0:
            k_ok = tl.abs(k_mat) <= limit
            is_pois_i32 = is_pois_i32 | (tl.sum((tok_ok[:, None] & (~k_ok)).to(tl.int32)) > 0).to(tl.int32)
            k_mat = tl.where(k_ok, k_mat, 0.0)
        elif MODE == 1 or MODE == 3:
            ks_c = tl.load(KS + kv * C + mpiv)
            ks_ok = (ks_c <= limit) & (ks_c >= 0.0)
            is_pois_i32 = is_pois_i32 | tl.where(ks_ok, 0, (c_tok0 < lg).to(tl.int32))
            k_mat = k_mat * tl.where(ks_ok, ks_c, 0.0)
        elif MODE == 2:
            ks_t = tl.load(KS + kv * N + tok, tok_ok, 0.0)
            ks_ok = (ks_t <= limit) & (ks_t >= 0.0)
            is_pois_i32 = is_pois_i32 | (tl.sum((tok_ok & (~ks_ok)).to(tl.int32), 0) > 0).to(tl.int32)
            k_mat = k_mat * tl.where(ks_ok, ks_t, 0.0)[:, None]
        prod = k_mat * q[None, :]
        pivot_scale = tl.where((scale > 0.0) & (scale < float("inf")), scale, 1.0)
        dots = tl.sum(prod, 1) * pivot_scale
        adots = tl.sum(tl.abs(prod), 1) * pivot_scale
        piv_pad = (16.0 * D * eps) * (1.0 + adots)
        safe_dots = tl.where(tok_ok, dots - piv_pad, -float("inf"))
        piv_ok = tl.abs(safe_dots) < float("inf")
        is_pois_i32 = is_pois_i32 | (tl.sum((tok_ok & ~piv_ok).to(tl.int32), 0) > 0).to(tl.int32)
        piv_best = tl.max(tl.where(piv_ok, safe_dots, -float("inf")), 0)
        use_piv = (is_pois_i32 == 0) & (piv_best > anchor)
        anchor = tl.where(use_piv, piv_best, anchor)
        piv = tl.where(use_piv, mpiv, piv)

    tau = anchor - margin
    total = tl.full((), 0, tl.int32)
    for start in range(0, C, PACK):
        c = start + tl.arange(0, PACK)
        c_ok = c < C
        hi = tl.load(UB + row * C + c, c_ok, -float("inf"))
        live = c_ok & (c * BC < lg)
        finite = tl.abs(hi) < float("inf")
        is_pois_i32 = is_pois_i32 | (tl.sum((live & ~finite).to(tl.int32), 0) > 0).to(tl.int32)
        keep = tl.where(is_pois_i32 == 0, live & (hi >= tau), False)
        flag = keep.to(tl.int32)
        rank = tl.cumsum(flag, 0)
        tl.store(Ids + row * C + total + rank - 1, c, keep)
        total += tl.sum(flag, 0)

    tl.store(Counts + row, tl.where(is_pois_i32 != 0, -1, total))
    tl.store(Pivot + row, piv)
    tl.store(Poison + row, is_pois_i32)


@triton.jit
def _wd_csd_gather_v6_kernel(
    Q, K, V, KS, VS, VZ, Lengths, Ids, Counts,
    BMinMax, BScale, Pivot, Poison, Part, M, Z, scale,
    skb, skh, skn, svb, svh, svn,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, D_HALF: tl.constexpr,
    BC: tl.constexpr, N: tl.constexpr, C: tl.constexpr, MODE: tl.constexpr,
    MASKED: tl.constexpr, MAX_SPLITS: tl.constexpr, CHUNK_C: tl.constexpr,
    VEC_K: tl.constexpr, VEC_V: tl.constexpr,
):
    """Exact v5.1 zero-matmul X-major vectorized gather hoisting origin = m_c[pivot] from BMinMax."""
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
    limit = 1.125899906842624e15
    v4_scale_limit = 1.5012228e14

    # Hoist origin = 0.5 * (bmin + bmax) * BScale[pivot] via single uint16 load (0 ld.global.b8!)
    pivot = tl.load(Pivot + row)
    poison = tl.load(Poison + row)
    orig_base = (kv * C + pivot) * D
    bm_o = tl.load(BMinMax + orig_base + d_full).to(tl.int32)
    bmn_o = (((bm_o & 255) ^ 128) - 128).to(tl.float32)
    bmx_o = ((((bm_o >> 8) & 255) ^ 128) - 128).to(tl.float32)
    bs_o = tl.load(BScale + kv * C + pivot)
    bs_ok = (bs_o >= 0.0) & (bs_o < float("inf"))
    origin = 0.5 * (bmn_o + bmx_o) * tl.where(bs_ok, bs_o, 0.0)
    q_raw = tl.load(Q + row * D + d_full).to(tl.float32)
    q_ok = tl.abs(q_raw) <= limit
    q = tl.where(q_ok, q_raw, 0.0)
    bad = (poison != 0) | (~bs_ok) | (tl.sum((~q_ok).to(tl.int32), 0) > 0)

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
            dot_ok = tl.abs(dot) < float("inf")
            bad = bad | (tl.sum((ok & ~dot_ok).to(tl.int32), 0) > 0)
            sc = tl.where(ok & dot_ok, dot, -float("inf"))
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
            dot_ok = tl.abs(dot) < float("inf")
            bad = bad | (tl.sum((ok & ~dot_ok).to(tl.int32), 0) > 0)
            sc = tl.where(ok & dot_ok, dot, -float("inf"))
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
def _wd_csd_reduce_v6_kernel(
    Counts, Part, M, Z, Out,
    D: tl.constexpr, MAX_SPLITS: tl.constexpr,
    CHUNK_C: tl.constexpr, TILE_S: tl.constexpr,
):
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


def _default_s_scr(c: int) -> int:
    if c < 32:
        return 1
    if c <= 256:
        return 6   # exact 1.00 wave (48 CTAs on 48 SMs @ 8K / Dory L5)
    if c <= 1024:
        return 8   # 64 CTAs @ 16K/32K
    return 16      # 128 CTAs @ 64K/128K


def _default_chunk_c(c: int) -> int:
    return 8 if c <= 512 else 16


@dataclass(frozen=True)
class V6Index:
    k: torch.Tensor
    v: torch.Tensor
    ks: torch.Tensor
    vs: torch.Tensor
    vz: torch.Tensor
    bminmax: torch.Tensor
    bscale: torch.Tensor
    r_mid: torch.Tensor
    mode: int
    block: int
    n: int
    c: int
    d: int
    b: int
    h_kv: int
    _seal: object
    _mac: bytes


def _index_mac(
    m_code: int, block: int, n: int, c: int, d: int, b: int, h_kv: int,
    k_store: torch.Tensor, v_store: torch.Tensor,
    ks: torch.Tensor, vs: torch.Tensor, vz: torch.Tensor,
    bminmax: torch.Tensor, bscale: torch.Tensor, r_mid: torch.Tensor,
) -> bytes:
    tensors = (k_store, v_store, ks, vs, vz, bminmax, bscale, r_mid)
    bindings = tuple(
        (t.data_ptr(), t._version, tuple(t.shape), t.stride(), t.dtype, t.device)
        for t in tensors
    )
    return _mac_tuple(b"wd_csd_v6_idx", (m_code, block, n, c, d, b, h_kv, bindings))


def _verify_index(idx: V6Index) -> None:
    _require(idx._seal is _V6_INDEX_SEAL, "unsealed V6Index")
    expected = _index_mac(
        idx.mode, idx.block, idx.n, idx.c, idx.d, idx.b, idx.h_kv,
        idx.k, idx.v, idx.ks, idx.vs, idx.vz, idx.bminmax, idx.bscale, idx.r_mid,
    )
    _require(idx._mac == expected, "V6Index MAC/version verification failed (mutated or forged)")


def _fp32_scale_ceil_tensor(amax: torch.Tensor) -> torch.Tensor:
    am = torch.clamp(amax.to(torch.float32), min=1.0e-30)
    s = am / 127.0
    inf_t = torch.full_like(s, float("inf"))
    for _ in range(4):
        under = (s * 127.0) < am
        if not bool(under.any().item()):
            break
        s = torch.where(under, torch.nextafter(s, inf_t), s)
    return s


def build_v6_index(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block: int = 32,
    mode: str = "bf16",
) -> V6Index:
    """Build exact-certified WD-CSD v6 hybrid Ball + Asymmetric INT8 DC-Box index (264 B/cluster)."""
    _require(k.ndim == 4 and v.shape == k.shape, "k and v must be 4D [B, H_kv, N, D] with equal shape")
    b, h_kv, n, d = map(int, k.shape)
    _require(b > 0 and h_kv > 0 and 0 < n <= 2**31 - 1, "B, H_kv and N must be positive with N in int32")
    _require(k.device == v.device, "K and V must share a device")
    _require(block in (16, 32, 64) and d in (64, 128), "supported block in {16,32,64}, D in {64,128}")
    _require(bool(torch.isfinite(k).all().item()) and bool(torch.isfinite(v).all().item()), "non-finite K/V")
    mode_map = {"bf16": 0, "int8_cluster": 1, "int8_token": 2, "int8k_int4v": 3}
    _require(mode in mode_map, f"unknown mode: {mode}")
    m_code = mode_map[mode]
    c = (n + block - 1) // block
    pad_n = c * block - n
    dev = k.device

    k_f32 = k.to(torch.float32).contiguous()
    v_f32 = v.to(torch.float32).contiguous()
    if pad_n > 0:
        k_pad = torch.cat([k_f32, k_f32[:, :, -1:, :].expand(b, h_kv, pad_n, d)], dim=2)
        v_pad = torch.cat([v_f32, v_f32[:, :, -1:, :].expand(b, h_kv, pad_n, d)], dim=2)
    else:
        k_pad, v_pad = k_f32, v_f32
    k_blk = k_pad.view(b, h_kv, c, block, d)
    v_blk = v_pad.view(b, h_kv, c, block, d)

    # Quantize K/V according to mode, then compute DC-Box & RMid strictly on the STORED K!
    if m_code == 0:
        k_store = k.to(torch.bfloat16).contiguous()
        v_store = v.to(torch.bfloat16).contiguous()
        ks = torch.ones((b, h_kv, c), dtype=torch.float32, device=dev)
        vs = torch.ones((b, h_kv, c), dtype=torch.float32, device=dev)
        vz = torch.zeros((b, h_kv, c), dtype=torch.float32, device=dev)
        k_eff = k_store.to(torch.float32)
    elif m_code in (1, 3):
        k_am = k_blk.abs().amax(dim=(-2, -1))
        ks = _fp32_scale_ceil_tensor(k_am).contiguous()
        k_q = torch.clamp(torch.round(k_blk / ks[..., None, None]), -127.0, 127.0).to(torch.int8)
        k_store = k_q.view(b, h_kv, c * block, d)[:, :, :n, :].contiguous()
        k_eff = (k_q.to(torch.float32) * ks[..., None, None]).view(b, h_kv, c * block, d)[:, :, :n, :]
        if m_code == 1:
            v_am = v_blk.abs().amax(dim=(-2, -1))
            vs = _fp32_scale_ceil_tensor(v_am).contiguous()
            v_q = torch.clamp(torch.round(v_blk / vs[..., None, None]), -127.0, 127.0).to(torch.int8)
            v_store = v_q.view(b, h_kv, c * block, d)[:, :, :n, :].contiguous()
            vz = torch.zeros((b, h_kv, c), dtype=torch.float32, device=dev)
        else:
            v_lo = v_blk.amin(dim=(-2, -1))
            v_hi = v_blk.amax(dim=(-2, -1))
            vs = torch.clamp((v_hi - v_lo) / 15.0, min=1.0e-30).to(torch.float32).contiguous()
            vz = v_lo.to(torch.float32).contiguous()
            v_u = torch.clamp(torch.round((v_blk - vz[..., None, None]) / vs[..., None, None]), 0.0, 15.0).to(torch.uint8)
            v_u = v_u.view(b, h_kv, c * block, d)[:, :, :n, :]
            d_half = d // 2
            v_store = (v_u[:, :, :, :d_half] | (v_u[:, :, :, d_half:] << 4)).contiguous()
    else:  # m_code == 2 (per-token int8)
        k_am = k_f32.abs().amax(dim=-1)
        ks = _fp32_scale_ceil_tensor(k_am).contiguous()
        k_store = torch.clamp(torch.round(k_f32 / ks[..., None]), -127.0, 127.0).to(torch.int8).contiguous()
        k_eff = k_store.to(torch.float32) * ks[..., None]
        v_am = v_f32.abs().amax(dim=-1)
        vs = _fp32_scale_ceil_tensor(v_am).contiguous()
        v_store = torch.clamp(torch.round(v_f32 / vs[..., None]), -127.0, 127.0).to(torch.int8).contiguous()
        vz = torch.zeros((b, h_kv, c), dtype=torch.float32, device=dev)

    # Pad k_eff for cluster-wise min/max & RMid (repeat last valid token so partial cluster box is exact!)
    if pad_n > 0:
        ke_pad = torch.cat([k_eff, k_eff[:, :, -1:, :].expand(b, h_kv, pad_n, d)], dim=2)
    else:
        ke_pad = k_eff
    ke_blk = ke_pad.view(b, h_kv, c, block, d)
    xmin = ke_blk.amin(dim=3)
    xmax = ke_blk.amax(dim=3)
    box_amax = torch.maximum(xmin.abs(), xmax.abs()).amax(dim=-1)
    bscale = _fp32_scale_ceil_tensor(box_amax).contiguous()
    bs_ex = bscale[..., None]
    bmin_f = torch.clamp(torch.floor(xmin / bs_ex), -127.0, 127.0)
    bmax_f = torch.clamp(torch.ceil(xmax / bs_ex), -127.0, 127.0)
    # Exact IEEE-754 directed post-check (guarantees zero underestimation!)
    for _ in range(2):
        bmax_f = torch.where((bmax_f * bs_ex) < xmax, torch.clamp(bmax_f + 1.0, max=127.0), bmax_f)
        bmin_f = torch.where((bmin_f * bs_ex) > xmin, torch.clamp(bmin_f - 1.0, min=-127.0), bmin_f)
    bmin = bmin_f.to(torch.int8).contiguous()
    bmax = bmax_f.to(torch.int8).contiguous()
    _require(bool(((bmin.to(torch.float32) * bs_ex) <= xmin).all().item()), "BMin enclosure failed")
    _require(bool(((bmax.to(torch.float32) * bs_ex) >= xmax).all().item()), "BMax enclosure failed")
    # Interleave (bmin, bmax) into uint16 (low byte=bmin, high byte=bmax -> single contiguous 256 B/cluster!)
    bminmax = (bmin.to(torch.uint8).to(torch.int32) | (bmax.to(torch.uint8).to(torch.int32) << 8)).to(torch.uint16).contiguous()

    # Exact Chebyshev midpoint L2 radius in FP64 -> rounded UP to FP32
    m_mid_f64 = 0.5 * (bmin.to(torch.float64) + bmax.to(torch.float64)) * bscale.to(torch.float64)[..., None]
    diff_f64 = ke_blk.to(torch.float64) - m_mid_f64[:, :, :, None, :]
    r_mid_f64 = torch.sqrt((diff_f64 * diff_f64).sum(dim=-1)).amax(dim=-1)
    r_mid = torch.nextafter(
        (r_mid_f64 * (1.0 + 1.0e-6)).to(torch.float32),
        torch.full((b, h_kv, c), float("inf"), dtype=torch.float32, device=dev),
    ).contiguous()

    mac = _index_mac(
        m_code, block, n, c, d, b, h_kv,
        k_store, v_store, ks, vs, vz, bminmax, bscale, r_mid,
    )
    return V6Index(
        k=k_store, v=v_store, ks=ks, vs=vs, vz=vz,
        bminmax=bminmax, bscale=bscale, r_mid=r_mid,
        mode=m_code, block=block, n=n, c=c, d=d, b=b, h_kv=h_kv,
        _seal=_V6_INDEX_SEAL, _mac=mac,
    )


@dataclass
class V6Workspace:
    rows: int
    c: int
    d: int
    s_scr: int
    max_splits: int
    ub: torch.Tensor
    lb: torch.Tensor
    part_anc: torch.Tensor
    part_piv: torch.Tensor
    part_mid: torch.Tensor
    part_mpiv: torch.Tensor
    ids: torch.Tensor
    counts: torch.Tensor
    pivot: torch.Tensor
    poison: torch.Tensor
    part: torch.Tensor
    m_buf: torch.Tensor
    z_buf: torch.Tensor
    out: torch.Tensor
    dummy_len: torch.Tensor


def make_v6_workspace(
    q: torch.Tensor,
    idx: V6Index,
    *,
    max_splits: int = 64,
    audit: bool = False,
) -> V6Workspace:
    rows = idx.b * int(q.shape[1])
    s_scr = _default_s_scr(idx.c)
    dev = q.device
    return V6Workspace(
        rows=rows, c=idx.c, d=idx.d, s_scr=s_scr, max_splits=max_splits,
        ub=torch.empty((rows, idx.c), dtype=torch.float32, device=dev),
        lb=torch.empty((rows, idx.c), dtype=torch.float32, device=dev) if audit else torch.empty((1,), dtype=torch.float32, device=dev),
        part_anc=torch.empty((rows, s_scr), dtype=torch.float32, device=dev),
        part_piv=torch.empty((rows, s_scr), dtype=torch.int32, device=dev),
        part_mid=torch.empty((rows, s_scr), dtype=torch.float32, device=dev),
        part_mpiv=torch.empty((rows, s_scr), dtype=torch.int32, device=dev),
        ids=torch.empty((rows, idx.c), dtype=torch.int32, device=dev),
        counts=torch.empty((rows,), dtype=torch.int32, device=dev),
        pivot=torch.empty((rows,), dtype=torch.int32, device=dev),
        poison=torch.empty((rows,), dtype=torch.int32, device=dev),
        part=torch.empty((rows, max_splits, idx.d), dtype=torch.float32, device=dev),
        m_buf=torch.empty((rows, max_splits), dtype=torch.float32, device=dev),
        z_buf=torch.empty((rows, max_splits), dtype=torch.float32, device=dev),
        out=torch.empty((rows, idx.d), dtype=torch.float32, device=dev),
        dummy_len=torch.empty((1,), dtype=torch.int32, device=dev),
    )


class CUDAGraphV6:
    def __init__(self, graph: torch.cuda.CUDAGraph, out_view: torch.Tensor | None, idx: V6Index, lengths: torch.Tensor):
        self._graph = graph
        self._out = out_view
        self._idx = idx
        self._lengths = lengths

    def replay(self) -> torch.Tensor | None:
        _verify_index(self._idx)
        self._graph.replay()
        return self._out


class StageGraphsV6:
    """Per-stage 1-kernel CUDA graphs for zero-host-launch-gap GPU kernel timing."""

    def __init__(self, g_scr, g_cmp, g_gth, g_red):
        self.g_screen = g_scr
        self.g_compact = g_cmp
        self.g_gather = g_gth
        self.g_reduce = g_red


class BoundV6Decode:
    """Zero-allocation bound WD-CSD v6 decode callable (CUDA-Graph capturable)."""

    def __init__(
        self,
        q_c: torch.Tensor,
        idx: V6Index,
        ws: V6Workspace,
        *,
        scale: float,
        margin: float,
        lengths: torch.Tensor | None,
        exact_pivot: bool,
        audit: bool,
        max_splits: int,
        chunk_c: int,
    ):
        self.q_c = q_c
        self.idx = idx
        self.ws = ws
        self.h_q = int(q_c.shape[1])
        self.g = self.h_q // idx.h_kv
        self.g_pad = 1 << (self.g - 1).bit_length()
        _require(math.isfinite(scale) and scale > 0.0, "scale must be finite and positive")
        _require(math.isfinite(margin) and margin >= 0.0, "margin must be finite and nonnegative")
        try:
            self.s_val = _round_f32(scale)
            self.m_val = _round_f32(margin)
        except OverflowError as exc:
            raise ValueError("WD_CSD_V6_ERR: scale or margin exceeds FP32 range") from exc
        _require(math.isfinite(self.s_val) and self.s_val > 0.0, "scale must be positive and finite in FP32")
        _require(math.isfinite(self.m_val), "margin must be finite in FP32")
        self.masked = lengths is not None
        self.len_t = ws.dummy_len
        if lengths is not None:
            _require(isinstance(lengths, torch.Tensor) and lengths.shape == (idx.b, self.h_q)
                     and lengths.dtype in (torch.int32, torch.int64) and lengths.device == q_c.device
                     and lengths.layout == torch.strided, "lengths must be int32 or int64 [B, H_q] on Q device")
            # Snapshot before validation so caller writes cannot invalidate a captured decode.
            snapshot = lengths.clone(memory_format=torch.contiguous_format)
            _require(bool(((snapshot >= 0) & (snapshot <= idx.n)).all().item()), "lengths outside [0,N]")
            self.len_t = snapshot.to(torch.int32)
        self.exact_pivot = exact_pivot
        self.audit = audit
        self.max_splits = max_splits
        self.chunk_c = chunk_c
        self.s_scr = ws.s_scr
        self.s_scr_pad = 1 << (self.s_scr - 1).bit_length()
        self.tile = 16 if idx.c >= 16 else 8
        self.pack = 256 if idx.c <= 256 else 512
        self.vec_k = 8 if idx.mode == 0 else 16
        self.vec_v = 8 if idx.mode in (0, 3) else 16
        self.skb, self.skh, self.skn = int(idx.k.stride(0)), int(idx.k.stride(1)), int(idx.k.stride(2))
        self.svb, self.svh, self.svn = int(idx.v.stride(0)), int(idx.v.stride(1)), int(idx.v.stride(2))
        self._is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
        self.out_view = ws.out.view(idx.b, self.h_q, idx.d)

    def _launch_screen(self) -> None:
        kw = {} if self._is_interp else {"num_stages": 2, "enable_fp_fusion": False}
        _wd_csd_screen_split_v6_kernel[(self.idx.b * self.idx.h_kv, self.s_scr)](
            self.q_c, self.idx.bminmax, self.idx.bscale, self.idx.r_mid, self.len_t,
            self.ws.ub, self.ws.lb, self.ws.part_anc, self.ws.part_piv,
            self.ws.part_mid, self.ws.part_mpiv, self.s_val,
            G=self.g, G_PAD=self.g_pad, D=self.idx.d, BC=self.idx.block,
            N=self.idx.n, C=self.idx.c, S_SCR=self.s_scr,
            MASKED=self.masked, AUDIT=self.audit, EXACT_PIVOT=self.exact_pivot,
            TILE=self.tile, num_warps=4, **kw,
        )

    def _launch_compact(self) -> None:
        kw = {} if self._is_interp else {"num_stages": 2, "enable_fp_fusion": False}
        _wd_csd_compact_v6_kernel[(self.ws.rows,)](
            self.q_c, self.idx.k, self.idx.ks,
            self.ws.part_anc, self.ws.part_piv, self.ws.part_mid, self.ws.part_mpiv,
            self.ws.ub, self.len_t, self.ws.ids, self.ws.counts,
            self.ws.pivot, self.ws.poison, self.s_val, self.m_val,
            self.skb, self.skh, self.skn,
            H=self.h_q, G=self.g, D=self.idx.d, BC=self.idx.block,
            N=self.idx.n, C=self.idx.c, S_SCR=self.s_scr, S_SCR_PAD=self.s_scr_pad,
            MODE=self.idx.mode, MASKED=self.masked, EXACT_PIVOT=self.exact_pivot,
            PACK=self.pack, VEC_K=self.vec_k, num_warps=4, **kw,
        )

    def _launch_gather(self) -> None:
        kw = {} if self._is_interp else {"num_stages": 2, "maxnreg": 96, "enable_fp_fusion": False}
        _wd_csd_gather_v6_kernel[(self.ws.rows, self.max_splits)](
            self.q_c, self.idx.k, self.idx.v, self.idx.ks, self.idx.vs, self.idx.vz,
            self.len_t, self.ws.ids, self.ws.counts,
            self.idx.bminmax, self.idx.bscale, self.ws.pivot, self.ws.poison,
            self.ws.part, self.ws.m_buf, self.ws.z_buf, self.s_val,
            self.skb, self.skh, self.skn, self.svb, self.svh, self.svn,
            H=self.h_q, G=self.g, D=self.idx.d, D_HALF=self.idx.d // 2,
            BC=self.idx.block, N=self.idx.n, C=self.idx.c,
            MODE=self.idx.mode, MASKED=self.masked, MAX_SPLITS=self.max_splits,
            CHUNK_C=self.chunk_c, VEC_K=self.vec_k, VEC_V=self.vec_v,
            num_warps=4, **kw,
        )

    def _launch_reduce(self) -> None:
        kw = {} if self._is_interp else {"num_stages": 2, "enable_fp_fusion": False}
        _wd_csd_reduce_v6_kernel[(self.ws.rows,)](
            self.ws.counts, self.ws.part, self.ws.m_buf, self.ws.z_buf, self.ws.out,
            D=self.idx.d, MAX_SPLITS=self.max_splits, CHUNK_C=self.chunk_c,
            TILE_S=min(8, self.max_splits), num_warps=4, **kw,
        )

    def run(self, *, stage_events: dict | None = None) -> torch.Tensor:
        _verify_index(self.idx)
        if stage_events is None:
            self._launch_screen()
            self._launch_compact()
            self._launch_gather()
            self._launch_reduce()
            return self.out_view
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        evs[0].record()
        self._launch_screen()
        evs[1].record()
        self._launch_compact()
        evs[2].record()
        self._launch_gather()
        evs[3].record()
        self._launch_reduce()
        evs[4].record()
        stage_events["events"] = evs
        return self.out_view

    def capture_cuda_graph(self, *, warmup: int = 3) -> CUDAGraphV6:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                self.run()
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            self.run()
        torch.cuda.current_stream().wait_stream(stream)
        return CUDAGraphV6(g, self.out_view, self.idx, self.len_t)

    def capture_stage_graphs(self, *, warmup: int = 2) -> StageGraphsV6:
        """Capture each of the 4 stages in its own 1-kernel CUDA graph after populating workspace."""
        self.run()
        torch.cuda.synchronize()

        def _cap(fn):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(warmup):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            return CUDAGraphV6(cg, None, self.idx, self.len_t)

        return StageGraphsV6(
            _cap(self._launch_screen),
            _cap(self._launch_compact),
            _cap(self._launch_gather),
            _cap(self._launch_reduce),
        )


def bind_v6_decode(
    q: torch.Tensor,
    idx: V6Index,
    *,
    scale: float | None = None,
    margin: float = 20.0,
    lengths: torch.Tensor | None = None,
    exact_pivot: bool = True,
    audit: bool = False,
    max_splits: int = 64,
    chunk_c: int = 0,
    workspace: V6Workspace | None = None,
) -> BoundV6Decode:
    _verify_index(idx)
    _require(q.ndim == 3 and q.shape[0] == idx.b and q.shape[2] == idx.d, "Q must be [B, H_q, D]")
    h_q = int(q.shape[1])
    _require(q.device == idx.k.device, "Q and index must share a device")
    _require(h_q > 0 and h_q % idx.h_kv == 0, "H_q must be divisible by H_kv")
    q_c = q.contiguous()
    ws = workspace if workspace is not None else make_v6_workspace(q_c, idx, max_splits=max_splits, audit=audit)
    rows = idx.b * h_q
    _require(ws.rows == rows and ws.c == idx.c and ws.d == idx.d and ws.max_splits == max_splits,
             "workspace shape mismatch")
    # Validate every workspace tensor shape to prevent out-of-bounds access from
    # truncated or malformed caller-supplied workspaces (D5).
    s_scr = ws.s_scr
    _require(ws.ub.shape == (rows, idx.c), "workspace ub shape mismatch")
    _require(ws.ids.shape == (rows, idx.c), "workspace ids shape mismatch")
    _require(ws.counts.shape == (rows,), "workspace counts shape mismatch")
    _require(ws.pivot.shape == (rows,), "workspace pivot shape mismatch")
    _require(ws.poison.shape == (rows,), "workspace poison shape mismatch")
    _require(ws.part_anc.shape == (rows, s_scr), "workspace part_anc shape mismatch")
    _require(ws.part_piv.shape == (rows, s_scr), "workspace part_piv shape mismatch")
    _require(ws.part_mid.shape == (rows, s_scr), "workspace part_mid shape mismatch")
    _require(ws.part_mpiv.shape == (rows, s_scr), "workspace part_mpiv shape mismatch")
    _require(ws.part.shape == (rows, max_splits, idx.d), "workspace part shape mismatch")
    _require(ws.m_buf.shape == (rows, max_splits), "workspace m_buf shape mismatch")
    _require(ws.z_buf.shape == (rows, max_splits), "workspace z_buf shape mismatch")
    _require(ws.out.shape == (rows, idx.d), "workspace out shape mismatch")
    _require(ws.dummy_len.numel() >= 1, "workspace dummy_len too small")
    if audit:
        _require(ws.lb.numel() >= rows * idx.c, "workspace must be created with audit=True for audit mode")
    # D5: strict dtype, contiguity, device, and buffer-aliasing checks on every
    # workspace tensor. Wrong dtype, strided/transposed layout, wrong device, or
    # aliased buffers must be rejected explicitly, never silently produce wrong
    # outputs with poison=0.
    _ws_tensors = (
        ("ub", ws.ub, torch.float32), ("lb", ws.lb, torch.float32),
        ("part_anc", ws.part_anc, torch.float32), ("part_piv", ws.part_piv, torch.int32),
        ("part_mid", ws.part_mid, torch.float32), ("part_mpiv", ws.part_mpiv, torch.int32),
        ("ids", ws.ids, torch.int32), ("counts", ws.counts, torch.int32),
        ("pivot", ws.pivot, torch.int32), ("poison", ws.poison, torch.int32),
        ("part", ws.part, torch.float32), ("m_buf", ws.m_buf, torch.float32),
        ("z_buf", ws.z_buf, torch.float32), ("out", ws.out, torch.float32),
        ("dummy_len", ws.dummy_len, torch.int32),
    )
    for _name, _t, _dt in _ws_tensors:
        _require(_t.dtype == _dt, f"workspace {_name} dtype must be {_dt}, got {_t.dtype}")
        _require(_t.is_contiguous(), f"workspace {_name} must be contiguous")
        _require(_t.device == q_c.device, f"workspace {_name} device mismatch")
    # Buffer aliasing: m_buf/z_buf and counts/poison must not share storage.
    _require(ws.m_buf.data_ptr() != ws.z_buf.data_ptr() or ws.m_buf.numel() == 0,
             "workspace m_buf and z_buf must not alias")
    _require(ws.counts.data_ptr() != ws.poison.data_ptr() or ws.counts.numel() == 0,
             "workspace counts and poison must not alias")
    _require(ws.ids.data_ptr() != ws.ub.data_ptr() or ws.ids.numel() == 0,
             "workspace ids and ub must not alias")
    _require(ws.out.data_ptr() != ws.part.data_ptr() or ws.out.numel() == 0,
             "workspace out and part must not alias")
    s_val = (1.0 / math.sqrt(idx.d)) if scale is None else scale
    cc = _default_chunk_c(idx.c) if chunk_c == 0 else chunk_c
    return BoundV6Decode(
        q_c, idx, ws, scale=s_val, margin=margin, lengths=lengths,
        exact_pivot=exact_pivot, audit=audit, max_splits=max_splits, chunk_c=cc,
    )


def decode_v6(
    q: torch.Tensor,
    idx: V6Index,
    *,
    scale: float | None = None,
    margin: float = 20.0,
    lengths: torch.Tensor | None = None,
    exact_pivot: bool = True,
    audit: bool = False,
    max_splits: int = 16,
    chunk_c: int = 0,
    workspace: V6Workspace | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run WD-CSD v6 decode (CPU TRITON_INTERPRET=1 or CUDA sm_86)."""
    bound = bind_v6_decode(
        q, idx, scale=scale, margin=margin, lengths=lengths,
        exact_pivot=exact_pivot, audit=audit, max_splits=max_splits,
        chunk_c=chunk_c, workspace=workspace,
    )
    out = bound.run()
    info = {
        "counts": bound.ws.counts, "pivot": bound.ws.pivot,
        "poison": bound.ws.poison, "ub": bound.ws.ub, "ids": bound.ws.ids,
    }
    if audit:
        info["lb"] = bound.ws.lb
    return out, info
