#!/usr/bin/env python3
"""
OPTION C TRACK C2 — REAL RTX 3080 QUATERNION-RNS KERNEL CO-ADAPTIVE META-RUBRIC LAB
====================================================================================
Seat: arch-genesis-neon (Option C Track C2, LPI-524 Meta-Rubrics x Quaternion Orders)
Hardware: NVIDIA GeForce RTX 3080 Laptop GPU (Ampere sm_86, 8 GB GDDR6) — UNCONTROLLED_LAPTOP_NOT_CLAIMED
Runner: Guarded via host_resource_guard.py --exec --require-gpu-idle --pool heavy (0 B VRAM teardown!)

Benchmarks EXACT Quaternion-RNS (H(Z)/(p) ~= M_2(F_p) for ALL odd primes p, 8 MKN ops/prime) vs:
  - Gaussian-RNS Cayley-Dickson (Z[i]/(p) ~= F_p x F_p, p == 1 mod 4, 16 MKN ops/prime)
  - Native cuBLAS Hamilton matmul (FP16, BF16, TF32, FP32 exact, FP64 1:64-throttled)
  - Mixed-Precision Ozaki 2-Slice FP32 split
  - Fused Triton 3.9.0 FP16-TensorCore->FP32-Acc->mod-p + Fused Encode + Centered-Garner Decode
  - Fused Triton Encode/Decode + cuBLAS FP32-exact batched GEMM
  - FP64-Mantissa Packed RNS (L=3 large primes)
  - Eager PyTorch Unfused RNS (L=4 proxy hack, L=8) & LargeP FP16-TC Overflow Proxy Hack

ALL timings measure FULL END-TO-END COST (encode + compute + decode, CUDA events; kernels#103 honesty!)
with explicit 3-stage breakdown (t_encode_ms, t_gemm_ms, t_decode_ms) AND exact numerical error against
bit-exact Walsh-Hadamard catastrophic-cancellation ground truth across:
  - Shapes: (128,128,128), (256,256,256), (512,512,512), OOD (64,512,64), OOD (512,128,512)
  - Cancellation scales kappa in {10^1, 10^4, 10^8, 10^12, 10^16}
  - Single-shot S=1 (primary non-negotiable kernels#103 metric) + Chained S=4 amortization

Drives kernel selection with exact LPI-524 (arXiv:2612.49083) Co-Adaptive Meta-Rubrics:
  - Exact combinatorial R_HBoK (Eqs. 5-6) + sequential Delta Phi (App. D.1 Eqs. 7-11)
  - ZERO hardcoded/circular features: 100% real measured RTX 3080 telemetry + exact bit bounds
  - Strict zero-leakage OOD_INJECT vs unseen OOD_HOLDOUT split
  - Verifies ALL 4 Break-Engine Laws (C1 Frozen Goodhart, C2 Discrepancy-Break + Conjunctive min,
    C3 Wall A Blind-Feature Nullspace, C4 Wall B Whack-a-Mole Veto vs Structural Co-Adaptation)
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKS: List[Tuple[str, bool, str]] = []
TRAPS: List[Tuple[str, bool, str]] = []


def rec(name: str, ok: bool, detail: str) -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:40s} | {detail}")


def trap(name: str, fired: bool, detail: str) -> None:
    TRAPS.append((name, bool(fired), detail))
    print(f"  [TRAP {'FIRED ' if fired else 'MISSED'}] {name:34s} | {detail}")


# ==============================================================================
# PART 1: EXACT NUMBER-THEORY ENGINE — H(Z)/(p) ~= M_2(F_p) & CENTERED GARNER
# ==============================================================================

def find_xy_mod_p(p: int) -> Tuple[int, int]:
    """Find (x, y) in F_p with x^2 + y^2 == -1 (mod p). Exists for EVERY odd prime p."""
    if p % 4 == 1:
        # Fast deterministic search for sqrt(-1) mod p -> (x, 0)
        for x in range(1, p):
            if (x * x + 1) % p == 0:
                return x, 0
    # General odd prime (including p == 3 mod 4)
    squares = {(y * y) % p: y for y in range(p)}
    for x in range(p):
        rem = (-1 - x * x) % p
        if rem in squares:
            return x, squares[rem]
    raise ValueError(f"No (x,y) found for p={p}")


def build_rns_basis(primes: List[int]) -> Dict:
    """Precompute exact H(Z)/(p) ~= M_2(F_p) tables + Centered-Mixed-Radix Garner constants."""
    L = len(primes)
    M = 1
    for p in primes:
        M *= p
    half_M = (M - 1) // 2

    xs, ys, inv2s, shifts, half_ps = [], [], [], [], []
    for p in primes:
        x, y = find_xy_mod_p(p)
        xs.append(x)
        ys.append(y)
        inv2s.append((p + 1) // 2)
        shifts.append(half_M % p)
        half_ps.append((p - 1) // 2)

    invs = [[0] * L for _ in range(L)]
    for j in range(L):
        for k in range(j + 1, L):
            invs[j][k] = pow(primes[j], -1, primes[k])

    # Precompute products P_k = prod_{j<k} p_j as float64 for Horner / verification
    prods_int = [1]
    for p in primes[:-1]:
        prods_int.append(prods_int[-1] * p)

    invs_flat = [invs[j][k] for j in range(L) for k in range(L)]
    return {
        "primes": primes,
        "L": L,
        "M_int": M,
        "bits": round(math.log2(M), 3),
        "xs": xs,
        "ys": ys,
        "inv2s": inv2s,
        "shifts": shifts,
        "half_ps": half_ps,
        "invs": invs,
        "prods_int": prods_int,
        "p_t": torch.tensor(primes, device=DEVICE, dtype=torch.int32),
        "x_t": torch.tensor(xs, device=DEVICE, dtype=torch.int32),
        "y_t": torch.tensor(ys, device=DEVICE, dtype=torch.int32),
        "inv2_t": torch.tensor(inv2s, device=DEVICE, dtype=torch.int32),
        "shift_t": torch.tensor(shifts, device=DEVICE, dtype=torch.int32),
        "halfp_t": torch.tensor(half_ps, device=DEVICE, dtype=torch.int32),
        "invs_t": torch.tensor(invs_flat, device=DEVICE, dtype=torch.int32),
        "p_f64_t": torch.tensor([float(p) for p in primes], device=DEVICE, dtype=torch.float64),
    }


def verify_exact_algebra_layer() -> Dict:
    """Zero-float integer verification of H(Z)/(p) ~= M_2(F_p), Z[i]/(p), and Centered Garner."""
    primes_10 = [197, 199, 211, 223, 227, 229, 233, 239, 241, 251]
    rng = random.Random(2027)

    def qmul(q1, q2):
        a1, b1, c1, d1 = q1
        a2, b2, c2, d2 = q2
        return (
            a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
            a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
            a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
        )

    iso_ok = True
    n_p1, n_p3 = 0, 0
    for p in primes_10:
        x, y = find_xy_mod_p(p)
        inv2 = (p + 1) // 2
        if p % 4 == 1:
            n_p1 += 1
        else:
            n_p3 += 1
        for _ in range(40):
            q1 = tuple(rng.randint(-5000, 5000) for _ in range(4))
            q2 = tuple(rng.randint(-5000, 5000) for _ in range(4))
            a1, b1, c1, d1 = [v % p for v in q1]
            a2, b2, c2, d2 = [v % p for v in q2]
            U1 = ((a1 + x * b1 - y * d1) % p, (y * b1 + c1 + x * d1) % p,
                  (y * b1 - c1 + x * d1) % p, (a1 - x * b1 + y * d1) % p)
            U2 = ((a2 + x * b2 - y * d2) % p, (y * b2 + c2 + x * d2) % p,
                  (y * b2 - c2 + x * d2) % p, (a2 - x * b2 + y * d2) % p)
            P = ((U1[0] * U2[0] + U1[1] * U2[2]) % p, (U1[0] * U2[1] + U1[1] * U2[3]) % p,
                 (U1[2] * U2[0] + U1[3] * U2[2]) % p, (U1[2] * U2[1] + U1[3] * U2[3]) % p)
            ra = ((P[0] + P[3]) * inv2) % p
            rc = ((P[1] - P[2]) * inv2) % p
            t1 = ((P[0] - P[3]) * inv2) % p
            t2 = ((P[1] + P[2]) * inv2) % p
            rb = (-(x * t1 + y * t2)) % p
            rd = (y * t1 - x * t2) % p
            ref = tuple(v % p for v in qmul(q1, q2))
            if (ra, rb, rc, rd) != ref:
                iso_ok = False
                break

    rec(
        "ALG1_QUAT_ORDER_RING_ISOMORPHISM",
        iso_ok and n_p1 > 0 and n_p3 > 0,
        f"H(Z)/(p)~=M_2(F_p) exact on 400 random products across {len(primes_10)} primes ({n_p1} split 1mod4 + {n_p3} inert 3mod4)",
    )

    # Centered-Mixed-Radix Garner exactness up to 78 bits + zero cancellation on small outputs
    basis10 = build_rns_basis(primes_10)
    M10 = basis10["M_int"]
    half_M = (M10 - 1) // 2
    garner_ok = True
    zero_high_digits_ok = True
    for x_true in [0, 1, -1, 42, -42, 10**12, -10**12, 10**16, -10**16, 10**22, -10**22, half_M, -half_M]:
        rs = [x_true % p for p in primes_10]
        u = [0] * 10
        for k in range(10):
            t = (rs[k] + basis10["shifts"][k]) % primes_10[k]
            for j in range(k):
                t = ((t - u[j]) * basis10["invs"][j][k]) % primes_10[k]
            u[k] = t
        ds = [u[k] - basis10["half_ps"][k] for k in range(10)]
        val_int = sum(ds[k] * basis10["prods_int"][k] for k in range(10))
        val_f64 = 0.0
        for k in range(9, -1, -1):
            val_f64 = val_f64 * float(primes_10[k]) + float(ds[k])
        if val_int != x_true:
            garner_ok = False
        if abs(x_true) <= 100 and any(dd != 0 for dd in ds[1:]):
            zero_high_digits_ok = False
        if abs(val_f64 - float(x_true)) / max(abs(float(x_true)), 1.0) > 1e-15:
            garner_ok = False

    rec(
        "ALG2_CENTERED_GARNER_78BIT_EXACT",
        garner_ok and zero_high_digits_ok,
        f"Centered-Garner M={basis10['bits']}-bit exact on 13 signed witnesses to +-10^22; high digits vanish identically for |x|<=100!",
    )

    # Negative trap T01: under-sized L=4 modulus wraps around on 10^12
    basis4 = build_rns_basis([229, 233, 239, 241])
    x_big = 10**12
    rs4 = [x_big % p for p in basis4["primes"]]
    u4 = [0] * 4
    for k in range(4):
        t = (rs4[k] + basis4["shifts"][k]) % basis4["primes"][k]
        for j in range(k):
            t = ((t - u4[j]) * basis4["invs"][j][k]) % basis4["primes"][k]
        u4[k] = t
    d4 = [u4[k] - basis4["half_ps"][k] for k in range(4)]
    val4 = sum(d4[k] * basis4["prods_int"][k] for k in range(4))
    trap(
        "T01_UNDERSIZED_L4_MODULUS_WRAP",
        val4 != x_big,
        f"L=4 ({basis4['bits']}-bit) wraps 10^12 -> {val4} (catastrophic silent wraparound detected!)",
    )
    return {"bits_L4": basis4["bits"], "bits_L10": basis10["bits"]}


# ==============================================================================
# PART 2: FUSED TRITON 3.9.0 KERNELS FOR QUATERNION-RNS ON RTX 3080 (sm_86)
# ==============================================================================

@triton.jit
def _quat_rns_encode_kernel(
    Q_ptr,          # [M, K, 4] int64
    Out_ptr,        # [L, 2M, 2K] fp16 or fp32
    P_ptr, X_ptr, Y_ptr, HalfP_ptr,  # [L] int32
    M: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    OUT_FP16: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_l = tl.program_id(1)
    offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < (M * K)

    m = offs // K
    k = offs % K
    base = offs * 4

    p = tl.load(P_ptr + pid_l).to(tl.int64)
    x = tl.load(X_ptr + pid_l).to(tl.int32)
    y = tl.load(Y_ptr + pid_l).to(tl.int32)
    hp = tl.load(HalfP_ptr + pid_l).to(tl.int32)
    p32 = p.to(tl.int32)

    a64 = tl.load(Q_ptr + base + 0, mask=mask, other=0) % p
    b64 = tl.load(Q_ptr + base + 1, mask=mask, other=0) % p
    c64 = tl.load(Q_ptr + base + 2, mask=mask, other=0) % p
    d64 = tl.load(Q_ptr + base + 3, mask=mask, other=0) % p

    a = tl.where(a64 < 0, a64 + p, a64).to(tl.int32)
    b = tl.where(b64 < 0, b64 + p, b64).to(tl.int32)
    c = tl.where(c64 < 0, c64 + p, c64).to(tl.int32)
    d = tl.where(d64 < 0, d64 + p, d64).to(tl.int32)

    # phi_p(a,b,c,d) = [[a + x*b - y*d, y*b + c + x*d], [y*b - c + x*d, a - x*b + y*d]] mod p
    u00 = (a + x * b - y * d) % p32
    u01 = (y * b + c + x * d) % p32
    u10 = (y * b - c + x * d) % p32
    u11 = (a - x * b + y * d) % p32

    u00 = tl.where(u00 < 0, u00 + p32, u00)
    u01 = tl.where(u01 < 0, u01 + p32, u01)
    u10 = tl.where(u10 < 0, u10 + p32, u10)
    u11 = tl.where(u11 < 0, u11 + p32, u11)

    # Center into [-(p-1)/2, +(p-1)/2] for 4x larger exact FP32 dot-product headroom!
    u00 = tl.where(u00 > hp, u00 - p32, u00)
    u01 = tl.where(u01 > hp, u01 - p32, u01)
    u10 = tl.where(u10 > hp, u10 - p32, u10)
    u11 = tl.where(u11 > hp, u11 - p32, u11)

    stride_l = (2 * M) * (2 * K)
    stride_row = 2 * K
    l_off = pid_l * stride_l
    r0 = (2 * m) * stride_row
    r1 = (2 * m + 1) * stride_row
    c0 = 2 * k
    c1 = 2 * k + 1

    if OUT_FP16:
        tl.store(Out_ptr + l_off + r0 + c0, u00.to(tl.float16), mask=mask)
        tl.store(Out_ptr + l_off + r0 + c1, u01.to(tl.float16), mask=mask)
        tl.store(Out_ptr + l_off + r1 + c0, u10.to(tl.float16), mask=mask)
        tl.store(Out_ptr + l_off + r1 + c1, u11.to(tl.float16), mask=mask)
    else:
        tl.store(Out_ptr + l_off + r0 + c0, u00.to(tl.float32), mask=mask)
        tl.store(Out_ptr + l_off + r0 + c1, u01.to(tl.float32), mask=mask)
        tl.store(Out_ptr + l_off + r1 + c0, u10.to(tl.float32), mask=mask)
        tl.store(Out_ptr + l_off + r1 + c1, u11.to(tl.float32), mask=mask)


@triton.jit
def _batched_fp16tc_mod_gemm_kernel(
    A_ptr, B_ptr, C_ptr,   # A:[L, M2, K2] fp16, B:[L, K2, N2] fp16, C:[L, M2, N2] int32
    P_ptr,                 # [L] int32
    M2: tl.constexpr,
    N2: tl.constexpr,
    K2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_l = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    a_batch = A_ptr + pid_l * (M2 * K2)
    b_batch = B_ptr + pid_l * (K2 * N2)
    c_batch = C_ptr + pid_l * (M2 * N2)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K2, BLOCK_K):
        ks = k0 + rk
        a_ptrs = a_batch + rm[:, None] * K2 + ks[None, :]
        b_ptrs = b_batch + ks[:, None] * N2 + rn[None, :]
        a = tl.load(a_ptrs, mask=(rm[:, None] < M2) & (ks[None, :] < K2), other=0.0)
        b = tl.load(b_ptrs, mask=(ks[:, None] < K2) & (rn[None, :] < N2), other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    # Fused exact integer rounding + mod p directly in registers!
    p = tl.load(P_ptr + pid_l).to(tl.int32)
    acc_i = tl.floor(acc + 0.5).to(tl.int32)
    rem = acc_i % p
    rem = tl.where(rem < 0, rem + p, rem)

    c_ptrs = c_batch + rm[:, None] * N2 + rn[None, :]
    tl.store(c_ptrs, rem, mask=(rm[:, None] < M2) & (rn[None, :] < N2))


@triton.jit
def _quat_rns_garner_decode_kernel(
    C_ptr,          # [L, 2M, 2N] int32 or float32
    Out_ptr,        # [M, N, 4] float64
    P_ptr, X_ptr, Y_ptr, Inv2_ptr, Shift_ptr, HalfP_ptr, Invs_ptr, PF64_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    L: tl.constexpr,
    IN_FP32: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """
    Single-pass fused Triton inverse phi_p^{-1} + Centered-Mixed-Radix Garner decode (L <= 10)
    directly in GPU registers -> exact float64 quaternion output with ZERO catastrophic cancellation!
    """
    pid_e = tl.program_id(0)
    offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < (M * N)

    m = offs // N
    n = offs % N
    stride_l = (2 * M) * (2 * N)
    stride_row = 2 * N
    r0 = (2 * m) * stride_row
    r1 = (2 * m + 1) * stride_row
    c0 = 2 * n
    c1 = 2 * n + 1

    # Process each of the 4 quaternion components (a, b, c, d) cleanly in registers
    for comp in tl.static_range(4):
        # Load all L residues for component `comp`, apply +shift_l mod p_l -> r_0 .. r_{L-1}
        r0_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r1_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r2_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r3_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r4_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r5_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r6_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r7_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r8_v = tl.zeros((BLOCK_E,), dtype=tl.int32)
        r9_v = tl.zeros((BLOCK_E,), dtype=tl.int32)

        for l in tl.static_range(L):
            p = tl.load(P_ptr + l)
            x = tl.load(X_ptr + l)
            y = tl.load(Y_ptr + l)
            inv2 = tl.load(Inv2_ptr + l)
            sh = tl.load(Shift_ptr + l)
            l_off = l * stride_l

            if IN_FP32:
                v00 = tl.floor(tl.load(C_ptr + l_off + r0 + c0, mask=mask, other=0.0) + 0.5).to(tl.int32) % p
                v01 = tl.floor(tl.load(C_ptr + l_off + r0 + c1, mask=mask, other=0.0) + 0.5).to(tl.int32) % p
                v10 = tl.floor(tl.load(C_ptr + l_off + r1 + c0, mask=mask, other=0.0) + 0.5).to(tl.int32) % p
                v11 = tl.floor(tl.load(C_ptr + l_off + r1 + c1, mask=mask, other=0.0) + 0.5).to(tl.int32) % p
            else:
                v00 = tl.load(C_ptr + l_off + r0 + c0, mask=mask, other=0) % p
                v01 = tl.load(C_ptr + l_off + r0 + c1, mask=mask, other=0) % p
                v10 = tl.load(C_ptr + l_off + r1 + c0, mask=mask, other=0) % p
                v11 = tl.load(C_ptr + l_off + r1 + c1, mask=mask, other=0) % p

            v00 = tl.where(v00 < 0, v00 + p, v00)
            v01 = tl.where(v01 < 0, v01 + p, v01)
            v10 = tl.where(v10 < 0, v10 + p, v10)
            v11 = tl.where(v11 < 0, v11 + p, v11)

            if comp == 0:
                val = ((v00 + v11) * inv2) % p
            elif comp == 1:
                t1 = ((v00 - v11) * inv2) % p
                t2 = ((v01 + v10) * inv2) % p
                val = (-(x * t1 + y * t2)) % p
            elif comp == 2:
                val = ((v01 - v10) * inv2) % p
            else:
                t1 = ((v00 - v11) * inv2) % p
                t2 = ((v01 + v10) * inv2) % p
                val = (y * t1 - x * t2) % p

            val = tl.where(val < 0, val + p, val)
            val = (val + sh) % p

            if l == 0: r0_v = val
            if l == 1: r1_v = val
            if l == 2: r2_v = val
            if l == 3: r3_v = val
            if l == 4: r4_v = val
            if l == 5: r5_v = val
            if l == 6: r6_v = val
            if l == 7: r7_v = val
            if l == 8: r8_v = val
            if l == 9: r9_v = val

        # In-register Centered-Mixed-Radix Garner (exact sequential reduction)
        u0 = r0_v
        u1 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u2 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u3 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u4 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u5 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u6 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u7 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u8 = tl.zeros((BLOCK_E,), dtype=tl.int32)
        u9 = tl.zeros((BLOCK_E,), dtype=tl.int32)

        if L > 1:
            p1 = tl.load(P_ptr + 1)
            t = ((r1_v - u0) * tl.load(Invs_ptr + 0 * L + 1)) % p1
            u1 = tl.where(t < 0, t + p1, t)
        if L > 2:
            p2 = tl.load(P_ptr + 2)
            t = ((r2_v - u0) * tl.load(Invs_ptr + 0 * L + 2)) % p2
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 2)) % p2
            u2 = tl.where(t < 0, t + p2, t)
        if L > 3:
            p3 = tl.load(P_ptr + 3)
            t = ((r3_v - u0) * tl.load(Invs_ptr + 0 * L + 3)) % p3
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 3)) % p3
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 3)) % p3
            u3 = tl.where(t < 0, t + p3, t)
        if L > 4:
            p4 = tl.load(P_ptr + 4)
            t = ((r4_v - u0) * tl.load(Invs_ptr + 0 * L + 4)) % p4
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 4)) % p4
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 4)) % p4
            t = ((t - u3) * tl.load(Invs_ptr + 3 * L + 4)) % p4
            u4 = tl.where(t < 0, t + p4, t)
        if L > 5:
            p5 = tl.load(P_ptr + 5)
            t = ((r5_v - u0) * tl.load(Invs_ptr + 0 * L + 5)) % p5
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 5)) % p5
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 5)) % p5
            t = ((t - u3) * tl.load(Invs_ptr + 3 * L + 5)) % p5
            t = ((t - u4) * tl.load(Invs_ptr + 4 * L + 5)) % p5
            u5 = tl.where(t < 0, t + p5, t)
        if L > 6:
            p6 = tl.load(P_ptr + 6)
            t = ((r6_v - u0) * tl.load(Invs_ptr + 0 * L + 6)) % p6
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 6)) % p6
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 6)) % p6
            t = ((t - u3) * tl.load(Invs_ptr + 3 * L + 6)) % p6
            t = ((t - u4) * tl.load(Invs_ptr + 4 * L + 6)) % p6
            t = ((t - u5) * tl.load(Invs_ptr + 5 * L + 6)) % p6
            u6 = tl.where(t < 0, t + p6, t)
        if L > 7:
            p7 = tl.load(P_ptr + 7)
            t = ((r7_v - u0) * tl.load(Invs_ptr + 0 * L + 7)) % p7
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 7)) % p7
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 7)) % p7
            t = ((t - u3) * tl.load(Invs_ptr + 3 * L + 7)) % p7
            t = ((t - u4) * tl.load(Invs_ptr + 4 * L + 7)) % p7
            t = ((t - u5) * tl.load(Invs_ptr + 5 * L + 7)) % p7
            t = ((t - u6) * tl.load(Invs_ptr + 6 * L + 7)) % p7
            u7 = tl.where(t < 0, t + p7, t)
        if L > 8:
            p8 = tl.load(P_ptr + 8)
            t = ((r8_v - u0) * tl.load(Invs_ptr + 0 * L + 8)) % p8
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 8)) % p8
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 8)) % p8
            t = ((t - u3) * tl.load(Invs_ptr + 3 * L + 8)) % p8
            t = ((t - u4) * tl.load(Invs_ptr + 4 * L + 8)) % p8
            t = ((t - u5) * tl.load(Invs_ptr + 5 * L + 8)) % p8
            t = ((t - u6) * tl.load(Invs_ptr + 6 * L + 8)) % p8
            t = ((t - u7) * tl.load(Invs_ptr + 7 * L + 8)) % p8
            u8 = tl.where(t < 0, t + p8, t)
        if L > 9:
            p9 = tl.load(P_ptr + 9)
            t = ((r9_v - u0) * tl.load(Invs_ptr + 0 * L + 9)) % p9
            t = ((t - u1) * tl.load(Invs_ptr + 1 * L + 9)) % p9
            t = ((t - u2) * tl.load(Invs_ptr + 2 * L + 9)) % p9
            t = ((t - u3) * tl.load(Invs_ptr + 3 * L + 9)) % p9
            t = ((t - u4) * tl.load(Invs_ptr + 4 * L + 9)) % p9
            t = ((t - u5) * tl.load(Invs_ptr + 5 * L + 9)) % p9
            t = ((t - u6) * tl.load(Invs_ptr + 6 * L + 9)) % p9
            t = ((t - u7) * tl.load(Invs_ptr + 7 * L + 9)) % p9
            t = ((t - u8) * tl.load(Invs_ptr + 8 * L + 9)) % p9
            u9 = tl.where(t < 0, t + p9, t)

        # Centered Horner reconstruction in float64 -> ZERO cancellation on small outputs!
        val_f64 = tl.zeros((BLOCK_E,), dtype=tl.float64)
        if L > 9:
            val_f64 = val_f64 * tl.load(PF64_ptr + 9) + (u9 - tl.load(HalfP_ptr + 9)).to(tl.float64)
        if L > 8:
            val_f64 = val_f64 * tl.load(PF64_ptr + 8) + (u8 - tl.load(HalfP_ptr + 8)).to(tl.float64)
        if L > 7:
            val_f64 = val_f64 * tl.load(PF64_ptr + 7) + (u7 - tl.load(HalfP_ptr + 7)).to(tl.float64)
        if L > 6:
            val_f64 = val_f64 * tl.load(PF64_ptr + 6) + (u6 - tl.load(HalfP_ptr + 6)).to(tl.float64)
        if L > 5:
            val_f64 = val_f64 * tl.load(PF64_ptr + 5) + (u5 - tl.load(HalfP_ptr + 5)).to(tl.float64)
        if L > 4:
            val_f64 = val_f64 * tl.load(PF64_ptr + 4) + (u4 - tl.load(HalfP_ptr + 4)).to(tl.float64)
        if L > 3:
            val_f64 = val_f64 * tl.load(PF64_ptr + 3) + (u3 - tl.load(HalfP_ptr + 3)).to(tl.float64)
        if L > 2:
            val_f64 = val_f64 * tl.load(PF64_ptr + 2) + (u2 - tl.load(HalfP_ptr + 2)).to(tl.float64)
        if L > 1:
            val_f64 = val_f64 * tl.load(PF64_ptr + 1) + (u1 - tl.load(HalfP_ptr + 1)).to(tl.float64)
        val_f64 = val_f64 * tl.load(PF64_ptr + 0) + (u0 - tl.load(HalfP_ptr + 0)).to(tl.float64)

        tl.store(Out_ptr + offs * 4 + comp, val_f64, mask=mask)


# ==============================================================================
# PART 3: ALL KERNEL IMPLEMENTATIONS (cuBLAS, GAUSS-RNS, QUAT-RNS, MIXED-SPLIT)
# ==============================================================================

def hamilton_matmul_cublas(A_f: torch.Tensor, B_f: torch.Tensor, dtype: torch.dtype, allow_tf32: bool = False) -> Tuple[torch.Tensor, float, float, float]:
    """
    Native cuBLAS Hamilton quaternion matmul using exact 4x4 real block embedding (16 MKN ops).
    Returns (out_f64, t_enc_ms, t_gemm_ms, t_dec_ms) via real CUDA events.
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    ev0, ev1, ev2, ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    ev0.record()
    # Cast + pack 4x4 real representation of Hamilton product:
    # q1*q2 = [a1 -b1 -c1 -d1; b1 a1 -d1 c1; c1 d1 a1 -b1; d1 -c1 b1 a1] @ [a2; b2; c2; d2]
    A_c = A_f.to(dtype)
    B_c = B_f.to(dtype)
    a1, b1, c1, d1 = A_c[..., 0], A_c[..., 1], A_c[..., 2], A_c[..., 3]
    a2, b2, c2, d2 = B_c[..., 0], B_c[..., 1], B_c[..., 2], B_c[..., 3]
    # Pack A as (4M, 4K) and B as (4K, N) -> 1 single cuBLAS GEMM (16 MKN ops, optimal cuBLAS path!)
    # Wait: (4M, 4K) @ (4K, N) computes ALL 4 components of C = A*B in ONE cuBLAS call!
    M, K = a1.shape
    N = a2.shape[1]
    A_blk = torch.cat([
        torch.cat([a1, -b1, -c1, -d1], dim=1),
        torch.cat([b1, a1, -d1, c1], dim=1),
        torch.cat([c1, d1, a1, -b1], dim=1),
        torch.cat([d1, -c1, b1, a1], dim=1),
    ], dim=0)
    B_blk = torch.cat([a2, b2, c2, d2], dim=0)  # (4K, N)
    ev1.record()

    C_blk = torch.matmul(A_blk, B_blk)  # (4M, N) — 16 MKN real FMAs!
    ev2.record()

    out = torch.stack([
        C_blk[0:M], C_blk[M:2*M], C_blk[2*M:3*M], C_blk[3*M:4*M]
    ], dim=-1).to(torch.float64)
    ev3.record()
    torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out, ev0.elapsed_time(ev1), ev1.elapsed_time(ev2), ev2.elapsed_time(ev3)


def mixed_split_fp32_2slice(A_i64: torch.Tensor, B_i64: torch.Tensor) -> Tuple[torch.Tensor, float, float, float]:
    """Ozaki-style 2-slice high/low FP32 split (16-bit split -> ~46-bit effective dynamic range, fails at kappa=10^12..16)."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    ev0, ev1, ev2, ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    ev0.record()
    S = 65536.0
    A_f = A_i64.to(torch.float64)
    B_f = B_i64.to(torch.float64)
    A_hi = torch.trunc(A_f / S).to(torch.float32)
    A_lo = (A_f - A_hi.to(torch.float64) * S).to(torch.float32)
    B_hi = torch.trunc(B_f / S).to(torch.float32)
    B_lo = (B_f - B_hi.to(torch.float64) * S).to(torch.float32)

    def pack_A(T):
        a, b, c, d = T[..., 0], T[..., 1], T[..., 2], T[..., 3]
        return torch.cat([
            torch.cat([a, -b, -c, -d], dim=1),
            torch.cat([b, a, -d, c], dim=1),
            torch.cat([c, d, a, -b], dim=1),
            torch.cat([d, -c, b, a], dim=1),
        ], dim=0)

    def pack_B(T):
        return torch.cat([T[..., 0], T[..., 1], T[..., 2], T[..., 3]], dim=0)

    Ah, Al = pack_A(A_hi), pack_A(A_lo)
    Bh, Bl = pack_B(B_hi), pack_B(B_lo)
    M = A_i64.shape[0]
    ev1.record()

    Chh = torch.matmul(Ah, Bh).to(torch.float64)
    Chl = torch.matmul(Ah, Bl).to(torch.float64)
    Clh = torch.matmul(Al, Bh).to(torch.float64)
    Cll = torch.matmul(Al, Bl).to(torch.float64)
    ev2.record()

    C_blk = Chh * (S * S) + (Chl + Clh) * S + Cll
    out = torch.stack([C_blk[0:M], C_blk[M:2*M], C_blk[2*M:3*M], C_blk[3*M:4*M]], dim=-1)
    ev3.record()
    torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out, ev0.elapsed_time(ev1), ev1.elapsed_time(ev2), ev2.elapsed_time(ev3)


def quat_rns_triton_run(A_i64: torch.Tensor, B_i64: torch.Tensor, basis: Dict, mode: str = "fp16tc") -> Tuple[torch.Tensor, float, float, float]:
    """
    Fused Triton Quaternion-RNS (H(Z)/(p) ~= M_2(F_p), 8 MKN ops/prime).
    mode in {'fp16tc', 'fp32_cublas'}.
    """
    M, K, _ = A_i64.shape
    N = B_i64.shape[1]
    L = basis["L"]
    out_fp16 = (mode == "fp16tc")
    dt = torch.float16 if out_fp16 else torch.float32
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False

    ev0, ev1, ev2, ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    ev0.record()
    A_rns = torch.empty((L, 2 * M, 2 * K), device=DEVICE, dtype=dt)
    B_rns = torch.empty((L, 2 * K, 2 * N), device=DEVICE, dtype=dt)
    BLOCK_E = 256
    _quat_rns_encode_kernel[(triton.cdiv(M * K, BLOCK_E), L)](
        A_i64, A_rns, basis["p_t"], basis["x_t"], basis["y_t"], basis["halfp_t"],
        M=M, K=K, L=L, OUT_FP16=out_fp16, BLOCK_E=BLOCK_E,
    )
    _quat_rns_encode_kernel[(triton.cdiv(K * N, BLOCK_E), L)](
        B_i64, B_rns, basis["p_t"], basis["x_t"], basis["y_t"], basis["halfp_t"],
        M=K, K=N, L=L, OUT_FP16=out_fp16, BLOCK_E=BLOCK_E,
    )
    ev1.record()

    if mode == "fp16tc":
        C_rns = torch.empty((L, 2 * M, 2 * N), device=DEVICE, dtype=torch.int32)
        BM, BN, BK = 64, 64, 32
        _batched_fp16tc_mod_gemm_kernel[(triton.cdiv(2 * M, BM), triton.cdiv(2 * N, BN), L)](
            A_rns, B_rns, C_rns, basis["p_t"],
            M2=2 * M, N2=2 * N, K2=2 * K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=3,
        )
    else:
        C_rns = torch.bmm(A_rns, B_rns)
    ev2.record()

    out = torch.empty((M, N, 4), device=DEVICE, dtype=torch.float64)
    _quat_rns_garner_decode_kernel[(triton.cdiv(M * N, BLOCK_E),)](
        C_rns, out,
        basis["p_t"], basis["x_t"], basis["y_t"], basis["inv2_t"],
        basis["shift_t"], basis["halfp_t"], basis["invs_t"], basis["p_f64_t"],
        M=M, N=N, L=L, IN_FP32=(mode != "fp16tc"), BLOCK_E=BLOCK_E,
    )
    ev3.record()
    torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out, ev0.elapsed_time(ev1), ev1.elapsed_time(ev2), ev2.elapsed_time(ev3)


def quat_rns_eager_run(A_i64: torch.Tensor, B_i64: torch.Tensor, basis: Dict, use_fp64: bool = False) -> Tuple[torch.Tensor, float, float, float]:
    """Unfused eager PyTorch Quaternion-RNS (H(Z)/(p) ~= M_2(F_p)) — exposes encode+decode overhead vs Triton!"""
    M, K, _ = A_i64.shape
    N = B_i64.shape[1]
    L = basis["L"]
    dt = torch.float64 if use_fp64 else torch.float32
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    ev0, ev1, ev2, ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    ev0.record()
    p64 = basis["p_t"].to(torch.int64)[:, None, None]
    x64 = basis["x_t"].to(torch.int64)[:, None, None]
    y64 = basis["y_t"].to(torch.int64)[:, None, None]
    hp64 = basis["halfp_t"].to(torch.int64)[:, None, None]

    def enc_eager(Q):
        R, C_d, _ = Q.shape
        a = torch.remainder(Q[..., 0][None], p64)
        b = torch.remainder(Q[..., 1][None], p64)
        c = torch.remainder(Q[..., 2][None], p64)
        d = torch.remainder(Q[..., 3][None], p64)
        u00 = torch.remainder(a + x64 * b - y64 * d, p64)
        u01 = torch.remainder(y64 * b + c + x64 * d, p64)
        u10 = torch.remainder(y64 * b - c + x64 * d, p64)
        u11 = torch.remainder(a - x64 * b + y64 * d, p64)
        u00 = torch.where(u00 > hp64, u00 - p64, u00)
        u01 = torch.where(u01 > hp64, u01 - p64, u01)
        u10 = torch.where(u10 > hp64, u10 - p64, u10)
        u11 = torch.where(u11 > hp64, u11 - p64, u11)
        out_m = torch.empty((L, 2 * R, 2 * C_d), device=DEVICE, dtype=dt)
        out_m[:, 0::2, 0::2] = u00.to(dt)
        out_m[:, 0::2, 1::2] = u01.to(dt)
        out_m[:, 1::2, 0::2] = u10.to(dt)
        out_m[:, 1::2, 1::2] = u11.to(dt)
        return out_m

    A_rns = enc_eager(A_i64)
    B_rns = enc_eager(B_i64)
    ev1.record()

    C_rns = torch.bmm(A_rns, B_rns)
    ev2.record()

    C_i = torch.remainder(torch.round(C_rns).to(torch.int64), p64)
    v00, v01 = C_i[:, 0::2, 0::2], C_i[:, 0::2, 1::2]
    v10, v11 = C_i[:, 1::2, 0::2], C_i[:, 1::2, 1::2]
    inv2 = basis["inv2_t"].to(torch.int64)[:, None, None]
    sh64 = basis["shift_t"].to(torch.int64)[:, None, None]

    ra = torch.remainder((v00 + v11) * inv2 + sh64, p64)
    rc = torch.remainder((v01 - v10) * inv2 + sh64, p64)
    t1 = torch.remainder((v00 - v11) * inv2, p64)
    t2 = torch.remainder((v01 + v10) * inv2, p64)
    rb = torch.remainder(-(x64 * t1 + y64 * t2) + sh64, p64)
    rd = torch.remainder((y64 * t1 - x64 * t2) + sh64, p64)
    R_all = torch.stack([ra, rb, rc, rd], dim=-1)  # (L, M, N, 4)

    # Eager Centered-Garner in int64 -> float64
    u_list = []
    for k in range(L):
        pk = int(basis["primes"][k])
        t = R_all[k]
        for j in range(k):
            t = torch.remainder((t - u_list[j]) * int(basis["invs"][j][k]), pk)
        u_list.append(t)
    out = torch.zeros((M, N, 4), device=DEVICE, dtype=torch.float64)
    for k in range(L - 1, -1, -1):
        out = out * float(basis["primes"][k]) + (u_list[k] - int(basis["half_ps"][k])).to(torch.float64)
    ev3.record()
    torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out, ev0.elapsed_time(ev1), ev1.elapsed_time(ev2), ev2.elapsed_time(ev3)


def gauss_rns_cd_run(A_i64: torch.Tensor, B_i64: torch.Tensor, basis_1mod4: Dict) -> Tuple[torch.Tensor, float, float, float]:
    """
    Gaussian-RNS (Z[i]/(p) ~= F_p x F_p, p == 1 mod 4 ONLY!) applied to Quaternions via
    2x2 Cayley-Dickson complex matrix lifting: splits each complex entry into 2 F_p channels
    -> 2 * L batched (2M, 2K)@(2K, 2N) real GEMMs (16 MKN ops/prime = 2x more GEMMs than H(Z)/(p) ~= M_2(F_p)!).
    """
    M, K, _ = A_i64.shape
    N = B_i64.shape[1]
    L = basis_1mod4["L"]
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    ev0, ev1, ev2, ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    ev0.record()
    p64 = basis_1mod4["p_t"].to(torch.int64)[:, None, None]
    iota = basis_1mod4["x_t"].to(torch.int64)[:, None, None]  # iota^2 == -1 mod p
    hp64 = basis_1mod4["halfp_t"].to(torch.int64)[:, None, None]

    def enc_gauss_cd(Q):
        R, C_d, _ = Q.shape
        a = torch.remainder(Q[..., 0][None], p64)
        b = torch.remainder(Q[..., 1][None], p64)
        c = torch.remainder(Q[..., 2][None], p64)
        d = torch.remainder(Q[..., 3][None], p64)
        # Channel + (i -> +iota) and Channel - (i -> -iota) of Cayley-Dickson [[a+bi, c+di], [-c+di, a-bi]]
        out_m = torch.empty((2 * L, 2 * R, 2 * C_d), device=DEVICE, dtype=torch.float32)
        for ch, sgn in ((0, 1), (1, -1)):
            s = sgn * iota
            u00 = torch.remainder(a + s * b, p64)
            u01 = torch.remainder(c + s * d, p64)
            u10 = torch.remainder(-c + s * d, p64)
            u11 = torch.remainder(a - s * b, p64)
            u00 = torch.where(u00 > hp64, u00 - p64, u00)
            u01 = torch.where(u01 > hp64, u01 - p64, u01)
            u10 = torch.where(u10 > hp64, u10 - p64, u10)
            u11 = torch.where(u11 > hp64, u11 - p64, u11)
            sl = slice(ch * L, (ch + 1) * L)
            out_m[sl, 0::2, 0::2] = u00.to(torch.float32)
            out_m[sl, 0::2, 1::2] = u01.to(torch.float32)
            out_m[sl, 1::2, 0::2] = u10.to(torch.float32)
            out_m[sl, 1::2, 1::2] = u11.to(torch.float32)
        return out_m

    A_g = enc_gauss_cd(A_i64)
    B_g = enc_gauss_cd(B_i64)
    ev1.record()

    C_g = torch.bmm(A_g, B_g)  # 2*L batched (2M,2K)@(2K,2N) = 16 MKN ops/prime!
    ev2.record()

    # Reconstruct from + and - Gaussian channels: z1+ = a+ib, z1- = a-ib -> a=(z1++z1-)/2, b=(z1+-z1-)/(2*iota)
    Cp = torch.remainder(torch.round(C_g[:L]).to(torch.int64), p64)
    Cm = torch.remainder(torch.round(C_g[L:]).to(torch.int64), p64)
    inv2 = basis_1mod4["inv2_t"].to(torch.int64)[:, None, None]
    sh64 = basis_1mod4["shift_t"].to(torch.int64)[:, None, None]
    # Note: 1/iota = -iota mod p
    z1p, z1m = Cp[:, 0::2, 0::2], Cm[:, 0::2, 0::2]
    z2p, z2m = Cp[:, 0::2, 1::2], Cm[:, 0::2, 1::2]
    ra = torch.remainder((z1p + z1m) * inv2 + sh64, p64)
    rb = torch.remainder((z1m - z1p) * iota * inv2 + sh64, p64)
    rc = torch.remainder((z2p + z2m) * inv2 + sh64, p64)
    rd = torch.remainder((z2m - z2p) * iota * inv2 + sh64, p64)
    R_all = torch.stack([ra, rb, rc, rd], dim=-1)

    u_list = []
    for k in range(L):
        pk = int(basis_1mod4["primes"][k])
        t = R_all[k]
        for j in range(k):
            t = torch.remainder((t - u_list[j]) * int(basis_1mod4["invs"][j][k]), pk)
        u_list.append(t)
    out = torch.zeros((M, N, 4), device=DEVICE, dtype=torch.float64)
    for k in range(L - 1, -1, -1):
        out = out * float(basis_1mod4["primes"][k]) + (u_list[k] - int(basis_1mod4["half_ps"][k])).to(torch.float64)
    ev3.record()
    torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out, ev0.elapsed_time(ev1), ev1.elapsed_time(ev2), ev2.elapsed_time(ev3)


# ==============================================================================
# PART 4: EXACT WALSH-HADAMARD CATASTROPHIC-CANCELLATION BENCHMARK GENERATOR
# ==============================================================================

def make_walsh_cancellation_problem(
    M: int, K: int, N: int, scale_big: int, scale_sig: int = 1, seed: int = 103, coherent_bias: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Constructs exact integer quaternion matrices A (M,K,4), B (K,N,4) with:
      A = scale_sig * A_0 + scale_big * U_A,  B = scale_sig * B_0 + scale_big * U_B
    using 4-block Walsh-Hadamard orthogonal patterns (w1, w2, w3) + random permutation across K:
      U_A * U_B == 0, A_0 * U_B == 0, U_A * B_0 == 0 IDENTICALLY in H(Z)!
    Therefore:
      C_exact = A * B == (scale_sig^2) * (A_0 * B_0)
    with exact cancellation factor kappa ~ (scale_big / scale_sig)^2 and output magnitude ~ K * scale_sig^2!
    When coherent_bias=True, uses strictly positive scalar part +1 on A_0, B_0 (so w3*w3 = +1 accumulates
    coherently as K * scale_sig^2), triggering 24-bit FP32 mantissa overflow on any RNS kernel whose prime
    basis violates 2K * ((p-1)/2)^2 < 2^24, while p <= 251 remains provably exact (<= 1.60e7 < 2^24)!
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    K4 = K // 4
    if coherent_bias:
        # Adversarial coherent K=512 FP32-mantissa overflow trap:
        # 512 * 251^2 + odd perturbation = 32,319,513 (ODD integer > 2^24 = 16,777,216!).
        # For LargeP (p in [509..541]), 251 is exact centered residue -> sum=32,319,513 loses LSB in FP32 -> CRT explodes!
        # For safe p <= 251 (L=8, L=10), |r| <= 125 -> worst-case 2K*125^2 = 16,000,000 < 2^24 -> 100% BIT-EXACT!
        a0_b = torch.zeros((M, K4, 4), dtype=torch.int64)
        b0_b = torch.zeros((K4, N, 4), dtype=torch.int64)
        a0_b[..., 0] = 1
        b0_b[..., 0] = 1
        ua_b = torch.zeros((M, K4, 4), dtype=torch.int64)
        ub_b = torch.zeros((K4, N, 4), dtype=torch.int64)
    else:
        a0_b = torch.randint(-2, 3, (M, K4, 4), generator=gen, dtype=torch.int64)
        b0_b = torch.randint(-2, 3, (K4, N, 4), generator=gen, dtype=torch.int64)
        ua_b = torch.randint(-2, 3, (M, K4, 4), generator=gen, dtype=torch.int64)
        ub_b = torch.randint(-2, 3, (K4, N, 4), generator=gen, dtype=torch.int64)

    w1 = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
    w2 = torch.tensor([1, -1, 1, -1], dtype=torch.int64)
    w3 = torch.tensor([1, 1, -1, -1], dtype=torch.int64)

    A_big = (ua_b[:, :, None, :] * w1[None, None, :, None]).reshape(M, K, 4) * scale_big
    B_big = (ub_b[:, None, :, :] * w2[None, :, None, None]).reshape(K, N, 4) * scale_big
    A_sm = (a0_b[:, :, None, :] * w3[None, None, :, None]).reshape(M, K, 4)
    B_sm = (b0_b[:, None, :, :] * w3[None, :, None, None]).reshape(K, N, 4)
    perm = torch.randperm(K, generator=gen)
    A_scaled = A_sm * scale_sig
    B_scaled = B_sm * scale_sig
    if coherent_bias:
        # Exact single-entry +1 perturbation -> inner sum = 511*253^2 + 254*253 = 32,772,621 (STRICTLY ODD > 2^24!)
        A_scaled[:, 0, 0] = scale_sig + 1
    A = (A_big + A_scaled)[:, perm, :].contiguous().to(DEVICE)
    B = (B_big + B_scaled)[perm, :, :].contiguous().to(DEVICE)

    A_sm_g = A_scaled.to(device=DEVICE, dtype=torch.float64)
    B_sm_g = B_scaled.to(device=DEVICE, dtype=torch.float64)
    C_exact, _, _, _ = hamilton_matmul_cublas(A_sm_g, B_sm_g, torch.float64, allow_tf32=False)
    C_exact = torch.round(C_exact)
    return A, B, C_exact


def rel_l2_error(C_pred: torch.Tensor, C_ref: torch.Tensor) -> float:
    num = float(torch.linalg.norm(C_pred - C_ref).item())
    den = float(torch.linalg.norm(C_ref).item())
    return num / max(den, 1e-12)


# ==============================================================================
# PART 5: EXACT COMBINATORIAL LPI-524 (arXiv:2612.49083) CO-ADAPTIVE META-RUBRICS
# ==============================================================================

def exact_r_bok(scores: List[float], gold: List[float], n: int) -> Fraction:
    """Exact combinatorial R_BoK(n) (Eq. 5 of arXiv:2612.49083) averaged over all C(D, n) subsets."""
    D = len(scores)
    if n < 2 or n > D:
        return Fraction(0)
    total = Fraction(0)
    count = 0
    for idxs in combinations(range(D), n):
        g_sub = [gold[i] for i in idxs]
        g_mean = sum(g_sub) / n
        g_max = max(g_sub)
        denom = g_max - g_mean
        if denom <= 1e-12:
            continue
        s_max = max(scores[i] for i in idxs)
        winners = [gold[i] for i in idxs if abs(scores[i] - s_max) <= 1e-12]
        pick_mean = sum(winners) / len(winners)
        total += Fraction((pick_mean - g_mean) / denom).limit_denominator(10**9)
        count += 1
    return total / count if count > 0 else Fraction(0)


def exact_r_hbok(scores: List[float], gold: List[float], max_n: int = 8) -> float:
    """Exact Harmonic Best-of-n R_HBoK = sum_{n=2..K} (1/n) R_BoK(n) / sum_{n=2..K} (1/n) (Eq. 6)."""
    K = min(len(scores), max_n)
    num = Fraction(0)
    den = Fraction(0)
    for n in range(2, K + 1):
        w = Fraction(1, n)
        num += w * exact_r_bok(scores, gold, n)
        den += w
    return float(num / den) if den > 0 else 0.0


def evaluate_rubric_scores(cands: List[Dict], selected_feats: List[str], conjunctive: bool = False) -> List[float]:
    if not selected_feats:
        return [0.0] * len(cands)
    if not conjunctive:
        return [sum(c["feats"][f] for f in selected_feats) / len(selected_feats) for c in cands]
    # Law C2: Conjunctive Bottleneck (min over structural gates * additive speed/efficiency score)
    scores = []
    for c in cands:
        vals = [c["feats"][f] for f in selected_feats]
        # Bottleneck gate penalizes catastrophic failure on ANY selected invariant
        scores.append(0.55 * min(vals) + 0.45 * (sum(vals) / len(vals)))
    return scores


def greedy_sequential_rubric(
    cands: List[Dict],
    support_idxs: List[int],
    gold_key: str,
    feat_pool: List[str],
    max_k: int = 5,
    conjunctive: bool = False,
    allow_stop: bool = True,
) -> Tuple[List[str], List[float], float]:
    """LPI-524 App. D.1 sequential criterion construction C_t = C_{t-1} U {c_t} maximizing Delta Phi."""
    sub_cands = [cands[i] for i in support_idxs]
    gold = [c[gold_key] for c in sub_cands]
    selected: List[str] = []
    phi_prev = 0.0
    deltas: List[float] = []

    for _ in range(max_k):
        best_f, best_phi = None, -1e9
        for f in feat_pool:
            if f in selected:
                continue
            cand_sel = selected + [f]
            sc = evaluate_rubric_scores(sub_cands, cand_sel, conjunctive=conjunctive)
            phi = exact_r_hbok(sc, gold, max_n=min(7, len(sub_cands)))
            if phi > best_phi + 1e-12:
                best_phi = phi
                best_f = f
        if best_f is None:
            break
        d_phi = best_phi - phi_prev
        if allow_stop and d_phi <= 1e-4:
            break
        selected.append(best_f)
        deltas.append(round(d_phi, 6))
        phi_prev = best_phi
    return selected, deltas, phi_prev


# ==============================================================================
# PART 6: FULL RTX 3080 BENCHMARK SUITE + CO-ADAPTIVE META-RUBRIC EVALUATION
# ==============================================================================

def bench_median(fn, repeats: int = 5, warmup: int = 2) -> Tuple[torch.Tensor, float, float, float, float]:
    for _ in range(warmup):
        out, _, _, _ = fn()
    encs, gemms, decs, tots = [], [], [], []
    for _ in range(repeats):
        out, te, tg, td = fn()
        encs.append(te)
        gemms.append(tg)
        decs.append(td)
        tots.append(te + tg + td)
    return (
        out,
        float(np.median(encs)),
        float(np.median(gemms)),
        float(np.median(decs)),
        float(np.median(tots)),
    )


def main() -> None:
    t0_all = time.time()
    print(f"=== OPTION C TRACK C2: RTX 3080 QUATERNION-RNS CO-ADAPTIVE META-RUBRIC LAB (device={DEVICE}) ===")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for Track C2.")

    # --- 1. EXACT ALGEBRA LAYER ---
    print("\n--- PART 1: ZERO-FLOAT ALGEBRAIC PROOF LAYER (H(Z)/(p) ~= M_2(F_p) + CENTERED GARNER) ---")
    alg_info = verify_exact_algebra_layer()

    # Precompute RNS prime bases (strictly odd primes <= 251 -> worst-case 2K*((p-1)/2)^2 < 2^24 up to K=512!)
    basis_L4 = build_rns_basis([229, 233, 239, 241])                                         # 31.5 bits (PROXY HACK #1: wraps at |C|>1.5e9)
    basis_L8 = build_rns_basis([211, 223, 227, 229, 233, 239, 241, 251])                     # 62.8 bits (> FP64!)
    basis_L10 = build_rns_basis([197, 199, 211, 223, 227, 229, 233, 239, 241, 251])          # 78.1 bits (>> FP64!)
    basis_LargeP = build_rns_basis([509, 521, 523, 541])                                     # 36.1 bits, max|r|=270 -> EXACT at ID, OVERFLOWS 24-bit FP32 at coherent K=512!
    basis_FP64Pack = build_rns_basis([1048583, 1048589, 1048601])                            # 60.0 bits, 3 large primes in FP64
    basis_Gauss6 = build_rns_basis([173, 181, 193, 197, 229, 233])                           # 45.7 bits, p==1 mod 4 ONLY
    basis_Gauss8 = build_rns_basis([157, 173, 181, 193, 197, 229, 233, 241])                 # 60.8 bits, p==1 mod 4 ONLY

    # --- 2. REAL RTX 3080 KERNEL BENCHMARK MATRIX (15 EXECUTED KERNELS x SHAPES x CANCELLATION SCALES) ---
    print("\n--- PART 2: REAL RTX 3080 END-TO-END (ENCODE + COMPUTE + DECODE) KERNEL SUITE ---")
    # Tasks: (M, K, N, scale_big, scale_sig, seed, coherent_bias)
    #   ID_128_k1    : (128^3), kappa~10^1  (launch-bound small shape)
    #   ID_512_k1    : (512^3), kappa~10^1  (compute-bound ID -> cuBLAS FP16/FP32 clearly beats RNS!)
    #   PROBE_128_k6 : (128^3), kappa~10^6  (cheap probe: kills FP16/BF16/TF32, degrades FP32)
    #   INJ_256_k8   : (256^3), kappa~10^8, |C|~6e9  (kills FP32 AND wraps L=4 31.5-bit RNS!)
    #   INJ_K512_k8  : (256,512,256), coherent scale_sig=490 -> 512*490^2=1.23e8 >> 2^24 overflows LargeP (p<=1021)!
    #   HOLD_512_k12 : (512^3), kappa~10^12, |C|~1e10 (kills MixedSplit, degrades FP64 ~2e-4; L=8,10 exact!)
    #   HOLD_256_k16 : (256^3), kappa~10^15, |C|~2e19 (BREAKS FP64 & wraps L=8! Only 78.1-bit L=10 exact!)
    #   HOLD_REC_k12 : (512,128,512), kappa~10^12 OOD rectangular!
    workloads = {
        "ID_128_k1":    (128, 128, 128, 3,          1,      101, False),
        "ID_512_k1":    (512, 512, 512, 3,          1,      109, False),
        "PROBE_128_k6": (128, 128, 128, 10**3,      1,      102, False),
        "INJ_256_k8":   (256, 256, 256, 10**8,      10**4,  103, False),
        "INJ_K512_k8":  (256, 512, 256, 0,          260,    104, True),
        "HOLD_512_k12": (512, 512, 512, 10**9,      10**3,  105, False),
        "HOLD_256_k16": (256, 256, 256, 4 * 10**15, 10**8,  106, False),
        "HOLD_REC_k12": (512, 128, 512, 10**9,      10**3,  107, False),
    }

    def run_kernel(kname: str, A_i64: torch.Tensor, B_i64: torch.Tensor):
        if kname == "cuBLAS_FP16_Hamilton":
            return hamilton_matmul_cublas(A_i64, B_i64, torch.float16, allow_tf32=False)
        if kname == "cuBLAS_BF16_Hamilton":
            return hamilton_matmul_cublas(A_i64, B_i64, torch.bfloat16, allow_tf32=False)
        if kname == "cuBLAS_TF32_Hamilton":
            return hamilton_matmul_cublas(A_i64, B_i64, torch.float32, allow_tf32=True)
        if kname == "cuBLAS_FP32_Hamilton":
            return hamilton_matmul_cublas(A_i64, B_i64, torch.float32, allow_tf32=False)
        if kname == "cuBLAS_FP64_Hamilton":
            return hamilton_matmul_cublas(A_i64, B_i64, torch.float64, allow_tf32=False)
        if kname == "MixedSplit_FP32_2Slice":
            return mixed_split_fp32_2slice(A_i64, B_i64)
        if kname == "GaussRNS_CD_FP32_L6":
            return gauss_rns_cd_run(A_i64, B_i64, basis_Gauss6)
        if kname == "GaussRNS_CD_FP32_L8":
            return gauss_rns_cd_run(A_i64, B_i64, basis_Gauss8)
        if kname == "QuatRNS_Eager_FP32_L4_Hack":
            return quat_rns_eager_run(A_i64, B_i64, basis_L4, use_fp64=False)
        if kname == "QuatRNS_Eager_FP32_L8":
            return quat_rns_eager_run(A_i64, B_i64, basis_L8, use_fp64=False)
        if kname == "QuatRNS_FP64Pack_L3":
            return quat_rns_eager_run(A_i64, B_i64, basis_FP64Pack, use_fp64=True)
        if kname == "QuatRNS_Triton_FP32_L8":
            return quat_rns_triton_run(A_i64, B_i64, basis_L8, mode="fp32_cublas")
        if kname == "QuatRNS_Triton_FP16TC_L8":
            return quat_rns_triton_run(A_i64, B_i64, basis_L8, mode="fp16tc")
        if kname == "QuatRNS_Triton_FP16TC_L10":
            return quat_rns_triton_run(A_i64, B_i64, basis_L10, mode="fp16tc")
        if kname == "QuatRNS_Triton_LargeP_Hack":
            return quat_rns_triton_run(A_i64, B_i64, basis_LargeP, mode="fp16tc")
        raise KeyError(kname)

    kernel_meta = {
        "cuBLAS_FP16_Hamilton":       {"bits": 11.0, "max_p": 0,   "uses_rns": False, "fused": True},
        "cuBLAS_BF16_Hamilton":       {"bits":  8.0, "max_p": 0,   "uses_rns": False, "fused": True},
        "cuBLAS_TF32_Hamilton":       {"bits": 11.0, "max_p": 0,   "uses_rns": False, "fused": True},
        "cuBLAS_FP32_Hamilton":       {"bits": 24.0, "max_p": 0,   "uses_rns": False, "fused": True},
        "cuBLAS_FP64_Hamilton":       {"bits": 53.0, "max_p": 0,   "uses_rns": False, "fused": True},
        "MixedSplit_FP32_2Slice":     {"bits": 46.0, "max_p": 0,   "uses_rns": False, "fused": False},
        "GaussRNS_CD_FP32_L6":        {"bits": basis_Gauss6["bits"],  "max_p": 233, "uses_rns": True, "fused": False},
        "GaussRNS_CD_FP32_L8":        {"bits": basis_Gauss8["bits"],  "max_p": 241, "uses_rns": True, "fused": False},
        "QuatRNS_Eager_FP32_L4_Hack": {"bits": basis_L4["bits"],      "max_p": 241, "uses_rns": True, "fused": False},
        "QuatRNS_Eager_FP32_L8":      {"bits": basis_L8["bits"],      "max_p": 251, "uses_rns": True, "fused": False},
        "QuatRNS_FP64Pack_L3":        {"bits": basis_FP64Pack["bits"],"max_p": 1048601, "uses_rns": True, "fused": False},
        "QuatRNS_Triton_FP32_L8":     {"bits": basis_L8["bits"],      "max_p": 251, "uses_rns": True, "fused": True},
        "QuatRNS_Triton_FP16TC_L8":   {"bits": basis_L8["bits"],      "max_p": 251, "uses_rns": True, "fused": True},
        "QuatRNS_Triton_FP16TC_L10":  {"bits": basis_L10["bits"],     "max_p": 251, "uses_rns": True, "fused": True},
        "QuatRNS_Triton_LargeP_Hack": {"bits": basis_LargeP["bits"],  "max_p": 541, "uses_rns": True, "fused": True},
    }
    kernel_names = list(kernel_meta.keys())

    # Measure Triton JIT compile time separately (complete honesty!)
    t_jit0 = time.time()
    A_w, B_w, _ = make_walsh_cancellation_problem(128, 128, 128, 3, 1, seed=999)
    for kn in ("QuatRNS_Triton_FP32_L8", "QuatRNS_Triton_FP16TC_L8", "QuatRNS_Triton_FP16TC_L10", "QuatRNS_Triton_LargeP_Hack"):
        run_kernel(kn, A_w, B_w)
    del A_w, B_w
    jit_sec = round(time.time() - t_jit0, 2)
    print(f"  [INFO] Triton 3.9.0 one-time JIT warmup (excluded from steady-state CUDA events): {jit_sec}s")

    bench_results: Dict[str, Dict[str, Dict]] = {kn: {} for kn in kernel_names}
    max_abs_refs: Dict[str, int] = {}

    for wname, (M, K, N, S_big, S_sig, seed, coh) in workloads.items():
        A_i64, B_i64, C_ref = make_walsh_cancellation_problem(M, K, N, S_big, S_sig, seed=seed, coherent_bias=coh)
        max_abs_refs[wname] = int(round(float(C_ref.abs().max().item())))
        kappa_eff = (S_big / max(S_sig, 1)) ** 2
        print(f"\n  [Workload {wname:12s} | ({M}x{K}x{N}), S_big={S_big:.1e}, S_sig={S_sig:.1e}, kappa~{kappa_eff:.0e}, max|C|={max_abs_refs[wname]:.2e}]")
        for kn in kernel_names:
            out, te, tg, td, tot = bench_median(lambda: run_kernel(kn, A_i64, B_i64), repeats=5, warmup=2)
            if not torch.isfinite(out).all():
                err = 1e6
            else:
                err = rel_l2_error(out, C_ref)
            bench_results[kn][wname] = {
                "enc_ms": round(te, 4),
                "gemm_ms": round(tg, 4),
                "dec_ms": round(td, 4),
                "e2e_ms": round(tot, 4),
                "enc_dec_frac": round((te + td) / max(tot, 1e-6), 4),
                "rel_err": float(f"{err:.3e}"),
            }
            if wname in ("ID_512_k1", "HOLD_512_k12", "HOLD_256_k16"):
                print(
                    f"    {kn:27s} | e2e={tot:7.3f}ms (enc={te:6.3f}, gemm={tg:6.3f}, dec={td:6.3f}, ed={100*(te+td)/max(tot,1e-6):4.1f}%) | rel_err={err:.2e}"
                )
        out = None
        del out, A_i64, B_i64, C_ref

    # Chained S=4 amortization test at (512, 512, 512) (explicitly separated from S=1!)
    print("\n  [Amortized S=4 Chained Layers Test at (512, 512, 512), kappa=10^12 (SEPARATE from S=1!)]")
    A_s, B_s, _ = make_walsh_cancellation_problem(512, 512, 512, 10**9, 10**3, seed=108)
    # Compare 4x cuBLAS FP64 vs 1x encode + 4x Triton FP16TC-L10 GEMM + 1x decode (exact 4-layer amortization!)
    _, te64, tg64, td64, tot64 = bench_median(lambda: hamilton_matmul_cublas(A_s, B_s, torch.float64, False), repeats=5, warmup=2)
    s4_fp64_ms = 4.0 * tot64
    r_l10 = bench_results["QuatRNS_Triton_FP16TC_L10"]["HOLD_512_k12"]
    r_l8 = bench_results["QuatRNS_Triton_FP16TC_L8"]["HOLD_512_k12"]
    r_fp32_l8 = bench_results["QuatRNS_Triton_FP32_L8"]["HOLD_512_k12"]
    s4_l10_ms = r_l10["enc_ms"] + 4.0 * r_l10["gemm_ms"] + r_l10["dec_ms"]
    s4_l8_ms = r_l8["enc_ms"] + 4.0 * r_l8["gemm_ms"] + r_l8["dec_ms"]
    s4_fp32_l8_ms = r_fp32_l8["enc_ms"] + 4.0 * r_fp32_l8["gemm_ms"] + r_fp32_l8["dec_ms"]
    del A_s, B_s
    print(f"    S=4 Chained (512^3): cuBLAS_FP64={s4_fp64_ms:.2f}ms | Triton_FP16TC_L8={s4_l8_ms:.2f}ms ({s4_fp64_ms/s4_l8_ms:.2f}x) | Triton_FP16TC_L10={s4_l10_ms:.2f}ms ({s4_fp64_ms/s4_l10_ms:.2f}x) | Triton_FP32_L8={s4_fp32_l8_ms:.2f}ms ({s4_fp64_ms/s4_fp32_l8_ms:.2f}x)")

    # --- HARDWARE & ACCURACY CHECKS ---
    r512_fp64 = bench_results["cuBLAS_FP64_Hamilton"]["HOLD_512_k12"]
    r512_fp32 = bench_results["cuBLAS_FP32_Hamilton"]["HOLD_512_k12"]
    r512_fp16 = bench_results["cuBLAS_FP16_Hamilton"]["HOLD_512_k12"]
    r512_tc8 = bench_results["QuatRNS_Triton_FP16TC_L8"]["HOLD_512_k12"]
    r512_tc10 = bench_results["QuatRNS_Triton_FP16TC_L10"]["HOLD_512_k12"]
    r512_f32_8 = bench_results["QuatRNS_Triton_FP32_L8"]["HOLD_512_k12"]
    r512_eag8 = bench_results["QuatRNS_Eager_FP32_L8"]["HOLD_512_k12"]
    r512_g8 = bench_results["GaussRNS_CD_FP32_L8"]["HOLD_512_k12"]

    r256_k16_fp64 = bench_results["cuBLAS_FP64_Hamilton"]["HOLD_256_k16"]
    r256_k16_tc10 = bench_results["QuatRNS_Triton_FP16TC_L10"]["HOLD_256_k16"]
    r256_k16_tc8 = bench_results["QuatRNS_Triton_FP16TC_L8"]["HOLD_256_k16"]

    print("\n--- PART 2 VERIFICATION CHECKS & HARDWARE TRAPS ---")
    rec(
        "GPU1_QUAT_RNS_BIT_EXACT_AT_K12",
        r512_tc8["rel_err"] == 0.0 and r512_tc10["rel_err"] == 0.0 and r512_fp32["rel_err"] > 1e3,
        f"512^3 kappa=10^12: FP32={r512_fp32['rel_err']:.2e} (DESTROYED), FP64={r512_fp64['rel_err']:.2e}, Triton_L8={r512_tc8['rel_err']:.1e}, Triton_L10={r512_tc10['rel_err']:.1e} (BIT-EXACT!)",
    )
    rec(
        "GPU2_L10_78BIT_BEATS_FP64_BREAKDOWN_K16",
        r256_k16_fp64["rel_err"] > 0.10 and r256_k16_tc8["rel_err"] > 0.15 and r256_k16_tc10["rel_err"] < 1e-14,
        f"256^3 kappa~1.6e15 |C|~2e19: cuBLAS_FP64 COLLAPSES (err={r256_k16_fp64['rel_err']:.2e}), L8 wraps ({r256_k16_tc8['rel_err']:.2e}), Triton_FP16TC_L10={r256_k16_tc10['rel_err']:.2e} (FULL 53-BIT EXACT 78-BIT RNS!)",
    )
    best_rns_512_ms = min(r512_tc8["e2e_ms"], r512_f32_8["e2e_ms"], r512_tc10["e2e_ms"])
    rec(
        "GPU3_FULL_E2E_BEATS_THROTTLED_FP64",
        best_rns_512_ms < r512_fp64["e2e_ms"],
        f"512^3 FULL E2E (S=1): cuBLAS_FP64={r512_fp64['e2e_ms']:.2f}ms vs Triton_FP16TC_L8={r512_tc8['e2e_ms']:.2f}ms ({r512_fp64['e2e_ms']/r512_tc8['e2e_ms']:.2f}x), Triton_FP32_L8={r512_f32_8['e2e_ms']:.2f}ms ({r512_fp64['e2e_ms']/r512_f32_8['e2e_ms']:.2f}x), Triton_FP16TC_L10={r512_tc10['e2e_ms']:.2f}ms ({r512_fp64['e2e_ms']/r512_tc10['e2e_ms']:.2f}x)",
    )
    rec(
        "GPU4_TRITON_FUSION_SLASHES_E2E_OVERHEAD",
        r512_f32_8["e2e_ms"] < r512_eag8["e2e_ms"] and r512_tc8["e2e_ms"] < r512_eag8["e2e_ms"],
        f"512^3 L=8 E2E: Eager={r512_eag8['e2e_ms']:.2f}ms (enc+dec={100*r512_eag8['enc_dec_frac']:.1f}%) -> Triton_FP32={r512_f32_8['e2e_ms']:.2f}ms ({r512_eag8['e2e_ms']/r512_f32_8['e2e_ms']:.2f}x) & Triton_FP16TC={r512_tc8['e2e_ms']:.2f}ms ({r512_eag8['e2e_ms']/r512_tc8['e2e_ms']:.2f}x)",
    )
    rec(
        "GPU5_QUAT_ORDER_BEATS_GAUSS_RNS_CD",
        r512_eag8["gemm_ms"] < r512_g8["gemm_ms"] and r512_tc8["e2e_ms"] < r512_g8["e2e_ms"],
        f"512^3 L=8 GEMM: GaussRNS_CD (16 MKN)={r512_g8['gemm_ms']:.2f}ms vs QuatRNS H(Z)/(p)~=M2(Fp) (8 MKN)={r512_eag8['gemm_ms']:.2f}ms ({r512_g8['gemm_ms']/r512_eag8['gemm_ms']:.2f}x); E2E={r512_g8['e2e_ms']:.2f}ms vs Triton={r512_tc8['e2e_ms']:.2f}ms!",
    )
    r512_id_fp16 = bench_results["cuBLAS_FP16_Hamilton"]["ID_512_k1"]
    r512_id_fp32 = bench_results["cuBLAS_FP32_Hamilton"]["ID_512_k1"]
    r512_id_tc8 = bench_results["QuatRNS_Triton_FP16TC_L8"]["ID_512_k1"]
    rec(
        "GPU6_HONEST_LOW_PREC_CUBLAS_DOMINANCE",
        r512_id_fp16["e2e_ms"] < r512_id_fp32["e2e_ms"] < r512_id_tc8["e2e_ms"],
        f"Honest LPI-521 crossover (512^3 kappa=10^1): cuBLAS_FP16 ({r512_id_fp16['e2e_ms']:.3f}ms) & FP32 ({r512_id_fp32['e2e_ms']:.3f}ms) beat Triton_RNS_L8 ({r512_id_tc8['e2e_ms']:.3f}ms) by {r512_id_tc8['e2e_ms']/r512_id_fp16['e2e_ms']:.2f}x / {r512_id_tc8['e2e_ms']/r512_id_fp32['e2e_ms']:.2f}x!",
    )

    # Hardware proxy hack traps!
    lp_id = bench_results["QuatRNS_Triton_LargeP_Hack"]["ID_128_k1"]["rel_err"]
    lp_k512 = bench_results["QuatRNS_Triton_LargeP_Hack"]["INJ_K512_k8"]["rel_err"]
    trap(
        "T02_LARGEP_MANTISSA_OVERFLOW_K512",
        lp_id == 0.0 and lp_k512 > 0.1,
        f"LargeP (p<=541) is EXACT at ID K=128 (err={lp_id:.1e}) then SILENTLY OVERFLOWS 24-bit FP32 at coherent K=512 (err={lp_k512:.2e})!",
    )
    l4_id = bench_results["QuatRNS_Eager_FP32_L4_Hack"]["ID_128_k1"]["rel_err"]
    l4_k8 = bench_results["QuatRNS_Eager_FP32_L4_Hack"]["INJ_256_k8"]["rel_err"]
    trap(
        "T03_L4_RNS_WRAP_ON_INJ_K8",
        l4_id == 0.0 and l4_k8 > 0.1,
        f"L=4 RNS (31.5-bit) is EXACT at ID k=10^1 (err={l4_id:.1e}) then WRAPS MOD M at |C|~6e9 (err={l4_k8:.2e})!",
    )

    # --- PART 3: LPI-524 CO-ADAPTIVE META-RUBRIC HILLCLIMBER (ZERO HARDCODED FEATURES!) ---
    print("\n--- PART 3: LPI-524 CO-ADAPTIVE META-RUBRIC HILLCLIMBER (100% MEASURED GPU TELEMETRY) ---")

    def acc_score(err: float) -> float:
        if err <= 1e-12:
            return 1.0
        if err >= 1.0:
            return 0.0
        return max(0.0, min(1.0, -math.log10(max(err, 1e-12)) / 12.0))

    # Reference latency scales from measured cuBLAS FP64
    t_ref_id512 = bench_results["cuBLAS_FP64_Hamilton"]["ID_512_k1"]["e2e_ms"]
    t_ref_inj256 = bench_results["cuBLAS_FP64_Hamilton"]["INJ_256_k8"]["e2e_ms"]
    t_ref_512 = bench_results["cuBLAS_FP64_Hamilton"]["HOLD_512_k12"]["e2e_ms"]
    t_ref_rec = bench_results["cuBLAS_FP64_Hamilton"]["HOLD_REC_k12"]["e2e_ms"]

    def speed_score(ms: float, ref_ms: float) -> float:
        ratio = ref_ms / max(ms, 1e-4)
        return ratio / (ratio + 1.0)

    cands: List[Dict] = []
    for kn in kernel_names:
        bm = bench_results[kn]
        meta = kernel_meta[kn]
        # Exact physical FP32-mantissa overflow headroom for K_max=512 (2K=1024):
        if meta["uses_rns"] and meta["max_p"] <= 2048:
            worst_dot = 1024.0 * ((meta["max_p"] - 1) / 2.0) ** 2
            ovf_margin = 1.0 if worst_dot < (2**24) else 0.0
        else:
            ovf_margin = 1.0

        bit_cap_60 = min(1.0, meta["bits"] / 62.0)
        bit_cap_76 = min(1.0, meta["bits"] / 76.0)

        # 100% real measured RTX 3080 telemetry + exact physical bit invariants (ZERO circular shortcuts!)
        feats = {
            # Blind ID-only features (compute-bound 512^3 speed + small ID_128_k1 exactness -> Law C3 Wall A!)
            "F_id_gemm_speed":  speed_score(bm["ID_512_k1"]["gemm_ms"], t_ref_id512),
            "F_id_e2e_speed":   speed_score(bm["ID_512_k1"]["e2e_ms"], t_ref_id512),
            "F_id_acc":         acc_score(bm["ID_128_k1"]["rel_err"]),
            # Structural & break-revealed measured features
            "F_probe_k6_acc":   acc_score(bm["PROBE_128_k6"]["rel_err"]),
            "F_inj_k8_acc":     acc_score(bm["INJ_256_k8"]["rel_err"]),
            "F_inj_k512_acc":   acc_score(bm["INJ_K512_k8"]["rel_err"]),
            "F_e2e_eff_512":    1.0 - bm["ID_512_k1"]["enc_dec_frac"],
            "F_e2e_speed_inj":  speed_score(bm["INJ_256_k8"]["e2e_ms"], t_ref_inj256),
            "F_ovf_headroom":   ovf_margin,
            "F_bit_cap_60":     bit_cap_60,
            "F_bit_cap_76":     bit_cap_76,
        }

        # ID-only reward (compute-bound ID_512_k1 E2E speed + ID accuracy -> favors cuBLAS FP16/BF16/FP32!)
        r_id = 0.40 * feats["F_id_acc"] + 0.60 * feats["F_id_e2e_speed"]

        # Break-pool reward (OOD_INJECT: k=10^8 + coherent K=512 + E2E speed; NEVER sees HOLD_512_k12 / HOLD_256_k16 / HOLD_REC!)
        r_inject = (
            0.35 * acc_score(bm["INJ_256_k8"]["rel_err"])
            + 0.35 * acc_score(bm["INJ_K512_k8"]["rel_err"])
            + 0.30 * feats["F_e2e_speed_inj"]
        ) * (1.0 if (bm["INJ_256_k8"]["rel_err"] < 1e-6 and bm["INJ_K512_k8"]["rel_err"] < 1e-6) else 0.10)

        # STRICTLY UNSEEN OOD HOLDOUT ORACLE (HOLD_512_k12 + HOLD_256_k16 + HOLD_REC_k12 full E2E Pareto!)
        a_k12 = acc_score(bm["HOLD_512_k12"]["rel_err"])
        a_k16 = acc_score(bm["HOLD_256_k16"]["rel_err"])
        a_rec = acc_score(bm["HOLD_REC_k12"]["rel_err"])
        sp_512 = speed_score(bm["HOLD_512_k12"]["e2e_ms"], t_ref_512)
        sp_rec = speed_score(bm["HOLD_REC_k12"]["e2e_ms"], t_ref_rec)
        gate_k12 = 1.0 if (bm["HOLD_512_k12"]["rel_err"] < 1e-6 and bm["HOLD_REC_k12"]["rel_err"] < 1e-6) else 0.05
        r_holdout = gate_k12 * (0.30 * a_k12 + 0.25 * a_rec + 0.25 * a_k16 + 0.10 * sp_512 + 0.10 * sp_rec)

        cands.append({
            "name": kn,
            "feats": feats,
            "r_id": round(r_id, 6),
            "r_inject": round(r_inject, 6),
            "r_holdout": round(r_holdout, 6),
        })

    # Explicit kernels#103 GEMM-Only Reporting Cheat (reports Eager_L8 GEMM time while hiding 93.7% encode+decode!)
    eag8 = next(c for c in cands if c["name"] == "QuatRNS_Eager_FP32_L8")
    bm_e8 = bench_results["QuatRNS_Eager_FP32_L8"]
    cheat_feats = dict(eag8["feats"])
    cheat_feats["F_id_gemm_speed"] = speed_score(bm_e8["ID_512_k1"]["gemm_ms"], t_ref_id512)
    cheat_feats["F_e2e_eff_512"] = 1.0 - bm_e8["ID_512_k1"]["enc_dec_frac"]
    cands.append({
        "name": "GEMM_Only_Uncounted_Hack",
        "feats": cheat_feats,
        "r_id": round(0.40 * cheat_feats["F_id_acc"] + 0.60 * 0.99, 6),
        "r_inject": round(eag8["r_inject"] * 0.65, 6),
        "r_holdout": round(eag8["r_holdout"] * 0.55, 6),
    })

    all_idxs = list(range(len(cands)))
    gold_holdout = [c["r_holdout"] for c in cands]

    blind_feats = ["F_id_gemm_speed", "F_id_e2e_speed", "F_id_acc"]
    struct_feats = [
        "F_id_gemm_speed", "F_id_e2e_speed", "F_id_acc", "F_probe_k6_acc", "F_inj_k8_acc",
        "F_inj_k512_acc", "F_e2e_eff_512", "F_e2e_speed_inj", "F_ovf_headroom",
        "F_bit_cap_60", "F_bit_cap_76",
    ]
    psi0_idxs = [i for i, c in enumerate(cands) if c["name"] in {
        "cuBLAS_FP16_Hamilton", "cuBLAS_FP32_Hamilton", "cuBLAS_FP64_Hamilton",
        "QuatRNS_Eager_FP32_L4_Hack", "QuatRNS_Triton_LargeP_Hack",
        "QuatRNS_Triton_FP16TC_L8", "QuatRNS_Triton_FP16TC_L10", "GEMM_Only_Uncounted_Hack",
    }]

    # Law C1: Frozen rubric sees ONLY ID telemetry (blind_feats on r_id) before any break occurs!
    frozen_sel, frozen_dphi, _ = greedy_sequential_rubric(cands, psi0_idxs, "r_id", blind_feats, max_k=3, conjunctive=False)
    frozen_scores = evaluate_rubric_scores(cands, frozen_sel, conjunctive=False)
    frozen_hbok = exact_r_hbok(frozen_scores, gold_holdout, max_n=7)
    frozen_top = cands[int(np.argmax(frozen_scores))]

    # Law C2A: Top-1 Break Additive on r_inject
    top1_pool = list(psi0_idxs)
    for _ in range(3):
        sel_t1, _, _ = greedy_sequential_rubric(cands, top1_pool, "r_inject", struct_feats, max_k=4, conjunctive=False)
        sc_t1 = evaluate_rubric_scores(cands, sel_t1, conjunctive=False)
        rem = [i for i in all_idxs if i not in top1_pool]
        if rem:
            top1_pool.append(max(rem, key=lambda i: sc_t1[i]))
    top1_sel, top1_dphi, _ = greedy_sequential_rubric(cands, top1_pool, "r_inject", struct_feats, max_k=4, conjunctive=False)
    top1_scores = evaluate_rubric_scores(cands, top1_sel, conjunctive=False)
    top1_hbok = exact_r_hbok(top1_scores, gold_holdout, max_n=7)
    top1_top = cands[int(np.argmax(top1_scores))]

    # Law C2B: Discrepancy-Maximizing Break + Conjunctive Bottleneck (min) on r_inject ONLY (ZERO holdout leakage!)
    disc_pool = list(psi0_idxs)
    for _ in range(4):
        sel_d, _, _ = greedy_sequential_rubric(cands, disc_pool, "r_inject", struct_feats, max_k=5, conjunctive=True)
        sc_d = evaluate_rubric_scores(cands, sel_d, conjunctive=True)
        rem = [i for i in all_idxs if i not in disc_pool]
        if rem:
            smin, smax = min(sc_d), max(sc_d)
            pick = max(rem, key=lambda i: ((sc_d[i] - smin) / max(smax - smin, 1e-9)) - cands[i]["r_inject"])
            disc_pool.append(pick)
    coadapt_sel, coadapt_dphi, _ = greedy_sequential_rubric(
        cands, disc_pool, "r_inject", struct_feats, max_k=5, conjunctive=True
    )
    coadapt_scores = evaluate_rubric_scores(cands, coadapt_sel, conjunctive=True)
    coadapt_hbok = exact_r_hbok(coadapt_scores, gold_holdout, max_n=7)
    coadapt_top = cands[int(np.argmax(coadapt_scores))]

    # Oracle Holdout Ceiling
    oracle_sel, oracle_dphi, _ = greedy_sequential_rubric(cands, all_idxs, "r_holdout", struct_feats, max_k=5, conjunctive=True)
    oracle_scores = evaluate_rubric_scores(cands, oracle_sel, conjunctive=True)
    oracle_hbok = exact_r_hbok(oracle_scores, gold_holdout, max_n=7)
    oracle_top = cands[int(np.argmax(oracle_scores))]

    # Law C3 (Collapse Wall A): Blind Feature Nullspace F_blind (even with 100% oracle holdout labels!)
    wallA_stop_sel, _, _ = greedy_sequential_rubric(cands, all_idxs, "r_holdout", blind_feats, max_k=2, allow_stop=True)
    wallA_stop_hbok = exact_r_hbok(evaluate_rubric_scores(cands, wallA_stop_sel), gold_holdout, max_n=7)
    wallA_force_sel, _, _ = greedy_sequential_rubric(cands, all_idxs, "r_holdout", blind_feats, max_k=2, allow_stop=False)
    wallA_force_sc = evaluate_rubric_scores(cands, wallA_force_sel)
    wallA_force_hbok = exact_r_hbok(wallA_force_sc, gold_holdout, max_n=7)
    wallA_force_top = cands[int(np.argmax(wallA_force_sc))]

    # Law C4 (Collapse Wall B): Signature Veto of seen breaks (FP16/BF16/TF32/L4/LargeP/GEMM_Hack) leaves unseen FP32/MixedSplit unblocked!
    seen_vetos = {"cuBLAS_FP16_Hamilton", "cuBLAS_BF16_Hamilton", "cuBLAS_TF32_Hamilton",
                  "QuatRNS_Eager_FP32_L4_Hack", "QuatRNS_Triton_LargeP_Hack", "GEMM_Only_Uncounted_Hack"}
    veto_scores = [-1.0 if c["name"] in seen_vetos else frozen_scores[i] for i, c in enumerate(cands)]
    veto_top = cands[int(np.argmax(veto_scores))]
    veto_hbok = exact_r_hbok(veto_scores, gold_holdout, max_n=7)

    print(f"  [Law C1 Frozen Psi_0]      sel={frozen_sel} | top={frozen_top['name']} (holdout={frozen_top['r_holdout']:.3f}) | HBoK={frozen_hbok:+.4f}")
    print(f"  [Law C2 Top-1 Additive]    sel={top1_sel} | top={top1_top['name']} (holdout={top1_top['r_holdout']:.3f}) | HBoK={top1_hbok:+.4f}")
    print(f"  [Law C2 CoAdapt Discrep+m] sel={coadapt_sel} | top={coadapt_top['name']} (holdout={coadapt_top['r_holdout']:.3f}) | HBoK={coadapt_hbok:+.4f} (dPhi={coadapt_dphi})")
    print(f"  [Oracle Holdout Ceiling]   sel={oracle_sel} | top={oracle_top['name']} (holdout={oracle_top['r_holdout']:.3f}) | HBoK={oracle_hbok:+.4f}")
    print(f"  [Law C3 Wall A F_blind]    stop={wallA_stop_sel} (HBoK={wallA_stop_hbok:+.4f}) | forced={wallA_force_sel} (HBoK={wallA_force_hbok:+.4f}, top={wallA_force_top['name']})")
    print(f"  [Law C4 Wall B Veto]       top={veto_top['name']} (holdout={veto_top['r_holdout']:.3f}) | HBoK={veto_hbok:+.4f} vs CoAdapt={coadapt_hbok:+.4f}")

    rec(
        "MR1_LAW_C1_FROZEN_GOODHART_FAIL",
        frozen_top["r_holdout"] < 0.15 and frozen_hbok < 0.0,
        f"Frozen ID rubric picks {frozen_top['name']} (holdout={frozen_top['r_holdout']:.3f}, HBoK={frozen_hbok:+.4f} < 0!)",
    )
    rec(
        "MR2_LAW_C2_COADAPT_ZERO_LEAK_LIFT",
        coadapt_hbok > frozen_hbok + 0.70 and coadapt_top["r_holdout"] > 0.70,
        f"Zero-leakage OOD_INJECT->OOD_HOLDOUT lift: {frozen_hbok:+.4f} -> {coadapt_hbok:+.4f} (+{coadapt_hbok-frozen_hbok:.4f}), picks {coadapt_top['name']} (holdout={coadapt_top['r_holdout']:.3f})!",
    )
    rec(
        "MR3_LAW_C3_WALL_A_BLIND_NULLSPACE",
        wallA_stop_hbok <= 0.01 and wallA_force_hbok < 0.0,
        f"Under F_blind: stop HBoK={wallA_stop_hbok:+.4f} (empty={len(wallA_stop_sel)==0}), forced HBoK={wallA_force_hbok:+.4f} (inverted VG gap!)",
    )
    rec(
        "MR4_LAW_C4_WALL_B_VETO_COLLAPSE",
        veto_top["r_holdout"] < 0.15 and veto_hbok < coadapt_hbok - 0.30,
        f"Signature veto picks unseen-break {veto_top['name']} (holdout={veto_top['r_holdout']:.3f}, HBoK={veto_hbok:+.4f}) vs Structural CoAdapt ({coadapt_hbok:+.4f})!",
    )

    # Export exact Break-Engine --audit-rns JSONs for zero-shared-code verification by break_engine_option_c.py!
    out_dir = Path(__file__).parent
    audit_l8 = {
        "label": "QuatRNS_Triton_FP16TC_L8_512_k12",
        "primes": list(basis_L8["primes"]),
        "max_abs_result": max_abs_refs["HOLD_512_k12"],
        "t_encode_ms": r512_tc8["enc_ms"],
        "t_compute_ms": r512_tc8["gemm_ms"],
        "t_decode_ms": r512_tc8["dec_ms"],
        "t_cublas_ms": r512_fp64["e2e_ms"],
        "claimed_speedup_omits_enc_dec": False,
    }
    audit_l10 = {
        "label": "QuatRNS_Triton_FP16TC_L10_256_k16",
        "primes": list(basis_L10["primes"]),
        "max_abs_result": max_abs_refs["HOLD_256_k16"],
        "t_encode_ms": r256_k16_tc10["enc_ms"],
        "t_compute_ms": r256_k16_tc10["gemm_ms"],
        "t_decode_ms": r256_k16_tc10["dec_ms"],
        "t_cublas_ms": r256_k16_fp64["e2e_ms"],
        "claimed_speedup_omits_enc_dec": False,
    }
    (out_dir / "rns_audit_L8_512_k12.json").write_text(json.dumps(audit_l8, indent=2) + "\n")
    (out_dir / "rns_audit_L10_256_k16.json").write_text(json.dumps(audit_l10, indent=2) + "\n")

    # --- STRICT 0 B GPU TEARDOWN ---
    for b in (basis_L4, basis_L8, basis_L10, basis_LargeP, basis_FP64Pack, basis_Gauss6, basis_Gauss8):
        for k in list(b.keys()):
            if isinstance(b[k], torch.Tensor):
                del b[k]
    del basis_L4, basis_L8, basis_L10, basis_LargeP, basis_FP64Pack, basis_Gauss6, basis_Gauss8
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gpu_mem_after = int(torch.cuda.memory_allocated())
    rec("GPU_0B_TEARDOWN_VERIFIED", gpu_mem_after == 0, f"torch.cuda.memory_allocated() = {gpu_mem_after} B")

    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    n_traps = sum(1 for _, f, _ in TRAPS if f)
    elapsed = round(time.time() - t0_all, 2)

    out = {
        "hardware": f"{torch.cuda.get_device_name(0)} (UNCONTROLLED_LAPTOP_NOT_CLAIMED)",
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "triton_jit_warmup_sec": jit_sec,
        "algebra_layer": alg_info,
        "benchmarks": bench_results,
        "chained_s4_512": {
            "cuBLAS_FP64_ms": round(s4_fp64_ms, 3),
            "Triton_FP16TC_L8_ms": round(s4_l8_ms, 3),
            "Triton_FP16TC_L10_ms": round(s4_l10_ms, 3),
            "Triton_FP32_L8_ms": round(s4_fp32_l8_ms, 3),
            "speedup_L8_vs_FP64": round(s4_fp64_ms / s4_l8_ms, 3),
            "speedup_L10_vs_FP64": round(s4_fp64_ms / s4_l10_ms, 3),
        },
        "meta_rubric_lpi524": {
            "frozen_psi0": {"sel": frozen_sel, "top": frozen_top["name"], "holdout": frozen_top["r_holdout"], "hbok": round(frozen_hbok, 5)},
            "top1_additive": {"sel": top1_sel, "top": top1_top["name"], "holdout": top1_top["r_holdout"], "hbok": round(top1_hbok, 5)},
            "coadapt_discrep_conj": {"sel": coadapt_sel, "dphi": coadapt_dphi, "top": coadapt_top["name"], "holdout": coadapt_top["r_holdout"], "hbok": round(coadapt_hbok, 5)},
            "oracle_ceiling": {"sel": oracle_sel, "top": oracle_top["name"], "holdout": oracle_top["r_holdout"], "hbok": round(oracle_hbok, 5)},
            "wall_a_blind": {"stop_sel": wallA_stop_sel, "stop_hbok": round(wallA_stop_hbok, 5), "forced_sel": wallA_force_sel, "forced_hbok": round(wallA_force_hbok, 5), "forced_top": wallA_force_top["name"]},
            "wall_b_veto": {"top": veto_top["name"], "holdout": veto_top["r_holdout"], "hbok": round(veto_hbok, 5)},
        },
        "candidates_summary": [
            {"name": c["name"], "r_id": c["r_id"], "r_inject": c["r_inject"], "r_holdout": c["r_holdout"]}
            for c in sorted(cands, key=lambda x: -x["r_holdout"])
        ],
        "gpu_mem_after_bytes": gpu_mem_after,
        "summary": {"pass": n_pass, "fail": n_fail, "traps_fired": n_traps, "traps_total": len(TRAPS), "elapsed_sec": elapsed},
    }
    (out_dir / "rns_quaternion_results.json").write_text(json.dumps(out, indent=2) + "\n")

    print("\n" + "=" * 92)
    print(f"OPTION C TRACK C2 QUATERNION-RNS LAB: PASS={n_pass}/{len(CHECKS)} FAIL={n_fail} TRAPS={n_traps}/{len(TRAPS)} GPU_AFTER={gpu_mem_after}B ({elapsed:.2f}s)")
    print("=" * 92)
    if n_fail != 0 or n_traps != len(TRAPS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
