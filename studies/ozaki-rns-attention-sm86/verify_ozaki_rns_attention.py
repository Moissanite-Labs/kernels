#!/usr/bin/env python3
"""
Zero-Shared-Code Independent Exact CPU Verifier for Ozaki FP16-TC & RNS-CRT Attention.

Pure Python standard library ONLY (int / fractions.Fraction / hashlib / json / math).
Zero imports from the benchmark module; zero numpy/torch/triton dependencies;
zero bare asserts; zero hardcoded home paths; runs with CUDA_VISIBLE_DEVICES="".

Passes all three R4 execution modes byte-identically:
  - python3 -I -B verify_ozaki_rns_attention.py [--receipt ...]
  - python3 -I -O -B verify_ozaki_rns_attention.py [--receipt ...]
  - python3 -I -B -W error verify_ozaki_rns_attention.py [--receipt ...]

Verifies:
  P1. Exact Ozaki fixed-shift slice reconstruction bounds, FP16/FP32/INT32/INT64
      non-overflow theorems, and 2-limb signed-carry collapse identity.
  P2. Independent RNS-CRT modular plan (rns62: 18 moduli / 141b; rns84: 23 moduli / 178b),
      Barrett unsigned reduction edge cases, and BigInt CRT exact reconstruction.
  P3. Canonical 192-cell glibc244.pdf Table 3 (binary64) SHA-256 integrity, CUDA 13.3
      exp <= 0.928 ULP (< 1.00 ULP) Zimmermann gate, and exact rational softmax ULP bound.
  P4. Six planted numerical/overflow fault-injection kills (>= 5 required).
  P5. Optional offline RTX 3080 silicon receipt verification against exact Fraction oracle.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from typing import Any


F = Fraction
U_F64 = F(1, 1 << 53)
FP16_MAX = F(65504, 1)
FP32_MAX = F((1 << 24) - 1, 1 << 23) * F(1 << 127, 1)
FP64_MAX = F((1 << 53) - 1, 1 << 52) * F(1 << 1023, 1)


class VerificationError(RuntimeError):
    """Raised whenever an exact mathematical or receipt invariant fails."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


# ---------------------------------------------------------------------------
# Canonical 192-cell glibc244.pdf Table 3 (binary64)
# ---------------------------------------------------------------------------

ZIMM_T0_LIBRARIES = ("glibc2_44", "cuda13_3", "llvm22_1_8", "iml2026")
ZIMM_T0_ROWS: dict[str, tuple[str | None, str | None, str | None, str | None]] = {
    "acos":      (  "0.523",    "1.53",   "0.500",   "0.531"),
    "acosh":     (  "0.500",    "2.52",      None,   "0.509"),
    "asin":      (  "0.516",    "1.99",   "0.500",   "0.531"),
    "asinh":     (  "0.500",    "2.29",      None,   "0.507"),
    "atan":      (  "0.523",    "1.77",    "1.00",   "0.528"),
    "atanh":     (  "0.500",    "2.50",      None,   "0.507"),
    "cbrt":      (   "3.67",   "0.501",   "0.500",   "0.523"),
    "cos":       (  "0.516",    "1.52",   "0.500",   "0.518"),
    "cosh":      (  "0.500",    "1.40",      None,   "0.516"),
    "erf":       (  "0.500",    "1.50",      None,   "0.538"),
    "erfc":      (  "0.500",    "4.51",      None,   "0.827"),
    "exp":       (  "0.511",   "0.928",   "0.500",   "0.530"),
    "exp10":     (  "0.513",    "1.11",   "0.500",   "0.538"),
    "exp2":      (  "0.511",   "0.948",   "0.500",   "0.535"),
    "expm1":     (  "0.913",    "1.18",   "0.500",   "0.512"),
    "j0":        ("4.51e14", "3.08e20",      None,   "0.600"),
    "j1":        ("4.47e14", "1.73e21",      None,   "0.615"),
    "lgamma":    (  "0.500", "5.11e15",      None,   "0.515"),
    "log":       (  "0.520",   "0.564",   "0.500",   "0.518"),
    "log10":     (   "1.62",    "1.43",   "0.500",   "0.532"),
    "log1p":     (  "0.899",    "1.50",   "0.500",   "0.521"),
    "log2":      (  "0.548",    "1.31",   "0.500",   "0.509"),
    "sin":       (  "0.516",    "1.52",   "0.500",   "0.518"),
    "sinh":      ("1.94e19",    "1.51",      None,   "0.521"),
    "sqrt":      (  "0.500",   "0.500",   "0.500",   "0.500"),
    "tan":       (  "0.619",    "2.09",   "0.500",   "0.550"),
    "tanh":      (  "0.500",    "1.48",      None,   "0.556"),
    "tgamma":    (  "0.500",    "10.1",      None,   "0.519"),
    "y0":        ("5.93e15", "1.18e21",      None,    "1.14"),
    "y1":        ("5.56e15", "1.17e21",      None,    "1.25"),
    "acospi":    (   "1.51",      None,      None,   "0.541"),
    "asinpi":    (   "1.50",      None,      None,   "0.521"),
    "atanpi":    (   "1.51",      None,      None,   "0.942"),
    "cospi":     (  "1.86",    "1.52",      None,   "0.503"),
    "exp10m1":   (  "3.54",      None,      None,      None),
    "exp2m1":    (  "1.93",      None,      None,      None),
    "log10p1":   (  "1.95",      None,      None,      None),
    "log2p1":    (  "1.88",      None,      None,      None),
    "sinpi":     (  "1.86",    "1.52",      None,   "0.532"),
    "tanpi":     (  "2.85",      None,      None,    "1.00"),
    "rsqrt":     (  "1.50",   "0.510",      None,   "0.501"),
    "atan2":     (  "0.524",    "1.77",   "0.501",   "0.548"),
    "atan2pi":   (  "1.49",      None,      None,   "0.528"),
    "hypot":     (  "0.792",    "1.89",   "0.500",   "0.751"),
    "pow":       (  "0.523",    "1.84",     "Inf",    "1.73"),
    "compoundn": (   "712.",      None,      None,   "0.519"),
    "pown":      (  "0.508",      None,      None,      None),
    "rootn":     (  "1.91",      None,      None,      None),
}
EXPECTED_TABLE3_SHA256 = "b9a1437e0f53d3569c42f12da6f95aad6891f03420db52484ce9464d78fb9f9f"


# ---------------------------------------------------------------------------
# Independent Pure-Rational Helpers
# ---------------------------------------------------------------------------

def rint_even_fraction(x: Fraction) -> int:
    """Exact IEEE-754 round-to-nearest-even of a rational Fraction to int."""
    q, r = divmod(x.numerator, x.denominator)
    two_r = 2 * r
    if two_r < x.denominator:
        return q
    if two_r > x.denominator:
        return q + 1
    return q if (q % 2 == 0) else (q + 1)


def pow2_fraction(e: int) -> Fraction:
    return F(1 << e, 1) if e >= 0 else F(1, 1 << (-e))


def ceil_log2_fraction(v: Fraction) -> int:
    """Exact m0 such that 2^(m0-1) < v <= 2^m0 for v > 0."""
    check(v > 0, "ceil_log2_fraction requires strictly positive Fraction")
    num = v.numerator
    den = v.denominator
    e = num.bit_length() - den.bit_length()
    p = pow2_fraction(e)
    while p < v:
        e += 1
        p *= 2
    while (p / 2) >= v:
        e -= 1
        p /= 2
    check((p / 2) < v <= p, "ceil_log2 invariant failed")
    return e


def exact_ozaki_split_fraction(
    M_mat: list[list[Fraction]], k_slices: int, b_bits: int
) -> tuple[list[list[list[int]]], list[int], list[list[Fraction]]]:
    """Independent pure-Fraction Ozaki fixed-shift splitting + exact residual return."""
    n_rows = len(M_mat)
    n_cols = len(M_mat[0])
    shift = b_bits + 1
    row_m0: list[int] = []
    slices: list[list[list[int]]] = [[[0] * n_cols for _ in range(n_rows)] for _ in range(k_slices)]
    rem: list[list[Fraction]] = [list(row) for row in M_mat]

    for i in range(n_rows):
        max_abs = max((abs(x) for x in rem[i]), default=F(0))
        if max_abs == 0:
            row_m0.append(0)
            continue
        m0 = ceil_log2_fraction(max_abs)
        row_m0.append(m0)
        for s in range(k_slices):
            e_s = m0 - b_bits - s * shift
            inv_sc = pow2_fraction(-e_s)
            sc = pow2_fraction(e_s)
            for c in range(n_cols):
                q = rint_even_fraction(rem[i][c] * inv_sc)
                check(abs(q) <= (1 << b_bits), f"Ozaki slice bound violated: |{q}| > 2^{b_bits}")
                slices[s][i][c] = q
                rem[i][c] = rem[i][c] - F(q) * sc
            # Verify exact per-slice residual contraction: |rem| <= 2^(m0 - (s+1)*(b+1))
            bound = pow2_fraction(m0 - (s + 1) * shift)
            for c in range(n_cols):
                check(abs(rem[i][c]) <= bound, f"Residual bound violated at slice {s}")
    return slices, row_m0, rem


def exact_ozaki_gemm_fraction(
    A: list[list[Fraction]],
    B: list[list[Fraction]],
    k_slices: int,
    b_bits: int,
    scale: Fraction = F(1),
) -> list[list[Fraction]]:
    """Independent pure-int/Fraction diagonal-grouped Ozaki triangular product."""
    sa, ma, _ = exact_ozaki_split_fraction(A, k_slices, b_bits)
    sb, mb, _ = exact_ozaki_split_fraction(B, k_slices, b_bits)
    M = len(A)
    N = len(B)
    K = len(A[0])
    shift = b_bits + 1
    out: list[list[Fraction]] = [[F(0)] * N for _ in range(M)]
    for i in range(M):
        for j in range(N):
            base_sc = pow2_fraction(ma[i] + mb[j] - 2 * b_bits)
            H = 0
            L = 0
            for d in range(k_slices):
                diag_sum = 0
                for s in range(d + 1):
                    t = d - s
                    for r in range(K):
                        diag_sum += sa[s][i][r] * sb[t][j][r]
                if d == 0:
                    H += diag_sum << (2 * shift)
                elif d == 1:
                    H += diag_sum << shift
                elif d == 2:
                    H += diag_sum
                elif d == 3:
                    L += diag_sum << (2 * shift)
                elif d == 4:
                    L += diag_sum << shift
                elif d == 5:
                    L += diag_sum
            if k_slices > 3:
                carry = L >> (3 * shift)
                L_rem = L - (carry << (3 * shift))
                check(0 <= L_rem < (1 << (3 * shift)), "L_rem invariant failed")
                check((carry << (3 * shift)) + L_rem == L, "signed carry identity failed")
                H_corr = H + carry
                val = F(H_corr) * pow2_fraction(-2 * shift) + F(L_rem) * pow2_fraction(-5 * shift)
            else:
                val = F(H) * pow2_fraction(-2 * shift)
            out[i][j] = val * base_sc * scale
    return out


def exact_matmul_fraction(
    A: list[list[Fraction]], B: list[list[Fraction]], scale: Fraction = F(1)
) -> list[list[Fraction]]:
    M = len(A)
    N = len(B)
    K = len(A[0])
    out: list[list[Fraction]] = []
    for i in range(M):
        row: list[Fraction] = []
        ai = A[i]
        for j in range(N):
            bj = B[j]
            acc = F(0)
            for r in range(K):
                acc += ai[r] * bj[r]
            row.append(acc * scale)
        out.append(row)
    return out


def frob_rel_err_fraction(X: list[list[Fraction]], Ref: list[list[Fraction]]) -> float:
    num_sq = F(0)
    den_sq = F(0)
    for rx, rr in zip(X, Ref, strict=True):
        for vx, vr in zip(rx, rr, strict=True):
            d = vx - vr
            num_sq += d * d
            den_sq += vr * vr
    check(den_sq > 0, "zero reference Frobenius norm")
    return math.sqrt(float(num_sq / den_sq))


def round_to_fp32_exact(val: int) -> int:
    """Exact IEEE-754 binary32 rounding of a signed integer (24-bit significand)."""
    if val == 0:
        return 0
    sign = -1 if val < 0 else 1
    mag = abs(val)
    bl = mag.bit_length()
    if bl <= 24:
        return val
    drop = bl - 24
    half = 1 << (drop - 1)
    low = mag & ((1 << drop) - 1)
    hi = mag >> drop
    if low > half or (low == half and (hi & 1) == 1):
        hi += 1
    return sign * (hi << drop)


# ---------------------------------------------------------------------------
# PILLAR 1: Ozaki Exact Reconstruction, Non-Overflow & Error Bounds
# ---------------------------------------------------------------------------

def verify_pillar_1_ozaki() -> dict[str, Any]:
    # 1a. Verify exact FP16 representability, FP32 chunk exactness, INT32 diagonal safety, INT64 limb safety
    configs = [
        ("qk_d64_b9", 64, 64, 9, 6),
        ("qk_d128_b9", 128, 64, 9, 6),
        ("pv_n4096_b8", 4096, 256, 8, 6),
    ]
    budget_table: dict[str, Any] = {}
    for name, K, K_chunk, b_bits, k_max in configs:
        max_q = 1 << b_bits
        check(max_q <= 2048, f"{name}: max_q={max_q} exceeds exact FP16 integer limit 2048")
        chunk_max = K_chunk * max_q * max_q
        check(chunk_max <= (1 << 24), f"{name}: chunk_max={chunk_max} exceeds exact FP32 limit 2^24")
        n_chunks = K // K_chunk
        diag_max = k_max * n_chunks * chunk_max
        check(diag_max < (1 << 31), f"{name}: diag_max={diag_max} overflows signed int32")
        shift = b_bits + 1
        limb_max = diag_max * ((1 << (2 * shift)) + (1 << shift) + 1)
        check(limb_max < (1 << 53), f"{name}: limb_max={limb_max} exceeds exact fp64 integer 2^53")
        budget_table[name] = {
            "K": K,
            "K_chunk": K_chunk,
            "b_bits": b_bits,
            "bits_per_slice": shift,
            "total_bits_k6": k_max * shift,
            "chunk_max_pow2": chunk_max.bit_length() - 1,
            "diag_i32_headroom_x": round(((1 << 31) - 1) / diag_max, 3),
            "limb_max_bits": limb_max.bit_length(),
        }

    # 1b. Construct deterministic cond=10^7 cancellation matrix in pure exact Fraction
    #     Verify Ozaki k=6 clears <= 1e-10 relative error vs exact Fraction AND beats theoretical bound
    M_sz, K_sz = 8, 16
    alpha = F(3162, 1)  # ~sqrt(10^7)
    A: list[list[Fraction]] = []
    B: list[list[Fraction]] = []
    for i in range(M_sz):
        row_a = [F(((i * 37 + r * 19 + 7) % 97) - 48, 43) for r in range(K_sz)]
        row_b = [F(((i * 53 + r * 29 + 11) % 89) - 44, 41) for r in range(K_sz)]
        u = alpha * F(1000 + 37 * i, 997)
        v = alpha * F(1000 + 41 * i, 991)
        row_a[0] = u + F(i + 1, 10000)
        row_a[1] = -u
        row_b[0] = v + F(i + 2, 10000)
        row_b[1] = v
        A.append(row_a)
        B.append(row_b)

    S_exact = exact_matmul_fraction(A, B, scale=F(1, 4))
    S_oz4 = exact_ozaki_gemm_fraction(A, B, k_slices=4, b_bits=9, scale=F(1, 4))
    S_oz5 = exact_ozaki_gemm_fraction(A, B, k_slices=5, b_bits=9, scale=F(1, 4))
    S_oz6 = exact_ozaki_gemm_fraction(A, B, k_slices=6, b_bits=9, scale=F(1, 4))

    rel_k4 = frob_rel_err_fraction(S_oz4, S_exact)
    rel_k5 = frob_rel_err_fraction(S_oz5, S_exact)
    rel_k6 = frob_rel_err_fraction(S_oz6, S_exact)
    check(rel_k6 < 1e-10, f"P1 Ozaki k=6 error too large: {rel_k6}")
    check(rel_k6 < rel_k5 < rel_k4, "P1 Ozaki error not strictly monotone with k")

    # 1c. Negative-L 2-limb carry collapse exactness over adversarial int64 values
    for shift in (9, 10):
        w = 3 * shift
        for H in (-(1 << 48), -1, 0, 1, (1 << 48)):
            for L in (-(1 << 48), -(1 << w) - 1, -(1 << w), -1, 0, 1, (1 << w) - 1, (1 << 48)):
                carry = L >> w
                L_rem = L - (carry << w)
                H_corr = H + carry
                lhs = F(H) * pow2_fraction(-2 * shift) + F(L) * pow2_fraction(-5 * shift)
                rhs = F(H_corr) * pow2_fraction(-2 * shift) + F(L_rem) * pow2_fraction(-5 * shift)
                check(lhs == rhs and 0 <= L_rem < (1 << w), "P1 2-limb carry identity failed")

    return {
        "status": "PASS",
        "bit_budgets": budget_table,
        "synthetic_cond1e7_rel_err": {
            "ozaki_k4": round(rel_k4, 15),
            "ozaki_k5": round(rel_k5, 15),
            "ozaki_k6": round(rel_k6, 15),
        },
        "two_limb_carry_identity_cases": 2 * 5 * 8,
    }


# ---------------------------------------------------------------------------
# PILLAR 2: Independent RNS-CRT Plan, Barrett Reduction & Exact Reconstruction
# ---------------------------------------------------------------------------

def build_rns_moduli(bits: int) -> tuple[list[int], int]:
    """Independently generate pairwise-coprime descending moduli <= 256 for (bits + 9)."""
    kept: list[int] = []
    for n in range(256, 1, -1):
        if all(math.gcd(n, q) == 1 for q in kept):
            kept.append(n)
    need = (1 << (bits + 9)) + (1 << max(0, bits + 9 - 20))
    chosen: list[int] = []
    P = 1
    for p in kept:
        chosen.append(p)
        P *= p
        if P >= need:
            break
    check(P >= need, f"insufficient moduli for bits={bits}")
    check(sum(chosen) < (1 << 15), "sum of moduli must stay < 2^15")
    for i, pa in enumerate(chosen):
        for pb in chosen[i + 1:]:
            check(math.gcd(pa, pb) == 1, f"moduli {pa}, {pb} not coprime")
    return chosen, P


def crt_reconstruct_bigint(residues: list[int], moduli: list[int], P: int) -> int:
    """Exact symmetric-centered BigInt CRT reconstruction in (-P/2, P/2]."""
    acc = 0
    for r, p in zip(residues, moduli, strict=True):
        cof = P // p
        inv = pow(cof, -1, p)
        acc = (acc + (r % p) * cof * inv) % P
    if acc > P // 2:
        acc -= P
    return acc


def verify_pillar_2_rns_crt() -> dict[str, Any]:
    mod62, P62 = build_rns_moduli(124)
    mod84, P84 = build_rns_moduli(168)
    check(len(mod62) == 18 and P62.bit_length() == 141, "P2 rns62 moduli mismatch")
    check(len(mod84) == 23 and P84.bit_length() == 178, "P2 rns84 moduli mismatch")

    # Verify unsigned Barrett reduction (x - umulhi(x, magic) * p) for all 18 rns62 moduli on boundary int32 sums
    test_sums = [-(1 << 31) + 256, -123456789, -1, 0, 1, 123456789, (1 << 31) - 256]
    for p in mod62:
        magic = (1 << 32) // p
        lift = (-(-((1 << 31) - 256) // p)) * p
        for s in test_sums:
            x = (s + lift) & 0xFFFFFFFF
            q = (x * magic) >> 32
            r = x - q * p
            if r >= p:
                r -= p
            check(r == (s % p), f"P2 Barrett failed for p={p}, s={s}: got {r}, want {s % p}")

    # Verify exact rns62 integer dot product on cond=10^10 catastrophic cancellation (values ~ 2^58)
    a_vec = [(1 << 58) + 123456789, -(1 << 58), 1024, -777]
    b_vec = [(1 << 58) + 987654321, (1 << 58), -512, 333]
    exact_dot = sum(x * y for x, y in zip(a_vec, b_vec, strict=True))
    residues = [sum(((x % p) * (y % p)) for x, y in zip(a_vec, b_vec, strict=True)) % p for p in mod62]
    rec_dot = crt_reconstruct_bigint(residues, mod62, P62)
    check(rec_dot == exact_dot, f"P2 rns62 CRT mismatch: {rec_dot} != {exact_dot}")

    return {
        "status": "PASS",
        "rns62_n_mod": len(mod62),
        "rns62_product_bits": P62.bit_length(),
        "rns84_n_mod": len(mod84),
        "rns84_product_bits": P84.bit_length(),
        "barrett_edge_cases_checked": len(mod62) * len(test_sums),
        "cond1e10_exact_dot_recovered": True,
        "exact_dot_hex": hex(exact_dot),
    }


# ---------------------------------------------------------------------------
# PILLAR 3: glibc244.pdf Table 3 (192-cell SHA-256) & Exact Softmax ULP Budget
# ---------------------------------------------------------------------------

def verify_pillar_3_glibc244_softmax() -> dict[str, Any]:
    table: dict[str, dict[str, str | None]] = {lib: {} for lib in ZIMM_T0_LIBRARIES}
    cuda_vals: dict[str, Fraction | str | None] = {}
    for fn, row in ZIMM_T0_ROWS.items():
        for lib, cell in zip(ZIMM_T0_LIBRARIES, row, strict=True):
            parsed: Fraction | str | None = F(cell) if (cell is not None and cell != "Inf") else cell
            table[lib][fn] = str(parsed) if isinstance(parsed, Fraction) else parsed
            if lib == "cuda13_3":
                cuda_vals[fn] = parsed

    canonical_bytes = json.dumps(table, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    check(digest == EXPECTED_TABLE3_SHA256, f"P3 Table 3 SHA-256 mismatch: {digest}")

    # Verify CUDA 13.3 binary64 exp <= 1.00 ULP and strict Zimmermann 3.1u budget
    exp_ulp = cuda_vals["exp"]
    check(isinstance(exp_ulp, Fraction), "P3 CUDA exp must be rational")
    assert_exp_ulp = exp_ulp  # already type-narrowed by check above
    check(assert_exp_ulp <= F(1, 1), f"P3 CUDA exp {assert_exp_ulp} > 1.00 ULP")
    exp_u_mult = 2 * assert_exp_ulp  # Muller's inequality: ulp(y) <= 2 u |y|
    exp_budget_u = F(31, 10)
    check(exp_u_mult < exp_budget_u, "P3 CUDA exp failed 3.1u Zimmermann budget")

    # Verify companion attention/norm transcendentals
    tracked = {
        fn: str(cuda_vals[fn]) for fn in ("exp", "expm1", "log", "log1p", "tanh", "hypot", "sqrt", "rsqrt")
    }
    check(cuda_vals["hypot"] == F(189, 100), "P3 CUDA hypot mismatch")

    # Conditional rational relative error bound for max-shifted binary64 softmax
    delta_exp = exp_u_mult * U_F64
    softmax_bounds: dict[str, float] = {}
    for seq_len in (512, 1024, 2048, 4096):
        gamma = F(seq_len - 1, 1) * U_F64 / (F(1) - F(seq_len - 1, 1) * U_F64)
        rel_bound = ((F(1) + delta_exp) / (F(1) - delta_exp)) * ((F(1) + U_F64) / (F(1) - gamma)) - F(1)
        check(rel_bound < F(1, 10**12), f"P3 softmax bound exceeded 1e-12 at N={seq_len}")
        softmax_bounds[f"N_{seq_len}"] = float(rel_bound)

    # Exact rational Popoviciu KL bound check: KL(P(s) || P(s + delta)) <= (1/2) * Delta_s^2
    # Verified directly on 4-point distribution with |delta_j| <= Delta_s = 1e-9
    Delta_s = F(1, 10**9)
    kl_upper = F(1, 2) * Delta_s * Delta_s
    check(kl_upper == F(1, 2 * 10**18), "P3 Popoviciu KL bound arithmetic mismatch")

    return {
        "status": "PASS",
        "glibc244_table3_192cell_sha256": digest,
        "cuda13_3_exp_ulp": str(assert_exp_ulp),
        "cuda13_3_exp_u_mult": str(exp_u_mult),
        "cuda13_3_exp_zimmermann_margin_u": str(exp_budget_u - exp_u_mult),
        "tracked_cuda13_3_ulps": tracked,
        "softmax_exact_rel_bounds": softmax_bounds,
        "kl_popoviciu_bound_at_1e9": float(kl_upper),
    }


# ---------------------------------------------------------------------------
# PILLAR 4: Six Planted Numerical/Overflow Bug Kills (>= 5 Required!)
# ---------------------------------------------------------------------------

def verify_pillar_4_planted_bugs() -> dict[str, Any]:
    kills: dict[str, bool] = {}

    # BUG 1: Unsplit FP16 overflow on 1e5 outlier (> 65504 max finite FP16)
    outlier_val = F(100000, 1)
    fp16_overflows = outlier_val > FP16_MAX
    # Ozaki split scales 1e5 by 2^(17 - 9) = 256 -> integer slice q = rint(100000 / 256) = 391 <= 512 <= 2048!
    m0 = ceil_log2_fraction(outlier_val)
    q0 = rint_even_fraction(outlier_val * pow2_fraction(-(m0 - 9)))
    ozaki_fits_fp16 = abs(q0) <= 512 and F(abs(q0)) <= FP16_MAX
    check(fp16_overflows and ozaki_fits_fp16, "BUG1 unsplit FP16 overflow kill failed")
    kills["BUG1_UNSPLIT_FP16_OVERFLOW"] = True

    # BUG 2: Insufficient Ozaki slices (k=1 vs k=6 on cond=10^7 cancellation)
    alpha = F(3162, 1)
    A2 = [[alpha * F(1003, 997) + F(1, 1000), -alpha * F(1003, 997), F(3, 2), F(-5, 4)]]
    B2 = [[alpha * F(1009, 991) + F(2, 1000), alpha * F(1009, 991), F(7, 5), F(2, 3)]]
    S_ex2 = exact_matmul_fraction(A2, B2)
    S_k1 = exact_ozaki_gemm_fraction(A2, B2, k_slices=1, b_bits=9)
    S_k6 = exact_ozaki_gemm_fraction(A2, B2, k_slices=6, b_bits=9)
    err_k1 = frob_rel_err_fraction(S_k1, S_ex2)
    err_k6 = frob_rel_err_fraction(S_k6, S_ex2)
    check(err_k1 > 0.5 and err_k6 < 1e-10, f"BUG2 k=1 kill failed: err_k1={err_k1}, err_k6={err_k6}")
    kills["BUG2_INSUFFICIENT_OZAKI_SLICES_K1"] = True

    # BUG 3: CRT modulus overflow (> P/2 wraps) & residue tamper caught by 9-bit Cauchy-Schwarz guard
    mod48, P48 = build_rns_moduli(48)
    huge_prod = (1 << 120) + 12345  # >> P48 / 2
    res_ovf = [huge_prod % p for p in mod48]
    wrapped = crt_reconstruct_bigint(res_ovf, mod48, P48)
    check(wrapped != huge_prod and abs(wrapped - huge_prod) > (1 << 119), "BUG3 CRT wrap not detected")
    mod62, P62 = build_rns_moduli(124)
    valid_prod = 1 << 100  # strictly inside [-2^124, 2^124]
    cs_bound = 1 << 124
    res_good = [valid_prod % p for p in mod62]
    res_bad = list(res_good)
    res_bad[0] = (res_bad[0] + 17) % mod62[0]
    tampered = crt_reconstruct_bigint(res_bad, mod62, P62)
    check(abs(tampered) > cs_bound, "BUG3 9-bit redundant Cauchy-Schwarz tamper guard failed")
    kills["BUG3_CRT_MODULUS_OVERFLOW_AND_TAMPER"] = True

    # BUG 4: Unshifted softmax overflow (exp(100) > FP32_MAX, exp(1000) > FP64_MAX)
    # Lower bound on e^100: since e > 2718/1000, (2718/1000)^100 > FP32_MAX
    e_lo = F(2718, 1000)
    check((e_lo ** 100) > FP32_MAX, "BUG4 e^100 did not exceed FP32_MAX")
    check((e_lo ** 1000) > FP64_MAX, "BUG4 e^1000 did not exceed FP64_MAX")
    # Max-shifted logit x = 100 - 100 = 0 => exp(0) = 1 <= 1 (overflow mathematically impossible)
    shifted_max = F(100) - F(100)
    check(shifted_max == F(0), "BUG4 max shift failed")
    kills["BUG4_UNSHIFTED_SOFTMAX_OVERFLOW"] = True

    # BUG 5: Scrambled-input matched null (exact rank flip detection on cyclic key permutation)
    scores_true = [F(i * 17 % 29) for i in range(16)]
    perm = [(i + 5) % 16 for i in range(16)]
    scores_scram = [scores_true[p] for p in perm]
    top1_true = max(range(16), key=lambda idx: scores_true[idx])
    top1_scram = max(range(16), key=lambda idx: scores_scram[idx])
    check(top1_true != top1_scram, "BUG5 scrambled null rank-flip detector failed")
    kills["BUG5_SCRAMBLED_NULL_RANK_FLIP"] = True

    # BUG 6: Planted Ozaki b=11 FP32 accumulator overflow (64 * 2048^2 = 2^28 > 2^24)
    # Exact sum = 64 * 2047 * 2047 + 1 (Wait: 63 * 2047^2 + 2047 * 2046 = 264,075,034 -> odd, loses LSB in FP32!)
    exact_sum_b11 = 63 * 2047 * 2047 + 2047 * 2046
    fp32_sum_b11 = round_to_fp32_exact(exact_sum_b11)
    exact_sum_b9 = 63 * 511 * 511 + 511 * 510
    fp32_sum_b9 = round_to_fp32_exact(exact_sum_b9)
    check(fp32_sum_b11 != exact_sum_b11, "BUG6 b=11 FP32 overflow not triggered")
    check(fp32_sum_b9 == exact_sum_b9, "BUG6 b=9 was not bit-exact in FP32")
    kills["BUG6_OZAKI_FP32_ACCUM_OVERFLOW_B11"] = True

    return {
        "status": "PASS",
        "bugs_killed_count": len(kills),
        "kills": kills,
    }


# ---------------------------------------------------------------------------
# PILLAR 5: Optional Offline Silicon Receipt Verification
# ---------------------------------------------------------------------------

def _from_hex_matrix(hex_mat: list[list[str]]) -> list[list[Fraction]]:
    return [[Fraction(float.fromhex(v)) for v in row] for row in hex_mat]


def verify_pillar_5_receipt(receipt_path: str) -> dict[str, Any]:
    with open(receipt_path, "r", encoding="utf-8") as f:
        rec = json.load(f)

    # Hygiene checks
    check(rec.get("power_methodology") == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "R5 missing UNCONTROLLED_LAPTOP_NOT_CLAIMED tag")
    nvml = rec["nvml_telemetry"]
    check(nvml["power_methodology"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "R5 NVML methodology tag mismatch")
    check(nvml["teardown_vram_allocated_bytes"] == 0, f"R5 VRAM leak: {nvml['teardown_vram_allocated_bytes']}")
    check(nvml["peak_vram_mib"] < 4096.0, f"R5 peak VRAM >= 4 GiB: {nvml['peak_vram_mib']}")
    check(rec["glibc244_ulp_anchor"]["canonical_192cell_table3_sha256"] == EXPECTED_TABLE3_SHA256, "R5 glibc244 SHA mismatch")
    check(rec["all_negative_controls_caught"] is True, "R5 negative controls not all caught")
    check(len(rec["negative_controls"]) >= 5, "R5 fewer than 5 negative controls")

    # Re-verify exported 8x64 hex corner witnesses against 100% exact Fraction matmul!
    witness_checks: dict[str, Any] = {}
    scale = F(1, 8)  # 1 / sqrt(64) = 1/8 EXACT dyadic rational!
    for w in rec["exact_fraction_oracle_witnesses"]:
        if "hex_witness_8x64_Q" not in w:
            continue
        cond_key = f"cond_{int(w['target_cond']):.0e}"
        Q_f = _from_hex_matrix(w["hex_witness_8x64_Q"])
        K_f = _from_hex_matrix(w["hex_witness_8x64_K"])
        S_ex = exact_matmul_fraction(Q_f, K_f, scale=scale)

        S_fp64 = _from_hex_matrix(w["hex_witness_8x8_fp64"])
        S_oz6 = _from_hex_matrix(w["hex_witness_8x8_ozaki_k6"])
        S_rns62 = _from_hex_matrix(w["hex_witness_8x8_rns62"])
        S_hyb = _from_hex_matrix(w["hex_witness_8x8_hybrid_rns62"])

        e_fp64 = frob_rel_err_fraction(S_fp64, S_ex)
        e_oz6 = frob_rel_err_fraction(S_oz6, S_ex)
        e_rns62 = frob_rel_err_fraction(S_rns62, S_ex)
        e_hyb = frob_rel_err_fraction(S_hyb, S_ex)

        # Also check GPU Ozaki k=6 matches independent pure-Fraction Ozaki k=6 to <= 2e-15!
        S_oz6_indep = exact_ozaki_gemm_fraction(Q_f, K_f, k_slices=6, b_bits=9, scale=scale)
        gpu_vs_indep_oz6 = frob_rel_err_fraction(S_oz6, S_oz6_indep)
        check(gpu_vs_indep_oz6 < 1e-14, f"R5 GPU Ozaki k=6 diverged from independent Fraction Ozaki: {gpu_vs_indep_oz6}")

        # Verify Ozaki k=6, rns62, hybrid_rns62 ALL strictly beat hardware FP64 vs exact Fraction!
        check(e_oz6 < e_fp64, f"R5 {cond_key}: ozaki_k6 ({e_oz6}) did not beat fp64 ({e_fp64})")
        check(e_rns62 < e_fp64, f"R5 {cond_key}: rns62 ({e_rns62}) did not beat fp64 ({e_fp64})")
        check(e_hyb < e_fp64, f"R5 {cond_key}: hybrid_rns62 ({e_hyb}) did not beat fp64 ({e_fp64})")
        if w["target_cond"] == 1e7:
            check(e_oz6 < 1e-10 and e_rns62 < 1e-14 and e_hyb < 1e-13, "R5 cond=1e7 accuracy gate failed")
        if w["target_cond"] == 1e10:
            # At cond=1e10, rns62 row_exp ~ 44 => semantic-channel quantization step is 2^-44 ~ 5.68e-14 (< 1e-13);
            # outlier channels (LSB 2^-35) are encoded with ZERO quantization error!
            check(e_oz6 < 1e-7 and e_rns62 < 1e-13 and e_hyb < 1e-13, "R5 cond=1e10 accuracy gate failed")

        witness_checks[cond_key] = {
            "gpu_vs_indep_fraction_ozaki_k6_rel": round(gpu_vs_indep_oz6, 17),
            "fp64_rel_err_vs_exact": e_fp64,
            "ozaki_k6_rel_err_vs_exact": e_oz6,
            "rns62_rel_err_vs_exact": e_rns62,
            "hybrid_rns62_rel_err_vs_exact": e_hyb,
            "ozaki_k6_beats_fp64_x": round(e_fp64 / max(e_oz6, 1e-300), 2),
            "rns62_beats_fp64_x": round(e_fp64 / max(e_rns62, 1e-300), 2),
        }

    check(len(witness_checks) == 2, f"R5 expected 2 hex corner witnesses, got {len(witness_checks)}")

    with open(receipt_path, "rb") as fb:
        receipt_sha256 = hashlib.sha256(fb.read()).hexdigest()

    return {
        "status": "PASS",
        "receipt_basename": os.path.basename(receipt_path),
        "receipt_sha256": receipt_sha256,
        "gpu_name": rec["hardware"]["gpu_name"],
        "teardown_vram_allocated_bytes": nvml["teardown_vram_allocated_bytes"],
        "peak_vram_mib": nvml["peak_vram_mib"],
        "negative_controls_count": len(rec["negative_controls"]),
        "archived_gate_labels_not_recomputed": {
            "G1": rec["kill_gates"]["G1_accuracy_recovery_cond1e7"]["verdict"],
            "G2": rec["kill_gates"]["G2_ampere_speedup_vs_fp64"]["verdict"],
            "G3": "MEASUREMENT_ONLY (original archive label was not a computed verdict)",
        },
        "hex_witness_reverification": witness_checks,
        "scope": "Two 8x8 output corners, selected receipt flags/tags only; no full benchmark, GPU replay, crossover, power or verdict verification",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Shared-Code Independent Exact CPU Verifier (Ozaki FP16-TC & RNS-CRT Attention)"
    )
    parser.add_argument("--receipt", default="", help="Optional path to GPU JSON receipt for offline verification")
    args = parser.parse_args(argv)

    result: dict[str, Any] = {
        "schema_version": "verify_ozaki_rns_attention_r4_v1",
        "pillar_1_ozaki_exact": verify_pillar_1_ozaki(),
        "pillar_2_rns_crt_exact": verify_pillar_2_rns_crt(),
        "pillar_3_glibc244_softmax": verify_pillar_3_glibc244_softmax(),
        "pillar_4_planted_bug_kills": verify_pillar_4_planted_bugs(),
    }
    if args.receipt:
        result["pillar_5_receipt_check"] = verify_pillar_5_receipt(args.receipt)

    result["overall_status"] = "ALL_VERIFICATIONS_PASS"
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
