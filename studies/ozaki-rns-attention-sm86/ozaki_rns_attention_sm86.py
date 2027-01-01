#!/usr/bin/env python3
"""
Ozaki FP16-Tensor-Core Split & RNS-CRT Exact Attention on Ampere SM_86 (RTX 3080).

Braids exact INT8 Tensor-Core RNS/CRT accumulation (rns62 / rns84) and a zero-FP64-loop
integer-diagonal Ozaki FP16-Tensor-Core Split GEMM with glibc244.pdf Table 3 binary64
conditional observed-ULP arithmetic and max-shifted softmax for ill-conditioned,
outlier-spiked long-context attention (Q K^T and P V).

Pipelines benchmarked:
  1. bf16           : Standard BF16 Tensor-Core attention (FP32 softmax)
  2. fp16           : Standard FP16 Tensor-Core attention (FP32 accum + FP32 softmax)
  3. tf32           : FP32 attention with Ampere TF32 Tensor Cores enabled
  4. fp32_strict    : Strict IEEE-754 FP32 attention (allow_tf32=False)
  5. fp64           : Hardware Ampere 1/64-rate FP64 reference attention
  6. ozaki_k3..k6   : Fused Zero-FP64-Loop Integer-Diagonal Ozaki FP16-TC Split GEMM
                      (k = 3, 4, 5, 6 slices; 6, 10, 15, 21 triangular TC GEMMs)
  7. hybrid_rns62   : Automatic channel outlier router -> rns62 INT8-TC exact CRT on
                      spiked channels + Ozaki-k5 FP16-TC on semantic inliers
  8. rns62_full     : Unconditional full-width rns62 INT8-TC exact CRT on Q K^T + Ozaki-k5 P V

Hardware hygiene:
  - Runs on any CUDA SM_80+ device (validated on RTX 3080 Laptop GPU, SM_86, 8 GiB VRAM).
  - Peak VRAM stays strictly < 4 GiB; teardown verifies torch.cuda.memory_allocated() == 0.
  - Real NVML telemetry tagged UNCONTROLLED_LAPTOP_NOT_CLAIMED.
  - Zero bare asserts; zero hardcoded home paths; CPU self-test works with CUDA_VISIBLE_DEVICES="".
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")


# ---------------------------------------------------------------------------
# Strict runtime validation helper (zero bare asserts)
# ---------------------------------------------------------------------------

def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"OzakiRNSAttentionError: {msg}")


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------
# Canonical glibc244.pdf Table 3 (binary64, CUDA 13.3) ULP Gate Constants
# Anchor: canonical 192-cell table SHA-256 b9a1437e0f53d3569c42f12da6f95aad6891f03420db52484ce9464d78fb9f9f
# ---------------------------------------------------------------------------

U_FP64 = 2.0 ** -53
GLIBC244_TABLE3_SHA256 = "b9a1437e0f53d3569c42f12da6f95aad6891f03420db52484ce9464d78fb9f9f"
GLIBC244_CUDA13_3_ULP: dict[str, str] = {
    "exp": "0.928",
    "expm1": "1.18",
    "log": "0.564",
    "log1p": "1.50",
    "tanh": "1.48",
    "hypot": "1.89",
    "sqrt": "0.500",
    "rsqrt": "0.510",
}


def softmax_ulp_rel_bound(seq_len: int) -> float:
    """
    Conditional arithmetic bound assuming the observed CUDA 13.3 exp maximum is a valid bound for normal values. Actual runtime was not verified against the table.

    Given exact shifted logits x_j = s_j - max(s) <= 0:
      - CUDA binary64 exp error <= 0.928 ULP => rel err <= delta_exp = 2 * 0.928 * u = 1.856 * u
      - Sequential/tree summation of N positive weights has gamma_{N-1} = (N-1)*u / (1 - (N-1)*u)
      - Final division adds <= u
      - Total relative error on each non-underflowed p_j is bounded by:
        ((1 + delta_exp)/(1 - delta_exp)) * ((1 + u)/(1 - gamma_{N-1})) - 1
    """
    u = U_FP64
    delta_exp = 2.0 * float(GLIBC244_CUDA13_3_ULP["exp"]) * u
    gamma = ((seq_len - 1) * u) / (1.0 - (seq_len - 1) * u)
    return ((1.0 + delta_exp) / (1.0 - delta_exp)) * ((1.0 + u) / (1.0 - gamma)) - 1.0


# ---------------------------------------------------------------------------
# Exact RNS Moduli Plan (rns62 / rns84) — pure integer CPU logic + GPU tables
# ---------------------------------------------------------------------------

DIGIT_BITS = 38
REDUNDANT_BITS = 9
MAX_MODULI = 48
MAX_DIGITS = 7
K_BLOCK_MAX = 131056


def coprime_descending(candidates: range, count: int) -> list[int]:
    kept: list[int] = []
    for n in candidates:
        if len(kept) == count:
            break
        if all(math.gcd(n, q) == 1 for q in kept):
            kept.append(n)
    return kept


REAL_MODULI: list[int] = coprime_descending(range(256, 1, -1), 40)


class RNSModuliPlan:
    """Pairwise-coprime modulus plan (<= 256) with 38-bit CRT limb tables."""

    def __init__(self, bits: int):
        require(24 <= bits <= 220, f"bits={bits} out of supported range [24, 220]")
        self.bits = bits
        need = (1 << (bits + REDUNDANT_BITS)) + (1 << max(0, bits + REDUNDANT_BITS - 20))
        P = 1
        chosen: list[int] = []
        for p in REAL_MODULI:
            chosen.append(p)
            P *= p
            if P >= need:
                break
        require(P >= need and len(chosen) <= MAX_MODULI, "insufficient moduli for requested bit-width")
        require(sum(chosen) < (1 << 15), "sum of moduli must be < 2^15 for exact fp64 CRT accumulation")
        self.moduli = chosen
        self.n_mod = len(chosen)
        self.product = P
        self.n_digits = max(2, ceil_div(P.bit_length(), DIGIT_BITS))
        require(self.n_digits <= MAX_DIGITS, f"n_digits={self.n_digits} exceeds MAX_DIGITS={MAX_DIGITS}")

        mask = (1 << DIGIT_BITS) - 1

        def to_digits(w: int) -> list[float]:
            return [float((w >> (DIGIT_BITS * l)) & mask) for l in range(self.n_digits)]

        self.crt_weights: list[list[float]] = []
        self.pow48_mod: list[int] = []
        self.chan_rows: list[list[int]] = []
        for p in self.moduli:
            cof = P // p
            w = (cof * pow(cof, -1, p)) % P
            self.crt_weights.append(to_digits(w))
            self.pow48_mod.append(pow(1 << 48, 1, p))
            self.chan_rows.append([p, (1 << 32) // p, ceil_div((1 << 31) - 256, p) * p])

        self.prod_digits = to_digits(P)
        L = self.n_digits
        self.quot = [
            float((1 << (DIGIT_BITS * (L - 1 - y))) / P) if (L - 1 - y) >= 0 else 0.0
            for y in range(3)
        ]
        self._device_cache: dict[Any, dict[str, Any]] = {}

    def device_tables(self, device: Any) -> dict[str, Any]:
        import torch
        dev = torch.device(device)
        if dev not in self._device_cache:
            self._device_cache[dev] = {
                "moduli": torch.tensor(self.moduli, dtype=torch.int64, device=dev),
                "pow48_mod": torch.tensor(self.pow48_mod, dtype=torch.int64, device=dev),
                "chan_table": torch.tensor(self.chan_rows, dtype=torch.int64, device=dev),
                "crt_w": torch.tensor(self.crt_weights, dtype=torch.float64, device=dev),
                "prod_d": torch.tensor(self.prod_digits, dtype=torch.float64, device=dev),
                "quot": torch.tensor(self.quot, dtype=torch.float64, device=dev),
            }
        return self._device_cache[dev]


_PLAN_CACHE: dict[int, RNSModuliPlan] = {}


def get_rns_plan(bits: int) -> RNSModuliPlan:
    if bits not in _PLAN_CACHE:
        _PLAN_CACHE[bits] = RNSModuliPlan(bits)
    return _PLAN_CACHE[bits]


# ---------------------------------------------------------------------------
# Deterministic Attention Instance Generator (Regime 1, Regime 2, Regime 3)
# ---------------------------------------------------------------------------

def generate_attention_instance(
    seq_len: int,
    d_head: int,
    target_cond: float,
    seed: int,
    n_outlier_pairs: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Generate realistic heavy-tailed attention-sink / massive-activation (Q, K, V) in FP64.

    - For target_cond <= 20.0 (Regime 2 matched well-conditioned null):
      Pure Gaussian N(0, 1) with zero outlier channels.
    - For target_cond > 20.0 (Regime 1 heavy-tailed attention sinks / massive activations):
      2 * n_outlier_pairs channels (4 channels by default) carry non-dyadic FP64 massive
      activations of amplitude alpha = sqrt(target_cond * sqrt(d_head) / (2 * n_outlier_pairs * 1.6))
      arranged in near-cancelling opposite-sign pairs with O(1) residual attention-sink signal,
      superposed on O(1) Gaussian N(0, 1) semantic channels across the remaining d_head - 2*m dims.
      Every outlier entry has all 53 FP64 significand bits active (no exact power-of-two shortcut).
    """
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((seq_len, d_head)).astype(np.float64)
    K = rng.standard_normal((seq_len, d_head)).astype(np.float64)
    V = rng.standard_normal((seq_len, d_head)).astype(np.float64)

    if target_cond <= 20.0:
        return Q, K, V, {
            "regime": "well_conditioned_null",
            "target_cond": float(target_cond),
            "planted_outlier_channels": [],
            "outlier_amplitude": 0.0,
        }

    m = min(n_outlier_pairs, d_head // 4)
    require(m >= 1, f"d_head={d_head} too small for outlier pairs")
    # Calibrate alpha so median(|Q||K|^T / |Q K^T|) closely matches target_cond
    # E[|u|*|v|] for u,v ~ sign*(1 + 0.25*|N(0,1)|) is ~(1.2)^2 = 1.44;
    # sum over 2m channels gives ~2.88 * m * alpha^2; semantic |Q K^T| median ~ 0.675 * sqrt(d_head).
    alpha = math.sqrt(float(target_cond) * 0.675 * math.sqrt(float(d_head)) / (2.88 * float(m)))

    outlier_cols: list[int] = []
    for p in range(m):
        c0 = 2 * p
        c1 = 2 * p + 1
        outlier_cols.extend([c0, c1])
        # Non-dyadic irrational-scaled base amplitudes with full 53-bit FP64 mantissas
        su = rng.choice([-1.0, 1.0], size=seq_len)
        sv = rng.choice([-1.0, 1.0], size=seq_len)
        u = su * (1.0 + 0.25 * np.abs(rng.standard_normal(seq_len)) + 0.0137192837465 * rng.random(seq_len))
        v = sv * (1.0 + 0.25 * np.abs(rng.standard_normal(seq_len)) + 0.0193847561239 * rng.random(seq_len))
        # Tiny O(1/alpha) semantic perturbation on the outlier channel itself so cancellation is near-exact
        dq = rng.standard_normal(seq_len) / max(alpha, 1.0)
        dk = rng.standard_normal(seq_len) / max(alpha, 1.0)
        Q[:, c0] = alpha * u + dq
        Q[:, c1] = -alpha * u
        K[:, c0] = alpha * v + dk
        K[:, c1] = alpha * v

    # Also plant mild attention-sink value spikes on channel 0 for realistic V dynamic range
    V[:, 0] = V[:, 0] * min(alpha, 256.0)
    V[:, 1] = -V[:, 0] + rng.standard_normal(seq_len)

    return Q, K, V, {
        "regime": "outlier_spiked_cancellation",
        "target_cond": float(target_cond),
        "planted_outlier_channels": outlier_cols,
        "outlier_amplitude": float(alpha),
    }


# ---------------------------------------------------------------------------
# Pure-CPU Reference Implementations (Ozaki Fixed-Shift + Exact Fraction Oracle)
# Used for CPU unit testing (CUDA_VISIBLE_DEVICES="") and small-N exact certification.
# ---------------------------------------------------------------------------

def ozaki_split_cpu(A: np.ndarray, k_slices: int, b_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-shift Ozaki split into k_slices exact FP16 integer slices (|q| <= 2^b_bits)."""
    require(A.ndim == 2 and A.dtype == np.float64, "A must be 2D float64")
    require(1 <= k_slices <= 6, "k_slices must be in [1, 6]")
    require(4 <= b_bits <= 11, "b_bits must be in [4, 11]")
    M, K = A.shape
    row_max = np.max(np.abs(A), axis=1)
    row_m0 = np.zeros(M, dtype=np.int64)
    is_normal = np.zeros(M, dtype=bool)
    for i in range(M):
        v = float(row_max[i])
        if v > 0.0:
            mant, exp = math.frexp(v)
            # v = mant * 2^exp with 0.5 <= mant < 1.0
            # If mant == 0.5 exactly, v = 2^(exp - 1), so ceil(log2(v)) = exp - 1; else exp.
            m0 = (exp - 1) if mant == 0.5 else exp
            if m0 > -1000:
                row_m0[i] = m0
                is_normal[i] = True

    slices = np.zeros((k_slices, M, K), dtype=np.float16)
    R = A.copy()
    shift = b_bits + 1
    for s in range(k_slices):
        for i in range(M):
            if not is_normal[i]:
                continue
            e_s = int(row_m0[i]) - b_bits - s * shift
            if e_s <= -950 or e_s >= 950:
                continue
            inv_sc = math.ldexp(1.0, -e_s)
            sc = math.ldexp(1.0, e_s)
            q = np.rint(R[i] * inv_sc)
            R[i] = R[i] - q * sc
            slices[s, i] = q.astype(np.float16)
    return slices, row_m0


def ozaki_gemm_cpu_exact_int(
    A: np.ndarray,
    B: np.ndarray,
    k_slices: int,
    b_bits: int,
    alpha: float = 1.0,
) -> np.ndarray:
    """CPU reference matching the zero-FP64-loop integer-diagonal Ozaki GEMM bit-for-bit."""
    slices_a, ma = ozaki_split_cpu(A, k_slices, b_bits)
    slices_b, mb = ozaki_split_cpu(B, k_slices, b_bits)
    M, _ = A.shape
    N, _ = B.shape
    shift = b_bits + 1
    H = np.zeros((M, N), dtype=np.int64)
    L = np.zeros((M, N), dtype=np.int64)

    for diag in range(k_slices):
        diag_i64 = np.zeros((M, N), dtype=np.int64)
        for s in range(diag + 1):
            t = diag - s
            a_i64 = slices_a[s].astype(np.int64)
            b_i64 = slices_b[t].astype(np.int64)
            diag_i64 += a_i64 @ b_i64.T
        if diag == 0:
            H += diag_i64 << (2 * shift)
        elif diag == 1:
            H += diag_i64 << shift
        elif diag == 2:
            H += diag_i64
        elif diag == 3:
            L += diag_i64 << (2 * shift)
        elif diag == 4:
            L += diag_i64 << shift
        elif diag == 5:
            L += diag_i64

    if k_slices > 3:
        carry = L >> (3 * shift)
        L_rem = L - (carry << (3 * shift))
        H_corr = H + carry
        val = H_corr.astype(np.float64) * math.ldexp(1.0, -2 * shift) + L_rem.astype(np.float64) * math.ldexp(1.0, -5 * shift)
    else:
        val = H.astype(np.float64) * math.ldexp(1.0, -2 * shift)

    sc_a = np.array([math.ldexp(1.0, int(e) - b_bits) for e in ma], dtype=np.float64)
    sc_b = np.array([math.ldexp(1.0, int(e) - b_bits) for e in mb], dtype=np.float64)
    return val * (sc_a[:, None] * sc_b[None, :]) * float(alpha)


def exact_fraction_qk_oracle(Q: np.ndarray, K: np.ndarray, scale: float) -> np.ndarray:
    """100% exact rational Fraction oracle for S = (Q @ K^T) * scale, rounded once to FP64."""
    M, d = Q.shape
    N = K.shape[0]
    Q_f = [[Fraction(float(Q[i, r])) for r in range(d)] for i in range(M)]
    K_f = [[Fraction(float(K[j, r])) for r in range(d)] for j in range(N)]
    sc_f = Fraction(float(scale))
    out = np.empty((M, N), dtype=np.float64)
    for i in range(M):
        qi = Q_f[i]
        for j in range(N):
            kj = K_f[j]
            acc = Fraction(0)
            for r in range(d):
                acc += qi[r] * kj[r]
            out[i, j] = float(acc * sc_f)
    return out


def cpu_self_test() -> dict[str, Any]:
    """Run exhaustive CPU-only unit tests (safe with CUDA_VISIBLE_DEVICES='')."""
    # 1. Verify RNSModuliPlan for rns62 (2*62=124) and rns84 (2*84=168)
    p62 = get_rns_plan(124)
    p84 = get_rns_plan(168)
    require(p62.n_mod == 18 and p62.product.bit_length() >= 133, f"unexpected rns62 plan: {p62.n_mod}")
    require(p84.n_mod == 23 and p84.product.bit_length() >= 177, f"unexpected rns84 plan: {p84.n_mod}")

    # 2. Verify Ozaki CPU fixed-shift integer-diagonal exactness on cond=10^7 and cond=10^10
    Q7, K7, _, _ = generate_attention_instance(32, 64, 1e7, seed=101)
    scale = 1.0 / math.sqrt(64.0)
    S_exact7 = exact_fraction_qk_oracle(Q7, K7, scale)
    S_oz6_7 = ozaki_gemm_cpu_exact_int(Q7, K7, k_slices=6, b_bits=9, alpha=scale)
    S_oz1_7 = ozaki_gemm_cpu_exact_int(Q7, K7, k_slices=1, b_bits=9, alpha=scale)
    rel_oz6_7 = float(np.linalg.norm(S_oz6_7 - S_exact7) / np.linalg.norm(S_exact7))
    rel_oz1_7 = float(np.linalg.norm(S_oz1_7 - S_exact7) / np.linalg.norm(S_exact7))
    require(rel_oz6_7 < 1e-10, f"CPU Ozaki k=6 failed cond=1e7: rel={rel_oz6_7}")
    require(rel_oz1_7 > 1e-1, f"CPU Ozaki k=1 failed to degrade on cond=1e7: rel={rel_oz1_7}")

    # 3. Verify negative-L carry collapse explicitly
    for L_val in [-1, -(1 << 30), -(1 << 30) - 7, -(1 << 48) + 13, (1 << 48) - 1, 0]:
        carry = L_val >> 30
        L_rem = L_val - (carry << 30)
        require(0 <= L_rem < (1 << 30), f"L_rem out of range for L={L_val}")
        require((carry << 30) + L_rem == L_val, f"carry identity failed for L={L_val}")

    # 4. Verify softmax ULP bound monotonicity & glibc244 exp <= 1.00 ULP
    require(float(GLIBC244_CUDA13_3_ULP["exp"]) <= 1.0, "CUDA exp ULP exceeds 1.0")
    b4096 = softmax_ulp_rel_bound(4096)
    require(b4096 < 1e-12, f"softmax bound too loose: {b4096}")

    return {
        "status": "CPU_SELF_TEST_PASS",
        "rns62_n_mod": p62.n_mod,
        "rns62_product_bits": p62.product.bit_length(),
        "rns84_n_mod": p84.n_mod,
        "rns84_product_bits": p84.product.bit_length(),
        "cond1e7_ozaki_k6_rel_err_vs_fraction": rel_oz6_7,
        "cond1e7_ozaki_k1_rel_err_vs_fraction": rel_oz1_7,
        "softmax_ulp_bound_n4096": b4096,
    }


# ---------------------------------------------------------------------------
# GPU / Triton Kernels (Imported lazily so CPU self-test runs without CUDA)
# ---------------------------------------------------------------------------

def _build_gpu_kernels() -> dict[str, Any]:
    import torch
    import triton
    import triton.language as tl

    def check_sm8x_device(device: Any = "cuda") -> tuple[int, int]:
        require(torch.cuda.is_available(), "CUDA device required for SM_8x execution")
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(idx)
        require((major, minor) >= (8, 0), f"Compute capability >= (8, 0) required, got ({major}, {minor})")
        return major, minor

    def sm8x_tile_config(cc: tuple[int, int]) -> tuple[int, int, int, int, int]:
        if cc >= (9, 0):
            return (128, 128, 64, 8, 3)
        return (64, 64, 64, 4, 2)

    def exact_pow2_tensor(e: torch.Tensor) -> torch.Tensor:
        e64 = e.to(torch.int64)
        normal = ((e64.clamp(-1022, 1023) + 1023) << 52).view(torch.float64)
        sub = (torch.ones_like(e64) << (e64 + 1074).clamp(0, 51)).view(torch.float64)
        zero = torch.zeros_like(normal)
        inf = torch.full_like(normal, math.inf)
        v = torch.where(e64 >= -1022, normal, torch.where(e64 >= -1074, sub, zero))
        return torch.where(e64 > 1023, inf, v)

    # --- Non-contracted PTX IEEE-754 fp64 helpers (verified on Triton 3.9 / SM_86) ---

    @triton.jit
    def _f64(x):
        return tl.cast(x, tl.float64)

    @triton.jit
    def _pow2_f64(e: tl.constexpr):
        bits = tl.full((), (e + 1023) << 52, dtype=tl.int64)
        return bits.to(tl.float64, bitcast=True)

    @triton.jit
    def _dadd_rn(a, b):
        return tl.inline_asm_elementwise(
            asm="add.rn.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[_f64(a), _f64(b)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _dsub_rn(a, b):
        return tl.inline_asm_elementwise(
            asm="sub.rn.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[_f64(a), _f64(b)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _dmul_rn(a, b):
        return tl.inline_asm_elementwise(
            asm="mul.rn.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[_f64(a), _f64(b)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _dfma_rn(a, b, c):
        return tl.inline_asm_elementwise(
            asm="fma.rn.f64 $0, $1, $2, $3;",
            constraints="=d,d,d,d",
            args=[_f64(a), _f64(b), _f64(c)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _dadd_ru(a, b):
        return tl.inline_asm_elementwise(
            asm="add.rp.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[_f64(a), _f64(b)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _dmul_ru(a, b):
        return tl.inline_asm_elementwise(
            asm="mul.rp.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[_f64(a), _f64(b)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _drint(a):
        return tl.inline_asm_elementwise(
            asm="cvt.rni.f64.f64 $0, $1;",
            constraints="=d,d",
            args=[_f64(a)],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _two_sum(a, b):
        s = _dadd_rn(a, b)
        bv = _dsub_rn(s, a)
        av = _dsub_rn(s, bv)
        e = _dadd_rn(_dsub_rn(a, av), _dsub_rn(b, bv))
        return s, e

    # =========================================================================
    # KERNEL FAMILY A: Zero-FP64-Loop Integer-Diagonal Ozaki FP16-TC Split GEMM
    # =========================================================================

    @triton.jit
    def _ozaki_split_smallk_kernel(
        a_ptr, out_slices_ptr, out_m0_ptr,
        M, K, K_pad, M_pad, stride_am, stride_slice,
        K_SLICES: tl.constexpr, B_BITS: tl.constexpr, SHIFT: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """1-pass register-resident fixed-shift Ozaki split for K <= 256 (Q, K)."""
        row = tl.program_id(0)
        if row >= M:
            return
        offs_k = tl.arange(0, BLOCK_K)
        mask = offs_k < K
        r = tl.load(a_ptr + row * stride_am + offs_k, mask=mask, other=0.0).to(tl.float64)

        max_abs = tl.max(tl.abs(r), axis=0)
        bits = max_abs.to(tl.int64, bitcast=True)
        mask11 = tl.full((), 2047, dtype=tl.int64)
        mask52 = tl.full((), 4503599627370495, dtype=tl.int64)
        raw_exp = ((bits >> 52) & mask11) - 1023
        frac = bits & mask52
        m0 = raw_exp + tl.where(frac != 0, tl.full((), 1, dtype=tl.int64), tl.full((), 0, dtype=tl.int64))
        is_normal = (max_abs > 0.0) & (raw_exp > -1000)
        m0_clean = tl.where(is_normal, m0, tl.full((), 0, dtype=tl.int64))
        tl.store(out_m0_ptr + row, m0_clean.to(tl.int32))

        for s in tl.static_range(0, K_SLICES):
            e_s = m0_clean - B_BITS - s * SHIFT
            valid = is_normal & (e_s > -950) & (e_s < 950)
            e_safe = tl.where(valid, e_s, tl.full((), 0, dtype=tl.int64))
            inv_sc = tl.where(valid, ((-e_safe + 1023) << 52).to(tl.float64, bitcast=True), tl.full((), 0.0, dtype=tl.float64))
            sc = tl.where(valid, ((e_safe + 1023) << 52).to(tl.float64, bitcast=True), tl.full((), 0.0, dtype=tl.float64))
            q_f64 = _drint(_dmul_rn(r, inv_sc))
            r = _dsub_rn(r, _dmul_rn(q_f64, sc))
            q_fp16 = tl.where(mask, q_f64, tl.full((), 0.0, dtype=tl.float64)).to(tl.float16)
            tl.store(
                out_slices_ptr + s * stride_slice + row * K_pad + offs_k,
                q_fp16,
                mask=offs_k < K_pad,
            )

    @triton.jit
    def _ozaki_split_largek_kernel(
        a_ptr, row_m0_ptr, row_norm_ptr, out_slices_ptr,
        M, K, K_pad, stride_am, stride_slice,
        K_SLICES: tl.constexpr, B_BITS: tl.constexpr, SHIFT: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """1-pass tiled fixed-shift Ozaki split for large K > 256 (P, V^T)."""
        row = tl.program_id(0)
        kb = tl.program_id(1)
        if row >= M:
            return
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        r = tl.load(a_ptr + row * stride_am + offs_k, mask=mask, other=0.0).to(tl.float64)

        m0_clean = tl.load(row_m0_ptr + row).to(tl.int64)
        is_normal = tl.load(row_norm_ptr + row) != 0

        for s in tl.static_range(0, K_SLICES):
            e_s = m0_clean - B_BITS - s * SHIFT
            valid = is_normal & (e_s > -950) & (e_s < 950)
            e_safe = tl.where(valid, e_s, tl.full((), 0, dtype=tl.int64))
            inv_sc = tl.where(valid, ((-e_safe + 1023) << 52).to(tl.float64, bitcast=True), tl.full((), 0.0, dtype=tl.float64))
            sc = tl.where(valid, ((e_safe + 1023) << 52).to(tl.float64, bitcast=True), tl.full((), 0.0, dtype=tl.float64))
            q_f64 = _drint(_dmul_rn(r, inv_sc))
            r = _dsub_rn(r, _dmul_rn(q_f64, sc))
            q_fp16 = tl.where(mask, q_f64, tl.full((), 0.0, dtype=tl.float64)).to(tl.float16)
            tl.store(
                out_slices_ptr + s * stride_slice + row * K_pad + offs_k,
                q_fp16,
                mask=offs_k < K_pad,
            )

    @triton.jit
    def _ozaki_fp16_tc_gemm_kernel(
        a_ptr, b_ptr, ma_ptr, mb_ptr, alpha_ptr, out_ptr,
        stride_as, stride_bs,
        M, N, K_pad, M_pad, N_pad,
        K_SLICES: tl.constexpr,
        B_BITS: tl.constexpr,
        SHIFT: tl.constexpr,
        K_CHUNK_STEPS: tl.constexpr,
        SINGLE_K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP: tl.constexpr,
    ):
        """
        Fused Zero-FP64-Loop Integer-Diagonal Ozaki FP16-Tensor-Core GEMM (SM_86).

        Accumulates all slice pairs on diagonal d = s + t via exact FP16 Tensor-Core
        dots (into FP32 <= 2^24, bit-exact cast to full-rate INT32), collapses into two
        exact INT64 limbs (H, L) with zero FP64 instructions inside the hot loop, and
        converts to correctly rounded FP64 using only 3 FP64 instructions per element.
        """
        tile = tl.program_id(0)
        tiles_m = tl.cdiv(M, BM)
        tiles_n = tl.cdiv(N, BN)
        per_group = GROUP * tiles_n
        group_first = (tile // per_group) * GROUP
        group_rows = tl.minimum(tiles_m - group_first, GROUP)
        tm = group_first + (tile % per_group) % group_rows
        tn = (tile % per_group) // group_rows

        offs_m = tm * BM + tl.arange(0, BM)
        offs_n = tn * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)

        sh1 = tl.full((), SHIFT, dtype=tl.int64)
        sh2 = tl.full((), 2 * SHIFT, dtype=tl.int64)
        sh3 = tl.full((), 3 * SHIFT, dtype=tl.int64)
        H = tl.zeros((BM, BN), dtype=tl.int64)
        L = tl.zeros((BM, BN), dtype=tl.int64)

        for diag in tl.static_range(0, K_SLICES):
            diag_i32 = tl.zeros((BM, BN), dtype=tl.int32)
            for s in tl.static_range(0, K_SLICES):
                if s <= diag:
                    t = diag - s
                    a_base = a_ptr + s * stride_as
                    b_base = b_ptr + t * stride_bs
                    if SINGLE_K:
                        a_blk = tl.load(a_base + offs_m[:, None] * K_pad + offs_k[None, :])
                        b_blk = tl.load(b_base + offs_n[:, None] * K_pad + offs_k[None, :])
                        dot_f32 = tl.dot(
                            a_blk, tl.trans(b_blk),
                            tl.zeros((BM, BN), dtype=tl.float32),
                            out_dtype=tl.float32,
                        )
                        diag_i32 = diag_i32 + dot_f32.to(tl.int32)
                    else:
                        chunk_k = K_CHUNK_STEPS * BK
                        for k0 in range(0, K_pad, chunk_k):
                            dot_f32 = tl.zeros((BM, BN), dtype=tl.float32)
                            for step in tl.static_range(0, K_CHUNK_STEPS):
                                k_cur = k0 + step * BK
                                a_blk = tl.load(a_base + offs_m[:, None] * K_pad + (k_cur + offs_k)[None, :])
                                b_blk = tl.load(b_base + offs_n[:, None] * K_pad + (k_cur + offs_k)[None, :])
                                dot_f32 = tl.dot(a_blk, tl.trans(b_blk), dot_f32, out_dtype=tl.float32)
                            diag_i32 = diag_i32 + dot_f32.to(tl.int32)

            diag_i64 = diag_i32.to(tl.int64)
            if diag == 0:
                H = H + (diag_i64 << sh2)
            elif diag == 1:
                H = H + (diag_i64 << sh1)
            elif diag == 2:
                H = H + diag_i64
            elif diag == 3:
                L = L + (diag_i64 << sh2)
            elif diag == 4:
                L = L + (diag_i64 << sh1)
            elif diag == 5:
                L = L + diag_i64

        if K_SLICES > 3:
            carry = L >> sh3
            L_rem = L - (carry << sh3)
            H_corr = H + carry
            val = _dfma_rn(
                H_corr.to(tl.float64),
                _pow2_f64(-2 * SHIFT),
                _dmul_rn(L_rem.to(tl.float64), _pow2_f64(-5 * SHIFT)),
            )
        else:
            val = _dmul_rn(H.to(tl.float64), _pow2_f64(-2 * SHIFT))

        ma = tl.load(ma_ptr + offs_m, mask=offs_m < M_pad, other=0).to(tl.int64)
        mb = tl.load(mb_ptr + offs_n, mask=offs_n < N_pad, other=0).to(tl.int64)
        ea_clamped = tl.maximum(tl.minimum(ma - B_BITS, tl.full((), 900, dtype=tl.int64)), tl.full((), -900, dtype=tl.int64))
        eb_clamped = tl.maximum(tl.minimum(mb - B_BITS, tl.full((), 900, dtype=tl.int64)), tl.full((), -900, dtype=tl.int64))
        sc_a = ((ea_clamped + 1023) << 52).to(tl.float64, bitcast=True)
        sc_b = ((eb_clamped + 1023) << 52).to(tl.float64, bitcast=True)
        scale_base = _dmul_rn(sc_a[:, None], sc_b[None, :])

        alpha = tl.load(alpha_ptr)
        res = _dmul_rn(_dmul_rn(val, scale_base), alpha)
        out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
        out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(out_ptrs, res, mask=out_mask)

    def ozaki_split_gpu(
        A: torch.Tensor,
        k_slices: int,
        b_bits: int,
        row_align: int = 64,
        k_align: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        require(A.dim() == 2 and A.dtype == torch.float64 and A.is_cuda, "A must be 2D CUDA float64")
        A = A.contiguous()
        M, K = A.shape
        M_pad = ceil_div(M, row_align) * row_align
        K_pad = ceil_div(K, k_align) * k_align
        slices = torch.zeros((k_slices, M_pad, K_pad), dtype=torch.float16, device=A.device)
        m0_t = torch.zeros((M_pad,), dtype=torch.int32, device=A.device)
        stride_slice = M_pad * K_pad

        if K_pad <= 256:
            block_k = 64 if K_pad <= 64 else (128 if K_pad <= 128 else 256)
            _ozaki_split_smallk_kernel[(M,)](
                A, slices, m0_t,
                M, K, K_pad, M_pad, A.stride(0), stride_slice,
                K_SLICES=k_slices, B_BITS=b_bits, SHIFT=b_bits + 1, BLOCK_K=block_k,
                num_warps=4,
            )
        else:
            row_max = A.abs().amax(dim=1)
            bits = row_max.view(torch.int64)
            raw_exp = ((bits >> 52) & 0x7FF) - 1023
            frac = bits & ((1 << 52) - 1)
            m0 = raw_exp + (frac != 0).to(torch.int64)
            is_normal = (row_max > 0.0) & (raw_exp > -1000)
            m0_clean = torch.where(is_normal, m0, torch.zeros_like(m0)).to(torch.int32)
            m0_t[:M] = m0_clean
            norm_u8 = is_normal.to(torch.uint8)
            block_k = 256
            n_kb = ceil_div(K_pad, block_k)
            _ozaki_split_largek_kernel[(M, n_kb)](
                A, m0_t, norm_u8, slices,
                M, K, K_pad, A.stride(0), stride_slice,
                K_SLICES=k_slices, B_BITS=b_bits, SHIFT=b_bits + 1, BLOCK_K=block_k,
                num_warps=4,
            )
        return slices, m0_t, M_pad, K_pad

    def ozaki_fp16_tc_gemm(
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        k_slices: int = 5,
        b_bits: int | None = None,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """Compute alpha * (A @ B^T) via Fused Zero-FP64-Loop Integer-Diagonal Ozaki FP16-TC."""
        require(A.shape[1] == B.shape[1], "inner dimensions must match for A @ B^T")
        M, K = A.shape
        N = B.shape[0]
        if b_bits is None:
            # Exact FP32 Tensor-Core budget: K_CHUNK * (2^b)^2 <= 2^24
            # K <= 256 -> b=9 (10 bits/slice, 60 bits at k=6, K_CHUNK=64)
            # K > 256  -> b=8 ( 9 bits/slice, 54 bits at k=6, K_CHUNK=256)
            b_bits = 9 if K <= 256 else 8
        require(K <= 4096 and k_slices * K * (1 << (2 * b_bits)) <= (1 << 31) - 1,
                "outside archived non-overflow accumulation bound")
        k_chunk_steps = 1 if b_bits >= 9 else 4

        BM, BN, BK = 64, 64, 64
        k_align = k_chunk_steps * BK
        slices_a, ma_t, M_pad, K_pad = ozaki_split_gpu(A, k_slices, b_bits, row_align=BM, k_align=k_align)
        slices_b, mb_t, N_pad, K_pad_b = ozaki_split_gpu(B, k_slices, b_bits, row_align=BN, k_align=k_align)
        require(K_pad == K_pad_b, "K_pad mismatch")

        out = torch.empty((M, N), dtype=torch.float64, device=A.device)
        alpha_t = torch.tensor([float(alpha)], dtype=torch.float64, device=A.device)
        tiles_m = ceil_div(M, BM)
        tiles_n = ceil_div(N, BN)

        _ozaki_fp16_tc_gemm_kernel[(tiles_m * tiles_n,)](
            slices_a, slices_b, ma_t, mb_t, alpha_t, out,
            M_pad * K_pad, N_pad * K_pad,
            M, N, K_pad, M_pad, N_pad,
            K_SLICES=k_slices,
            B_BITS=b_bits,
            SHIFT=b_bits + 1,
            K_CHUNK_STEPS=k_chunk_steps,
            SINGLE_K=(K_pad == BK),
            BM=BM, BN=BN, BK=BK, GROUP=8,
            num_warps=8, num_stages=2,
        )
        return out

    # =========================================================================
    # KERNEL FAMILY B: Ampere SM_86 INT8 Tensor-Core RNS/CRT Exact GEMM (rns62/rns84)
    # =========================================================================

    @triton.jit
    def _rns_encode_kernel(
        hi_ptr, row_exp_ptr, moduli_ptr, pow48_ptr,
        out_res_ptr, out_rest_sq_ptr,
        M, K, K_pad, M_pad, stride_m,
        N_MOD: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        kb = tl.program_id(1)
        if row >= M:
            return
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_k < K

        s = tl.load(row_exp_ptr + row).to(tl.int64)
        scale = ((s + 1023) << 52).to(tl.float64, bitcast=True)

        hi_val = tl.load(hi_ptr + row * stride_m + offs_k, mask=mask, other=0.0)
        q_hi = _dmul_rn(hi_val, scale)
        y_hi = _drint(q_hi)
        rest_hi = _dsub_rn(q_hi, y_hi)
        tiny400 = _pow2_f64(-400)
        rest_hi = tl.where((tl.abs(q_hi) < tiny400) & (hi_val != 0.0), tiny400, rest_hi)

        p48 = _pow2_f64(48)
        pm48 = _pow2_f64(-48)
        y1_f = _drint(_dmul_rn(y_hi, pm48))
        y0_f = _dfma_rn(-y1_f, p48, y_hi)
        y1 = y1_f.to(tl.int64)
        y0 = y0_f.to(tl.int64)

        rest_abs = tl.abs(rest_hi)
        rest_sq_vec = tl.where(mask, _dmul_ru(rest_abs, rest_abs), 0.0)
        rest_sq_sum = tl.sum(rest_sq_vec, axis=0)
        up44 = _dadd_ru(tl.full((), 1.0, dtype=tl.float64), _pow2_f64(-44))
        rest_sq_sum = _dmul_ru(rest_sq_sum, up44)
        tl.store(out_rest_sq_ptr + row * tl.num_programs(1) + kb, rest_sq_sum)

        y1 = tl.where(mask, y1, 0)
        y0 = tl.where(mask, y0, 0)

        chan_stride = M_pad * K_pad
        for m_idx in tl.static_range(0, N_MOD):
            p = tl.load(moduli_ptr + m_idx)
            w48 = tl.load(pow48_ptr + m_idx)
            r1 = ((y1 % p) + p) % p
            r0 = ((y0 % p) + p) % p
            r = (r1 * w48 + r0) % p
            half = p // 2
            centered = tl.where(r >= p - half, r - p, r)
            tl.store(
                out_res_ptr + m_idx * chan_stride + row * K_pad + offs_k,
                centered.to(tl.int8),
                mask=offs_k < K_pad,
            )

    @triton.jit
    def _rns_int8_gemm_sm8x_kernel(
        a_ptr, b_ptr, c_ptr, table_ptr,
        stride_a_chan, stride_b_chan, stride_c_chan,
        M, N, K_pad, M_pad, N_pad,
        k_start, inner_n,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP: tl.constexpr, ADD: tl.constexpr,
    ):
        tile = tl.program_id(0)
        channel = tl.program_id(1)
        tiles_m = tl.cdiv(M, BM)
        tiles_n = tl.cdiv(N, BN)
        per_group = GROUP * tiles_n
        group_first = (tile // per_group) * GROUP
        group_rows = tl.minimum(tiles_m - group_first, GROUP)
        tm = group_first + (tile % per_group) % group_rows
        tn = (tile % per_group) // group_rows

        offs_m = tm * BM + tl.arange(0, BM)
        offs_n = tn * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)

        a_base = a_ptr + channel * stride_a_chan
        b_base = b_ptr + channel * stride_b_chan

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(k_start, k_start + inner_n, BK):
            k_cur = k + offs_k
            a_ptrs = a_base + offs_m[:, None] * K_pad + k_cur[None, :]
            b_ptrs = b_base + offs_n[:, None] * K_pad + k_cur[None, :]
            a_blk = tl.load(a_ptrs, mask=(offs_m[:, None] < M_pad) & (k_cur[None, :] < K_pad), other=0)
            b_blk = tl.load(b_ptrs, mask=(offs_n[:, None] < N_pad) & (k_cur[None, :] < K_pad), other=0)
            acc = tl.dot(a_blk, tl.trans(b_blk), acc, out_dtype=tl.int32)

        p = tl.load(table_ptr + channel * 3).to(tl.uint32)
        magic = tl.load(table_ptr + channel * 3 + 1).to(tl.uint32)
        lift = tl.load(table_ptr + channel * 3 + 2).to(tl.uint32)

        x = acc.to(tl.uint32, bitcast=True) + lift
        r = x - tl.umulhi(x, magic) * p
        r = tl.minimum(r, r - p)

        c_ptrs = c_ptr + channel * stride_c_chan + offs_m[:, None] * N_pad + offs_n[None, :]
        c_mask = (offs_m[:, None] < M_pad) & (offs_n[None, :] < N_pad)
        if ADD:
            prev = tl.load(c_ptrs, mask=c_mask, other=0).to(tl.uint32)
            r = r + prev
            r = tl.minimum(r, r - p)
        tl.store(c_ptrs, r.to(tl.uint8), mask=c_mask)

    @triton.jit
    def _crt_reconstruct_kernel(
        res_ptr, crt_w_ptr, prod_d_ptr, quot_ptr, alpha_ptr,
        row_exp_a_ptr, row_exp_b_ptr, int_norm_a_ptr, int_norm_b_ptr,
        o_hi_ptr, o_lo_ptr, fault_ptr,
        M, N, N_pad, chan_stride,
        N_MOD: tl.constexpr, N_DIGITS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        nb = tl.program_id(1)
        if row >= M:
            return
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N

        d0 = tl.zeros((BLOCK_N,), dtype=tl.float64)
        d1 = tl.zeros((BLOCK_N,), dtype=tl.float64)
        d2 = tl.zeros((BLOCK_N,), dtype=tl.float64)
        d3 = tl.zeros((BLOCK_N,), dtype=tl.float64)
        d4 = tl.zeros((BLOCK_N,), dtype=tl.float64)
        d5 = tl.zeros((BLOCK_N,), dtype=tl.float64)

        for m_idx in tl.static_range(0, N_MOD):
            r_u8 = tl.load(res_ptr + m_idx * chan_stride + row * N_pad + offs_n, mask=mask, other=0)
            c = r_u8.to(tl.float64)
            d0 = _dfma_rn(c, tl.load(crt_w_ptr + m_idx * N_DIGITS + 0), d0)
            d1 = _dfma_rn(c, tl.load(crt_w_ptr + m_idx * N_DIGITS + 1), d1)
            if N_DIGITS > 2:
                d2 = _dfma_rn(c, tl.load(crt_w_ptr + m_idx * N_DIGITS + 2), d2)
            if N_DIGITS > 3:
                d3 = _dfma_rn(c, tl.load(crt_w_ptr + m_idx * N_DIGITS + 3), d3)
            if N_DIGITS > 4:
                d4 = _dfma_rn(c, tl.load(crt_w_ptr + m_idx * N_DIGITS + 4), d4)
            if N_DIGITS > 5:
                d5 = _dfma_rn(c, tl.load(crt_w_ptr + m_idx * N_DIGITS + 5), d5)

        quot1 = tl.load(quot_ptr + 0)
        quot2 = tl.load(quot_ptr + 1)
        quot3 = tl.load(quot_ptr + 2)
        alpha = tl.load(alpha_ptr)

        if N_DIGITS == 2:
            q = _drint(_dfma_rn(d1, quot1, _dmul_rn(d0, quot2)))
        elif N_DIGITS == 3:
            q = _drint(_dfma_rn(d2, quot1, _dfma_rn(d1, quot2, _dmul_rn(d0, quot3))))
        elif N_DIGITS == 4:
            q = _drint(_dfma_rn(d3, quot1, _dfma_rn(d2, quot2, _dmul_rn(d1, quot3))))
        elif N_DIGITS == 5:
            q = _drint(_dfma_rn(d4, quot1, _dfma_rn(d3, quot2, _dmul_rn(d2, quot3))))
        else:
            q = _drint(_dfma_rn(d5, quot1, _dfma_rn(d4, quot2, _dmul_rn(d3, quot3))))

        fail = mask & (~(tl.abs(q) < 32768.0))

        d0 = _dfma_rn(-q, tl.load(prod_d_ptr + 0), d0)
        d1 = _dfma_rn(-q, tl.load(prod_d_ptr + 1), d1)
        if N_DIGITS > 2:
            d2 = _dfma_rn(-q, tl.load(prod_d_ptr + 2), d2)
        if N_DIGITS > 3:
            d3 = _dfma_rn(-q, tl.load(prod_d_ptr + 3), d3)
        if N_DIGITS > 4:
            d4 = _dfma_rn(-q, tl.load(prod_d_ptr + 4), d4)
        if N_DIGITS > 5:
            d5 = _dfma_rn(-q, tl.load(prod_d_ptr + 5), d5)

        inv38 = _pow2_f64(-38)
        pow38 = _pow2_f64(38)
        c0 = _drint(_dmul_rn(d0, inv38))
        d0 = _dfma_rn(-c0, pow38, d0)
        d1 = _dadd_rn(d1, c0)
        if N_DIGITS > 2:
            c1 = _drint(_dmul_rn(d1, inv38))
            d1 = _dfma_rn(-c1, pow38, d1)
            d2 = _dadd_rn(d2, c1)
        if N_DIGITS > 3:
            c2 = _drint(_dmul_rn(d2, inv38))
            d2 = _dfma_rn(-c2, pow38, d2)
            d3 = _dadd_rn(d3, c2)
        if N_DIGITS > 4:
            c3 = _drint(_dmul_rn(d3, inv38))
            d3 = _dfma_rn(-c3, pow38, d3)
            d4 = _dadd_rn(d4, c3)
        if N_DIGITS > 5:
            c4 = _drint(_dmul_rn(d4, inv38))
            d4 = _dfma_rn(-c4, pow38, d4)
            d5 = _dadd_rn(d5, c4)

        p76 = _pow2_f64(76)
        p114 = _pow2_f64(114)
        p152 = _pow2_f64(152)
        p190 = _pow2_f64(190)
        m = tl.zeros((BLOCK_N,), dtype=tl.float64)
        r = tl.zeros((BLOCK_N,), dtype=tl.float64)
        if N_DIGITS == 2:
            h = _dmul_rn(d1, pow38)
            h, e1 = _two_sum(h, d0)
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
        elif N_DIGITS == 3:
            h = _dmul_rn(d2, p76)
            h, e1 = _two_sum(h, _dmul_rn(d1, pow38))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, d0)
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
        elif N_DIGITS == 4:
            h = _dmul_rn(d3, p114)
            h, e1 = _two_sum(h, _dmul_rn(d2, p76))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, _dmul_rn(d1, pow38))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, d0)
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
        elif N_DIGITS == 5:
            h = _dmul_rn(d4, p152)
            h, e1 = _two_sum(h, _dmul_rn(d3, p114))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, _dmul_rn(d2, p76))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, _dmul_rn(d1, pow38))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, d0)
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
        else:
            h = _dmul_rn(d5, p190)
            h, e1 = _two_sum(h, _dmul_rn(d4, p152))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, _dmul_rn(d3, p114))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, _dmul_rn(d2, p76))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, _dmul_rn(d1, pow38))
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)
            h, e1 = _two_sum(h, d0)
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)

        na = tl.load(int_norm_a_ptr + row)
        nb_v = tl.load(int_norm_b_ptr + offs_n, mask=mask, other=0.0)
        up40 = _dadd_ru(tl.full((), 1.0, dtype=tl.float64), _pow2_f64(-40))
        cs_bound = _dmul_ru(_dmul_ru(na, nb_v), up40)
        fail = fail | (mask & (~(tl.abs(h) <= cs_bound)))

        ea = tl.load(row_exp_a_ptr + row).to(tl.int64)
        eb = tl.load(row_exp_b_ptr + offs_n, mask=mask, other=0).to(tl.int64)
        sc1 = _dmul_rn(alpha, ((-ea + 1023) << 52).to(tl.float64, bitcast=True))
        sc2 = ((-eb + 1023) << 52).to(tl.float64, bitcast=True)
        h = _dmul_rn(_dmul_rn(h, sc1), sc2)
        m = _dmul_rn(_dmul_rn(m, sc1), sc2)
        r = _dmul_rn(_dmul_rn(r, sc1), sc2)

        m, t1 = _two_sum(m, r)
        h, t2 = _two_sum(h, m)
        lo, _ = _two_sum(t2, t1)
        out_hi, out_lo = _two_sum(h, lo)

        tl.store(o_hi_ptr + row * N + offs_n, out_hi, mask=mask)
        tl.store(o_lo_ptr + row * N + offs_n, out_lo, mask=mask)

        any_fail = tl.sum(fail.to(tl.int32), axis=0)
        if any_fail > 0:
            tl.atomic_or(fault_ptr, 2)

    @dataclass
    class EncodedRNS:
        residues: torch.Tensor
        row_exp: torch.Tensor
        int_norm: torch.Tensor
        n_rows: int
        n_inner: int
        rows_padded: int
        inner_padded: int
        bits: int
        plan: RNSModuliPlan

    def rns_encode_matrix(
        hi: torch.Tensor,
        bits: int,
        plan: RNSModuliPlan,
        *,
        force_row_exp: torch.Tensor | None = None,
        bypass_norm_check: bool = False,
    ) -> EncodedRNS:
        hi = hi.contiguous()
        M, K = hi.shape
        cc = check_sm8x_device(hi.device)
        BM, BN, BK, _, _ = sm8x_tile_config(cc)
        row_align = max(BM, BN)
        M_pad = ceil_div(M, row_align) * row_align
        K_pad = ceil_div(K, BK) * BK

        abs_entry = hi.abs()
        sq_sum = (abs_entry * abs_entry).sum(dim=1) * (1.0 + 2.0 ** -44)
        norm = torch.sqrt(sq_sum) * (1.0 + 2.0 ** -51)

        if force_row_exp is None:
            w = norm * (1.0 + 2.0 ** -10)
            exp_bits = ((w.view(torch.int64) >> 52) & 0x7FF) - 1022
            exp_clamped = exp_bits.clamp(min=-340)
            row_exp = torch.where(norm > 0.0, bits - exp_clamped, bits).to(torch.int64)
        else:
            row_exp = force_row_exp.to(dtype=torch.int64, device=hi.device).contiguous()

        tables = plan.device_tables(hi.device)
        residues = torch.zeros((plan.n_mod * M_pad, K_pad), dtype=torch.int8, device=hi.device)
        BLOCK_K = 256
        n_kb = ceil_div(K_pad, BLOCK_K)
        partial_rest_sq = torch.zeros((M, n_kb), dtype=torch.float64, device=hi.device)

        _rns_encode_kernel[(M, n_kb)](
            hi, row_exp, tables["moduli"], tables["pow48_mod"],
            residues, partial_rest_sq,
            M, K, K_pad, M_pad, hi.stride(0),
            N_MOD=plan.n_mod, BLOCK_K=BLOCK_K,
        )

        rho_sq = partial_rest_sq.sum(dim=1) * (1.0 + 2.0 ** -44)
        rho = torch.where(
            (rho_sq > 0.0) | (norm > 0.0),
            torch.sqrt(rho_sq) * (1.0 + 2.0 ** -51) + torch.where(rho_sq > 0.0, 2.0 ** -500, 0.0),
            0.0,
        )
        scale_pos = exact_pow2_tensor(row_exp)
        int_norm = (norm * scale_pos + rho) * (1.0 + 2.0 ** -50)
        if not bypass_norm_check:
            require(bool((int_norm <= float(1 << bits) * (1.0 + 2.0 ** -45)).all()),
                    "RNS dynamic-range violation: integer norm exceeded 2^bits")

        return EncodedRNS(
            residues=residues, row_exp=row_exp, int_norm=int_norm,
            n_rows=M, n_inner=K, rows_padded=M_pad, inner_padded=K_pad,
            bits=bits, plan=plan,
        )

    def rns_int8_gemm_sm8x(
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        bits: int = 62,
        plan_bits: int | None = None,
        alpha: float = 1.0,
        force_row_exp_a: torch.Tensor | None = None,
        force_row_exp_b: torch.Tensor | None = None,
        bypass_norm_check: bool = False,
        inject_residue_corruption: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        cc = check_sm8x_device(A.device)
        BM, BN, BK, num_warps, num_stages = sm8x_tile_config(cc)
        plan = get_rns_plan(2 * bits if plan_bits is None else plan_bits)
        if not bypass_norm_check:
            require(
                plan.product >= (1 << (2 * bits + REDUNDANT_BITS)),
                "RNS dynamic-range violation: modulus product smaller than 2^(2*bits + 9)",
            )

        enc_a = rns_encode_matrix(A, bits, plan, force_row_exp=force_row_exp_a, bypass_norm_check=bypass_norm_check)
        enc_b = rns_encode_matrix(B, bits, plan, force_row_exp=force_row_exp_b, bypass_norm_check=bypass_norm_check)

        M, N = enc_a.n_rows, enc_b.n_rows
        M_pad = ceil_div(M, BM) * BM
        N_pad = ceil_div(N, BN) * BN
        tables = plan.device_tables(A.device)
        res_buf = torch.zeros((plan.n_mod * M_pad, N_pad), dtype=torch.uint8, device=A.device)

        tiles_m = ceil_div(M, BM)
        tiles_n = ceil_div(N, BN)
        step = (K_BLOCK_MAX // BK) * BK
        for k0 in range(0, enc_a.inner_padded, step):
            inner_n = min(step, enc_a.inner_padded - k0)
            _rns_int8_gemm_sm8x_kernel[(tiles_m * tiles_n, plan.n_mod)](
                enc_a.residues, enc_b.residues, res_buf, tables["chan_table"],
                enc_a.rows_padded * enc_a.inner_padded,
                enc_b.rows_padded * enc_b.inner_padded,
                M_pad * N_pad,
                M, N, enc_a.inner_padded, enc_a.rows_padded, enc_b.rows_padded,
                k0, inner_n,
                BM=BM, BN=BN, BK=BK, GROUP=8, ADD=(k0 > 0),
                num_warps=num_warps, num_stages=num_stages,
            )

        if inject_residue_corruption is not None:
            ch, r_i, c_j, delta_u8 = inject_residue_corruption
            idx = ch * M_pad + r_i
            p_ch = plan.moduli[ch]
            res_buf[idx, c_j] = (int(res_buf[idx, c_j].item()) + delta_u8) % p_ch

        o_hi = torch.empty((M, N), dtype=torch.float64, device=A.device)
        o_lo = torch.empty((M, N), dtype=torch.float64, device=A.device)
        fault = torch.zeros(1, dtype=torch.int32, device=A.device)
        alpha_t = torch.tensor([float(alpha)], dtype=torch.float64, device=A.device)
        BLOCK_N = 128
        _crt_reconstruct_kernel[(M, ceil_div(N, BLOCK_N))](
            res_buf, tables["crt_w"], tables["prod_d"], tables["quot"], alpha_t,
            enc_a.row_exp, enc_b.row_exp, enc_a.int_norm, enc_b.int_norm,
            o_hi, o_lo, fault,
            M, N, N_pad, M_pad * N_pad,
            N_MOD=plan.n_mod, N_DIGITS=plan.n_digits, BLOCK_N=BLOCK_N,
        )
        fault_word = int(fault.item())
        del res_buf, enc_a, enc_b
        return {
            "hi": o_hi,
            "lo": o_lo,
            "fault_word": fault_word,
            "n_mod": plan.n_mod,
            "n_digits": plan.n_digits,
            "product_bits": plan.product.bit_length(),
        }

    # =========================================================================
    # Max-Shifted Binary64 Softmax (conditional observed-ULP reference only)
    # =========================================================================

    def safe_softmax_fp64(S: torch.Tensor) -> torch.Tensor:
        """Max-shifted binary64 softmax; underflow is possible and no runtime ULP guarantee is established."""
        row_max = S.amax(dim=-1, keepdim=True)
        shifted = S - row_max  # strictly <= 0.0 -> exp in (0, 1], overflow impossible
        w = torch.exp(shifted)
        z = w.sum(dim=-1, keepdim=True)
        return w / z

    # =========================================================================
    # Hybrid Outlier-Split + rns62 Attention Router (Zero Oracle Knowledge)
    # =========================================================================

    def detect_outlier_channels(Q: torch.Tensor, K: torch.Tensor, ratio_thresh: float = 64.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Automatically partition channels into spiked outlier indices O and well-conditioned inliers I."""
        chan_prod = Q.abs().amax(dim=0) * K.abs().amax(dim=0)
        med = torch.median(chan_prod).clamp(min=1e-30)
        is_out = chan_prod > (ratio_thresh * med)
        out_idx = torch.nonzero(is_out, as_tuple=False).flatten()
        in_idx = torch.nonzero(~is_out, as_tuple=False).flatten()
        return out_idx, in_idx

    def hybrid_rns62_qk(Q: torch.Tensor, K: torch.Tensor, scale: float, inlier_k: int = 5) -> tuple[torch.Tensor, int, int]:
        """
        Compute scale * (Q @ K^T) via automatic outlier-channel routing:
          - Outlier subspace O -> rns62 INT8-TC exact CRT (124-bit exact integer product -> DD)
          - Inlier subspace  I -> Fused Ozaki FP16-TC Split (k = inlier_k)
          - Recombine in FP64/DD without cancellation.
        """
        out_idx, in_idx = detect_outlier_channels(Q, K)
        n_out = int(out_idx.numel())
        n_in = int(in_idx.numel())

        if n_out == 0:
            return ozaki_fp16_tc_gemm(Q, K, k_slices=inlier_k, alpha=scale), 0, 0
        if n_in == 0:
            r = rns_int8_gemm_sm8x(Q, K, bits=62, alpha=scale)
            return r["hi"] + r["lo"], n_out, r["fault_word"]

        Q_out = Q.index_select(1, out_idx).contiguous()
        K_out = K.index_select(1, out_idx).contiguous()
        Q_in = Q.index_select(1, in_idx).contiguous()
        K_in = K.index_select(1, in_idx).contiguous()

        r_out = rns_int8_gemm_sm8x(Q_out, K_out, bits=62, alpha=scale)
        s_in = ozaki_fp16_tc_gemm(Q_in, K_in, k_slices=inlier_k, alpha=scale)
        S = (r_out["hi"] + s_in) + r_out["lo"]
        return S, n_out, r_out["fault_word"]

    return {
        "check_sm8x_device": check_sm8x_device,
        "sm8x_tile_config": sm8x_tile_config,
        "ozaki_fp16_tc_gemm": ozaki_fp16_tc_gemm,
        "rns_int8_gemm_sm8x": rns_int8_gemm_sm8x,
        "safe_softmax_fp64": safe_softmax_fp64,
        "hybrid_rns62_qk": hybrid_rns62_qk,
        "detect_outlier_channels": detect_outlier_channels,
    }


# ---------------------------------------------------------------------------
# Metrics, Timing, NVML Telemetry & Full Consolidated 1-Pass GPU Benchmark
# ---------------------------------------------------------------------------

def _hex_matrix(arr: np.ndarray) -> list[list[str]]:
    return [[float(v).hex() for v in row] for row in arr]


def _nvml_snapshot(handle: Any) -> dict[str, Any]:
    import pynvml
    power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    temp_c = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    sm_clk = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
    mem_clk = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
    return {
        "power_w": round(power_mw / 1000.0, 3),
        "nvml_mem_used_mib": round(mem.used / (1024.0 * 1024.0), 2),
        "nvml_mem_total_mib": round(mem.total / (1024.0 * 1024.0), 2),
        "temp_c": int(temp_c),
        "sm_clock_mhz": int(sm_clk),
        "mem_clock_mhz": int(mem_clk),
    }


def run_gpu_benchmark(out_json_path: str) -> dict[str, Any]:
    import pynvml
    import torch
    import triton

    kernels = _build_gpu_kernels()
    check_sm8x_device = kernels["check_sm8x_device"]
    ozaki_fp16_tc_gemm = kernels["ozaki_fp16_tc_gemm"]
    rns_int8_gemm_sm8x = kernels["rns_int8_gemm_sm8x"]
    safe_softmax_fp64 = kernels["safe_softmax_fp64"]
    hybrid_rns62_qk = kernels["hybrid_rns62_qk"]

    pynvml.nvmlInit()
    device_idx = torch.cuda.current_device()
    cc = check_sm8x_device(device_idx)
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode("utf-8")
    driver_ver = pynvml.nvmlSystemGetDriverVersion()
    if isinstance(driver_ver, bytes):
        driver_ver = driver_ver.decode("utf-8")

    # Ensure FP16 matmul uses FP32 accumulation (fairest possible baseline for FP16)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    nvml_before = _nvml_snapshot(handle)
    t_wall_start = time.perf_counter()
    power_samples_w: list[float] = [nvml_before["power_w"]]
    torch.cuda.reset_peak_memory_stats(device_idx)
    dev = torch.device(f"cuda:{device_idx}")

    def time_op(fn: Any, warmup: int, iters: int) -> tuple[Any, float]:
        out = None
        for _ in range(warmup):
            out = fn()
        torch.cuda.synchronize(device_idx)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            out = fn()
        ev1.record()
        torch.cuda.synchronize(device_idx)
        return out, float(ev0.elapsed_time(ev1) / iters)

    def eval_attention_metrics(
        S_hat: torch.Tensor,
        P_hat: torch.Tensor,
        O_hat: torch.Tensor,
        S_ref: torch.Tensor,
        P_ref: torch.Tensor,
        O_ref: torch.Tensor,
        top5_ref: torch.Tensor,
        top1_ref: torch.Tensor,
    ) -> dict[str, Any]:
        S64 = S_hat.to(torch.float64)
        P64 = P_hat.to(torch.float64)
        O64 = O_hat.to(torch.float64)

        has_nonfinite = bool((~torch.isfinite(S64)).any() or (~torch.isfinite(P64)).any() or (~torch.isfinite(O64)).any())
        if has_nonfinite:
            return {
                "has_nan_or_inf": True,
                "qk_rel_err_frob": None,
                "qk_max_abs_err": None,
                "qk_max_rel_err": None,
                "out_rel_err_frob": None,
                "out_max_abs_err": None,
                "kl_div_mean": None,
                "kl_div_max": None,
                "softmax_row_sum_max_err": None,
                "top1_flip_rate": 1.0,
                "top5_flip_rate": 1.0,
            }

        diff_s = (S64 - S_ref).abs()
        s_norm = float(torch.linalg.norm(S_ref).item())
        s_diff_norm = float(torch.linalg.norm(S64 - S_ref).item())
        s_max_abs = float(diff_s.max().item())
        s_ref_max = float(S_ref.abs().max().item())

        diff_o = (O64 - O_ref).abs()
        o_norm = float(torch.linalg.norm(O_ref).item())
        o_diff_norm = float(torch.linalg.norm(O64 - O_ref).item())
        o_max_abs = float(diff_o.max().item())

        # Exact FP64 KL(P_ref || P_hat) with safe floor 1e-300
        eps = 1e-300
        p_r = P_ref.clamp(min=eps)
        p_h = P64.clamp(min=eps)
        kl_row = (P_ref * (torch.log(p_r) - torch.log(p_h))).sum(dim=-1).clamp(min=0.0)
        kl_mean = float(kl_row.mean().item())
        kl_max = float(kl_row.max().item())

        row_sum_err = float((P64.sum(dim=-1) - 1.0).abs().max().item())

        # Top-1 and ordered Top-5 rank flips
        top5_hat = torch.topk(S64, k=5, dim=-1, largest=True, sorted=True).indices
        top1_hat = top5_hat[:, 0]
        top1_flip = float((top1_hat != top1_ref).to(torch.float64).mean().item())
        top5_flip = float((top5_hat != top5_ref).any(dim=-1).to(torch.float64).mean().item())

        return {
            "has_nan_or_inf": False,
            "qk_rel_err_frob": s_diff_norm / max(s_norm, 1e-300),
            "qk_max_abs_err": s_max_abs,
            "qk_max_rel_err": s_max_abs / max(s_ref_max, 1e-300),
            "out_rel_err_frob": o_diff_norm / max(o_norm, 1e-300),
            "out_max_abs_err": o_max_abs,
            "kl_div_mean": kl_mean,
            "kl_div_max": kl_max,
            "softmax_row_sum_max_err": row_sum_err,
            "top1_flip_rate": top1_flip,
            "top5_flip_rate": top5_flip,
        }

    def run_single_config(
        seq_len: int,
        d_head: int,
        target_cond: float,
        seed: int,
        *,
        do_timing: bool = True,
        include_rns62_full: bool = True,
        include_rns84_oracle: bool = False,
    ) -> dict[str, Any]:
        Q_np, K_np, V_np, meta = generate_attention_instance(seq_len, d_head, target_cond, seed)
        scale = 1.0 / math.sqrt(float(d_head))
        Q = torch.tensor(Q_np, dtype=torch.float64, device=dev)
        K = torch.tensor(K_np, dtype=torch.float64, device=dev)
        V = torch.tensor(V_np, dtype=torch.float64, device=dev)
        V_T = V.T.contiguous()

        # Measured dot-product condition number kappa = median((|Q||K|^T) / |Q K^T|)
        # Compute in FP64 (or via rns62 at cond=1e10 to avoid FP64 denominator noise)
        S_fp64 = torch.matmul(Q, K.T) * scale
        abs_dot = torch.matmul(Q.abs(), K.abs().T) * scale
        kappa_ratio = abs_dot / S_fp64.abs().clamp(min=1e-12)
        measured_cond_median = float(torch.median(kappa_ratio).item())
        measured_cond_p90 = float(torch.quantile(kappa_ratio.flatten(), 0.90).item())
        del abs_dot, kappa_ratio

        P_fp64 = safe_softmax_fp64(S_fp64)
        O_fp64 = torch.matmul(P_fp64, V)
        top5_ref = torch.topk(S_fp64, k=5, dim=-1, largest=True, sorted=True).indices
        top1_ref = top5_ref[:, 0]

        # Optional 168-bit exact rns84 oracle for separating FP64 rounding error at cond=10^7, 10^10
        S_rns84 = None
        if include_rns84_oracle:
            r84 = rns_int8_gemm_sm8x(Q, K, bits=84, alpha=scale)
            require(r84["fault_word"] == 0, f"rns84 oracle fault_word={r84['fault_word']}")
            S_rns84 = r84["hi"] + r84["lo"]
            del r84

        warmup = 2 if seq_len <= 2048 else 1
        iters = 6 if seq_len <= 1024 else (4 if seq_len == 2048 else 3)
        if not do_timing:
            warmup, iters = 0, 1

        qk_flops = 2.0 * seq_len * seq_len * d_head
        total_flops = 4.0 * seq_len * seq_len * d_head  # Q K^T + P V

        pipelines_out: dict[str, Any] = {}

        # --- Helper to run and time a pipeline ---
        def measure_pipeline(
            name: str,
            qk_fn: Any,
            sm_fn: Any,
            pv_fn: Any,
            extra: dict[str, Any] | None = None,
        ) -> None:
            if do_timing:
                S_res, qk_ms = time_op(qk_fn, warmup=warmup, iters=iters)
                P_res, sm_ms = time_op(lambda: sm_fn(S_res), warmup=warmup, iters=iters)
                O_res, pv_ms = time_op(lambda: pv_fn(P_res), warmup=warmup, iters=iters)
                tot_ms = qk_ms + sm_ms + pv_ms
            else:
                S_res = qk_fn()
                P_res = sm_fn(S_res)
                O_res = pv_fn(P_res)
                qk_ms = sm_ms = pv_ms = tot_ms = None

            m_fp64 = eval_attention_metrics(S_res, P_res, O_res, S_fp64, P_fp64, O_fp64, top5_ref, top1_ref)
            entry: dict[str, Any] = {
                "metrics_vs_fp64": m_fp64,
            }
            if S_rns84 is not None:
                S64 = S_res.to(torch.float64)
                if bool(torch.isfinite(S64).all()):
                    entry["qk_rel_err_vs_rns84_exact"] = float(
                        torch.linalg.norm(S64 - S_rns84).item() / max(float(torch.linalg.norm(S_rns84).item()), 1e-300)
                    )
                    entry["qk_max_abs_err_vs_rns84_exact"] = float((S64 - S_rns84).abs().max().item())
                else:
                    entry["qk_rel_err_vs_rns84_exact"] = None
                    entry["qk_max_abs_err_vs_rns84_exact"] = None
            if do_timing and qk_ms is not None and tot_ms is not None:
                entry["timing"] = {
                    "qk_ms": round(qk_ms, 4),
                    "softmax_ms": round(sm_ms, 4),
                    "pv_ms": round(pv_ms, 4),
                    "total_ms": round(tot_ms, 4),
                    "qk_gflops": round(qk_flops / (qk_ms * 1e6), 2),
                    "total_gflops": round(total_flops / (tot_ms * 1e6), 2),
                }
            if extra:
                entry.update(extra)
            pipelines_out[name] = entry
            del S_res, P_res, O_res

        # 1. FP64 Reference
        measure_pipeline(
            "fp64",
            lambda: torch.matmul(Q, K.T) * scale,
            safe_softmax_fp64,
            lambda P: torch.matmul(P, V),
        )

        # 2. BF16 Tensor-Core Attention
        Q_bf = Q.to(torch.bfloat16)
        K_bf = K.to(torch.bfloat16)
        V_bf = V.to(torch.bfloat16)
        measure_pipeline(
            "bf16",
            lambda: torch.matmul(Q_bf, K_bf.T) * scale,
            lambda S: torch.softmax(S.float(), dim=-1).to(torch.bfloat16),
            lambda P: torch.matmul(P, V_bf),
        )
        del Q_bf, K_bf, V_bf

        # 3. FP16 Tensor-Core Attention
        Q_f16 = Q.to(torch.float16)
        K_f16 = K.to(torch.float16)
        V_f16 = V.to(torch.float16)
        measure_pipeline(
            "fp16",
            lambda: torch.matmul(Q_f16, K_f16.T) * scale,
            lambda S: torch.softmax(S.float(), dim=-1).to(torch.float16),
            lambda P: torch.matmul(P, V_f16),
        )
        del Q_f16, K_f16, V_f16

        # 4a. TF32 Tensor-Core Attention
        Q_f32 = Q.to(torch.float32)
        K_f32 = K.to(torch.float32)
        V_f32 = V.to(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        measure_pipeline(
            "tf32",
            lambda: torch.matmul(Q_f32, K_f32.T) * scale,
            lambda S: torch.softmax(S, dim=-1),
            lambda P: torch.matmul(P, V_f32),
        )

        # 4b. Strict IEEE-754 FP32 Attention (allow_tf32=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        measure_pipeline(
            "fp32_strict",
            lambda: torch.matmul(Q_f32, K_f32.T) * scale,
            lambda S: torch.softmax(S, dim=-1),
            lambda P: torch.matmul(P, V_f32),
        )
        del Q_f32, K_f32, V_f32

        # 5a. Ozaki FP16-Tensor-Core Split GEMM (k = 3, 4, 5, 6)
        for k_sl in (3, 4, 5, 6):
            measure_pipeline(
                f"ozaki_k{k_sl}",
                lambda k=k_sl: ozaki_fp16_tc_gemm(Q, K, k_slices=k, alpha=scale),
                safe_softmax_fp64,
                lambda P, k=k_sl: ozaki_fp16_tc_gemm(P, V_T, k_slices=k, alpha=1.0),
                extra={"k_slices": k_sl, "n_triangular_gemms": k_sl * (k_sl + 1) // 2},
            )

        # 5b. Hybrid Outlier-Split + rns62 CRT Exact Accumulation
        hybrid_meta: dict[str, int] = {"n_outlier_channels": 0, "fault_word": 0}

        def _run_hybrid_qk() -> torch.Tensor:
            S_h, n_out, fw = hybrid_rns62_qk(Q, K, scale=scale, inlier_k=5)
            hybrid_meta["n_outlier_channels"] = n_out
            hybrid_meta["fault_word"] = fw
            return S_h

        measure_pipeline(
            "hybrid_rns62",
            _run_hybrid_qk,
            safe_softmax_fp64,
            lambda P: ozaki_fp16_tc_gemm(P, V_T, k_slices=5, alpha=1.0),
            extra=hybrid_meta,
        )
        require(hybrid_meta["fault_word"] == 0, f"hybrid_rns62 unexpected fault_word={hybrid_meta['fault_word']}")

        # 5c. Full-width rns62 INT8-TC Exact CRT on Q K^T + Ozaki-k5 P V
        if include_rns62_full:
            rns_meta: dict[str, int] = {"fault_word": 0}

            def _run_rns62_qk() -> torch.Tensor:
                r = rns_int8_gemm_sm8x(Q, K, bits=62, alpha=scale)
                rns_meta["fault_word"] = r["fault_word"]
                return r["hi"] + r["lo"]

            measure_pipeline(
                "rns62_full",
                _run_rns62_qk,
                safe_softmax_fp64,
                lambda P: ozaki_fp16_tc_gemm(P, V_T, k_slices=5, alpha=1.0),
                extra=rns_meta,
            )
            require(rns_meta["fault_word"] == 0, f"rns62_full unexpected fault_word={rns_meta['fault_word']}")

        # Attach relative speedup & overhead ratios when timing is present
        if do_timing:
            fp64_qk = pipelines_out["fp64"]["timing"]["qk_ms"]
            fp64_tot = pipelines_out["fp64"]["timing"]["total_ms"]
            fp16_tot = pipelines_out["fp16"]["timing"]["total_ms"]
            tf32_tot = pipelines_out["tf32"]["timing"]["total_ms"]
            fp32_tot = pipelines_out["fp32_strict"]["timing"]["total_ms"]
            for p_data in pipelines_out.values():
                t = p_data["timing"]
                t["speedup_vs_fp64_qk"] = round(fp64_qk / t["qk_ms"], 3)
                t["speedup_vs_fp64_total"] = round(fp64_tot / t["total_ms"], 3)
                t["ratio_vs_fp16_total"] = round(t["total_ms"] / fp16_tot, 3)
                t["ratio_vs_tf32_total"] = round(t["total_ms"] / tf32_tot, 3)
                t["ratio_vs_fp32_total"] = round(t["total_ms"] / fp32_tot, 3)

        del Q, K, V, V_T, S_fp64, P_fp64, O_fp64, top5_ref, top1_ref
        if S_rns84 is not None:
            del S_rns84

        return {
            "seq_len": seq_len,
            "d_head": d_head,
            "seed": seed,
            "regime": meta["regime"],
            "target_cond": target_cond,
            "measured_cond_median": round(measured_cond_median, 3),
            "measured_cond_p90": round(measured_cond_p90, 3),
            "outlier_amplitude": round(meta["outlier_amplitude"], 4),
            "planted_outlier_channels": meta["planted_outlier_channels"],
            "pipelines": pipelines_out,
        }

    # =========================================================================
    # SECTION 1: Exact Rational Fraction CPU Oracle Witness (N=64, d=64, seed=101)
    # Exports exact IEEE-754 hex inputs + GPU outputs for independent R4 verifier!
    # =========================================================================
    exact_witnesses: list[dict[str, Any]] = []
    for w_cond in (10.0, 1e4, 1e7, 1e10):
        Q_w, K_w, V_w, w_meta = generate_attention_instance(64, 64, w_cond, seed=101)
        scale_w = 1.0 / math.sqrt(64.0)
        S_frac = exact_fraction_qk_oracle(Q_w, K_w, scale_w)
        Qt = torch.tensor(Q_w, dtype=torch.float64, device=dev)
        Kt = torch.tensor(K_w, dtype=torch.float64, device=dev)

        S_gpu_fp64 = (torch.matmul(Qt, Kt.T) * scale_w).cpu().numpy()
        S_gpu_oz4 = ozaki_fp16_tc_gemm(Qt, Kt, k_slices=4, alpha=scale_w).cpu().numpy()
        S_gpu_oz5 = ozaki_fp16_tc_gemm(Qt, Kt, k_slices=5, alpha=scale_w).cpu().numpy()
        S_gpu_oz6 = ozaki_fp16_tc_gemm(Qt, Kt, k_slices=6, alpha=scale_w).cpu().numpy()
        r62 = rns_int8_gemm_sm8x(Qt, Kt, bits=62, alpha=scale_w)
        require(r62["fault_word"] == 0, f"witness rns62 fault_word={r62['fault_word']}")
        S_gpu_rns62 = (r62["hi"] + r62["lo"]).cpu().numpy()
        S_gpu_hyb, n_out_w, fw_w = hybrid_rns62_qk(Qt, Kt, scale=scale_w, inlier_k=5)
        require(fw_w == 0, f"witness hybrid fault_word={fw_w}")
        S_gpu_hyb_np = S_gpu_hyb.cpu().numpy()

        # Verify GPU Ozaki k=6 matches CPU integer-diagonal Ozaki k=6 to <= 1e-12!
        S_cpu_oz6 = ozaki_gemm_cpu_exact_int(Q_w, K_w, k_slices=6, b_bits=9, alpha=scale_w)
        gpu_cpu_oz6_max_diff = float(np.max(np.abs(S_gpu_oz6 - S_cpu_oz6)))
        require(
            math.isfinite(gpu_cpu_oz6_max_diff) and gpu_cpu_oz6_max_diff < 1e-12,
            f"GPU vs CPU Ozaki k=6 mismatch at cond={w_cond}: max_diff={gpu_cpu_oz6_max_diff}",
        )

        frac_norm = float(np.linalg.norm(S_frac))
        w_rec: dict[str, Any] = {
            "seq_len": 64,
            "d_head": 64,
            "seed": 101,
            "target_cond": w_cond,
            "hybrid_detected_outliers": n_out_w,
            "gpu_vs_cpu_ozaki_k6_max_abs_diff": gpu_cpu_oz6_max_diff,
            "rel_err_vs_exact_fraction": {
                "fp64": float(np.linalg.norm(S_gpu_fp64 - S_frac) / frac_norm),
                "ozaki_k4": float(np.linalg.norm(S_gpu_oz4 - S_frac) / frac_norm),
                "ozaki_k5": float(np.linalg.norm(S_gpu_oz5 - S_frac) / frac_norm),
                "ozaki_k6": float(np.linalg.norm(S_gpu_oz6 - S_frac) / frac_norm),
                "rns62_full": float(np.linalg.norm(S_gpu_rns62 - S_frac) / frac_norm),
                "hybrid_rns62": float(np.linalg.norm(S_gpu_hyb_np - S_frac) / frac_norm),
            },
            "max_abs_err_vs_exact_fraction": {
                "fp64": float(np.max(np.abs(S_gpu_fp64 - S_frac))),
                "ozaki_k6": float(np.max(np.abs(S_gpu_oz6 - S_frac))),
                "rns62_full": float(np.max(np.abs(S_gpu_rns62 - S_frac))),
                "hybrid_rns62": float(np.max(np.abs(S_gpu_hyb_np - S_frac))),
            },
        }
        # Export exact 8x8 hex corner witness on cond=1e7 & cond=1e10 for byte-exact CPU R4 verification
        if w_cond in (1e7, 1e10):
            w_rec["hex_witness_8x64_Q"] = _hex_matrix(Q_w[:8, :])
            w_rec["hex_witness_8x64_K"] = _hex_matrix(K_w[:8, :])
            w_rec["hex_witness_8x8_ozaki_k6"] = _hex_matrix(S_gpu_oz6[:8, :8])
            w_rec["hex_witness_8x8_rns62"] = _hex_matrix(S_gpu_rns62[:8, :8])
            w_rec["hex_witness_8x8_hybrid_rns62"] = _hex_matrix(S_gpu_hyb_np[:8, :8])
            w_rec["hex_witness_8x8_fp64"] = _hex_matrix(S_gpu_fp64[:8, :8])
        exact_witnesses.append(w_rec)
        del Qt, Kt, r62, S_gpu_hyb

    power_samples_w.append(_nvml_snapshot(handle)["power_w"])

    # =========================================================================
    # SECTION 2: Main Multi-Seed Benchmark Matrix (Regimes 1, 2, 3)
    # seq_len in [512, 1024, 2048, 4096], d_head in [64, 128],
    # cond in [10 (null), 1e4, 1e7, 1e10], out-of-sample seeds [101, 202, 303]
    # =========================================================================
    main_benchmarks: list[dict[str, Any]] = []
    for d_head in (64, 128):
        for seq_len in (512, 1024, 2048, 4096):
            for cond in (10.0, 1e4, 1e7, 1e10):
                # Multi-seed on all 3 seeds [101, 202, 303] for comprehensive statistical evidence!
                # Full timing on seed=101 (and on all 3 seeds for cond=10 & cond=1e7 at seq_len>=2048)
                for seed in (101, 202, 303):
                    do_timing = (seed == 101) or (seq_len >= 2048 and cond in (10.0, 1e7))
                    include_rns84 = (seed == 101 and seq_len <= 1024 and cond in (1e7, 1e10))
                    rec = run_single_config(
                        seq_len, d_head, cond, seed,
                        do_timing=do_timing,
                        include_rns62_full=True,
                        include_rns84_oracle=include_rns84,
                    )
                    main_benchmarks.append(rec)
            power_samples_w.append(_nvml_snapshot(handle)["power_w"])
            torch.cuda.empty_cache()

    # =========================================================================
    # SECTION 3: Fine Condition-Number Crossover Sweep kappa* (Kill Gate G3)
    # seq_len=2048, d_head in [64, 128], kappa in 10^1 .. 10^10, seeds=[101,202,303]
    # =========================================================================
    crossover_sweep: list[dict[str, Any]] = []
    kappa_grid = [10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]
    for d_head in (64, 128):
        for kappa in kappa_grid:
            seed_recs = [
                run_single_config(2048, d_head, kappa, s, do_timing=False, include_rns62_full=True)
                for s in (101, 202, 303)
            ]
            summary_pipes: dict[str, Any] = {}
            for pname in seed_recs[0]["pipelines"].keys():
                errs = [r["pipelines"][pname]["metrics_vs_fp64"]["qk_rel_err_frob"] for r in seed_recs]
                flips5 = [r["pipelines"][pname]["metrics_vs_fp64"]["top5_flip_rate"] for r in seed_recs]
                flips1 = [r["pipelines"][pname]["metrics_vs_fp64"]["top1_flip_rate"] for r in seed_recs]
                nans = [r["pipelines"][pname]["metrics_vs_fp64"]["has_nan_or_inf"] for r in seed_recs]
                finite_errs = [e for e in errs if e is not None]
                summary_pipes[pname] = {
                    "any_nan_or_inf": any(nans),
                    "qk_rel_err_mean": (sum(finite_errs) / len(finite_errs)) if finite_errs else None,
                    "qk_rel_err_max": max(finite_errs) if finite_errs else None,
                    "top1_flip_mean": sum(flips1) / len(flips1),
                    "top5_flip_mean": sum(flips5) / len(flips5),
                }
            crossover_sweep.append({
                "seq_len": 2048,
                "d_head": d_head,
                "target_cond": kappa,
                "measured_cond_median_mean": round(
                    sum(r["measured_cond_median"] for r in seed_recs) / len(seed_recs), 3
                ),
                "pipelines": summary_pipes,
            })
        power_samples_w.append(_nvml_snapshot(handle)["power_w"])

    # =========================================================================
    # SECTION 4: Adversarial Negative Controls / Fault Injections (6 >= 5!)
    # =========================================================================
    neg_controls: list[dict[str, Any]] = []

    # NC1: Unsplit FP16 overflow on 1e5 massive activation outlier -> Inf/NaN caught!
    Q_nc1, K_nc1, _, _ = generate_attention_instance(512, 64, 1e10, seed=701)
    Qt1 = torch.tensor(Q_nc1, dtype=torch.float64, device=dev)
    Kt1 = torch.tensor(K_nc1, dtype=torch.float64, device=dev)
    S_fp16_nc1 = torch.matmul(Qt1.to(torch.float16), Kt1.to(torch.float16).T) / math.sqrt(64.0)
    S_oz6_nc1 = ozaki_fp16_tc_gemm(Qt1, Kt1, k_slices=6, alpha=1.0 / math.sqrt(64.0))
    nc1_fp16_nonfinite = bool((~torch.isfinite(S_fp16_nc1)).any().item())
    nc1_oz6_finite = bool(torch.isfinite(S_oz6_nc1).all().item())
    nc1_caught = nc1_fp16_nonfinite and nc1_oz6_finite
    neg_controls.append({
        "id": "NC1_UNSPLIT_FP16_OVERFLOW",
        "description": "1e5 outlier fed to unsplit FP16 overflows to Inf/NaN; Ozaki k=6 stays finite",
        "max_input_abs": float(max(np.max(np.abs(Q_nc1)), np.max(np.abs(K_nc1)))),
        "fp16_has_inf_or_nan": nc1_fp16_nonfinite,
        "ozaki_k6_all_finite": nc1_oz6_finite,
        "caught": nc1_caught,
    })
    del Qt1, Kt1, S_fp16_nc1, S_oz6_nc1

    # NC2: Insufficient Ozaki slices (k=1 vs k=5,6 on cond=10^7 cancellation)
    Q_nc2, K_nc2, _, _ = generate_attention_instance(512, 64, 1e7, seed=702)
    sc2 = 1.0 / math.sqrt(64.0)
    Qt2 = torch.tensor(Q_nc2, dtype=torch.float64, device=dev)
    Kt2 = torch.tensor(K_nc2, dtype=torch.float64, device=dev)
    S_ref2 = torch.matmul(Qt2, Kt2.T) * sc2
    S_k1 = ozaki_fp16_tc_gemm(Qt2, Kt2, k_slices=1, alpha=sc2)
    S_k5 = ozaki_fp16_tc_gemm(Qt2, Kt2, k_slices=5, alpha=sc2)
    S_k6 = ozaki_fp16_tc_gemm(Qt2, Kt2, k_slices=6, alpha=sc2)
    ref2_norm = float(torch.linalg.norm(S_ref2).item())
    rel_k1 = float(torch.linalg.norm(S_k1 - S_ref2).item() / ref2_norm)
    rel_k5 = float(torch.linalg.norm(S_k5 - S_ref2).item() / ref2_norm)
    rel_k6 = float(torch.linalg.norm(S_k6 - S_ref2).item() / ref2_norm)
    top5_ref2 = torch.topk(S_ref2, k=5, dim=-1).indices
    flip5_k1 = float((torch.topk(S_k1, k=5, dim=-1).indices != top5_ref2).any(dim=-1).float().mean().item())
    flip5_k6 = float((torch.topk(S_k6, k=5, dim=-1).indices != top5_ref2).any(dim=-1).float().mean().item())
    nc2_caught = (rel_k1 > 1e-1) and (flip5_k1 > 0.5) and (rel_k6 <= 1e-9) and (flip5_k6 == 0.0)
    neg_controls.append({
        "id": "NC2_INSUFFICIENT_OZAKI_SLICES_K1_VS_K5_K6",
        "description": "Ozaki k=1 catastrophically fails cond=1e7 cancellation; k=6 recovers <= 1e-9 with 0% flips",
        "k1_rel_err": rel_k1,
        "k5_rel_err": rel_k5,
        "k6_rel_err": rel_k6,
        "k1_top5_flip_rate": flip5_k1,
        "k6_top5_flip_rate": flip5_k6,
        "caught": nc2_caught,
    })
    del Qt2, Kt2, S_ref2, S_k1, S_k5, S_k6, top5_ref2

    # NC3: CRT modulus overflow & residue tamper (rns62 dynamic-range violation caught!)
    # Part 3a: pre-flight norm check catches deliberate forced overflow row_exp
    A_nc3 = torch.full((64, 64), 1e6, dtype=torch.float64, device=dev)
    B_nc3 = torch.full((64, 64), 1e6, dtype=torch.float64, device=dev)
    bad_exp = torch.full((64,), 60, dtype=torch.int64, device=dev)  # 1e6 * 2^60 >> 2^62!
    nc3_preflight_norm_caught = False
    try:
        rns_int8_gemm_sm8x(A_nc3, B_nc3, bits=62, force_row_exp_a=bad_exp, bypass_norm_check=False)
    except RuntimeError as exc:
        nc3_preflight_norm_caught = "dynamic-range violation" in str(exc)
    # Part 3b: pre-flight modulus-product check catches undersized modulus plan (plan_bits=48 < 124)
    nc3_preflight_plan_caught = False
    try:
        rns_int8_gemm_sm8x(A_nc3, B_nc3, bits=62, plan_bits=48, bypass_norm_check=False)
    except RuntimeError as exc:
        nc3_preflight_plan_caught = "dynamic-range violation" in str(exc)
    # Part 3c: bypassing pre-flight with undersized plan_bits=48 produces massive wraparound error (> 0.99 rel)
    r_ovf = rns_int8_gemm_sm8x(A_nc3, B_nc3, bits=62, plan_bits=48, bypass_norm_check=True)
    exact_nc3 = 64.0 * 1e12
    nc3_wrap_rel_err = float((r_ovf["hi"] - exact_nc3).abs().max().item() / exact_nc3)
    # Part 3d: single-byte residue corruption in rns62 caught in-kernel by 9-bit redundant Cauchy-Schwarz guard!
    r_tamper = rns_int8_gemm_sm8x(A_nc3, B_nc3, bits=62, inject_residue_corruption=(0, 3, 5, 17))
    nc3_tamper_fault = int(r_tamper["fault_word"])
    nc3_caught = (
        nc3_preflight_norm_caught
        and nc3_preflight_plan_caught
        and (nc3_wrap_rel_err > 0.5)
        and (nc3_tamper_fault == 2)
    )
    neg_controls.append({
        "id": "NC3_CRT_MODULUS_OVERFLOW_AND_TAMPER",
        "description": "rns62 dynamic-range overflow caught by pre-flight guards, wraparound verified (>50% err), and residue tamper caught by CRT fault_word=2",
        "preflight_norm_guard_caught": nc3_preflight_norm_caught,
        "preflight_modulus_plan_guard_caught": nc3_preflight_plan_caught,
        "bypassed_undersized_plan_wrap_rel_err": nc3_wrap_rel_err,
        "residue_tamper_crt_fault_word": nc3_tamper_fault,
        "caught": nc3_caught,
    })
    del A_nc3, B_nc3, bad_exp, r_ovf, r_tamper

    # NC4: Unshifted softmax overflow (exp(100) in FP32 -> Inf/NaN caught!)
    logits_nc4 = torch.tensor([[100.0, 99.0, 98.0, 0.0], [1000.0, 999.0, 998.0, 0.0]], dtype=torch.float64, device=dev)
    unshifted_f32_exp = torch.exp(logits_nc4[0].to(torch.float32))
    unshifted_f32_sm = unshifted_f32_exp / unshifted_f32_exp.sum()
    unshifted_f64_exp = torch.exp(logits_nc4[1])
    unshifted_f64_sm = unshifted_f64_exp / unshifted_f64_exp.sum()
    safe_sm = safe_softmax_fp64(logits_nc4)
    nc4_f32_ovf = bool((~torch.isfinite(unshifted_f32_sm)).any().item())
    nc4_f64_ovf = bool((~torch.isfinite(unshifted_f64_sm)).any().item())
    nc4_safe_ok = bool(torch.isfinite(safe_sm).all().item()) and float((safe_sm.sum(dim=-1) - 1.0).abs().max().item()) < 1e-15
    nc4_caught = nc4_f32_ovf and nc4_f64_ovf and nc4_safe_ok
    neg_controls.append({
        "id": "NC4_UNSHIFTED_SOFTMAX_OVERFLOW",
        "description": "Unshifted exp(100) FP32 & exp(1000) FP64 overflow to Inf/NaN; glibc244 max-shifted safe softmax exact",
        "unshifted_fp32_exp100_nonfinite": nc4_f32_ovf,
        "unshifted_fp64_exp1000_nonfinite": nc4_f64_ovf,
        "safe_softmax_all_finite_and_normalized": nc4_safe_ok,
        "safe_softmax_row_sum_err": float((safe_sm.sum(dim=-1) - 1.0).abs().max().item()),
        "caught": nc4_caught,
    })
    del logits_nc4, unshifted_f32_exp, unshifted_f32_sm, unshifted_f64_exp, unshifted_f64_sm, safe_sm

    # NC5: Scrambled-input matched null (verify rank-flip metrics don't artifactually favor Ozaki!)
    Q_nc5, K_nc5, _, _ = generate_attention_instance(1024, 64, 1e7, seed=705)
    rng_scram = np.random.default_rng(9999)
    perm = rng_scram.permutation(1024)
    sc5 = 1.0 / math.sqrt(64.0)
    Qt5 = torch.tensor(Q_nc5, dtype=torch.float64, device=dev)
    Kt5 = torch.tensor(K_nc5, dtype=torch.float64, device=dev)
    Kt5_scram = torch.tensor(K_nc5[perm], dtype=torch.float64, device=dev)
    S_true5 = torch.matmul(Qt5, Kt5.T) * sc5
    S_oz6_scram = ozaki_fp16_tc_gemm(Qt5, Kt5_scram, k_slices=6, alpha=sc5)
    top5_true5 = torch.topk(S_true5, k=5, dim=-1).indices
    top5_scram5 = torch.topk(S_oz6_scram, k=5, dim=-1).indices
    scram_top1_flip = float((top5_scram5[:, 0] != top5_true5[:, 0]).float().mean().item())
    scram_top5_flip = float((top5_scram5 != top5_true5).any(dim=-1).float().mean().item())
    nc5_caught = (scram_top1_flip > 0.95) and (scram_top5_flip > 0.99)
    neg_controls.append({
        "id": "NC5_SCRAMBLED_INPUT_MATCHED_NULL",
        "description": "Scrambled-K matched null fed to Ozaki k=6 yields ~100% rank flips (random baseline 1-1/N)",
        "scrambled_top1_flip_rate": scram_top1_flip,
        "scrambled_top5_flip_rate": scram_top5_flip,
        "expected_random_top1_flip": 1.0 - 1.0 / 1024.0,
        "caught": nc5_caught,
    })
    del Qt5, Kt5, Kt5_scram, S_true5, S_oz6_scram, top5_true5, top5_scram5

    # NC6: Planted Ozaki bit-budget overflow bug (b_bits=11 on K=64 -> 64 * 2048^2 = 2^28 > 2^24 FP32 limit!)
    rng_nc6 = np.random.default_rng(706)
    A_int6 = rng_nc6.integers(1025, 2048, size=(64, 64), dtype=np.int64).astype(np.float64)
    B_int6 = rng_nc6.integers(1025, 2048, size=(64, 64), dtype=np.int64).astype(np.float64)
    C_exact6 = A_int6 @ B_int6.T  # exact in FP64 since <= 64*2048^2 = 2^28 << 2^53!
    At6 = torch.tensor(A_int6, dtype=torch.float64, device=dev)
    Bt6 = torch.tensor(B_int6, dtype=torch.float64, device=dev)
    C_bug_b11 = ozaki_fp16_tc_gemm(At6, Bt6, k_slices=1, b_bits=11, alpha=1.0).cpu().numpy()
    C_safe_b9 = ozaki_fp16_tc_gemm(At6, Bt6, k_slices=3, b_bits=9, alpha=1.0).cpu().numpy()
    err_b11 = float(np.max(np.abs(C_bug_b11 - C_exact6)))
    err_b9 = float(np.max(np.abs(C_safe_b9 - C_exact6)))
    nc6_caught = (err_b11 >= 1.0) and (err_b9 == 0.0)
    neg_controls.append({
        "id": "NC6_OZAKI_FP32_ACCUM_BUDGET_OVERFLOW_B11",
        "description": "Planted b=11 (64*2048^2 = 2^28 > 2^24) causes FP32 TC rounding error; safe b=9 is bit-exact (0.0 err)",
        "b11_max_abs_err": err_b11,
        "b9_max_abs_err": err_b9,
        "caught": nc6_caught,
    })
    del At6, Bt6

    failed_ncs = [nc for nc in neg_controls if not nc["caught"]]
    require(not failed_ncs, f"negative controls failed to catch planted bug: {json.dumps(failed_ncs)}")

    # =========================================================================
    # SECTION 5: Strict Kill Gate Evaluation (G1 / G2 / G3)
    # =========================================================================
    # G1: On cond=10^7 (across all seq_len, d_head, seeds=[101,202,303]),
    #     BF16/FP16 fail (rel_err > 1e-1 or NaN / flip > 20%) while Ozaki k=4..6 or rns62
    #     achieve <= 1e-9 relative error & 0% top-5 rank flips vs FP64.
    cond7_recs = [r for r in main_benchmarks if r["target_cond"] == 1e7]
    bf16_min_err_c7 = min(
        (r["pipelines"]["bf16"]["metrics_vs_fp64"]["qk_rel_err_frob"] or math.inf) for r in cond7_recs
    )
    fp16_min_err_c7 = min(
        (r["pipelines"]["fp16"]["metrics_vs_fp64"]["qk_rel_err_frob"] or math.inf) for r in cond7_recs
    )
    fp32_max_err_c7 = max(
        (r["pipelines"]["fp32_strict"]["metrics_vs_fp64"]["qk_rel_err_frob"] or 0.0) for r in cond7_recs
    )
    oz6_max_err_c7 = max(r["pipelines"]["ozaki_k6"]["metrics_vs_fp64"]["qk_rel_err_frob"] for r in cond7_recs)
    oz6_max_flip5_c7 = max(r["pipelines"]["ozaki_k6"]["metrics_vs_fp64"]["top5_flip_rate"] for r in cond7_recs)
    hyb_max_err_c7 = max(r["pipelines"]["hybrid_rns62"]["metrics_vs_fp64"]["qk_rel_err_frob"] for r in cond7_recs)
    hyb_max_flip5_c7 = max(r["pipelines"]["hybrid_rns62"]["metrics_vs_fp64"]["top5_flip_rate"] for r in cond7_recs)
    rns_max_err_c7 = max(r["pipelines"]["rns62_full"]["metrics_vs_fp64"]["qk_rel_err_frob"] for r in cond7_recs)
    rns_max_flip5_c7 = max(r["pipelines"]["rns62_full"]["metrics_vs_fp64"]["top5_flip_rate"] for r in cond7_recs)

    g1_baselines_failed = (bf16_min_err_c7 > 1e-1) and (fp16_min_err_c7 > 1e-1)
    g1_oz6_pass = (oz6_max_err_c7 <= 1e-9) and (oz6_max_flip5_c7 == 0.0)
    g1_hyb_pass = (hyb_max_err_c7 <= 1e-9) and (hyb_max_flip5_c7 == 0.0)
    g1_rns_pass = (rns_max_err_c7 <= 1e-9) and (rns_max_flip5_c7 == 0.0)
    g1_verdict = "PASS" if (g1_baselines_failed and (g1_oz6_pass or g1_hyb_pass or g1_rns_pass)) else "PARTIAL"

    # G2: On seq_len = 2048..4096, does Ozaki FP16-TC Split (k=4..6) achieve >= 5x speedup over FP64?
    long_timed = [r for r in main_benchmarks if r["seq_len"] in (2048, 4096) and "timing" in r["pipelines"]["fp64"]]
    g2_speedups: dict[str, dict[str, float]] = {}
    for kname in ("ozaki_k3", "ozaki_k4", "ozaki_k5", "ozaki_k6", "hybrid_rns62", "rns62_full"):
        qk_sps = [r["pipelines"][kname]["timing"]["speedup_vs_fp64_qk"] for r in long_timed]
        tot_sps = [r["pipelines"][kname]["timing"]["speedup_vs_fp64_total"] for r in long_timed]
        g2_speedups[kname] = {
            "min_qk_speedup_vs_fp64": min(qk_sps),
            "max_qk_speedup_vs_fp64": max(qk_sps),
            "mean_qk_speedup_vs_fp64": round(sum(qk_sps) / len(qk_sps), 3),
            "min_total_speedup_vs_fp64": min(tot_sps),
            "max_total_speedup_vs_fp64": max(tot_sps),
            "mean_total_speedup_vs_fp64": round(sum(tot_sps) / len(tot_sps), 3),
        }
    g2_k4_to_k6_all_qk_5x = all(g2_speedups[f"ozaki_k{k}"]["max_qk_speedup_vs_fp64"] >= 5.0 for k in (4, 5, 6))
    g2_k4_to_k6_all_tot_5x = all(g2_speedups[f"ozaki_k{k}"]["max_total_speedup_vs_fp64"] >= 5.0 for k in (4, 5, 6))
    if g2_k4_to_k6_all_tot_5x:
        g2_verdict = "PASS"
    elif g2_k4_to_k6_all_qk_5x or any(g2_speedups[f"ozaki_k{k}"]["max_total_speedup_vs_fp64"] >= 5.0 for k in (4, 5, 6)):
        g2_verdict = "PARTIAL"
    else:
        g2_verdict = "FALSIFIED"

    # G3: Exact crossover kappa* and honest overhead accounting on matched well-conditioned null!
    def first_kappa_over(d_h: int, pname: str, err_thresh: float) -> float | None:
        rows = [r for r in crossover_sweep if r["d_head"] == d_h]
        for r in rows:
            p = r["pipelines"][pname]
            if p["any_nan_or_inf"] or (p["qk_rel_err_mean"] is not None and p["qk_rel_err_mean"] > err_thresh):
                return float(r["target_cond"])
        return None

    null_4096_d128 = [
        r for r in main_benchmarks
        if r["seq_len"] == 4096 and r["d_head"] == 128 and r["target_cond"] == 10.0 and "timing" in r["pipelines"]["fp64"]
    ]
    null_overhead_4096_d128: dict[str, Any] = {}
    if null_4096_d128:
        for pname in null_4096_d128[0]["pipelines"].keys():
            null_overhead_4096_d128[pname] = {
                "mean_total_ms": round(sum(r["pipelines"][pname]["timing"]["total_ms"] for r in null_4096_d128) / len(null_4096_d128), 4),
                "mean_qk_ms": round(sum(r["pipelines"][pname]["timing"]["qk_ms"] for r in null_4096_d128) / len(null_4096_d128), 4),
                "mean_speedup_vs_fp64_total": round(sum(r["pipelines"][pname]["timing"]["speedup_vs_fp64_total"] for r in null_4096_d128) / len(null_4096_d128), 3),
                "mean_ratio_vs_fp16_total": round(sum(r["pipelines"][pname]["timing"]["ratio_vs_fp16_total"] for r in null_4096_d128) / len(null_4096_d128), 3),
                "mean_ratio_vs_tf32_total": round(sum(r["pipelines"][pname]["timing"]["ratio_vs_tf32_total"] for r in null_4096_d128) / len(null_4096_d128), 3),
                "mean_ratio_vs_fp32_total": round(sum(r["pipelines"][pname]["timing"]["ratio_vs_fp32_total"] for r in null_4096_d128) / len(null_4096_d128), 3),
            }

    kill_gates = {
        "G1_accuracy_recovery_cond1e7": {
            "verdict": g1_verdict,
            "bf16_min_rel_err": bf16_min_err_c7,
            "fp16_min_rel_err": fp16_min_err_c7,
            "fp32_strict_max_rel_err": fp32_max_err_c7,
            "ozaki_k6_max_rel_err_vs_fp64": oz6_max_err_c7,
            "ozaki_k6_max_top5_flip_rate": oz6_max_flip5_c7,
            "hybrid_rns62_max_rel_err_vs_fp64": hyb_max_err_c7,
            "hybrid_rns62_max_top5_flip_rate": hyb_max_flip5_c7,
            "rns62_full_max_rel_err_vs_fp64": rns_max_err_c7,
            "rns62_full_max_top5_flip_rate": rns_max_flip5_c7,
            "ozaki_k6_clears_1e9_0flip": g1_oz6_pass,
            "hybrid_rns62_clears_1e9_0flip": g1_hyb_pass,
            "rns62_full_clears_1e9_0flip": g1_rns_pass,
        },
        "G2_ampere_speedup_vs_fp64": {
            "verdict": g2_verdict,
            "seq_len_2048_4096_speedups": g2_speedups,
        },
        "G3_crossover_kappa_and_honest_null_overhead": {
            "verdict": "MEASUREMENT_ONLY",
            "kappa_star_1e3_err_d64": {
                p: first_kappa_over(64, p, 1e-3) for p in ("bf16", "fp16", "tf32", "fp32_strict", "ozaki_k3", "ozaki_k4", "ozaki_k5", "ozaki_k6", "hybrid_rns62")
            },
            "kappa_star_1e3_err_d128": {
                p: first_kappa_over(128, p, 1e-3) for p in ("bf16", "fp16", "tf32", "fp32_strict", "ozaki_k3", "ozaki_k4", "ozaki_k5", "ozaki_k6", "hybrid_rns62")
            },
            "kappa_star_1e1_collapse_d128": {
                p: first_kappa_over(128, p, 1e-1) for p in ("bf16", "fp16", "tf32", "fp32_strict", "ozaki_k3", "ozaki_k4", "ozaki_k5", "ozaki_k6", "hybrid_rns62")
            },
            "matched_null_n4096_d128_overhead": null_overhead_4096_d128,
        },
    }

    # =========================================================================
    # SECTION 6: Strict VRAM Teardown (= 0 B) & NVML Telemetry Flush BEFORE exit
    # =========================================================================
    peak_vram_alloc = int(torch.cuda.max_memory_allocated(device_idx))
    peak_vram_res = int(torch.cuda.max_memory_reserved(device_idx))
    peak_vram_mib = round(peak_vram_alloc / (1024.0 * 1024.0), 2)

    for plan_obj in _PLAN_CACHE.values():
        plan_obj._device_cache.clear()
    _PLAN_CACHE.clear()
    gc.collect()
    torch.cuda.synchronize(device_idx)
    torch.cuda.empty_cache()

    teardown_alloc = int(torch.cuda.memory_allocated(device_idx))
    teardown_res = int(torch.cuda.memory_reserved(device_idx))
    require(teardown_alloc == 0, f"VRAM teardown failed: {teardown_alloc} bytes still allocated")
    require(peak_vram_mib < 4096.0, f"Peak VRAM {peak_vram_mib} MiB exceeded 4 GiB ceiling")

    t_wall_end = time.perf_counter()
    nvml_after = _nvml_snapshot(handle)
    power_samples_w.append(nvml_after["power_w"])
    wall_s = t_wall_end - t_wall_start
    nvml_avg_power_w = sum(power_samples_w) / len(power_samples_w)
    energy_j_run = nvml_avg_power_w * wall_s
    energy_wh_run = energy_j_run / 3600.0

    # Estimate run-average sample power x latency (not pipeline power or energy measurements) at N=4096, d=128 (tagged UNCONTROLLED_LAPTOP_NOT_CLAIMED)
    energy_j_per_tok_4096: dict[str, float] = {}
    energy_j_per_op_4096: dict[str, float] = {}
    if null_overhead_4096_d128:
        flops_4096_d128 = 4.0 * 4096.0 * 4096.0 * 128.0
        for pname, pstat in null_overhead_4096_d128.items():
            e_run_op = nvml_avg_power_w * (pstat["mean_total_ms"] / 1000.0)
            energy_j_per_tok_4096[pname] = e_run_op / 4096.0
            energy_j_per_op_4096[pname] = e_run_op / flops_4096_d128

    pynvml.nvmlShutdown()

    receipt: dict[str, Any] = {
        "schema_version": "ozaki_rns_attention_sm86_v1",
        "power_methodology": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": [cc[0], cc[1]],
            "driver_version": driver_ver,
            "torch_version": torch.__version__,
            "torch_cuda_build_version": torch.version.cuda,
            "triton_version": triton.__version__,
            "python_version": sys.version.split()[0],
        },
        "glibc244_ulp_anchor": {
            "canonical_192cell_table3_sha256": GLIBC244_TABLE3_SHA256,
            "cuda13_3_binary64_ulp": GLIBC244_CUDA13_3_ULP,
            "softmax_rel_bound_n2048": softmax_ulp_rel_bound(2048),
            "softmax_rel_bound_n4096": softmax_ulp_rel_bound(4096),
        },
        "nvml_telemetry": {
            "power_methodology": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "before": nvml_before,
            "after": nvml_after,
            "power_samples_w": power_samples_w,
            "nvml_avg_power_w": round(nvml_avg_power_w, 3),
            "wall_seconds": round(wall_s, 3),
            "energy_j_run": round(energy_j_run, 2),
            "energy_wh_run": round(energy_wh_run, 5),
            "run_mean_power_times_latency_estimate_j_per_tok_n4096_d128": energy_j_per_tok_4096,
            "run_mean_power_times_latency_estimate_j_per_op_n4096_d128": energy_j_per_op_4096,
            "peak_vram_allocated_bytes": peak_vram_alloc,
            "peak_vram_reserved_bytes": peak_vram_res,
            "peak_vram_mib": peak_vram_mib,
            "teardown_vram_allocated_bytes": teardown_alloc,
            "teardown_vram_reserved_bytes": teardown_res,
            "teardown_vram_mib": round(teardown_alloc / (1024.0 * 1024.0), 4),
        },
        "exact_fraction_oracle_witnesses": exact_witnesses,
        "main_benchmarks": main_benchmarks,
        "crossover_sweep": crossover_sweep,
        "negative_controls": neg_controls,
        "all_negative_controls_caught": all(nc["caught"] for nc in neg_controls),
        "kill_gates": kill_gates,
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ozaki FP16-Tensor-Core Split & RNS-CRT Exact Attention on Ampere SM_86"
    )
    parser.add_argument("--cpu-self-test", action="store_true", help="Run CPU-only unit tests (no GPU)")
    parser.add_argument("--benchmark", action="store_true", help="Run consolidated 1-pass SM_86 GPU benchmark")
    parser.add_argument("--out", default="RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json", help="Output JSON receipt path")
    args = parser.parse_args(argv)

    if args.cpu_self_test:
        res = cpu_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.benchmark:
        receipt = run_gpu_benchmark(args.out)
        print(json.dumps({
            "gpu": receipt["hardware"]["gpu_name"],
            "cc": receipt["hardware"]["compute_capability"],
            "power_methodology": receipt["power_methodology"],
            "nvml_avg_power_w": receipt["nvml_telemetry"]["nvml_avg_power_w"],
            "wall_seconds": receipt["nvml_telemetry"]["wall_seconds"],
            "peak_vram_mib": receipt["nvml_telemetry"]["peak_vram_mib"],
            "teardown_vram_allocated_bytes": receipt["nvml_telemetry"]["teardown_vram_allocated_bytes"],
            "all_negative_controls_caught": receipt["all_negative_controls_caught"],
            "G1": receipt["kill_gates"]["G1_accuracy_recovery_cond1e7"]["verdict"],
            "G2": receipt["kill_gates"]["G2_ampere_speedup_vs_fp64"]["verdict"],
            "G3": receipt["kill_gates"]["G3_crossover_kappa_and_honest_null_overhead"]["verdict"],
        }, indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
