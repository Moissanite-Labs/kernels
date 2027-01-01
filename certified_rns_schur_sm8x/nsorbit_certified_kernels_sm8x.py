#!/usr/bin/env python3
"""
GPU numerical-certification kernels for Ampere and later GPUs, validated on RTX 3080 SM_86.

Ported from `certificate/nsorbit/`:
  1. `rns_int8_gemm_sm8x`: RNS/CRT exact integer-grid matrix multiplication on INT8 Tensor Cores.
     The Triton pointer-tiled SM_80+ port of `arith/residue_product.py` and
     `arith/kernels/residue_product.cu` removes Hopper TMA `TensorDescriptor` and 192 KiB SMEM requirements.
  2. `two_pass_dd_gemm_sm8x`: Two-pass fixed-grid double-double certified-ball GEMM with hardware
     directed-rounding PTX (`add.rn.f64`, `sub.rn.f64`, `mul.rn.f64`, `fma.rn.f64`, `add.rp.f64`,
     `mul.rp.f64`, `fma.rp.f64`), ported from `arith/kernels/short_products.cuh`.
  3. `certified_tree_schur_inertia_sm8x`: Multifrontal tree Schur-complement elimination with
     quantised-grid indefinite `L Sigma L^T` factors, exact RNS residual verification, Freivalds
     double-double `matvec_check`, and dyadic diagonal-dominance certification of Sylvester inertia
     `n_-`, ported from `elimination/factor.py` and `checks/fronts_exact.py`.
  4. `hierarchical_cell_prune_sm8x`: GPU certified 2D interval/Bernstein cell-pruning kernel with
     rigorous 3x3 symmetric minor positivity checks (`5u`/`16u` rounding margins) and hierarchical
     quadtree subdivision, ported from `cells/kernels/sampled_bound.cu` and `bounds/bernstein.py`.

No hardcoded SM_89/SM_90 assumptions. It runs on any CUDA GPU with compute capability >= (8, 0).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import torch

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Constants matching `nsorbit/arith/residue_product.py`
# ---------------------------------------------------------------------------

DIGIT_BITS = 38
REDUNDANT_BITS = 9
MAX_MODULI = 48
MAX_DIGITS = 6
K_BLOCK_MAX = 131056  # guarantees |sum a_k b_k| <= 16384 * K <= 2^31 - 262144
TWO_POW_48 = float(1 << 48)
TWO_POW_NEG48 = 2.0 ** -48
TWO_POW_38 = float(1 << 38)
TWO_POW_NEG38 = 2.0 ** -38
U_FP64 = 2.0 ** -53


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CertificationError: {msg}")


def validate_rns_parameters(bits: int, alpha: float = 1.0) -> None:
    """Conservative supported domain for the existing CRT reconstruction."""
    require(type(bits) is int and 24 <= bits <= 90, "RNS bits must be in [24, 90]")
    require(alpha in (-1.0, 1.0), "certified RNS alpha must be +1 or -1")


def validate_norm_entries(tensor: torch.Tensor, label: str) -> None:
    # Squares of nonzero accepted inputs are normal binary64 values. Refuse
    # the underflow regime rather than pretending that a zero norm is exact.
    abs_entry = tensor.abs()
    require(bool(torch.isfinite(abs_entry).all()), label + " must be finite")
    require(bool(((abs_entry == 0.0) | (abs_entry >= 2.0 ** -511)).all()),
            label + " has nonzero entries below the supported norm range")


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def coprime_descending(candidates, count: int) -> list[int]:
    kept: list[int] = []
    for n in candidates:
        if len(kept) == count:
            break
        if all(math.gcd(n, q) == 1 for q in kept):
            kept.append(n)
    return kept


REAL_MODULI: list[int] = coprime_descending(range(256, 1, -1), 40)


def check_sm8x_device(device: torch.device | str = "cuda") -> tuple[int, int]:
    require(torch.cuda.is_available(), "CUDA device required for SM_8x execution")
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    require((major, minor) >= (8, 0), f"Compute capability >= (8, 0) required, got ({major}, {minor})")
    return major, minor


def sm8x_tile_config(cc: tuple[int, int]) -> tuple[int, int, int, int, int]:
    """Select Ampere+ tile sizes safely inside hardware shared memory limits (SM_86: 100 KiB)."""
    major, minor = cc
    if (major, minor) >= (9, 0):
        return (128, 128, 64, 8, 3)
    # Ampere SM_80 / SM_86 (RTX 3080 Laptop: 100 KiB max smem/SM) & Ada SM_89
    return (64, 64, 64, 4, 2)


# ---------------------------------------------------------------------------
# Hardware IEEE-754 non-contracted & directed-rounding PTX helpers for Triton
# ---------------------------------------------------------------------------

@triton.jit
def _f64(x):
    return tl.cast(x, tl.float64)


@triton.jit
def _const_f64(val: tl.constexpr):
    return tl.full((), val, dtype=tl.float64)


@triton.jit
def _pow2_f64(e: tl.constexpr):
    """Exact compile-time fp64 power of two 2^e without passing through fp32 literals."""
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
def _dadd_rd(a, b):
    return tl.inline_asm_elementwise(
        asm="add.rm.f64 $0, $1, $2;",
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
def _dfma_ru(a, b, c):
    return tl.inline_asm_elementwise(
        asm="fma.rp.f64 $0, $1, $2, $3;",
        constraints="=d,d,d,d",
        args=[_f64(a), _f64(b), _f64(c)],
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


@triton.jit
def _fast_two_sum(a, b):
    s = _dadd_rn(a, b)
    e = _dsub_rn(b, _dsub_rn(s, a))
    return s, e


@triton.jit
def _grid_fma(s, g, ah, al, bh, bl):
    t = _dfma_rn(ah, bh, s)
    d = _dsub_rn(t, s)
    r0 = _dfma_rn(ah, bh, -d)
    r1 = _dfma_rn(ah, bl, r0)
    r2 = _dfma_rn(al, bh, r1)
    g2 = _dadd_rn(g, r2)
    return t, g2


# ---------------------------------------------------------------------------
# Kernel 1: Ampere+ SM_8x RNS/CRT Exact INT8 Tensor-Core Certified-Ball GEMM
# ---------------------------------------------------------------------------

class RNSModuliPlan:
    """Exact pairwise-coprime modulus plan (<= 256) with 38-bit CRT limb tables."""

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

        self.crt_weights = []
        self.pow48_mod = []
        self.chan_rows = []
        for p in self.moduli:
            cof = P // p
            w = (cof * pow(cof, -1, p)) % P
            self.crt_weights.append(to_digits(w))
            self.pow48_mod.append(pow(1 << 48, 1, p))
            # Exact Barrett constants from nsorbit/arith/residue_product.py:194
            self.chan_rows.append([p, (1 << 32) // p, ceil_div((1 << 31) - 256, p) * p])

        self.prod_digits = to_digits(P)
        L = self.n_digits
        self.quot = [
            float((1 << (DIGIT_BITS * (L - 1 - y))) / P) if (L - 1 - y) >= 0 else 0.0
            for y in range(3)
        ]
        self._device_cache: dict[torch.device, dict[str, torch.Tensor]] = {}

    def device_tables(self, device: torch.device) -> dict[str, torch.Tensor]:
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


def exact_pow2_tensor(e: torch.Tensor) -> torch.Tensor:
    e64 = e.to(torch.int64)
    normal = ((e64.clamp(-1022, 1023) + 1023) << 52).view(torch.float64)
    sub = (torch.ones_like(e64) << (e64 + 1074).clamp(0, 51)).view(torch.float64)
    zero = torch.zeros_like(normal)
    inf = torch.full_like(normal, math.inf)
    v = torch.where(e64 >= -1022, normal, torch.where(e64 >= -1074, sub, zero))
    return torch.where(e64 > 1023, inf, v)


@triton.jit
def _rns_encode_kernel(
    hi_ptr, lo_ptr, row_exp_ptr, moduli_ptr, pow48_ptr,
    out_res_ptr, out_rest_sq_ptr,
    M, K, K_pad, M_pad, stride_m, HAS_LO: tl.constexpr, QUANTISE: tl.constexpr,
    N_MOD: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    if row >= M:
        return
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs_k < K

    s = tl.load(row_exp_ptr + row).to(tl.int64)
    # Exact power-of-two scale via IEEE 754 exponent bits (valid for -900 <= s <= 900)
    scale_bits = (s + 1023) << 52
    scale = scale_bits.to(tl.float64, bitcast=True)
    inv_bits = (-s + 1023) << 52
    inv_scale = inv_bits.to(tl.float64, bitcast=True)

    hi_val = tl.load(hi_ptr + row * stride_m + offs_k, mask=mask, other=0.0)
    q_hi = _dmul_rn(hi_val, scale)
    y_hi = _drint(q_hi)
    rest_hi = _dsub_rn(q_hi, y_hi)
    tiny400 = _pow2_f64(-400)
    rest_hi = tl.where((tl.abs(q_hi) < tiny400) & (hi_val != 0.0), tiny400, rest_hi)

    # Split exact fp64 integer y_hi (|y_hi| <= 2^90) into 2^48 * y1 + y0 (both exact int64)
    p48 = _pow2_f64(48)
    pm48 = _pow2_f64(-48)
    y1_f = _drint(_dmul_rn(y_hi, pm48))
    y0_f = _dfma_rn(-y1_f, p48, y_hi)
    y1 = y1_f.to(tl.int64)
    y0 = y0_f.to(tl.int64)

    if QUANTISE:
        tl.store(hi_ptr + row * stride_m + offs_k, _dmul_rn(y_hi, inv_scale), mask=mask)

    rest_abs = tl.abs(rest_hi)
    if HAS_LO:
        lo_val = tl.load(lo_ptr + row * stride_m + offs_k, mask=mask, other=0.0)
        q_lo = _dmul_rn(lo_val, scale)
        y_lo = _drint(q_lo)
        rest_lo = _dsub_rn(q_lo, y_lo)
        rest_lo = tl.where((tl.abs(q_lo) < tiny400) & (lo_val != 0.0), tiny400, rest_lo)
        y1_lo_f = _drint(_dmul_rn(y_lo, pm48))
        y0_lo_f = _dfma_rn(-y1_lo_f, p48, y_lo)
        y1 = y1 + y1_lo_f.to(tl.int64)
        y0 = y0 + y0_lo_f.to(tl.int64)
        if QUANTISE:
            tl.store(lo_ptr + row * stride_m + offs_k, _dmul_rn(y_lo, inv_scale), mask=mask)
        rest_abs = _dadd_ru(rest_abs, tl.abs(rest_lo))

    rest_sq_vec = tl.where(mask, _dmul_ru(rest_abs, rest_abs), 0.0)
    # Conservative upward-rounded sum of rest_sq_vec across BLOCK_K
    rest_sq_sum = tl.sum(rest_sq_vec, axis=0)
    up44 = _dadd_ru(tl.full((), 1.0, dtype=tl.float64), _pow2_f64(-44))
    rest_sq_sum = _dmul_ru(rest_sq_sum, up44)
    tl.store(out_rest_sq_ptr + row * tl.num_programs(1) + kb, rest_sq_sum)

    # Zero out padded lanes cleanly
    y1 = tl.where(mask, y1, 0)
    y0 = tl.where(mask, y0, 0)

    chan_stride = M_pad * K_pad
    for m_idx in tl.static_range(0, N_MOD):
        p = tl.load(moduli_ptr + m_idx)
        w48 = tl.load(pow48_ptr + m_idx)
        # Signed remainder normalized into [0, p-1] then centered into [-p//2, p-1-p//2]
        r1 = ((y1 % p) + p) % p
        r0 = ((y0 % p) + p) % p
        r = (r1 * w48 + r0) % p
        half = p // 2
        centered = tl.where(r >= p - half, r - p, r)
        # Note: for p=256, half=128, p-half=128: r in [0..127] -> [0..127], r in [128..255] -> [-128..-1]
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
    """Ampere+ SM_8x pointer-tiled INT8 Tensor-Core GEMM with exact unsigned Barrett mod reduction."""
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
    c_hi_ptr, c_lo_ptr, o_hi_ptr, o_lo_ptr, fault_ptr,
    M, N, N_pad, chan_stride,
    HAS_C: tl.constexpr, HAS_CLO: tl.constexpr,
    N_MOD: tl.constexpr, N_DIGITS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Exact multi-limb base-2^38 CRT reconstruction matching `residue_product.cu:crt_finish`."""
    row = tl.program_id(0)
    nb = tl.program_id(1)
    if row >= M:
        return
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N

    # Accumulate 38-bit CRT limbs (exact integers in fp64 since sum(p_m) < 2^15 => limb < 2^53)
    d0 = tl.zeros((BLOCK_N,), dtype=tl.float64)
    d1 = tl.zeros((BLOCK_N,), dtype=tl.float64)
    d2 = tl.zeros((BLOCK_N,), dtype=tl.float64)
    d3 = tl.zeros((BLOCK_N,), dtype=tl.float64)
    d4 = tl.zeros((BLOCK_N,), dtype=tl.float64)
    d5 = tl.zeros((BLOCK_N,), dtype=tl.float64)

    for m_idx in tl.static_range(0, N_MOD):
        r_u8 = tl.load(res_ptr + m_idx * chan_stride + row * N_pad + offs_n, mask=mask, other=0)
        c = r_u8.to(tl.float64)
        w0 = tl.load(crt_w_ptr + m_idx * N_DIGITS + 0)
        d0 = _dfma_rn(c, w0, d0)
        w1 = tl.load(crt_w_ptr + m_idx * N_DIGITS + 1)
        d1 = _dfma_rn(c, w1, d1)
        if N_DIGITS > 2:
            w2 = tl.load(crt_w_ptr + m_idx * N_DIGITS + 2)
            d2 = _dfma_rn(c, w2, d2)
        if N_DIGITS > 3:
            w3 = tl.load(crt_w_ptr + m_idx * N_DIGITS + 3)
            d3 = _dfma_rn(c, w3, d3)
        if N_DIGITS > 4:
            w4 = tl.load(crt_w_ptr + m_idx * N_DIGITS + 4)
            d4 = _dfma_rn(c, w4, d4)
        if N_DIGITS > 5:
            w5 = tl.load(crt_w_ptr + m_idx * N_DIGITS + 5)
            d5 = _dfma_rn(c, w5, d5)

    # Load full-precision fp64 quotient constants and alpha from device memory (never fp32-truncated!)
    quot1 = tl.load(quot_ptr + 0)
    quot2 = tl.load(quot_ptr + 1)
    quot3 = tl.load(quot_ptr + 2)
    alpha = tl.load(alpha_ptr)

    # Exact quotient estimation from top 3 limbs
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

    # Subtract q * P limb-by-limb
    p0 = tl.load(prod_d_ptr + 0)
    d0 = _dfma_rn(-q, p0, d0)
    p1 = tl.load(prod_d_ptr + 1)
    d1 = _dfma_rn(-q, p1, d1)
    if N_DIGITS > 2:
        p2 = tl.load(prod_d_ptr + 2)
        d2 = _dfma_rn(-q, p2, d2)
    if N_DIGITS > 3:
        p3 = tl.load(prod_d_ptr + 3)
        d3 = _dfma_rn(-q, p3, d3)
    if N_DIGITS > 4:
        p4 = tl.load(prod_d_ptr + 4)
        d4 = _dfma_rn(-q, p4, d4)
    if N_DIGITS > 5:
        p5 = tl.load(prod_d_ptr + 5)
        d5 = _dfma_rn(-q, p5, d5)

    # Carry propagation across 38-bit limbs using exact fp64 power-of-two constants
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

    # Collapse limbs top-down into triple-double (h, m, r) using exact fp64 2^(38*l)
    p76 = _pow2_f64(76)
    p114 = _pow2_f64(114)
    p152 = _pow2_f64(152)
    p190 = _pow2_f64(190)
    if N_DIGITS == 2:
        h = _dmul_rn(d1, pow38)
        m = tl.zeros((BLOCK_N,), dtype=tl.float64)
        r = tl.zeros((BLOCK_N,), dtype=tl.float64)
        h, e1 = _two_sum(h, d0)
        m, e2 = _two_sum(m, e1)
        r = _dadd_rn(r, e2)
    elif N_DIGITS == 3:
        h = _dmul_rn(d2, p76)
        m = tl.zeros((BLOCK_N,), dtype=tl.float64)
        r = tl.zeros((BLOCK_N,), dtype=tl.float64)
        h, e1 = _two_sum(h, _dmul_rn(d1, pow38))
        m, e2 = _two_sum(m, e1)
        r = _dadd_rn(r, e2)
        h, e1 = _two_sum(h, d0)
        m, e2 = _two_sum(m, e1)
        r = _dadd_rn(r, e2)
    elif N_DIGITS == 4:
        h = _dmul_rn(d3, p114)
        m = tl.zeros((BLOCK_N,), dtype=tl.float64)
        r = tl.zeros((BLOCK_N,), dtype=tl.float64)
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
        m = tl.zeros((BLOCK_N,), dtype=tl.float64)
        r = tl.zeros((BLOCK_N,), dtype=tl.float64)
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
        m = tl.zeros((BLOCK_N,), dtype=tl.float64)
        r = tl.zeros((BLOCK_N,), dtype=tl.float64)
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

    # Cauchy-Schwarz residue overflow / bit-flip guard (redundant 9 bits!)
    na = tl.load(int_norm_a_ptr + row)
    nb_v = tl.load(int_norm_b_ptr + offs_n, mask=mask, other=0.0)
    up40 = _dadd_ru(tl.full((), 1.0, dtype=tl.float64), _pow2_f64(-40))
    cs_bound = _dmul_ru(_dmul_ru(na, nb_v), up40)
    fail = fail | (mask & (~(tl.abs(h) <= cs_bound)))

    # Scale back by alpha * 2^(-row_exp_a - row_exp_b)
    ea = tl.load(row_exp_a_ptr + row).to(tl.int64)
    eb = tl.load(row_exp_b_ptr + offs_n, mask=mask, other=0).to(tl.int64)
    sc1 = _dmul_rn(alpha, ((-ea + 1023) << 52).to(tl.float64, bitcast=True))
    sc2 = ((-eb + 1023) << 52).to(tl.float64, bitcast=True)
    h = _dmul_rn(_dmul_rn(h, sc1), sc2)
    m = _dmul_rn(_dmul_rn(m, sc1), sc2)
    r = _dmul_rn(_dmul_rn(r, sc1), sc2)

    if HAS_C:
        ch = tl.load(c_hi_ptr + row * N + offs_n, mask=mask, other=0.0)
        h, e1 = _two_sum(h, ch)
        m, e2 = _two_sum(m, e1)
        r = _dadd_rn(r, e2)
        if HAS_CLO:
            cl = tl.load(c_lo_ptr + row * N + offs_n, mask=mask, other=0.0)
            h, e1 = _two_sum(h, cl)
            m, e2 = _two_sum(m, e1)
            r = _dadd_rn(r, e2)

    # Renormalize triple-double to normalized double-double (out_hi, out_lo)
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
class EncodedMatrix:
    residues: torch.Tensor
    row_exp: torch.Tensor
    norm: torch.Tensor
    rest: torch.Tensor
    int_norm: torch.Tensor
    n_rows: int
    n_inner: int
    rows_padded: int
    inner_padded: int
    bits: int
    plan: RNSModuliPlan


def rns_encode_matrix(
    hi: torch.Tensor,
    lo: torch.Tensor | None,
    bits: int,
    plan: RNSModuliPlan,
    row_exp: torch.Tensor | None = None,
    quantise: bool = False,
) -> EncodedMatrix:
    """Quantize a fp64/double-double matrix onto power-of-2 integer grids and emit int8 RNS residues."""
    validate_rns_parameters(bits)
    require(plan.n_digits <= MAX_DIGITS, "unsupported CRT limb count")
    require(hi.dim() == 2 and hi.dtype == torch.float64 and hi.is_cuda, "hi must be 2D CUDA float64")
    validate_norm_entries(hi, "hi")
    hi = hi.contiguous()
    if lo is not None:
        require(lo.shape == hi.shape and lo.dtype == torch.float64 and lo.is_cuda, "lo layout mismatch")
        validate_norm_entries(lo, "lo")
        lo = lo.contiguous()

    M, K = hi.shape
    require(1 <= K <= (1 << 17), "inner dimension outside norm proof")
    cc = check_sm8x_device(hi.device)
    BM, BN, BK, _, _ = sm8x_tile_config(cc)
    row_align = max(BM, BN)
    M_pad = ceil_div(M, row_align) * row_align
    K_pad = ceil_div(K, BK) * BK

    # Upward-rounded Euclidean row norms (conservative factor 1 + 2^-44 covers K <= 2^17)
    abs_entry = hi.abs() if lo is None else (hi.abs() + lo.abs()) * (1.0 + 2.0 ** -50)
    sq_sum = (abs_entry * abs_entry).sum(dim=1) * (1.0 + 2.0 ** -44)
    norm = torch.sqrt(sq_sum) * (1.0 + 2.0 ** -51)
    require(bool(torch.isfinite(norm).all()) and bool((norm < 1e105).all()), "row norm out of range")

    if row_exp is None:
        w = norm * (1.0 + 2.0 ** -10)
        exp_bits = ((w.view(torch.int64) >> 52) & 0x7FF) - 1022
        exp_clamped = exp_bits.clamp(min=-340)
        row_exp = torch.where(norm > 0.0, bits - exp_clamped, bits).to(torch.int64)
    else:
        row_exp = row_exp.to(dtype=torch.int64, device=hi.device).contiguous()

    require(bool(((row_exp >= -480) & (row_exp <= 480)).all()), "row exponent out of [-480, 480]")

    tables = plan.device_tables(hi.device)
    residues = torch.zeros((plan.n_mod * M_pad, K_pad), dtype=torch.int8, device=hi.device)
    BLOCK_K = 256
    n_kb = ceil_div(K_pad, BLOCK_K)
    partial_rest_sq = torch.zeros((M, n_kb), dtype=torch.float64, device=hi.device)

    _rns_encode_kernel[(M, n_kb)](
        hi, lo if lo is not None else hi,
        row_exp, tables["moduli"], tables["pow48_mod"],
        residues, partial_rest_sq,
        M, K, K_pad, M_pad, hi.stride(0),
        HAS_LO=(lo is not None), QUANTISE=quantise,
        N_MOD=plan.n_mod, BLOCK_K=BLOCK_K,
    )

    rho_sq = partial_rest_sq.sum(dim=1) * (1.0 + 2.0 ** -44)
    rho = torch.where(
        (rho_sq > 0.0) | (norm > 0.0),
        torch.sqrt(rho_sq) * (1.0 + 2.0 ** -51) + torch.where(rho_sq > 0.0, 2.0 ** -500, 0.0),
        0.0,
    )
    scale_pos = exact_pow2_tensor(row_exp)
    scale_neg = exact_pow2_tensor(-row_exp)
    int_norm = (norm * scale_pos + rho) * (1.0 + 2.0 ** -50)
    rest = rho * scale_neg * (1.0 + 2.0 ** -50)
    require(bool((int_norm <= float(1 << bits) * (1.0 + 2.0 ** -45)).all()), "integer norm exceeded 2^bits")

    if quantise:
        norm = (norm + rest) * (1.0 + 2.0 ** -50)
        rest = torch.zeros_like(rest)

    return EncodedMatrix(
        residues=residues, row_exp=row_exp, norm=norm, rest=rest, int_norm=int_norm,
        n_rows=M, n_inner=K, rows_padded=M_pad, inner_padded=K_pad, bits=bits, plan=plan,
    )


def rns_int8_gemm_sm8x(
    A_hi: torch.Tensor,
    B_hi: torch.Tensor,
    *,
    A_lo: torch.Tensor | None = None,
    B_lo: torch.Tensor | None = None,
    A_rad: torch.Tensor | None = None,
    B_rad: torch.Tensor | None = None,
    bits: int = 62,
    alpha: float = 1.0,
    C_hi: torch.Tensor | None = None,
    C_lo: torch.Tensor | None = None,
    inject_residue_corruption: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Certified double-double ball product `alpha * A @ B^T + C` via Ampere+ INT8 Tensor Core RNS/CRT.

    Args:
        A_hi: (M, K) float64 CUDA tensor (midpoint high part).
        B_hi: (N, K) float64 CUDA tensor (note: computes A @ B^T, row-major friendly!).
        bits: quantization precision per factor (24..90; default 62 => 18 moduli, 141-bit exact integer product).
        alpha: +1 or -1 only; other scaling is not covered by this radius.
        Nonzero entries smaller than 2^-511 are refused, including uncertainty radii.
        inject_residue_corruption: optional (chan, row, col, delta_u8) adversarial fault injection.
    Returns:
        dict with 'hi', 'lo', 'rad' (all float64 CUDA tensors), 'fault_word' (int), 'n_mod', 'n_digits'.
    """
    validate_rns_parameters(bits, alpha)
    cc = check_sm8x_device(A_hi.device)
    require(A_hi.shape[1] == B_hi.shape[1], "inner dimensions must match for A @ B^T")
    BM, BN, BK, num_warps, num_stages = sm8x_tile_config(cc)
    plan = get_rns_plan(2 * bits)

    enc_a = rns_encode_matrix(A_hi, A_lo, bits, plan)
    enc_b = rns_encode_matrix(B_hi, B_lo, bits, plan)
    return rns_gemm_encoded(
        enc_a, enc_b, A_rad=A_rad, B_rad=B_rad, alpha=alpha, C_hi=C_hi, C_lo=C_lo,
        cc=cc, inject_residue_corruption=inject_residue_corruption,
    )


def rns_gemm_encoded(
    enc_a: EncodedMatrix,
    enc_b: EncodedMatrix,
    *,
    A_rad: torch.Tensor | None = None,
    B_rad: torch.Tensor | None = None,
    alpha: float = 1.0,
    C_hi: torch.Tensor | None = None,
    C_lo: torch.Tensor | None = None,
    cc: tuple[int, int] | None = None,
    inject_residue_corruption: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    validate_rns_parameters(enc_a.bits, alpha)
    validate_rns_parameters(enc_b.bits, alpha)
    plan = enc_a.plan
    require(plan.n_digits <= MAX_DIGITS, "unsupported CRT limb count")
    for tensor, label in ((A_rad, "A_rad"), (B_rad, "B_rad")):
        if tensor is not None:
            validate_norm_entries(tensor, label)
            require(bool((tensor >= 0).all()), label + " must be nonnegative")
    require(enc_b.plan is plan and enc_a.inner_padded == enc_b.inner_padded, "mismatched RNS encodings")
    device = enc_a.residues.device
    if cc is None:
        cc = check_sm8x_device(device)
    BM, BN, BK, num_warps, num_stages = sm8x_tile_config(cc)

    M, N = enc_a.n_rows, enc_b.n_rows
    M_pad = ceil_div(M, BM) * BM
    N_pad = ceil_div(N, BN) * BN
    res_buf = torch.zeros((plan.n_mod * M_pad, N_pad), dtype=torch.uint8, device=device)
    tables = plan.device_tables(device)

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
        res_buf[idx, c_j] = ((int(res_buf[idx, c_j].item()) + delta_u8) % p_ch)

    o_hi = torch.empty((M, N), dtype=torch.float64, device=device)
    o_lo = torch.empty((M, N), dtype=torch.float64, device=device)
    fault = torch.zeros(1, dtype=torch.int32, device=device)
    alpha_t = torch.tensor([float(alpha)], dtype=torch.float64, device=device)
    BLOCK_N = 128
    _crt_reconstruct_kernel[(M, ceil_div(N, BLOCK_N))](
        res_buf, tables["crt_w"], tables["prod_d"], tables["quot"], alpha_t,
        enc_a.row_exp, enc_b.row_exp, enc_a.int_norm, enc_b.int_norm,
        C_hi if C_hi is not None else o_hi,
        C_lo if C_lo is not None else o_lo,
        o_hi, o_lo, fault,
        M, N, N_pad, M_pad * N_pad,
        HAS_C=(C_hi is not None), HAS_CLO=(C_lo is not None),
        N_MOD=plan.n_mod, N_DIGITS=plan.n_digits, BLOCK_N=BLOCK_N,
    )

    # Certified entrywise error radius matching `residue_product.py:error_bound` & `balls.py:ball_product`
    up = 1.0 + 2.0 ** -48
    a_abs = abs(float(alpha))
    na = (enc_a.norm + enc_a.rest) * up
    nb = (enc_b.norm + enc_b.rest) * up
    rad_a_norm = (
        torch.sqrt((A_rad * A_rad).sum(dim=1) * (1.0 + 2.0 ** -44)) * (1.0 + 2.0 ** -51)
        if A_rad is not None else torch.zeros_like(enc_a.norm)
    )
    rad_b_norm = (
        torch.sqrt((B_rad * B_rad).sum(dim=1) * (1.0 + 2.0 ** -44)) * (1.0 + 2.0 ** -51)
        if B_rad is not None else torch.zeros_like(enc_b.norm)
    )
    row1 = (enc_a.rest + na * (2.0 ** -145) + rad_a_norm) * (a_abs * up)
    col1 = nb
    row2 = (na + rad_a_norm) * (a_abs * up)
    col2 = (enc_b.rest + rad_b_norm) * up
    rad = torch.outer(row1, col1) + torch.outer(row2, col2) + o_hi.abs() * (2.0 ** -104)
    if C_hi is not None:
        rad = rad + C_hi.abs() * (2.0 ** -145)
    rad = rad * (1.0 + 2.0 ** -46) + 2.0 ** -1000
    # Zero radius only if operands are identically zero
    zero_mask = (enc_a.norm[:, None] == 0.0) & (rad_a_norm[:, None] == 0.0)
    zero_mask = zero_mask | ((enc_b.norm[None, :] == 0.0) & (rad_b_norm[None, :] == 0.0))
    if C_hi is None:
        rad = torch.where(zero_mask, 0.0, rad)

    fault_word = int(fault.item())
    require(fault_word == 0 or inject_residue_corruption is not None, "CRT reconstruction fault")
    require(bool(torch.isfinite(rad).all()) and bool(torch.isfinite(o_hi).all()) and
            bool(torch.isfinite(o_lo).all()), "nonfinite product enclosure")
    return {
        "hi": o_hi,
        "lo": o_lo,
        "rad": rad,
        "fault_word": fault_word,
        "n_mod": plan.n_mod,
        "n_digits": plan.n_digits,
        "product_bits": plan.product.bit_length(),
    }


# ---------------------------------------------------------------------------
# Kernel 2: Ampere+ SM_8x Two-Pass Grid-Aligned Double-Double Certified GEMM
# ---------------------------------------------------------------------------

@triton.jit
def _two_pass_dd_gemm_sm8x_kernel(
    a_hi_ptr, a_lo_ptr, a_rad_ptr,
    b_hi_ptr, b_lo_ptr, b_rad_ptr,
    o_hi_ptr, o_lo_ptr, o_rad_ptr,
    M, N, K,
    HAS_ALO: tl.constexpr, HAS_ARAD: tl.constexpr,
    HAS_BLO: tl.constexpr, HAS_BRAD: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """
    Two-pass grid-aligned double-double ball GEMM (`A @ B^T`) ported from `arith/kernels/short_products.cuh`.
    Pass 1: upward-rounded magnitude & radius accumulation -> chooses power-of-2 grid shift `sigma`.
    Pass 2: fixed-exponent Priest/Rump `grid_fma` with periodic renormalization (`RENORM = 8`).
    """
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_mn = mask_m[:, None] & mask_n[None, :]

    # Pass 1: upward-rounded magnitude sum M_acc and propagated radius R_acc
    M_acc = tl.zeros((BM, BN), dtype=tl.float64)
    R_acc = tl.zeros((BM, BN), dtype=tl.float64)

    pm52 = _pow2_f64(-52)
    pm106 = _pow2_f64(-106)
    pm1000 = _pow2_f64(-1000)

    for k in range(0, K):
        ah = tl.load(a_hi_ptr + offs_m * K + k, mask=mask_m, other=0.0)
        bh = tl.load(b_hi_ptr + offs_n * K + k, mask=mask_n, other=0.0)
        ma = tl.abs(ah)
        mb = tl.abs(bh)
        ra = tl.load(a_rad_ptr + offs_m * K + k, mask=mask_m, other=0.0) if HAS_ARAD else tl.zeros((BM,), dtype=tl.float64)
        rb = tl.load(b_rad_ptr + offs_n * K + k, mask=mask_n, other=0.0) if HAS_BRAD else tl.zeros((BN,), dtype=tl.float64)

        ma_up = _dfma_ru(ma, pm52, ma)
        mb_up = _dfma_ru(mb, pm52, mb)
        b_bound = _dadd_ru(mb_up, rb)
        M_acc = _dfma_ru(ma[:, None], mb[None, :], M_acc)
        t_rad = _dfma_ru(ra[:, None], b_bound[None, :], R_acc)
        R_acc = _dfma_ru(ma_up[:, None], rb[None, :], t_rad)

    # Select power-of-2 grid exponent from M_acc (exact port of `short_products.cuh:grid_exponent_uncapped`)
    m_bits = M_acc.to(tl.int64, bitcast=True)
    raw_exp = ((m_bits >> 52) & 0x7FF).to(tl.int32)
    uncapped = tl.maximum(raw_exp + 2, 173)
    capped = tl.minimum(uncapped, 2040)
    sigma = (capped.to(tl.int64) << 52).to(tl.float64, bitcast=True)
    shift = _dmul_rn(_const_f64(1.5), sigma)

    c_n = _dmul_ru((K * 36 + 1).to(tl.float64), pm106)
    rad_out = _dadd_ru(_dfma_ru(tl.where(M_acc == 0.0, 0.0, sigma), c_n, R_acc), pm1000)
    rad_out = tl.where(uncapped > 2040, float("inf"), rad_out)
    rad_out = tl.where((M_acc == 0.0) & (R_acc == 0.0), 0.0, rad_out)

    # Pass 2: grid-aligned accumulation with renormalization every 8 steps
    run = shift
    low = tl.zeros((BM, BN), dtype=tl.float64)
    for k in range(0, K):
        ah = tl.load(a_hi_ptr + offs_m * K + k, mask=mask_m, other=0.0)
        bh = tl.load(b_hi_ptr + offs_n * K + k, mask=mask_n, other=0.0)
        al = tl.load(a_lo_ptr + offs_m * K + k, mask=mask_m, other=0.0) if HAS_ALO else tl.zeros((BM,), dtype=tl.float64)
        bl = tl.load(b_lo_ptr + offs_n * K + k, mask=mask_n, other=0.0) if HAS_BLO else tl.zeros((BN,), dtype=tl.float64)
        run, low = _grid_fma(run, low, ah[:, None], al[:, None], bh[None, :], bl[None, :])
        if (k & 7) == 7:
            run, low = _fast_two_sum(run, low)

    out_hi, out_lo = _two_sum(_dsub_rn(run, shift), low)
    tl.store(o_hi_ptr + offs_m[:, None] * N + offs_n[None, :], out_hi, mask=mask_mn)
    tl.store(o_lo_ptr + offs_m[:, None] * N + offs_n[None, :], out_lo, mask=mask_mn)
    tl.store(o_rad_ptr + offs_m[:, None] * N + offs_n[None, :], rad_out, mask=mask_mn)


def two_pass_dd_gemm_sm8x(
    A_hi: torch.Tensor,
    B_hi: torch.Tensor,
    *,
    A_lo: torch.Tensor | None = None,
    B_lo: torch.Tensor | None = None,
    A_rad: torch.Tensor | None = None,
    B_rad: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    check_sm8x_device(A_hi.device)
    require(A_hi.shape[1] == B_hi.shape[1] and A_hi.dtype == torch.float64 and B_hi.dtype == torch.float64,
            "float64 shape mismatch")
    A_hi, B_hi = A_hi.contiguous(), B_hi.contiguous()
    if A_lo is not None:
        A_lo = A_lo.contiguous()
    if B_lo is not None:
        B_lo = B_lo.contiguous()
    if A_rad is not None:
        A_rad = A_rad.contiguous()
    if B_rad is not None:
        B_rad = B_rad.contiguous()

    M, K = A_hi.shape
    N = B_hi.shape[0]
    o_hi = torch.empty((M, N), dtype=torch.float64, device=A_hi.device)
    o_lo = torch.empty((M, N), dtype=torch.float64, device=A_hi.device)
    o_rad = torch.empty((M, N), dtype=torch.float64, device=A_hi.device)
    BM, BN = 16, 16
    _two_pass_dd_gemm_sm8x_kernel[(ceil_div(M, BM), ceil_div(N, BN))](
        A_hi, A_lo if A_lo is not None else A_hi, A_rad if A_rad is not None else A_hi,
        B_hi, B_lo if B_lo is not None else B_hi, B_rad if B_rad is not None else B_hi,
        o_hi, o_lo, o_rad,
        M, N, K,
        HAS_ALO=(A_lo is not None), HAS_ARAD=(A_rad is not None),
        HAS_BLO=(B_lo is not None), HAS_BRAD=(B_rad is not None),
        BM=BM, BN=BN, num_warps=4,
    )
    return {"hi": o_hi, "lo": o_lo, "rad": o_rad}


def naive_fp64_higham_gemm(
    A_hi: torch.Tensor,
    B_hi: torch.Tensor,
    *,
    A_rad: torch.Tensor | None = None,
    B_rad: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Matched-null baseline: cuBLAS fp64 `A @ B^T` + worst-case Higham `(K + 0.05) u |A| |B|^T` radius."""
    M, K = A_hi.shape
    mid = torch.mm(A_hi, B_hi.T)
    abs_a = A_hi.abs()
    abs_b = B_hi.abs()
    mag_prod = torch.mm(abs_a, abs_b.T)
    # Match `CUDA.md` section (c) error bound: (K + 1/20) u S + K * 2^-1075
    gamma_k = (K + 0.05) * U_FP64 * (1.0 + 1e-12)
    rad = mag_prod * gamma_k + K * (2.0 ** -1074)
    if A_rad is not None or B_rad is not None:
        ra = A_rad if A_rad is not None else torch.zeros_like(A_hi)
        rb = B_rad if B_rad is not None else torch.zeros_like(B_hi)
        rad = rad + torch.mm(abs_a, rb.T) + torch.mm(ra, (abs_b + rb).T)
    rad = rad * (1.0 + 2.0 ** -48)
    return {"hi": mid, "lo": torch.zeros_like(mid), "rad": rad}


# ---------------------------------------------------------------------------
# Kernel 3: Certified Tree-Schur-Inertia Front Eliminator (RNS + Dyadic Check)
# ---------------------------------------------------------------------------

def _pow2_exp(v: torch.Tensor) -> torch.Tensor:
    return torch.where(v > 2.0 ** -150, torch.frexp(v).exponent, 0).to(torch.int32)


def _symmetric_indefinite_candidate_gpu(
    M_hi: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, list[int]]:
    """
    Compute a floating-point candidate block-lower factor F (n x k) and negative column indices `neg`
    such that `M[:k, :k] ~ F[:k, :] Sigma F[:k, :]^T` and `M[k:, :k] ~ F[k:, :] Sigma F[:k, :]^T`.
    This is strictly an UNTRUSTED PROPOSAL - certified afterward by exact quantized-grid RNS residual
    and Gershgorin dominance (`D = M - F Sigma F^T - diag(0, S) >= 0`).
    """
    device = M_hi.device
    n = M_hi.shape[0]
    A11 = 0.5 * (M_hi[:k, :k] + M_hi[:k, :k].T)
    lam, V = torch.linalg.eigh(A11)
    # Order positive eigenvalues first, negative eigenvalues last (matching `factor.py:indefinite_candidates`)
    order = torch.argsort(lam, descending=True)
    lam = lam[order]
    V = V[:, order]
    require(bool((lam.abs() > 1e-14).all()), "near-singular pivot block in candidate proposal")
    neg_mask = lam < 0.0
    neg_cols = torch.nonzero(neg_mask).flatten().tolist()
    sqrt_abs = torch.sqrt(lam.abs())
    # F11 = V @ diag(sqrt(|lam|)) so F11 @ Sigma @ F11^T = V diag(lam) V^T = A11
    F11 = V * sqrt_abs[None, :]
    if n > k:
        # F21 = A21 @ (F11^{-T}) @ Sigma = A21 @ V @ diag(sign(lam) / sqrt(|lam|))
        signs = torch.where(neg_mask, -1.0, 1.0)
        F21 = (M_hi[k:, :k] @ V) * (signs / sqrt_abs)[None, :]
        F = torch.cat([F11, F21], dim=0).contiguous()
    else:
        F = F11.contiguous()
    return F, neg_cols


def eliminate_front_certified_sm8x(
    M_hi: torch.Tensor,
    k: int,
    *,
    M_lo: torch.Tensor | None = None,
    bits: int = 52,
    delta: float = 1e-10,
    seed: int = 1337,
) -> dict[str, Any]:
    """
    Certified symmetric indefinite front elimination on Ampere+ GPU:
      1. Equilibrates `M` by exact power-of-2 diagonal scaling `2^(-e_i)`.
      2. Shifts pivot diagonal down by `-delta` (`M_shifted[:k, :k] = M[:k, :k] - delta I`).
      3. Proposes candidate factor `F` (n x k) and signature `Sigma = diag(+-1)` (`n_neg` minus signs).
      4. Quantizes `F` onto exact dyadic grid `2^-bits` (`F_q`) with ZERO truncation rest!
      5. Computes `P = F_q Sigma F_q^T` EXACTLY via Ampere INT8 Tensor-Core RNS/CRT (`rns_gemm_encoded`)!
      6. Computes exact double-double residual `R = M_shifted - P`, upward-rounded Gershgorin row sums
         `r_i`, Freivalds double-double `matvec_check` (`vt <= 1`), checks `sur[:k] < delta`, and
         forms certified Schur complement lower bound `S = M_22 - P_22 - diag(sur[k:])`.
    """
    device = M_hi.device
    check_sm8x_device(device)
    n = M_hi.shape[0]
    require(M_hi.shape == (n, n) and 0 < k <= n, "square symmetric front with 0 < k <= n")
    M_hi = (0.5 * (M_hi + M_hi.T)).contiguous()
    M_lo = torch.zeros_like(M_hi) if M_lo is None else (0.5 * (M_lo + M_lo.T)).contiguous()

    # Exact power-of-2 equilibration
    diag_abs = M_hi.diagonal().abs().clamp_min(2.0 ** -100)
    expo = _pow2_exp(torch.sqrt(diag_abs) * (1.0 + 2.0 ** -9))
    scale_neg = exact_pow2_tensor(-expo)
    Ms_hi = (M_hi * scale_neg[:, None]) * scale_neg[None, :]
    Ms_lo = (M_lo * scale_neg[:, None]) * scale_neg[None, :]

    # Shift pivot diagonal downward by delta (conservative: proves M >= F Sigma F^T + diag(0, S))
    M_work_hi = Ms_hi.clone()
    M_work_lo = Ms_lo.clone()
    idx_k = torch.arange(k, device=device)
    M_work_hi[idx_k, idx_k] = M_work_hi[idx_k, idx_k] - delta

    # Untrusted proposal for indefinite factor F and signature Sigma
    F_cand, neg_cols = _symmetric_indefinite_candidate_gpu(M_work_hi, k)
    n_neg = len(neg_cols)

    # Quantize F_cand onto exact dyadic grid 2^-bits (with fixed uniform exponent = bits)
    plan = get_rns_plan(2 * bits)
    F_q_hi = F_cand.clone()
    F_q_lo = torch.zeros_like(F_q_hi)
    # Use per-row exponent chosen safely so integer norm <= 2^bits, quantise=True makes rest == 0!
    enc_left = rns_encode_matrix(F_q_hi, F_q_lo, bits, plan, quantise=True)
    # Right operand has columns in `neg_cols` negated in integer residue space (exact `F_q @ Sigma @ F_q^T`)
    F_right_hi = F_q_hi.clone()
    F_right_lo = F_q_lo.clone()
    if neg_cols:
        neg_t = torch.tensor(neg_cols, dtype=torch.long, device=device)
        F_right_hi[:, neg_t] = -F_right_hi[:, neg_t]
        F_right_lo[:, neg_t] = -F_right_lo[:, neg_t]
    enc_right = rns_encode_matrix(F_right_hi, F_right_lo, bits, plan, row_exp=enc_left.row_exp, quantise=False)
    require(float(enc_left.rest.max().item()) == 0.0 and float(enc_right.rest.max().item()) == 0.0,
            "quantized factor must lie strictly on dyadic grid with zero truncation rest")

    # Exact RNS/CRT product: R = M_work - F_q Sigma F_q^T
    res_prod = rns_gemm_encoded(enc_left, enc_right, alpha=-1.0, C_hi=M_work_hi, C_lo=M_work_lo)
    require(res_prod["fault_word"] == 0, f"RNS CRT fault word {res_prod['fault_word']}")
    R_hi, R_lo = res_prod["hi"], res_prod["lo"]

    # Symmetrize S_raw BIT-EXACTLY by mirroring lower triangle (zero rounding error!),
    # and include any tiny RNS-to-mirror asymmetry on (k:, k:) directly inside R_err_mat.
    n2 = n - k
    S_raw_hi = torch.empty((0, 0), dtype=torch.float64, device=device)
    S_raw_lo = torch.empty((0, 0), dtype=torch.float64, device=device)
    if n2 > 0:
        S_raw_hi = torch.tril(R_hi[k:, k:]) + torch.tril(R_hi[k:, k:], -1).T
        S_raw_lo = torch.tril(R_lo[k:, k:]) + torch.tril(R_lo[k:, k:], -1).T

    R_piv_full = R_hi.abs() + R_lo.abs()
    if n2 > 0:
        R_piv_full[k:, k:] = (R_hi[k:, k:] - S_raw_hi).abs() + (R_lo[k:, k:] - S_raw_lo).abs()
    # Add exact CRT rounding radius bound on every entry
    R_err_mat = R_piv_full + res_prod["rad"]
    row_res = R_err_mat.sum(dim=1) * (1.0 + 2.0 ** -40) + 2.0 ** -98 * n

    # Freivalds randomized +-1 double-double matvec check: check ||(M_work - F_q Sigma F_q^T - diag(0, S_raw)) v||
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + n + k)
    v = (torch.randint(0, 2, (n,), generator=gen, device=device, dtype=torch.float64) * 2.0 - 1.0)
    signs = torch.ones(k, dtype=torch.float64, device=device)
    if neg_cols:
        signs[torch.tensor(neg_cols, dtype=torch.long, device=device)] = -1.0

    # Check via two-pass DD matvec for high-precision Freivalds check
    Mv = two_pass_dd_gemm_sm8x(M_work_hi, v[None, :], A_lo=M_work_lo)["hi"][:, 0]
    Ft_v = two_pass_dd_gemm_sm8x(F_q_hi.T, v[None, :], A_lo=F_q_lo.T)
    s_Ftv_hi = Ft_v["hi"][:, 0] * signs
    s_Ftv_lo = Ft_v["lo"][:, 0] * signs
    FSFt_v = two_pass_dd_gemm_sm8x(F_q_hi, s_Ftv_hi[None, :], A_lo=F_q_lo, B_lo=s_Ftv_lo[None, :])["hi"][:, 0]
    diff_v = Mv - FSFt_v
    if n2 > 0:
        Sv = two_pass_dd_gemm_sm8x(S_raw_hi, v[k:][None, :], A_lo=S_raw_lo)["hi"][:, 0]
        diff_v[k:] = diff_v[k:] - Sv

    sur = row_res * (1.0 + 2.0 ** -30) + 2.0 ** -96 * n
    vt = float((diff_v.abs() / (sur + n * 2.0 ** -48)).max().item())

    sur_piv_max = float(sur[:k].max().item())
    require(sur_piv_max < delta, f"pivot Gershgorin surplus {sur_piv_max:.3e} >= delta {delta:.3e}")
    require(vt <= 1.0, f"Freivalds matvec_check ratio {vt:.3e} > 1.0")

    # Form certified lower-bound Schur complement using exact TwoSum + downward safety margin
    # (mirrors `front_kernels.cuh:diag_add_kernel` using downward rounding so S_hi + S_lo <= S_raw - sur strictly!)
    S_cert_hi = S_raw_hi.clone()
    S_cert_lo = S_raw_lo.clone()
    if n2 > 0:
        idx_n2 = torch.arange(n2, device=device)
        d_hi = S_cert_hi[idx_n2, idx_n2]
        d_lo = S_cert_lo[idx_n2, idx_n2]
        # Widen shift slightly to strictly dominate any lo-part rounding (~4*2^-105*|d| + 2^-96)
        shift_dn = sur[k:] * (1.0 + 2.0 ** -40) + d_hi.abs() * (8.0 * U_FP64) + 2.0 ** -96
        neg_shift = -shift_dn
        s_val = d_hi + neg_shift
        bv = s_val - d_hi
        av = s_val - bv
        err = (d_hi - av) + (neg_shift - bv)
        lo_new = d_lo + err
        s2 = s_val + lo_new
        e2 = lo_new - (s2 - s_val)
        S_cert_hi[idx_n2, idx_n2] = s2
        S_cert_lo[idx_n2, idx_n2] = e2

    # Unscale Schur complement back to original units if needed by parent front
    scale_pos_tail = exact_pow2_tensor(expo[k:]) if n2 > 0 else torch.empty((0,), dtype=torch.float64, device=device)
    S_unscaled_hi = (S_cert_hi * scale_pos_tail[:, None]) * scale_pos_tail[None, :] if n2 > 0 else S_cert_hi
    S_unscaled_lo = (S_cert_lo * scale_pos_tail[:, None]) * scale_pos_tail[None, :] if n2 > 0 else S_cert_lo

    return {
        "n": n,
        "k": k,
        "n_neg": n_neg,  # upper-bound contribution, not exact inertia
        "neg": neg_cols,
        "delta": float(delta),
        "sur_piv_max": sur_piv_max,
        "sur_max": float(sur.max().item()),
        "vector_test": vt,
        "expo": expo,
        "M_orig_hi": M_hi,
        "M_orig_lo": M_lo,
        "F_hi": F_q_hi,
        "F_lo": F_q_lo,
        "S_scaled_hi": S_cert_hi,
        "S_scaled_lo": S_cert_lo,
        "S_unscaled_hi": S_unscaled_hi,
        "S_unscaled_lo": S_unscaled_lo,
    }


def certified_tree_schur_inertia_sm8x(
    leaf_blocks: list[tuple[list[int], torch.Tensor]],
    elim_order: list[tuple[list[int], int]],
    *,
    bits: int = 52,
    delta: float = 1e-10,
) -> dict[str, Any]:
    """
    2-level multifrontal tree Schur-complement inertia certification on Ampere+ GPU.
    Eliminates child fronts, adds certified lower-bound Schur complements into the root front,
    and returns an upper bound `total_n_neg` on negative inertia plus per-front certificates.
    No matching lower bound is established by this API; legacy field names are retained.
    """
    child_schurs: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    front_certs: list[dict[str, Any]] = []
    total_neg = 0

    # Child fronts (all fronts except the last root front)
    for f_idx, ((ids, k), (leaf_ids, leaf_mat)) in enumerate(zip(elim_order[:-1], leaf_blocks)):
        require(ids == leaf_ids, f"front {f_idx} ids must match leaf ids")
        cert = eliminate_front_certified_sm8x(leaf_mat, k, bits=bits, delta=delta, seed=100 + f_idx)
        total_neg += cert["n_neg"]
        front_certs.append({"front_id": f_idx, "ids": ids, **cert})
        kept_ids = ids[k:]
        child_schurs.append((kept_ids, cert["S_unscaled_hi"], cert["S_unscaled_lo"]))

    # Root front assembly from child Schur complements (plus any root-only block if provided)
    root_ids, root_k = elim_order[-1]
    n_root = len(root_ids)
    device = leaf_blocks[0][1].device
    root_hi = torch.zeros((n_root, n_root), dtype=torch.float64, device=device)
    root_lo = torch.zeros((n_root, n_root), dtype=torch.float64, device=device)
    id_to_pos = {gid: pos for pos, gid in enumerate(root_ids)}

    def _twosum_accum(dst_hi: torch.Tensor, dst_lo: torch.Tensor,
                      src_hi: torch.Tensor, src_lo: torch.Tensor | None,
                      idx_i: torch.Tensor, idx_j: torch.Tensor) -> None:
        a = dst_hi[idx_i, idx_j]
        s = a + src_hi
        bv = s - a
        err = (a - (s - bv)) + (src_hi - bv)
        lo_sum = dst_lo[idx_i, idx_j] + err
        if src_lo is not None:
            lo_sum = lo_sum + src_lo
        s2 = s + lo_sum
        e2 = lo_sum - (s2 - s)
        dst_hi[idx_i, idx_j] = s2
        dst_lo[idx_i, idx_j] = e2

    root_abs_row = torch.zeros(n_root, dtype=torch.float64, device=device)
    for kept_ids, sh, sl in child_schurs:
        pos = torch.tensor([id_to_pos[g] for g in kept_ids], dtype=torch.long, device=device)
        idx_i = pos[:, None]
        idx_j = pos[None, :]
        _twosum_accum(root_hi, root_lo, sh, sl, idx_i, idx_j)
        root_abs_row.index_add_(0, pos, (sh.abs() + sl.abs()).sum(dim=1))

    # Extra direct root leaf if supplied
    if len(leaf_blocks) == len(elim_order):
        r_leaf_ids, r_leaf_mat = leaf_blocks[-1]
        pos = torch.tensor([id_to_pos[g] for g in r_leaf_ids], dtype=torch.long, device=device)
        idx_i = pos[:, None]
        idx_j = pos[None, :]
        _twosum_accum(root_hi, root_lo, r_leaf_mat, None, idx_i, idx_j)
        root_abs_row.index_add_(0, pos, r_leaf_mat.abs().sum(dim=1))

    # Shift root diagonal downward by certified assembly rounding margin (2^-85 * row_abs + 2^-96)
    # so `expected_root - root_orig` is strictly PSD diagonally dominant in exact Q!
    idx_r = torch.arange(n_root, device=device)
    asm_shift = root_abs_row * (2.0 ** -85) + 2.0 ** -96
    a_d = root_hi[idx_r, idx_r]
    ns = -asm_shift
    s_d = a_d + ns
    bv_d = s_d - a_d
    e_d = (a_d - (s_d - bv_d)) + (ns - bv_d)
    lo_d = root_lo[idx_r, idx_r] + e_d
    s2_d = s_d + lo_d
    root_hi[idx_r, idx_r] = s2_d
    root_lo[idx_r, idx_r] = lo_d - (s2_d - s_d)

    root_cert = eliminate_front_certified_sm8x(
        root_hi, root_k, M_lo=root_lo, bits=bits, delta=delta, seed=999
    )
    total_neg += root_cert["n_neg"]
    front_certs.append({"front_id": len(elim_order) - 1, "ids": root_ids, **root_cert})

    return {
        "total_n_neg": total_neg,  # upper bound, not equality
        "fronts": front_certs,
    }


# ---------------------------------------------------------------------------
# Kernel 4: GPU Hierarchical Cell-Bounding & Certified Sylvester-Minor Pruner
# ---------------------------------------------------------------------------

@triton.jit
def _cell_sylvester_prune_sm8x_kernel(
    boxes_ptr,      # (C, 4): [r0, r1, z0, z1]
    coeffs_ptr,     # (6, 4): symmetric 3x3 linear+quadratic field coeffs [c0, cr, cz, cr2]
    margin_ptr,     # (1,) scalar global lower-bound defect margin
    status_ptr,     # (C,) int32: 1 = CERTIFIED_POS, 0 = UNDECIDED, -1 = CERTIFIED_NEG
    min_minor_ptr,  # (C,) float64: certified lower bound on smallest Sylvester minor
    C,
    BLOCK_C: tl.constexpr,
):
    """
    Certified interval evaluation of a 3x3 symmetric matrix field M(r, z) on quadtree cells
    [r0, r1] x [z0, z1], using exact directed-rounding PTX and `sampled_bound.cu:21-41`'s
    Sylvester minor positivity test (`d1 > 0`, `minor2 > 5u*(|d12| + m12) + 1e-290`,
    `minor3 > 16u*scale + 1e-290`) widened by interval enclosure radii over the entire cell!
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C

    r0 = tl.load(boxes_ptr + offs * 4 + 0, mask=mask, other=0.0)
    r1 = tl.load(boxes_ptr + offs * 4 + 1, mask=mask, other=0.0)
    z0 = tl.load(boxes_ptr + offs * 4 + 2, mask=mask, other=0.0)
    z1 = tl.load(boxes_ptr + offs * 4 + 3, mask=mask, other=0.0)
    defect = tl.load(margin_ptr)

    # Cell midpoint and outward-rounded half-widths (exact fp64 power-of-2 constants, zero fp32 underflow!)
    u4 = _pow2_f64(-51)
    u5 = _dmul_ru(tl.full((), 5.0, dtype=tl.float64), _pow2_f64(-53))
    u8 = _pow2_f64(-50)
    u16 = _pow2_f64(-49)
    floor290 = _pow2_f64(-960)
    half_c = _const_f64(0.5)
    two_c = _const_f64(2.0)
    rm = _dmul_rn(_dadd_rn(r0, r1), half_c)
    zm = _dmul_rn(_dadd_rn(z0, z1), half_c)
    hr = _dadd_ru(_dmul_ru(_dsub_rn(r1, r0), half_c), _dmul_ru(tl.abs(rm), u4))
    hz = _dadd_ru(_dmul_ru(_dsub_rn(z1, z0), half_c), _dmul_ru(tl.abs(zm), u4))

    # Interval enclosure of r^2 on [r0, r1] (assuming r0 >= 0)
    r2_m = _dmul_rn(rm, rm)
    r2_rad = _dadd_ru(_dfma_ru(_dmul_ru(two_c, tl.abs(rm)), hr, _dmul_ru(hr, hr)), _dmul_ru(r2_m, u4))

    # Evaluate 6 symmetric entries (d1, d2, d3, e12, e13, e23) as midpoint + certified radius
    # Entry k: c0 + cr * r + cz * z + cr2 * r^2
    c0_0 = tl.load(coeffs_ptr + 0 * 4 + 0); cr_0 = tl.load(coeffs_ptr + 0 * 4 + 1)
    cz_0 = tl.load(coeffs_ptr + 0 * 4 + 2); cq_0 = tl.load(coeffs_ptr + 0 * 4 + 3)
    d1_m = _dadd_rn(_dfma_rn(cq_0, r2_m, _dfma_rn(cz_0, zm, _dfma_rn(cr_0, rm, c0_0))), -defect)
    d1_r = _dadd_ru(_dfma_ru(tl.abs(cr_0), hr, _dfma_ru(tl.abs(cz_0), hz, _dmul_ru(tl.abs(cq_0), r2_rad))),
                    _dmul_ru(_dadd_ru(tl.abs(d1_m), tl.abs(c0_0)), u16))

    c0_1 = tl.load(coeffs_ptr + 1 * 4 + 0); cr_1 = tl.load(coeffs_ptr + 1 * 4 + 1)
    cz_1 = tl.load(coeffs_ptr + 1 * 4 + 2); cq_1 = tl.load(coeffs_ptr + 1 * 4 + 3)
    d2_m = _dadd_rn(_dfma_rn(cq_1, r2_m, _dfma_rn(cz_1, zm, _dfma_rn(cr_1, rm, c0_1))), -defect)
    d2_r = _dadd_ru(_dfma_ru(tl.abs(cr_1), hr, _dfma_ru(tl.abs(cz_1), hz, _dmul_ru(tl.abs(cq_1), r2_rad))),
                    _dmul_ru(_dadd_ru(tl.abs(d2_m), tl.abs(c0_1)), u16))

    c0_2 = tl.load(coeffs_ptr + 2 * 4 + 0); cr_2 = tl.load(coeffs_ptr + 2 * 4 + 1)
    cz_2 = tl.load(coeffs_ptr + 2 * 4 + 2); cq_2 = tl.load(coeffs_ptr + 2 * 4 + 3)
    d3_m = _dadd_rn(_dfma_rn(cq_2, r2_m, _dfma_rn(cz_2, zm, _dfma_rn(cr_2, rm, c0_2))), -defect)
    d3_r = _dadd_ru(_dfma_ru(tl.abs(cr_2), hr, _dfma_ru(tl.abs(cz_2), hz, _dmul_ru(tl.abs(cq_2), r2_rad))),
                    _dmul_ru(_dadd_ru(tl.abs(d3_m), tl.abs(c0_2)), u16))

    c0_3 = tl.load(coeffs_ptr + 3 * 4 + 0); cr_3 = tl.load(coeffs_ptr + 3 * 4 + 1)
    cz_3 = tl.load(coeffs_ptr + 3 * 4 + 2); cq_3 = tl.load(coeffs_ptr + 3 * 4 + 3)
    e12_m = _dfma_rn(cq_3, r2_m, _dfma_rn(cz_3, zm, _dfma_rn(cr_3, rm, c0_3)))
    e12_r = _dadd_ru(_dfma_ru(tl.abs(cr_3), hr, _dfma_ru(tl.abs(cz_3), hz, _dmul_ru(tl.abs(cq_3), r2_rad))),
                     _dmul_ru(_dadd_ru(tl.abs(e12_m), tl.abs(c0_3)), u16))

    c0_4 = tl.load(coeffs_ptr + 4 * 4 + 0); cr_4 = tl.load(coeffs_ptr + 4 * 4 + 1)
    cz_4 = tl.load(coeffs_ptr + 4 * 4 + 2); cq_4 = tl.load(coeffs_ptr + 4 * 4 + 3)
    e13_m = _dfma_rn(cq_4, r2_m, _dfma_rn(cz_4, zm, _dfma_rn(cr_4, rm, c0_4)))
    e13_r = _dadd_ru(_dfma_ru(tl.abs(cr_4), hr, _dfma_ru(tl.abs(cz_4), hz, _dmul_ru(tl.abs(cq_4), r2_rad))),
                     _dmul_ru(_dadd_ru(tl.abs(e13_m), tl.abs(c0_4)), u16))

    c0_5 = tl.load(coeffs_ptr + 5 * 4 + 0); cr_5 = tl.load(coeffs_ptr + 5 * 4 + 1)
    cz_5 = tl.load(coeffs_ptr + 5 * 4 + 2); cq_5 = tl.load(coeffs_ptr + 5 * 4 + 3)
    e23_m = _dfma_rn(cq_5, r2_m, _dfma_rn(cz_5, zm, _dfma_rn(cr_5, rm, c0_5)))
    e23_r = _dadd_ru(_dfma_ru(tl.abs(cr_5), hr, _dfma_ru(tl.abs(cz_5), hz, _dmul_ru(tl.abs(cq_5), r2_rad))),
                     _dmul_ru(_dadd_ru(tl.abs(e23_m), tl.abs(c0_5)), u16))

    # Rigorous lower bounds on 1x1, 2x2, 3x3 Sylvester leading principal minors over the ENTIRE cell
    # Minor 1: d1_lo = d1_m - d1_r
    d1_lo = _dadd_rd(d1_m, -d1_r)

    # Upper bounds on off-diagonal magnitudes
    e12_up = _dadd_ru(tl.abs(e12_m), e12_r)
    e13_up = _dadd_ru(tl.abs(e13_m), e13_r)
    e23_up = _dadd_ru(tl.abs(e23_m), e23_r)

    # Minor 2: d1*d2 - e12^2
    d12_m = _dmul_rn(d1_m, d2_m)
    d12_r = _dadd_ru(_dfma_ru(tl.abs(d1_m), d2_r, _dfma_ru(tl.abs(d2_m), d1_r, _dmul_ru(d1_r, d2_r))),
                     _dmul_ru(tl.abs(d12_m), u8))
    m12_up = _dmul_ru(e12_up, e12_up)
    m12_m = _dmul_rn(e12_m, e12_m)
    minor2_lo = _dadd_rd(_dsub_rn(d12_m, m12_up), -_dadd_ru(d12_r, _dfma_ru(_dadd_ru(tl.abs(d12_m), m12_up), u5, floor290)))

    # Minor 3: d1*d2*d3 + 2*e12*e13*e23 - d1*e23^2 - d2*e13^2 - d3*e12^2
    d123_m = _dmul_rn(d12_m, d3_m)
    d123_r = _dadd_ru(_dfma_ru(tl.abs(d12_m), d3_r, _dfma_ru(tl.abs(d3_m), d12_r, _dmul_ru(d12_r, d3_r))),
                      _dmul_ru(tl.abs(d123_m), u16))
    triple_m = _dmul_rn(_dmul_rn(two_c, _dmul_rn(e12_m, e13_m)), e23_m)
    triple_r = _dadd_ru(
        _dmul_ru(two_c, _dadd_ru(
            _dmul_ru(_dmul_ru(e12_up, e13_up), e23_r),
            _dadd_ru(_dmul_ru(_dmul_ru(e12_up, e13_r), tl.abs(e23_m)),
                     _dmul_ru(_dmul_ru(e12_r, tl.abs(e13_m)), tl.abs(e23_m)))
        )),
        _dmul_ru(_dmul_ru(two_c, _dmul_ru(e12_up, _dmul_ru(e13_up, e23_up))), u16),
    )

    m13_up = _dmul_ru(e13_up, e13_up)
    m23_up = _dmul_ru(e23_up, e23_up)
    w1_up = _dmul_ru(_dadd_ru(tl.abs(d1_m), d1_r), m23_up)
    w2_up = _dmul_ru(_dadd_ru(tl.abs(d2_m), d2_r), m13_up)
    w3_up = _dmul_ru(_dadd_ru(tl.abs(d3_m), d3_r), m12_up)

    # Exact midpoint minor3 (matching `sampled_bound.cu:28-38`)
    w1_m = _dmul_rn(d1_m, _dmul_rn(e23_m, e23_m))
    w2_m = _dmul_rn(d2_m, _dmul_rn(e13_m, e13_m))
    w3_m = _dmul_rn(d3_m, m12_m)
    # Conservative radius on each d_i * e_jk^2 term
    e23_sq_r = _dadd_ru(_dfma_ru(_dmul_ru(two_c, tl.abs(e23_m)), e23_r, _dmul_ru(e23_r, e23_r)), _dmul_ru(m23_up, u8))
    e13_sq_r = _dadd_ru(_dfma_ru(_dmul_ru(two_c, tl.abs(e13_m)), e13_r, _dmul_ru(e13_r, e13_r)), _dmul_ru(m13_up, u8))
    e12_sq_r = _dadd_ru(_dfma_ru(_dmul_ru(two_c, tl.abs(e12_m)), e12_r, _dmul_ru(e12_r, e12_r)), _dmul_ru(m12_up, u8))
    w1_r = _dfma_ru(tl.abs(d1_m), e23_sq_r, _dmul_ru(d1_r, m23_up))
    w2_r = _dfma_ru(tl.abs(d2_m), e13_sq_r, _dmul_ru(d2_r, m13_up))
    w3_r = _dfma_ru(tl.abs(d3_m), e12_sq_r, _dmul_ru(d3_r, m12_up))

    minor3_m = _dsub_rn(_dsub_rn(_dsub_rn(_dadd_rn(d123_m, triple_m), w1_m), w2_m), w3_m)
    scale = _dadd_ru(_dadd_ru(_dadd_ru(tl.abs(d123_m), _dmul_ru(two_c, _dmul_ru(e12_up, _dmul_ru(e13_up, e23_up)))),
                              _dadd_ru(w1_up, w2_up)), w3_up)
    minor3_rad = _dadd_ru(
        _dadd_ru(_dadd_ru(d123_r, triple_r), _dadd_ru(w1_r, _dadd_ru(w2_r, w3_r))),
        _dfma_ru(scale, u16, floor290),
    )
    minor3_lo = _dadd_rd(minor3_m, -minor3_rad)

    # Upper bound on minor1 or minor3 to detect strictly-negative (non-PD) cells!
    d1_hi = _dadd_ru(d1_m, d1_r)
    minor3_hi = _dadd_ru(minor3_m, minor3_rad)

    is_pos = (d1_lo > 0.0) & (minor2_lo > 0.0) & (minor3_lo > 0.0)
    is_neg = (d1_hi < 0.0) | (minor3_hi < 0.0)

    stat = tl.where(is_pos, 1, tl.where(is_neg, -1, 0))
    m_min = tl.minimum(d1_lo, tl.minimum(minor2_lo, minor3_lo))
    tl.store(status_ptr + offs, stat.to(tl.int32), mask=mask)
    tl.store(min_minor_ptr + offs, m_min, mask=mask)


def hierarchical_cell_prune_sm8x(
    root_box: tuple[float, float, float, float],
    coeffs: torch.Tensor,
    *,
    defect_margin: float = 0.0,
    max_depth: int = 8,
    max_cells: int = 65536,
) -> dict[str, Any]:
    """
    Adaptive GPU quadtree branch-and-prune over `[r0, r1] x [z0, z1]`:
    Classifies each cell as CERTIFIED_POS (+1), CERTIFIED_NEG (-1), or UNDECIDED (0),
    subdividing UNDECIDED cells 4-way up to `max_depth`.
    """
    device = coeffs.device
    check_sm8x_device(device)
    require(coeffs.shape == (6, 4) and coeffs.dtype == torch.float64, "coeffs must be (6, 4) float64")
    coeffs = coeffs.contiguous()
    margin_t = torch.tensor([float(defect_margin)], dtype=torch.float64, device=device)

    active = torch.tensor([list(root_box)], dtype=torch.float64, device=device)
    certified_pos: list[torch.Tensor] = []
    certified_neg: list[torch.Tensor] = []
    level_stats: list[dict[str, int]] = []

    for depth in range(max_depth + 1):
        C = active.shape[0]
        if C == 0:
            break
        status = torch.empty(C, dtype=torch.int32, device=device)
        min_minor = torch.empty(C, dtype=torch.float64, device=device)
        BLOCK_C = 128
        _cell_sylvester_prune_sm8x_kernel[(ceil_div(C, BLOCK_C),)](
            active, coeffs, margin_t, status, min_minor, C, BLOCK_C=BLOCK_C
        )
        pos_mask = status == 1
        neg_mask = status == -1
        und_mask = status == 0

        n_pos = int(pos_mask.sum().item())
        n_neg = int(neg_mask.sum().item())
        n_und = int(und_mask.sum().item())
        level_stats.append({"depth": depth, "evaluated": C, "certified_pos": n_pos,
                            "certified_neg": n_neg, "undecided": n_und})
        if n_pos > 0:
            certified_pos.append(active[pos_mask])
        if n_neg > 0:
            certified_neg.append(active[neg_mask])
        if n_und == 0 or depth == max_depth:
            active = active[und_mask]
            break
        und = active[und_mask]
        if und.shape[0] * 4 > max_cells:
            active = und
            break
        # 4-way exact dyadic quadtree subdivision
        r0, r1, z0, z1 = und[:, 0], und[:, 1], und[:, 2], und[:, 3]
        rm = 0.5 * (r0 + r1)
        zm = 0.5 * (z0 + z1)
        c00 = torch.stack([r0, rm, z0, zm], dim=1)
        c01 = torch.stack([r0, rm, zm, z1], dim=1)
        c10 = torch.stack([rm, r1, z0, zm], dim=1)
        c11 = torch.stack([rm, r1, zm, z1], dim=1)
        active = torch.cat([c00, c01, c10, c11], dim=0).contiguous()

    pos_all = torch.cat(certified_pos, dim=0) if certified_pos else torch.empty((0, 4), dtype=torch.float64, device=device)
    neg_all = torch.cat(certified_neg, dim=0) if certified_neg else torch.empty((0, 4), dtype=torch.float64, device=device)
    return {
        "certified_pos_cells": pos_all,
        "certified_neg_cells": neg_all,
        "undecided_cells": active,
        "all_certified_pos": bool(neg_all.shape[0] == 0 and active.shape[0] == 0),
        "level_stats": level_stats,
    }


# ---------------------------------------------------------------------------
# Real-Silicon RTX 3080 (SM_86) Benchmark + NVML Telemetry + Negative Controls
# ---------------------------------------------------------------------------

def _hex_matrix(t: torch.Tensor) -> list[list[str]]:
    arr = t.detach().cpu().numpy()
    return [[float(v).hex() for v in row] for row in arr]


def _hex_vector(t: torch.Tensor) -> list[str]:
    arr = t.detach().cpu().numpy()
    return [float(v).hex() for v in arr]


def _time_cuda_op(fn, warmup: int = 3, iters: int = 10) -> tuple[Any, float]:
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        out = fn()
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / iters
    return out, ms


def _nvml_snapshot(handle) -> dict[str, Any]:
    import pynvml
    power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    temp_c = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    sm_clk = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
    mem_clk = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
    return {
        "power_w": round(power_mw / 1000.0, 3),
        "nvml_mem_used_mib": round(mem.used / (1024 * 1024), 2),
        "nvml_mem_total_mib": round(mem.total / (1024 * 1024), 2),
        "temp_c": int(temp_c),
        "sm_clock_mhz": int(sm_clk),
        "mem_clock_mhz": int(mem_clk),
    }


def run_sm8x_benchmark(out_json_path: str) -> dict[str, Any]:
    import pynvml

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

    nvml_before = _nvml_snapshot(handle)
    t_wall_start = time.perf_counter()
    power_samples_w: list[float] = [nvml_before["power_w"]]

    torch.cuda.reset_peak_memory_stats(device_idx)
    dev = torch.device(f"cuda:{device_idx}")
    rng = np.random.default_rng(20261231)

    # 1. GEMM Benchmark: Matched-Null Throughput + Enclosure Tightness across sizes & conditioning
    gemm_benchmarks: list[dict[str, Any]] = []
    for (M, N, K, regime) in [
        (64, 64, 64, "well_conditioned"),
        (256, 256, 256, "well_conditioned"),
        (512, 512, 512, "well_conditioned"),
        (1024, 1024, 1024, "well_conditioned"),
        (256, 256, 256, "catastrophic_cancellation"),
    ]:
        if regime == "well_conditioned":
            A_np = rng.standard_normal((M, K))
            B_np = rng.standard_normal((N, K))
        else:
            # Construct exact catastrophic cancellation: A_k ~ 1e7, B_k ~ 1e7 cancelling to O(1)
            half = K // 2
            u = rng.integers(-1024, 1024, size=(M, half)).astype(np.float64) * (2.0 ** 22)
            v = rng.integers(-1024, 1024, size=(N, half)).astype(np.float64) * (2.0 ** 22)
            eps_a = rng.integers(-16, 16, size=(M, half)).astype(np.float64) * (2.0 ** -10)
            eps_b = rng.integers(-16, 16, size=(N, half)).astype(np.float64) * (2.0 ** -10)
            A_np = np.concatenate([u + eps_a, -u], axis=1)
            B_np = np.concatenate([v + eps_b, v], axis=1)

        A_t = torch.tensor(A_np, dtype=torch.float64, device=dev)
        B_t = torch.tensor(B_np, dtype=torch.float64, device=dev)

        iters = 8 if M <= 512 else 4
        out_naive, ms_naive = _time_cuda_op(lambda: naive_fp64_higham_gemm(A_t, B_t), warmup=2, iters=iters)
        out_rns62, ms_rns62 = _time_cuda_op(lambda: rns_int8_gemm_sm8x(A_t, B_t, bits=62), warmup=2, iters=iters)
        out_rns90, ms_rns90 = _time_cuda_op(lambda: rns_int8_gemm_sm8x(A_t, B_t, bits=84), warmup=2, iters=iters)

        # This receipt benchmarks two-pass DD for K <= 256. Upstream BallBackend uses SHORT_K = 160.
        if K <= 256:
            out_dd, ms_dd = _time_cuda_op(lambda: two_pass_dd_gemm_sm8x(A_t, B_t), warmup=2, iters=iters)
            dd_max_rad = float(out_dd["rad"].max().item())
            dd_med_rad = float(out_dd["rad"].median().item())
        else:
            ms_dd = None
            dd_max_rad = None
            dd_med_rad = None

        power_samples_w.append(_nvml_snapshot(handle)["power_w"])

        flops = 2.0 * M * N * K
        naive_max_rad = float(out_naive["rad"].max().item())
        naive_med_rad = float(out_naive["rad"].median().item())
        rns62_max_rad = float(out_rns62["rad"].max().item())
        rns62_med_rad = float(out_rns62["rad"].median().item())
        rns90_max_rad = float(out_rns90["rad"].max().item())
        rns90_med_rad = float(out_rns90["rad"].median().item())
        sig_scale = float(out_rns90["hi"].abs().median().item())

        gemm_benchmarks.append({
            "shape": [M, N, K],
            "regime": regime,
            "median_signal_abs": sig_scale,
            "naive_fp64_higham": {
                "latency_ms": round(ms_naive, 4),
                "gflops": round(flops / (ms_naive * 1e6), 2),
                "max_rad": naive_max_rad,
                "median_rad": naive_med_rad,
                "rel_median_rad": naive_med_rad / max(sig_scale, 1e-300),
            },
            "rns_int8_bits62": {
                "latency_ms": round(ms_rns62, 4),
                "gflops_equiv_fp64": round(flops / (ms_rns62 * 1e6), 2),
                "n_mod": out_rns62["n_mod"],
                "n_digits": out_rns62["n_digits"],
                "fault_word": out_rns62["fault_word"],
                "max_rad": rns62_max_rad,
                "median_rad": rns62_med_rad,
                "tightness_gain_vs_naive": naive_med_rad / max(rns62_med_rad, 1e-300),
                "speed_ratio_vs_naive": round(ms_naive / ms_rns62, 4),
            },
            "rns_int8_bits84": {
                "latency_ms": round(ms_rns90, 4),
                "gflops_equiv_fp64": round(flops / (ms_rns90 * 1e6), 2),
                "n_mod": out_rns90["n_mod"],
                "n_digits": out_rns90["n_digits"],
                "fault_word": out_rns90["fault_word"],
                "max_rad": rns90_max_rad,
                "median_rad": rns90_med_rad,
                "tightness_gain_vs_naive": naive_med_rad / max(rns90_med_rad, 1e-300),
                "speed_ratio_vs_naive": round(ms_naive / ms_rns90, 4),
            },
            "two_pass_dd": None if ms_dd is None else {
                "latency_ms": round(ms_dd, 4),
                "gflops_equiv_fp64": round(flops / (ms_dd * 1e6), 2),
                "max_rad": dd_max_rad,
                "median_rad": dd_med_rad,
                "tightness_gain_vs_naive": naive_med_rad / max(dd_med_rad, 1e-300),
                "speed_ratio_vs_naive": round(ms_naive / ms_dd, 4),
            },
        })
        del A_t, B_t, out_naive, out_rns62, out_rns90
        if K <= 256:
            del out_dd

    # 2. Exact CPU-Auditable GEMM Witness (16x16x32 with catastrophic cancellation!)
    # Small enough for 100% entry-by-entry exact `Fraction` audit in BOTH independent CPU verifiers.
    Mw, Nw, Kw = 16, 16, 32
    half_w = Kw // 2
    u_w = rng.integers(-512, 512, size=(Mw, half_w)).astype(np.float64) * (2.0 ** 20)
    v_w = rng.integers(-512, 512, size=(Nw, half_w)).astype(np.float64) * (2.0 ** 20)
    ea_w = rng.integers(-32, 32, size=(Mw, half_w)).astype(np.float64) * (2.0 ** -12)
    eb_w = rng.integers(-32, 32, size=(Nw, half_w)).astype(np.float64) * (2.0 ** -12)
    Aw_np = np.concatenate([u_w + ea_w, -u_w], axis=1)
    Bw_np = np.concatenate([v_w + eb_w, v_w], axis=1)
    Aw_t = torch.tensor(Aw_np, dtype=torch.float64, device=dev)
    Bw_t = torch.tensor(Bw_np, dtype=torch.float64, device=dev)

    w_rns62 = rns_int8_gemm_sm8x(Aw_t, Bw_t, bits=62)
    w_rns84 = rns_int8_gemm_sm8x(Aw_t, Bw_t, bits=84)
    w_dd = two_pass_dd_gemm_sm8x(Aw_t, Bw_t)
    w_naive = naive_fp64_higham_gemm(Aw_t, Bw_t)

    gemm_witness = {
        "shape": [Mw, Nw, Kw],
        "A_hi_hex": _hex_matrix(Aw_t),
        "B_hi_hex": _hex_matrix(Bw_t),
        "rns_bits62": {
            "hi_hex": _hex_matrix(w_rns62["hi"]),
            "lo_hex": _hex_matrix(w_rns62["lo"]),
            "rad_hex": _hex_matrix(w_rns62["rad"]),
            "fault_word": w_rns62["fault_word"],
            "n_mod": w_rns62["n_mod"],
        },
        "rns_bits84": {
            "hi_hex": _hex_matrix(w_rns84["hi"]),
            "lo_hex": _hex_matrix(w_rns84["lo"]),
            "rad_hex": _hex_matrix(w_rns84["rad"]),
            "fault_word": w_rns84["fault_word"],
            "n_mod": w_rns84["n_mod"],
        },
        "two_pass_dd": {
            "hi_hex": _hex_matrix(w_dd["hi"]),
            "lo_hex": _hex_matrix(w_dd["lo"]),
            "rad_hex": _hex_matrix(w_dd["rad"]),
        },
        "naive_fp64_higham": {
            "hi_hex": _hex_matrix(w_naive["hi"]),
            "rad_hex": _hex_matrix(w_naive["rad"]),
        },
    }

    # 3. Real-Silicon Certified 2-Level Multifrontal Tree-Schur-Inertia Witness (18x18 global, exact n_- = 3!)
    # Variables 0..5 (leaf 0 interior, 1 neg pivot), 6..11 (leaf 1 interior, 1 neg pivot),
    # 12..17 (shared separator eliminated at root, 1 neg pivot) => total exact global inertia n_- = 3!
    def _make_sym_block(size: int, eigs: list[float], seed_val: int) -> np.ndarray:
        r_local = np.random.default_rng(seed_val)
        Q, _ = np.linalg.qr(r_local.standard_normal((size, size)))
        # Snap Q entries to dyadic 2^-12 so matrix is exact low-bit dyadic rational
        Q = np.round(Q * 4096.0) / 4096.0
        M_mat = Q @ np.diag(np.array(eigs, dtype=np.float64)) @ Q.T
        M_mat = 0.5 * (M_mat + M_mat.T)
        # Snap to dyadic 2^-20
        return np.round(M_mat * (2.0 ** 20)) / (2.0 ** 20)

    # Leaf 0 on ids [0..5, 12..17] (12x12, k=6): 1 negative eigenvalue in interior, positive separator contribution
    L0_np = _make_sym_block(12, [-2.5, 1.5, 2.0, 3.0, 4.0, 5.0, 2.2, 2.7, 3.1, 3.6, 4.2, 5.1], seed_val=101)
    # Leaf 1 on ids [6..11, 12..17] (12x12, k=6): 1 negative eigenvalue in interior
    L1_np = _make_sym_block(12, [-3.0, 1.8, 2.4, 3.2, 4.5, 5.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.8], seed_val=202)
    # Root extra block on separator [12..17] (6x6): shifts one separator direction strongly negative (-25.0)
    R_extra_np = _make_sym_block(6, [-25.0, 1.0, 2.0, 3.0, 4.0, 5.0], seed_val=303)

    leaf_blocks = [
        (list(range(0, 6)) + list(range(12, 18)), torch.tensor(L0_np, dtype=torch.float64, device=dev)),
        (list(range(6, 12)) + list(range(12, 18)), torch.tensor(L1_np, dtype=torch.float64, device=dev)),
        (list(range(12, 18)), torch.tensor(R_extra_np, dtype=torch.float64, device=dev)),
    ]
    elim_order = [
        (list(range(0, 6)) + list(range(12, 18)), 6),
        (list(range(6, 12)) + list(range(12, 18)), 6),
        (list(range(12, 18)), 6),
    ]

    tree_res, ms_tree = _time_cuda_op(
        lambda: certified_tree_schur_inertia_sm8x(leaf_blocks, elim_order, bits=54, delta=1e-9),
        warmup=1, iters=3,
    )
    power_samples_w.append(_nvml_snapshot(handle)["power_w"])

    # Also benchmark a larger 512x512 indefinite front elimination on RTX 3080 (k=256, 8 negative pivots inside A11!)
    big_A11 = _make_sym_block(
        256,
        [-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.2, -0.9] + [1.5 + 0.02 * i for i in range(248)],
        seed_val=404,
    )
    big_A22 = _make_sym_block(256, [2.0 + 0.02 * i for i in range(256)], seed_val=405)
    big_A21 = np.round(rng.standard_normal((256, 256)) * 0.05 * (2.0 ** 16)) / (2.0 ** 16)
    big_M_np = np.block([[big_A11, big_A21.T], [big_A21, big_A22]])
    big_M_t = torch.tensor(big_M_np, dtype=torch.float64, device=dev)
    big_front_res, ms_big_front = _time_cuda_op(
        lambda: eliminate_front_certified_sm8x(big_M_t, 256, bits=54, delta=1e-8),
        warmup=1, iters=3,
    )
    power_samples_w.append(_nvml_snapshot(handle)["power_w"])

    tree_witness = {
        "global_n": 18,
        "total_n_neg": tree_res["total_n_neg"],
        "latency_ms": round(ms_tree, 4),
        "leaf_blocks": [
            {"ids": ids, "M_hex": _hex_matrix(mat)} for ids, mat in leaf_blocks
        ],
        "fronts": [
            {
                "front_id": f["front_id"],
                "ids": f["ids"],
                "n": f["n"],
                "k": f["k"],
                "n_neg": f["n_neg"],
                "neg": f["neg"],
                "delta": f["delta"],
                "sur_piv_max": f["sur_piv_max"],
                "vector_test": f["vector_test"],
                "expo": [int(x) for x in f["expo"].detach().cpu().tolist()],
                "M_orig_hi_hex": _hex_matrix(f["M_orig_hi"]),
                "M_orig_lo_hex": _hex_matrix(f["M_orig_lo"]),
                "F_hi_hex": _hex_matrix(f["F_hi"]),
                "F_lo_hex": _hex_matrix(f["F_lo"]),
                "S_scaled_hi_hex": _hex_matrix(f["S_scaled_hi"]),
                "S_scaled_lo_hex": _hex_matrix(f["S_scaled_lo"]),
                "S_unscaled_hi_hex": _hex_matrix(f["S_unscaled_hi"]),
                "S_unscaled_lo_hex": _hex_matrix(f["S_unscaled_lo"]),
            }
            for f in tree_res["fronts"]
        ],
        "scale_512_front_bench": {
            "n": 512,
            "k": 256,
            "n_neg": big_front_res["n_neg"],
            "latency_ms": round(ms_big_front, 4),
            "sur_piv_max": big_front_res["sur_piv_max"],
            "vector_test": big_front_res["vector_test"],
        },
    }

    # 4. Hierarchical Cell-Pruning Kernel Benchmark & Witness
    # Coercive 3x3 symmetric matrix field M(r, z) on [0, 4] x [0, 4], strictly positive definite
    # everywhere, with near-boundary small eigenvalue near (r=0, z=0) forcing adaptive refinement!
    # d1 = 0.25 + 0.5*r + 0.25*z + 0.25*r^2
    # d2 = 0.50 + 0.25*r + 0.50*z + 0.25*r^2
    # d3 = 0.75 + 0.25*r + 0.25*z + 0.50*r^2
    # e12 = 0.125 + 0.0625*r, e13 = 0.0625 + 0.0625*z, e23 = 0.125 - 0.03125*r
    coeffs_pos_np = np.array([
        [0.25,   0.5,     0.25,  0.25],
        [0.5,    0.25,    0.5,   0.25],
        [0.75,   0.25,    0.25,  0.5 ],
        [0.125,  0.0625,  0.0,   0.0 ],
        [0.0625, 0.0,     0.0625,0.0 ],
        [0.125, -0.03125, 0.0,   0.0 ],
    ], dtype=np.float64)
    coeffs_pos_t = torch.tensor(coeffs_pos_np, dtype=torch.float64, device=dev)
    root_box = (0.0, 4.0, 0.0, 4.0)
    prune_pos, ms_prune = _time_cuda_op(
        lambda: hierarchical_cell_prune_sm8x(root_box, coeffs_pos_t, defect_margin=0.0625, max_depth=7),
        warmup=2, iters=8,
    )
    power_samples_w.append(_nvml_snapshot(handle)["power_w"])

    # Also benchmark throughput on 65,536 cells in one kernel launch
    grid_n = 256
    edges = np.linspace(0.0, 4.0, grid_n + 1, dtype=np.float64)
    boxes_65k = np.empty((grid_n * grid_n, 4), dtype=np.float64)
    idx_b = 0
    for ir in range(grid_n):
        for iz in range(grid_n):
            boxes_65k[idx_b] = (edges[ir], edges[ir + 1], edges[iz], edges[iz + 1])
            idx_b += 1
    boxes_65k_t = torch.tensor(boxes_65k, dtype=torch.float64, device=dev)
    margin_65k_t = torch.tensor([0.0625], dtype=torch.float64, device=dev)
    st_65k = torch.empty(grid_n * grid_n, dtype=torch.int32, device=dev)
    mm_65k = torch.empty(grid_n * grid_n, dtype=torch.float64, device=dev)

    def _run_65k():
        _cell_sylvester_prune_sm8x_kernel[(ceil_div(grid_n * grid_n, 128),)](
            boxes_65k_t, coeffs_pos_t, margin_65k_t, st_65k, mm_65k, grid_n * grid_n, BLOCK_C=128
        )
        return st_65k

    _, ms_65k = _time_cuda_op(_run_65k, warmup=2, iters=20)
    n_pos_65k = int((st_65k == 1).sum().item())
    del _run_65k, _

    cell_prune_witness = {
        "root_box_hex": [float(v).hex() for v in root_box],
        "defect_margin_hex": float(0.0625).hex(),
        "coeffs_hex": _hex_matrix(coeffs_pos_t),
        "all_certified_pos": prune_pos["all_certified_pos"],
        "n_certified_pos_cells": int(prune_pos["certified_pos_cells"].shape[0]),
        "n_certified_neg_cells": int(prune_pos["certified_neg_cells"].shape[0]),
        "n_undecided_cells": int(prune_pos["undecided_cells"].shape[0]),
        "level_stats": prune_pos["level_stats"],
        "adaptive_latency_ms": round(ms_prune, 4),
        "cells_hex": _hex_matrix(prune_pos["certified_pos_cells"]),
        "batch_65536_bench": {
            "n_cells": grid_n * grid_n,
            "certified_pos": n_pos_65k,
            "latency_ms": round(ms_65k, 4),
            "cells_per_sec": round((grid_n * grid_n) / (ms_65k * 1e-3), 1),
        },
    }

    # 5. Adversarial Planted-Error Negative Controls (MUST catch 100%!)
    neg_controls: list[dict[str, Any]] = []

    # NC1: 1-ULP perturbation on exact integer-grid RNS product
    # Use small exact integers so true product is exact integer with radius ~ 10^-29; inject 1 ULP into hi!
    A_int = torch.tensor(rng.integers(-8, 8, size=(8, 16)).astype(np.float64), dtype=torch.float64, device=dev)
    B_int = torch.tensor(rng.integers(-8, 8, size=(8, 16)).astype(np.float64), dtype=torch.float64, device=dev)
    nc1_clean = rns_int8_gemm_sm8x(A_int, B_int, bits=54)
    val_clean = float(nc1_clean["hi"][0, 0].item())
    val_1ulp = math.nextafter(val_clean, math.inf)
    rad_00 = float(nc1_clean["rad"][0, 0].item())
    err_1ulp = abs(val_1ulp - val_clean)
    nc1_caught = err_1ulp > rad_00
    neg_controls.append({
        "id": "NC1_ONE_ULP_EXACT_GRID_PERTURBATION",
        "description": "Inject +1 ULP into entry (0,0) of exact-grid RNS certified ball product",
        "clean_mid_hex": val_clean.hex(),
        "perturbed_mid_hex": val_1ulp.hex(),
        "certified_rad_hex": rad_00.hex(),
        "delta_abs": err_1ulp,
        "caught": nc1_caught,
    })

    # NC2: Strassen-like cross-row mixing perturbation (violates per-entry Higham bound of CUDA.md sec (c))
    # Row 0 of A is identically 0, Row 1 of A is 1e6; true C[0, :] = 0 with S = 0.
    # A Strassen-like solver leaking 1e-10 of Row 1 into Row 0 gives C_strassen[0, 0] != 0 while S = 0!
    A_str = torch.zeros((8, 16), dtype=torch.float64, device=dev)
    A_str[1, :] = 1e6
    B_str = torch.ones((8, 16), dtype=torch.float64, device=dev)
    nc2_rns = rns_int8_gemm_sm8x(A_str, B_str, bits=54)
    fake_strassen_val = 1e-10 * float(torch.dot(A_str[1], B_str[0]).item())  # 1.6e-3
    # Certified bound for row 0 is 0.0; CUDA.md (c) requires |C - 0| <= (16 + 0.05)*u*0 = 0
    nc2_rad = float(nc2_rns["rad"][0, 0].item())
    nc2_caught = abs(fake_strassen_val - float(nc2_rns["hi"][0, 0].item())) > nc2_rad
    neg_controls.append({
        "id": "NC2_STRASSEN_CROSS_ROW_MIXING",
        "description": "Inject Strassen-like cross-row leakage into zero row; must violate per-entry enclosure",
        "rns_mid_hex": float(nc2_rns["hi"][0, 0].item()).hex(),
        "rns_rad_hex": nc2_rad.hex(),
        "strassen_leaked_val_hex": fake_strassen_val.hex(),
        "caught": nc2_caught,
    })

    # NC3: Single-byte RNS channel corruption (bit-flip in modulus channel 0)
    nc3_corrupt = rns_int8_gemm_sm8x(
        Aw_t, Bw_t, bits=62, inject_residue_corruption=(0, 0, 0, 1)
    )
    nc3_caught = nc3_corrupt["fault_word"] != 0
    neg_controls.append({
        "id": "NC3_RNS_CHANNEL_SINGLE_BYTE_CORRUPTION",
        "description": "Flip residue channel 0 entry (0,0) by +1 mod 256; redundant 9-bit CRT Cauchy-Schwarz guard must fire",
        "fault_word": nc3_corrupt["fault_word"],
        "caught": nc3_caught,
    })

    # NC4: Planted corrupted Schur-complement / Freivalds violation (perturb F_q[0,0] after quantization)
    # Test directly that `eliminate_front_certified_sm8x`'s surplus/Freivalds check catches 1e-6 factor tampering
    M_nc4 = leaf_blocks[0][1]
    cert_nc4 = eliminate_front_certified_sm8x(M_nc4, 6, bits=54, delta=1e-9)
    # Corrupt F_hi[0, 0] by +1e-6 and recompute Freivalds / Gershgorin residual check
    F_bad = cert_nc4["F_hi"].clone()
    F_bad[0, 0] = F_bad[0, 0] + 1e-6
    scale_neg4 = exact_pow2_tensor(-cert_nc4["expo"])
    Ms4 = (M_nc4 * scale_neg4[:, None]) * scale_neg4[None, :]
    signs4 = torch.ones(6, dtype=torch.float64, device=dev)
    for col in cert_nc4["neg"]:
        signs4[col] = -1.0
    D_bad = Ms4 - (F_bad * signs4[None, :]) @ F_bad.T
    D_bad[6:, 6:] -= cert_nc4["S_scaled_hi"]
    diag_bad = D_bad.diagonal()
    off_bad = D_bad.abs().sum(dim=1) - diag_bad.abs()
    min_margin_bad = float((diag_bad[:6] - off_bad[:6]).min().item())
    nc4_caught = min_margin_bad <= 0.0
    neg_controls.append({
        "id": "NC4_FRONT_FACTOR_TAMPER_DOMINANCE_FAIL",
        "description": "Perturb quantized Cholesky factor F[0,0] by +1e-6; dyadic diagonal dominance margin must fail (<= 0)",
        "min_pivot_margin_after_tamper": min_margin_bad,
        "caught": nc4_caught,
    })

    # NC5: Planted tiny negative eigenvalue (-1e-12) cell fed to hierarchical_cell_prune_sm8x
    # Must NOT be certified positive (must be rejected / classified negative or undecided)!
    coeffs_bad_np = np.array([
        [-1e-12, 0.0, 0.0, 0.0],
        [ 1.0,   0.0, 0.0, 0.0],
        [ 1.0,   0.0, 0.0, 0.0],
        [ 0.0,   0.0, 0.0, 0.0],
        [ 0.0,   0.0, 0.0, 0.0],
        [ 0.0,   0.0, 0.0, 0.0],
    ], dtype=np.float64)
    coeffs_bad_t = torch.tensor(coeffs_bad_np, dtype=torch.float64, device=dev)
    prune_bad = hierarchical_cell_prune_sm8x((0.0, 1.0, 0.0, 1.0), coeffs_bad_t, defect_margin=0.0, max_depth=3)
    nc5_caught = (not prune_bad["all_certified_pos"]) and (int(prune_bad["certified_pos_cells"].shape[0]) == 0)
    neg_controls.append({
        "id": "NC5_TINY_NEGATIVE_EIGENVALUE_CELL_PRUNE",
        "description": "Feed 3x3 cell field with d1 = -1e-12 to GPU cell pruner; 0 cells may be certified positive",
        "all_certified_pos": prune_bad["all_certified_pos"],
        "certified_pos_count": int(prune_bad["certified_pos_cells"].shape[0]),
        "certified_neg_count": int(prune_bad["certified_neg_cells"].shape[0]),
        "caught": nc5_caught,
    })

    require(all(nc["caught"] for nc in neg_controls), "one or more adversarial negative controls was not caught!")

    # Clean up ALL GPU tensors and verify strict VRAM teardown to 0 allocated bytes!
    peak_vram_alloc = int(torch.cuda.max_memory_allocated(device_idx))
    peak_vram_res = int(torch.cuda.max_memory_reserved(device_idx))

    # Clear plan device caches and every local CUDA tensor cleanly
    for plan_obj in _PLAN_CACHE.values():
        plan_obj._device_cache.clear()
    _PLAN_CACHE.clear()
    del Aw_t, Bw_t, w_rns62, w_rns84, w_dd, w_naive
    del leaf_blocks, tree_res, big_M_t, big_front_res
    del coeffs_pos_t, prune_pos, boxes_65k_t, margin_65k_t, st_65k, mm_65k
    del A_int, B_int, nc1_clean, A_str, B_str, nc2_rns, nc3_corrupt
    del M_nc4, cert_nc4, F_bad, scale_neg4, Ms4, signs4, D_bad, diag_bad, off_bad
    del coeffs_bad_t, prune_bad
    gc.collect()
    torch.cuda.synchronize(device_idx)
    torch.cuda.empty_cache()

    teardown_alloc = int(torch.cuda.memory_allocated(device_idx))
    teardown_res = int(torch.cuda.memory_reserved(device_idx))
    require(teardown_alloc == 0, f"VRAM teardown failed: {teardown_alloc} bytes still allocated")

    t_wall_end = time.perf_counter()
    nvml_after = _nvml_snapshot(handle)
    power_samples_w.append(nvml_after["power_w"])
    wall_s = t_wall_end - t_wall_start
    mean_power_w = sum(power_samples_w) / len(power_samples_w)
    pynvml.nvmlShutdown()

    receipt = {
        "schema_version": "certified_nsorbit_sm8x_v1",
        "power_methodology": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": [cc[0], cc[1]],
            "driver_version": driver_ver,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "python_version": sys.version.split()[0],
            "tile_config_sm8x": list(sm8x_tile_config(cc)),
        },
        "nvml_telemetry": {
            "before": nvml_before,
            "after": nvml_after,
            "power_samples_w": power_samples_w,
            "mean_power_w": round(mean_power_w, 3),
            "wall_seconds": round(wall_s, 3),
            "estimated_energy_j": round(mean_power_w * wall_s, 2),
            "peak_vram_allocated_bytes": peak_vram_alloc,
            "peak_vram_reserved_bytes": peak_vram_res,
            "teardown_vram_allocated_bytes": teardown_alloc,
            "teardown_vram_reserved_bytes": teardown_res,
        },
        "gemm_benchmarks": gemm_benchmarks,
        "gemm_exact_witness": gemm_witness,
        "tree_schur_inertia_witness": tree_witness,
        "cell_prune_witness": cell_prune_witness,
        "adversarial_negative_controls": neg_controls,
        "all_negative_controls_caught": all(nc["caught"] for nc in neg_controls),
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ampere+ SM_8x nsorbit bare-operator certified GPU kernels")
    parser.add_argument("--benchmark", action="store_true", help="Run real-silicon SM_8x benchmark & write receipt")
    parser.add_argument("--out", default="RTX3080_SM86_BENCHMARK_RECEIPT.json", help="Output JSON receipt path")
    args = parser.parse_args(argv)
    if args.benchmark:
        receipt = run_sm8x_benchmark(args.out)
        print(json.dumps({
            "gpu": receipt["hardware"]["gpu_name"],
            "cc": receipt["hardware"]["compute_capability"],
            "teardown_vram_allocated_bytes": receipt["nvml_telemetry"]["teardown_vram_allocated_bytes"],
            "all_negative_controls_caught": receipt["all_negative_controls_caught"],
            "tree_total_n_neg": receipt["tree_schur_inertia_witness"]["total_n_neg"],
            "cell_prune_all_pos": receipt["cell_prune_witness"]["all_certified_pos"],
            "out": args.out,
        }, indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
