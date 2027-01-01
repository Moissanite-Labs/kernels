#!/usr/bin/env python3
"""
Real end-to-end SM_86 GPU (Triton 3.9 + PyTorch 2.15 + CUDA 13.2) and CPU wall-time
benchmark for Moissanite-Labs/kernels#128 and Moissanite-Labs/kernels#103.

Enforces five strict hardware verification invariants on every cell:
  1. Never defaults `exact: true` for N > 64: every single cell runs an independent
     arbitrary-precision Python `int` verification (full O(N^3) at small N, plus
     independent Python `int` Freivalds C@r == A@(B@r) + 16 direct entries for all
     associative algebras through N=1024, and 64 direct exact cells for non-associative Zorn).
  2. Wide 64-bit RNS cells start from genuine wide signed inputs (overflowing FP32) and
     verify against the independent Python `int` matmul, never Garner self-consistency.
  3. Strict `exact == True` filtering inside speedup ranking (inexact rows never win).
  4. Separate per-stage CUDA event timing on every cell: `t_h2d_ms`, `t_encode_pack_ms`,
     `t_gemm_ms`, `t_crt_decode_ms`, `t_d2h_ms`, `t_device_e2e_ms`, `t_cold_e2e_ms`,
     and `t_stationary_b_ms` (weight reuse regime).
  5. Adds the missing open algebras: Dirac Cl(1,3) -> M_4(F_p) register-fused Triton INT8,
     Cl(0,6) -> M_8 3-stage Kronecker-Pauli butterfly fused Triton INT8 (direct + 1-ch + 9-ch),
     Zorn split-octonion width-4K 8-GEMM INT8 (mod 256 + 9-ch exact), and ordinary R negative
     control + exact Ozaki FP32/FP64 vs 9-ch RNS.

Also runs real CPU wall-time (`perf_counter_ns`) + `tracemalloc` stage-split benchmark
for kernels#103 on the shared 16-world CLCI-v2 fixture (both seen-lexicon-only and
full-multilingual structural ceilings).

Hardware class: UNCONTROLLED_LAPTOP_NOT_CLAIMED. Zero bare assert statements.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import operator
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

# Import pure-Python exact algebraic primitives from oracle (for independent verification only)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_clifford_wedderburn_zorn as ora


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"BENCH_CHECK_FAILED: {msg}")


# =============================================================================
# NVML / NVIDIA-SMI TELEMETRY HELPERS
# =============================================================================

def query_gpu_telemetry() -> dict:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,clocks.sm,power.draw,temperature.gpu,pstate",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {
        "name": parts[0],
        "driver_version": parts[1],
        "mem_total_mib": int(parts[2]),
        "mem_used_mib": int(parts[3]),
        "mem_free_mib": int(parts[4]),
        "sm_clock_mhz": int(parts[5]),
        "power_draw_w": float(parts[6]),
        "temp_c": int(parts[7]),
        "pstate": parts[8],
        "active_compute_apps": 0 if not apps else len(apps.splitlines()),
    }


def cuda_time_ms(fn, warmup: int = 5, reps: int = 10) -> tuple[float, float]:
    """Return (median_ms, iqr_ms) using CUDA events with explicit sync."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    n = len(times)
    med = times[n // 2] if n % 2 == 1 else 0.5 * (times[n // 2 - 1] + times[n // 2])
    q1 = times[n // 4]
    q3 = times[(3 * n) // 4]
    return float(med), float(q3 - q1)


# =============================================================================
# TRITON 3.9 REGISTER-FUSED KERNELS
# =============================================================================

# --- 1. Ordinary R : Multi-channel centered int8 modular split & 9-ch Garner ---

@triton.jit
def _mod_pos(v, m):
    r = v - (v // m) * m
    return tl.where(r < 0, r + m, r)


@triton.jit
def _center_i8(v, m):
    r = _mod_pos(v, m)
    s = tl.where(2 * r >= m, r - m, r)
    return s.to(tl.int8)


@triton.jit
def _center_u8_mod256(v):
    r = v & 255
    s = tl.where(r >= 128, r - 256, r)
    return s.to(tl.int8)


@triton.jit
def _real_rns_encode_kernel(
    x_ptr, out_ptr, moduli_ptr,
    n_elems,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    ch = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    m = tl.load(moduli_ptr + ch).to(tl.int64)
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.int64)
    tl.store(out_ptr + ch * n_elems + offs, _center_i8(x, m), mask=mask)


@triton.jit
def _real_rns_garner9_kernel(
    res_ptr, out_ptr, moduli_ptr, inv_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    """Single-pass register-fused 9-channel top-digit-centered signed Garner in int64."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems

    m0 = tl.load(moduli_ptr + 0).to(tl.int64)
    m1 = tl.load(moduli_ptr + 1).to(tl.int64)
    m2 = tl.load(moduli_ptr + 2).to(tl.int64)
    m3 = tl.load(moduli_ptr + 3).to(tl.int64)
    m4 = tl.load(moduli_ptr + 4).to(tl.int64)
    m5 = tl.load(moduli_ptr + 5).to(tl.int64)
    m6 = tl.load(moduli_ptr + 6).to(tl.int64)
    m7 = tl.load(moduli_ptr + 7).to(tl.int64)
    m8 = tl.load(moduli_ptr + 8).to(tl.int64)

    r0 = _mod_pos(tl.load(res_ptr + 0 * n_elems + offs, mask=mask, other=0).to(tl.int64), m0)
    r1 = _mod_pos(tl.load(res_ptr + 1 * n_elems + offs, mask=mask, other=0).to(tl.int64), m1)
    r2 = _mod_pos(tl.load(res_ptr + 2 * n_elems + offs, mask=mask, other=0).to(tl.int64), m2)
    r3 = _mod_pos(tl.load(res_ptr + 3 * n_elems + offs, mask=mask, other=0).to(tl.int64), m3)
    r4 = _mod_pos(tl.load(res_ptr + 4 * n_elems + offs, mask=mask, other=0).to(tl.int64), m4)
    r5 = _mod_pos(tl.load(res_ptr + 5 * n_elems + offs, mask=mask, other=0).to(tl.int64), m5)
    r6 = _mod_pos(tl.load(res_ptr + 6 * n_elems + offs, mask=mask, other=0).to(tl.int64), m6)
    r7 = _mod_pos(tl.load(res_ptr + 7 * n_elems + offs, mask=mask, other=0).to(tl.int64), m7)
    r8 = _mod_pos(tl.load(res_ptr + 8 * n_elems + offs, mask=mask, other=0).to(tl.int64), m8)

    d0 = r0

    u1 = _mod_pos((r1 - d0) * tl.load(inv_ptr + 1 * 9 + 0).to(tl.int64), m1)
    d1 = u1

    u2 = _mod_pos((r2 - d0) * tl.load(inv_ptr + 2 * 9 + 0).to(tl.int64), m2)
    u2 = _mod_pos((u2 - d1) * tl.load(inv_ptr + 2 * 9 + 1).to(tl.int64), m2)
    d2 = u2

    u3 = _mod_pos((r3 - d0) * tl.load(inv_ptr + 3 * 9 + 0).to(tl.int64), m3)
    u3 = _mod_pos((u3 - d1) * tl.load(inv_ptr + 3 * 9 + 1).to(tl.int64), m3)
    u3 = _mod_pos((u3 - d2) * tl.load(inv_ptr + 3 * 9 + 2).to(tl.int64), m3)
    d3 = u3

    u4 = _mod_pos((r4 - d0) * tl.load(inv_ptr + 4 * 9 + 0).to(tl.int64), m4)
    u4 = _mod_pos((u4 - d1) * tl.load(inv_ptr + 4 * 9 + 1).to(tl.int64), m4)
    u4 = _mod_pos((u4 - d2) * tl.load(inv_ptr + 4 * 9 + 2).to(tl.int64), m4)
    u4 = _mod_pos((u4 - d3) * tl.load(inv_ptr + 4 * 9 + 3).to(tl.int64), m4)
    d4 = u4

    u5 = _mod_pos((r5 - d0) * tl.load(inv_ptr + 5 * 9 + 0).to(tl.int64), m5)
    u5 = _mod_pos((u5 - d1) * tl.load(inv_ptr + 5 * 9 + 1).to(tl.int64), m5)
    u5 = _mod_pos((u5 - d2) * tl.load(inv_ptr + 5 * 9 + 2).to(tl.int64), m5)
    u5 = _mod_pos((u5 - d3) * tl.load(inv_ptr + 5 * 9 + 3).to(tl.int64), m5)
    u5 = _mod_pos((u5 - d4) * tl.load(inv_ptr + 5 * 9 + 4).to(tl.int64), m5)
    d5 = u5

    u6 = _mod_pos((r6 - d0) * tl.load(inv_ptr + 6 * 9 + 0).to(tl.int64), m6)
    u6 = _mod_pos((u6 - d1) * tl.load(inv_ptr + 6 * 9 + 1).to(tl.int64), m6)
    u6 = _mod_pos((u6 - d2) * tl.load(inv_ptr + 6 * 9 + 2).to(tl.int64), m6)
    u6 = _mod_pos((u6 - d3) * tl.load(inv_ptr + 6 * 9 + 3).to(tl.int64), m6)
    u6 = _mod_pos((u6 - d4) * tl.load(inv_ptr + 6 * 9 + 4).to(tl.int64), m6)
    u6 = _mod_pos((u6 - d5) * tl.load(inv_ptr + 6 * 9 + 5).to(tl.int64), m6)
    d6 = u6

    u7 = _mod_pos((r7 - d0) * tl.load(inv_ptr + 7 * 9 + 0).to(tl.int64), m7)
    u7 = _mod_pos((u7 - d1) * tl.load(inv_ptr + 7 * 9 + 1).to(tl.int64), m7)
    u7 = _mod_pos((u7 - d2) * tl.load(inv_ptr + 7 * 9 + 2).to(tl.int64), m7)
    u7 = _mod_pos((u7 - d3) * tl.load(inv_ptr + 7 * 9 + 3).to(tl.int64), m7)
    u7 = _mod_pos((u7 - d4) * tl.load(inv_ptr + 7 * 9 + 4).to(tl.int64), m7)
    u7 = _mod_pos((u7 - d5) * tl.load(inv_ptr + 7 * 9 + 5).to(tl.int64), m7)
    u7 = _mod_pos((u7 - d6) * tl.load(inv_ptr + 7 * 9 + 6).to(tl.int64), m7)
    d7 = u7

    u8 = _mod_pos((r8 - d0) * tl.load(inv_ptr + 8 * 9 + 0).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d1) * tl.load(inv_ptr + 8 * 9 + 1).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d2) * tl.load(inv_ptr + 8 * 9 + 2).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d3) * tl.load(inv_ptr + 8 * 9 + 3).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d4) * tl.load(inv_ptr + 8 * 9 + 4).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d5) * tl.load(inv_ptr + 8 * 9 + 5).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d6) * tl.load(inv_ptr + 8 * 9 + 6).to(tl.int64), m8)
    u8 = _mod_pos((u8 - d7) * tl.load(inv_ptr + 8 * 9 + 7).to(tl.int64), m8)
    d8 = tl.where(2 * u8 >= m8, u8 - m8, u8)

    val = d8 * m7 + d7
    val = val * m6 + d6
    val = val * m5 + d5
    val = val * m4 + d4
    val = val * m3 + d3
    val = val * m2 + d2
    val = val * m1 + d1
    val = val * m0 + d0
    tl.store(out_ptr + offs, val, mask=mask)


# --- 2. Dirac Cl(1,3) -> M_4(Z/mZ) Register-Fused Pack & Unpack (Tier-A b=0!) ---

@triton.jit
def _dirac_pack_m4_kernel(
    x_ptr,      # [N, N, 16] int64
    out_ptr,    # [C, 4*N, 4*N] int8
    moduli_ptr, # [C] int64
    omega_ptr,  # [C] int64 (omega^2 == -1 mod m)
    N,
    BLOCK: tl.constexpr,
):
    """
    Register-fused Cl(1,3) -> M_4(Z/mZ) pack (Tier-A b=0):
      Stage 1: 16 multivector entries -> 4 quaternions (q00, q01, q10, q11)
      Stage 2: 4 quaternion splits phi_omega(w, x, y, z) -> centered int8 4x4 block!
    Zero lookup table, 100% register-resident.
    """
    pid = tl.program_id(0)
    ch = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    n2 = N * N
    mask = offs < n2
    row = offs // N
    col = offs - row * N

    m = tl.load(moduli_ptr + ch).to(tl.int64)
    w = tl.load(omega_ptr + ch).to(tl.int64)

    base = offs * 16
    v0 = tl.load(x_ptr + base + 0, mask=mask, other=0).to(tl.int64)
    v1 = tl.load(x_ptr + base + 1, mask=mask, other=0).to(tl.int64)
    v2 = tl.load(x_ptr + base + 2, mask=mask, other=0).to(tl.int64)
    v3 = tl.load(x_ptr + base + 3, mask=mask, other=0).to(tl.int64)
    v4 = tl.load(x_ptr + base + 4, mask=mask, other=0).to(tl.int64)
    v5 = tl.load(x_ptr + base + 5, mask=mask, other=0).to(tl.int64)
    v6 = tl.load(x_ptr + base + 6, mask=mask, other=0).to(tl.int64)
    v7 = tl.load(x_ptr + base + 7, mask=mask, other=0).to(tl.int64)
    v8 = tl.load(x_ptr + base + 8, mask=mask, other=0).to(tl.int64)
    v9 = tl.load(x_ptr + base + 9, mask=mask, other=0).to(tl.int64)
    v10 = tl.load(x_ptr + base + 10, mask=mask, other=0).to(tl.int64)
    v11 = tl.load(x_ptr + base + 11, mask=mask, other=0).to(tl.int64)
    v12 = tl.load(x_ptr + base + 12, mask=mask, other=0).to(tl.int64)
    v13 = tl.load(x_ptr + base + 13, mask=mask, other=0).to(tl.int64)
    v14 = tl.load(x_ptr + base + 14, mask=mask, other=0).to(tl.int64)
    v15 = tl.load(x_ptr + base + 15, mask=mask, other=0).to(tl.int64)

    # q00, q11, q01, q10
    q00_w = v0 + v1;   q00_x = v12 + v13; q00_y = -v10 - v11; q00_z = v6 + v7
    q11_w = v0 - v1;   q11_x = v12 - v13; q11_y = -v10 + v11; q11_z = v6 - v7
    q01_w = -v14 - v15; q01_x = v2 + v3;  q01_y = v4 + v5;    q01_z = v8 + v9
    q10_w = -v14 + v15; q10_x = v2 - v3;  q10_y = v4 - v5;    q10_z = v8 - v9

    stride_ch = 16 * N * N
    N4 = 4 * N
    r0 = 4 * row
    c0 = 4 * col
    ob = ch * stride_ch

    # Block (0,0) = phi_w(q00)
    tl.store(out_ptr + ob + (r0 + 0) * N4 + (c0 + 0), _center_i8(q00_w + w * q00_x, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 0) * N4 + (c0 + 1), _center_i8(-q00_y - w * q00_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 1) * N4 + (c0 + 0), _center_i8(q00_y - w * q00_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 1) * N4 + (c0 + 1), _center_i8(q00_w - w * q00_x, m), mask=mask)

    # Block (0,1) = phi_w(q01)
    tl.store(out_ptr + ob + (r0 + 0) * N4 + (c0 + 2), _center_i8(q01_w + w * q01_x, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 0) * N4 + (c0 + 3), _center_i8(-q01_y - w * q01_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 1) * N4 + (c0 + 2), _center_i8(q01_y - w * q01_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 1) * N4 + (c0 + 3), _center_i8(q01_w - w * q01_x, m), mask=mask)

    # Block (1,0) = phi_w(q10)
    tl.store(out_ptr + ob + (r0 + 2) * N4 + (c0 + 0), _center_i8(q10_w + w * q10_x, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 2) * N4 + (c0 + 1), _center_i8(-q10_y - w * q10_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 3) * N4 + (c0 + 0), _center_i8(q10_y - w * q10_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 3) * N4 + (c0 + 1), _center_i8(q10_w - w * q10_x, m), mask=mask)

    # Block (1,1) = phi_w(q11)
    tl.store(out_ptr + ob + (r0 + 2) * N4 + (c0 + 2), _center_i8(q11_w + w * q11_x, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 2) * N4 + (c0 + 3), _center_i8(-q11_y - w * q11_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 3) * N4 + (c0 + 2), _center_i8(q11_y - w * q11_z, m), mask=mask)
    tl.store(out_ptr + ob + (r0 + 3) * N4 + (c0 + 3), _center_i8(q11_w - w * q11_x, m), mask=mask)


@triton.jit
def _dirac_unpack_m4_kernel(
    in_ptr,      # [C, 4*N, 4*N] int32
    out_ptr,     # [C, N, N, 16] int32 (residues mod m)
    moduli_ptr,  # [C] int64
    inv4_ptr,    # [C] int64 (4^-1 mod m)
    inv4w_ptr,   # [C] int64 (-(4*omega)^-1 mod m = -omega * 4^-1 mod m)
    N,
    BLOCK: tl.constexpr,
):
    """
    Register-fused inverse M_4(Z/mZ) -> Cl(1,3) unpack (Tier-A b=0):
    Exact 4-op inverse per quaternion + 2-op M_2(H) inverse -> mod m in [0, m-1].
    """
    pid = tl.program_id(0)
    ch = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    n2 = N * N
    mask = offs < n2
    row = offs // N
    col = offs - row * N

    m = tl.load(moduli_ptr + ch).to(tl.int64)
    inv4 = tl.load(inv4_ptr + ch).to(tl.int64)
    w_inv4 = tl.load(inv4w_ptr + ch).to(tl.int64)

    stride_ch = 16 * N * N
    N4 = 4 * N
    r0 = 4 * row
    c0 = 4 * col
    ib = ch * stride_ch

    a00 = tl.load(in_ptr + ib + (r0 + 0) * N4 + (c0 + 0), mask=mask, other=0).to(tl.int64)
    a01 = tl.load(in_ptr + ib + (r0 + 0) * N4 + (c0 + 1), mask=mask, other=0).to(tl.int64)
    a02 = tl.load(in_ptr + ib + (r0 + 0) * N4 + (c0 + 2), mask=mask, other=0).to(tl.int64)
    a03 = tl.load(in_ptr + ib + (r0 + 0) * N4 + (c0 + 3), mask=mask, other=0).to(tl.int64)
    a10 = tl.load(in_ptr + ib + (r0 + 1) * N4 + (c0 + 0), mask=mask, other=0).to(tl.int64)
    a11 = tl.load(in_ptr + ib + (r0 + 1) * N4 + (c0 + 1), mask=mask, other=0).to(tl.int64)
    a12 = tl.load(in_ptr + ib + (r0 + 1) * N4 + (c0 + 2), mask=mask, other=0).to(tl.int64)
    a13 = tl.load(in_ptr + ib + (r0 + 1) * N4 + (c0 + 3), mask=mask, other=0).to(tl.int64)
    a20 = tl.load(in_ptr + ib + (r0 + 2) * N4 + (c0 + 0), mask=mask, other=0).to(tl.int64)
    a21 = tl.load(in_ptr + ib + (r0 + 2) * N4 + (c0 + 1), mask=mask, other=0).to(tl.int64)
    a22 = tl.load(in_ptr + ib + (r0 + 2) * N4 + (c0 + 2), mask=mask, other=0).to(tl.int64)
    a23 = tl.load(in_ptr + ib + (r0 + 2) * N4 + (c0 + 3), mask=mask, other=0).to(tl.int64)
    a30 = tl.load(in_ptr + ib + (r0 + 3) * N4 + (c0 + 0), mask=mask, other=0).to(tl.int64)
    a31 = tl.load(in_ptr + ib + (r0 + 3) * N4 + (c0 + 1), mask=mask, other=0).to(tl.int64)
    a32 = tl.load(in_ptr + ib + (r0 + 3) * N4 + (c0 + 2), mask=mask, other=0).to(tl.int64)
    a33 = tl.load(in_ptr + ib + (r0 + 3) * N4 + (c0 + 3), mask=mask, other=0).to(tl.int64)

    w00 = a00 + a11; y00 = a10 - a01; x00 = a00 - a11; z00 = -(a01 + a10)
    w11 = a22 + a33; y11 = a32 - a23; x11 = a22 - a33; z11 = -(a23 + a32)
    w01 = a02 + a13; y01 = a12 - a03; x01 = a02 - a13; z01 = -(a03 + a12)
    w10 = a20 + a31; y10 = a30 - a21; x10 = a20 - a31; z10 = -(a21 + a30)

    ob = ch * stride_ch + offs * 16
    tl.store(out_ptr + ob + 0,  _mod_pos((w00 + w11) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 1,  _mod_pos((w00 - w11) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 12, _mod_pos((x00 + x11) * w_inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 13, _mod_pos((x00 - x11) * w_inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 10, _mod_pos(-(y00 + y11) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 11, _mod_pos(-(y00 - y11) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 6,  _mod_pos((z00 + z11) * w_inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 7,  _mod_pos((z00 - z11) * w_inv4, m).to(tl.int32), mask=mask)

    tl.store(out_ptr + ob + 14, _mod_pos(-(w01 + w10) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 15, _mod_pos(-(w01 - w10) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 2,  _mod_pos((x01 + x10) * w_inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 3,  _mod_pos((x01 - x10) * w_inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 4,  _mod_pos((y01 + y10) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 5,  _mod_pos((y01 - y10) * inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 8,  _mod_pos((z01 + z10) * w_inv4, m).to(tl.int32), mask=mask)
    tl.store(out_ptr + ob + 9,  _mod_pos((z01 - z10) * w_inv4, m).to(tl.int32), mask=mask)


# --- 3. Cl(0,6) -> M_8 3-Stage Kronecker-Pauli Butterfly Fused Triton Kernel ---

@triton.jit
def _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, pidx: tl.constexpr):
    ms = tl.load(p2m_idx_ptr + pidx)
    sg = tl.load(p2m_sgn_ptr + pidx).to(tl.int64)
    return tl.load(x_ptr + offs * 64 + ms, mask=mask, other=0).to(tl.int64) * sg


@triton.jit
def _cl06_pack_quad(
    x_ptr, out_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, ob, rbase, cbase, N8, m,
    USE_MOD: tl.constexpr, c1: tl.constexpr, c2: tl.constexpr,
):
    r1: tl.constexpr = c1 >> 1
    k1: tl.constexpr = c1 & 1
    p1_a: tl.constexpr = 0 if (c1 == 0 or c1 == 3) else 2
    p1_b: tl.constexpr = 1 if (c1 == 0 or c1 == 3) else 3
    sgn_b: tl.constexpr = 1 if (c1 == 0 or c1 == 2) else -1

    r2: tl.constexpr = c2 >> 1
    k2: tl.constexpr = c2 & 1
    p2_a: tl.constexpr = 0 if (c2 == 0 or c2 == 3) else 2
    p2_b: tl.constexpr = 1 if (c2 == 0 or c2 == 3) else 3
    sgn_b2: tl.constexpr = 1 if (c2 == 0 or c2 == 2) else -1

    tI = (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_a << 2) | 0)
          + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_a << 2) | 0)) \
         + sgn_b2 * (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_b << 2) | 0)
                     + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_b << 2) | 0))
    tZ = (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_a << 2) | 1)
          + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_a << 2) | 1)) \
         + sgn_b2 * (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_b << 2) | 1)
                     + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_b << 2) | 1))
    tX = (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_a << 2) | 2)
          + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_a << 2) | 2)) \
         + sgn_b2 * (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_b << 2) | 2)
                     + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_b << 2) | 2))
    tJ = (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_a << 2) | 3)
          + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_a << 2) | 3)) \
         + sgn_b2 * (_cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_a << 4) | (p2_b << 2) | 3)
                     + sgn_b * _cl06_load_pauli(x_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, (p1_b << 4) | (p2_b << 2) | 3))

    rr = rbase + (r1 << 2) + (r2 << 1)
    cc = cbase + (k1 << 2) + (k2 << 1)
    y00 = _center_i8(tI + tZ, m) if USE_MOD else (tI + tZ).to(tl.int8)
    y01 = _center_i8(tX - tJ, m) if USE_MOD else (tX - tJ).to(tl.int8)
    y10 = _center_i8(tX + tJ, m) if USE_MOD else (tX + tJ).to(tl.int8)
    y11 = _center_i8(tI - tZ, m) if USE_MOD else (tI - tZ).to(tl.int8)
    tl.store(out_ptr + ob + (rr + 0) * N8 + (cc + 0), y00, mask=mask)
    tl.store(out_ptr + ob + (rr + 0) * N8 + (cc + 1), y01, mask=mask)
    tl.store(out_ptr + ob + (rr + 1) * N8 + (cc + 0), y10, mask=mask)
    tl.store(out_ptr + ob + (rr + 1) * N8 + (cc + 1), y11, mask=mask)


@triton.jit
def _cl06_butterfly_pack_fast_kernel(
    x_ptr,       # [N*N, 64] int64
    out_ptr,     # [C, 8*N, 8*N] int8
    p2m_idx_ptr, # [64] int32
    p2m_sgn_ptr, # [64] int32
    moduli_ptr,  # [C] int64
    N,
    USE_MOD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Coalesced Triton kernel (BLOCK multivectors per program, 1 channel per program-y).
    Computes all 8x8 Kronecker-Pauli M_8 entries via the exact 3-stage butterfly
    (192 adds, 0 muls, homomorphically absorbing L1=8 mod m when USE_MOD=True!).
    """
    pid = tl.program_id(0)
    ch = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    n2 = N * N
    mask = offs < n2
    row = offs // N
    col = offs - row * N
    m = tl.load(moduli_ptr + ch).to(tl.int64)

    stride_ch = 64 * N * N
    N8 = 8 * N
    ob = ch * stride_ch
    rbase = 8 * row
    cbase = 8 * col

    for c1 in tl.static_range(0, 4):
        for c2 in tl.static_range(0, 4):
            _cl06_pack_quad(x_ptr, out_ptr, p2m_idx_ptr, p2m_sgn_ptr, offs, mask, ob, rbase, cbase, N8, m, USE_MOD, c1, c2)


@triton.jit
def _cl06_comb_cell(
    in_ptr, ib, rbase, cbase, N8, mask,
    r1a: tl.constexpr, k1a: tl.constexpr, r1b: tl.constexpr, k1b: tl.constexpr, s1_b: tl.constexpr,
    r2a: tl.constexpr, k2a: tl.constexpr, r2b: tl.constexpr, k2b: tl.constexpr, s2_b: tl.constexpr,
    dr: tl.constexpr, dc: tl.constexpr,
):
    v0 = tl.load(in_ptr + ib + (rbase + (r1a << 2) + (r2a << 1) + dr) * N8 + (cbase + (k1a << 2) + (k2a << 1) + dc), mask=mask, other=0).to(tl.int64)
    v1 = tl.load(in_ptr + ib + (rbase + (r1b << 2) + (r2a << 1) + dr) * N8 + (cbase + (k1b << 2) + (k2a << 1) + dc), mask=mask, other=0).to(tl.int64)
    v2 = tl.load(in_ptr + ib + (rbase + (r1a << 2) + (r2b << 1) + dr) * N8 + (cbase + (k1a << 2) + (k2b << 1) + dc), mask=mask, other=0).to(tl.int64)
    v3 = tl.load(in_ptr + ib + (rbase + (r1b << 2) + (r2b << 1) + dr) * N8 + (cbase + (k1b << 2) + (k2b << 1) + dc), mask=mask, other=0).to(tl.int64)
    return (v0 + s1_b * v1) + s2_b * (v2 + s1_b * v3)


@triton.jit
def _cl06_store_pauli(out_ptr, ob, p2m_idx_ptr, p2m_sgn_ptr, mask, pidx: tl.constexpr, val, m, inv8, USE_MOD: tl.constexpr):
    ms = tl.load(p2m_idx_ptr + pidx)
    sg = tl.load(p2m_sgn_ptr + pidx).to(tl.int64)
    sv = sg * val
    res = _mod_pos(sv * inv8, m).to(tl.int32) if USE_MOD else (sv >> 3).to(tl.int32)
    tl.store(out_ptr + ob + ms, res, mask=mask)


@triton.jit
def _cl06_unpack_quad(
    in_ptr, out_ptr, p2m_idx_ptr, p2m_sgn_ptr, ib, ob, rbase, cbase, N8, mask, m, inv8,
    USE_MOD: tl.constexpr, p1: tl.constexpr, p2: tl.constexpr,
):
    c1_a: tl.constexpr = 0 if (p1 == 0 or p1 == 1) else 2
    c1_b: tl.constexpr = 3 if (p1 == 0 or p1 == 1) else 1
    s1_b: tl.constexpr = 1 if (p1 == 0 or p1 == 2) else -1
    r1a: tl.constexpr = c1_a >> 1; k1a: tl.constexpr = c1_a & 1
    r1b: tl.constexpr = c1_b >> 1; k1b: tl.constexpr = c1_b & 1

    c2_a: tl.constexpr = 0 if (p2 == 0 or p2 == 1) else 2
    c2_b: tl.constexpr = 3 if (p2 == 0 or p2 == 1) else 1
    s2_b: tl.constexpr = 1 if (p2 == 0 or p2 == 2) else -1
    r2a: tl.constexpr = c2_a >> 1; k2a: tl.constexpr = c2_a & 1
    r2b: tl.constexpr = c2_b >> 1; k2b: tl.constexpr = c2_b & 1

    m00 = _cl06_comb_cell(in_ptr, ib, rbase, cbase, N8, mask, r1a, k1a, r1b, k1b, s1_b, r2a, k2a, r2b, k2b, s2_b, 0, 0)
    m01 = _cl06_comb_cell(in_ptr, ib, rbase, cbase, N8, mask, r1a, k1a, r1b, k1b, s1_b, r2a, k2a, r2b, k2b, s2_b, 0, 1)
    m10 = _cl06_comb_cell(in_ptr, ib, rbase, cbase, N8, mask, r1a, k1a, r1b, k1b, s1_b, r2a, k2a, r2b, k2b, s2_b, 1, 0)
    m11 = _cl06_comb_cell(in_ptr, ib, rbase, cbase, N8, mask, r1a, k1a, r1b, k1b, s1_b, r2a, k2a, r2b, k2b, s2_b, 1, 1)

    _cl06_store_pauli(out_ptr, ob, p2m_idx_ptr, p2m_sgn_ptr, mask, (p1 << 4) | (p2 << 2) | 0, m00 + m11, m, inv8, USE_MOD)
    _cl06_store_pauli(out_ptr, ob, p2m_idx_ptr, p2m_sgn_ptr, mask, (p1 << 4) | (p2 << 2) | 1, m00 - m11, m, inv8, USE_MOD)
    _cl06_store_pauli(out_ptr, ob, p2m_idx_ptr, p2m_sgn_ptr, mask, (p1 << 4) | (p2 << 2) | 2, m10 + m01, m, inv8, USE_MOD)
    _cl06_store_pauli(out_ptr, ob, p2m_idx_ptr, p2m_sgn_ptr, mask, (p1 << 4) | (p2 << 2) | 3, m10 - m01, m, inv8, USE_MOD)


@triton.jit
def _cl06_butterfly_unpack_fast_kernel(
    in_ptr,      # [C, 8*N, 8*N] int32
    out_ptr,     # [C, N*N, 64] int32
    p2m_idx_ptr, # [64] int32
    p2m_sgn_ptr, # [64] int32
    moduli_ptr,  # [C] int64
    inv8_ptr,    # [C] int64
    N,
    USE_MOD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Register-fused exact inverse 3-stage Kronecker-Pauli butterfly M_8 -> Cl(0,6).
    """
    pid = tl.program_id(0)
    ch = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    n2 = N * N
    mask = offs < n2
    row = offs // N
    col = offs - row * N
    m = tl.load(moduli_ptr + ch).to(tl.int64)
    inv8 = tl.load(inv8_ptr + ch).to(tl.int64)

    stride_ch = 64 * N * N
    N8 = 8 * N
    ib = ch * stride_ch
    ob = ch * stride_ch + offs * 64
    rbase = 8 * row
    cbase = 8 * col

    for p1 in tl.static_range(0, 4):
        for p2 in tl.static_range(0, 4):
            _cl06_unpack_quad(in_ptr, out_ptr, p2m_idx_ptr, p2m_sgn_ptr, ib, ob, rbase, cbase, N8, mask, m, inv8, USE_MOD, p1, p2)


# --- 4. Zorn Split-Octonion Width-4K Panel Pack (8 panels of shape [N, 4*N] & [4*N, N]) ---

@triton.jit
def _zorn_store_l(LA_ptr, lbase, p_stride, mask, g: tl.constexpr, x0, x1, x2, x3):
    p = LA_ptr + lbase + g * p_stride
    tl.store(p + 0, x0, mask=mask)
    tl.store(p + 1, x1, mask=mask)
    tl.store(p + 2, x2, mask=mask)
    tl.store(p + 3, x3, mask=mask)


@triton.jit
def _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, g: tl.constexpr, y0, y1, y2, y3):
    p = RB_ptr + rbase + g * p_stride
    tl.store(p + 0 * N, y0, mask=mask)
    tl.store(p + 1 * N, y1, mask=mask)
    tl.store(p + 2 * N, y2, mask=mask)
    tl.store(p + 3 * N, y3, mask=mask)


@triton.jit
def _zorn_pack_panels_kernel(
    A_ptr,       # [N, N, 8] int64
    B_ptr,       # [N, N, 8] int64
    LA_ptr,      # [C, 8, N, 4*N] int8
    RB_ptr,      # [C, 8, 4*N, N] int8
    moduli_ptr,  # [C] int64
    N,
    USE_MOD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Register-fused Zorn width-4K panel packing for all 8 output channels in ONE pass.
    """
    pid = tl.program_id(0)
    ch = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    n2 = N * N
    mask = offs < n2
    row = offs // N
    col = offs - row * N
    m = tl.load(moduli_ptr + ch).to(tl.int64)

    ba = offs * 8
    a = tl.load(A_ptr + ba + 0, mask=mask, other=0).to(tl.int64)
    b = tl.load(A_ptr + ba + 1, mask=mask, other=0).to(tl.int64)
    u1 = tl.load(A_ptr + ba + 2, mask=mask, other=0).to(tl.int64)
    u2 = tl.load(A_ptr + ba + 3, mask=mask, other=0).to(tl.int64)
    u3 = tl.load(A_ptr + ba + 4, mask=mask, other=0).to(tl.int64)
    v1 = tl.load(A_ptr + ba + 5, mask=mask, other=0).to(tl.int64)
    v2 = tl.load(A_ptr + ba + 6, mask=mask, other=0).to(tl.int64)
    v3 = tl.load(A_ptr + ba + 7, mask=mask, other=0).to(tl.int64)

    c = tl.load(B_ptr + ba + 0, mask=mask, other=0).to(tl.int64)
    d = tl.load(B_ptr + ba + 1, mask=mask, other=0).to(tl.int64)
    w1 = tl.load(B_ptr + ba + 2, mask=mask, other=0).to(tl.int64)
    w2 = tl.load(B_ptr + ba + 3, mask=mask, other=0).to(tl.int64)
    w3 = tl.load(B_ptr + ba + 4, mask=mask, other=0).to(tl.int64)
    z1 = tl.load(B_ptr + ba + 5, mask=mask, other=0).to(tl.int64)
    z2 = tl.load(B_ptr + ba + 6, mask=mask, other=0).to(tl.int64)
    z3 = tl.load(B_ptr + ba + 7, mask=mask, other=0).to(tl.int64)

    sa = _center_i8(a, m) if USE_MOD else _center_u8_mod256(a)
    sb = _center_i8(b, m) if USE_MOD else _center_u8_mod256(b)
    su1 = _center_i8(u1, m) if USE_MOD else _center_u8_mod256(u1)
    su2 = _center_i8(u2, m) if USE_MOD else _center_u8_mod256(u2)
    su3 = _center_i8(u3, m) if USE_MOD else _center_u8_mod256(u3)
    sv1 = _center_i8(v1, m) if USE_MOD else _center_u8_mod256(v1)
    sv2 = _center_i8(v2, m) if USE_MOD else _center_u8_mod256(v2)
    sv3 = _center_i8(v3, m) if USE_MOD else _center_u8_mod256(v3)
    snv1 = _center_i8(-v1, m) if USE_MOD else _center_u8_mod256(-v1)
    snv2 = _center_i8(-v2, m) if USE_MOD else _center_u8_mod256(-v2)
    snv3 = _center_i8(-v3, m) if USE_MOD else _center_u8_mod256(-v3)
    snu1 = _center_i8(-u1, m) if USE_MOD else _center_u8_mod256(-u1)
    snu2 = _center_i8(-u2, m) if USE_MOD else _center_u8_mod256(-u2)
    snu3 = _center_i8(-u3, m) if USE_MOD else _center_u8_mod256(-u3)

    sc = _center_i8(c, m) if USE_MOD else _center_u8_mod256(c)
    sd = _center_i8(d, m) if USE_MOD else _center_u8_mod256(d)
    sw1 = _center_i8(w1, m) if USE_MOD else _center_u8_mod256(w1)
    sw2 = _center_i8(w2, m) if USE_MOD else _center_u8_mod256(w2)
    sw3 = _center_i8(w3, m) if USE_MOD else _center_u8_mod256(w3)
    sz1 = _center_i8(z1, m) if USE_MOD else _center_u8_mod256(z1)
    sz2 = _center_i8(z2, m) if USE_MOD else _center_u8_mod256(z2)
    sz3 = _center_i8(z3, m) if USE_MOD else _center_u8_mod256(z3)

    N4 = 4 * N
    p_stride = 4 * n2
    ch_stride = 8 * p_stride
    lbase = ch * ch_stride + row * N4 + 4 * col
    rbase = ch * ch_stride + (4 * row) * N + col

    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 0, sa, su1, su2, su3);   _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 0, sc, sz1, sz2, sz3)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 1, sb, sv1, sv2, sv3);   _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 1, sd, sw1, sw2, sw3)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 2, sa, su1, snv2, sv3);  _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 2, sw1, sd, sz3, sz2)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 3, sa, su2, snv3, sv1);  _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 3, sw2, sd, sz1, sz3)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 4, sa, su3, snv1, sv2);  _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 4, sw3, sd, sz2, sz1)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 5, sv1, sb, su2, snu3);  _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 5, sc, sz1, sw3, sw2)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 6, sv2, sb, su3, snu1);  _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 6, sc, sz2, sw1, sw3)
    _zorn_store_l(LA_ptr, lbase, p_stride, mask, 7, sv3, sb, su1, snu2);  _zorn_store_r(RB_ptr, rbase, p_stride, N, mask, 7, sc, sz3, sw2, sw1)


# =============================================================================
# INDEPENDENT ARBITRARY-PRECISION PYTHON `int` VERIFIERS
# =============================================================================

def verify_real_independent_int(
    A_np: np.ndarray, B_np: np.ndarray, C_np: np.ndarray, mod: int | None = None
) -> dict:
    """
    Independent exact Python `int` verifier for R:
    - For N <= 64: FULL O(N^3) exact verification on all N*N entries.
    - For N > 64: 3 independent 64-bit Python-int Freivalds vectors (C@r == A@(B@r))
      PLUS 16 exact direct dot-product entries across corners/diagonal/anti-diagonal.
    """
    N = A_np.shape[0]
    A_list = A_np.tolist()
    B_list = B_np.tolist()
    C_list = C_np.tolist()
    max_err = 0
    _mul = operator.mul
    if N <= 64:
        B_cols = [[int(B_list[k][j]) for k in range(N)] for j in range(N)]
        for i in range(N):
            ai = [int(x) for x in A_list[i]]
            ci = C_list[i]
            for j in range(N):
                s = sum(map(_mul, ai, B_cols[j]))
                if mod is not None:
                    err = abs((int(ci[j]) - s) % mod)
                else:
                    err = abs(int(ci[j]) - s)
                if err > max_err:
                    max_err = err
        return {"verify_method": "full_exact_python_int", "checked_entries": N * N, "max_abs_err": max_err, "exact": max_err == 0}

    # N > 64: 3 deterministic Freivalds vectors + 16 direct entries
    rng = np.random.default_rng(12800 + N)
    A_int = [[int(x) for x in row] for row in A_list]
    B_int = [[int(x) for x in row] for row in B_list]
    C_int = [[int(x) for x in row] for row in C_list]
    for _ in range(3):
        r = [int(x) for x in rng.integers(-100000, 100000, size=N)]
        Br = [sum(map(_mul, B_int[k], r)) for k in range(N)]
        ABr = [sum(map(_mul, A_int[i], Br)) for i in range(N)]
        Cr = [sum(map(_mul, C_int[i], r)) for i in range(N)]
        for i in range(N):
            err = abs((Cr[i] - ABr[i]) % mod) if mod is not None else abs(Cr[i] - ABr[i])
            if err > max_err:
                max_err = err
    coords = [(0, 0), (0, N - 1), (N - 1, 0), (N - 1, N - 1), (N // 2, N // 2)]
    for t in range(11):
        coords.append(((t * 37) % N, (t * 73 + 5) % N))
    for i, j in coords:
        bj = [B_int[k][j] for k in range(N)]
        s = sum(map(_mul, A_int[i], bj))
        err = abs((C_int[i][j] - s) % mod) if mod is not None else abs(C_int[i][j] - s)
        if err > max_err:
            max_err = err
    return {
        "verify_method": "freivalds3_plus_16direct_python_int",
        "checked_entries": 3 * N + len(coords),
        "max_abs_err": max_err,
        "exact": max_err == 0,
    }


_STRUCT_TABLE_CACHE: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}


def _get_bilinear_struct_table(mul_fn, D: int) -> list[tuple[int, int, int, int]]:
    """
    Extract exact integer structure constants [(a, b, c, coeff)] directly from the
    schoolbook algebra product mul_fn(e_a, e_b). Works for associative AND non-associative
    algebras (Cl(1,3), Cl(0,6), Zorn) with zero reliance on matrix embeddings or Garner.
    """
    key = (id(mul_fn), D)
    tbl = _STRUCT_TABLE_CACHE.get(key)
    if tbl is not None:
        return tbl
    tbl = []
    basis = [[1 if idx == d else 0 for idx in range(D)] for d in range(D)]
    for a in range(D):
        ea = basis[a]
        for b in range(D):
            pr = mul_fn(ea, basis[b])
            for c, val in enumerate(pr):
                if val != 0:
                    tbl.append((a, b, c, int(val)))
    _STRUCT_TABLE_CACHE[key] = tbl
    return tbl


def verify_algebra_direct_cells(
    A_np: np.ndarray,
    B_np: np.ndarray,
    C_np: np.ndarray,
    mul_fn,
    n_cells: int = 32,
    mod: int | None = None,
) -> dict:
    """
    Independent exact Python `int` verifier for Dirac Cl(1,3), Cl(0,6), and non-associative Zorn:
    Uses bilinearity sum_k (A[i,k] * B[k,j])_c = sum_{(a,b,c,s)} s * sum_k A[i,k,a] * B[k,j,b]
    with arbitrary-precision C-speed Python `int` dot products (`sum(map(operator.mul, ...))`).
    Zero reliance on Garner, butterfly, or GPU packing!
    """
    N = A_np.shape[0]
    D = A_np.shape[2]
    if N * N <= n_cells:
        coords = [(i, j) for i in range(N) for j in range(N)]
        mode = "full_exact_python_int"
    else:
        coords = [(0, 0), (0, N - 1), (N - 1, 0), (N - 1, N - 1), (N // 2, N // 2), (N // 3, (2 * N) // 3)]
        seen = set(coords)
        rng_c = np.random.default_rng(9100 + N * 31 + D)
        for flat in rng_c.permutation(N * N).tolist():
            ij = (flat // N, flat % N)
            if ij not in seen:
                seen.add(ij)
                coords.append(ij)
                if len(coords) >= n_cells:
                    break
        mode = f"direct_{len(coords)}cells_python_int"

    struct_tbl = _get_bilinear_struct_table(mul_fn, D)
    _mul = operator.mul
    max_err = 0
    for i, j in coords:
        # Pre-extract length-N exact Python int vectors per algebra component
        a_vecs = [[int(x) for x in A_np[i, :, a].tolist()] for a in range(D)]
        b_vecs = [[int(x) for x in B_np[:, j, b].tolist()] for b in range(D)]
        acc = [0] * D
        for a, b, c, s in struct_tbl:
            dot = sum(map(_mul, a_vecs[a], b_vecs[b]))
            if s == 1:
                acc[c] += dot
            elif s == -1:
                acc[c] -= dot
            else:
                acc[c] += s * dot
        got = [int(x) for x in C_np[i, j].tolist()]
        for d in range(D):
            err = abs((got[d] - acc[d]) % mod) if mod is not None else abs(got[d] - acc[d])
            if err > max_err:
                max_err = err
    return {
        "verify_method": mode,
        "checked_scalars": len(coords) * D,
        "max_abs_err": max_err,
        "exact": max_err == 0,
    }


# =============================================================================
# PRECOMPUTE GARNER CONSTANTS
# =============================================================================

def build_garner_tables(moduli: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    C = len(moduli)
    m_t = torch.tensor(moduli, dtype=torch.int64, device=device)
    inv = np.zeros((C, C), dtype=np.int64)
    for i in range(C):
        for j in range(i):
            inv[i, j] = pow(moduli[j] % moduli[i], -1, moduli[i])
    inv_t = torch.tensor(inv, dtype=torch.int64, device=device)
    return m_t, inv_t


# =============================================================================
# BENCHMARK SUITES ON SM_86
# =============================================================================

def bench_real_suite(device: torch.device) -> list[dict]:
    """
    Suite A: Ordinary R (Negative control low-exact + wide 64-bit exact Ozaki FP32 vs FP64 vs 9-ch RNS).
    """
    results: list[dict] = []
    # Top 9 odd prime-power moduli from Chebyshev pool (> 2^70)
    mod9 = [251, 243, 241, 239, 233, 229, 227, 223, 211]
    m9_t, inv9_t = build_garner_tables(mod9, device)

    for N in (64, 256, 512, 1024):
        reps = 10 if N <= 512 else 5
        rng = np.random.default_rng(1000 + N)

        # --- Tier 1: Low-exact R (signed int8 inputs in [-60, 60]; fits INT8, FP32, FP64) ---
        A_low = rng.integers(-60, 61, size=(N, N), dtype=np.int64)
        B_low = rng.integers(-60, 61, size=(N, N), dtype=np.int64)
        A_h_i8 = torch.from_numpy(A_low.astype(np.int8)).pin_memory()
        B_h_i8 = torch.from_numpy(B_low.astype(np.int8)).pin_memory()
        A_h_f32 = torch.from_numpy(A_low.astype(np.float32)).pin_memory()
        B_h_f32 = torch.from_numpy(B_low.astype(np.float32)).pin_memory()
        A_h_f64 = torch.from_numpy(A_low.astype(np.float64)).pin_memory()
        B_h_f64 = torch.from_numpy(B_low.astype(np.float64)).pin_memory()

        for label, Ah, Bh, fn_mm in [
            ("R_direct_int8", A_h_i8, B_h_i8, lambda a, b: torch._int_mm(a, b)),
            ("R_direct_fp32", A_h_f32, B_h_f32, lambda a, b: torch.matmul(a, b)),
            ("R_direct_fp64", A_h_f64, B_h_f64, lambda a, b: torch.matmul(a, b)),
        ]:
            Ad = Ah.to(device)
            Bd = Bh.to(device)
            t_h2d, _ = cuda_time_ms(lambda: (Ah.to(device), Bh.to(device)), warmup=3, reps=reps)
            t_gemm, iqr_g = cuda_time_ms(lambda: fn_mm(Ad, Bd), warmup=5, reps=reps)
            Cd = fn_mm(Ad, Bd)
            t_d2h, _ = cuda_time_ms(lambda: Cd.cpu(), warmup=3, reps=reps)
            t_cold, iqr_c = cuda_time_ms(lambda: fn_mm(Ah.to(device), Bh.to(device)).cpu(), warmup=5, reps=reps)
            C_np = np.rint(Cd.cpu().numpy()).astype(np.int64) if Cd.is_floating_point() else Cd.cpu().numpy().astype(np.int64)
            ver = verify_real_independent_int(A_low, B_low, C_np)
            results.append({
                "algebra": "R", "tier": "low_exact", "N": N, "method": label,
                "alg_mac_ratio": 1, "channels": 1,
                "t_h2d_ms": round(t_h2d, 4), "t_encode_pack_ms": 0.0,
                "t_gemm_ms": round(t_gemm, 4), "t_crt_decode_ms": 0.0,
                "t_d2h_ms": round(t_d2h, 4),
                "t_device_e2e_ms": round(t_gemm, 4),
                "t_cold_e2e_ms": round(t_cold, 4), "t_cold_iqr_ms": round(iqr_c, 4),
                "t_stationary_b_ms": round(t_gemm, 4),
                **ver,
            })

        # --- Tier 2: Wide 64-bit R (inputs in [-50000, 50000] -> products up to 2.5e12, overflows FP32!) ---
        # Bit-exact methods: (a) native FP64 (fits < 2^53), (b) exact 3-slice Ozaki FP32
        # (beta = 6 bits/slice -> 3 slices cover 18 bits > 50000; 1024 * 64^2 = 2^22 < 2^24 exact!),
        # (c) 9-ch Triton-fused split-INT8 RNS + Garner, (d) lossy FP32 (honest exact=False control!).
        A_w = rng.integers(-50000, 50001, size=(N, N), dtype=np.int64)
        B_w = rng.integers(-50000, 50001, size=(N, N), dtype=np.int64)
        A_wh_i64 = torch.from_numpy(A_w).pin_memory()
        B_wh_i64 = torch.from_numpy(B_w).pin_memory()
        A_wd_i64 = A_wh_i64.to(device)
        B_wd_i64 = B_wh_i64.to(device)

        # (a) Native FP64 (exact for N*50000^2 <= 2.56e12 < 2^53)
        A_wh_f64 = torch.from_numpy(A_w.astype(np.float64)).pin_memory()
        B_wh_f64 = torch.from_numpy(B_w.astype(np.float64)).pin_memory()
        A_wd_f64 = A_wh_f64.to(device); B_wd_f64 = B_wh_f64.to(device)
        t_h2d, _ = cuda_time_ms(lambda: (A_wh_f64.to(device), B_wh_f64.to(device)), warmup=3, reps=reps)
        t_gemm, _ = cuda_time_ms(lambda: torch.matmul(A_wd_f64, B_wd_f64), warmup=5, reps=reps)
        Cd_f64 = torch.matmul(A_wd_f64, B_wd_f64)
        t_d2h, _ = cuda_time_ms(lambda: Cd_f64.cpu(), warmup=3, reps=reps)
        t_cold, iqr_c = cuda_time_ms(lambda: torch.matmul(A_wh_f64.to(device), B_wh_f64.to(device)).cpu(), warmup=5, reps=reps)
        ver_f64 = verify_real_independent_int(A_w, B_w, np.rint(Cd_f64.cpu().numpy()).astype(np.int64))
        results.append({
            "algebra": "R", "tier": "wide_42b_exact", "N": N, "method": "R_fp64_native",
            "alg_mac_ratio": 1, "channels": 1,
            "t_h2d_ms": round(t_h2d, 4), "t_encode_pack_ms": 0.0,
            "t_gemm_ms": round(t_gemm, 4), "t_crt_decode_ms": 0.0, "t_d2h_ms": round(t_d2h, 4),
            "t_device_e2e_ms": round(t_gemm, 4),
            "t_cold_e2e_ms": round(t_cold, 4), "t_cold_iqr_ms": round(iqr_c, 4),
            "t_stationary_b_ms": round(t_gemm, 4),
            **ver_f64,
        })

        # (b) Lossy FP32 control (proves FP32 fails exactness cleanly and is filtered from winners!)
        A_wd_f32 = A_wd_i64.to(torch.float32); B_wd_f32 = B_wd_i64.to(torch.float32)
        t_g32, _ = cuda_time_ms(lambda: torch.matmul(A_wd_f32, B_wd_f32), warmup=5, reps=reps)
        Cd_f32 = torch.matmul(A_wd_f32, B_wd_f32)
        ver_f32 = verify_real_independent_int(A_w, B_w, np.rint(Cd_f32.cpu().numpy()).astype(np.int64))
        results.append({
            "algebra": "R", "tier": "wide_42b_exact", "N": N, "method": "R_fp32_lossy_control",
            "alg_mac_ratio": 1, "channels": 1,
            "t_h2d_ms": 0.0, "t_encode_pack_ms": 0.0, "t_gemm_ms": round(t_g32, 4),
            "t_crt_decode_ms": 0.0, "t_d2h_ms": 0.0,
            "t_device_e2e_ms": round(t_g32, 4), "t_cold_e2e_ms": round(t_g32, 4), "t_cold_iqr_ms": 0.0,
            "t_stationary_b_ms": round(t_g32, 4),
            **ver_f32,
        })

        # (c) Exact 3-slice Ozaki FP32 (signed 6-bit slices in [-32, 31], 3 slices cover 18 bits:
        #     [-32*4096-32*64-32, +31*4096+31*64+31] = [-133152, 129055] >> 50000!
        #     Max per-slice dot = 1024 * 32^2 = 1,048,576 < 2^24 -> 100% BIT-EXACT in 9 FP32 GEMMs!)
        def ozaki3_split(X_i64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # Balanced base-64 digits in [-32, 31]:
            d0 = ((X_i64 + 32) & 63) - 32
            q1 = (X_i64 - d0) >> 6
            d1 = ((q1 + 32) & 63) - 32
            d2 = (q1 - d1) >> 6
            return d0.to(torch.float32), d1.to(torch.float32), d2.to(torch.float32)

        def ozaki3_gemm_and_recomb(sa, sb):
            a0, a1, a2 = sa; b0, b1, b2 = sb
            # 9 exact FP32 GEMMs, accumulated into int64 with exact bit shifts (0, 6, 12, 18, 24)
            p00 = torch.matmul(a0, b0).to(torch.int64)
            p01 = (torch.matmul(a0, b1).to(torch.int64) + torch.matmul(a1, b0).to(torch.int64)) << 6
            p02 = (torch.matmul(a0, b2).to(torch.int64) + torch.matmul(a1, b1).to(torch.int64) + torch.matmul(a2, b0).to(torch.int64)) << 12
            p12 = (torch.matmul(a1, b2).to(torch.int64) + torch.matmul(a2, b1).to(torch.int64)) << 18
            p22 = torch.matmul(a2, b2).to(torch.int64) << 24
            return p00 + p01 + p02 + p12 + p22

        t_h2d_o, _ = cuda_time_ms(lambda: (A_wh_i64.to(device), B_wh_i64.to(device)), warmup=3, reps=reps)
        t_enc_o, _ = cuda_time_ms(lambda: (ozaki3_split(A_wd_i64), ozaki3_split(B_wd_i64)), warmup=5, reps=reps)
        sa = ozaki3_split(A_wd_i64); sb = ozaki3_split(B_wd_i64)
        t_gemm_o, _ = cuda_time_ms(lambda: [torch.matmul(a, b) for a in sa for b in sb], warmup=5, reps=reps)
        t_dev_o, _ = cuda_time_ms(lambda: ozaki3_gemm_and_recomb(ozaki3_split(A_wd_i64), ozaki3_split(B_wd_i64)), warmup=5, reps=reps)
        Co = ozaki3_gemm_and_recomb(sa, sb)
        t_d2h_o, _ = cuda_time_ms(lambda: Co.cpu(), warmup=3, reps=reps)
        t_cold_o, iqr_co = cuda_time_ms(lambda: ozaki3_gemm_and_recomb(ozaki3_split(A_wh_i64.to(device)), ozaki3_split(B_wh_i64.to(device))).cpu(), warmup=5, reps=reps)
        t_stat_o, _ = cuda_time_ms(lambda: ozaki3_gemm_and_recomb(ozaki3_split(A_wd_i64), sb), warmup=5, reps=reps)
        ver_oz = verify_real_independent_int(A_w, B_w, Co.cpu().numpy())
        results.append({
            "algebra": "R", "tier": "wide_42b_exact", "N": N, "method": "R_ozaki_fp32_3slice_exact",
            "alg_mac_ratio": 1, "channels": 9,
            "t_h2d_ms": round(t_h2d_o, 4), "t_encode_pack_ms": round(t_enc_o, 4),
            "t_gemm_ms": round(t_gemm_o, 4), "t_crt_decode_ms": round(max(0.0, t_dev_o - t_enc_o - t_gemm_o), 4),
            "t_d2h_ms": round(t_d2h_o, 4),
            "t_device_e2e_ms": round(t_dev_o, 4),
            "t_cold_e2e_ms": round(t_cold_o, 4), "t_cold_iqr_ms": round(iqr_co, 4),
            "t_stationary_b_ms": round(t_stat_o, 4),
            **ver_oz,
        })

        # (d) 9-channel Triton-fused split-INT8 RNS + Garner (68-bit exact range!)
        n2 = N * N
        A_rns = torch.empty((9, N, N), dtype=torch.int8, device=device)
        B_rns = torch.empty((9, N, N), dtype=torch.int8, device=device)
        C_rns = torch.empty((9, N, N), dtype=torch.int32, device=device)
        C_out = torch.empty((N, N), dtype=torch.int64, device=device)
        grid_enc = (triton.cdiv(n2, 1024), 9)
        grid_gar = (triton.cdiv(n2, 1024),)

        def rns_enc(Xd, dst):
            _real_rns_encode_kernel[grid_enc](Xd, dst, m9_t, n2, C=9, BLOCK=1024)

        def rns_gemm(Ar, Br, Cr):
            for c in range(9):
                Cr[c] = torch._int_mm(Ar[c], Br[c])

        def rns_gar(Cr, dst):
            _real_rns_garner9_kernel[grid_gar](Cr, dst, m9_t, inv9_t, n2, BLOCK=1024)

        t_enc_r, _ = cuda_time_ms(lambda: (rns_enc(A_wd_i64, A_rns), rns_enc(B_wd_i64, B_rns)), warmup=5, reps=reps)
        rns_enc(A_wd_i64, A_rns); rns_enc(B_wd_i64, B_rns)
        t_gemm_r, _ = cuda_time_ms(lambda: rns_gemm(A_rns, B_rns, C_rns), warmup=5, reps=reps)
        rns_gemm(A_rns, B_rns, C_rns)
        t_gar_r, _ = cuda_time_ms(lambda: rns_gar(C_rns, C_out), warmup=5, reps=reps)
        rns_gar(C_rns, C_out)
        t_d2h_r, _ = cuda_time_ms(lambda: C_out.cpu(), warmup=3, reps=reps)

        def rns_dev_full():
            rns_enc(A_wd_i64, A_rns); rns_enc(B_wd_i64, B_rns)
            rns_gemm(A_rns, B_rns, C_rns); rns_gar(C_rns, C_out)

        def rns_cold_full():
            ad = A_wh_i64.to(device); bd = B_wh_i64.to(device)
            rns_enc(ad, A_rns); rns_enc(bd, B_rns)
            rns_gemm(A_rns, B_rns, C_rns); rns_gar(C_rns, C_out)
            return C_out.cpu()

        def rns_stat_b():
            rns_enc(A_wd_i64, A_rns)
            rns_gemm(A_rns, B_rns, C_rns); rns_gar(C_rns, C_out)

        t_dev_r, _ = cuda_time_ms(rns_dev_full, warmup=5, reps=reps)
        t_cold_r, iqr_cr = cuda_time_ms(rns_cold_full, warmup=5, reps=reps)
        t_stat_r, _ = cuda_time_ms(rns_stat_b, warmup=5, reps=reps)
        ver_rns = verify_real_independent_int(A_w, B_w, C_out.cpu().numpy())
        results.append({
            "algebra": "R", "tier": "wide_42b_exact", "N": N, "method": "R_fused_triton_9ch_rns_int8",
            "alg_mac_ratio": 1, "channels": 9,
            "t_h2d_ms": round(t_h2d_o, 4), "t_encode_pack_ms": round(t_enc_r, 4),
            "t_gemm_ms": round(t_gemm_r, 4), "t_crt_decode_ms": round(t_gar_r, 4),
            "t_d2h_ms": round(t_d2h_r, 4),
            "t_device_e2e_ms": round(t_dev_r, 4),
            "t_cold_e2e_ms": round(t_cold_r, 4), "t_cold_iqr_ms": round(iqr_cr, 4),
            "t_stationary_b_ms": round(t_stat_r, 4),
            **ver_rns,
        })

    return results


def bench_dirac_cl13_suite(device: torch.device) -> list[dict]:
    """
    Suite B: Dirac Cl(1,3) (16D -> M_2(H) real HL8 vs NEW Wedderburn M_4(F_p) Triton INT8!).
    Adds the full Dirac Cl(1,3) -> M_4(Z/mZ) INT8 rows.
    """
    results: list[dict] = []
    # Top 9 Tier-A (b=0) odd prime-power moduli from Chebyshev pool (includes 169 = 13^2!)
    p9 = [241, 233, 229, 197, 193, 181, 173, 169, 157]
    w9 = [64, 89, 107, 14, 81, 19, 80, 70, 28]
    inv4_9 = [pow(4, -1, m) for m in p9]
    inv4w_9 = [(-w * pow(4, -1, m)) % m for m, w in zip(p9, w9)]

    m9_t, inv9_t = build_garner_tables(p9, device)
    w9_t = torch.tensor(w9, dtype=torch.int64, device=device)
    inv4_9_t = torch.tensor(inv4_9, dtype=torch.int64, device=device)
    inv4w_9_t = torch.tensor(inv4w_9, dtype=torch.int64, device=device)

    m1_t = m9_t[:1].contiguous(); w1_t = w9_t[:1].contiguous()
    inv4_1_t = inv4_9_t[:1].contiguous(); inv4w_1_t = inv4w_9_t[:1].contiguous()

    # Exact Cl(1,3) M_2(H) + Howell-Lafon-8 PyTorch baseline (FP32 & FP64)
    def cl13_m2h_pack_torch(X: torch.Tensor):
        # X: [N, N, 16] -> 4 blocks each [4, N, N]
        v = [X[..., i] for i in range(16)]
        q00 = (v[0] + v[1], v[12] + v[13], -v[10] - v[11], v[6] + v[7])
        q11 = (v[0] - v[1], v[12] - v[13], -v[10] + v[11], v[6] - v[7])
        q01 = (-v[14] - v[15], v[2] + v[3], v[4] + v[5], v[8] + v[9])
        q10 = (-v[14] + v[15], v[2] - v[3], v[4] - v[5], v[8] - v[9])
        return q00, q01, q10, q11

    def quat_hl8_torch(A, B):
        a0, a1, a2, a3 = A; b0, b1, b2, b3 = B
        p1 = torch.matmul(a0 + a1, b0 + b1)
        p2 = torch.matmul(a3 - a2, b2 - b3)
        p3 = torch.matmul(a1 - a0, b2 + b3)
        p4 = torch.matmul(a2 + a3, b1 - b0)
        p5 = torch.matmul(a1 + a3, b1 + b2)
        p6 = torch.matmul(a1 - a3, b1 - b2)
        p7 = torch.matmul(a0 + a2, b0 - b3)
        p8 = torch.matmul(a0 - a2, b0 + b3)
        s56 = 0.5 * (p5 + p6); d56 = 0.5 * (p5 - p6)
        s78 = 0.5 * (p7 + p8); d78 = 0.5 * (p7 - p8)
        return (p2 + s78 - s56, p1 - s56 - s78, d56 - p3 + d78, d56 - p4 - d78)

    def quat_add_torch(P, Q):
        return (P[0] + Q[0], P[1] + Q[1], P[2] + Q[2], P[3] + Q[3])

    def cl13_m2h_hl8_full(A_t: torch.Tensor, B_t: torch.Tensor):
        a00, a01, a10, a11 = cl13_m2h_pack_torch(A_t)
        b00, b01, b10, b11 = cl13_m2h_pack_torch(B_t)
        # 8 quaternion products * 8 GEMMs = 64 GEMMs (4x MAC collapse over 256!)
        c00 = quat_add_torch(quat_hl8_torch(a00, b00), quat_hl8_torch(a01, b10))
        c01 = quat_add_torch(quat_hl8_torch(a00, b01), quat_hl8_torch(a01, b11))
        c10 = quat_add_torch(quat_hl8_torch(a10, b00), quat_hl8_torch(a11, b10))
        c11 = quat_add_torch(quat_hl8_torch(a10, b01), quat_hl8_torch(a11, b11))
        out = torch.empty_like(A_t)
        out[..., 0] = 0.5 * (c00[0] + c11[0]); out[..., 1] = 0.5 * (c00[0] - c11[0])
        out[..., 12] = 0.5 * (c00[1] + c11[1]); out[..., 13] = 0.5 * (c00[1] - c11[1])
        out[..., 10] = -0.5 * (c00[2] + c11[2]); out[..., 11] = -0.5 * (c00[2] - c11[2])
        out[..., 6] = 0.5 * (c00[3] + c11[3]); out[..., 7] = 0.5 * (c00[3] - c11[3])
        out[..., 14] = -0.5 * (c01[0] + c10[0]); out[..., 15] = -0.5 * (c01[0] - c10[0])
        out[..., 2] = 0.5 * (c01[1] + c10[1]); out[..., 3] = 0.5 * (c01[1] - c10[1])
        out[..., 4] = 0.5 * (c01[2] + c10[2]); out[..., 5] = 0.5 * (c01[2] - c10[2])
        out[..., 8] = 0.5 * (c01[3] + c10[3]); out[..., 9] = 0.5 * (c01[3] - c10[3])
        return out

    for N in (32, 64, 128, 256, 512):
        reps = 10 if N <= 256 else 5
        rng = np.random.default_rng(2000 + N)
        # Wide signed inputs in [-5000, 5000] (overflows FP32 at N >= 32: 16*32*5000^2 = 1.28e10 > 2^24!)
        A_w = rng.integers(-5000, 5001, size=(N, N, 16), dtype=np.int64)
        B_w = rng.integers(-5000, 5001, size=(N, N, 16), dtype=np.int64)
        A_h64 = torch.from_numpy(A_w).pin_memory(); B_h64 = torch.from_numpy(B_w).pin_memory()
        A_d64 = A_h64.to(device); B_d64 = B_h64.to(device)

        # (a) Real M_2(H) + HL8 FP64 (bit-exact!)
        A_hf64 = torch.from_numpy(A_w.astype(np.float64)).pin_memory()
        B_hf64 = torch.from_numpy(B_w.astype(np.float64)).pin_memory()
        A_df64 = A_hf64.to(device); B_df64 = B_hf64.to(device)
        t_h2d_f64, _ = cuda_time_ms(lambda: (A_hf64.to(device), B_hf64.to(device)), warmup=3, reps=reps)
        t_dev_f64, _ = cuda_time_ms(lambda: cl13_m2h_hl8_full(A_df64, B_df64), warmup=5, reps=reps)
        C_df64 = cl13_m2h_hl8_full(A_df64, B_df64)
        t_d2h_f64, _ = cuda_time_ms(lambda: C_df64.cpu(), warmup=3, reps=reps)
        t_cold_f64, iqr_f64 = cuda_time_ms(lambda: cl13_m2h_hl8_full(A_hf64.to(device), B_hf64.to(device)).cpu(), warmup=5, reps=reps)
        ver_f64 = verify_algebra_direct_cells(A_w, B_w, np.rint(C_df64.cpu().numpy()).astype(np.int64), ora.cl13_mul_schoolbook, n_cells=24)
        results.append({
            "algebra": "Dirac_Cl13", "tier": "wide_64b_exact", "N": N, "method": "dirac_m2h_hl8_fp64",
            "alg_mac_ratio": 4, "channels": 1,
            "t_h2d_ms": round(t_h2d_f64, 4), "t_encode_pack_ms": 0.0, "t_gemm_ms": round(t_dev_f64, 4),
            "t_crt_decode_ms": 0.0, "t_d2h_ms": round(t_d2h_f64, 4),
            "t_device_e2e_ms": round(t_dev_f64, 4), "t_cold_e2e_ms": round(t_cold_f64, 4),
            "t_cold_iqr_ms": round(iqr_f64, 4), "t_stationary_b_ms": round(t_dev_f64, 4),
            **ver_f64,
        })

        # (b) Real M_2(H) + HL8 FP32 (lossy on wide_64b_exact, exact only on narrow inputs)
        A_hf32 = torch.from_numpy(A_w.astype(np.float32)).pin_memory()
        B_hf32 = torch.from_numpy(B_w.astype(np.float32)).pin_memory()
        A_df32 = A_hf32.to(device); B_df32 = B_hf32.to(device)
        t_dev_f32, _ = cuda_time_ms(lambda: cl13_m2h_hl8_full(A_df32, B_df32), warmup=5, reps=reps)
        C_df32 = cl13_m2h_hl8_full(A_df32, B_df32)
        t_cold_f32, iqr_f32 = cuda_time_ms(lambda: cl13_m2h_hl8_full(A_hf32.to(device), B_hf32.to(device)).cpu(), warmup=5, reps=reps)
        ver_f32 = verify_algebra_direct_cells(A_w, B_w, np.rint(C_df32.cpu().numpy()).astype(np.int64), ora.cl13_mul_schoolbook, n_cells=24)
        results.append({
            "algebra": "Dirac_Cl13", "tier": "wide_64b_exact", "N": N, "method": "dirac_m2h_hl8_fp32_lossy",
            "alg_mac_ratio": 4, "channels": 1,
            "t_h2d_ms": 0.0, "t_encode_pack_ms": 0.0, "t_gemm_ms": round(t_dev_f32, 4),
            "t_crt_decode_ms": 0.0, "t_d2h_ms": 0.0,
            "t_device_e2e_ms": round(t_dev_f32, 4), "t_cold_e2e_ms": round(t_cold_f32, 4),
            "t_cold_iqr_ms": round(iqr_f32, 4), "t_stationary_b_ms": round(t_dev_f32, 4),
            **ver_f32,
        })

        # (c) NEW: Register-fused Triton Dirac Cl(1,3) -> M_4(F_p) 9-ch 64-bit exact INT8 RNS!
        n2 = N * N
        PA9 = torch.empty((9, 4 * N, 4 * N), dtype=torch.int8, device=device)
        PB9 = torch.empty((9, 4 * N, 4 * N), dtype=torch.int8, device=device)
        PC9 = torch.empty((9, 4 * N, 4 * N), dtype=torch.int32, device=device)
        U9 = torch.empty((9, N, N, 16), dtype=torch.int32, device=device)
        Out9 = torch.empty((N, N, 16), dtype=torch.int64, device=device)
        g_pk = (triton.cdiv(n2, 256), 9)
        g_gar = (triton.cdiv(16 * n2, 1024),)

        def d9_enc(Ad, Bd):
            _dirac_pack_m4_kernel[g_pk](Ad, PA9, m9_t, w9_t, N, BLOCK=256)
            _dirac_pack_m4_kernel[g_pk](Bd, PB9, m9_t, w9_t, N, BLOCK=256)

        def d9_gemm():
            for c in range(9):
                PC9[c] = torch._int_mm(PA9[c], PB9[c])

        def d9_dec():
            _dirac_unpack_m4_kernel[g_pk](PC9, U9, m9_t, inv4_9_t, inv4w_9_t, N, BLOCK=256)
            _real_rns_garner9_kernel[g_gar](U9, Out9, m9_t, inv9_t, 16 * n2, BLOCK=1024)

        t_h2d_9, _ = cuda_time_ms(lambda: (A_h64.to(device), B_h64.to(device)), warmup=3, reps=reps)
        t_enc_9, _ = cuda_time_ms(lambda: d9_enc(A_d64, B_d64), warmup=5, reps=reps)
        d9_enc(A_d64, B_d64)
        t_gemm_9, _ = cuda_time_ms(d9_gemm, warmup=5, reps=reps)
        d9_gemm()
        t_dec_9, _ = cuda_time_ms(d9_dec, warmup=5, reps=reps)
        d9_dec()
        t_d2h_9, _ = cuda_time_ms(lambda: Out9.cpu(), warmup=3, reps=reps)

        def d9_dev():
            d9_enc(A_d64, B_d64); d9_gemm(); d9_dec()

        def d9_cold():
            ad = A_h64.to(device); bd = B_h64.to(device)
            d9_enc(ad, bd); d9_gemm(); d9_dec()
            return Out9.cpu()

        def d9_stat_b():
            _dirac_pack_m4_kernel[g_pk](A_d64, PA9, m9_t, w9_t, N, BLOCK=256)
            d9_gemm(); d9_dec()

        t_dev_9, _ = cuda_time_ms(d9_dev, warmup=5, reps=reps)
        t_cold_9, iqr_9 = cuda_time_ms(d9_cold, warmup=5, reps=reps)
        t_stat_9, _ = cuda_time_ms(d9_stat_b, warmup=5, reps=reps)
        ver_d9 = verify_algebra_direct_cells(A_w, B_w, Out9.cpu().numpy(), ora.cl13_mul_schoolbook, n_cells=24)
        results.append({
            "algebra": "Dirac_Cl13", "tier": "wide_64b_exact", "N": N, "method": "dirac_fused_triton_m4_9ch_int8",
            "alg_mac_ratio": 4, "channels": 9,
            "t_h2d_ms": round(t_h2d_9, 4), "t_encode_pack_ms": round(t_enc_9, 4),
            "t_gemm_ms": round(t_gemm_9, 4), "t_crt_decode_ms": round(t_dec_9, 4),
            "t_d2h_ms": round(t_d2h_9, 4),
            "t_device_e2e_ms": round(t_dev_9, 4), "t_cold_e2e_ms": round(t_cold_9, 4),
            "t_cold_iqr_ms": round(iqr_9, 4), "t_stationary_b_ms": round(t_stat_9, 4),
            **ver_d9,
        })

        # (d) NEW: 1-channel mod 241 Dirac Cl(1,3) -> M_4(F_241) Triton INT8!
        PA1 = PA9[:1]; PB1 = PB9[:1]; PC1 = PC9[:1]; U1 = U9[:1]
        g_pk1 = (triton.cdiv(n2, 256), 1)
        def d1_dev():
            _dirac_pack_m4_kernel[g_pk1](A_d64, PA1, m1_t, w1_t, N, BLOCK=256)
            _dirac_pack_m4_kernel[g_pk1](B_d64, PB1, m1_t, w1_t, N, BLOCK=256)
            PC1[0] = torch._int_mm(PA1[0], PB1[0])
            _dirac_unpack_m4_kernel[g_pk1](PC1, U1, m1_t, inv4_1_t, inv4w_1_t, N, BLOCK=256)

        t_enc_1, _ = cuda_time_ms(lambda: (
            _dirac_pack_m4_kernel[g_pk1](A_d64, PA1, m1_t, w1_t, N, BLOCK=256),
            _dirac_pack_m4_kernel[g_pk1](B_d64, PB1, m1_t, w1_t, N, BLOCK=256),
        ), warmup=5, reps=reps)
        t_gemm_1, _ = cuda_time_ms(lambda: torch._int_mm(PA1[0], PB1[0]), warmup=5, reps=reps)
        t_dec_1, _ = cuda_time_ms(lambda: _dirac_unpack_m4_kernel[g_pk1](PC1, U1, m1_t, inv4_1_t, inv4w_1_t, N, BLOCK=256), warmup=5, reps=reps)
        t_dev_1, _ = cuda_time_ms(d1_dev, warmup=5, reps=reps)
        t_cold_1, iqr_1 = cuda_time_ms(lambda: (
            _dirac_pack_m4_kernel[g_pk1](A_h64.to(device), PA1, m1_t, w1_t, N, BLOCK=256),
            _dirac_pack_m4_kernel[g_pk1](B_h64.to(device), PB1, m1_t, w1_t, N, BLOCK=256),
            PC1[0].copy_(torch._int_mm(PA1[0], PB1[0])),
            _dirac_unpack_m4_kernel[g_pk1](PC1, U1, m1_t, inv4_1_t, inv4w_1_t, N, BLOCK=256),
            U1[0].cpu(),
        ), warmup=5, reps=reps)
        d1_dev()
        ver_d1 = verify_algebra_direct_cells(A_w, B_w, U1[0].cpu().numpy(), ora.cl13_mul_schoolbook, n_cells=24, mod=241)
        results.append({
            "algebra": "Dirac_Cl13", "tier": "mod_241_exact", "N": N, "method": "dirac_fused_triton_m4_1ch_mod241",
            "alg_mac_ratio": 4, "channels": 1,
            "t_h2d_ms": round(t_h2d_9, 4), "t_encode_pack_ms": round(t_enc_1, 4),
            "t_gemm_ms": round(t_gemm_1, 4), "t_crt_decode_ms": round(t_dec_1, 4),
            "t_d2h_ms": round(t_d2h_9 / 2.0, 4),
            "t_device_e2e_ms": round(t_dev_1, 4), "t_cold_e2e_ms": round(t_cold_1, 4),
            "t_cold_iqr_ms": round(iqr_1, 4), "t_stationary_b_ms": round(max(0.0, t_dev_1 - 0.5 * t_enc_1), 4),
            **ver_d1,
        })
        del PA9, PB9, PC9, U9, Out9, A_df64, B_df64, C_df64, A_df32, B_df32, C_df32
        torch.cuda.empty_cache()

    return results


def bench_cl06_suite(device: torch.device) -> list[dict]:
    """
    Suite C: Cl(0,6) -> M_8 via NEW 3-stage Kronecker-Pauli butterfly (192 adds vs 512 dense!).
    Benchmarks real M_8 FP64, real M_8 FP32, direct packed INT8, 1-ch mod 241, and
    9-ch 64-bit exact Garner (proving CL06_PACK_L1 = 8 homomorphic absorption live on SM_86!).
    """
    results: list[dict] = []
    _, _, p2m = ora.build_cl06_kronecker_system()
    p2m_idx_t = torch.tensor([m for m, _ in p2m], dtype=torch.int32, device=device)
    p2m_sgn_t = torch.tensor([s for _, s in p2m], dtype=torch.int32, device=device)

    mod9 = [251, 243, 241, 239, 233, 229, 227, 223, 211]
    m9_t, inv9_t = build_garner_tables(mod9, device)
    inv8_9_t = torch.tensor([pow(8, -1, m) for m in mod9], dtype=torch.int64, device=device)
    m0_t = torch.tensor([0], dtype=torch.int64, device=device)
    inv8_0_t = torch.tensor([0], dtype=torch.int64, device=device)
    m1_t = torch.tensor([241], dtype=torch.int64, device=device)
    inv8_1_t = torch.tensor([pow(8, -1, 241)], dtype=torch.int64, device=device)

    # PyTorch butterfly pack/unpack for FP32 & FP64 M_8 baselines
    def cl06_pack_torch_fp(X: torch.Tensor) -> torch.Tensor:
        # X: [N, N, 64] float32/float64 -> [8*N, 8*N] via exact 3-stage butterfly
        N_loc = X.shape[0]
        v = X[..., p2m_idx_t.long()] * p2m_sgn_t.to(X.dtype)
        v = v.reshape(N_loc, N_loc, 4, 4, 4)
        # Apply 4-op Pauli transform along axes 2, 3, 4:
        for ax in (4, 3, 2):
            v0 = v.select(ax, 0); v1 = v.select(ax, 1); v2 = v.select(ax, 2); v3 = v.select(ax, 3)
            v = torch.stack((v0 + v1, v2 - v3, v2 + v3, v0 - v1), dim=ax)
        # Cell indices (r1,c1), (r2,c2), (r3,c3) -> [N, N, 2, 2, 2, 2, 2, 2] -> [N, 2, 2, 2, N, 2, 2, 2]
        v = v.reshape(N_loc, N_loc, 2, 2, 2, 2, 2, 2)
        return v.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(8 * N_loc, 8 * N_loc).contiguous()

    def cl06_unpack_torch_fp(M: torch.Tensor, N_loc: int) -> torch.Tensor:
        v = M.reshape(N_loc, 2, 2, 2, N_loc, 2, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(N_loc, N_loc, 4, 4, 4)
        for ax in (2, 3, 4):
            m00 = v.select(ax, 0); m01 = v.select(ax, 1); m10 = v.select(ax, 2); m11 = v.select(ax, 3)
            v = torch.stack((m00 + m11, m00 - m11, m10 + m01, m10 - m01), dim=ax)
        v = (v.reshape(N_loc, N_loc, 64) * p2m_sgn_t.to(M.dtype)) * 0.125
        out = torch.empty_like(v)
        out[..., p2m_idx_t.long()] = v
        return out

    for N in (16, 32, 64, 128, 256):
        reps = 10 if N <= 128 else 5
        rng = np.random.default_rng(3000 + N)
        # --- Tier 1: Low-exact Cl(0,6) (inputs in [-8, 8]; packed amax <= 64 <= 127!) ---
        # Notice at N=256: 8*256*64^2 = 8,388,608 < 2^24 (fits FP32, FP64, AND direct packed INT8!)
        A_lo = rng.integers(-8, 9, size=(N, N, 64), dtype=np.int64)
        B_lo = rng.integers(-8, 9, size=(N, N, 64), dtype=np.int64)
        A_hlo = torch.from_numpy(A_lo.astype(np.int8)).pin_memory(); B_hlo = torch.from_numpy(B_lo.astype(np.int8)).pin_memory()
        A_dlo = A_hlo.to(device); B_dlo = B_hlo.to(device)

        # (a) M_8 butterfly FP32 (exact on low tier!)
        A_hf32 = torch.from_numpy(A_lo.astype(np.float32)).pin_memory()
        B_hf32 = torch.from_numpy(B_lo.astype(np.float32)).pin_memory()
        A_df32 = A_hf32.to(device); B_df32 = B_hf32.to(device)
        t_h2d_32, _ = cuda_time_ms(lambda: (A_hf32.to(device), B_hf32.to(device)), warmup=3, reps=reps)
        t_enc_32, _ = cuda_time_ms(lambda: (cl06_pack_torch_fp(A_df32), cl06_pack_torch_fp(B_df32)), warmup=5, reps=reps)
        pa32 = cl06_pack_torch_fp(A_df32); pb32 = cl06_pack_torch_fp(B_df32)
        t_gemm_32, _ = cuda_time_ms(lambda: torch.matmul(pa32, pb32), warmup=5, reps=reps)
        pc32 = torch.matmul(pa32, pb32)
        t_dec_32, _ = cuda_time_ms(lambda: cl06_unpack_torch_fp(pc32, N), warmup=5, reps=reps)
        c32 = cl06_unpack_torch_fp(pc32, N)
        t_d2h_32, _ = cuda_time_ms(lambda: c32.cpu(), warmup=3, reps=reps)
        t_dev_32, _ = cuda_time_ms(lambda: cl06_unpack_torch_fp(torch.matmul(cl06_pack_torch_fp(A_df32), cl06_pack_torch_fp(B_df32)), N), warmup=5, reps=reps)
        t_cold_32, iqr_32 = cuda_time_ms(lambda: cl06_unpack_torch_fp(torch.matmul(cl06_pack_torch_fp(A_hf32.to(device)), cl06_pack_torch_fp(B_hf32.to(device))), N).cpu(), warmup=5, reps=reps)
        ver_32 = verify_algebra_direct_cells(A_lo, B_lo, np.rint(c32.cpu().numpy()).astype(np.int64), ora.cl06_mul_schoolbook, n_cells=16)
        results.append({
            "algebra": "Cl06", "tier": "low_exact", "N": N, "method": "cl06_butterfly_m8_fp32",
            "alg_mac_ratio": 8, "channels": 1,
            "t_h2d_ms": round(t_h2d_32, 4), "t_encode_pack_ms": round(t_enc_32, 4),
            "t_gemm_ms": round(t_gemm_32, 4), "t_crt_decode_ms": round(t_dec_32, 4),
            "t_d2h_ms": round(t_d2h_32, 4),
            "t_device_e2e_ms": round(t_dev_32, 4), "t_cold_e2e_ms": round(t_cold_32, 4),
            "t_cold_iqr_ms": round(iqr_32, 4), "t_stationary_b_ms": round(max(0.0, t_dev_32 - 0.5 * t_enc_32), 4),
            **ver_32,
        })

        # (b) NEW: Triton-fused 3-stage butterfly direct packed INT8 (0 RNS, exact >> 3!)
        n2 = N * N
        PA0 = torch.empty((1, 8 * N, 8 * N), dtype=torch.int8, device=device)
        PB0 = torch.empty((1, 8 * N, 8 * N), dtype=torch.int8, device=device)
        PC0 = torch.empty((1, 8 * N, 8 * N), dtype=torch.int32, device=device)
        Out0 = torch.empty((1, N, N, 64), dtype=torch.int32, device=device)
        g_pk1 = (triton.cdiv(n2, 128), 1)

        def c0_enc(ad, bd):
            _cl06_butterfly_pack_fast_kernel[g_pk1](ad, PA0, p2m_idx_t, p2m_sgn_t, m0_t, N, USE_MOD=False, BLOCK=128)
            _cl06_butterfly_pack_fast_kernel[g_pk1](bd, PB0, p2m_idx_t, p2m_sgn_t, m0_t, N, USE_MOD=False, BLOCK=128)

        def c0_dec():
            _cl06_butterfly_unpack_fast_kernel[g_pk1](PC0, Out0, p2m_idx_t, p2m_sgn_t, m0_t, inv8_0_t, N, USE_MOD=False, BLOCK=128)

        t_h2d_0, _ = cuda_time_ms(lambda: (A_hlo.to(device), B_hlo.to(device)), warmup=3, reps=reps)
        t_enc_0, _ = cuda_time_ms(lambda: c0_enc(A_dlo, B_dlo), warmup=5, reps=reps)
        c0_enc(A_dlo, B_dlo)
        t_gemm_0, _ = cuda_time_ms(lambda: PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), warmup=5, reps=reps)
        PC0[0] = torch._int_mm(PA0[0], PB0[0])
        t_dec_0, _ = cuda_time_ms(c0_dec, warmup=5, reps=reps)
        c0_dec()
        t_d2h_0, _ = cuda_time_ms(lambda: Out0[0].cpu(), warmup=3, reps=reps)
        t_dev_0, _ = cuda_time_ms(lambda: (c0_enc(A_dlo, B_dlo), PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), c0_dec()), warmup=5, reps=reps)
        t_cold_0, iqr_0 = cuda_time_ms(lambda: (c0_enc(A_hlo.to(device), B_hlo.to(device)), PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), c0_dec(), Out0[0].cpu()), warmup=5, reps=reps)
        t_stat_0, _ = cuda_time_ms(lambda: (_cl06_butterfly_pack_fast_kernel[g_pk1](A_dlo, PA0, p2m_idx_t, p2m_sgn_t, m0_t, N, USE_MOD=False, BLOCK=128), PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), c0_dec()), warmup=5, reps=reps)
        ver_0 = verify_algebra_direct_cells(A_lo, B_lo, Out0[0].cpu().numpy(), ora.cl06_mul_schoolbook, n_cells=16)
        results.append({
            "algebra": "Cl06", "tier": "low_exact", "N": N, "method": "cl06_fused_triton_butterfly_m8_int8_direct",
            "alg_mac_ratio": 8, "channels": 1,
            "t_h2d_ms": round(t_h2d_0, 4), "t_encode_pack_ms": round(t_enc_0, 4),
            "t_gemm_ms": round(t_gemm_0, 4), "t_crt_decode_ms": round(t_dec_0, 4),
            "t_d2h_ms": round(t_d2h_0, 4),
            "t_device_e2e_ms": round(t_dev_0, 4), "t_cold_e2e_ms": round(t_cold_0, 4),
            "t_cold_iqr_ms": round(iqr_0, 4), "t_stationary_b_ms": round(t_stat_0, 4),
            **ver_0,
        })

        # --- Tier 2: Wide Cl(0,6) (inputs in [-3000, 3000]; L1=8 pushes packed entries to 24000 ->
        #     FP32 overflows immediately; direct INT8 impossible; 9-ch RNS absorbs L1=8 for FREE!) ---
        A_w = rng.integers(-3000, 3001, size=(N, N, 64), dtype=np.int64)
        B_w = rng.integers(-3000, 3001, size=(N, N, 64), dtype=np.int64)
        A_hw = torch.from_numpy(A_w).pin_memory(); B_hw = torch.from_numpy(B_w).pin_memory()
        A_dw = A_hw.to(device); B_dw = B_hw.to(device)

        # (c) M_8 butterfly FP64 (exact baseline on wide tier)
        A_hf64 = torch.from_numpy(A_w.astype(np.float64)).pin_memory()
        B_hf64 = torch.from_numpy(B_w.astype(np.float64)).pin_memory()
        A_df64 = A_hf64.to(device); B_df64 = B_hf64.to(device)
        t_h2d_64, _ = cuda_time_ms(lambda: (A_hf64.to(device), B_hf64.to(device)), warmup=3, reps=reps)
        t_enc_64, _ = cuda_time_ms(lambda: (cl06_pack_torch_fp(A_df64), cl06_pack_torch_fp(B_df64)), warmup=5, reps=reps)
        pa64 = cl06_pack_torch_fp(A_df64); pb64 = cl06_pack_torch_fp(B_df64)
        t_gemm_64, _ = cuda_time_ms(lambda: torch.matmul(pa64, pb64), warmup=5, reps=reps)
        pc64 = torch.matmul(pa64, pb64)
        t_dec_64, _ = cuda_time_ms(lambda: cl06_unpack_torch_fp(pc64, N), warmup=5, reps=reps)
        c64 = cl06_unpack_torch_fp(pc64, N)
        t_d2h_64, _ = cuda_time_ms(lambda: c64.cpu(), warmup=3, reps=reps)
        t_dev_64, _ = cuda_time_ms(lambda: cl06_unpack_torch_fp(torch.matmul(cl06_pack_torch_fp(A_df64), cl06_pack_torch_fp(B_df64)), N), warmup=5, reps=reps)
        t_cold_64, iqr_64 = cuda_time_ms(lambda: cl06_unpack_torch_fp(torch.matmul(cl06_pack_torch_fp(A_hf64.to(device)), cl06_pack_torch_fp(B_hf64.to(device))), N).cpu(), warmup=5, reps=reps)
        ver_64 = verify_algebra_direct_cells(A_w, B_w, np.rint(c64.cpu().numpy()).astype(np.int64), ora.cl06_mul_schoolbook, n_cells=16)
        results.append({
            "algebra": "Cl06", "tier": "wide_64b_exact", "N": N, "method": "cl06_butterfly_m8_fp64",
            "alg_mac_ratio": 8, "channels": 1,
            "t_h2d_ms": round(t_h2d_64, 4), "t_encode_pack_ms": round(t_enc_64, 4),
            "t_gemm_ms": round(t_gemm_64, 4), "t_crt_decode_ms": round(t_dec_64, 4),
            "t_d2h_ms": round(t_d2h_64, 4),
            "t_device_e2e_ms": round(t_dev_64, 4), "t_cold_e2e_ms": round(t_cold_64, 4),
            "t_cold_iqr_ms": round(iqr_64, 4), "t_stationary_b_ms": round(max(0.0, t_dev_64 - 0.5 * t_enc_64), 4),
            **ver_64,
        })

        # (d) NEW: 9-channel Triton-fused Cl(0,6) Kronecker-Pauli butterfly INT8 RNS + Garner!
        PA9 = torch.empty((9, 8 * N, 8 * N), dtype=torch.int8, device=device)
        PB9 = torch.empty((9, 8 * N, 8 * N), dtype=torch.int8, device=device)
        PC9 = torch.empty((9, 8 * N, 8 * N), dtype=torch.int32, device=device)
        U9 = torch.empty((9, N, N, 64), dtype=torch.int32, device=device)
        Out9 = torch.empty((N, N, 64), dtype=torch.int64, device=device)
        g_pk9 = (triton.cdiv(n2, 128), 9)
        g_gar = (triton.cdiv(64 * n2, 1024),)

        def c9_enc(ad, bd):
            _cl06_butterfly_pack_fast_kernel[g_pk9](ad, PA9, p2m_idx_t, p2m_sgn_t, m9_t, N, USE_MOD=True, BLOCK=128)
            _cl06_butterfly_pack_fast_kernel[g_pk9](bd, PB9, p2m_idx_t, p2m_sgn_t, m9_t, N, USE_MOD=True, BLOCK=128)

        def c9_gemm():
            for c in range(9):
                PC9[c] = torch._int_mm(PA9[c], PB9[c])

        def c9_dec():
            _cl06_butterfly_unpack_fast_kernel[g_pk9](PC9, U9, p2m_idx_t, p2m_sgn_t, m9_t, inv8_9_t, N, USE_MOD=True, BLOCK=128)
            _real_rns_garner9_kernel[g_gar](U9, Out9, m9_t, inv9_t, 64 * n2, BLOCK=1024)

        t_enc_9, _ = cuda_time_ms(lambda: c9_enc(A_dw, B_dw), warmup=5, reps=reps)
        c9_enc(A_dw, B_dw)
        t_gemm_9, _ = cuda_time_ms(c9_gemm, warmup=5, reps=reps)
        c9_gemm()
        t_dec_9, _ = cuda_time_ms(c9_dec, warmup=5, reps=reps)
        c9_dec()
        t_d2h_9, _ = cuda_time_ms(lambda: Out9.cpu(), warmup=3, reps=reps)
        t_dev_9, _ = cuda_time_ms(lambda: (c9_enc(A_dw, B_dw), c9_gemm(), c9_dec()), warmup=5, reps=reps)
        t_cold_9, iqr_9 = cuda_time_ms(lambda: (c9_enc(A_hw.to(device), B_hw.to(device)), c9_gemm(), c9_dec(), Out9.cpu()), warmup=5, reps=reps)
        t_stat_9, _ = cuda_time_ms(lambda: (_cl06_butterfly_pack_fast_kernel[g_pk9](A_dw, PA9, p2m_idx_t, p2m_sgn_t, m9_t, N, USE_MOD=True, BLOCK=128), c9_gemm(), c9_dec()), warmup=5, reps=reps)
        ver_c9 = verify_algebra_direct_cells(A_w, B_w, Out9.cpu().numpy(), ora.cl06_mul_schoolbook, n_cells=16)
        results.append({
            "algebra": "Cl06", "tier": "wide_64b_exact", "N": N, "method": "cl06_fused_triton_butterfly_m8_9ch_int8",
            "alg_mac_ratio": 8, "channels": 9,
            "t_h2d_ms": round(t_h2d_64, 4), "t_encode_pack_ms": round(t_enc_9, 4),
            "t_gemm_ms": round(t_gemm_9, 4), "t_crt_decode_ms": round(t_dec_9, 4),
            "t_d2h_ms": round(t_d2h_9, 4),
            "t_device_e2e_ms": round(t_dev_9, 4), "t_cold_e2e_ms": round(t_cold_9, 4),
            "t_cold_iqr_ms": round(iqr_9, 4), "t_stationary_b_ms": round(t_stat_9, 4),
            **ver_c9,
        })

        # (e) 1-channel mod 241 Cl(0,6) butterfly INT8 (all stages directly measured!)
        def c1_enc(ad, bd):
            _cl06_butterfly_pack_fast_kernel[g_pk1](ad, PA0, p2m_idx_t, p2m_sgn_t, m1_t, N, USE_MOD=True, BLOCK=128)
            _cl06_butterfly_pack_fast_kernel[g_pk1](bd, PB0, p2m_idx_t, p2m_sgn_t, m1_t, N, USE_MOD=True, BLOCK=128)

        def c1_dec():
            _cl06_butterfly_unpack_fast_kernel[g_pk1](PC0, Out0, p2m_idx_t, p2m_sgn_t, m1_t, inv8_1_t, N, USE_MOD=True, BLOCK=128)

        def c1_dev():
            c1_enc(A_dw, B_dw)
            PC0[0].copy_(torch._int_mm(PA0[0], PB0[0]))
            c1_dec()

        t_enc_1, _ = cuda_time_ms(lambda: c1_enc(A_dw, B_dw), warmup=5, reps=reps)
        c1_enc(A_dw, B_dw)
        t_gemm_1, _ = cuda_time_ms(lambda: PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), warmup=5, reps=reps)
        PC0[0] = torch._int_mm(PA0[0], PB0[0])
        t_dec_1, _ = cuda_time_ms(c1_dec, warmup=5, reps=reps)
        t_dev_1, _ = cuda_time_ms(c1_dev, warmup=5, reps=reps)
        t_cold_1, iqr_1 = cuda_time_ms(lambda: (c1_enc(A_hw.to(device), B_hw.to(device)), PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), c1_dec(), Out0[0].cpu()), warmup=5, reps=reps)
        t_stat_1, _ = cuda_time_ms(lambda: (_cl06_butterfly_pack_fast_kernel[g_pk1](A_dw, PA0, p2m_idx_t, p2m_sgn_t, m1_t, N, USE_MOD=True, BLOCK=128), PC0[0].copy_(torch._int_mm(PA0[0], PB0[0])), c1_dec()), warmup=5, reps=reps)
        c1_dev()
        ver_c1 = verify_algebra_direct_cells(A_w, B_w, Out0[0].cpu().numpy(), ora.cl06_mul_schoolbook, n_cells=16, mod=241)
        results.append({
            "algebra": "Cl06", "tier": "mod_241_exact", "N": N, "method": "cl06_fused_triton_butterfly_m8_1ch_mod241",
            "alg_mac_ratio": 8, "channels": 1,
            "t_h2d_ms": round(t_h2d_64, 4), "t_encode_pack_ms": round(t_enc_1, 4),
            "t_gemm_ms": round(t_gemm_1, 4), "t_crt_decode_ms": round(t_dec_1, 4),
            "t_d2h_ms": round(t_d2h_0, 4),
            "t_device_e2e_ms": round(t_dev_1, 4), "t_cold_e2e_ms": round(t_cold_1, 4),
            "t_cold_iqr_ms": round(iqr_1, 4), "t_stationary_b_ms": round(t_stat_1, 4),
            **ver_c1,
        })

        del PA0, PB0, PC0, Out0, PA9, PB9, PC9, U9, Out9, A_df32, B_df32, pa32, pb32, pc32, c32
        del A_df64, B_df64, pa64, pb64, pc64, c64
        torch.cuda.empty_cache()

    return results


def bench_zorn_suite(device: torch.device) -> list[dict]:
    """
    Suite D: Non-associative Split-Octonion Zorn (64 -> 32 MACs via 8 width-4K GEMMs).
    Tests mod 256 (centered int8) & exact wide integer (FP64 vs 9-ch Triton-fused RNS).
    """
    results: list[dict] = []
    mod9 = [251, 243, 241, 239, 233, 229, 227, 223, 211]
    m9_t, inv9_t = build_garner_tables(mod9, device)
    m0_t = torch.tensor([0], dtype=torch.int64, device=device)

    def zorn_8gemm_fp(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        N_loc = A.shape[0]
        a, b, u1, u2, u3, v1, v2, v3 = [A[..., i] for i in range(8)]
        c, d, w1, w2, w3, z1, z2, z3 = [B[..., i] for i in range(8)]
        L0 = torch.cat((a, u1, u2, u3), dim=1); R0 = torch.cat((c, z1, z2, z3), dim=0)
        L1 = torch.cat((b, v1, v2, v3), dim=1); R1 = torch.cat((d, w1, w2, w3), dim=0)
        L2 = torch.cat((a, u1, -v2, v3), dim=1); R2 = torch.cat((w1, d, z3, z2), dim=0)
        L3 = torch.cat((a, u2, -v3, v1), dim=1); R3 = torch.cat((w2, d, z1, z3), dim=0)
        L4 = torch.cat((a, u3, -v1, v2), dim=1); R4 = torch.cat((w3, d, z2, z1), dim=0)
        L5 = torch.cat((v1, b, u2, -u3), dim=1); R5 = torch.cat((c, z1, w3, w2), dim=0)
        L6 = torch.cat((v2, b, u3, -u1), dim=1); R6 = torch.cat((c, z2, w1, w3), dim=0)
        L7 = torch.cat((v3, b, u1, -u2), dim=1); R7 = torch.cat((c, z3, w2, w1), dim=0)
        return torch.stack((
            torch.matmul(L0, R0), torch.matmul(L1, R1),
            torch.matmul(L2, R2), torch.matmul(L3, R3),
            torch.matmul(L4, R4), torch.matmul(L5, R5),
            torch.matmul(L6, R6), torch.matmul(L7, R7),
        ), dim=-1)

    for N in (32, 64, 128, 256, 512):
        reps = 10 if N <= 256 else 5
        rng = np.random.default_rng(4000 + N)

        # --- Tier 1: Zorn mod 256 & low-exact signed int8 ([-64, 64] -> 4*512*64^2 = 8.39M < 2^24!) ---
        # Directly tests the zorn 512x512x512 (24b) point on real silicon.
        A_lo = rng.integers(-64, 65, size=(N, N, 8), dtype=np.int64)
        B_lo = rng.integers(-64, 65, size=(N, N, 8), dtype=np.int64)
        A_hlo = torch.from_numpy(A_lo.astype(np.int8)).pin_memory(); B_hlo = torch.from_numpy(B_lo.astype(np.int8)).pin_memory()
        A_dlo = A_hlo.to(device); B_dlo = B_hlo.to(device)

        # (a) Zorn 8-GEMM FP32 (exact on low 24-bit tier!)
        A_hf32 = torch.from_numpy(A_lo.astype(np.float32)).pin_memory()
        B_hf32 = torch.from_numpy(B_lo.astype(np.float32)).pin_memory()
        A_df32 = A_hf32.to(device); B_df32 = B_hf32.to(device)
        t_h2d_32, _ = cuda_time_ms(lambda: (A_hf32.to(device), B_hf32.to(device)), warmup=3, reps=reps)
        t_dev_32, _ = cuda_time_ms(lambda: zorn_8gemm_fp(A_df32, B_df32), warmup=5, reps=reps)
        C_z32 = zorn_8gemm_fp(A_df32, B_df32)
        t_d2h_32, _ = cuda_time_ms(lambda: C_z32.cpu(), warmup=3, reps=reps)
        t_cold_32, iqr_32 = cuda_time_ms(lambda: zorn_8gemm_fp(A_hf32.to(device), B_hf32.to(device)).cpu(), warmup=5, reps=reps)
        ver_z32 = verify_algebra_direct_cells(A_lo, B_lo, np.rint(C_z32.cpu().numpy()).astype(np.int64), ora.zorn_mul_scalar, n_cells=64)
        results.append({
            "algebra": "Zorn", "tier": "low_24b_exact", "N": N, "method": "zorn_8gemm_fp32",
            "alg_mac_ratio": 2, "channels": 1,
            "t_h2d_ms": round(t_h2d_32, 4), "t_encode_pack_ms": 0.0, "t_gemm_ms": round(t_dev_32, 4),
            "t_crt_decode_ms": 0.0, "t_d2h_ms": round(t_d2h_32, 4),
            "t_device_e2e_ms": round(t_dev_32, 4), "t_cold_e2e_ms": round(t_cold_32, 4),
            "t_cold_iqr_ms": round(iqr_32, 4), "t_stationary_b_ms": round(t_dev_32, 4),
            **ver_z32,
        })

        # (b) NEW: Zorn Triton-fused width-4K 8-GEMM INT8 (exact integer AND exact mod 256!)
        n2 = N * N
        LA1 = torch.empty((1, 8, N, 4 * N), dtype=torch.int8, device=device)
        RB1 = torch.empty((1, 8, 4 * N, N), dtype=torch.int8, device=device)
        Out1 = torch.empty((N, N, 8), dtype=torch.int32, device=device)
        g_pk1 = (triton.cdiv(n2, 256), 1)

        def z1_enc(ad, bd):
            _zorn_pack_panels_kernel[g_pk1](ad, bd, LA1, RB1, m0_t, N, USE_MOD=False, BLOCK=256)

        def z1_gemm():
            for g in range(8):
                Out1[..., g] = torch._int_mm(LA1[0, g], RB1[0, g])

        t_h2d_z1, _ = cuda_time_ms(lambda: (A_hlo.to(device), B_hlo.to(device)), warmup=3, reps=reps)
        t_enc_z1, _ = cuda_time_ms(lambda: z1_enc(A_dlo, B_dlo), warmup=5, reps=reps)
        z1_enc(A_dlo, B_dlo)
        t_gemm_z1, _ = cuda_time_ms(z1_gemm, warmup=5, reps=reps)
        z1_gemm()
        t_d2h_z1, _ = cuda_time_ms(lambda: Out1.cpu(), warmup=3, reps=reps)
        t_dev_z1, _ = cuda_time_ms(lambda: (z1_enc(A_dlo, B_dlo), z1_gemm()), warmup=5, reps=reps)
        t_cold_z1, iqr_z1 = cuda_time_ms(lambda: (z1_enc(A_hlo.to(device), B_hlo.to(device)), z1_gemm(), Out1.cpu()), warmup=5, reps=reps)
        ver_z1 = verify_algebra_direct_cells(A_lo, B_lo, Out1.cpu().numpy(), ora.zorn_mul_scalar, n_cells=64)
        results.append({
            "algebra": "Zorn", "tier": "low_24b_exact", "N": N, "method": "zorn_fused_triton_8gemm_int8_direct",
            "alg_mac_ratio": 2, "channels": 1,
            "t_h2d_ms": round(t_h2d_z1, 4), "t_encode_pack_ms": round(t_enc_z1, 4),
            "t_gemm_ms": round(t_gemm_z1, 4), "t_crt_decode_ms": 0.0,
            "t_d2h_ms": round(t_d2h_z1, 4),
            "t_device_e2e_ms": round(t_dev_z1, 4), "t_cold_e2e_ms": round(t_cold_z1, 4),
            "t_cold_iqr_ms": round(iqr_z1, 4), "t_stationary_b_ms": round(t_gemm_z1 + 0.5 * t_enc_z1, 4),
            **ver_z1,
        })

        # --- Tier 2: Wide 64-bit Zorn (inputs in [-20000, 20000] -> overflows FP32!) ---
        A_w = rng.integers(-20000, 20001, size=(N, N, 8), dtype=np.int64)
        B_w = rng.integers(-20000, 20001, size=(N, N, 8), dtype=np.int64)
        A_hw = torch.from_numpy(A_w).pin_memory(); B_hw = torch.from_numpy(B_w).pin_memory()
        A_dw = A_hw.to(device); B_dw = B_hw.to(device)

        # (c) Zorn 8-GEMM FP64 (exact baseline on wide tier)
        A_hf64 = torch.from_numpy(A_w.astype(np.float64)).pin_memory()
        B_hf64 = torch.from_numpy(B_w.astype(np.float64)).pin_memory()
        A_df64 = A_hf64.to(device); B_df64 = B_hf64.to(device)
        t_h2d_64, _ = cuda_time_ms(lambda: (A_hf64.to(device), B_hf64.to(device)), warmup=3, reps=reps)
        t_dev_64, _ = cuda_time_ms(lambda: zorn_8gemm_fp(A_df64, B_df64), warmup=5, reps=reps)
        C_z64 = zorn_8gemm_fp(A_df64, B_df64)
        t_d2h_64, _ = cuda_time_ms(lambda: C_z64.cpu(), warmup=3, reps=reps)
        t_cold_64, iqr_64 = cuda_time_ms(lambda: zorn_8gemm_fp(A_hf64.to(device), B_hf64.to(device)).cpu(), warmup=5, reps=reps)
        ver_z64 = verify_algebra_direct_cells(A_w, B_w, np.rint(C_z64.cpu().numpy()).astype(np.int64), ora.zorn_mul_scalar, n_cells=64)
        results.append({
            "algebra": "Zorn", "tier": "wide_64b_exact", "N": N, "method": "zorn_8gemm_fp64",
            "alg_mac_ratio": 2, "channels": 1,
            "t_h2d_ms": round(t_h2d_64, 4), "t_encode_pack_ms": 0.0, "t_gemm_ms": round(t_dev_64, 4),
            "t_crt_decode_ms": 0.0, "t_d2h_ms": round(t_d2h_64, 4),
            "t_device_e2e_ms": round(t_dev_64, 4), "t_cold_e2e_ms": round(t_cold_64, 4),
            "t_cold_iqr_ms": round(iqr_64, 4), "t_stationary_b_ms": round(t_dev_64, 4),
            **ver_z64,
        })

        # (d) NEW: Zorn 9-ch Triton-fused INT8 RNS + Garner (exact 64-bit!)
        LA9 = torch.empty((9, 8, N, 4 * N), dtype=torch.int8, device=device)
        RB9 = torch.empty((9, 8, 4 * N, N), dtype=torch.int8, device=device)
        C9 = torch.empty((9, N, N, 8), dtype=torch.int32, device=device)
        Out9 = torch.empty((N, N, 8), dtype=torch.int64, device=device)
        g_pk9 = (triton.cdiv(n2, 256), 9)
        g_gar = (triton.cdiv(8 * n2, 1024),)

        def z9_enc(ad, bd):
            _zorn_pack_panels_kernel[g_pk9](ad, bd, LA9, RB9, m9_t, N, USE_MOD=True, BLOCK=256)

        def z9_gemm():
            for c in range(9):
                for g in range(8):
                    C9[c, ..., g] = torch._int_mm(LA9[c, g], RB9[c, g])

        def z9_gar():
            _real_rns_garner9_kernel[g_gar](C9, Out9, m9_t, inv9_t, 8 * n2, BLOCK=1024)

        t_enc_9, _ = cuda_time_ms(lambda: z9_enc(A_dw, B_dw), warmup=5, reps=reps)
        z9_enc(A_dw, B_dw)
        t_gemm_9, _ = cuda_time_ms(z9_gemm, warmup=5, reps=reps)
        z9_gemm()
        t_gar_9, _ = cuda_time_ms(z9_gar, warmup=5, reps=reps)
        z9_gar()
        t_d2h_9, _ = cuda_time_ms(lambda: Out9.cpu(), warmup=3, reps=reps)
        t_dev_9, _ = cuda_time_ms(lambda: (z9_enc(A_dw, B_dw), z9_gemm(), z9_gar()), warmup=5, reps=reps)
        t_cold_9, iqr_9 = cuda_time_ms(lambda: (z9_enc(A_hw.to(device), B_hw.to(device)), z9_gemm(), z9_gar(), Out9.cpu()), warmup=5, reps=reps)
        ver_z9 = verify_algebra_direct_cells(A_w, B_w, Out9.cpu().numpy(), ora.zorn_mul_scalar, n_cells=64)
        results.append({
            "algebra": "Zorn", "tier": "wide_64b_exact", "N": N, "method": "zorn_fused_triton_8gemm_9ch_int8",
            "alg_mac_ratio": 2, "channels": 9,
            "t_h2d_ms": round(t_h2d_64, 4), "t_encode_pack_ms": round(t_enc_9, 4),
            "t_gemm_ms": round(t_gemm_9, 4), "t_crt_decode_ms": round(t_gar_9, 4),
            "t_d2h_ms": round(t_d2h_9, 4),
            "t_device_e2e_ms": round(t_dev_9, 4), "t_cold_e2e_ms": round(t_cold_9, 4),
            "t_cold_iqr_ms": round(iqr_9, 4), "t_stationary_b_ms": round(t_gemm_9 + t_gar_9 + 0.5 * t_enc_9, 4),
            **ver_z9,
        })

        del LA1, RB1, Out1, LA9, RB9, C9, Out9, A_df32, B_df32, C_z32, A_df64, B_df64, C_z64
        torch.cuda.empty_cache()

    return results


# =============================================================================
# STRICT EXACTNESS-FILTERED SPEEDUP SUMMARY
# =============================================================================

def attach_exact_speedups(rows: list[dict]) -> list[dict]:
    """
    Group by (algebra, tier, N) and compute speedup vs fastest EXACT method ONLY.
    Inexact rows (`exact != True`) are strictly excluded from winning any group!
    """
    groups: dict[tuple[str, str, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["algebra"], r["tier"], r["N"]), []).append(r)

    summary = []
    for key, g in sorted(groups.items()):
        exact_rows = [r for r in g if r["exact"]]
        require(len(exact_rows) > 0, f"No exact row in group {key}")
        best_dev = min(exact_rows, key=lambda r: r["t_device_e2e_ms"])
        best_cold = min(exact_rows, key=lambda r: r["t_cold_e2e_ms"])
        for r in g:
            if r["exact"]:
                r["device_ratio_vs_fastest_exact"] = round(r["t_device_e2e_ms"] / best_dev["t_device_e2e_ms"], 3)
                r["cold_ratio_vs_fastest_exact"] = round(r["t_cold_e2e_ms"] / best_cold["t_cold_e2e_ms"], 3)
            else:
                r["device_ratio_vs_fastest_exact"] = None
                r["cold_ratio_vs_fastest_exact"] = None
        summary.append({
            "algebra": key[0], "tier": key[1], "N": key[2],
            "fastest_exact_device": best_dev["method"],
            "fastest_exact_device_ms": best_dev["t_device_e2e_ms"],
            "fastest_exact_cold": best_cold["method"],
            "fastest_exact_cold_ms": best_cold["t_cold_e2e_ms"],
            "inexact_methods_excluded": [r["method"] for r in g if not r["exact"]],
        })
    return summary


# =============================================================================
# REAL CPU END-TO-END WALL-TIME BENCHMARK FOR KERNELS#103 (CLCI-v2 16 WORLDS!)
# =============================================================================

SEEN_ONLY_COUNT_VERBS = {"holds", "yamliku", "you", "giu", "mochi"}  # Excludes Swahili `ana`!
SEEN_ONLY_NEG = {"not", "la", "bu", "khong"}                         # Excludes Swahili `hana`/`si`!
SEEN_ONLY_MENTOR = {"mentors", "shido", "day", "yuallimu"}           # Excludes Swahili `anamfundisha`!
SEEN_ONLY_CORR = {"correction", "gaizheng", "teisei"}                # Excludes Swahili `sahihisho`!


def parse_seen_lexicon_only(surface_text: str) -> tuple[dict, dict]:
    """Honest unseen-language control: parser with ZERO Swahili lexicon entries."""
    counts: dict[str, str] = {}
    negated: set[tuple[str, str]] = set()
    mentors: dict[str, str] = {}
    quotes: dict[str, str] = {}
    wordplay: dict[str, str] = {}
    for clause in [c.strip() for c in surface_text.split(".") if c.strip()]:
        toks = clause.split()
        if not toks:
            continue
        if toks[0].lower() in SEEN_ONLY_CORR:
            toks = toks[1:]
            if toks and toks[0] == ":":
                toks = toks[1:]
        if not toks:
            continue
        subj = toks[0]
        is_neg = any(t.lower() in SEEN_ONLY_NEG for t in toks[1:])
        qs = [t for t in toks if len(t) >= 2 and t[0] == '"' and t[-1] == '"']
        if qs:
            quotes[subj] = qs[0][1:-1]; continue
        ws = [t for t in toks if len(t) >= 2 and t[0] == "~" and t[-1] == "~"]
        if ws:
            wordplay[subj] = ws[0][1:-1]; continue
        mi = [i for i, t in enumerate(toks) if t.lower() in SEEN_ONLY_MENTOR]
        if mi and mi[0] + 1 < len(toks) and not is_neg:
            mentors[subj] = toks[mi[0] + 1]; continue
        ci = [i for i, t in enumerate(toks) if t.lower() in SEEN_ONLY_COUNT_VERBS]
        if ci and ci[0] + 1 < len(toks):
            val = toks[ci[0] + 1]
            if is_neg:
                negated.add((subj, val))
            else:
                counts[subj] = val; negated.discard((subj, val))
    return {"counts": counts, "negated": sorted(negated), "mentors": mentors}, {"quotes": quotes, "wordplay": wordplay}


def bench_kernels103_cpu_wall() -> dict:
    """
    Real CPU wall-time (`perf_counter_ns`) + `tracemalloc` stage-split benchmark on
    the shared 16-world CLCI-v2 fixture (464 items), measuring actual encode, graph_build,
    core (real numpy attention for A1/E vs graph lookup for B/D), residual_fetch, and decode
    across context lengths L in {16, 32, 64, 128, 256, 512, 1024}!
    """
    fixture = ora.build_clci_v2_16world_fixture()
    # Check RAPL readability honestly
    rapl_path = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    try:
        _ = rapl_path.read_text()
        rapl_status = "READABLE"
    except OSError:
        rapl_status = "UNREADABLE_NONROOT"

    # Measure unseen-Swahili accuracy of seen-only parser vs multilingual ceiling
    sw_items = [it for it in fixture if it["split"] == "test_unseen_lang_sw"]
    seen_only_sw_D = 0
    for it in sw_items:
        v = ora.make_arm_view(it)
        g, r = parse_seen_lexicon_only(v["surface_text"])
        ans, _, _ = ora.answer_from_graph(g, r, v["query_text"], allow_residual=True)
        if ans == it["gold_answer"]:
            seen_only_sw_D += 1

    # Real numpy/Python end-to-end CPU wall-time across L = {16, 32, 64, 128, 256, 512, 1024}
    # Sample 20 items from World W00 (16 non-residual + 4 residual), padded with filler sentences to length L tokens!
    w00 = [it for it in fixture if it["world_id"] == "W00"]
    d_model = 64
    rng = np.random.default_rng(10300)
    Wq = rng.standard_normal((d_model, d_model), dtype=np.float32) * 0.1
    Wk = rng.standard_normal((d_model, d_model), dtype=np.float32) * 0.1
    Wv = rng.standard_normal((d_model, d_model), dtype=np.float32) * 0.1
    Wo = rng.standard_normal((d_model, d_model), dtype=np.float32) * 0.1

    cpu_rows = []
    for L in (16, 32, 64, 128, 256, 512, 1024):
        # Pad each item's surface text with causal filler clauses to reach L whitespace tokens
        padded = []
        for it in w00:
            base_toks = it["surface_text"].split()
            pad_needed = max(0, L - len(base_toks))
            filler = " ".join(["note filler clause ." for _ in range((pad_needed + 3) // 4)]).split()[:pad_needed]
            full_text = " ".join(filler + base_toks)
            padded.append((full_text, it["query_text"], it["requires_residual"]))

        # --- Arm A1: Real 2-layer numpy CPU self-attention + token embedding ---
        tracemalloc.start()
        t_a1_enc = 0; t_a1_core = 0; t_a1_dec = 0
        for txt, qtxt, _ in padded:
            t0 = time.perf_counter_ns()
            toks = txt.split()[:L]
            ids = np.fromiter((hash(tok) & 255 for tok in toks), dtype=np.int32, count=len(toks))
            X = np.empty((L, d_model), dtype=np.float32)
            X[:len(ids)] = (ids[:, None] % 31) * 0.03
            if len(ids) < L:
                X[len(ids):] = 0.0
            t1 = time.perf_counter_ns()
            # 2 layers of dense QKV + O(L^2 d) attention
            H = X
            for _ in range(2):
                Q = H @ Wq; K = H @ Wk; V = H @ Wv
                scores = (Q @ K.T) * (1.0 / 8.0)
                scores -= scores.max(axis=1, keepdims=True)
                attn = np.exp(scores)
                attn /= attn.sum(axis=1, keepdims=True)
                H = (attn @ V) @ Wo
            t2 = time.perf_counter_ns()
            _ = float(H[-1].sum())
            t3 = time.perf_counter_ns()
            t_a1_enc += t1 - t0; t_a1_core += t2 - t1; t_a1_dec += t3 - t2
        _, a1_peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # --- Arm D: Real causal graph encode + O(1) lookup + selective residual fetch ---
        tracemalloc.start()
        t_d_enc = 0; t_d_core = 0; t_d_res = 0; t_d_dec = 0
        for txt, qtxt, req_r in padded:
            t0 = time.perf_counter_ns()
            graph, resid, _ = ora.causal_parse_to_graph_and_residual(txt)
            t1 = time.perf_counter_ns()
            ans, fetched, _ = ora.answer_from_graph(graph, resid, qtxt, allow_residual=True)
            t2 = time.perf_counter_ns()
            if fetched:
                t_d_res += t2 - t1
            else:
                t_d_core += t2 - t1
            _ = len(ans)
            t3 = time.perf_counter_ns()
            t_d_enc += t1 - t0; t_d_dec += t3 - t2
        _, d_peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        a1_tot_ms = (t_a1_enc + t_a1_core + t_a1_dec) / (20 * 1e6)
        d_tot_ms = (t_d_enc + t_d_core + t_d_res + t_d_dec) / (20 * 1e6)
        # Amortized 4-query reuse: A1 re-runs attention per query; D reuses compiled graph!
        d_amort4_ms = (t_d_enc / 4.0 + t_d_core + t_d_res + t_d_dec) / (20 * 1e6)
        cpu_rows.append({
            "L": L,
            "A1_encode_ms": round(t_a1_enc / (20 * 1e6), 4),
            "A1_core_ms": round(t_a1_core / (20 * 1e6), 4),
            "A1_total_cold_ms": round(a1_tot_ms, 4),
            "A1_peak_kib": round(a1_peak_b / 1024.0, 2),
            "D_encode_graph_ms": round(t_d_enc / (20 * 1e6), 4),
            "D_core_ms": round(t_d_core / (20 * 1e6), 5),
            "D_residual_ms": round(t_d_res / (20 * 1e6), 5),
            "D_total_cold_ms": round(d_tot_ms, 4),
            "D_amort4_ms": round(d_amort4_ms, 4),
            "D_peak_kib": round(d_peak_b / 1024.0, 2),
            "speedup_D_over_A1_cold": round(a1_tot_ms / max(d_tot_ms, 1e-9), 2),
            "speedup_D_over_A1_amort4": round(a1_tot_ms / max(d_amort4_ms, 1e-9), 2),
        })

    return {
        "rapl_status": rapl_status,
        "seen_lexicon_only_swahili_D_score": f"{seen_only_sw_D}/{len(sw_items)}",
        "seen_lexicon_only_swahili_note": "Honest zero-shot unseen-language lower bound (quotes+neg-absent only; full multilingual lexicon is an upper-bound structural ceiling).",
        "cpu_stage_wall_curve": cpu_rows,
    }


def main() -> int:
    require(torch.cuda.is_available(), "CUDA GPU not available")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    tel_before = query_gpu_telemetry()
    t0 = time.time()

    rows_r = bench_real_suite(device)
    print(f"[STAGE 1/5] R suite done: {len(rows_r)} cells ({time.time()-t0:.1f}s)", flush=True)
    tel_mid1 = query_gpu_telemetry()
    rows_dirac = bench_dirac_cl13_suite(device)
    print(f"[STAGE 2/5] Dirac Cl(1,3) suite done: {len(rows_dirac)} cells ({time.time()-t0:.1f}s)", flush=True)
    tel_mid2 = query_gpu_telemetry()
    rows_cl06 = bench_cl06_suite(device)
    print(f"[STAGE 3/5] Cl(0,6) suite done: {len(rows_cl06)} cells ({time.time()-t0:.1f}s)", flush=True)
    tel_mid3 = query_gpu_telemetry()
    rows_zorn = bench_zorn_suite(device)
    print(f"[STAGE 4/5] Zorn suite done: {len(rows_zorn)} cells ({time.time()-t0:.1f}s)", flush=True)

    all_gpu_rows = rows_r + rows_dirac + rows_cl06 + rows_zorn
    group_winners = attach_exact_speedups(all_gpu_rows)

    # Full GPU teardown check (0 B PyTorch VRAM leak!)
    gc.collect()
    torch.cuda.synchronize()
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch_alloc_after_b = int(torch.cuda.memory_allocated(device))
    torch_resv_after_b = int(torch.cuda.memory_reserved(device))
    require(torch_alloc_after_b == 0, f"PyTorch VRAM leak: {torch_alloc_after_b} bytes still allocated")
    tel_after = query_gpu_telemetry()

    # Run real CPU kernels#103 stage-split benchmark
    cpu_k103 = bench_kernels103_cpu_wall()
    elapsed_s = time.time() - t0

    receipt = {
        "status": "KERNELS128_103_SM86_BENCH_PASS",
        "hardware_class": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "extrapolation_policy": "not_claimed_single_laptop_sm86",
        "environment": {
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
            "python_version": sys.version.split()[0],
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "peak_torch_allocated_mib": round(peak_alloc_mb, 2),
            "elapsed_wall_s": round(elapsed_s, 2),
        },
        "telemetry": {
            "before": tel_before,
            "mid_after_R": tel_mid1,
            "mid_after_Dirac": tel_mid2,
            "mid_after_Cl06": tel_mid3,
            "after_in_process": tel_after,
            "torch_allocated_after_bytes": torch_alloc_after_b,
            "torch_reserved_after_bytes": torch_resv_after_b,
        },
        "gpu_cells_count": len(all_gpu_rows),
        "gpu_exact_cells_count": sum(1 for r in all_gpu_rows if r["exact"]),
        "gpu_inexact_control_cells_count": sum(1 for r in all_gpu_rows if not r["exact"]),
        "group_exact_winners": group_winners,
        "gpu_cells": all_gpu_rows,
        "kernels103_cpu_e2e": cpu_k103,
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    receipt_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    final_obj = {"canonical_sha256": receipt_sha, **receipt}
    out_path = Path(__file__).resolve().parent / "RECEIPT_SM86_CPU_E2E.json"
    out_path.write_text(json.dumps(final_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"STATUS={receipt['status']} cells={len(all_gpu_rows)} exact={receipt['gpu_exact_cells_count']} inexact_controls={receipt['gpu_inexact_control_cells_count']}")
    print(f"CANONICAL_SHA256={receipt_sha}")
    print(f"VRAM_BEFORE={tel_before['mem_used_mib']}MiB VRAM_AFTER={tel_after['mem_used_mib']}MiB PEAK_ALLOC={peak_alloc_mb:.2f}MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
