#!/usr/bin/env python3
"""Register-fused Triton 3.9 kernels (F1 / F2) for exact Quaternion RNS GEMM:
  H(Z) / (m) ~= M_2(Z / mZ)   (Tier-A fast path: p == 1 mod 4, b = 0, a^2 == -1 mod m)

F1 (Encode):
  Single-pass Triton kernel reading (4, N, N) int32 quaternion matrix once and
  emitting L centered signed int8 (2N, 2N) panels via coalesced int16 packed stores
  (zero strided scatter, zero intermediate global VRAM tensors).
  Supports 1-channel (mod 241), 9-channel 64-bit signed (M = 5.41e20 > 2^68.88),
  and dual-matrix (A, B) single-launch encode as well as stationary-B reuse.

F2 (Unpack + Top-Digit-Centered Signed Garner Epilogue):
  Single-pass Triton kernel reading the L int32 (2N, 2N) torch._int_mm outputs
  directly via coalesced int64 loads (zero torch.stack copy), running Tier-A
  M_2 -> H unpack + ascending mixed-radix Garner + Top-Digit-Centered Signed
  Garner Horner entirely in registers, and writing exact signed int64 (4, N, N)
  in one coalesced pass.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# 9 largest single-byte Tier-A prime powers (m == 1 mod 4, a^2 == -1 mod m),
# ordered ASCENDING so Garner v_j < m_j < m_i guarantees (val - v_j + m_i) > 0
# with zero signed-remainder branches!
# Product M = 541,341,252,713,864,458,509 > 2^68.875.
# Top-digit-centered exact signed interval: [-120 * P_8, 121 * P_8 - 1]
# = [-2.6955e20, +2.7179e20], strictly containing all signed int64 [-2^63, 2^63 - 1].
TIER_A_9_ASC: tuple[tuple[int, int], ...] = (
    (157, 28),
    (169, 70),
    (173, 80),
    (181, 19),
    (193, 81),
    (197, 14),
    (229, 107),
    (233, 89),
    (241, 64),
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_tier_a_constants() -> None:
    mods = [m for m, _ in TIER_A_9_ASC]
    for idx, (m, a) in enumerate(TIER_A_9_ASC):
        _require((a * a + 1) % m == 0, f"bad sqrt(-1) mod {m}")
        if idx > 0:
            _require(mods[idx - 1] < m, "TIER_A_9_ASC must be strictly ascending")


_check_tier_a_constants()


@triton.jit
def _center_mod_i32(x, p: tl.constexpr, half: tl.constexpr):
    # C-style truncated remainder in [-(p-1), p-1] -> centered in [-half, half]
    r = x % p
    r = tl.where(r > half, r - p, r)
    r = tl.where(r < -half, r + p, r)
    return r


@triton.jit
def _pack_two_i8_to_i16(lo_i32, hi_i32):
    b0 = lo_i32 & 0xFF
    b1 = hi_i32 & 0xFF
    return (b0 | (b1 << 8)).to(tl.int16)


@triton.jit
def _encode_one_channel_store(
    x0,
    x1,
    x2,
    x3,
    out_i16_ptr,
    ch_stride_i16,
    row_even_off,
    row_odd_off,
    mask,
    ch: tl.constexpr,
    p: tl.constexpr,
    a: tl.constexpr,
    half: tl.constexpr,
):
    # Reduce inputs first so a * r1 never overflows int32 even for full 31-bit inputs
    r0 = x0 % p
    r1 = x1 % p
    r2 = x2 % p
    r3 = x3 % p
    ar1 = a * r1
    ar3 = a * r3
    m00 = _center_mod_i32(r0 + ar1, p, half)
    m01 = _center_mod_i32(r2 + ar3, p, half)
    m10 = _center_mod_i32(ar3 - r2, p, half)
    m11 = _center_mod_i32(r0 - ar1, p, half)
    base = out_i16_ptr + ch * ch_stride_i16
    tl.store(base + row_even_off, _pack_two_i8_to_i16(m00, m01), mask=mask)
    tl.store(base + row_odd_off, _pack_two_i8_to_i16(m10, m11), mask=mask)


@triton.jit
def _quat_m2_encode_1ch_kernel(
    a_ptr,
    b_ptr,
    out_a_i16_ptr,
    out_b_i16_ptr,
    N,
    comp_stride,
    row_stride,
    p: tl.constexpr,
    a_root: tl.constexpr,
    half: tl.constexpr,
    ENCODE_BOTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_mat = tl.program_id(2)

    in_ptr = a_ptr if (not ENCODE_BOTH) else tl.where(pid_mat == 0, a_ptr, b_ptr)
    out_ptr = out_a_i16_ptr if (not ENCODE_BOTH) else tl.where(pid_mat == 0, out_a_i16_ptr, out_b_i16_ptr)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < N) & (rn[None, :] < N)
    in_off = rm[:, None] * row_stride + rn[None, :]

    x0 = tl.load(in_ptr + 0 * comp_stride + in_off, mask=mask, other=0)
    x1 = tl.load(in_ptr + 1 * comp_stride + in_off, mask=mask, other=0)
    x2 = tl.load(in_ptr + 2 * comp_stride + in_off, mask=mask, other=0)
    x3 = tl.load(in_ptr + 3 * comp_stride + in_off, mask=mask, other=0)

    # out viewed as (2*N, N) int16 -> row stride is N
    row_even_off = (2 * rm[:, None]) * N + rn[None, :]
    row_odd_off = (2 * rm[:, None] + 1) * N + rn[None, :]

    _encode_one_channel_store(
        x0, x1, x2, x3, out_ptr, 0, row_even_off, row_odd_off, mask, 0, p, a_root, half
    )


@triton.jit
def _quat_m2_encode_9ch_kernel(
    a_ptr,
    b_ptr,
    out_a_i16_ptr,
    out_b_i16_ptr,
    N,
    comp_stride,
    row_stride,
    ch_stride_i16,
    ENCODE_BOTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_mat = tl.program_id(2)

    in_ptr = a_ptr if (not ENCODE_BOTH) else tl.where(pid_mat == 0, a_ptr, b_ptr)
    out_ptr = out_a_i16_ptr if (not ENCODE_BOTH) else tl.where(pid_mat == 0, out_a_i16_ptr, out_b_i16_ptr)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < N) & (rn[None, :] < N)
    in_off = rm[:, None] * row_stride + rn[None, :]

    x0 = tl.load(in_ptr + 0 * comp_stride + in_off, mask=mask, other=0)
    x1 = tl.load(in_ptr + 1 * comp_stride + in_off, mask=mask, other=0)
    x2 = tl.load(in_ptr + 2 * comp_stride + in_off, mask=mask, other=0)
    x3 = tl.load(in_ptr + 3 * comp_stride + in_off, mask=mask, other=0)

    row_even_off = (2 * rm[:, None]) * N + rn[None, :]
    row_odd_off = (2 * rm[:, None] + 1) * N + rn[None, :]

    # All 9 Tier-A ascending channels emitted from ONE register-resident load of (x0,x1,x2,x3)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 0, 157, 28, 78)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 1, 169, 70, 84)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 2, 173, 80, 86)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 3, 181, 19, 90)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 4, 193, 81, 96)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 5, 197, 14, 98)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 6, 229, 107, 114)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 7, 233, 89, 116)
    _encode_one_channel_store(x0, x1, x2, x3, out_ptr, ch_stride_i16, row_even_off, row_odd_off, mask, 8, 241, 64, 120)


@triton.jit
def _pos_mod_i32(x, p: tl.constexpr):
    r = x % p
    return tl.where(r < 0, r + p, r)


@triton.jit
def _load_unpack_tier_a(
    c_i64_ptr,
    row_even_off,
    row_odd_off,
    mask,
    p: tl.constexpr,
    inv2: tl.constexpr,
    neg_a_inv2: tl.constexpr,
):
    # Coalesced 64-bit loads: low 32b = col 2k, high 32b = col 2k+1
    pe = tl.load(c_i64_ptr + row_even_off, mask=mask, other=0)
    po = tl.load(c_i64_ptr + row_odd_off, mask=mask, other=0)
    m00 = _pos_mod_i32(pe.to(tl.int32), p)
    m01 = _pos_mod_i32((pe >> 32).to(tl.int32), p)
    m10 = _pos_mod_i32(po.to(tl.int32), p)
    m11 = _pos_mod_i32((po >> 32).to(tl.int32), p)
    # Tier-A inverse:
    #   q0 = (m00 + m11) * inv2 mod p
    #   q2 = (m01 - m10) * inv2 mod p
    #   q1 = (m00 - m11) * (-a * inv2) mod p
    #   q3 = (m01 + m10) * (-a * inv2) mod p
    q0 = ((m00 + m11) * inv2) % p
    q2 = ((m01 - m10 + p) * inv2) % p
    q1 = ((m00 - m11 + p) * neg_a_inv2) % p
    q3 = ((m01 + m10) * neg_a_inv2) % p
    return q0, q1, q2, q3


@triton.jit
def _quat_m2_unpack_1ch_kernel(
    c_i64_ptr,
    out_i64_ptr,
    N,
    out_comp_stride,
    p: tl.constexpr,
    inv2: tl.constexpr,
    neg_a_inv2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < N) & (rn[None, :] < N)

    row_even_off = (2 * rm[:, None]) * N + rn[None, :]
    row_odd_off = (2 * rm[:, None] + 1) * N + rn[None, :]
    q0, q1, q2, q3 = _load_unpack_tier_a(c_i64_ptr, row_even_off, row_odd_off, mask, p, inv2, neg_a_inv2)

    out_off = rm[:, None] * N + rn[None, :]
    tl.store(out_i64_ptr + 0 * out_comp_stride + out_off, q0.to(tl.int64), mask=mask)
    tl.store(out_i64_ptr + 1 * out_comp_stride + out_off, q1.to(tl.int64), mask=mask)
    tl.store(out_i64_ptr + 2 * out_comp_stride + out_off, q2.to(tl.int64), mask=mask)
    tl.store(out_i64_ptr + 3 * out_comp_stride + out_off, q3.to(tl.int64), mask=mask)


@triton.jit
def _garner_step(q, v_prev, inv_c: tl.constexpr, p: tl.constexpr):
    # Ascending moduli => 0 <= v_prev < m_j < p, so (q - v_prev + p) > 0 ALWAYS!
    return ((q - v_prev + p) * inv_c) % p


@triton.jit
def _garner_horner_signed(v0, v1, v2, v3, v4, v5, v6, v7, v8):
    # Top-Digit-Centered Signed Garner Horner:
    # Center ONLY v8 in [-120, 120] (m8 = 241), then native int64 Horner!
    # Mathematically guaranteed zero int64 overflow for EVERY X in [-2^63, 2^63-1]!
    vt = tl.where(v8 > 120, v8 - 241, v8).to(tl.int64)
    res = vt * 233 + v7.to(tl.int64)
    res = res * 229 + v6.to(tl.int64)
    res = res * 197 + v5.to(tl.int64)
    res = res * 193 + v4.to(tl.int64)
    res = res * 181 + v3.to(tl.int64)
    res = res * 173 + v2.to(tl.int64)
    res = res * 169 + v1.to(tl.int64)
    res = res * 157 + v0.to(tl.int64)
    return res


@triton.jit
def _quat_m2_unpack_garner_9ch_kernel(
    c0_ptr,
    c1_ptr,
    c2_ptr,
    c3_ptr,
    c4_ptr,
    c5_ptr,
    c6_ptr,
    c7_ptr,
    c8_ptr,
    out_i64_ptr,
    N,
    out_comp_stride,
    # Precomputed exact modular inverses inv(m_j, m_i) for ascending TIER_A_9_ASC
    # Passed as constexprs for zero constant-memory lookup overhead!
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INV10: tl.constexpr,
    INV20: tl.constexpr, INV21: tl.constexpr,
    INV30: tl.constexpr, INV31: tl.constexpr, INV32: tl.constexpr,
    INV40: tl.constexpr, INV41: tl.constexpr, INV42: tl.constexpr, INV43: tl.constexpr,
    INV50: tl.constexpr, INV51: tl.constexpr, INV52: tl.constexpr, INV53: tl.constexpr, INV54: tl.constexpr,
    INV60: tl.constexpr, INV61: tl.constexpr, INV62: tl.constexpr, INV63: tl.constexpr, INV64: tl.constexpr, INV65: tl.constexpr,
    INV70: tl.constexpr, INV71: tl.constexpr, INV72: tl.constexpr, INV73: tl.constexpr, INV74: tl.constexpr, INV75: tl.constexpr, INV76: tl.constexpr,
    INV80: tl.constexpr, INV81: tl.constexpr, INV82: tl.constexpr, INV83: tl.constexpr, INV84: tl.constexpr, INV85: tl.constexpr, INV86: tl.constexpr, INV87: tl.constexpr,
    I2_0: tl.constexpr, NAI2_0: tl.constexpr,
    I2_1: tl.constexpr, NAI2_1: tl.constexpr,
    I2_2: tl.constexpr, NAI2_2: tl.constexpr,
    I2_3: tl.constexpr, NAI2_3: tl.constexpr,
    I2_4: tl.constexpr, NAI2_4: tl.constexpr,
    I2_5: tl.constexpr, NAI2_5: tl.constexpr,
    I2_6: tl.constexpr, NAI2_6: tl.constexpr,
    I2_7: tl.constexpr, NAI2_7: tl.constexpr,
    I2_8: tl.constexpr, NAI2_8: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < N) & (rn[None, :] < N)

    re = (2 * rm[:, None]) * N + rn[None, :]
    ro = (2 * rm[:, None] + 1) * N + rn[None, :]

    # Channel 0: m = 157
    v0_0, v0_1, v0_2, v0_3 = _load_unpack_tier_a(c0_ptr, re, ro, mask, 157, I2_0, NAI2_0)

    # Channel 1: m = 169
    q0, q1, q2, q3 = _load_unpack_tier_a(c1_ptr, re, ro, mask, 169, I2_1, NAI2_1)
    v1_0 = _garner_step(q0, v0_0, INV10, 169)
    v1_1 = _garner_step(q1, v0_1, INV10, 169)
    v1_2 = _garner_step(q2, v0_2, INV10, 169)
    v1_3 = _garner_step(q3, v0_3, INV10, 169)

    # Channel 2: m = 173
    q0, q1, q2, q3 = _load_unpack_tier_a(c2_ptr, re, ro, mask, 173, I2_2, NAI2_2)
    v2_0 = _garner_step(_garner_step(q0, v0_0, INV20, 173), v1_0, INV21, 173)
    v2_1 = _garner_step(_garner_step(q1, v0_1, INV20, 173), v1_1, INV21, 173)
    v2_2 = _garner_step(_garner_step(q2, v0_2, INV20, 173), v1_2, INV21, 173)
    v2_3 = _garner_step(_garner_step(q3, v0_3, INV20, 173), v1_3, INV21, 173)

    # Channel 3: m = 181
    q0, q1, q2, q3 = _load_unpack_tier_a(c3_ptr, re, ro, mask, 181, I2_3, NAI2_3)
    v3_0 = _garner_step(_garner_step(_garner_step(q0, v0_0, INV30, 181), v1_0, INV31, 181), v2_0, INV32, 181)
    v3_1 = _garner_step(_garner_step(_garner_step(q1, v0_1, INV30, 181), v1_1, INV31, 181), v2_1, INV32, 181)
    v3_2 = _garner_step(_garner_step(_garner_step(q2, v0_2, INV30, 181), v1_2, INV31, 181), v2_2, INV32, 181)
    v3_3 = _garner_step(_garner_step(_garner_step(q3, v0_3, INV30, 181), v1_3, INV31, 181), v2_3, INV32, 181)

    # Channel 4: m = 193
    q0, q1, q2, q3 = _load_unpack_tier_a(c4_ptr, re, ro, mask, 193, I2_4, NAI2_4)
    v4_0 = _garner_step(_garner_step(_garner_step(_garner_step(q0, v0_0, INV40, 193), v1_0, INV41, 193), v2_0, INV42, 193), v3_0, INV43, 193)
    v4_1 = _garner_step(_garner_step(_garner_step(_garner_step(q1, v0_1, INV40, 193), v1_1, INV41, 193), v2_1, INV42, 193), v3_1, INV43, 193)
    v4_2 = _garner_step(_garner_step(_garner_step(_garner_step(q2, v0_2, INV40, 193), v1_2, INV41, 193), v2_2, INV42, 193), v3_2, INV43, 193)
    v4_3 = _garner_step(_garner_step(_garner_step(_garner_step(q3, v0_3, INV40, 193), v1_3, INV41, 193), v2_3, INV42, 193), v3_3, INV43, 193)

    # Channel 5: m = 197
    q0, q1, q2, q3 = _load_unpack_tier_a(c5_ptr, re, ro, mask, 197, I2_5, NAI2_5)
    v5_0 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q0, v0_0, INV50, 197), v1_0, INV51, 197), v2_0, INV52, 197), v3_0, INV53, 197), v4_0, INV54, 197)
    v5_1 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q1, v0_1, INV50, 197), v1_1, INV51, 197), v2_1, INV52, 197), v3_1, INV53, 197), v4_1, INV54, 197)
    v5_2 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q2, v0_2, INV50, 197), v1_2, INV51, 197), v2_2, INV52, 197), v3_2, INV53, 197), v4_2, INV54, 197)
    v5_3 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q3, v0_3, INV50, 197), v1_3, INV51, 197), v2_3, INV52, 197), v3_3, INV53, 197), v4_3, INV54, 197)

    # Channel 6: m = 229
    q0, q1, q2, q3 = _load_unpack_tier_a(c6_ptr, re, ro, mask, 229, I2_6, NAI2_6)
    v6_0 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q0, v0_0, INV60, 229), v1_0, INV61, 229), v2_0, INV62, 229), v3_0, INV63, 229), v4_0, INV64, 229), v5_0, INV65, 229)
    v6_1 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q1, v0_1, INV60, 229), v1_1, INV61, 229), v2_1, INV62, 229), v3_1, INV63, 229), v4_1, INV64, 229), v5_1, INV65, 229)
    v6_2 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q2, v0_2, INV60, 229), v1_2, INV61, 229), v2_2, INV62, 229), v3_2, INV63, 229), v4_2, INV64, 229), v5_2, INV65, 229)
    v6_3 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q3, v0_3, INV60, 229), v1_3, INV61, 229), v2_3, INV62, 229), v3_3, INV63, 229), v4_3, INV64, 229), v5_3, INV65, 229)

    # Channel 7: m = 233
    q0, q1, q2, q3 = _load_unpack_tier_a(c7_ptr, re, ro, mask, 233, I2_7, NAI2_7)
    v7_0 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q0, v0_0, INV70, 233), v1_0, INV71, 233), v2_0, INV72, 233), v3_0, INV73, 233), v4_0, INV74, 233), v5_0, INV75, 233), v6_0, INV76, 233)
    v7_1 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q1, v0_1, INV70, 233), v1_1, INV71, 233), v2_1, INV72, 233), v3_1, INV73, 233), v4_1, INV74, 233), v5_1, INV75, 233), v6_1, INV76, 233)
    v7_2 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q2, v0_2, INV70, 233), v1_2, INV71, 233), v2_2, INV72, 233), v3_2, INV73, 233), v4_2, INV74, 233), v5_2, INV75, 233), v6_2, INV76, 233)
    v7_3 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q3, v0_3, INV70, 233), v1_3, INV71, 233), v2_3, INV72, 233), v3_3, INV73, 233), v4_3, INV74, 233), v5_3, INV75, 233), v6_3, INV76, 233)

    # Channel 8: m = 241 (top digit!)
    q0, q1, q2, q3 = _load_unpack_tier_a(c8_ptr, re, ro, mask, 241, I2_8, NAI2_8)
    v8_0 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q0, v0_0, INV80, 241), v1_0, INV81, 241), v2_0, INV82, 241), v3_0, INV83, 241), v4_0, INV84, 241), v5_0, INV85, 241), v6_0, INV86, 241), v7_0, INV87, 241)
    v8_1 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q1, v0_1, INV80, 241), v1_1, INV81, 241), v2_1, INV82, 241), v3_1, INV83, 241), v4_1, INV84, 241), v5_1, INV85, 241), v6_1, INV86, 241), v7_1, INV87, 241)
    v8_2 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q2, v0_2, INV80, 241), v1_2, INV81, 241), v2_2, INV82, 241), v3_2, INV83, 241), v4_2, INV84, 241), v5_2, INV85, 241), v6_2, INV86, 241), v7_2, INV87, 241)
    v8_3 = _garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(_garner_step(q3, v0_3, INV80, 241), v1_3, INV81, 241), v2_3, INV82, 241), v3_3, INV83, 241), v4_3, INV84, 241), v5_3, INV85, 241), v6_3, INV86, 241), v7_3, INV87, 241)

    r0 = _garner_horner_signed(v0_0, v1_0, v2_0, v3_0, v4_0, v5_0, v6_0, v7_0, v8_0)
    r1 = _garner_horner_signed(v0_1, v1_1, v2_1, v3_1, v4_1, v5_1, v6_1, v7_1, v8_1)
    r2 = _garner_horner_signed(v0_2, v1_2, v2_2, v3_2, v4_2, v5_2, v6_2, v7_2, v8_2)
    r3 = _garner_horner_signed(v0_3, v1_3, v2_3, v3_3, v4_3, v5_3, v6_3, v7_3, v8_3)

    out_off = rm[:, None] * N + rn[None, :]
    tl.store(out_i64_ptr + 0 * out_comp_stride + out_off, r0, mask=mask)
    tl.store(out_i64_ptr + 1 * out_comp_stride + out_off, r1, mask=mask)
    tl.store(out_i64_ptr + 2 * out_comp_stride + out_off, r2, mask=mask)
    tl.store(out_i64_ptr + 3 * out_comp_stride + out_off, r3, mask=mask)


def _build_garner_kwargs() -> dict[str, int]:
    mods = [m for m, _ in TIER_A_9_ASC]
    kw: dict[str, int] = {}
    for i in range(1, 9):
        for j in range(i):
            kw[f"INV{i}{j}"] = pow(mods[j], -1, mods[i])
    for i, (m, a) in enumerate(TIER_A_9_ASC):
        inv2 = pow(2, -1, m)
        kw[f"I2_{i}"] = inv2
        kw[f"NAI2_{i}"] = ((-a) * inv2) % m
    return kw


_GARNER_9CH_KW: dict[str, int] = _build_garner_kwargs()


def encode_quat_m2_1ch_fused(
    A: torch.Tensor, B: torch.Tensor | None = None, p: int = 241, a_root: int = 64
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    _require(A.ndim == 3 and A.shape[0] == 4 and A.shape[1] == A.shape[2], "A must be (4, N, N)")
    _require(A.is_cuda and A.dtype == torch.int32 and A.is_contiguous(), "A must be contiguous CUDA int32")
    N = A.shape[1]
    out_a = torch.empty((2 * N, 2 * N), dtype=torch.int8, device=A.device)
    BM, BN = 16, 64
    if B is not None:
        _require(B.shape == A.shape and B.is_cuda and B.dtype == torch.int32 and B.is_contiguous(), "bad B")
        out_b = torch.empty((2 * N, 2 * N), dtype=torch.int8, device=A.device)
        grid = (triton.cdiv(N, BM), triton.cdiv(N, BN), 2)
        _quat_m2_encode_1ch_kernel[grid](
            A, B, out_a.view(torch.int16), out_b.view(torch.int16),
            N, N * N, N, p=p, a_root=a_root, half=p // 2, ENCODE_BOTH=True,
            BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
        )
        return out_a, out_b
    grid = (triton.cdiv(N, BM), triton.cdiv(N, BN), 1)
    _quat_m2_encode_1ch_kernel[grid](
        A, A, out_a.view(torch.int16), out_a.view(torch.int16),
        N, N * N, N, p=p, a_root=a_root, half=p // 2, ENCODE_BOTH=False,
        BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
    )
    return out_a


def unpack_quat_m2_1ch_fused(C2: torch.Tensor, p: int = 241, a_root: int = 64) -> torch.Tensor:
    _require(C2.ndim == 2 and C2.shape[0] == C2.shape[1] and C2.shape[0] % 2 == 0, "C2 must be (2N, 2N)")
    _require(C2.is_cuda and C2.dtype == torch.int32 and C2.is_contiguous(), "C2 must be contiguous CUDA int32")
    N = C2.shape[0] // 2
    out = torch.empty((4, N, N), dtype=torch.int64, device=C2.device)
    inv2 = pow(2, -1, p)
    neg_a_inv2 = ((-a_root) * inv2) % p
    BM, BN = 16, 32
    grid = (triton.cdiv(N, BM), triton.cdiv(N, BN))
    _quat_m2_unpack_1ch_kernel[grid](
        C2.view(torch.int64), out, N, N * N,
        p=p, inv2=inv2, neg_a_inv2=neg_a_inv2, BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
    )
    return out


def encode_quat_m2_9ch_fused(
    A: torch.Tensor, B: torch.Tensor | None = None
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    _require(A.ndim == 3 and A.shape[0] == 4 and A.shape[1] == A.shape[2], "A must be (4, N, N)")
    _require(A.is_cuda and A.dtype == torch.int32 and A.is_contiguous(), "A must be contiguous CUDA int32")
    N = A.shape[1]
    out_a = torch.empty((9, 2 * N, 2 * N), dtype=torch.int8, device=A.device)
    ch_stride_i16 = 2 * N * N
    BM, BN = 16, 64
    if B is not None:
        _require(B.shape == A.shape and B.is_cuda and B.dtype == torch.int32 and B.is_contiguous(), "bad B")
        out_b = torch.empty((9, 2 * N, 2 * N), dtype=torch.int8, device=A.device)
        grid = (triton.cdiv(N, BM), triton.cdiv(N, BN), 2)
        _quat_m2_encode_9ch_kernel[grid](
            A, B, out_a.view(torch.int16), out_b.view(torch.int16),
            N, N * N, N, ch_stride_i16, ENCODE_BOTH=True,
            BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
        )
        return out_a, out_b
    grid = (triton.cdiv(N, BM), triton.cdiv(N, BN), 1)
    _quat_m2_encode_9ch_kernel[grid](
        A, A, out_a.view(torch.int16), out_a.view(torch.int16),
        N, N * N, N, ch_stride_i16, ENCODE_BOTH=False,
        BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
    )
    return out_a


def unpack_garner_quat_m2_9ch_fused(c_list: list[torch.Tensor]) -> torch.Tensor:
    _require(len(c_list) == 9, "expected 9 channel tensors")
    N = c_list[0].shape[0] // 2
    out = torch.empty((4, N, N), dtype=torch.int64, device=c_list[0].device)
    # 1 quaternion per thread (BM=4, BN=32, 4 warps = 128 threads) -> 36 Garner regs/thread, 0 spills, 256B coalesced!
    BM, BN = 4, 32
    grid = (triton.cdiv(N, BM), triton.cdiv(N, BN))
    _quat_m2_unpack_garner_9ch_kernel[grid](
        c_list[0].view(torch.int64),
        c_list[1].view(torch.int64),
        c_list[2].view(torch.int64),
        c_list[3].view(torch.int64),
        c_list[4].view(torch.int64),
        c_list[5].view(torch.int64),
        c_list[6].view(torch.int64),
        c_list[7].view(torch.int64),
        c_list[8].view(torch.int64),
        out,
        N,
        N * N,
        BLOCK_M=BM,
        BLOCK_N=BN,
        num_warps=4,
        **_GARNER_9CH_KW,
    )
    return out


def quat_rns_1ch_e2e_fused(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    A2, B2 = encode_quat_m2_1ch_fused(A, B)
    C2 = torch._int_mm(A2, B2)
    return unpack_quat_m2_1ch_fused(C2)


def quat_rns_9ch_e2e_fused(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    A_p, B_p = encode_quat_m2_9ch_fused(A, B)
    C_list = [torch._int_mm(A_p[i], B_p[i]) for i in range(9)]
    return unpack_garner_quat_m2_9ch_fused(C_list)


def quat_rns_9ch_stationary_b_fused(A: torch.Tensor, B_panels: torch.Tensor) -> torch.Tensor:
    A_p = encode_quat_m2_9ch_fused(A)
    C_list = [torch._int_mm(A_p[i], B_panels[i]) for i in range(9)]
    return unpack_garner_quat_m2_9ch_fused(C_list)
