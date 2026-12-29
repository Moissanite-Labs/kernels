# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Triton W4A16 GEMV (M=1..8) + G6 Split-K (M>=16) comparison baseline.

Tailored to exact Dory 2.0 4B group-128 uint32-packed INT4 weights for head-to-head
benchmarking against our clean-room sm_86 CUDA C++ kernel (dory2_w4a16_gemv_sm86.cu).
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
import triton
import triton.language as tl

from dory2_w4a16 import GROUP_SIZE, PackedW4Weight


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@triton.jit
def _w4a16_gemv_triton_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    zp_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_qwn,
    stride_scn,
    stride_ym,
    HAS_ZEROS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must be multiple of 128; we use 128 (exact 1 group)
):
    """1-pass Triton W4A16 GEMV for small M (1..8), streaming 128-element groups along K."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m >= M:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_w = tl.arange(0, BLOCK_K // 8)  # 16 uint32 words per group of 128

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    num_groups = K // 128

    for g in range(0, num_groups):
        k_base = g * 128
        sc = tl.load(sc_ptr + offs_n * stride_scn + g, mask=mask_n, other=0.0).to(tl.float32)
        if HAS_ZEROS:
            zp = tl.load(zp_ptr + offs_n * stride_scn + g, mask=mask_n, other=8.0).to(tl.float32)
        else:
            zp = 8.0

        # Load 16 uint32 words per row: [BLOCK_N, 16]
        qw = tl.load(
            qw_ptr + offs_n[:, None] * stride_qwn + (g * 16 + offs_w[None, :]),
            mask=mask_n[:, None],
            other=0,
        )

        # Accumulate 8 nibbles across the 16 words cleanly
        dot_q = tl.zeros((BLOCK_N,), dtype=tl.float32)
        sum_x = tl.zeros((), dtype=tl.float32)
        for nib in tl.static_range(0, 8):
            x_idx = k_base + offs_w * 8 + nib
            xv = tl.load(x_ptr + pid_m * stride_xm + x_idx).to(tl.float32)  # [16]
            qv = ((qw >> (4 * nib)) & 0xF).to(tl.float32)                   # [BLOCK_N, 16]
            dot_q += tl.sum(qv * xv[None, :], axis=1)
            sum_x += tl.sum(xv, axis=0)

        acc += sc * (dot_q - zp * sum_x)

    tl.store(y_ptr + pid_m * stride_ym + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _w4a16_g6_splitk_triton_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    zp_ptr,
    ws_ptr,
    M,
    N,
    K,
    SPLIT_K,
    stride_xm,
    stride_qwn,
    stride_scn,
    HAS_ZEROS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """G6 Split-K Triton W4A16 tiled GEMM stage-1 (writes deterministic FP32 partial [SPLIT_K, M, N])."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_sk = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    total_groups = K // 128
    g_start = (total_groups * pid_sk) // SPLIT_K
    g_end = (total_groups * (pid_sk + 1)) // SPLIT_K

    offs_w = tl.arange(0, 16)  # 16 uint32 words = 128 INT4 weights
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        k_base = g * 128
        sc = tl.load(sc_ptr + offs_n * stride_scn + g, mask=mask_n, other=0.0).to(tl.float32)
        if HAS_ZEROS:
            zp = tl.load(zp_ptr + offs_n * stride_scn + g, mask=mask_n, other=8.0).to(tl.float32)[:, None]
        else:
            zp = 8.0
        qw = tl.load(
            qw_ptr + offs_n[:, None] * stride_qwn + (g * 16 + offs_w[None, :]),
            mask=mask_n[:, None],
            other=0,
        )
        # Dequantize 8 nibble slices of size [BLOCK_N, 16] and accumulate via tl.dot([BM, 16], [16, BN])
        for nib in tl.static_range(0, 8):
            x_idx = k_base + offs_w * 8 + nib
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + x_idx[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float16)  # [BM, 16]
            w_tile = (((qw >> (4 * nib)) & 0xF).to(tl.float32) - zp) * sc[:, None]  # [BN, 16]
            acc = tl.dot(x_tile, tl.trans(w_tile.to(tl.float16)), acc)

    ws_base = pid_sk * M * N
    tl.store(
        ws_ptr + ws_base + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def triton_w4a16_linear(
    x: torch.Tensor,
    pw: PackedW4Weight,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    split_k: int = 0,
) -> torch.Tensor:
    """Clean-room Triton W4A16 linear baseline (supports M=1..8 GEMV & M>=16 G6 Split-K)."""
    _require(x.is_cuda and pw.qweight.is_cuda, "Inputs must be CUDA tensors")
    _require(x.ndim == 2 and x.is_contiguous(), "X must be contiguous 2D [M, K]")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = pw.out_features
    _require(k == pw.in_features and k % GROUP_SIZE == 0, "Invalid K dimension")
    has_zeros = pw.zeros is not None
    zp_tensor = pw.zeros if has_zeros else pw.scales  # unused dummy ptr when HAS_ZEROS=False

    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)

    if m <= 8:
        block_n = 32 if n >= 512 else 16
        grid = (triton.cdiv(n, block_n), m)
        _w4a16_gemv_triton_kernel[grid](
            x,
            pw.qweight,
            pw.scales,
            zp_tensor,
            out,
            m,
            n,
            k,
            x.stride(0),
            pw.qweight.stride(0),
            pw.scales.stride(0),
            out.stride(0),
            HAS_ZEROS=has_zeros,
            BLOCK_N=block_n,
            BLOCK_K=GROUP_SIZE,
            num_warps=4,
        )
        return out

    # M >= 9 (G6 Split-K path)
    block_m = 16
    block_n = 32
    total_groups = k // GROUP_SIZE
    sk = split_k if split_k > 0 else (4 if total_groups >= 4 and (triton.cdiv(n, block_n) * triton.cdiv(m, block_m)) < 96 else 2)
    sk = max(1, min(sk, total_groups))
    needed = sk * m * n
    if workspace is None or workspace.numel() < needed:
        ws = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
    else:
        ws = workspace[:needed].view(sk, m, n)

    grid = (triton.cdiv(n, block_n), triton.cdiv(m, block_m), sk)
    _w4a16_g6_splitk_triton_kernel[grid](
        x,
        pw.qweight,
        pw.scales,
        zp_tensor,
        ws,
        m,
        n,
        k,
        sk,
        x.stride(0),
        pw.qweight.stride(0),
        pw.scales.stride(0),
        HAS_ZEROS=has_zeros,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    out.copy_(ws.sum(dim=0).to(x.dtype))
    return out
