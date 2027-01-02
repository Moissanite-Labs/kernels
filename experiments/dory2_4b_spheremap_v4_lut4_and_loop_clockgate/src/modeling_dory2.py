# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Standalone Hugging Face auto_map modeling implementation derived cleanly under Apache-2.0
# from https://github.com/NVIDIA-NeMo/Automodel/pull/5448 and https://github.com/vllm-project/vllm/pull/69214, extended with
# last_loop KV caching, zero-KV-overhead Analytic KV Gauge Repair, 10-state loop-conditioning
# precomputation, fused Triton GDP recurrence, and CrystalSpec W4A16/W8A16 inference layers.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone Hugging Face ``auto_map`` model for NVIDIA Nemotron Dory 2.0 4B."""

# Modified for fixed-address decode replay with a device-side cursor.
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

try:
    from .configuration_dory2 import Dory2Config
except ImportError:
    from configuration_dory2 import Dory2Config

_L2_EPS = 1e-6
_W4_LEVELS = 7
_BN_GEMV = 128


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Triton kernels (lazy import; pure-PyTorch reference always available)
# ---------------------------------------------------------------------------

_TRITON_GDP_KERNEL = None
_TRITON_W4_KERNELS = None


def _get_triton_gdp_kernel():
    global _TRITON_GDP_KERNEL
    if _TRITON_GDP_KERNEL is not None:
        return _TRITON_GDP_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _gdp_recur_fwd(
        Q_ptr,
        K_ptr,
        V_ptr,
        DEC_ptr,
        BETA_ptr,
        INIT_ptr,
        OUT_ptr,
        FINAL_ptr,
        T,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kt,
        stride_km,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vt,
        stride_vm,
        stride_vh,
        stride_vd,
        stride_db,
        stride_dt,
        stride_dh,
        stride_bb,
        stride_bt,
        stride_bm,
        stride_bh,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_sv,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        GROUPS: tl.constexpr,
        M_STEPS: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        HAS_INIT: tl.constexpr,
        OUT_FINAL: tl.constexpr,
    ):
        b = tl.program_id(0)
        hv = tl.program_id(1)
        hk = hv // GROUPS
        ok = tl.arange(0, DK)
        ov = tl.arange(0, DV)

        if HAS_INIT:
            s_ptrs = INIT_ptr + b * stride_sb + hv * stride_sh + ok[:, None] * stride_sk + ov[None, :] * stride_sv
            state = tl.load(s_ptrs).to(tl.float32)
        else:
            state = tl.zeros((DK, DV), dtype=tl.float32)

        for t in range(0, T):
            dec = tl.load(DEC_ptr + b * stride_db + t * stride_dt + hv * stride_dh).to(tl.float32)
            state = state * dec
            for step in tl.static_range(M_STEPS):
                k_vec = tl.load(
                    K_ptr + b * stride_kb + t * stride_kt + step * stride_km + hk * stride_kh + ok * stride_kd
                ).to(tl.float32)
                v_vec = tl.load(
                    V_ptr + b * stride_vb + t * stride_vt + step * stride_vm + hv * stride_vh + ov * stride_vd
                ).to(tl.float32)
                bt = tl.load(
                    BETA_ptr + b * stride_bb + t * stride_bt + step * stride_bm + hv * stride_bh
                ).to(tl.float32)
                sk = tl.sum(state * k_vec[:, None], axis=0)
                err = (v_vec - sk) * bt
                state = state + k_vec[:, None] * err[None, :]
            q_vec = tl.load(Q_ptr + b * stride_qb + t * stride_qt + hk * stride_qh + ok * stride_qd).to(tl.float32)
            out_vec = tl.sum(state * q_vec[:, None], axis=0)
            tl.store(
                OUT_ptr + b * stride_ob + t * stride_ot + hv * stride_oh + ov * stride_od,
                out_vec,
            )

        if OUT_FINAL:
            f_ptrs = FINAL_ptr + b * stride_sb + hv * stride_sh + ok[:, None] * stride_sk + ov[None, :] * stride_sv
            tl.store(f_ptrs, state)

    _TRITON_GDP_KERNEL = _gdp_recur_fwd
    return _TRITON_GDP_KERNEL


def _get_triton_w4_kernels():
    global _TRITON_W4_KERNELS
    if _TRITON_W4_KERNELS is not None:
        return _TRITON_W4_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _w4_gemv(X, W, S, Part, D: tl.constexpr, N: tl.constexpr, SPLIT: tl.constexpr):
        split = tl.program_id(1)
        col = tl.program_id(0) * 128 + tl.arange(0, 16)
        word = tl.program_id(0) * 16 + tl.arange(0, 16)
        acc0 = tl.zeros((16, 16), dtype=tl.float32)
        acc1 = tl.zeros((16, 16), dtype=tl.float32)
        acc2 = tl.zeros((16, 16), dtype=tl.float32)
        acc3 = tl.zeros((16, 16), dtype=tl.float32)
        acc4 = tl.zeros((16, 16), dtype=tl.float32)
        acc5 = tl.zeros((16, 16), dtype=tl.float32)
        acc6 = tl.zeros((16, 16), dtype=tl.float32)
        acc7 = tl.zeros((16, 16), dtype=tl.float32)
        for start in range(split * 16, D, 16 * SPLIT):
            k = start + tl.arange(0, 16)
            a = tl.load(X + k).to(tl.float32)
            ptr = S + (start // 128) * N + col[None, :]
            w = tl.load(W + k[:, None] * (N // 8) + word[None, :])
            bits0 = (((w >> 0) & 15) | 0x6400).to(tl.uint16)
            q0 = (bits0.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc0 += a[:, None] * (q0 * tl.load(ptr + 0)).to(tl.float32)
            bits1 = (((w >> 4) & 15) | 0x6400).to(tl.uint16)
            q1 = (bits1.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc1 += a[:, None] * (q1 * tl.load(ptr + 16)).to(tl.float32)
            bits2 = (((w >> 8) & 15) | 0x6400).to(tl.uint16)
            q2 = (bits2.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc2 += a[:, None] * (q2 * tl.load(ptr + 32)).to(tl.float32)
            bits3 = (((w >> 12) & 15) | 0x6400).to(tl.uint16)
            q3 = (bits3.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc3 += a[:, None] * (q3 * tl.load(ptr + 48)).to(tl.float32)
            bits4 = (((w >> 16) & 15) | 0x6400).to(tl.uint16)
            q4 = (bits4.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc4 += a[:, None] * (q4 * tl.load(ptr + 64)).to(tl.float32)
            bits5 = (((w >> 20) & 15) | 0x6400).to(tl.uint16)
            q5 = (bits5.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc5 += a[:, None] * (q5 * tl.load(ptr + 80)).to(tl.float32)
            bits6 = (((w >> 24) & 15) | 0x6400).to(tl.uint16)
            q6 = (bits6.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc6 += a[:, None] * (q6 * tl.load(ptr + 96)).to(tl.float32)
            bits7 = (((w >> 28) & 15) | 0x6400).to(tl.uint16)
            q7 = (bits7.to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            acc7 += a[:, None] * (q7 * tl.load(ptr + 112)).to(tl.float32)
        tl.store(Part + split * N + col + 0, tl.sum(acc0, 0))
        tl.store(Part + split * N + col + 16, tl.sum(acc1, 0))
        tl.store(Part + split * N + col + 32, tl.sum(acc2, 0))
        tl.store(Part + split * N + col + 48, tl.sum(acc3, 0))
        tl.store(Part + split * N + col + 64, tl.sum(acc4, 0))
        tl.store(Part + split * N + col + 80, tl.sum(acc5, 0))
        tl.store(Part + split * N + col + 96, tl.sum(acc6, 0))
        tl.store(Part + split * N + col + 112, tl.sum(acc7, 0))

    @triton.jit
    def _w4_gemm(
        X,
        W,
        S,
        Part,
        D: tl.constexpr,
        N: tl.constexpr,
        B: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT: tl.constexpr,
    ):
        split = tl.program_id(1)
        col = tl.program_id(0) * BN + tl.arange(0, BN)
        word = tl.program_id(0) * (BN // 8) + tl.arange(0, BN // 8)
        m = tl.arange(0, BM)
        shifts = (tl.arange(0, 8) * 4).to(tl.uint32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for start in range(split * BK, D, BK * SPLIT):
            k = start + tl.arange(0, BK)
            packed = tl.load(W + k[:, None] * (N // 8) + word[None, :])
            code = (packed[:, None, :] >> shifts[None, :, None]) & 15
            code = tl.reshape(code, (BK, BN))
            q = ((code | 0x6400).to(tl.uint16).to(tl.float16, bitcast=True) - 1031.0).to(tl.float16)
            scale = tl.load(S + (start // 128) * N + col)[None, :]
            w = (q * scale).to(tl.float16)
            a = tl.load(X + m[:, None] * D + k[None, :], m[:, None] < B, 0.0)
            acc = tl.dot(a, w, acc)
        tl.store(Part + (split * B + m[:, None]) * N + col[None, :], acc, m[:, None] < B)

    @triton.jit
    def _w4_reduce(Part, Y, SIZE: tl.constexpr, SPLIT: tl.constexpr, SPLIT_POW2: tl.constexpr):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        s = tl.arange(0, SPLIT_POW2)
        m = (s[:, None] < SPLIT) & (i[None, :] < SIZE)
        tl.store(Y + i, tl.sum(tl.load(Part + s[:, None] * SIZE + i[None, :], m, 0.0), 0), i < SIZE)

    _TRITON_W4_KERNELS = (_w4_gemv, _w4_gemm, _w4_reduce)
    return _TRITON_W4_KERNELS


def _sm86_optimal_split(n_tiles: int, sm_count: int = 48) -> int:
    """Choose a clean split-K factor saturating GPU SMs with minimal wave tail."""
    if n_tiles >= sm_count:
        return 1
    best_s = 1
    best_cost = float("inf")
    for s in range(1, 17):
        blocks = n_tiles * s
        waves = (blocks + sm_count - 1) // sm_count
        cost = (waves / float(s)) * (1.0 + 0.02 * (s - 1))
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return best_s


# ---------------------------------------------------------------------------
# CrystalSpec W4A16_g128 / W8A16_g128 Quantized Modules
# ---------------------------------------------------------------------------


def pack_w4_striped(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack int8 codes ``[N, K]`` in ``[-7, 7]`` + fp16 scales ``[N, K//128]`` into V5 striped uint32.

    Returns ``(w_striped_int32 [K, N//8], scales_kn fp16 [K//128, N])``. Stored as ``int32`` for
    universal safetensors serialization; reinterpreted via ``.view(torch.uint32)`` at runtime.
    """
    _require(codes.dim() == 2 and scales.dim() == 2, "pack_w4_striped: expected 2-D codes and scales")
    n, k = codes.shape
    _require(k % 128 == 0 and n % _BN_GEMV == 0, f"pack_w4_striped: N={n}, K={k} must be %128")
    _require(scales.shape == (n, k // 128), "pack_w4_striped: scales shape mismatch")
    if bool((codes < -_W4_LEVELS).any() or (codes > _W4_LEVELS).any()):
        raise ValueError("pack_w4_striped: codes outside [-7, 7]")
    c = (codes.to(torch.int64) + _W4_LEVELS).transpose(0, 1).contiguous()  # [K, N]
    words = torch.zeros(k, n // 8, dtype=torch.int64, device=codes.device)
    for j in range(8):
        words |= c[:, j::8] << (4 * j)
    w_u32 = words.to(torch.int32).view(torch.uint32)
    raw = w_u32.view(torch.uint8).view(k, -1, 64)
    q = torch.stack((raw & 15, raw >> 4), dim=-1).view(k, -1, 8, 16)
    t = q.transpose(-1, -2).reshape(k, n // 2, 2)
    striped_i32 = (t[:, :, 0] | (t[:, :, 1] << 4)).contiguous().view(torch.int32)
    scales_kn = scales.transpose(0, 1).to(torch.float16).contiguous()
    return striped_i32, scales_kn


def unpack_w4_striped(w_striped: torch.Tensor, n: int) -> torch.Tensor:
    """Exact inverse of :func:`pack_w4_striped` -> int8 codes ``[N, K]`` in ``[-7, 7]``."""
    w_i64 = w_striped.view(torch.uint32).to(torch.int64)
    k = w_i64.shape[0]
    wi = torch.arange(n // 8, device=w_i64.device)
    base = (wi // 16) * _BN_GEMV + (wi % 16)
    cols = torch.empty(k, n, dtype=torch.int64, device=w_i64.device)
    for j in range(8):
        cols[:, base + 16 * j] = (w_i64 >> (4 * j)) & 15
    return (cols - _W4_LEVELS).transpose(0, 1).to(torch.int8).contiguous()


class CrystalSpecW4Linear(nn.Module):
    """Packed V5-striped W4A16_g128 linear layer with Triton GEMV/GEMM + CPU fallback."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False) -> None:
        super().__init__()
        _require(in_features % 128 == 0 and out_features % _BN_GEMV == 0, "CrystalSpecW4Linear: dims must be %128")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("w_striped", torch.zeros(in_features, out_features // 8, dtype=torch.int32))
        self.register_buffer("scales", torch.ones(in_features // 128, out_features, dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None
        self._split_cache: int | None = None

    def _split(self) -> int:
        if self._split_cache is None:
            sm_count = 48
            if self.w_striped.is_cuda:
                sm_count = torch.cuda.get_device_properties(self.w_striped.device).multi_processor_count
            self._split_cache = _sm86_optimal_split(self.out_features // _BN_GEMV, sm_count=sm_count)
        return self._split_cache

    def _triton_forward_2d(self, rows_f16: torch.Tensor) -> torch.Tensor:
        gemv, gemm, reduce_k = _get_triton_w4_kernels()
        b, d = rows_f16.shape
        n = self.out_features
        w_u32 = self.w_striped.view(torch.uint32)
        s = self.scales
        split = self._split() if b == 1 else 1
        out = rows_f16.new_empty((b, n))
        part = out if split == 1 else rows_f16.new_empty((split, b, n), dtype=torch.float32)
        if b == 1:
            gemv[(n // _BN_GEMV, split)](rows_f16, w_u32, s, part, d, n, split, num_warps=2, num_stages=2)
        else:
            bm = 16 if b <= 16 else 32
            gemm[(n // _BN_GEMV, split)](
                rows_f16, w_u32, s, part, d, n, b, bm, _BN_GEMV, 32, split, num_warps=4, num_stages=2
            )
        if split > 1:
            split_pow2 = 1 << (split - 1).bit_length()
            reduce_k[((b * n + 255) // 256,)](part, out, b * n, split, split_pow2, num_warps=2)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        rows = x.reshape(-1, self.in_features)
        if rows.is_cuda and rows.shape[0] > 0:
            rows_f16 = rows.to(torch.float16).contiguous()
            if rows_f16.shape[0] <= 32:
                y = self._triton_forward_2d(rows_f16)
            else:
                chunks = [self._triton_forward_2d(rows_f16[i : i + 32]) for i in range(0, rows_f16.shape[0], 32)]
                y = torch.cat(chunks, dim=0)
            y = y.to(orig_dtype)
        else:
            codes = unpack_w4_striped(self.w_striped, self.out_features)
            wq = codes.to(torch.float32) * self.scales.transpose(0, 1).to(torch.float32).repeat_interleave(128, dim=1)
            y = (rows.to(torch.float32) @ wq.transpose(0, 1)).to(orig_dtype)
        y = y.reshape(*orig_shape[:-1], self.out_features)
        if self.bias is not None:
            y = y + self.bias.to(orig_dtype)
        return y


class CrystalSpecW8Linear(nn.Module):
    """Symmetric per-group-128 INT8 linear layer (exact high-precision W8A16_g128)."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, has_bias: bool = False) -> None:
        super().__init__()
        _require(in_features % group_size == 0, "CrystalSpecW8Linear: in_features must be divisible by group_size")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.register_buffer("q_weight", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scales", torch.ones(out_features, in_features // group_size, dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    def _dequant_chunk(self, start: int, end: int, dtype: torch.dtype) -> torch.Tensor:
        q = self.q_weight[start:end].to(dtype)
        s = self.scales[start:end].to(dtype).repeat_interleave(self.group_size, dim=1)
        return q * s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        rows = x.reshape(-1, self.in_features)
        # Chunk huge vocab projections (e.g. lm_head 131072x3072) to keep peak VRAM tiny (<128 MiB).
        if self.out_features > 16384:
            chunk = 8192
            outs = []
            for s in range(0, self.out_features, chunk):
                e = min(s + chunk, self.out_features)
                w = self._dequant_chunk(s, e, rows.dtype)
                b = self.bias[s:e].to(rows.dtype) if self.bias is not None else None
                outs.append(F.linear(rows, w, b))
            y = torch.cat(outs, dim=-1)
        else:
            w = self._dequant_chunk(0, self.out_features, rows.dtype)
            b = self.bias.to(rows.dtype) if self.bias is not None else None
            y = F.linear(rows, w, b)
        return y.reshape(*orig_shape[:-1], self.out_features)


class CrystalSpecW8Embedding(nn.Module):
    """Symmetric per-group-128 INT8 embedding table (~390 MiB for 131072x3072 vs 768 MiB BF16)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, group_size: int = 128) -> None:
        super().__init__()
        _require(embedding_dim % group_size == 0, "CrystalSpecW8Embedding: embedding_dim must be % group_size")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.group_size = int(group_size)
        self.register_buffer("q_weight", torch.zeros(num_embeddings, embedding_dim, dtype=torch.int8))
        self.register_buffer("scales", torch.ones(num_embeddings, embedding_dim // group_size, dtype=torch.float16))
        self.output_dtype = torch.bfloat16

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = F.embedding(input_ids, self.q_weight).to(self.output_dtype)
        s = F.embedding(input_ids, self.scales).to(self.output_dtype).repeat_interleave(self.group_size, dim=-1)
        return q * s


# ---------------------------------------------------------------------------
# Core Dory 2.0 Mathematical Primitives (Bit-Exact Parity w/ Automodel#5448)
# ---------------------------------------------------------------------------


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + _L2_EPS)


def _sinusoidal(value: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=value.device, dtype=torch.float32) / half)
    args = value[:, None].float() * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _gdp_gates(
    a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    log_decay = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return log_decay, torch.sigmoid(b)


def _gated_group_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
) -> torch.Tensor:
    gated = x.float() * F.silu(gate.float())
    grouped = gated.view(*gated.shape[:-1], -1, group)
    grouped = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)
    return (grouped.view_as(gated) * weight.float()).to(x.dtype)


def causal_conv1d_ref(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv1d + SiLU on ``[B, T, C]`` with weight ``[C, W]`` (FP32 math)."""
    b, t, c = x.shape
    width = weight.shape[-1]
    taps = x.float()
    wf = weight.float()
    out = taps * wf[:, width - 1]
    for lag in range(1, width):
        if lag < t:
            out[:, lag:, :] = out[:, lag:, :] + taps[:, :-lag, :] * wf[:, width - 1 - lag]
    return F.silu(out).to(x.dtype)


def causal_conv1d_step(
    x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token causal conv1d + SiLU on ``x: [B, C]``, ``state: [B, C, W-1]``."""
    window = torch.cat((state, x.unsqueeze(-1)), dim=-1)
    out = F.silu((window.float() * weight.float()).sum(dim=-1)).to(x.dtype)
    return out, window[..., 1:].contiguous()


def gdp_recurrence_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact FP32 token-by-token reference GDP recurrence matching Automodel#5448.

    Shapes:
      query: ``[B, T, H_k, d_k]``
      key: ``[B, T, m, H_k, d_k]``
      value: ``[B, T, m, H_v, d_v]``
      log_decay: ``[B, T, H_v]`` (FP32)
      beta: ``[B, T, m, H_v]``
      initial_state: optional ``[B, H_v, d_k, d_v]`` (FP32)
    """
    b, t, hk, dk = query.shape
    m = key.shape[2]
    hv, dv = value.shape[3], value.shape[4]
    groups = hv // hk
    q = _l2_normalize(query.float()).repeat_interleave(groups, dim=2) * (dk**-0.5)
    k = _l2_normalize(key.float()).repeat_interleave(groups, dim=3)
    v = value.float()
    bf = beta.float()
    decay = log_decay.float().exp()
    if initial_state is None:
        state = q.new_zeros(b, hv, dk, dv)
    else:
        state = initial_state.float().clone()
    outs = []
    for step_t in range(t):
        state = state * decay[:, step_t, :, None, None]
        for s in range(m):
            ks = k[:, step_t, s]  # [B, hv, dk]
            vs = v[:, step_t, s]  # [B, hv, dv]
            bs = bf[:, step_t, s]  # [B, hv]
            err = vs - torch.einsum("bhk,bhkv->bhv", ks, state)
            state = state + torch.einsum("bhk,bhv->bhkv", ks, bs.unsqueeze(-1) * err)
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, step_t], state))
    out = torch.stack(outs, dim=1) if outs else value.new_zeros(b, 0, hv, dv, dtype=torch.float32)
    final = state if output_final_state else None
    return out.to(value.dtype), final


def gdp_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """GDP recurrence dispatching to fused Triton FP32 register kernel on CUDA when eligible."""
    b, t, hk, dk = query.shape
    m = key.shape[2]
    hv, dv = value.shape[3], value.shape[4]
    can_triton = (
        use_triton
        and query.is_cuda
        and t > 0
        and dk in (32, 64, 128)
        and dv in (16, 32, 64)
        and (hv % hk == 0)
    )
    if not can_triton:
        return gdp_recurrence_ref(
            query, key, value, log_decay, beta, initial_state=initial_state, output_final_state=output_final_state
        )

    kernel = _get_triton_gdp_kernel()
    q_norm = (_l2_normalize(query.float()) * (dk**-0.5)).contiguous()
    k_norm = _l2_normalize(key.float()).contiguous()
    v_f = value.float().contiguous()
    dec = log_decay.float().exp().contiguous()
    bf = beta.float().contiguous()
    out_f = torch.empty((b, t, hv, dv), device=query.device, dtype=torch.float32)
    has_init = initial_state is not None
    init_buf = initial_state.float().contiguous() if has_init else out_f
    final_buf = (
        torch.empty((b, hv, dk, dv), device=query.device, dtype=torch.float32) if output_final_state else out_f
    )
    s_sb, s_sh, s_sk, s_sv = (
        init_buf.stride()
        if has_init
        else (final_buf.stride() if output_final_state else (hv * dk * dv, dk * dv, dv, 1))
    )
    kernel[(b, hv)](
        q_norm,
        k_norm,
        v_f,
        dec,
        bf,
        init_buf,
        out_f,
        final_buf,
        t,
        *q_norm.stride(),
        *k_norm.stride(),
        *v_f.stride(),
        *dec.stride(),
        *bf.stride(),
        s_sb,
        s_sh,
        s_sk,
        s_sv,
        *out_f.stride(),
        GROUPS=hv // hk,
        M_STEPS=m,
        DK=dk,
        DV=dv,
        HAS_INIT=has_init,
        OUT_FINAL=output_final_state,
        num_warps=4,
    )
    return out_f.to(value.dtype), (final_buf if output_final_state else None)


# ---------------------------------------------------------------------------
# Generation Cache (Supports per_loop AND last_loop)
# ---------------------------------------------------------------------------


class Dory2Cache:
    """Generation cache for Dory 2.0 supporting both ``per_loop`` and ``last_loop`` KV modes.

    - GDP layers ALWAYS use per-loop slots ``layer_idx + loop * num_hidden_layers`` (state size
      is constant in context length).
    - Recurrent attention layers use ``layer_idx + loop * num_hidden_layers`` in ``per_loop`` mode
      and a SINGLE shared slot ``layer_idx`` in ``last_loop`` mode (holding strictly the committed
      final-loop KV pairs from previous tokens, achieving 1-loop KV memory at any ``num_loops``).
    """

    def __init__(self, kv_cache_mode: str = "per_loop") -> None:
        if kv_cache_mode not in ("per_loop", "last_loop"):
            raise ValueError(f"Unsupported kv_cache_mode: {kv_cache_mode!r}")
        self.kv_cache_mode = kv_cache_mode
        self.key_cache: dict[int, torch.Tensor] = {}
        self.value_cache: dict[int, torch.Tensor] = {}
        self.conv_states: dict[int, torch.Tensor] = {}
        self.recurrent_states: dict[int, torch.Tensor] = {}
        self.tokens: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.tokens

    def get_max_cache_shape(self) -> int | None:
        return None

    def __len__(self) -> int:
        return len(self.key_cache)

    def kv_bytes(self) -> int:
        total = 0
        for t in self.key_cache.values():
            total += t.numel() * t.element_size()
        for t in self.value_cache.values():
            total += t.numel() * t.element_size()
        return total

    def gdp_state_bytes(self) -> int:
        total = 0
        for t in self.conv_states.values():
            total += t.numel() * t.element_size()
        for t in self.recurrent_states.values():
            total += t.numel() * t.element_size()
        return total

    def update_per_loop_kv(
        self, slot: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "position"):
            self.key_cache[slot].index_copy_(2, self.position, key_states)
            self.value_cache[slot].index_copy_(2, self.position, value_states)
            return self.key_cache[slot], self.value_cache[slot]
        if slot not in self.key_cache:
            self.key_cache[slot] = key_states
            self.value_cache[slot] = value_states
        else:
            self.key_cache[slot] = torch.cat([self.key_cache[slot], key_states], dim=2)
            self.value_cache[slot] = torch.cat([self.value_cache[slot], value_states], dim=2)
        return self.key_cache[slot], self.value_cache[slot]

    def get_committed_kv(self, slot: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if slot not in self.key_cache or self.tokens == 0:
            return None, None
        return self.key_cache[slot][:, :, : self.tokens, :], self.value_cache[slot][:, :, : self.tokens, :]

    def commit_last_loop_kv(self, slot: int, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if self.tokens == 0 or slot not in self.key_cache:
            self.key_cache[slot] = key_states
            self.value_cache[slot] = value_states
        else:
            past_k = self.key_cache[slot][:, :, : self.tokens, :]
            past_v = self.value_cache[slot][:, :, : self.tokens, :]
            self.key_cache[slot] = torch.cat([past_k, key_states], dim=2)
            self.value_cache[slot] = torch.cat([past_v, value_states], dim=2)


# ---------------------------------------------------------------------------
# Analytic Per-Loop Procrustes / Ridge KV Gauge Adapter (<100 KB, 0 KV Bytes!)
# ---------------------------------------------------------------------------


class Dory2AnalyticKVGaugeAdapter(nn.Module):
    """Zero-train analytic linear/affine KV gauge repair for ``last_loop`` KV caching.

    Maps cached final-loop ``(K^{(k-1)}, V^{(k-1)})`` into earlier loop ``i < k-1`` gauge on
    recurrent NoPE GQA layers (``L19, L26, L33``). Supports:
      * ``"affine_diag"``: per-channel scale + shift (``73,728 B = 72.0 KiB`` FP16 for 4 loops).
      * ``"diag_lowrank"``: per-channel scale + shift + shared-head rank-``r`` residual
        (``92,160 B = 90.0 KiB`` at ``r=2``).
      * ``"procrustes_block"``: per-channel scale + shift + shared-head block-8 orthogonal
        Procrustes (``73,728 B`` w/o bias or ``110,592 B`` w/ bias; default ``no_bias`` = ``72.0 KiB``).
      * ``"full_ridge"``: full per-head ``[d_h, d_h]`` linear + bias (upper-bound oracle).

    At single-token decode (``T_new == 1``), applies exact ``O(1)`` query/output folding so
    past KV tensors are NEVER transformed or duplicated (0 extra KV bytes, 0 ``O(T)`` work).
    """

    def __init__(
        self,
        recurrent_attn_layers: list[int],
        max_loops: int,
        num_kv_heads: int,
        head_dim: int,
        mode: str = "affine_diag",
        rank: int = 2,
    ) -> None:
        super().__init__()
        _require(mode in ("affine_diag", "diag_lowrank", "full_ridge"), f"Unsupported gauge mode: {mode!r}")
        self.layer_to_pos = {int(l): idx for idx, l in enumerate(recurrent_attn_layers)}
        self.n_layers = len(recurrent_attn_layers)
        self.n_loops = max(1, int(max_loops) - 1)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.mode = mode
        self.rank = int(rank)

        if mode in ("affine_diag", "diag_lowrank"):
            self.register_buffer(
                "k_scale", torch.ones(self.n_layers, self.n_loops, num_kv_heads, head_dim, dtype=torch.float16)
            )
            self.register_buffer(
                "k_bias", torch.zeros(self.n_layers, self.n_loops, num_kv_heads, head_dim, dtype=torch.float16)
            )
            self.register_buffer(
                "v_scale", torch.ones(self.n_layers, self.n_loops, num_kv_heads, head_dim, dtype=torch.float16)
            )
            self.register_buffer(
                "v_bias", torch.zeros(self.n_layers, self.n_loops, num_kv_heads, head_dim, dtype=torch.float16)
            )
        if mode == "diag_lowrank":
            self.register_buffer("k_u", torch.zeros(self.n_layers, self.n_loops, head_dim, self.rank, dtype=torch.float16))
            self.register_buffer("k_v", torch.zeros(self.n_layers, self.n_loops, head_dim, self.rank, dtype=torch.float16))
            self.register_buffer("v_u", torch.zeros(self.n_layers, self.n_loops, head_dim, self.rank, dtype=torch.float16))
            self.register_buffer("v_v", torch.zeros(self.n_layers, self.n_loops, head_dim, self.rank, dtype=torch.float16))
        if mode == "full_ridge":
            eye = torch.eye(head_dim, dtype=torch.float16).view(1, 1, 1, head_dim, head_dim)
            self.register_buffer("k_mat", eye.repeat(self.n_layers, self.n_loops, num_kv_heads, 1, 1).contiguous())
            self.register_buffer("v_mat", eye.repeat(self.n_layers, self.n_loops, num_kv_heads, 1, 1).contiguous())
            self.register_buffer(
                "k_bias", torch.zeros(self.n_layers, self.n_loops, num_kv_heads, head_dim, dtype=torch.float16)
            )
            self.register_buffer(
                "v_bias", torch.zeros(self.n_layers, self.n_loops, num_kv_heads, head_dim, dtype=torch.float16)
            )

    def param_bytes(self) -> int:
        return sum(buf.numel() * buf.element_size() for buf in self.buffers())

    def has_slot(self, layer_idx: int, loop_idx: int) -> bool:
        return (layer_idx in self.layer_to_pos) and (0 <= loop_idx < self.n_loops)

    def transform_kv(
        self, layer_idx: int, loop_idx: int, past_k: torch.Tensor, past_v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Explicit gauge map ``(K^{(k-1)}, V^{(k-1)}) -> (K_hat^{(i)}, V_hat^{(i)})`` on ``[B, H_kv, T, d_h]``."""
        if not self.has_slot(layer_idx, loop_idx):
            return past_k, past_v
        lp = self.layer_to_pos[layer_idx]
        dt = past_k.dtype
        if self.mode == "affine_diag":
            ks = self.k_scale[lp, loop_idx].to(dt)[None, :, None, :]
            kb = self.k_bias[lp, loop_idx].to(dt)[None, :, None, :]
            vs = self.v_scale[lp, loop_idx].to(dt)[None, :, None, :]
            vb = self.v_bias[lp, loop_idx].to(dt)[None, :, None, :]
            return past_k * ks + kb, past_v * vs + vb
        if self.mode == "diag_lowrank":
            ks = self.k_scale[lp, loop_idx].to(dt)[None, :, None, :]
            kb = self.k_bias[lp, loop_idx].to(dt)[None, :, None, :]
            ku = self.k_u[lp, loop_idx].to(dt)
            kv = self.k_v[lp, loop_idx].to(dt)
            vs = self.v_scale[lp, loop_idx].to(dt)[None, :, None, :]
            vb = self.v_bias[lp, loop_idx].to(dt)[None, :, None, :]
            vu = self.v_u[lp, loop_idx].to(dt)
            vv = self.v_v[lp, loop_idx].to(dt)
            k_hat = past_k * ks + (past_k @ kv) @ ku.transpose(0, 1) + kb
            v_hat = past_v * vs + (past_v @ vv) @ vu.transpose(0, 1) + vb
            return k_hat, v_hat
        km = self.k_mat[lp, loop_idx].to(dt)  # [H_kv, d, d], row-vec map x @ km^T + kb
        kb = self.k_bias[lp, loop_idx].to(dt)[None, :, None, :]
        vm = self.v_mat[lp, loop_idx].to(dt)
        vb = self.v_bias[lp, loop_idx].to(dt)[None, :, None, :]
        k_hat = torch.einsum("bhtj,hij->bhti", past_k, km) + kb
        v_hat = torch.einsum("bhtj,hij->bhti", past_v, vm) + vb
        return k_hat, v_hat

    def folded_decode_attention(
        self,
        layer_idx: int,
        loop_idx: int,
        q: torch.Tensor,
        cur_k: torch.Tensor,
        cur_v: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        scale: float,
        past_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact ``O(1)``-in-``T`` folded gauge attention for 1-token decode ``q: [B, H_q, 1, d_h]``.

        Mathematically identical to transforming all ``T`` cached keys & values, without ever
        allocating or writing a transformed KV tensor.
        """
        b, hq, _, dh = q.shape
        hkv = past_k.shape[1]
        gqa = hq // hkv
        lp = self.layer_to_pos[layer_idx]
        qf = q.float()

        # 1. Transform query by A_K^T and compute scalar past logit bias q · b_K
        if self.mode == "affine_diag":
            ks = self.k_scale[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            kb = self.k_bias[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            q_tilde = qf * ks
            q_kb = (qf * kb).sum(dim=-1, keepdim=True) * scale  # [B, H_q, 1, 1]
        elif self.mode == "diag_lowrank":
            ks = self.k_scale[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            kb = self.k_bias[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            ku = self.k_u[lp, loop_idx].float()
            kv = self.k_v[lp, loop_idx].float()
            q_tilde = qf * ks + (qf @ ku) @ kv.transpose(0, 1)
            q_kb = (qf * kb).sum(dim=-1, keepdim=True) * scale
        else:
            km = self.k_mat[lp, loop_idx].float().repeat_interleave(gqa, dim=0)  # [H_q, d, d]
            kb = self.k_bias[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            q_tilde = torch.einsum("bhqj,hji->bhqi", qf, km)
            q_kb = (qf * kb).sum(dim=-1, keepdim=True) * scale

        # 2. Attend q_tilde against RAW past_k, past_v and compute exact softmax weights w/ cur token
        pk = past_k.float().repeat_interleave(gqa, dim=1)  # [B, H_q, T_past, d_h]
        pv = past_v.float().repeat_interleave(gqa, dim=1)
        ck = cur_k.float().repeat_interleave(gqa, dim=1)  # [B, H_q, 1, d_h]
        cv = cur_v.float().repeat_interleave(gqa, dim=1)

        past_logits = torch.matmul(q_tilde, pk.transpose(-2, -1)) * scale + q_kb  # [B, H_q, 1, T_past]
        if past_mask is not None:
            past_logits = past_logits.masked_fill(~past_mask[:, None, None, :], float("-inf"))
        cur_logit = (qf * ck).sum(dim=-1, keepdim=True) * scale  # [B, H_q, 1, 1]

        all_logits = torch.cat([past_logits, cur_logit], dim=-1)
        probs = F.softmax(all_logits, dim=-1)
        p_past = probs[..., :-1]  # [B, H_q, 1, T_past]
        p_cur = probs[..., -1:]  # [B, H_q, 1, 1]
        p_past_sum = p_past.sum(dim=-1, keepdim=True)  # [B, H_q, 1, 1]

        raw_past_out = torch.matmul(p_past, pv)  # [B, H_q, 1, d_h]

        # 3. Apply A_V ONCE to the single pooled past vector + p_past_sum * b_V
        if self.mode == "affine_diag":
            vs = self.v_scale[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            vb = self.v_bias[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            past_out = raw_past_out * vs + p_past_sum * vb
        elif self.mode == "diag_lowrank":
            vs = self.v_scale[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            vb = self.v_bias[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            vu = self.v_u[lp, loop_idx].float()
            vv = self.v_v[lp, loop_idx].float()
            past_out = raw_past_out * vs + (raw_past_out @ vv) @ vu.transpose(0, 1) + p_past_sum * vb
        else:
            vm = self.v_mat[lp, loop_idx].float().repeat_interleave(gqa, dim=0)
            vb = self.v_bias[lp, loop_idx].float().repeat_interleave(gqa, dim=0)[None, :, None, :]
            past_out = torch.einsum("bhqj,hij->bhqi", raw_past_out, vm) + p_past_sum * vb

        return (past_out + p_cur * cv).to(q.dtype)


# ---------------------------------------------------------------------------
# Dory 2.0 Architecture Modules
# ---------------------------------------------------------------------------


class Dory2RMSNorm(nn.Module):
    """RMSNorm computed in FP32, cast back to input dtype, then multiplied by weight."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


class Dory2Attention(nn.Module):
    """NoPE causal grouped-query attention with ``per_loop``, ``last_loop``, and gauge-repaired modes."""

    def __init__(self, config: Dory2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        hidden = config.hidden_size
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)
        self.is_recurrent = config.n_input_layers <= layer_idx < (config.n_input_layers + config.n_recurrent_layers)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: Dory2Cache | None = None,
        slot: int = 0,
        loop_idx: int = 0,
        num_loops: int = 1,
        gauge_adapter: Dory2AnalyticKVGaugeAdapter | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cache is None:
            attn_mask = None
            is_causal = True
            if attention_mask is not None and not bool(attention_mask.all()):
                causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
                attn_mask = causal[None, None] & attention_mask[:, None, None, :t].bool()
                is_causal = False
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=self.scale, enable_gqa=True
            )
            return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))

        use_last_loop = self.is_recurrent and (cache.kv_cache_mode == "last_loop")
        if not use_last_loop:
            keys, values = cache.update_per_loop_kv(slot, k, v)
            total = keys.shape[2]
            if hasattr(cache, "position"):
                mask = (cache.axis <= cache.position).view(1,1,1,-1)
                out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, scale=self.scale, enable_gqa=True)
            elif cache.tokens == 0 and (attention_mask is None or bool(attention_mask.all())):
                out = F.scaled_dot_product_attention(q, keys, values, is_causal=True, scale=self.scale, enable_gqa=True)
            else:
                causal = torch.ones(t, total, dtype=torch.bool, device=x.device).tril(total - t)
                if attention_mask is not None:
                    mask = causal[None, None] & attention_mask[:, None, None, :total].bool()
                else:
                    mask = causal[None, None]
                out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, scale=self.scale, enable_gqa=True)
            return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))

        # last_loop mode on a recurrent attention layer (single shared slot = self.layer_idx)
        kv_slot = self.layer_idx
        past_k, past_v = cache.get_committed_kv(kv_slot)
        if past_k is None:
            # Prefill: attend causally within prompt; only final loop commits KV to shared slot
            if attention_mask is None or bool(attention_mask.all()):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale, enable_gqa=True)
            else:
                causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
                mask = causal[None, None] & attention_mask[:, None, None, :t].bool()
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale, enable_gqa=True)
            if loop_idx == num_loops - 1:
                cache.commit_last_loop_kv(kv_slot, k, v)
            return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))

        # Incremental decode / continuation with committed last_loop past KV
        apply_gauge = (
            gauge_adapter is not None
            and loop_idx < num_loops - 1
            and gauge_adapter.has_slot(self.layer_idx, loop_idx)
        )
        if apply_gauge and t == 1:
            past_mask = (
                attention_mask[:, : past_k.shape[2]].bool()
                if (attention_mask is not None and not bool(attention_mask[:, : past_k.shape[2]].all()))
                else None
            )
            out = gauge_adapter.folded_decode_attention(
                self.layer_idx, loop_idx, q, k, v, past_k, past_v, self.scale, past_mask=past_mask
            )
        else:
            if apply_gauge:
                pk_use, pv_use = gauge_adapter.transform_kv(self.layer_idx, loop_idx, past_k, past_v)
            else:
                pk_use, pv_use = past_k, past_v
            keys = torch.cat([pk_use, k], dim=2)
            values = torch.cat([pv_use, v], dim=2)
            total = keys.shape[2]
            causal = torch.ones(t, total, dtype=torch.bool, device=x.device).tril(total - t)
            if attention_mask is not None:
                mask = causal[None, None] & attention_mask[:, None, None, :total].bool()
            else:
                mask = causal[None, None]
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, scale=self.scale, enable_gqa=True)

        if loop_idx == num_loops - 1:
            cache.commit_last_loop_kv(kv_slot, k, v)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))


class Dory2MLP(nn.Module):
    """Two-matrix squared-ReLU MLP: ``down_proj(relu(up_proj(x))^2)``."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class Dory2GatedDeltaProduct(nn.Module):
    """Gated DeltaProduct mixer (``n_h = 3`` Householder updates per token, FP32 state)."""

    def __init__(self, config: Dory2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        hidden = config.hidden_size
        self.num_householder = m = config.linear_num_householder
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.value_dim = self.num_value_heads * self.value_head_dim
        self.key_dim = self.num_key_heads * self.key_head_dim
        self.norm_group = self.value_dim // self.num_key_heads
        self.eps = config.rms_norm_eps
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.use_triton_gdp = True

        self.z_proj = nn.Linear(hidden, self.value_dim, bias=False)
        self.v_proj = nn.Linear(hidden, m * self.value_dim, bias=False)
        self.k_proj = nn.Linear(hidden, m * self.key_dim, bias=False)
        self.q_proj = nn.Linear(hidden, self.key_dim, bias=False)
        self.b_proj = nn.Linear(hidden, m * self.num_value_heads, bias=False)
        self.a_proj = nn.Linear(hidden, self.num_value_heads, bias=False)

        conv_dim = m * self.value_dim + (m + 1) * self.key_dim
        self.conv_blocks = (m * self.value_dim, m * self.key_dim, self.key_dim)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_value_heads))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.value_dim))
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: Dory2Cache | None = None,
        slot: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        m = self.num_householder
        gate = self.z_proj(x)
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], dim=-1)
        b_gate = self.b_proj(x)
        a_gate = self.a_proj(x)
        conv_weight = self.conv1d.weight.squeeze(1)

        # Mask out left-padded tokens in prefill if attention_mask has zeros
        if attention_mask is not None and (cache is None or cache.tokens == 0):
            valid = attention_mask[:, :t].to(mixed.dtype).unsqueeze(-1)
            mixed = mixed * valid

        if cache is None or cache.tokens == 0:
            convolved = causal_conv1d_ref(mixed, conv_weight)
            if cache is not None:
                width = self.conv_kernel_size
                hist = F.pad(mixed.transpose(1, 2), (width - 1, 0))[..., -(width - 1) :].contiguous()
                cache.conv_states[slot] = hist
        else:
            conv_state = cache.conv_states[slot]
            conv_outs = []
            for step_t in range(t):
                c_out, conv_state = causal_conv1d_step(mixed[:, step_t], conv_weight, conv_state)
                conv_outs.append(c_out)
            if hasattr(cache, "position"):
                cache.conv_states[slot].copy_(conv_state)
            else:
                cache.conv_states[slot] = conv_state
            convolved = torch.stack(conv_outs, dim=1)

        value, key, query = convolved.split(self.conv_blocks, dim=-1)
        value = value.reshape(b, t, m, self.num_value_heads, self.value_head_dim)
        key = key.reshape(b, t, m, self.num_key_heads, self.key_head_dim)
        query = query.reshape(b, t, self.num_key_heads, self.key_head_dim)

        log_decay, beta = _gdp_gates(a_gate, b_gate, self.A_log, self.dt_bias)
        beta = beta.reshape(b, t, m, self.num_value_heads)

        if attention_mask is not None and (cache is None or cache.tokens == 0):
            valid_bool = attention_mask[:, :t].bool()
            if not bool(valid_bool.all()):
                # Zero out decay and write strength on padding positions so state stays untouched
                log_decay = log_decay.masked_fill(~valid_bool.unsqueeze(-1), 0.0)
                beta = beta.masked_fill(~valid_bool[:, :, None, None], 0.0)

        init_state = cache.recurrent_states.get(slot) if (cache is not None and cache.tokens > 0) else None
        out_final = cache is not None
        out, final_state = gdp_recurrence(
            query,
            key,
            value,
            log_decay,
            beta,
            initial_state=init_state,
            output_final_state=out_final,
            use_triton=self.use_triton_gdp,
        )
        if cache is not None and final_state is not None:
            if hasattr(cache, "position"):
                cache.recurrent_states[slot].copy_(final_state)
            else:
                cache.recurrent_states[slot] = final_state

        out = _gated_group_rms_norm(
            out.reshape(b, t, self.value_dim), gate, self.norm.weight, self.norm_group, self.eps
        )
        return self.out_proj(out)


class Dory2LoopConditioner(nn.Module):
    """Sinusoidal ``(progress, budget) -> c`` conditioning MLP."""

    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * self.cond_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

    def forward(self, progress: torch.Tensor, budget: torch.Tensor) -> torch.Tensor:
        weight = self.mlp[0].weight
        emb = torch.cat([_sinusoidal(progress, self.cond_dim), _sinusoidal(budget, self.cond_dim)], dim=-1)
        return self.mlp(emb.to(weight.dtype))


class Dory2LoopConditioning(nn.Module):
    """Per-layer AdaLN scale/shift + gated low-rank adapter + output gate."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        hidden, cond, rank = config.hidden_size, config.loop_conditioning_hidden_size, config.loop_adapter_rank
        self.gamma_head = nn.Linear(cond, hidden)
        self.beta_head = nn.Linear(cond, hidden)
        self.gate_head = nn.Linear(cond, hidden)
        self.adapter_gate = nn.Linear(cond, rank) if rank else None
        self.down_proj = nn.Linear(hidden, rank, bias=False) if rank else None
        self.up_proj = nn.Linear(rank, hidden, bias=False) if rank else None
        self._precomputed: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}

    def precompute_table(self, cond_map: dict[tuple[int, int], torch.Tensor]) -> None:
        """Cache exact ``(1+gamma, beta, 1+gate, adapter_gate)`` tuples for all ``(num_loops, idx)``."""
        self._precomputed.clear()
        with torch.no_grad():
            for key, c in cond_map.items():
                g1 = 1 + self.gamma_head(c)
                b = self.beta_head(c)
                gt = 1 + self.gate_head(c)
                ag = self.adapter_gate(c) if self.adapter_gate is not None else None
                self._precomputed[key] = (g1, b, gt, ag)

    def modulate(
        self, normed: torch.Tensor, cond: torch.Tensor, cache_key: tuple[int, int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cache_key is not None and cache_key in self._precomputed:
            g1, b, gt, ag = self._precomputed[cache_key]
            hidden = g1 * normed + b
            if ag is not None and self.down_proj is not None and self.up_proj is not None:
                hidden = hidden + self.up_proj(ag * self.down_proj(hidden))
            return hidden, gt
        hidden = (1 + self.gamma_head(cond)) * normed + self.beta_head(cond)
        if self.adapter_gate is not None and self.down_proj is not None and self.up_proj is not None:
            hidden = hidden + self.up_proj(self.adapter_gate(cond) * self.down_proj(hidden))
        return hidden, 1 + self.gate_head(cond)


class Dory2LoopSeam(nn.Module):
    """Recurrent loop entry modulation (loops >= 1) and exit gate."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        hidden, cond = config.hidden_size, config.loop_conditioning_hidden_size
        self.entry_norm = Dory2RMSNorm(hidden, config.rms_norm_eps)
        self.entry_gamma = nn.Linear(cond, hidden)
        self.entry_beta = nn.Linear(cond, hidden)
        self.exit_gate = nn.Linear(cond, hidden)
        self.input_mix = nn.Linear(cond, hidden) if config.loop_input_mixing else None

    def entry(self, loop_input: torch.Tensor, input_h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = (1 + self.entry_gamma(cond)) * self.entry_norm(loop_input) + self.entry_beta(cond)
        if self.input_mix is not None:
            out = out + self.input_mix(cond) * input_h
        return out

    def exit(self, state: torch.Tensor, new_state: torch.Tensor, cond: torch.Tensor, loop: int) -> torch.Tensor:
        gate = (1.0 if loop == 0 else 0.0) + self.exit_gate(cond)
        return state + gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    """Adaptive-delta state update: ``state + sigmoid(W x + b) * softplus(base_alpha_raw) * (new - state)``."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        step = torch.sigmoid(self.proj(loop_input)) * F.softplus(self.base_alpha_raw)
        return state + step * (new_state - state)


class Dory2DecoderLayer(nn.Module):
    """Single pre-norm residual sublayer (GDP, NoPE GQA, or squared-ReLU MLP)."""

    def __init__(self, config: Dory2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        self.norm = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer: nn.Module = Dory2GatedDeltaProduct(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(config, layer_idx)
        else:
            self.mixer = Dory2MLP(config)
        self.loop_conditioning = Dory2LoopConditioning(config) if layer_idx >= config.n_input_layers else None

    def forward(
        self,
        x: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        cond_key: tuple[int, int] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: Dory2Cache | None = None,
        slot: int | None = None,
        loop_idx: int = 0,
        num_loops: int = 1,
        gauge_adapter: Dory2AnalyticKVGaugeAdapter | None = None,
    ) -> torch.Tensor:
        slot_id = self.layer_idx if slot is None else slot
        hidden = self.norm(x)
        gate = None
        if cond is not None and self.loop_conditioning is not None:
            hidden, gate = self.loop_conditioning.modulate(hidden, cond, cache_key=cond_key)
        hidden = self.mixer(
            hidden,
            attention_mask=attention_mask,
            cache=cache,
            slot=slot_id,
            loop_idx=loop_idx,
            num_loops=num_loops,
            gauge_adapter=gauge_adapter,
        )
        if gate is not None:
            hidden = hidden * gate
        return x + hidden


# ---------------------------------------------------------------------------
# Full Dory 2.0 Model & Causal LM (HF PreTrainedModel + GenerationMixin)
# ---------------------------------------------------------------------------


class Dory2PreTrainedModel(PreTrainedModel):
    config_class = Dory2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Dory2DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, Dory2StateUpdate):
            nn.init.zeros_(module.base_alpha_raw)
        elif isinstance(module, Dory2GatedDeltaProduct):
            nn.init.ones_(module.dt_bias)
            nn.init.zeros_(module.A_log)
            nn.init.ones_(module.norm.weight)
        elif isinstance(module, Dory2RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, std)
        elif isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


class Dory2Model(Dory2PreTrainedModel):
    """Dory 2.0 backbone (embedding, input/recurrent/output blocks, loop seam/state/conditioner, norm_f)."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__(config)
        self.embed_tokens: nn.Module = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm_f = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)
        self.kv_gauge_adapter: Dory2AnalyticKVGaugeAdapter | None = None
        if config.use_analytic_kv_gauge_adapter:
            self.kv_gauge_adapter = Dory2AnalyticKVGaugeAdapter(
                config.recurrent_attention_layer_indices,
                max_loops=config.loop_conditioning_max_loops,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                mode=config.kv_gauge_adapter_mode,
                rank=config.kv_gauge_adapter_rank,
            )
        self._precomputed_active = False

    def loop_conditions(self, num_loops: int) -> torch.Tensor:
        max_loops = self.config.loop_conditioning_max_loops
        device = self.loop_conditioner.mlp[0].weight.device
        progress = torch.tensor(
            [(t + 1) / num_loops for t in range(num_loops)] + [1.0], device=device, dtype=torch.float32
        )
        budget = torch.full_like(progress, min(num_loops, max_loops) / max_loops)
        return self.loop_conditioner(progress, budget)

    def precompute_loop_conditioning(self, max_loops: int | None = None) -> int:
        """Precompute exact modulation vectors for all ``1 <= k <= max_loops`` (zero approx error)."""
        k_max = self.config.loop_conditioning_max_loops if max_loops is None else int(max_loops)
        cond_map: dict[tuple[int, int], torch.Tensor] = {}
        with torch.no_grad():
            for k in range(1, k_max + 1):
                conds = self.loop_conditions(k)
                for idx in range(k + 1):
                    cond_map[(k, idx)] = conds[idx]
            for layer in self.layers:
                if layer.loop_conditioning is not None:
                    layer.loop_conditioning.precompute_table(cond_map)
        self._precomputed_active = True
        return len(cond_map)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values: Dory2Cache | None = None,
        num_loops: int | None = None,
        output_hidden_states: bool = False,
        use_gauge_adapter: bool | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if inputs_embeds is None:
            _require(input_ids is not None, "Either input_ids or inputs_embeds must be provided")
            inputs_embeds = self.embed_tokens(input_ids)
        c = self.config
        k_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        _require(k_loops >= 1, f"num_loops must be >= 1, got {k_loops}")

        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        conds = self.loop_conditions(k_loops)
        use_ga = c.use_analytic_kv_gauge_adapter if use_gauge_adapter is None else bool(use_gauge_adapter)
        ga = self.kv_gauge_adapter if use_ga else None
        all_hidden: list[torch.Tensor] | None = [] if output_hidden_states else None

        h = inputs_embeds
        for layer in self.layers[:n_in]:
            h = layer(h, attention_mask=attention_mask, cache=past_key_values, slot=layer.layer_idx)
            if all_hidden is not None:
                all_hidden.append(h)

        input_h, state = h, h
        for loop in range(k_loops):
            loop_input = state + input_h
            x = loop_input if loop == 0 else self.loop_seam.entry(loop_input, input_h, conds[loop])
            ckey = (k_loops, loop) if self._precomputed_active else None
            slot_offset = loop * c.num_hidden_layers
            for layer in self.layers[n_in : n_in + n_rec]:
                x = layer(
                    x,
                    cond=conds[loop],
                    cond_key=ckey,
                    attention_mask=attention_mask,
                    cache=past_key_values,
                    slot=layer.layer_idx + slot_offset,
                    loop_idx=loop,
                    num_loops=k_loops,
                    gauge_adapter=ga,
                )
                if all_hidden is not None:
                    all_hidden.append(x)
            new_state = self.state_update(state, x, loop_input)
            state = self.loop_seam.exit(state, new_state, conds[loop], loop)

        ckey_out = (k_loops, k_loops) if self._precomputed_active else None
        h = state
        for layer in self.layers[n_in + n_rec :]:
            h = layer(
                h,
                cond=conds[k_loops],
                cond_key=ckey_out,
                attention_mask=attention_mask,
                cache=past_key_values,
                slot=layer.layer_idx,
            )
            if all_hidden is not None:
                all_hidden.append(h)

        h = self.norm_f(h)
        if all_hidden is not None:
            all_hidden.append(h)
        return h, (tuple(all_hidden) if all_hidden is not None else None)


class Dory2ForCausalLM(Dory2PreTrainedModel, GenerationMixin):
    """Standalone Hugging Face ``Dory2ForCausalLM`` with ``per_loop`` / ``last_loop`` / gauge repair."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__(config)
        self.model = Dory2Model(config)
        self.lm_head: nn.Module = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.crystalspec_quant_config:
            self._apply_crystalspec_architecture(config.crystalspec_quant_config)
        self.post_init()

    def _apply_crystalspec_architecture(self, qcfg: dict[str, Any]) -> None:
        """Replace specified modules with CrystalSpec W4A16/W8A16 modules prior to weight load."""
        w4_names = set(qcfg.get("w4_modules", []))
        w8_names = set(qcfg.get("w8_modules", []))
        group_size = int(qcfg.get("group_size", 128))
        if qcfg.get("embed_w8", False):
            self.model.embed_tokens = CrystalSpecW8Embedding(
                self.config.vocab_size, self.config.hidden_size, group_size=group_size
            )
        if qcfg.get("lm_head_w8", False):
            self.lm_head = CrystalSpecW8Linear(
                self.config.hidden_size, self.config.vocab_size, group_size=group_size, has_bias=False
            )
        for mod_name, module in list(self.named_modules()):
            for child_name, child in list(module.named_children()):
                full_name = f"{mod_name}.{child_name}" if mod_name else child_name
                if isinstance(child, nn.Linear):
                    if full_name in w4_names:
                        setattr(
                            module,
                            child_name,
                            CrystalSpecW4Linear(child.in_features, child.out_features, has_bias=child.bias is not None),
                        )
                    elif full_name in w8_names:
                        setattr(
                            module,
                            child_name,
                            CrystalSpecW8Linear(
                                child.in_features,
                                child.out_features,
                                group_size=group_size,
                                has_bias=child.bias is not None,
                            ),
                        )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def _supports_default_dynamic_cache(self) -> bool:
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Dory2Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kv_mode = kwargs.get("kv_cache_mode", self.config.recurrent_kv_cache_mode)
        if past_key_values is None and use_cache:
            past_key_values = Dory2Cache(kv_cache_mode=kv_mode)
        if past_key_values is not None and past_key_values.tokens > 0:
            input_ids = input_ids[:, past_key_values.tokens :]
            inputs_embeds = None
        model_inputs: dict[str, Any] = {"past_key_values": past_key_values, "use_cache": use_cache}
        if inputs_embeds is not None:
            model_inputs["inputs_embeds"] = inputs_embeds
        else:
            model_inputs["input_ids"] = input_ids
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask
        for key in ("num_loops", "kv_cache_mode", "use_gauge_adapter"):
            if key in kwargs:
                model_inputs[key] = kwargs[key]
        return model_inputs

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Dory2Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        num_loops: int | None = None,
        kv_cache_mode: str | None = None,
        use_gauge_adapter: bool | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        mode = self.config.recurrent_kv_cache_mode if kv_cache_mode is None else str(kv_cache_mode)
        if use_cache:
            if past_key_values is None:
                past_key_values = Dory2Cache(kv_cache_mode=mode)
        else:
            past_key_values = None

        new_tokens = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
        hidden, all_hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            num_loops=num_loops,
            output_hidden_states=bool(output_hidden_states),
            use_gauge_adapter=use_gauge_adapter,
        )
        if past_key_values is not None:
            past_key_values.tokens += new_tokens

        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden_for_logits = hidden[:, -logits_to_keep:, :]
        elif isinstance(logits_to_keep, torch.Tensor):
            hidden_for_logits = hidden[:, logits_to_keep, :]
        else:
            hidden_for_logits = hidden

        logits = self.lm_head(hidden_for_logits)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[..., :-1, :].float().reshape(-1, logits.shape[-1]),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden,
        )


__all__ = [
    "CrystalSpecW4Linear",
    "CrystalSpecW8Embedding",
    "CrystalSpecW8Linear",
    "Dory2AnalyticKVGaugeAdapter",
    "Dory2Attention",
    "Dory2Cache",
    "Dory2Config",
    "Dory2DecoderLayer",
    "Dory2ForCausalLM",
    "Dory2GatedDeltaProduct",
    "Dory2LoopConditioner",
    "Dory2LoopConditioning",
    "Dory2LoopSeam",
    "Dory2MLP",
    "Dory2Model",
    "Dory2PreTrainedModel",
    "Dory2RMSNorm",
    "Dory2StateUpdate",
    "causal_conv1d_ref",
    "causal_conv1d_step",
    "gdp_recurrence",
    "gdp_recurrence_ref",
    "pack_w4_striped",
    "unpack_w4_striped",
]
