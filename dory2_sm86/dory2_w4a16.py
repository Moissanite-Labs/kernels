# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Python interface & exact CPU/GPU reference for sm_86 W4A16 GEMV + G6 Split-K.

Wraps libdory2_w4a16_sm86.so via ctypes with zero PyTorch C++ ABI coupling and full
CUDA-Graph capture compatibility (caller-owned static buffers + current CUDA stream).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch


GROUP_SIZE = 128
_INV_SQRT_128 = 128.0 ** -0.5


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def fwht_128(x: torch.Tensor, signs: Optional[torch.Tensor] = None, coset_mask_bits: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact orthonormal block-128 Fast Walsh-Hadamard Transform (H_128 / sqrt(128)).

    Args:
        x: Tensor of shape [..., K] where K % 128 == 0.
        signs: Optional int8/float tensor of shape [K] with values in {-1, +1}.
        coset_mask_bits: Optional bool/float tensor of shape [128] (Walsh coset mask).
    """
    _require(x.shape[-1] % GROUP_SIZE == 0, f"Last dim {x.shape[-1]} must be multiple of {GROUP_SIZE}")
    orig_dtype = x.dtype
    y = x.to(torch.float32)
    if signs is not None:
        y = y * signs.to(dtype=torch.float32, device=y.device)
    lead_shape = y.shape[:-1]
    y = y.reshape(-1, x.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    # 7 butterfly stages: stride 1, 2, 4, 8, 16, 32, 64
    for stage in range(7):
        step = 1 << stage
        y = y.reshape(-1, GROUP_SIZE // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, x.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    y = y * _INV_SQRT_128
    if coset_mask_bits is not None:
        mask = coset_mask_bits.to(dtype=torch.float32, device=y.device).reshape(1, 1, GROUP_SIZE)
        y = y * mask
    return y.reshape(*lead_shape, x.shape[-1]).to(orig_dtype)


def pack_coset_mask_u32(mask_128: torch.Tensor) -> torch.Tensor:
    """Pack a 128-element boolean/0-1 Walsh coset mask into 4 little-endian uint32 words."""
    _require(mask_128.numel() == GROUP_SIZE, f"Expected {GROUP_SIZE} bits, got {mask_128.numel()}")
    bits = (mask_128.reshape(GROUP_SIZE).to(torch.int64) != 0).cpu().tolist()
    words = [0, 0, 0, 0]
    for idx, bit in enumerate(bits):
        if bit:
            words[idx >> 5] |= 1 << (idx & 31)
    return torch.tensor(words, dtype=torch.uint32, device=mask_128.device)


def make_walsh_coset_mask(active_modes: int = 96, offset: int = 0) -> torch.Tensor:
    """Build a orthogonal Walsh subspace mask (e.g., 96 base / 32 overlay modes)."""
    _require(0 <= offset <= GROUP_SIZE and 0 <= active_modes <= GROUP_SIZE - offset, "Invalid coset range")
    m = torch.zeros(GROUP_SIZE, dtype=torch.bool)
    m[offset : offset + active_modes] = True
    return m


@dataclass
class PackedW4Weight:
    """Group-128 packed INT4 weight bundle (row-major [N, K/8] uint32)."""

    qweight: torch.Tensor  # [N, K // 8] torch.uint32
    scales: torch.Tensor   # [N, K // 128] fp16 or bf16
    zeros: Optional[torch.Tensor]  # [N, K // 128] fp16 or bf16, or None (symmetric zero=8)
    out_features: int
    in_features: int
    hadamard_signs: Optional[torch.Tensor] = None  # [K] int8
    coset_mask_u32: Optional[torch.Tensor] = None  # [4] uint32

    def to(self, device: torch.device | str) -> "PackedW4Weight":
        return PackedW4Weight(
            qweight=self.qweight.to(device).contiguous(),
            scales=self.scales.to(device).contiguous(),
            zeros=self.zeros.to(device).contiguous() if self.zeros is not None else None,
            out_features=self.out_features,
            in_features=self.in_features,
            hadamard_signs=self.hadamard_signs.to(device).contiguous() if self.hadamard_signs is not None else None,
            coset_mask_u32=self.coset_mask_u32.to(device).contiguous() if self.coset_mask_u32 is not None else None,
        )


def quantize_w4a16_g128(
    weight: torch.Tensor,
    *,
    asymmetric: bool = False,
    out_dtype: torch.dtype = torch.float16,
    hadamard_signs: Optional[torch.Tensor] = None,
    coset_mask_bits: Optional[torch.Tensor] = None,
) -> PackedW4Weight:
    """Quantize [N, K] float weight matrix to group-128 packed uint32 INT4.

    If hadamard_signs is provided, rotates W_rot = W @ diag(signs) @ H_128 (and optionally
    projects onto the Walsh coset subspace) BEFORE quantization so that runtime
    Y = (X @ diag(signs) @ H_128) @ W_rot^T equals X @ W^T (or its exact coset projection).
    """
    _require(weight.ndim == 2, f"Expected 2D weight, got {weight.ndim}D")
    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
    _require(k_in % GROUP_SIZE == 0, f"in_features={k_in} must be divisible by {GROUP_SIZE}")
    _require(out_dtype in (torch.float16, torch.bfloat16), f"Unsupported dtype {out_dtype}")

    w = weight.detach().to(torch.float32)
    if hadamard_signs is not None or coset_mask_bits is not None:
        w = fwht_128(w, signs=hadamard_signs, coset_mask_bits=coset_mask_bits)

    n_groups = k_in // GROUP_SIZE
    wg = w.reshape(n_out, n_groups, GROUP_SIZE)

    if asymmetric:
        w_min = wg.amin(dim=-1)
        w_max = wg.amax(dim=-1)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
        zero = (-w_min / scale).clamp(0.0, 15.0)
        # Quantize scale & zero to target low-precision first so quantization matches runtime dequant!
        scale_lp = scale.to(out_dtype)
        zero_lp = zero.to(out_dtype)
        scale_f = scale_lp.to(torch.float32).unsqueeze(-1)
        zero_f = zero_lp.to(torch.float32).unsqueeze(-1)
        q = torch.round(wg / scale_f + zero_f).clamp(0.0, 15.0).to(torch.int64)
        zeros_out: Optional[torch.Tensor] = zero_lp.contiguous()
    else:
        absmax = wg.abs().amax(dim=-1)
        scale = (absmax / 7.0).clamp(min=1e-8)
        scale_lp = scale.to(out_dtype)
        scale_f = scale_lp.to(torch.float32).unsqueeze(-1)
        q = torch.round(wg / scale_f + 8.0).clamp(0.0, 15.0).to(torch.int64)
        zeros_out = None

    # Pack 8 nibbles along K into little-endian uint32 words
    q_flat = q.reshape(n_out, k_in // 8, 8)
    packed = torch.zeros((n_out, k_in // 8), dtype=torch.int64, device=weight.device)
    for bit_idx in range(8):
        packed = packed | (q_flat[:, :, bit_idx] << (4 * bit_idx))
    qweight = packed.to(torch.uint32).contiguous()

    signs_i8 = hadamard_signs.to(dtype=torch.int8, device=weight.device).contiguous() if hadamard_signs is not None else None
    coset_u32 = pack_coset_mask_u32(coset_mask_bits).to(weight.device).contiguous() if coset_mask_bits is not None else None
    return PackedW4Weight(
        qweight=qweight,
        scales=scale_lp.contiguous(),
        zeros=zeros_out,
        out_features=n_out,
        in_features=k_in,
        hadamard_signs=signs_i8,
        coset_mask_u32=coset_u32,
    )


def dequantize_w4a16_g128(pw: PackedW4Weight) -> torch.Tensor:
    """Exact reference dequantization of PackedW4Weight into FP32 [N, K]."""
    n_out, k_in = pw.out_features, pw.in_features
    qw_i64 = pw.qweight.to(torch.int64)
    unpacked = [((qw_i64 >> (4 * i)) & 0xF) for i in range(8)]
    q = torch.stack(unpacked, dim=-1).reshape(n_out, k_in // GROUP_SIZE, GROUP_SIZE).to(torch.float32)
    sc = pw.scales.to(torch.float32).unsqueeze(-1)
    if pw.zeros is not None:
        zp = pw.zeros.to(torch.float32).unsqueeze(-1)
    else:
        zp = 8.0
    return ((q - zp) * sc).reshape(n_out, k_in)


def reference_w4a16_linear(
    x: torch.Tensor,
    pw: PackedW4Weight,
    coset_mask_bits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact PyTorch FP32-accumulated reference matmul matching the CUDA kernel semantics."""
    use_h = (pw.hadamard_signs is not None) or (coset_mask_bits is not None)
    x_eff = fwht_128(x, signs=pw.hadamard_signs, coset_mask_bits=coset_mask_bits) if use_h else x
    w_deq = dequantize_w4a16_g128(pw)
    y = torch.matmul(x_eff.to(torch.float32), w_deq.t())
    return y.to(x.dtype)


class Sm86W4A16Backend:
    """ctypes loader for libdory2_w4a16_sm86.so (CUDA-Graph capture-safe)."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        if lib_path is None:
            lib_path = Path(__file__).resolve().parent / "libdory2_w4a16_sm86.so"
        _require(lib_path.is_file(), f"Missing compiled CUDA library: {lib_path}")
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.dory2_w4a16_abi_version.restype = ctypes.c_int
        self._lib.dory2_w4a16_abi_version.argtypes = []
        abi = int(self._lib.dory2_w4a16_abi_version())
        _require(abi == 100, f"Unexpected CUDA library ABI version: {abi}")

        fn = self._lib.dory2_w4a16_linear
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,  # X
            ctypes.c_void_p,  # qweight
            ctypes.c_void_p,  # scales
            ctypes.c_void_p,  # zeros
            ctypes.c_void_p,  # hadamard_signs
            ctypes.c_void_p,  # coset_mask
            ctypes.c_void_p,  # Y
            ctypes.c_void_p,  # workspace
            ctypes.c_size_t,  # workspace_floats
            ctypes.c_int,     # M
            ctypes.c_int,     # N
            ctypes.c_int,     # K
            ctypes.c_int,     # dtype_id (0=fp16, 1=bf16)
            ctypes.c_int,     # use_hadamard
            ctypes.c_int,     # requested_split_k
            ctypes.c_void_p,  # stream_ptr
        ]
        self._fn = fn

    def linear(
        self,
        x: torch.Tensor,
        pw: PackedW4Weight,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        split_k: int = 0,
        use_hadamard: Optional[bool] = None,
    ) -> torch.Tensor:
        _require(x.is_cuda and pw.qweight.is_cuda, "Inputs must be CUDA tensors")
        _require(x.ndim == 2 and x.is_contiguous(), "X must be contiguous 2D [M, K]")
        m, k = int(x.shape[0]), int(x.shape[1])
        n = pw.out_features
        _require(k == pw.in_features, f"K mismatch: X has {k}, W has {pw.in_features}")
        _require(x.dtype == pw.scales.dtype, f"Dtype mismatch: X={x.dtype}, scales={pw.scales.dtype}")
        if x.dtype == torch.float16:
            dtype_id = 0
        elif x.dtype == torch.bfloat16:
            dtype_id = 1
        else:
            raise ValueError(f"Unsupported dtype {x.dtype}")

        if out is None:
            out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        else:
            _require(out.is_cuda and out.is_contiguous() and out.shape == (m, n) and out.dtype == x.dtype, "Invalid out buffer")

        if use_hadamard is None:
            use_h = 1 if (pw.hadamard_signs is not None or pw.coset_mask_u32 is not None) else 0
        else:
            use_h = 1 if use_hadamard else 0

        ws_ptr = ctypes.c_void_p(0)
        ws_floats = 0
        if workspace is not None:
            _require(workspace.is_cuda and workspace.dtype == torch.float32 and workspace.is_contiguous(), "Workspace must be contiguous CUDA float32")
            ws_ptr = ctypes.c_void_p(int(workspace.data_ptr()))
            ws_floats = int(workspace.numel())

        stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(x.device).cuda_stream))
        rc = int(
            self._fn(
                ctypes.c_void_p(int(x.data_ptr())),
                ctypes.c_void_p(int(pw.qweight.data_ptr())),
                ctypes.c_void_p(int(pw.scales.data_ptr())),
                ctypes.c_void_p(int(pw.zeros.data_ptr()) if pw.zeros is not None else 0),
                ctypes.c_void_p(int(pw.hadamard_signs.data_ptr()) if pw.hadamard_signs is not None else 0),
                ctypes.c_void_p(int(pw.coset_mask_u32.data_ptr()) if pw.coset_mask_u32 is not None else 0),
                ctypes.c_void_p(int(out.data_ptr())),
                ws_ptr,
                ctypes.c_size_t(ws_floats),
                ctypes.c_int(m),
                ctypes.c_int(n),
                ctypes.c_int(k),
                ctypes.c_int(dtype_id),
                ctypes.c_int(use_h),
                ctypes.c_int(split_k),
                stream_ptr,
            )
        )
        if rc != 0:
            raise RuntimeError(f"dory2_w4a16_linear failed with error code {rc}")
        return out
