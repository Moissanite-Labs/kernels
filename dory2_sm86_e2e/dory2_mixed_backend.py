# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room ctypes interface for libdory2_mixed_sm86.so + NVML hardware telemetry.

Zero bare asserts; 3-mode Python R4 clean (-I -B, -I -O -B, -I -B -W error).
100% CUDA-Graph capture-safe (caller-provided static buffers + current CUDA stream).
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import torch


ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _dtype_id(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.bfloat16:
        return 1
    raise ValueError(f"Unsupported activation dtype: {dtype}")


def _ptr(t: Optional[torch.Tensor]) -> ctypes.c_void_p:
    if t is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def unpack_w4_striped_fast(w_striped: torch.Tensor, n_out: int) -> torch.Tensor:
    """Exact inverse of Stage-1A V5 striped int32 [K, N//8] -> int8 codes [N, K] in [-7, 7]."""
    w_i64 = w_striped.view(torch.uint32).to(torch.int64)
    k_in = int(w_i64.shape[0])
    wi = torch.arange(n_out // 8, device=w_i64.device)
    base = (wi // 16) * 128 + (wi % 16)
    cols = torch.empty((k_in, n_out), dtype=torch.int64, device=w_i64.device)
    for j in range(8):
        cols[:, base + 16 * j] = (w_i64 >> (4 * j)) & 15
    return (cols - 7).transpose(0, 1).to(torch.int8).contiguous()


def pack_w4_rowmajor_u32(codes_nk: torch.Tensor) -> torch.Tensor:
    """Pack int8 codes [N, K] in [-7, 7] into row-major uint32 [N, K//8] with zp=8 (codes+8 in [1..15])."""
    n_out, k_in = int(codes_nk.shape[0]), int(codes_nk.shape[1])
    require(k_in % 128 == 0, f"K={k_in} must be divisible by 128")
    q = (codes_nk.to(torch.int64) + 8).reshape(n_out, k_in // 8, 8)
    packed = torch.zeros((n_out, k_in // 8), dtype=torch.int64, device=codes_nk.device)
    for bit_idx in range(8):
        packed = packed | (q[:, :, bit_idx] << (4 * bit_idx))
    return packed.to(torch.uint32).contiguous()


def pack_w4_colmajor_u8(codes_nk: torch.Tensor) -> torch.Tensor:
    """Pack int8 codes [N, K] in [-7, 7] into column-major uint8 [K, N//2] with zp=8 for sparse down_proj."""
    n_out, k_in = int(codes_nk.shape[0]), int(codes_nk.shape[1])
    require(n_out % 64 == 0 and k_in % 128 == 0, f"Invalid sparse W4 dims N={n_out}, K={k_in}")
    q_kn = (codes_nk.transpose(0, 1).contiguous().to(torch.uint8) + 8)  # [K, N]
    low = q_kn[:, 0::2]
    high = q_kn[:, 1::2]
    return (low | (high << 4)).contiguous()


def repack_w4_striped_to_dense(
    w_striped: torch.Tensor, scales_kn: torch.Tensor, n_out: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Stage-1A V5 striped W4 [K, N//8] + scales [K//128, N] -> row-major u32 [N, K//8] + scales [N, K//128]."""
    codes = unpack_w4_striped_fast(w_striped, n_out)
    qw = pack_w4_rowmajor_u32(codes)
    sc = scales_kn.transpose(0, 1).to(torch.float16).contiguous()
    return qw, sc


def repack_w4_striped_to_sparse(
    w_striped: torch.Tensor, scales_kn: torch.Tensor, n_out: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Stage-1A V5 striped W4 [K, N//8] + scales [K//128, N] -> col-major u8 [K, N//2] + scales [K//128, N]."""
    codes = unpack_w4_striped_fast(w_striped, n_out)
    qw_col = pack_w4_colmajor_u8(codes)
    sc_kn = scales_kn.to(torch.float16).contiguous()
    return qw_col, sc_kn


class NvmlMonitor:
    """Direct ctypes NVML power/energy monitor (hardware mJ counter + instant mW)."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = None
        self._handle = ctypes.c_void_p(0)
        self._available = False
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
            lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
            lib.nvmlDeviceGetTotalEnergyConsumption.restype = ctypes.c_int

            class _NvmlMemory(ctypes.Structure):
                _fields_ = [
                    ("total", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong),
                    ("used", ctypes.c_ulonglong),
                ]

            self._mem_cls = _NvmlMemory
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int

            if lib.nvmlInit_v2() == 0:
                h = ctypes.c_void_p(0)
                if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(h)) == 0:
                    self._lib = lib
                    self._handle = h
                    self._available = True
        except OSError:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def power_w(self) -> Optional[float]:
        if not self._available or self._lib is None:
            return None
        mw = ctypes.c_uint(0)
        if self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(mw)) == 0:
            return float(mw.value) / 1000.0
        return None

    def total_energy_j(self) -> Optional[float]:
        if not self._available or self._lib is None:
            return None
        mj = ctypes.c_ulonglong(0)
        if self._lib.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(mj)) == 0:
            return float(mj.value) / 1000.0
        return None

    def used_vram_mib(self) -> Optional[float]:
        if not self._available or self._lib is None:
            return None
        mem = self._mem_cls()
        if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
            return float(mem.used) / (1024.0 * 1024.0)
        return None

    def close(self) -> None:
        if self._available and self._lib is not None:
            self._lib.nvmlShutdown()
            self._available = False
            self._lib = None


class Sm86MixedBackend:
    """ctypes loader for libdory2_mixed_sm86.so (ABI v200, CUDA-Graph safe)."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        if lib_path is None:
            lib_path = Path(__file__).resolve().parent / "libdory2_mixed_sm86.so"
        require(lib_path.is_file(), f"Missing compiled CUDA library: {lib_path}")
        lib = ctypes.CDLL(str(lib_path))
        lib.dory2_mixed_abi_version.restype = ctypes.c_int
        lib.dory2_mixed_abi_version.argtypes = []
        abi = int(lib.dory2_mixed_abi_version())
        require(abi == 200, f"Unexpected dory2_mixed ABI version: {abi}")
        self._lib = lib
        self._bind()

    def _bind(self) -> None:
        lib = self._lib
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cf = ctypes.c_float
        cs = ctypes.c_size_t

        lib.dory2_mixed_w4_linear.restype = ci
        lib.dory2_mixed_w4_linear.argtypes = [vp, vp, vp, vp, vp, vp, cs, ci, ci, ci, ci, ci, ci, vp]

        lib.dory2_mixed_w8_linear.restype = ci
        lib.dory2_mixed_w8_linear.argtypes = [vp, vp, vp, vp, vp, cs, ci, ci, ci, ci, ci, ci, vp]

        lib.dory2_mixed_sparse_down_proj.restype = ci
        lib.dory2_mixed_sparse_down_proj.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]

        lib.dory2_mixed_w8_embedding.restype = ci
        lib.dory2_mixed_w8_embedding.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]

        lib.dory2_mixed_rmsnorm_adaln.restype = ci
        lib.dory2_mixed_rmsnorm_adaln.argtypes = [vp, vp, vp, vp, vp, ci, ci, cf, ci, vp]

        lib.dory2_mixed_mul_vec_inplace.restype = ci
        lib.dory2_mixed_mul_vec_inplace.argtypes = [vp, vp, ci, ci, ci, vp]

        lib.dory2_mixed_gated_residual_add.restype = ci
        lib.dory2_mixed_gated_residual_add.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]

        lib.dory2_mixed_loop_seam_entry.restype = ci
        lib.dory2_mixed_loop_seam_entry.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, cf, ci, vp]

        lib.dory2_mixed_state_update_exit.restype = ci
        lib.dory2_mixed_state_update_exit.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]

        lib.dory2_mixed_conv1d_silu_step.restype = ci
        lib.dory2_mixed_conv1d_silu_step.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]

        lib.dory2_mixed_gdp_step_fused.restype = ci
        lib.dory2_mixed_gdp_step_fused.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, vp]

        lib.dory2_mixed_gated_group_rms_norm.restype = ci
        lib.dory2_mixed_gated_group_rms_norm.argtypes = [vp, vp, vp, vp, ci, ci, ci, cf, ci, vp]

        lib.dory2_mixed_nope_gqa_decode.restype = ci
        lib.dory2_mixed_nope_gqa_decode.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp,
        ]

        lib.dory2_mixed_argmax_margin.restype = ci
        lib.dory2_mixed_argmax_margin.argtypes = [vp, vp, vp, ci, ci, ci, vp]

        lib.dory2_mixed_add_int32.restype = ci
        lib.dory2_mixed_add_int32.argtypes = [vp, ci, vp]

    @staticmethod
    def _stream(device: torch.device) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))

    @staticmethod
    def _check_rc(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{name} failed with CUDA/ABI error code {rc}")

    def w4_linear(
        self,
        x: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        workspace: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None,
        split_k: int = 0,
        force_wmma: int | bool = 0,
    ) -> torch.Tensor:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(qweight.shape[0])
        ws_floats = int(workspace.numel()) if workspace is not None else 0
        fw = int(force_wmma) if not isinstance(force_wmma, bool) else (1 if force_wmma else 0)
        rc = int(
            self._lib.dory2_mixed_w4_linear(
                _ptr(x), _ptr(qweight), _ptr(scales), _ptr(zeros), _ptr(out),
                _ptr(workspace), ctypes.c_size_t(ws_floats),
                m, n, k, _dtype_id(x.dtype), split_k, fw,
                self._stream(x.device),
            )
        )
        self._check_rc(rc, "dory2_mixed_w4_linear")
        return out

    def w8_linear(
        self,
        x: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        workspace: Optional[torch.Tensor] = None,
        split_k: int = 0,
        force_wmma: int | bool = 0,
    ) -> torch.Tensor:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(qweight.shape[0])
        ws_floats = int(workspace.numel()) if workspace is not None else 0
        fw = int(force_wmma) if not isinstance(force_wmma, bool) else (1 if force_wmma else 0)
        rc = int(
            self._lib.dory2_mixed_w8_linear(
                _ptr(x), _ptr(qweight), _ptr(scales), _ptr(out),
                _ptr(workspace), ctypes.c_size_t(ws_floats),
                m, n, k, _dtype_id(x.dtype), split_k, fw,
                self._stream(x.device),
            )
        )
        self._check_rc(rc, "dory2_mixed_w8_linear")
        return out

    def sparse_down_proj(
        self,
        up_out: torch.Tensor,
        qweight_col: torch.Tensor,
        scales_kn: torch.Tensor,
        active_idx: torch.Tensor,
        active_vals: torch.Tensor,
        d_nnz: torch.Tensor,
        out: torch.Tensor,
        *,
        is_w8: bool,
        apply_relu2: bool = True,
    ) -> torch.Tensor:
        m, k = int(up_out.shape[0]), int(up_out.shape[1])
        n = int(out.shape[1])
        rc = int(
            self._lib.dory2_mixed_sparse_down_proj(
                _ptr(up_out), _ptr(qweight_col), _ptr(scales_kn),
                _ptr(active_idx), _ptr(active_vals), _ptr(d_nnz), _ptr(out),
                m, n, k, _dtype_id(up_out.dtype), 1 if is_w8 else 0, 1 if apply_relu2 else 0,
                self._stream(up_out.device),
            )
        )
        self._check_rc(rc, "dory2_mixed_sparse_down_proj")
        return out

    def w8_embedding(
        self, token_ids: torch.Tensor, q_weight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        m = int(token_ids.numel())
        d = int(q_weight.shape[1])
        rc = int(
            self._lib.dory2_mixed_w8_embedding(
                _ptr(token_ids), _ptr(q_weight), _ptr(scales), _ptr(out),
                m, d, _dtype_id(out.dtype), self._stream(out.device),
            )
        )
        self._check_rc(rc, "dory2_mixed_w8_embedding")
        return out

    def rmsnorm_adaln(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        eps: float,
        g1: Optional[torch.Tensor] = None,
        beta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m, d = int(x.shape[0]), int(x.shape[1])
        rc = int(
            self._lib.dory2_mixed_rmsnorm_adaln(
                _ptr(x), _ptr(weight), _ptr(g1), _ptr(beta), _ptr(out),
                m, d, float(eps), _dtype_id(x.dtype), self._stream(x.device),
            )
        )
        self._check_rc(rc, "dory2_mixed_rmsnorm_adaln")
        return out

    def mul_vec_inplace(self, h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        m, d = int(h.shape[0]), int(h.shape[1])
        rc = int(
            self._lib.dory2_mixed_mul_vec_inplace(
                _ptr(h), _ptr(v), m, d, _dtype_id(h.dtype), self._stream(h.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_mul_vec_inplace")
        return h

    def gated_residual_add(
        self, x: torch.Tensor, h: torch.Tensor, out: torch.Tensor, gate: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        m, d = int(x.shape[0]), int(x.shape[1])
        rc = int(
            self._lib.dory2_mixed_gated_residual_add(
                _ptr(x), _ptr(h), _ptr(gate), _ptr(out), m, d, _dtype_id(x.dtype), self._stream(x.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_gated_residual_add")
        return out

    def loop_seam_entry(
        self,
        state: torch.Tensor,
        input_h: torch.Tensor,
        entry_norm_w: torch.Tensor,
        loop_input_out: torch.Tensor,
        x_out: torch.Tensor,
        eps: float,
        eg1: Optional[torch.Tensor] = None,
        eb: Optional[torch.Tensor] = None,
        im: Optional[torch.Tensor] = None,
    ) -> None:
        m, d = int(state.shape[0]), int(state.shape[1])
        rc = int(
            self._lib.dory2_mixed_loop_seam_entry(
                _ptr(state), _ptr(input_h), _ptr(entry_norm_w), _ptr(eg1), _ptr(eb), _ptr(im),
                _ptr(loop_input_out), _ptr(x_out), m, d, float(eps), _dtype_id(state.dtype), self._stream(state.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_loop_seam_entry")

    def state_update_exit(
        self,
        state: torch.Tensor,
        x: torch.Tensor,
        proj_out: torch.Tensor,
        sp_alpha: torch.Tensor,
        exit_gate_eff: torch.Tensor,
        state_out: torch.Tensor,
    ) -> torch.Tensor:
        m, d = int(state.shape[0]), int(state.shape[1])
        rc = int(
            self._lib.dory2_mixed_state_update_exit(
                _ptr(state), _ptr(x), _ptr(proj_out), _ptr(sp_alpha), _ptr(exit_gate_eff),
                _ptr(state_out), m, d, _dtype_id(state.dtype), self._stream(state.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_state_update_exit")
        return state_out

    def conv1d_silu_step(
        self,
        mixed: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        conv_out: torch.Tensor,
        conv_hist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = int(mixed.shape[0])
        c_dim = int(conv_weight.shape[0])
        mixed_stride = int(mixed.shape[1])
        rc = int(
            self._lib.dory2_mixed_conv1d_silu_step(
                _ptr(mixed), _ptr(conv_weight), _ptr(conv_state), _ptr(conv_hist), _ptr(conv_out),
                m, c_dim, mixed_stride, _dtype_id(mixed.dtype), self._stream(mixed.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_conv1d_silu_step")
        return conv_out

    def gdp_step_fused(
        self,
        conv_out: torch.Tensor,
        ba_out: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state: torch.Tensor,
        out: torch.Tensor,
        state_hist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = int(conv_out.shape[0])
        rc = int(
            self._lib.dory2_mixed_gdp_step_fused(
                _ptr(conv_out), _ptr(ba_out), _ptr(a_log), _ptr(dt_bias),
                _ptr(state), _ptr(state_hist), _ptr(out), m, _dtype_id(conv_out.dtype), self._stream(conv_out.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_gdp_step_fused")
        return out

    def gated_group_rms_norm(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        gate_off: int,
        eps: float,
    ) -> torch.Tensor:
        m = int(x.shape[0])
        gate_stride = int(gate.shape[1])
        rc = int(
            self._lib.dory2_mixed_gated_group_rms_norm(
                _ptr(x), _ptr(gate), _ptr(weight), _ptr(out),
                m, gate_stride, gate_off, float(eps), _dtype_id(x.dtype), self._stream(x.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_gated_group_rms_norm")
        return out

    def nope_gqa_decode(
        self,
        q_src: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        d_past_len: torch.Tensor,
        partial_o: torch.Tensor,
        partial_m: torch.Tensor,
        partial_l: torch.Tensor,
        out: torch.Tensor,
        *,
        q_off: int = 0,
        k_off: int = 0,
        v_off: int = 0,
        commit_kv: bool = True,
        num_splits: int = 8,
        gauge_ks: Optional[torch.Tensor] = None,
        gauge_kb: Optional[torch.Tensor] = None,
        gauge_vs: Optional[torch.Tensor] = None,
        gauge_vb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = int(q_src.shape[0])
        rc = int(
            self._lib.dory2_mixed_nope_gqa_decode(
                _ptr(q_src), _ptr(k_src), _ptr(v_src),
                _ptr(k_cache), _ptr(v_cache),
                _ptr(gauge_ks), _ptr(gauge_kb), _ptr(gauge_vs), _ptr(gauge_vb),
                _ptr(d_past_len), _ptr(partial_o), _ptr(partial_m), _ptr(partial_l), _ptr(out),
                m, int(q_src.shape[1]), q_off, int(k_src.shape[1]), k_off, int(v_src.shape[1]), v_off,
                1 if commit_kv else 0, num_splits, _dtype_id(q_src.dtype), self._stream(q_src.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_nope_gqa_decode")
        return out

    def argmax_margin(
        self, logits: torch.Tensor, out_tok: torch.Tensor, out_margin: Optional[torch.Tensor] = None
    ) -> None:
        m, v = int(logits.shape[0]), int(logits.shape[1])
        rc = int(
            self._lib.dory2_mixed_argmax_margin(
                _ptr(logits), _ptr(out_tok), _ptr(out_margin), m, v, _dtype_id(logits.dtype), self._stream(logits.device)
            )
        )
        self._check_rc(rc, "dory2_mixed_argmax_margin")

    def add_int32(self, d_val: torch.Tensor, delta: int) -> None:
        rc = int(self._lib.dory2_mixed_add_int32(_ptr(d_val), int(delta), self._stream(d_val.device)))
        self._check_rc(rc, "dory2_mixed_add_int32")
