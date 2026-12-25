# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room sm_86 GPU numerical parity + bandwidth + CUDA-Graph 124-layer benchmark.

MUST be executed strictly via host_resource_guard.py --exec --min-mem-gib 12 --require-gpu-idle
when the RTX 3080 Laptop GPU is idle (K-06). Zero bare asserts; clean GPU teardown to 0 B.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
import torch.nn.functional as F

from dory2_shapes import DORY2_FUSED_SPECS, DORY2_UNFUSED_SPECS, MatrixSpec
from dory2_w4a16 import (
    Sm86W4A16Backend,
    dequantize_w4a16_g128,
    make_walsh_coset_mask,
    quantize_w4a16_g128,
    reference_w4a16_linear,
)
from dory2_w4a16_triton import triton_w4a16_linear

# RTX 3080 Laptop theoretical GDDR6 peak bandwidth (256-bit @ 12 Gbps -> 384 GB/s)
RTX3080_LAPTOP_PEAK_GBS = 384.0


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _time_cuda_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / float(iters)


def _time_wall_us(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return ((t1 - t0) * 1e6) / float(iters)


def run_parity_suite(backend: Sm86W4A16Backend) -> dict[str, Any]:
    """Verify numerical parity (max_abs_err < 1e-2) across all Dory 2.0 modes, dtypes, and M."""
    torch.manual_seed(33910)
    cases = [
        # (label, M, N, K, dtype, asym, use_hadamard, split_k)
        ("smallN_a_proj_M1_fp16_sym", 1, 96, 3072, torch.float16, False, False, 0),
        ("smallN_b_proj_M4_fp16_asym", 4, 288, 3072, torch.float16, True, False, 0),
        ("smallN_loop_down_M8_bf16_sym", 8, 256, 3072, torch.bfloat16, False, False, 0),
        ("smallK_loop_up_M1_fp16_sym", 1, 3072, 256, torch.float16, False, False, 0),
        ("smallK_loop_up_M4_bf16_asym", 4, 3072, 256, torch.bfloat16, True, False, 0),
        ("square_out_proj_M1_fp16_sym", 1, 3072, 3072, torch.float16, False, False, 0),
        ("square_out_proj_M2_fp16_asym", 2, 3072, 3072, torch.float16, True, False, 0),
        ("square_out_proj_M4_bf16_sym", 4, 3072, 3072, torch.bfloat16, False, False, 0),
        ("square_out_proj_M8_bf16_asym", 8, 3072, 3072, torch.bfloat16, True, False, 0),
        ("mlp_up_M1_fp16_sym", 1, 12288, 3072, torch.float16, False, False, 0),
        ("mlp_down_M1_fp16_sym", 1, 3072, 12288, torch.float16, False, False, 0),
        ("mlp_down_M4_fp16_asym", 4, 3072, 12288, torch.float16, True, False, 0),
        ("gdp_fused_in_M1_fp16_sym", 1, 14720, 3072, torch.float16, False, False, 0),
        ("attn_fused_qkv_M4_fp16_sym", 4, 5120, 3072, torch.float16, False, False, 0),
        # H_128 Hadamard + signs fused inside sm_86 kernel (M=1, M=4, M=16)
        ("hadamard_out_M1_fp16_sym", 1, 3072, 3072, torch.float16, False, True, 0),
        ("hadamard_mlp_down_M4_fp16_asym", 4, 3072, 12288, torch.float16, True, True, 0),
        ("hadamard_g6_splitk_M16_fp16_sym", 16, 3072, 3072, torch.float16, False, True, 4),
        # G6 Split-K (M >= 16)
        ("g6_splitk_a_proj_M16_fp16_sym", 16, 96, 3072, torch.float16, False, False, 8),
        ("g6_splitk_out_M16_fp16_asym", 16, 3072, 3072, torch.float16, True, False, 4),
        ("g6_splitk_mlp_up_M32_fp16_sym", 32, 12288, 3072, torch.float16, False, False, 2),
        ("g6_splitk_mlp_down_M64_bf16_sym", 64, 3072, 12288, torch.bfloat16, False, False, 2),
        ("g6_direct_M128_fp16_sym", 128, 3072, 3072, torch.float16, False, False, 1),
    ]

    results = []
    worst_fp16_err = 0.0
    worst_bf16_err = 0.0
    workspace = torch.empty((8 * 64 * 12288,), dtype=torch.float32, device="cuda")

    for label, m, n, k, dtype, asym, use_h, sk in cases:
        w = (torch.randn((n, k), dtype=torch.float32) * (0.5 / (k ** 0.5))).to(dtype)
        x = (torch.randn((m, k), dtype=torch.float32) * 0.5).to(dtype).cuda()
        signs = torch.where(torch.randint(0, 2, (k,)) == 1, 1, -1).to(torch.int8) if use_h else None
        pw = quantize_w4a16_g128(w, asymmetric=asym, out_dtype=dtype, hadamard_signs=signs).to("cuda")

        y_cuda = backend.linear(x, pw, workspace=workspace, split_k=sk)
        # Reference dequant matmul in FP16/BF16 (FP32-accumulated exact semantics)
        y_ref = reference_w4a16_linear(x, pw)
        err = float((y_cuda.float() - y_ref.float()).abs().max().item())
        # Also verify Triton parity on non-Hadamard FP16 cases
        triton_err = None
        if not use_h and dtype == torch.float16 and m in (1, 4, 16, 32):
            y_tri = triton_w4a16_linear(x, pw, workspace=workspace, split_k=sk)
            triton_err = float((y_tri.float() - y_ref.float()).abs().max().item())
            _require(triton_err < 1e-2, f"Triton parity failed on {label}: {triton_err}")

        tol = 1e-2 if dtype == torch.float16 else 2.5e-2
        _require(err < tol, f"CUDA parity failed on {label}: max_abs_err={err} >= {tol}")
        if dtype == torch.float16:
            worst_fp16_err = max(worst_fp16_err, err)
        else:
            worst_bf16_err = max(worst_bf16_err, err)

        results.append(
            {
                "case": label,
                "shape": [m, n, k],
                "dtype": "fp16" if dtype == torch.float16 else "bf16",
                "asym": asym,
                "hadamard": use_h,
                "cuda_max_abs_err": round(err, 6),
                "triton_max_abs_err": round(triton_err, 6) if triton_err is not None else None,
            }
        )
        del w, x, pw, y_cuda, y_ref

    # 96/32 orthogonal Walsh coset crosstalk verification LIVE on sm_86 GPU!
    n_c, k_c = 1024, 3072
    w_c = (torch.randn((n_c, k_c), dtype=torch.float32) * 0.02).to(torch.float16)
    x_c = (torch.randn((4, k_c), dtype=torch.float32) * 0.5).to(torch.float16).cuda()
    signs_c = torch.where(torch.randint(0, 2, (k_c,)) == 1, 1, -1).to(torch.int8)
    mask_base = make_walsh_coset_mask(96, offset=0)
    mask_ctx = make_walsh_coset_mask(32, offset=96)
    pw_base = quantize_w4a16_g128(w_c, asymmetric=False, out_dtype=torch.float16, hadamard_signs=signs_c, coset_mask_bits=mask_base).to("cuda")
    # Run kernel with disjoint 32-mode context coset mask on X -> MUST be identically 0.0!
    pw_cross = quantize_w4a16_g128(w_c, asymmetric=False, out_dtype=torch.float16, hadamard_signs=signs_c, coset_mask_bits=mask_ctx).to("cuda")
    pw_test = pw_base
    pw_test.coset_mask_u32 = pw_cross.coset_mask_u32
    y_cross = backend.linear(x_c, pw_test, use_hadamard=True)
    gpu_crosstalk_max = float(y_cross.abs().max().item())
    _require(gpu_crosstalk_max < 1e-4, f"GPU coset crosstalk non-zero: {gpu_crosstalk_max}")

    # Chunked parity check on full lm_head (131072, 3072) without allocating 805 MiB FP16 weight
    # Quantize a 16384x3072 representative slice (exact same kernel geometry, <55 MiB peak)
    w_lm = (torch.randn((16384, 3072), dtype=torch.float32) * 0.015).to(torch.float16)
    x_lm = (torch.randn((1, 3072), dtype=torch.float32) * 0.5).to(torch.float16).cuda()
    pw_lm = quantize_w4a16_g128(w_lm, asymmetric=False, out_dtype=torch.float16).to("cuda")
    y_lm_cuda = backend.linear(x_lm, pw_lm)
    y_lm_ref = reference_w4a16_linear(x_lm, pw_lm)
    lm_err = float((y_lm_cuda.float() - y_lm_ref.float()).abs().max().item())
    _require(lm_err < 1e-2, f"lm_head slice parity failed: {lm_err}")
    worst_fp16_err = max(worst_fp16_err, lm_err)

    del workspace, w_c, x_c, pw_base, pw_cross, y_cross, w_lm, x_lm, pw_lm, y_lm_cuda, y_lm_ref
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "num_cases_passed": len(results),
        "worst_fp16_max_abs_err": round(worst_fp16_err, 6),
        "worst_bf16_max_abs_err": round(worst_bf16_err, 6),
        "gpu_walsh_coset_crosstalk_max": round(gpu_crosstalk_max, 8),
        "lm_head_16k_slice_max_abs_err": round(lm_err, 6),
        "cases": results,
    }


def run_shape_benchmarks(backend: Sm86W4A16Backend) -> dict[str, Any]:
    """Benchmark achieved GB/s & latency across exact Dory 2.0 4B shapes (CUDA vs Triton vs FP16)."""
    torch.manual_seed(33911)
    # Deduplicate exact shapes from Dory 2.0 unfused + fused manifests (excluding 131072 lm_head handled separately)
    key_shapes: list[tuple[str, int, int, int, int]] = [
        # (name, N, K, k4_calls_unfused, k4_calls_fused)
        ("mlp.up_proj", 12288, 3072, 53, 53),
        ("mlp.down_proj", 3072, 12288, 53, 53),
        ("gdp.fused_in_proj", 14720, 3072, 0, 56),
        ("gdp.v_proj", 9216, 3072, 56, 0),
        ("attn.fused_qkv_proj", 5120, 3072, 0, 15),
        ("gdp.out_proj/z/q/o/su", 3072, 3072, 56 + 56 + 15 + 15 + 4, 56 + 15 + 4),
        ("gdp.k_proj", 1536, 3072, 56, 0),
        ("attn.k_proj/v_proj", 1024, 3072, 30, 0),
        ("gdp.q_proj", 512, 3072, 56, 0),
        ("gdp.b_proj", 288, 3072, 56, 0),
        ("loop_cond.down_proj", 256, 3072, 110, 110),
        ("loop_cond.up_proj", 3072, 256, 110, 110),
        ("gdp.a_proj", 96, 3072, 56, 0),
    ]

    m_list = [1, 4, 8, 16, 32]
    workspace = torch.empty((8 * 32 * 14720,), dtype=torch.float32, device="cuda")
    rows = []

    projected_unfused_k4_ms: dict[int, float] = {m: 0.0 for m in m_list}
    projected_fused_k4_ms: dict[int, float] = {m: 0.0 for m in m_list}
    projected_triton_fused_k4_ms: dict[int, float] = {m: 0.0 for m in m_list}
    projected_fp16_fused_k4_ms: dict[int, float] = {m: 0.0 for m in m_list}

    for name, n, k, unf_calls, fus_calls in key_shapes:
        w = (torch.randn((n, k), dtype=torch.float32) * 0.02).to(torch.float16)
        pw = quantize_w4a16_g128(w, asymmetric=False, out_dtype=torch.float16).to("cuda")
        w_fp16_gpu = w.cuda()
        spec = MatrixSpec(name, n, k, 1, 1, max(unf_calls, fus_calls), "BENCH")

        for m in m_list:
            x = torch.randn((m, k), dtype=torch.float16, device="cuda")
            y_out = torch.empty((m, n), dtype=torch.float16, device="cuda")

            cuda_us = _time_cuda_us(lambda: backend.linear(x, pw, out=y_out, workspace=workspace), warmup=10, iters=60)
            triton_us = _time_cuda_us(lambda: triton_w4a16_linear(x, pw, out=y_out, workspace=workspace), warmup=10, iters=40)
            fp16_us = _time_cuda_us(lambda: F.linear(x, w_fp16_gpu), warmup=10, iters=60)

            w4_bytes = spec.total_traffic_bytes(m, group_size=128, asymmetric=False)
            cuda_gbs = (w4_bytes / 1e9) / (cuda_us / 1e6)
            triton_gbs = (w4_bytes / 1e9) / (triton_us / 1e6)
            fp16_bytes = spec.fp16_weight_bytes() + m * (k + n) * 2
            fp16_gbs = (fp16_bytes / 1e9) / (fp16_us / 1e6)

            projected_unfused_k4_ms[m] += (cuda_us * unf_calls) / 1000.0
            projected_fused_k4_ms[m] += (cuda_us * fus_calls) / 1000.0
            projected_triton_fused_k4_ms[m] += (triton_us * fus_calls) / 1000.0
            projected_fp16_fused_k4_ms[m] += (fp16_us * fus_calls) / 1000.0

            rows.append(
                {
                    "name": name,
                    "N": n,
                    "K": k,
                    "M": m,
                    "w4_bytes": w4_bytes,
                    "cuda_us": round(cuda_us, 2),
                    "cuda_gbs": round(cuda_gbs, 2),
                    "cuda_pct_peak": round(100.0 * cuda_gbs / RTX3080_LAPTOP_PEAK_GBS, 1),
                    "triton_us": round(triton_us, 2),
                    "triton_gbs": round(triton_gbs, 2),
                    "fp16_us": round(fp16_us, 2),
                    "fp16_gbs": round(fp16_gbs, 2),
                    "speedup_vs_triton": round(triton_us / max(cuda_us, 1e-6), 2),
                    "speedup_vs_fp16": round(fp16_us / max(cuda_us, 1e-6), 2),
                }
            )
            del x, y_out

        del w, pw, w_fp16_gpu
        torch.cuda.empty_cache()

    # Also measure lm_head (131072, 3072) W4A16 alone (207.7 MiB W4 weight, 0 FP16 copy)
    lm_w = torch.randint(0, 2**31 - 1, (131072, 3072 // 8), dtype=torch.int32, device="cuda").to(torch.uint32)
    lm_sc = torch.ones((131072, 3072 // 128), dtype=torch.float16, device="cuda") * 0.01
    from dory2_w4a16 import PackedW4Weight
    pw_lm = PackedW4Weight(qweight=lm_w, scales=lm_sc, zeros=None, out_features=131072, in_features=3072)
    lm_spec = MatrixSpec("lm_head", 131072, 3072, 1, 1, 1, "LM_HEAD")
    lm_bench = {}
    for m in (1, 4, 8):
        x = torch.randn((m, 3072), dtype=torch.float16, device="cuda")
        y = torch.empty((m, 131072), dtype=torch.float16, device="cuda")
        cuda_us = _time_cuda_us(lambda: backend.linear(x, pw_lm, out=y), warmup=8, iters=30)
        triton_us = _time_cuda_us(lambda: triton_w4a16_linear(x, pw_lm, out=y), warmup=6, iters=20)
        b_tot = lm_spec.total_traffic_bytes(m, group_size=128, asymmetric=False)
        lm_bench[f"M{m}"] = {
            "cuda_us": round(cuda_us, 2),
            "cuda_gbs": round((b_tot / 1e9) / (cuda_us / 1e6), 2),
            "cuda_pct_peak": round(100.0 * ((b_tot / 1e9) / (cuda_us / 1e6)) / RTX3080_LAPTOP_PEAK_GBS, 1),
            "triton_us": round(triton_us, 2),
            "speedup_vs_triton": round(triton_us / max(cuda_us, 1e-6), 2),
        }
        del x, y
    del lm_w, lm_sc, pw_lm, workspace
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "peak_gbs_ref": RTX3080_LAPTOP_PEAK_GBS,
        "shapes": rows,
        "lm_head_w4": lm_bench,
        "projected_k4_body_ms": {
            f"M{m}": {
                "cuda_unfused_782ops_ms": round(projected_unfused_k4_ms[m], 3),
                "cuda_fused_472ops_ms": round(projected_fused_k4_ms[m], 3),
                "triton_fused_472ops_ms": round(projected_triton_fused_k4_ms[m], 3),
                "fp16_fused_472ops_ms": round(projected_fp16_fused_k4_ms[m], 3),
                "cuda_fused_plus_lm_w4_ms": round(
                    projected_fused_k4_ms[m] + (lm_bench[f"M{m}"]["cuda_us"] / 1000.0 if f"M{m}" in lm_bench else 0.0), 3
                ),
            }
            for m in m_list
        },
    }


def run_cudagraph_124layer_benchmark(backend: Sm86W4A16Backend) -> dict[str, Any]:
    """Capture & replay exact 124-layer k=4 Dory 2.0 GEMV topology (472 fused & 782 unfused ops).

    Holds one shared weight per unique shape (~72 MiB VRAM total, <100 MiB) and runs the EXACT
    124-layer k=4 sequence (I=14, 4x R=24, O=14) comparing eager CPU dispatch vs CUDA Graph replay,
    plus verifying 0.0 bit-identical output between eager and CUDA-Graph capture!
    """
    torch.manual_seed(33912)
    m = 1

    # Allocate unique body weights (~71.5 MiB total W4 VRAM, well under 100 MiB!)
    fused_specs_body = [s for s in DORY2_FUSED_SPECS if s.name != "lm_head"]
    unfused_specs_body = [s for s in DORY2_UNFUSED_SPECS if s.name != "lm_head"]

    def _bench_topology(label: str, specs: list[MatrixSpec]) -> dict[str, Any]:
        weights = {}
        x_bufs = {}
        y_bufs = {}
        for s in specs:
            w = (torch.randn((s.out_features, s.in_features), dtype=torch.float32) * 0.01).to(torch.float16)
            weights[s.name] = quantize_w4a16_g128(w, asymmetric=False, out_dtype=torch.float16).to("cuda")
            if s.in_features not in x_bufs:
                x_bufs[s.in_features] = torch.randn((m, s.in_features), dtype=torch.float16, device="cuda") * 0.25
            y_bufs[s.name] = torch.empty((m, s.out_features), dtype=torch.float16, device="cuda")
            del w

        # Build interleaved schedule mirroring 124-layer Dory 2.0 k=4 execution order
        # (alternating large matrices to defeat L2 caching on 4 MiB sm_86 L2!)
        remaining = {s.name: s.k4_calls for s in specs}
        schedule: list[MatrixSpec] = []
        spec_map = {s.name: s for s in specs}
        order = [s.name for s in specs]
        while any(v > 0 for v in remaining.values()):
            for nm in order:
                if remaining[nm] > 0:
                    schedule.append(spec_map[nm])
                    remaining[nm] -= 1

        def _run_all() -> None:
            for s in schedule:
                backend.linear(x_bufs[s.in_features], weights[s.name], out=y_bufs[s.name])

        # Reference eager output for bit-exact graph parity check
        _run_all()
        torch.cuda.synchronize()
        eager_snap = {nm: buf.clone() for nm, buf in y_bufs.items()}

        # Measure eager wall-clock (includes Python + CUDA launch overhead!)
        eager_wall_ms = _time_wall_us(_run_all, warmup=3, iters=15) / 1000.0

        # Capture CUDA Graph on non-default stream (standard PyTorch CUDAGraph protocol)
        for buf in y_bufs.values():
            buf.zero_()
        g_stream = torch.cuda.Stream()
        g_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(g_stream):
            for _ in range(3):
                _run_all()
        torch.cuda.current_stream().wait_stream(g_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=g_stream):
            _run_all()
        torch.cuda.synchronize()

        # Verify bit-identical output (0.0 diff vs eager!)
        graph.replay()
        torch.cuda.synchronize()
        max_graph_diff = 0.0
        for nm, snap in eager_snap.items():
            d = float((y_bufs[nm].float() - snap.float()).abs().max().item())
            if d > max_graph_diff:
                max_graph_diff = d
        _require(max_graph_diff == 0.0, f"CUDA Graph output diverged from eager: {max_graph_diff}")

        graph_wall_ms = _time_wall_us(graph.replay, warmup=5, iters=30) / 1000.0
        graph_gpu_ms = _time_cuda_us(graph.replay, warmup=5, iters=30) / 1000.0
        dispatch_saved_ms = max(0.0, eager_wall_ms - graph_wall_ms)

        peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
        del graph, eager_snap, weights, x_bufs, y_bufs, g_stream
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "topology": label,
            "num_gemv_ops_k4": len(schedule),
            "eager_wall_ms": round(eager_wall_ms, 3),
            "graph_wall_ms": round(graph_wall_ms, 3),
            "graph_gpu_ms": round(graph_gpu_ms, 3),
            "dispatch_overhead_saved_ms": round(dispatch_saved_ms, 3),
            "graph_vs_eager_speedup": round(eager_wall_ms / max(graph_wall_ms, 1e-6), 3),
            "eager_vs_graph_max_diff": max_graph_diff,
            "peak_allocated_mib": round(peak_vram_mib, 2),
        }

    torch.cuda.reset_peak_memory_stats(0)
    res_fused = _bench_topology("dory2_k4_124L_fused_body", fused_specs_body)
    torch.cuda.reset_peak_memory_stats(0)
    res_unfused = _bench_topology("dory2_k4_124L_unfused_body", unfused_specs_body)
    return {"fused": res_fused, "unfused": res_unfused}


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean-room sm_86 GPU parity + bandwidth + CUDA-Graph bench")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    args = parser.parse_args()

    _require(torch.cuda.is_available(), "CUDA GPU is required")
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    backend = Sm86W4A16Backend()

    parity = run_parity_suite(backend)
    shapes = run_shape_benchmarks(backend)
    graphs = run_cudagraph_124layer_benchmark(backend)

    gc.collect()
    torch.cuda.empty_cache()
    end_alloc = int(torch.cuda.memory_allocated(0))
    _require(end_alloc == 0, f"GPU memory not cleanly freed: {end_alloc} bytes remain")

    report = {
        "schema": "dory2.sm86_kernels.gpu_bench.v1",
        "device_name": dev_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "end_memory_allocated_bytes": end_alloc,
        "parity": parity,
        "shape_benchmarks": shapes,
        "cudagraph_124layer_k4": graphs,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"device": dev_name, "cc": f"sm_{cc[0]}{cc[1]}", "parity_passed": parity["num_cases_passed"], "worst_fp16_err": parity["worst_fp16_max_abs_err"], "worst_bf16_err": parity["worst_bf16_max_abs_err"], "cudagraph_124layer_k4": graphs, "projected_k4_body_ms": shapes["projected_k4_body_ms"], "lm_head_w4": shapes["lm_head_w4"], "end_alloc_bytes": end_alloc}, indent=2))


if __name__ == "__main__":
    main()
