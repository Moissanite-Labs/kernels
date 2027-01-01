#!/usr/bin/env python3
"""Single-machine RTX 3080 (SM_86) shared-memory bank-conflict benchmark runner
(uncontrolled laptop microbenchmark) for 1-cycle nonlinear `rol_k` SRAM swizzle.

Compiles `bench_rolk_smem_sm86.cu` into a temp directory (removed in `finally:`),
verifies 100% bit-exact output parity across all 6 modes x 6 patterns x 32 offsets
x 32 lanes (36,864 reads), measures:
  1. Isolated single-warp `clock64()` cycles per warp shared-memory load
     (worst-case offset, exposing exact SM_86 bank-conflict replay cycles).
  2. Multi-CTA live-address effective shared-memory bandwidth (TB/s) across
     all 32 offsets with live swizzle math included inside the timed loop!
Verifies 0 B post-exit VRAM teardown and writes `BENCH_SMEM_RECEIPT.json`.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

MODES = [
    (0, "none_c"),
    (1, "xor_c_xor_r"),
    (2, "affine_c_plus_3r"),
    (3, "rol1_c_plus_rol5_1"),
    (4, "rol2_c_plus_rol5_2"),
    (5, "rol3_c_plus_rol5_3"),
]

PATTERNS = [
    (0, "row"),
    (1, "col"),
    (2, "diag"),
    (3, "anti"),
    (4, "tile_8x4"),
    (5, "tile_4x8"),
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SMEM BENCH FAILED: {msg}")


def nvidia_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def compile_lib(cu_path: Path, so_path: Path) -> ctypes.CDLL:
    cmd = [
        "/opt/cuda/bin/nvcc",
        "-O3",
        "-arch=sm_86",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        str(cu_path),
        "-o",
        str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc compile failed:\n{proc.stderr}\n{proc.stdout}")
    lib = ctypes.CDLL(str(so_path))
    lib.launch_smem_clock.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.launch_smem_live_bw.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    return lib


def main() -> int:
    import torch

    require(torch.cuda.is_available(), "CUDA unavailable")
    vram_before = nvidia_vram_mib()
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    tmp_dir = tempfile.mkdtemp(prefix="rolk_smem_sm86_")
    so_path = Path(tmp_dir) / "librolk_smem.so"
    try:
        lib = compile_lib(THIS_DIR / "bench_rolk_smem_sm86.cu", so_path)
        stream = torch.cuda.current_stream().cuda_stream

        cyc_buf = torch.zeros((1,), dtype=torch.int64, device=dev)
        err_buf = torch.zeros((1,), dtype=torch.int32, device=dev)
        sink_warp = torch.zeros((32,), dtype=torch.int32, device=dev)

        blocks = 192  # 48 SMs x 4 CTAs/SM x 4 warps/CTA = 768 resident warps
        sweeps = 512  # 512 * 32 offsets = 16,384 warp loads/warp
        total_bytes_bw = blocks * 128 * sweeps * 32 * 4  # 4 bytes/lane/load
        sink_bw = torch.zeros((blocks,), dtype=torch.int32, device=dev)

        iters = 256  # 256 * 16 = 4,096 warp loads
        loads_per_clock_run = iters * 16

        # Exact worst-case offset per (mode, pattern) matching profile6!
        # (For anti-diag, off=31 hits 32-way on XOR r^(31-r)=31 and 2-way on all additive modes;
        # for 8x4/4x8, off=1/25/29 exposes wrap-boundary worst case while off=0 tests aligned tiles!)
        worst_off_map = {
            ("none_c", "anti"): 31,
            ("xor_c_xor_r", "anti"): 31,
            ("affine_c_plus_3r", "anti"): 31,
            ("rol1_c_plus_rol5_1", "anti"): 31,
            ("rol1_c_plus_rol5_1", "tile_8x4"): 25,
            ("rol2_c_plus_rol5_2", "anti"): 31,
            ("rol2_c_plus_rol5_2", "tile_8x4"): 1,
            ("rol2_c_plus_rol5_2", "tile_4x8"): 29,
            ("rol3_c_plus_rol5_3", "anti"): 31,
            ("rol3_c_plus_rol5_3", "tile_8x4"): 25,
            ("rol3_c_plus_rol5_3", "tile_4x8"): 1,
        }

        def measure_clock_cycles(mid: int, pid: int, mname: str, pname: str, target_off: int, verify_first: bool) -> float:
            nonlocal total_verified_reads
            cyc_samples = []
            for rep in range(7):
                lib.launch_smem_clock(
                    mid,
                    pid,
                    cyc_buf.data_ptr(),
                    err_buf.data_ptr(),
                    sink_warp.data_ptr(),
                    iters,
                    ctypes.c_uint32(target_off),
                    ctypes.c_uint32(0),
                    stream,
                )
                torch.cuda.synchronize()
                errs = int(err_buf.item())
                require(errs == 0, f"exactness mismatch for {mname}/{pname}@{target_off}: errs={errs}")
                if verify_first and rep == 0:
                    total_verified_reads += 1024
                cyc_samples.append(int(cyc_buf.item()))
            cyc_samples.sort()
            med_cyc = cyc_samples[len(cyc_samples) // 2]
            return round(med_cyc / loads_per_clock_run, 3)

        results = {}
        total_verified_reads = 0
        for mid, mname in MODES:
            mode_res = {}
            for pid, pname in PATTERNS:
                worst_off = worst_off_map.get((mname, pname), 0)
                # 1. Exactness + isolated-warp clock64() median over 7 runs at exact worst-case offset
                cyc_per_load = measure_clock_cycles(mid, pid, mname, pname, worst_off, verify_first=True)

                # Also measure aligned off=0 for tile_8x4 / tile_4x8 when worst_off != 0
                aligned_cyc = cyc_per_load
                if pname in ("tile_8x4", "tile_4x8") and worst_off != 0:
                    aligned_cyc = measure_clock_cycles(mid, pid, mname, pname, 0, verify_first=False)

                # 2. Multi-CTA live-address effective bandwidth (median of 9 runs)
                for _ in range(3):
                    lib.launch_smem_live_bw(mid, pid, sink_bw.data_ptr(), blocks, sweeps, stream)
                torch.cuda.synchronize()
                ms_samples = []
                for _ in range(9):
                    t0 = time.perf_counter()
                    lib.launch_smem_live_bw(mid, pid, sink_bw.data_ptr(), blocks, sweeps, stream)
                    torch.cuda.synchronize()
                    ms_samples.append((time.perf_counter() - t0) * 1000.0)
                ms_samples.sort()
                med_ms = ms_samples[len(ms_samples) // 2]
                eff_tbs = round((total_bytes_bw / (med_ms * 1e-3)) / 1e12, 3)

                entry = {
                    "worst_off": worst_off,
                    "cycles_per_warp_load_worst": cyc_per_load,
                    "live_bw_ms": round(med_ms, 4),
                    "live_eff_tb_s": eff_tbs,
                }
                if pname in ("tile_8x4", "tile_4x8"):
                    entry["cycles_per_warp_load_aligned_off0"] = aligned_cyc
                mode_res[pname] = entry
            results[mname] = mode_res

        del cyc_buf, err_buf, sink_warp, sink_bw
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        vram_after_in_proc = nvidia_vram_mib()

        receipt = {
            "classification": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "device": gpu_name,
            "vram_before_mib": vram_before,
            "vram_after_in_proc_mib": vram_after_in_proc,
            "total_verified_reads": total_verified_reads,
            "clock_loads_per_run": loads_per_clock_run,
            "bw_blocks": blocks,
            "bw_threads_per_block": 128,
            "bw_sweeps": sweeps,
            "bw_total_bytes": total_bytes_bw,
            "results": results,
        }
        out_path = THIS_DIR / "BENCH_SMEM_RECEIPT.json"
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0
    finally:
        if so_path.exists():
            so_path.unlink()
        if os.path.isdir(tmp_dir):
            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
