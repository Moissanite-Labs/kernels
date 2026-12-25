#!/usr/bin/env python3
"""Build and run the SM 8.6 fixture and benchmark inside the GPU guard."""

import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
WARMUPS = 20
REPEATS = 100
SIZES = (1024, 65536, 1048576)
FLAGS = ("-std=c++17", "-arch=sm_86", "--ftz=false", "--ptxas-options=-v")


class Memory(ct.Structure):
    _fields_ = [("version", ct.c_uint)] + [
        (field, ct.c_ulonglong) for field in ("total", "reserved", "free", "used")
    ]


class Utilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


class Nvml:
    """Device-level samples from the NVIDIA driver, acquired outside CUDA timing."""

    def __enter__(self):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.call("nvmlInit_v2")
        try:
            self.device = ct.c_void_p()
            self.call("nvmlDeviceGetHandleByIndex_v2", ct.c_uint(0), ct.byref(self.device))
        except BaseException:
            self.call("nvmlShutdown")
            raise
        return self

    def __exit__(self, *exc):
        self.call("nvmlShutdown")

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status != 0:
            raise RuntimeError(f"{name} returned NVML status {status}")

    def sample(self):
        memory = Memory(version=ct.sizeof(Memory) | (2 << 24))
        utilization = Utilization()
        self.call("nvmlDeviceGetMemoryInfo_v2", self.device, ct.byref(memory))
        self.call("nvmlDeviceGetUtilizationRates", self.device, ct.byref(utilization))
        metrics = {
            "memory_used_bytes": memory.used,
            "memory_reserved_bytes": memory.reserved,
            "memory_total_bytes": memory.total,
            "gpu_utilization_pct": utilization.gpu,
            "memory_utilization_pct": utilization.memory,
        }
        for key, call, args in (
            ("power_mw", "nvmlDeviceGetPowerUsage", ()),
            ("temperature_c", "nvmlDeviceGetTemperature", (ct.c_uint(0),)),
            ("sm_clock_mhz", "nvmlDeviceGetClockInfo", (ct.c_uint(1),)),
            ("memory_clock_mhz", "nvmlDeviceGetClockInfo", (ct.c_uint(2),)),
        ):
            value = ct.c_uint()
            self.call(call, self.device, *args, ct.byref(value))
            metrics[key] = value.value
        return metrics


def smi(query):
    rows = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=10
    )
    return [[value.strip() for value in fields] for fields in csv.reader(rows.splitlines()) if fields]


def idle_state(nvml):
    rows = smi("--query-gpu=memory.used")
    if len(rows) != 1:
        raise RuntimeError("the benchmark requires a single visible NVIDIA GPU")
    apps = smi("--query-compute-apps=pid")
    memory = nvml.sample()
    return {
        "nvidia_smi_memory_used_mib": int(rows[0][0]),
        "nvml_memory_used_bytes": memory["memory_used_bytes"],
        "nvml_system_reserved_bytes": memory["memory_reserved_bytes"],
        "compute_processes": len(apps),
    }


def idle_passed(state):
    return (
        state["nvidia_smi_memory_used_mib"] < 50
        and state["nvml_memory_used_bytes"] < 50 * MIB
        and state["compute_processes"] == 0
    )


def teardown(nvml):
    # The native child owns CUDA allocations and has already exited. Optional
    # PyTorch is inspected here without creating another CUDA context.
    state = {}
    if importlib.util.find_spec("torch") is not None:
        import torch

        state.update(
            pytorch_allocated_bytes=torch.cuda.memory_allocated(0),
            pytorch_reserved_bytes=torch.cuda.memory_reserved(0),
            pytorch_cuda_initialized=torch.cuda.is_initialized(),
        )
    for _ in range(50):
        state.update(idle_state(nvml))
        if idle_passed(state):
            break
        time.sleep(0.1)
    state["passed"] = idle_passed(state) and (
        state.get("pytorch_allocated_bytes", 0) == 0
        and state.get("pytorch_reserved_bytes", 0) == 0
        and not state.get("pytorch_cuda_initialized", False)
    )
    return state


def run_native(binary, fixture, nvml):
    stop = threading.Event()
    started = time.monotonic()
    stage = "startup"
    samples, rows, errors = [], [], []

    def sample_loop():
        try:
            while not stop.is_set():
                label = stage
                elapsed_ms = round((time.monotonic() - started) * 1000, 3)
                samples.append({"elapsed_ms": elapsed_ms, "stage": label, **nvml.sample()})
                stop.wait(0.1)
        except RuntimeError as exc:
            errors.append(str(exc))

    watcher = threading.Thread(target=sample_loop)
    watcher.start()
    try:
        with subprocess.Popen([binary, fixture], stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                row = json.loads(line)
                if "stage" in row:
                    stage = row["stage"]
                else:
                    rows.append(row)
            status = proc.wait()
    finally:
        stop.set()
        watcher.join()
    if errors:
        raise RuntimeError(errors[0])
    if not samples:
        raise RuntimeError("missing NVML benchmark samples")
    return status, rows, samples


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def latencies(values):
    if len(values) != REPEATS or any(not math.isfinite(v) or v <= 0 for v in values):
        raise RuntimeError("invalid CUDA event samples")
    return {"p50_us": statistics.median(values), "p95_us": p95(values), "samples_us": values}


def overhead(on, off):
    return 100 * (on / off - 1)


def plane_results(rows):
    if tuple(row["windows"] for row in rows) != SIZES:
        raise RuntimeError("incomplete quadrature and shadow benchmark")
    quadrature, shadow = {}, {}
    for row in rows:
        n = row["windows"]
        lop3, baseline, off, on = (
            latencies(row[key]) for key in ("lop3_us", "dp4a_us", "shadow_off_us", "shadow_on_us")
        )
        speedup = baseline["p50_us"] / lop3["p50_us"]
        quadrature[n] = {
            "lop3": lop3,
            "unpack_int8_dot_int32": baseline,
            "lop3_windows_per_second": n * 1e6 / lop3["p50_us"],
            "baseline_windows_per_second": n * 1e6 / baseline["p50_us"],
            "p50_speedup": speedup,
            "p95_speedup": baseline["p95_us"] / lop3["p95_us"],
            "greater_than_1_2x": speedup > 1.2,
        }
        delta = [overhead(a, b) for a, b in zip(on["samples_us"], off["samples_us"], strict=True)]
        shadow[n] = {
            "off": off,
            "on": on,
            "p50_overhead_pct": overhead(on["p50_us"], off["p50_us"]),
            "p95_overhead_pct": overhead(on["p95_us"], off["p95_us"]),
            "paired_p50_overhead_pct": statistics.median(delta),
            "paired_p95_overhead_pct": p95(delta),
            "less_than_1_pct_p95": overhead(on["p95_us"], off["p95_us"]) < 1,
        }
    return quadrature, shadow


def tie_results(rows):
    arms = ("fixed", "atomic_serial", "atomic_warp_partials")
    if [(row["weight_layout"], row["arm"]) for row in rows] != [
        (layout, arm) for layout in ("W8", "W4") for arm in arms
    ]:
        raise RuntimeError("incomplete tie benchmark")
    layouts = {"W8": {}, "W4": {}}
    for row in rows:
        if row["launches"] != REPEATS or len(row["wrong_pairs_by_launch"]) != REPEATS:
            raise RuntimeError("incomplete tie launches")
        row["latency"] = latencies(row.pop("latency_us"))
        layouts[row.pop("weight_layout")][row.pop("arm")] = row
    for results in layouts.values():
        fixed = results["fixed"]
        fixed["zero_flip_gate"] = (
            fixed["wrong_winner_launches"] == 0
            and fixed["changed_winner_launches_vs_first"] == 0
            and fixed["wrong_bf16_values"] == 0
        )
        for arm in arms[1:]:
            baseline = results[arm]
            baseline["fixed_overhead_pct"] = {
                f"p{p}": overhead(fixed["latency"][f"p{p}_us"], baseline["latency"][f"p{p}_us"])
                for p in (50, 95)
            }
    return layouts


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") != "1":
        parser.error("run through host_resource_guard.py with the documented limits")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("CUDA_VISIBLE_DEVICES must be 0")
    compiler = subprocess.check_output(["nvcc", "--version"], text=True).splitlines()
    source_names = (
        "bench_lop3_mu4.cu", "bench_rtx3080.py", "lop3_mu4_kernel.cu",
        "ref_lop3_mu4.py", "verify_cpu_ref.py",
    )
    with tempfile.TemporaryDirectory(prefix="lop3_mu4_") as scratch:
        binary = Path(scratch) / "bench"
        fixture = Path(scratch) / "fixture.txt"
        cpu = subprocess.check_output(
            [sys.executable, "-I", "-B", HERE / "verify_cpu_ref.py", "--emit-fixture", fixture],
            text=True,
        )
        build = subprocess.run(
            ["nvcc", *FLAGS, "bench_lop3_mu4.cu", "-o", binary],
            cwd=HERE, text=True, capture_output=True, check=False,
        )
        if build.returncode:
            sys.stderr.write(build.stderr)
            build.check_returncode()
        with Nvml() as nvml:
            before = idle_state(nvml)
            if not idle_passed(before):
                raise RuntimeError(f"GPU ceased to be idle before benchmark start: {before}")
            name, driver = smi("--query-gpu=name,driver_version")[0]
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                status, rows, samples = run_native(binary, fixture, nvml)
            finally:
                after = teardown(nvml)
                print(json.dumps({"gpu_teardown": after}), file=sys.stderr)
        if status != 0:
            raise RuntimeError(f"native benchmark exited {status}: {rows[:1]}")
        parity, = (row["parity"] for row in rows if "parity" in row)
        quadrature, shadow = plane_results([row for row in rows if "windows" in row])
        ties = tie_results([row for row in rows if "weight_layout" in row])
        report = {
            "schema_version": 1,
            "started_utc": started,
            "gpu": {"name": name, "driver": driver, "compute_capability": "8.6"},
            "compiler": {"version": compiler[-2], "flags": FLAGS},
            "weights_downloaded": 0,
            "fixture_sha256": digest(fixture),
            "source_sha256": {name: digest(HERE / name) for name in source_names},
            "cpu_fixture_verification": json.loads(cpu),
            "method": {
                "timing": "Synchronized CUDA events. Arms rotate first position. Nearest-rank p95.",
                "warmups_per_arm": WARMUPS,
                "timed_repeats_per_arm": REPEATS,
                "plane_seed": 341,
                "threads_per_plane_block": 128,
                "shadow": "Synthetic device observer with four extra block sums. Inputs stay on device.",
                "relu2": "M=1, K=8191, N=256. All-zero reference column in each of 128 pairs.",
            },
            "parity": parity,
            "quadrature": quadrature,
            "shadow": shadow,
            "relu2": ties,
            "nvml": {
                "sample_interval_ms": 100,
                "before": before,
                "samples": samples,
                "disclaimer": "Asynchronous device telemetry. NVML power on this GPU is averaged over one second, which can span multiple arms. Memory in use and system-reserved memory are reported separately.",
                "teardown": after,
            },
        }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if parity["mismatches"] == 0 and after["passed"] and all(
        arms["fixed"]["zero_flip_gate"] for arms in ties.values()
    ) else 1


if __name__ == "__main__":
    sys.exit(main())
