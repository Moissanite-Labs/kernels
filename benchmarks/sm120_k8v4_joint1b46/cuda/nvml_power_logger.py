#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real 10 Hz NVML GPU power and energy telemetry logger (ctypes libnvidia-ml, zero pip deps)."""

import argparse
import csv
import ctypes
import json
import signal
import subprocess
import time


class NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class NvmlSampler:
    def __init__(self, gpu_index=0):
        self.gpu_index = gpu_index
        self.backend = "none"
        self.lib = None
        self.handle = ctypes.c_void_p()
        self.gpu_name = "unknown"
        self.power_limit_w = None
        for libname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.CDLL(libname)
                if lib.nvmlInit_v2() == 0:
                    handle = ctypes.c_void_p()
                    if (
                        lib.nvmlDeviceGetHandleByIndex_v2(
                            ctypes.c_uint(gpu_index), ctypes.byref(handle)
                        )
                        == 0
                    ):
                        self.lib = lib
                        self.handle = handle
                        self.backend = "libnvidia-ml.so.1"
                        name_buf = ctypes.create_string_buffer(128)
                        if lib.nvmlDeviceGetName(handle, name_buf, ctypes.c_uint(128)) == 0:
                            self.gpu_name = name_buf.value.decode("utf-8", errors="replace")
                        pl = ctypes.c_uint(0)
                        if lib.nvmlDeviceGetPowerManagementLimit(handle, ctypes.byref(pl)) == 0:
                            self.power_limit_w = pl.value / 1000.0
                        break
            except OSError:
                continue
        if self.backend == "none":
            self.backend = "nvidia-smi"

    def sample(self):
        if self.backend == "libnvidia-ml.so.1":
            power_mw = ctypes.c_uint(0)
            rc_p = self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(power_mw))
            power_w = (power_mw.value / 1000.0) if rc_p == 0 else float("nan")

            sm_clk = ctypes.c_uint(0)
            rc_c = self.lib.nvmlDeviceGetClockInfo(
                self.handle, ctypes.c_uint(1), ctypes.byref(sm_clk)
            )
            sm_mhz = int(sm_clk.value) if rc_c == 0 else -1

            temp_c = ctypes.c_uint(0)
            rc_t = self.lib.nvmlDeviceGetTemperature(
                self.handle, ctypes.c_uint(0), ctypes.byref(temp_c)
            )
            temp = int(temp_c.value) if rc_t == 0 else -1

            util = NvmlUtilization()
            rc_u = self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util))
            gpu_u = int(util.gpu) if rc_u == 0 else -1
            mem_u = int(util.memory) if rc_u == 0 else -1
            return power_w, sm_mhz, temp, gpu_u, mem_u

        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={self.gpu_index}",
                "--query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return (
            float(parts[0]),
            int(float(parts[1])),
            int(float(parts[2])),
            int(float(parts[3])),
            int(float(parts[4])),
        )

    def close(self):
        if self.lib is not None:
            try:
                self.lib.nvmlShutdown()
            except Exception:
                pass


def summarize_csv(csv_path, summary_path, backend, gpu_name, power_limit_w):
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                p = float(r["power_w"])
                t = float(r["mono_s"])
                if p == p:
                    rows.append(
                        (
                            t,
                            p,
                            r["phase"],
                            int(r["sm_clock_mhz"]),
                            int(r["temp_c"]),
                            int(r["gpu_util_pct"]),
                        )
                    )
            except (ValueError, KeyError):
                continue

    def compute_stats(sub):
        if not sub:
            return {
                "samples": 0,
                "duration_s": 0.0,
                "nvml_avg_power_w": 0.0,
                "nvml_min_power_w": 0.0,
                "nvml_peak_power_w": 0.0,
                "energy_j": 0.0,
                "energy_wh_run": 0.0,
                "avg_sm_clock_mhz": 0.0,
                "max_temp_c": 0,
                "avg_gpu_util_pct": 0.0,
            }
        ps = [x[1] for x in sub]
        ts = [x[0] for x in sub]
        duration_s = max(0.0, ts[-1] - ts[0])
        energy_j = 0.0
        for i in range(len(sub) - 1):
            dt = ts[i + 1] - ts[i]
            if dt > 0.0:
                energy_j += 0.5 * (ps[i] + ps[i + 1]) * dt
        if len(sub) == 1:
            energy_j = ps[0] * 0.1
            duration_s = 0.1
        return {
            "samples": len(sub),
            "duration_s": round(duration_s, 6),
            "nvml_avg_power_w": round(sum(ps) / len(ps), 4),
            "nvml_min_power_w": round(min(ps), 4),
            "nvml_peak_power_w": round(max(ps), 4),
            "energy_j": round(energy_j, 6),
            "energy_wh_run": round(energy_j / 3600.0, 8),
            "avg_sm_clock_mhz": round(sum(x[3] for x in sub) / len(sub), 2),
            "max_temp_c": max(x[4] for x in sub),
            "avg_gpu_util_pct": round(sum(x[5] for x in sub) / len(sub), 2),
        }

    overall = compute_stats(rows)
    if overall["duration_s"] > 0 and overall["samples"] > 1:
        overall["sampling_hz_actual"] = round((overall["samples"] - 1) / overall["duration_s"], 3)
    else:
        overall["sampling_hz_actual"] = 0.0

    phases = {}
    phase_names = []
    for r in rows:
        if r[2] not in phases:
            phases[r[2]] = []
            phase_names.append(r[2])
        phases[r[2]].append(r)

    phase_summaries = {name: compute_stats(phases[name]) for name in phase_names}

    payload = {
        "backend": backend,
        "gpu_name": gpu_name,
        "power_limit_w": power_limit_w,
        "overall": overall,
        "phases": phase_summaries,
        "energy_disclaimer": (
            "Board-level GPU power sampled at ~10 Hz via NVML (libnvidia-ml.so.1) reflects total "
            "board rail draw including idle/static leakage, VRAM/GDDR7 rails, PCIe/fan/VRM losses, "
            "ambient thermal drift, and sensor averaging latency. Values report board-level "
            "empirical energy telemetry, not isolated on-die logic or Landauer energy."
        ),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--phase-file", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    stop_flag = [False]

    def handle_sig(signum, frame):
        stop_flag[0] = True

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    sampler = NvmlSampler(gpu_index=args.gpu)
    period = 1.0 / max(args.hz, 1.0)
    t0 = time.monotonic()

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "epoch_s",
                "mono_s",
                "phase",
                "power_w",
                "sm_clock_mhz",
                "temp_c",
                "gpu_util_pct",
                "mem_util_pct",
            ]
        )
        next_t = t0
        while not stop_flag[0]:
            now_m = time.monotonic()
            now_e = time.time()
            phase = "IDLE"
            try:
                with open(args.phase_file, "r", encoding="utf-8") as pf:
                    val = pf.read().strip()
                    if val:
                        phase = val
            except OSError:
                pass
            try:
                pw, clk, temp, gu, mu = sampler.sample()
                writer.writerow(
                    [f"{now_e:.4f}", f"{now_m - t0:.6f}", phase, f"{pw:.3f}", clk, temp, gu, mu]
                )
                f.flush()
            except Exception:
                pass
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(min(sleep_s, period))
            else:
                next_t = time.monotonic()

    sampler.close()
    summarize_csv(args.csv, args.summary, sampler.backend, sampler.gpu_name, sampler.power_limit_w)


if __name__ == "__main__":
    main()
