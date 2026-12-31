"""Recompute the four decisions from saved trials and traces without CUDA."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ratios(times, numerator, denominator):
    a = np.asarray(times[numerator]) / np.asarray(times[denominator])
    draws = np.random.default_rng(42).choice(a, size=(2000, len(a)), replace=True)
    lo, hi = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
    return [float(np.median(a)), float(lo), float(hi)]


def evaluate(root):
    def read(name):
        return json.loads((root / name).read_text())

    seeds = (42, 43, 44)
    runs = [read(f"seed_{s}.json") for s in seeds]
    for seed, run in zip(seeds, runs):
        require(run["seed"] == seed and run["compute_cap"] == "sm_86"
                and "3080" in run["gpu_name"], "seed or GPU mismatch")
    main = runs[0]
    audit = main["kernel_audit"]
    counts = sum(audit["tails"])
    exact = (audit["stack_bytes"] == audit["max_spill_bytes"] == audit["sass_stl_ldl_total"] == 0
             and len(audit["registers_per_kernel"]) == 12
             and set(range(1, 65)).union({1023, 1024, 1025, 10000}) <= set(audit["tails"])
             and audit["bit_exact_votes_verified"] == 10 * counts
             and audit["bit_exact_preds_verified"] == counts
             and main["siliquant_a16_bridge"]["exhaustive_65536_bit_exact"] is True)
    timings = {}
    speed = True
    for row in main["latency_benchmarks"]:
        b, trials = row["batch"], row["trials_us"]
        require(all(len(ts) == 30 and all(math.isfinite(t) and t > 0 for t in ts)
                    for ts in trials.values()), "invalid trials")
        result = {key: statistics.median(ts) for key, ts in trials.items()}
        result["images_per_second"] = {key: b * 1e6 / result[key] for key in trials}
        result["speed_ci"] = ratios(trials, "fp16", "e2e")
        result["packer_ci"] = ratios(trials, "pack_base", "pack")
        result["cached_ci"] = ratios(trials, "fp16", "cached_e2e")
        result["load_variant_ci"] = ratios(trials, "kernel", "cached_kernel")
        require([round(v, 3) for v in result["speed_ci"]] == row["e2e_compact_vs_fp16_med_ci95"],
                "inconsistent speed interval")
        if b in (65536, 262144):
            speed &= result["speed_ci"][1] > 1.10 and result["packer_ci"][0] >= 2
        timings[str(b)] = result
    require(set(timings) == {"1024", "4096", "10016", "65536", "262144"}, "missing batches")

    training = {}
    train_ok = True
    for dataset, epochs in [("fashion_mnist", 120), ("synthetic_boolean_mix", 60)]:
        arms = [run["training_shootout"][dataset] for run in runs]
        stats = {}
        for arm in ("raw_tt", "wht3", "even_a16"):
            data = [a[arm] for a in arms]
            for seed, d in zip(seeds, data):
                require(d["seed"] == seed and d["epochs"] == epochs, "training protocol")
                require(sum(d["spectrum"]["anf_deg_0_1_2_3"]) == 3840, "model size")
                require(math.isclose(d["test_soft_acc"] - d["test_disc_acc"],
                                     d["discretization_gap"], abs_tol=1e-9), "gap")
            stats[arm] = {key: statistics.mean(d[key] for d in data)
                          for key in ("test_disc_acc", "discretization_gap")}
        stats["fp16"] = statistics.mean(a["fp16_mlp_64_32"]["test_fp16_acc"] for a in arms)
        stats["zero_cubics"] = all(a["even_a16"]["spectrum"]["anf_deg_0_1_2_3"][3] == 0
                                   for a in arms)
        stats["paired_wht_minus_even_pp"] = [
            round(100 * (a["wht3"]["test_disc_acc"] - a["even_a16"]["test_disc_acc"]), 6)
            for a in arms]
        stats["delta_pp"] = statistics.mean(stats["paired_wht_minus_even_pp"])
        stats["within_015_pp"] = abs(stats["delta_pp"]) <= 0.15
        stats["pass"] = (stats["wht3"]["test_disc_acc"] > stats["raw_tt"]["test_disc_acc"]
                         and stats["wht3"]["discretization_gap"] < stats["raw_tt"]["discretization_gap"]
                         and stats["zero_cubics"])
        train_ok &= stats["pass"]
        training[dataset] = stats

    def valid_power(t, file):
        trace = read(file)
        require(len(trace) == t["nvml_samples"] >= 2, "missing power trace")
        require(all(0 < w and 0 < mem and 0 <= sec <= t["elapsed_s"] for sec, w, mem in trace),
                "invalid samples")
        watts = statistics.mean(v[1] for v in trace)
        require(math.isclose(watts, t["nvml_avg_power_w"]) and
                math.isclose(t["energy_j_run"], watts*t["elapsed_s"]) and
                math.isclose(t["energy_wh_run"], t["energy_j_run"]/3600), "inconsistent energy")
        require(max(v[2] for v in trace) == t["sampled_peak_mib"], "peak mismatch")
        return t["sampled_peak_mib"] < 6656 and t["failed_polls"] == 0

    power = main["inference_power"]
    clean = valid_power(power, "inference_trace.json")
    require(power["samples"] == 8192*262144 and
            math.isclose(power["samples_per_j"], power["samples"]/power["energy_j_run"]) and
            math.isclose(power["energy_j_per_sample"], 1/power["samples_per_j"]), "wrong energy denominator")
    telemetry = {}
    for seed, run in zip(seeds, runs):
        t = run["telemetry"].copy()
        t["post_exit_mib"] = read(f"post_{seed}.json")["post_exit_mib"]
        clean &= valid_power(t, f"trace_{seed}.json")
        clean &= (t["peak_allocated_bytes"] < 6656*1024**2 and t["exit_vram_bytes"] == 0
                  and 0 <= t["post_exit_mib"][-1] < 50)
        telemetry[str(seed)] = t
    # Follow-up measurements cannot rescue a failed primary timing result.
    controls = {}
    packs = {k: read(k + ".json") for k in ("vector", "tiled")}
    width = read("width40/seed_42.json")
    require(width["training_shootout"]["fashion_mnist"]["wht3"]["spectrum"]["total_gates"] == 2880,
            "width control")
    require(all(p["spill_bytes"] == p["local_ops"] == 0 for p in packs.values()) and
            width["kernel_audit"]["max_spill_bytes"] == width["kernel_audit"]["sass_stl_ldl_total"] == 0,
            "control spills")
    require(all({65536, 262144} <= set(p["checked_sizes"]) for p in packs.values()), "untested size")
    for label, run, prefix, trace in (("width40", width, "width40/", "trace_42"),
                                      ("vector", packs["vector"], "", "vector_trace"),
                                      ("tiled", packs["tiled"], "", "tiled_trace")):
        t = run["telemetry"].copy()
        t["post_exit_mib"] = read(f"{prefix}post_{label}.json")["post_exit_mib"]
        clean &= valid_power(t, f"{prefix}{trace}.json")
        clean &= (t["peak_allocated_bytes"] < 6656*1024**2 and t["exit_vram_bytes"] == 0
                  and 0 <= t["post_exit_mib"][-1] < 50)
        telemetry[label] = t
    clean &= valid_power(width["inference_power"], "width40/inference_trace.json")
    for n in (65536, 262144):
        w = next(row for row in width["latency_benchmarks"] if row["batch"] == n)
        controls[str(n)] = dict(width40={k: statistics.median(ts) for k, ts in w["trials_us"].items()},
                                width40_load_ratio=ratios(w["trials_us"], "kernel", "cached_kernel"))
        for label, pack in packs.items():
            v = pack[str(n)]
            for trials in (v["trials_us"], w["trials_us"]):
                require(all(len(ts) == 30 and all(math.isfinite(t) and t > 0 for t in ts)
                            for ts in trials.values()), "invalid control trials")
            for key, reported in v["ratios"].items():
                require(np.allclose(ratios(v["trials_us"], *key.split("_over_")), reported,
                                    atol=1e-12, rtol=1e-12), "control ratio")
            require(all(statistics.median(ts) == v["median_us"][key]
                        for key, ts in v["trials_us"].items()), "control median")
            controls[str(n)][label] = v["median_us"]
            controls[str(n)][label + "_ratios"] = v["ratios"]
    return dict(controls=controls, gpu=main["gpu_name"], torch=main["torch_version"], kernel=audit,
                bridge=main["siliquant_a16_bridge"], timing_us=timings,
                training=training, runs=telemetry, inference_power=power,
                decisions=dict(exact=exact, speed=speed, training=train_ok, telemetry=clean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verdict = evaluate(args.directory)
    dest = args.directory / "STAGE1_VERDICT.json"
    if args.write:
        temp = dest.with_suffix(".tmp")
        with temp.open("w") as stream:
            json.dump(verdict, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, dest)
        fd = os.open(args.directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    else:
        require(verdict == json.loads(dest.read_text()), "verdict differs")
    print(json.dumps(verdict["decisions"], sort_keys=True))


if __name__ == "__main__":
    main()
