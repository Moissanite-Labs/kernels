#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate a saved measurement and evaluate compound gates without weights."""

from pathlib import Path
import json
import math
import sys


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verdict(test):
    return "WIN" if test else "OBSTRUCTION"


def gates(data):
    check(data["layers"] == 30 and data["labels"] == 4064 and
          data["diagnostic_queries"] == 1080 and data["calibration_tokens"] == 4096 and
          abs(data["reference_ppl"]-37.89682) < 0.01, "baseline")
    check(0 < data["peak_rss_kib"]*10 < 13*1024**2, "RSS")
    check(data["model"] == "HuggingFaceTB/SmolLM2-135M", "model")
    m = data["microbench"]
    speed = m["576"]["monarch"]["mvec_s"] > m["576"]["padded"]["mvec_s"]
    memory = m["576"]["monarch"]["width"] < m["576"]["padded"]["width"]
    crest = {d: m[d]["shift"]["worst_crest"]/m[d]["monarch"]["worst_crest"]
             for d in ("576", "768", "1536")}
    spikes = min(crest.values()) >= 1.5

    rot = data["rotation"]
    quality = []
    for bits in ("2", "4", "8"):
        for arm in ("monarch", "shift", "disjoint", "padded"):
            row = rot[bits][arm]
            check(all(math.isfinite(x) and x > 0 for x in row.values()) and
                  row["recall16"] <= 1 and row["ppl"] >= 1, "rotation metrics")
        a, b = rot[bits]["monarch"], rot[bits]["shift"]
        for field in ("k_sqnr_db", "v_sqnr_db", "q_sqnr_db", "hidden_sqnr_db"):
            if a[field] < b[field]:
                quality.append(f"{bits}b {field}")
        for field in ("kl", "k_only_kl", "q_only_kl"):
            if a[field] > b[field]:
                quality.append(f"{bits}b {field}")
    temporal = {}
    for bits in ("2", "3"):
        arms = data["temporal"][bits]
        for name in ("centered", "dpcm", "ema", "med3", "phi2", "frame4", "frame8"):
            row = arms[name]
            check(all(math.isfinite(x) and x > 0 for x in row.values()) and
                  row["recall16"] <= 1 and row["ppl"] >= 1, "temporal metrics")
        phi, med, base = (arms[k] for k in ("phi2", "med3", "centered"))
        temporal[bits] = {
            "distortion_vs_med3": verdict(all(phi[f] < med[f] for f in
                                              ("k_mae", "v_mae", "k_rmse", "v_rmse"))),
            "task_vs_centered": verdict(phi["ppl"] <= base["ppl"] and
                                        phi["recall16"] >= base["recall16"] and
                                        phi["kl"] <= base["kl"]),
            "block_mean_v_vs_centered": verdict(all(phi[f] < base[f] for f in
                                                   ("v_low_mae", "v_low_rmse"))),
        }
    r = data["routing"]
    check(r["tsan_readers"] == 8 and r["keys"] == 3072 and r["queries"] == 128 and r["capacity"] == 2048 and
          r["evicted"] == r["reused"] == 1024 and r["stale_ids"] == r["rebuilds"] == 0,
          "reuse")
    check(0 <= r["early_exits"] < r["visited"] and 0 < r["search_p99_us"] < math.inf and
          0 <= r["mass16"] <= min(r["optimal_mass16"], r["active_mass"]) <= 1 and
          all(0 <= r[k] <= 1 for k in ("weighted_recall16", "recall16", "active_recall16")) and
          r["full_to_routed_kl"] == "+Infinity" and r["conditional_kl"] >= 0 and
          r["routed_to_full_kl"] >= -math.log(r["mass16"])-1e-10, "routing measures")
    p = data["pade"]
    check(abs(p["boundary_error"]-p["reduced_max"]) < 1e-10 and
          abs(p["first_raw_milliradian"]-0.94669942176754) < 1e-10 and
          abs(p["first_raw_centiradian"]-1.52821356162684) < 1e-10, "phase crossover")
    return dict(rotation=verdict(spikes and speed and memory and not quality),
                spike_ratios=crest, throughput=verdict(speed), width=verdict(memory),
                behind_shift=quality, temporal=temporal,
                pade_half_rad_1mrad=verdict(p["raw_half_rad"] < 0.001),
                pade_raw_1mrad=verdict(p["raw_max"] < 0.001),
                pade_reduced_1mrad=verdict(p["reduced_max"] < 0.001))


def main():
    result = json.loads(Path(sys.argv[1]).read_text())
    if len(sys.argv) == 3:
        current = json.loads(Path(sys.argv[2]).read_text())
        for d in (192, 576, 768, 896, 1152, 1536, 3072, 3840):
            for arm in ("monarch", "shift", "disjoint", "padded"):
                old = result["microbench"][str(d)][arm]
                new = current[str(d)][arm]
                for field in ("min_blocks", "width", "max_nonzero", "worst_crest"):
                    check(math.isclose(old[field], new[field], rel_tol=1e-6), field)
                check(new["mvec_s"] > 0 and old["mvec_s"] > 0, "clock")
    print(json.dumps(gates(result), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
