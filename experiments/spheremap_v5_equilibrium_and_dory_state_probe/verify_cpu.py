"""Recompute analysis tables with the standard library. Never import a device runtime."""

import ast
import bisect
import csv
import gzip
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from policy import decide

DISCLAIMER = "Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def near(a, b, tol=1e-7):
    check(math.isclose(a, b, abs_tol=tol, rel_tol=tol), (a, b))


def read(name):
    return json.loads((RESULT / (name + ".json")).read_text())


def audit():
    manifest = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        path = ROOT / name
        check(path not in manifest and path.is_file() and not path.is_symlink(), name)
        manifest[path] = sha
    files = {p for p in ROOT.rglob("*") if p.is_file() and p != ROOT / "SHA256SUMS"}
    check(files == set(manifest), "manifest coverage")
    for path in files:
        raw = path.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == manifest[path], path)
        check(
            path.suffix in {".md", ".py", ".cu", ".txt", ".sh", ".json", ".gz", ".mib"}
            and not raw.startswith(b"\x7fELF"),
            path,
        )
        if path.suffix == ".py":
            check(
                not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(raw))),
                path,
            )
    check(
        not any(p.name == "__pycache__" or p.is_symlink() for p in ROOT.rglob("*")),
        "tree",
    )


def telemetry(name, timings):
    stage = read(name + ".nvml")
    post = int((RESULT / (name + ".mib")).read_text())
    with gzip.open(RESULT / (name + ".csv.gz"), "rt") as f:
        data = list(csv.DictReader(f))
    ts = [float(r["t"]) for r in data]
    watts = [float(r["power"]) for r in data]
    mem = [float(r["memory_mib"]) for r in data]
    check(all(a < b for a, b in zip(ts, ts[1:])) and min(watts) > 0, "sampling")
    check(
        stage["success"]
        and stage["cleanup_bytes"] == 0
        and 0 <= post < 50
        and max(mem) <= 5632,
        name,
    )
    near(stage["nvml_peak_mib"], max(mem))
    for r in [stage, *timings]:
        a, b = r["start"], r["end"]
        i = bisect.bisect_left(ts, a)
        j = bisect.bisect_right(ts, b)
        check(
            ts[0] <= a < b <= ts[-1]
            and j - i == r["sample_count"]
            and r["target_hz"] == 100
            and r["disclaimer"] == DISCLAIMER,
            name,
        )
        check(
            r["measured_hz"] >= 80
            and r["source"].startswith("pynvml")
            and r["unknown_bits"] == 0,
            "sensor",
        )
        near(max(ts[k + 1] - ts[k] for k in range(i, j - 1)), r["max_sample_gap_s"])
        near((j - i - 1) / (ts[j - 1] - ts[i]), r["measured_hz"])
        joules = 0.0
        for k in range(max(0, i - 1), min(j, len(ts) - 1)):
            lo, hi = max(a, ts[k]), min(b, ts[k + 1])
            slope = (watts[k + 1] - watts[k]) / (ts[k + 1] - ts[k])
            joules += (hi - lo) * (watts[k] + slope * ((hi + lo) / 2 - ts[k]))
        near(joules / 3600, r["energy_wh_run"])
        near(joules / (b - a), r["nvml_avg_power_w"])
        if "tps" in r:
            near(r["tokens"] / (b - a), r["tps"])
            near(r["tokens"] / joules, r["energy_tok_per_j"])
        if "peak_mib" in r:
            near(max(mem[i:j]), r["peak_mib"])
    return [
        name,
        stage["sample_count"],
        stage["measured_hz"],
        max(mem),
        stage["energy_wh_run"],
        stage["cleanup_bytes"],
        post,
    ]


def med(rows):
    return [st.median(r[key] for r in rows) for key in ("tps", "energy_tok_per_j")]


def loop(name, d):
    check(
        d["train_tokens"] == 3145728
        and d["steps"] == 3072
        and d["arm"] + str(d["seed"]) == name,
        "training",
    )
    test = d["test"]
    for split in (d["validation"], test):
        for k, loss in zip((0, 1, 2, 3, 7), split["nll"]):
            check(len(loss) == 4096, "targets")
            near(math.exp(st.mean(loss)), split["ppl"][k])
        delta = split["delta"]
        for i in range(3):
            ratios = [x / max(y, 1.0e-30) for x, y in zip(delta[i + 1], delta[i])]
            near(st.mean(ratios), split["rho_mean"][i])
            near(max(ratios), split["rho_max"][i])
            rem = st.mean(delta[i]) * sum(
                math.prod(split["rho_max"][i:j]) for j in range(i + 1, 4)
            )
            bound = split["bound"][i]
            near(rem, bound["mean_hidden"])
            near(math.sqrt(2) * d["spectral"] * rem, bound["mean_gap_bound"])
            check(bound["violations"] == 0 and bound["certified_flips"] == 0, "audit")
    p4, p8 = test["ppl"][3], test["ppl"][7]
    runs = d["decode"]
    order = ["fixed", "strict", "budget"]
    check(
        [r["name"] for r in runs]
        == [n for i in range(3) for n in order[i:] + order[:i]],
        "interleave",
    )
    base = med([r for r in runs if r["name"] == "fixed"])
    for r in runs:
        check(len(r["ids"]) == r["tokens"] == 1024, "length")
        near(sum(a == b for a, b in zip(r["ids"], runs[0]["ids"])), r["match"])
    rows = {}
    for policy, budget in (("strict", 0), ("budget", 20)):
        gate = d["gates"][policy]
        selected = decide(d["validation"], budget)
        check(all(gate[k] == v for k, v in selected.items()), "calibration")
        rule = gate["best"]
        i = rule["k"] - 1
        take = [v <= rule["tau"] for v in test["delta"][i]]
        flips = sum(t and f for t, f in zip(take, test["flip"][i]))
        near(flips, gate["test_flips"])
        near(4 - (3 - i) * st.mean(take), gate["test_passes"])
        rr = [r for r in runs if r["name"] == policy]
        check(
            len(rr) == 3 and all(r["ids"] == rr[0]["ids"] for r in rr),
            "generation repeats",
        )
        speed, eff = med(rr)
        rows[policy] = [
            p4,
            p8,
            p8 / p4,
            flips,
            gate["test_passes"],
            rr[0]["passes"],
            rr[0]["match"],
            *base,
            speed,
            eff,
            speed / base[0],
            eff / base[1],
        ]
    return rows


def quant(d, n):
    results = {}
    teacher = next(iter(d["arms"].values()))
    if n == 4096:
        names = ["fp16", "nf4", "adaptive", "v4", "v5", "v5_row"]
        order = sorted(
            (r["start"], key) for key in names for r in d["arms"][key]["decode"]
        )
        check(
            [k for _, k in order]
            == [k for i in range(5) for k in names[i:] + names[:i]],
            "interleave",
        )
    for arm, r in list(d["arms"].items()) + [
        (a + " repair", r) for a, r in d["repair"].items()
    ]:
        check(r["tokens"] == n == 512 * len(r["windows"]), "targets")
        for col, values in zip(r["columns"], zip(*r["windows"])):
            near(sum(values) / n, r[col])
        for p in ("", "calibrated_", "matched_"):
            near(math.exp(r[p + "nll"]), r[p + "ppl"])
        near(r["nll"] - teacher["nll"], r["kl"] + r["residual"], 2e-6)
        near(r["temperature"] * r["fit"][-1][0], 1)
        check(abs(r["fit"][-1][2]) < 1e-5, "stationarity")
        if arm.startswith("v5") and "repair" not in arm:
            check([a for a, _ in d["choices"][arm]] == [0.25, 0.5], "alpha grid")
            near(min(d["choices"][arm], key=lambda a: a[1])[0], r["alpha"])
            check(r["bpw"] <= 4.35, "budget")
        runs = r.get("decode", [])
        if runs:
            check(
                len(runs) == 5 and len({a["sha"] for a in runs}) == 1, "graph repeats"
            )
        results[arm] = [
            r.get("bpw"),
            r.get("alpha"),
            *[
                r[k]
                for k in (
                    "ppl",
                    "kl",
                    "top1",
                    "top5",
                    "std",
                    "entropy",
                    "temperature",
                    "calibrated_ppl",
                    "matched_ppl",
                    "teacher_std_ratio",
                    "residual",
                )
            ],
            *(med(runs) if runs else [None, None]),
        ]
    return results


def dory(d):
    p = d["validation"]["positions"]
    for name in ("cosine", "margin"):
        bad = sorted((x for x, e in zip(p[name], p["flip"]) if e), reverse=True)
        near(bad[2] if len(bad) > 2 else -1.0e9, d["thresholds"][name])
    near(sorted(p["cosine"])[255], d["thresholds"]["stress"])
    check(len(d["live"]) == 12, "runs")
    check(
        len(d["feedback"]) == 3 and all(len(v) == 3 for v in d["feedback"].values()),
        "feedback",
    )
    for split in ("validation", "test"):
        positions = d[split]["positions"]
        probe = d[split]["bridges"]["256"]
        near(math.exp(st.mean(positions["nll"])), probe["ppl"])
        near(math.exp(st.mean(positions["ref_nll"])), d[split]["reference"])
        near(st.mean(positions["kl"]), probe["kl"])
        check(512 - sum(positions["flip"]) == probe["matches"], "bridge probe")
    ref = {r["prompt"]: r["ids"] for r in d["live"] if r["name"] == "fixed"}
    out = {}
    for name, forced in d["forced"].items():
        rr = [r for r in d["live"] if r["name"] == name]
        check(
            len(rr) == 3
            and all(len(r["ids"]) == len(r["exit"]) == r["tokens"] == 128 for r in rr),
            "live",
        )
        check(sum(len(f["nll"]) for f in forced) == 512, "test")
        match = sum(a == b for r in rr for a, b in zip(r["ids"], ref[r["prompt"]]))
        out[name] = [
            match,
            384
            if name == "fixed"
            else sum(
                a == b
                for j, f in enumerate(d["feedback"][name])
                for a, b in zip(f["ids"], ref[j], strict=True)
            ),
            100 * st.mean(f for r in rr for f in r["exit"]),
            *med(rr),
            max(r["peak_mib"] for r in rr),
            math.exp(st.mean(x for f in forced for x in f["nll"])),
            st.mean(x for f in forced for x in f["kl"]),
            sum(
                a == b
                for f, g in zip(forced, d["forced"]["fixed"])
                for a, b in zip(f["top"], g["top"])
            ),
        ]
    ablation = {}
    ref = d["ablation"]["repair"]
    for name, row in d["ablation"].items():
        check(row["exit"] == [True, False] * 64, "schedule")
        ablation[name] = [
            sum(a != b for a, b in zip(row["top"][1::2], ref["top"][1::2])),
            st.mean(row["kl"][1::2]),
        ]
    for name in ("margin", "cosine"):
        for j, r in enumerate(d["feedback"][name]):
            actual = next(
                a for a in d["live"] if a["name"] == name and a["prompt"] == j
            )
            first = next(
                (i for i, (x, y) in enumerate(zip(r["ids"], ref_ids(d, j))) if x != y),
                128,
            )
            check(actual["ids"][: first + 1] == r["ids"][: first + 1], "causal prefix")
    return out, ablation


def ref_ids(d, index):
    return next(
        a["ids"] for a in d["live"] if a["name"] == "fixed" and a["prompt"] == index
    )


def verdict(ok):
    return "PASS" if ok else "FAIL"


def table(header, rows):
    print()
    print("| " + " | ".join(header.split()) + " |")
    print("|" + " --- |" * len(header.split()))
    for row in rows:
        print(
            "| "
            + " | ".join(
                "n/a" if x is None else f"{x:.5f}" if isinstance(x, float) else str(x)
                for x in row
            )
            + " |"
        )


def main():
    audit()
    stages = [telemetry("probe-inputs", [])]
    print("# Replayed measurements")
    for model, n in (("qwen", 4096), ("gemma", 16384)):
        d = read(model)
        rows = quant(d, n)
        print("\n##", model.capitalize())
        table(
            "Format Bits Alpha PPL KL Top1% Top5% SD Entropy T Calibrated Matched Ratio Residual tok/s tok/J",
            [[name, *r] for name, r in rows.items()],
        )
        if model == "qwen":
            v, nf = rows["v5"], rows["nf4"]
            check(len(d["arms"]["v5"]["decode"]) == 5, "repetitions")
            gates = [
                v[2] < 8.643 and v[2] < nf[2],
                v[9] < nf[9],
                v[3] < 0.066 and v[3] < nf[3],
                v[4] > 89.2 and v[4] > nf[4],
                v[13] >= 131 and v[13] > nf[13],
            ]
            print(
                "\nJoint gate",
                verdict(all(gates)),
                "for PPL, calibrated PPL, KL, agreement and throughput",
                *[verdict(g) for g in gates],
            )
        stages.append(
            telemetry(
                "qwen-all" if model == "qwen" else "gemma-text",
                [r for a in d["arms"].values() for r in a.get("decode", [])],
            )
        )
    print("\n## Recurrent models")
    values = {}
    controls = {}
    spec = []
    policies = []
    for arm in "ABC":
        for seed in (11, 22, 33):
            key = f"{arm}{seed}"
            d = read("loops-" + key)
            batch = (d["batches_sha"], d["corpus"], d["params"])
            check(controls.setdefault(seed, batch) == batch, "unmatched training")
            values[key] = loop(key, d)
            stages.append(telemetry("loops-" + key, [d["training"], *d["decode"]]))
            t = d["test"]
            for rule, gate in d["gates"].items():
                choice = gate["best"]
                policies.append(
                    [
                        key,
                        rule,
                        choice["k"],
                        f"{choice['tau']:.10g}",
                        choice["flips"],
                        gate["test_flips"],
                        len(set(d["decode"][0]["ids"])),
                    ]
                )
            spec.append(
                [
                    key,
                    d["spectral"],
                    *t["rho_max"],
                    *[x["certified"] for x in t["bound"]],
                ]
            )
    check(len({v[0] for v in controls.values()}) == 3, "batch independence")
    header = "Arm Policy PPL4 PPL8 Ratio Flips TestPass LivePass Match Fixed/s Fixed/J Exit/s Exit/J Speed Efficiency"
    table(header, [[key, p, *r] for key, v in values.items() for p, r in v.items()])
    averages = []
    for arm in "ABC":
        for policy in ("strict", "budget"):
            group = [v[policy] for k, v in values.items() if k.startswith(arm)]
            good = lambda row: (
                row[2] <= 1.02
                and row[11] >= 1.15
                and row[12] >= 1.10
                and row[6] / 1024 >= 0.995
                and row[3] <= 20
            )
            averages.append(
                [
                    arm,
                    policy,
                    *[f"{st.mean(col):.4f}±{st.stdev(col):.4f}" for col in zip(*group)],
                    verdict(good(list(map(st.mean, zip(*group))))),
                    verdict(all(map(good, group))),
                ]
            )
    table(header + " MeanGate EverySeed", averages)
    table(
        "Arm Rule Pass Threshold ValidationFlips TestFlips DistinctFixedIDs", policies
    )
    table("Arm Spectral Max2/1 Max3/2 Max4/3 Certified1 Certified2 Certified3", spec)
    d = read("dory")
    print("\n## Dory")
    rows, ablation = dory(d)
    stages.append(telemetry("bridge-dory", d["live"]))
    table(
        "Map Match/512 PPL KL",
        [
            [name, r["matches"], r["ppl"], r["kl"]]
            for name, r in d["test"]["bridges"].items()
        ],
    )
    table(
        "Policy Live/384 Replay/384 Exit% tok/s tok/J PeakMiB PPL KL Forced/512",
        [[k, *r] for k, r in rows.items()],
    )
    gates = []
    for name, cut in d["thresholds"].items():
        vals = [name, cut]
        for split in ("validation", "test"):
            pos = d[split]["positions"]
            take = [s > cut for s in pos["cosine" if name == "stress" else name]]
            vals.extend(
                [
                    sum(take),
                    sum(a and b for a, b in zip(take, pos["flip"], strict=True)),
                ]
            )
        gates.append(vals)
    table("Rule Threshold ValExits ValFlips ProbeExits ProbeFlips", gates)
    table("Cache Flips/64 KL", [[k, *r] for k, r in ablation.items()])
    check(
        {a[0] for a in stages} == {p.name[:-10] for p in RESULT.glob("*.nvml.json")},
        "stage coverage",
    )
    print("\n## Stage totals")
    table("Stage Samples Hz PeakMiB Wh LiveB ExitMiB", stages)
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
