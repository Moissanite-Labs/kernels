"""Independent replay of energy integrals, paired scores and thresholds."""

from pathlib import Path
import bisect
import csv
import json
import math
import gzip
import statistics as stats

ROOT = Path(__file__).resolve().parents[1] / "results"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def near(a, b):
    check(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8), (a, b))


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def table(header, rows):
    def line(row):
        print("| " + " | ".join(str(x) for x in row) + " |")

    print()
    line(header.split())
    line(["---"] * len(header.split()))
    for row in rows:
        check(len(row) == len(header.split()), row)
        line(row)
    print()


def board(name, runs):
    stage = load(name + ".nvml")
    exit_mib = int((ROOT / (name + ".mib")).read_text())
    check(
        0 <= exit_mib <= 10
        and (
            (
                name == "attempt"
                and not stage["success"]
                and stage["cleanup_bytes"] is None
            )
            or (stage["cleanup_bytes"] == 0 and stage["success"])
        ),
        name,
    )
    with gzip.open(ROOT / (name + ".csv.gz"), "rt") as f:
        data = list(csv.DictReader(f))
    times = [float(r["t"]) for r in data]
    watts = [float(r["power"]) for r in data]
    peak = max(float(r["memory_mib"]) for r in data)
    check(
        peak <= (5939.2 if name == "decode-dense" else 5632)
        and all(a < b for a, b in zip(times, times[1:])),
        name,
    )
    near(peak, stage["nvml_peak_mib"])
    for r in [stage, *runs]:
        a, b, n = r["start"], r["end"], r["tokens"]
        i = bisect.bisect_left(times, a)
        j = bisect.bisect_right(times, b)
        check(
            times[0] <= a < b <= times[-1]
            and r["sample_count"] == j - i >= 2
            and n > 0,
            name,
        )
        hz = (j - i - 1) / (times[j - 1] - times[i])
        near(hz, r["measured_hz"])
        check(hz >= 80 and r["target_hz"] == 100, name)
        total = 0.0
        for k in range(max(i - 1, 0), min(j, len(times) - 1)):
            x, y = times[k : k + 2]
            left, right = max(x, a), min(y, b)
            frac = ((left + right) / 2 - x) / (y - x)
            total += (right - left) * ((1 - frac) * watts[k] + frac * watts[k + 1])
        near(total / n, r["energy_j_per_tok"])
        near(n / total, r["energy_tok_per_j"])
        near(total / 3600, r["energy_wh_run"])
        near(total / (b - a), r["nvml_avg_power_w"])
        if r is not stage:
            near(n / (b - a), r["tps"])
    return [
        name,
        stage["tokens"],
        stage["sample_count"],
        f"{stage['measured_hz']:.2f}",
        f"{stage['max_sample_gap_s'] * 1000:.1f}",
        f"{peak:.2f}",
        f"{stage['nvml_avg_power_w']:.4f}",
        f"{stage['energy_j_per_tok']:.6f}",
        f"{stage['energy_tok_per_j']:.6f}",
        f"{stage['energy_wh_run']:.6f}",
        ("unknown" if name == "attempt" else stage["cleanup_bytes"]),
        exit_mib,
    ]


def rates(runs):
    return tuple(stats.median(r[k] for r in runs) for k in ("tps", "energy_tok_per_j"))


def same(a, b):
    check(len(a) == len(b), "length")
    return sum(x == y for x, y in zip(a, b))


def state():
    r = load("hybrid")
    rows = []
    fixed = [x for x in r["live"] if x["name"] == "fixed"]
    base = rates(fixed)[0]
    for arm, seq in r["forced"].items():
        live = [x for x in r["live"] if x["name"] == arm]
        check(
            [x["prompt"] for x in live] == [0, 1, 2]
            and all(len(x["ids"]) == 128 for x in live),
            arm,
        )
        matches = [same(x["ids"], y["ids"]) for x, y in zip(live, fixed)]
        repeat = r["feedback"].get(arm, fixed)
        replay = sum(same(x["ids"], y["ids"]) for x, y in zip(repeat, fixed))
        errors = sum(
            a != b and e
            for x, y in zip(repeat, fixed)
            for a, b, e in zip(x["ids"], y["ids"], x["exit"])
        )
        exits = sum(sum(x["exit"]) for x in live)
        forced = sum(
            same(x["top"], y["top"]) for x, y in zip(seq, r["forced"]["fixed"])
        )

        def mean(k):
            data = [v for x in seq for v in x[k]]
            check(len(data) == 512, "targets")
            return stats.mean(data)

        rate, eff = rates(live)
        rows.append(
            [
                arm,
                "/".join(map(str, matches)),
                sum(matches),
                exits,
                replay,
                errors,
                forced,
                f"{math.exp(mean('nll')):.5f}",
                f"{mean('kl'):.7f}",
                f"{rate:.4f}",
                f"{eff:.5f}",
                f"{rate / base:.4f}",
                "ref"
                if arm == "fixed"
                else verdict(sum(matches) >= 345 and rate > base),
            ]
        )
    table(
        "Policy Prompts Live Exits Replay ExitErrors Text PPL KL tok/s tok/J Speed Gate",
        rows,
    )
    tests = load("isolate")["ablation"]
    rows = []
    for name, t in tests.items():
        check(t["exit"] == [True, False] * 64, name)

        def flips(i):
            return 64 - same(t["top"][i::2], tests["repair"]["top"][i::2])

        rows.append(
            [
                name,
                flips(0),
                f"{stats.mean(t['kl'][::2]):.7f}",
                flips(1),
                f"{stats.mean(t['kl'][1::2]):.7f}",
            ]
        )
    table("Intervention ExitFlips ExitKL NextFlips NextKL", rows)
    return [board("bridge-hybrid", r["live"]), board("bridge-isolate", [])]


def verdict(flag):
    return "PASS" if flag else "FAIL"


def quant(mode):
    q = load("quality-" + mode)
    d = load("decode-" + ("hybrid" if mode == "robust" else mode))["runs"]
    base = "v3" if mode == "dense" else "v4"
    a = q["arms"]
    rows = []
    speeds = {}
    for key in ("bf16", "nf", base, "v5", "allnf", "alleq0", "allv5"):
        if key not in a:
            continue
        t = a[key]
        n = t["n"]
        check(
            n == 256 * len(t["windows"]) and n >= (1024 if mode == "dense" else 2048),
            key,
        )
        u, v, k, p, f, o = [sum(col) / n for col in zip(*t["windows"])]
        for target, actual in zip(
            ("ppl", "cal", "kl", "top1", "set5", "top5", "bits"),
            (
                math.exp(u),
                math.exp(v),
                k,
                100 * p,
                100 * f,
                20 * o,
                8 * t["bytes"] / t["params"],
            ),
        ):
            near(t[target], actual)
        tag = (
            {"v5": "robust", "allv5": "expanded"}.get(key, key)
            if mode == "robust"
            else key
        )
        runs = [x for x in d if x["arm"] == tag]
        check(
            [x["round"] for x in runs] == list(range(5))
            and all(
                len(x["ids"]) == x["tokens"] == 64 and x["ids"] == runs[0]["ids"]
                for x in runs
            ),
            key,
        )
        speed, eff = rates(runs)
        speeds[key] = speed
        rows.append(
            [
                key,
                f"{t['bits']:.6f}",
                f"{math.exp(u):.5f}",
                f"{t['temperature']:.6f}",
                f"{math.exp(v):.5f}",
                f"{k:.7f}",
                f"{100 * p:.4f}",
                f"{20 * o:.4f}",
                f"{100 * f:.4f}",
                f"{speed:.4f}",
                f"{eff:.6f}",
            ]
        )
    table("Arm BPW PPL T FitPPL KL Top1% Top5% Set5% tok/s tok/J", rows)
    decisions = []
    for name, sweep in q["sweep"].items():
        kl = sweep["kl"]
        check(
            len(kl) == 4
            and kl.index(min(kl)) == 4 * sweep["alpha"]
            and a[name] == a[sweep["selected"]],
            "selection",
        )
        print(
            f"{name} validation KL "
            + ", ".join(f"{x:.7f}" for x in kl)
            + f". Selected α = {sweep['alpha']:.2f}.\n"
        )
        for other in (
            ["allnf", "alleq0", base, "nf"] if name.startswith("all") else ["nf", base]
        ):
            t, b = a[name], a[other]

            def wins(i):
                return sum(
                    (x[i] < y[i] if i < 3 else x[i] > y[i])
                    for x, y in zip(t["windows"], b["windows"])
                )

            ratio = speeds[name] / speeds[other]
            decisions.append(
                [
                    name,
                    other,
                    len(t["windows"]),
                    *[
                        f"{wins(i)}/{len(t['windows'])} ({100 * wins(i) / len(t['windows']):.1f}%)"
                        for i in (0, 2, 3)
                    ],
                    f"{ratio:.5f}",
                    verdict(
                        t["kl"] < b["kl"]
                        and t["top1"] > b["top1"]
                        and ratio >= 0.99
                        and t["bits"] <= a[base]["bits"]
                    ),
                ]
            )
    table("Arm Reference Windows PPLwins KLwins Top1wins Speed Joint", decisions)
    records = [board("quality-" + mode, [])]
    if mode != "robust":
        records.append(board("decode-" + mode, d))
    if mode != "dense":
        native = [x for x in d if x["arm"] == "native"]
        check(len(native) == 5 and all(len(x["ids"]) == 64 for x in native), "native")
        speed, eff = rates(native)
        print(
            f"Original byte signs gave {speed:.4f} tok/s and {eff:.6f} tok/J. Matched and expanded v5 achieved {speeds['v5'] / speed:.5f}× and {speeds['allv5'] / speed:.5f}× that speed.\n"
        )
    if mode != "robust":
        print("### Decode telemetry")
        checks = []
        for k in dict.fromkeys(row["arm"] for row in d):
            runs = [row for row in d if row["arm"] == k]
            check(
                len(runs) == 5 and len({tuple(x["ids"]) for x in runs}) == 1,
                "identical decode",
            )
            checks.append(
                [
                    k,
                    f"{min(x['tps'] for x in runs):.4f}",
                    f"{max(x['tps'] for x in runs):.4f}",
                    f"{stats.median(x['nvml_avg_power_w'] for x in runs):.3f}",
                    f"{stats.median(x['energy_j_per_tok'] for x in runs):.6f}",
                    f"{sum(x['energy_wh_run'] for x in runs):.6f}",
                    sum(x["sample_count"] for x in runs),
                    f"{min(x['measured_hz'] for x in runs):.2f}",
                    f"{1000 * max(x['max_sample_gap_s'] for x in runs):.2f}",
                    f"{max(x['peak_mib'] for x in runs):.2f}",
                ]
            )
        table(
            "Run Min/s Max/s Median-W Median-J/tok Total-Wh Samples Min-Hz Gap-ms Peak-MiB",
            checks,
        )
    return records


def tasks():
    qualities = []
    gains = []
    boards = []
    training = set()
    counts = set()
    for seed in (11, 22, 33):
        r = load("tasks-" + str(seed))
        training.add(r["training_hash"])
        data = r["test"]
        y = [x[-1] for x in data]
        n = len(y)
        check(n == 2048 and r["train_rows"] == 40960, "dataset size")
        for i, x in enumerate(data):
            state = [x[0]]
            for op, ptr in zip(x[1:5], x[5:9]):
                state.append(r["tables"][op][state[ptr]])
            check(
                state[1:] == x[9:] and x[5:9] == ([0, 1, 2, 3] if i % 2 else [0] * 4),
                "target",
            )
        all_runs = []
        for arm, model in r["arms"].items():
            counts.add(model["params"])
            for key, row in model["quality"].items():
                near(row["ppl"], math.exp(stats.mean(row["nll"])))
                accuracy = same(row["pred"][1::2], y[1::2])
                check(row["hard"] == accuracy and len(row["nll"]) == n, "loss")
                easy = same(row["pred"][::2], y[::2])
                runs = [
                    x
                    for x in model["runs"]
                    if x["name"] == ("adaptive" if key.startswith("exit") else "fixed")
                ]
                timed = key == ("2" if arm == "S" else "4") or key == "exit4"
                if timed:
                    check(
                        len(runs) == 5
                        and all(
                            x["tokens"] == len(x["pred"]) == len(x["passes"]) == n
                            for x in runs
                        ),
                        arm,
                    )
                    rate, eff = rates(runs)
                    all_runs.extend(runs)
                qualities.append(
                    [
                        seed,
                        arm,
                        key,
                        easy,
                        accuracy,
                        f"{row['ppl']:.6f}",
                        f"{rate:.2f}" if timed else "·",
                        f"{eff:.4f}" if timed else "·",
                    ]
                )
        a = r["arms"]["A"]["quality"]
        b = r["arms"]["B"]["quality"]
        s = r["arms"]["S"]["quality"]["2"]
        first, second = (
            [t for t in r["arms"]["B"]["runs"] if t["name"] == name]
            for name in ("fixed", "adaptive")
        )
        speed, energy = [x / y for x, y in zip(rates(second), rates(first))]
        match = min(same(x["pred"], y["pred"]) for x, y in zip(first, second))
        flips = n - same(b["4"]["pred"], b["exit4"]["pred"])
        easy, hard = [
            stats.mean(v for x in second for v in x["passes"][j::2]) for j in range(2)
        ]
        ar = a["8"]["ppl"] / a["4"]["ppl"]
        br = b["exit8"]["ppl"] / b["exit4"]["ppl"]
        fr = b["8"]["ppl"] / b["4"]["ppl"]
        q = b["exit4"]["ppl"] < s["ppl"] and b["exit4"]["hard"] > s["hard"]
        depth = ar > 1 and br <= 1.05 and fr <= 1.05
        fast = (
            min(speed, energy) >= 1.25
            and max(flips, n - match) <= n * 0.005
            and easy < hard
        )
        gains.append(
            [
                seed,
                f"{ar:.5f}",
                f"{fr:.5f}",
                f"{br:.5f}",
                flips,
                match,
                f"{easy:.4f}",
                f"{hard:.4f}",
                f"{speed:.5f}",
                f"{energy:.5f}",
                verdict(q),
                verdict(depth),
                verdict(fast),
            ]
        )
        boards.append(board("loops-" + str(seed), all_runs))
    check(len(training) == len(counts) == 1, "budget mismatch")
    print(
        f"Each network has {next(iter(counts)):,} parameters. Each accuracy column counts correct answers out of 1,024.\n"
    )
    table("Seed Arm Depth Easy Hard PPL tok/s tok/J", qualities)
    table(
        "Seed A8/4 B8/4 Exit8/4 Flips Match EasyK HardK Speed Efficiency Quality Depth Timing",
        gains,
    )
    return boards


def pipeline():
    all_runs = []
    rows = []
    for seed in (11, 22, 33):
        item = load("pipeline-" + str(seed))
        orig = load("tasks-" + str(seed))["arms"]["B"]
        check(item["quality"] == orig["quality"], "replication")
        runs = item["runs"]
        check(len(runs) == len(orig["runs"]) == 10, "repeats")
        for x, y in zip(runs, orig["runs"]):
            check(all(x[k] == y[k] for k in ("passes", "pred", "name")), "dispatch")
        fixed, active = [
            [t for t in runs if t["name"] == key] for key in ("fixed", "adaptive")
        ]
        f, g = rates(fixed)
        a, b = rates(active)
        match = min(same(x["pred"], y["pred"]) for x, y in zip(fixed, active))
        rows.append(
            [
                seed,
                f"{f:.3f}",
                f"{g:.5f}",
                f"{a:.3f}",
                f"{b:.5f}",
                match,
                f"{a / f:.5f}",
                f"{b / g:.5f}",
                verdict(min(a / f, b / g) >= 1.25 and match >= 2038),
            ]
        )
        all_runs.extend(runs)
    print("### Two independent queries in flight")
    table(
        "Seed Fixed/s Fixed/J Adaptive/s Adaptive/J Match Speed Efficiency Timing", rows
    )
    return [board("pipeline-branch", all_runs)]


def batch_results(fused=False):
    prefix = "fused" if fused else "compact"
    batch = 2048 if fused else 512
    results = []
    traces = []
    for seed in (11, 22, 33):
        d = load(f"{prefix}-{seed}")
        check(
            d["quality"] == load(f"tasks-{seed}")["arms"]["B"]["quality"],
            "batch training",
        )
        check(
            sorted(d["permutation"]) == list(range(2048)) and d["batch"] == batch,
            "batch shape",
        )
        fixed, active = [
            [t for t in d["runs"] if t["name"] == key] for key in ("fixed", "adaptive")
        ]
        check(len(fixed) == len(active) == 5, "repeat count")
        check(
            all(
                t["pred"] == d["quality"]["4"]["pred"] and t["passes"] == [4] * 2048
                for t in fixed
            ),
            "fixed parity",
        )
        check(
            all(
                t["pred"] == d["quality"]["exit4"]["pred"]
                and t["passes"] == [2, 4] * 1024
                for t in active
            ),
            "adaptive parity",
        )
        for r in d["runs"]:
            check(
                r["tokens"] == 2048 * d["repeats"]
                and len(r["pred"]) == len(r["passes"]) == 2048,
                "batch size",
            )
        f, g = rates(fixed)
        a, b = rates(active)
        match = min(same(x["pred"], y["pred"]) for x, y in zip(fixed, active))
        accuracy = min(
            same(t["pred"][1::2], d["quality"]["4"]["pred"][1::2]) for t in active
        )
        easy, hard = [
            stats.mean(v for t in active for v in t["passes"][j::2]) for j in (0, 1)
        ]
        results.append(
            [
                seed,
                f"{f:.2f}",
                f"{g:.4f}",
                f"{a:.2f}",
                f"{b:.4f}",
                match,
                accuracy,
                f"{easy:.3f}",
                f"{hard:.3f}",
                f"{a / f:.5f}",
                f"{b / g:.5f}",
                verdict(min(a / f, b / g) >= 1.25 and match >= 2038 and easy < hard),
            ]
        )
        traces.extend(d["runs"])
    print(f"### Mixed batches of {batch}")
    table(
        "Seed Fixed/s Fixed/J Adaptive/s Adaptive/J Match HardMatch EasyK HardK Speed Efficiency Timing",
        results,
    )
    return [board("compact-fused" if fused else "compact-batch", traces)]


def cross():
    q = load("quality-hybrid")
    d = load("cross")
    check(q["splits"] == d["splits"], "cross inputs")
    rows = []
    for key in ("v5", "allv5"):
        t = d[key]
        u, v, k, p, f, o = [sum(col) / 2048 for col in zip(*t["windows"])]
        for name, value in zip(
            ("ppl", "cal", "kl", "top1", "top5"),
            (math.exp(u), math.exp(v), k, 100 * p, 20 * o),
        ):
            near(t[name], value)
        rows.append(
            [
                key,
                f"{math.exp(u):.5f}",
                f"{t['temperature']:.6f}",
                f"{math.exp(v):.5f}",
                f"{k:.7f}",
                f"{100 * p:.4f}",
                f"{20 * o:.4f}",
                f"{100 * f:.4f}",
            ]
        )
    print("### Follow-up weights on the original slice")
    table("Arm PPL T FitPPL KL Top1% Top5% Set5%", rows)
    return [board("cross-hybrid", [])]


def main():
    rows = []
    for mode in ("hybrid", "dense", "robust"):
        print(
            "## Hybrid follow-up\n"
            if mode == "robust"
            else "## Quantization on the " + mode + " backbone\n"
        )
        rows += quant(mode)
    rows += cross()
    print("## State continuity\n")
    rows += state()
    print("## State tracking\n")
    rows += tasks()
    rows += pipeline()
    rows += batch_results()
    rows += batch_results(True)
    rows.append(board("attempt", []))
    print("## Board telemetry\n")
    print(load("bridge-hybrid.nvml")["disclaimer"])
    table(
        "Stage Units Samples Hz Gap-ms Peak-MiB W J/unit Units/J Wh Live-B Exit-MiB",
        rows,
    )


if __name__ == "__main__":
    main()
