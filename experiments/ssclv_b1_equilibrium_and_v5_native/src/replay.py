"""Independent replay of energy integrals, paired scores and thresholds."""

from pathlib import Path
import bisect
import re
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
    empty = name == "single-setup"
    check(
        0 <= exit_mib < 50
        and stage["cleanup_bytes"] == 0
        and stage["success"] != empty,
        name,
    )
    check((stage["tokens"] == 0) == empty, "unit count")
    check("Uncontrolled laptop" in stage["disclaimer"], name)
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
    check(
        all(stage["start"] <= x["start"] < x["end"] <= stage["end"] for x in runs),
        "timing brackets",
    )
    windows = sorted((x["start"], x["end"]) for x in runs)
    check(
        all(x[1] <= y[0] for x, y in zip(windows, windows[1:])), "independent intervals"
    )
    for r in [stage, *runs]:
        a, b, n = r["start"], r["end"], r["tokens"]
        i = bisect.bisect_left(times, a)
        j = bisect.bisect_right(times, b)
        check(
            times[0] <= a < b <= times[-1]
            and r["sample_count"] == j - i >= 2
            and (n > 0 or empty),
            name,
        )
        hz = (j - i - 1) / (times[j - 1] - times[i])
        near(hz, r["measured_hz"])
        near(
            max(times[k + 1] - times[k] for k in range(i, j - 1)), r["max_sample_gap_s"]
        )
        check(
            r["unknown_bits"] == 0 and "Uncontrolled laptop" in r["disclaimer"],
            "board status",
        )
        check(hz >= 80 and r["target_hz"] == 100, name)
        total = 0.0
        for k in range(max(i - 1, 0), min(j, len(times) - 1)):
            x, y = times[k : k + 2]
            left, right = max(x, a), min(y, b)
            frac = ((left + right) / 2 - x) / (y - x)
            total += (right - left) * ((1 - frac) * watts[k] + frac * watts[k + 1])
        if n:
            near(total / n, r["energy_j_per_tok"])
            near(n / total, r["energy_tok_per_j"])
        else:
            check(
                r["energy_j_per_tok"] is None and r["energy_tok_per_j"] is None,
                "empty setup",
            )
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
        "." if empty else f"{stage['energy_j_per_tok']:.6f}",
        "." if empty else f"{stage['energy_tok_per_j']:.6f}",
        f"{stage['energy_wh_run']:.6f}",
        stage["cleanup_bytes"],
        exit_mib,
    ]


def rates(runs):
    return tuple(stats.median(r[k] for r in runs) for k in ("tps", "energy_tok_per_j"))


def same(a, b):
    check(len(a) == len(b), "length")
    return sum(x == y for x, y in zip(a, b))


def verdict(flag):
    return "PASS" if flag else "FAIL"


def quant(mode):
    q = load("quality-" + mode)
    d = load("decode-" + mode)["runs"]
    base = "v3" if mode == "dense" else "v4"
    a = q["arms"]
    teacher = load("teacher")[mode]
    check(
        all(abs(teacher[k] - a["bf16"][k]) < 0.00005 for k in ("ppl", "cal")),
        "independent teacher PPL",
    )
    rows = []
    speeds = {}
    for key in ("bf16", "nf", base, "v5"):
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
        runs = [x for x in d if x["arm"] == key]
        if key == "bf16":
            perf = [".", "."]
        else:
            check(
                [x["round"] for x in runs] == list(range(6))
                and all(
                    len(x["ids"]) == x["tokens"] == 64 and x["ids"] == runs[0]["ids"]
                    for x in runs
                ),
                key,
            )
            speeds[key] = rates(runs)
            perf = [f"{x:.6f}" for x in speeds[key]]
        rows.append(
            [
                key,
                f"{t['bits']:.6f}",
                f"{t['ppl']:.6f}",
                f"{t['temperature']:.6f}",
                f"{t['cal']:.6f}",
                f"{k:.8f}",
                round(p * n),
                f"{100 * p:.4f}",
                f"{20 * o:.4f}",
                f"{100 * f:.4f}",
                *perf,
            ]
        )
    offset = 98304 if mode == "hybrid" else 65536
    check(
        [(t["split"], t["start"], t["count"]) for t in q["splits"]]
        == [
            ("validation", 4096, 4096),
            ("validation", 8192, 1024),
            ("test", offset, 2048),
        ],
        mode,
    )
    check(len(q["low_fraction"]) >= 202, "fit")
    sweep = q["sweep"]["v5"]
    kl = sweep["kl"]
    choice = kl[1:].index(min(kl[1:])) + 1
    check(
        len(kl) == 4
        and choice / 4 == sweep["alpha"]
        and "eq" + str(choice) == sweep["selected"],
        "alpha",
    )
    print(f"## {mode.capitalize()} causal slice at {offset}\n")
    print(
        "Validation KL at α = 0, 0.25, 0.50 and 0.75 was "
        + ", ".join(f"{x:.8f}" for x in kl)
        + f". The fit selected α = {choice / 4:.2f}."
    )
    table("Arm BPW PPL T FitPPL KL Hits Top1% Top5% Set5% tok/s tok/J", rows)
    decisions = []
    for other in (base, "nf"):
        t, b = a["v5"], a[other]

        def wins(i):
            return sum(
                (x[i] < y[i] if i < 3 else x[i] > y[i])
                for x, y in zip(t["windows"], b["windows"])
            )

        speed, eff = (x / y for x, y in zip(speeds["v5"], speeds[other]))
        decisions.append(
            [
                other,
                *[f"{wins(i)}/8" for i in (0, 1, 2, 3, 5, 4)],
                f"{speed:.6f}",
                f"{eff:.6f}",
                verdict(t["kl"] < b["kl"] and t["top1"] > b["top1"]),
            ]
        )
    table("v5-vs PPL FitPPL KL Top1 Top5 Set5 Speed Efficiency KL+Top1", decisions)
    if mode == "hybrid":
        quality = all(x[-1] == "PASS" for x in decisions)
        speed, eff = (x / y for x, y in zip(speeds["v5"], speeds[base]))
        check(a[base]["bytes"] == a["v5"]["bytes"], "metadata budget")
        print(
            f"Fusion gate **{verdict(quality and speed >= 0.995 and eff >= 0.995)}**. Both ratios must reach 0.995 against v4.\n"
        )
    boards.extend([board("quality-" + mode, []), board("decode-" + mode, d)])


def columns():
    key = "columns-hybrid"
    d = load(key)
    rows = []
    print("## Rounding of the remaining linear maps")
    for n in (4, 5, 7, 9):
        group = [t for t in d["rows"] if t["width"] == n]
        check(len(group) == len(set(t["name"] for t in group)) == 77, "coverage")
        rows.append(
            [
                n,
                sum(t["values"] for t in group),
                sum(t["diff"] for t in group),
                sum(t["diff"] > 0 for t in group),
                max(t["maxabs"] for t in group),
            ]
        )
    table("Positions Values Changed Maps MaxAbs", rows)
    table(
        "Section Packed Condition Serial Other",
        [
            [k, *[v[m] for m in ("packed", "condition", "serial", "other")]]
            for k, v in d["inventory"].items()
        ],
    )
    boards.append(board(key, []))


def fusion():
    key = "fusion-hybrid"
    r = load(key)
    prev = load("decode-hybrid")
    check(r["prompt"] == prev["prompt"], "common prompt")
    rows = []
    for arm in ("native", "v5"):
        a = [x for x in r["runs"] if x["arm"] == arm]
        check(len(a) == 6 and all(x["ids"] == a[0]["ids"] for x in a), "repeat")
        ref = next(
            x for x in prev["runs"] if x["arm"] == ("v4" if arm == "native" else arm)
        )
        speed, eff = rates(a)
        if arm == "native":
            s, e = speed, eff
        rows.append(
            [
                arm,
                same(ref["ids"], a[0]["ids"]),
                f"{speed:.6f}",
                f"{eff:.7f}",
                f"{speed / s:.6f}",
                f"{eff / e:.6f}",
            ]
        )
    print("## Release loader check")
    table("Arm Matches tok/s tok/J Speed Efficiency", rows)
    print(
        f"Byte-sign comparison **{verdict(speed / s >= 0.995 and eff / e >= 0.995)}** at the same 0.995 floor.\n"
    )
    boards.append(board(key, r["runs"]))


def single(mode="direct"):
    key = "single-" + mode
    d = load(key)
    runs = []
    rows = []
    spread = []
    for seed in ("11", "22", "33"):
        orig = load("equilibrium-" + seed)
        a = orig["batches"]["1"]
        b = d[seed]
        if mode == "warm":
            check([r["tokens"] for r in b["warmup"]] == [4096, 4096], "warmup")
            runs.extend(b["warmup"])
        check(a["order"] == b["order"], "reproduction order")
        labels = [t[-1] for t in orig["test"]]
        perf = []
        pred = []
        for name in ("shallow", "fixed", "adaptive"):
            ref = next(t for t in a["runs"] if t["name"] == name)
            group = [t for t in b["runs"] if t["name"] == name]
            check(
                len(group) == 5
                and all(
                    t["pred"] == ref["pred"] and t.get("depth") == ref.get("depth")
                    for t in group
                ),
                "dispatcher agreement",
            )
            perf.extend(rates(group))
            pred.append(group[0]["pred"])
            runs.extend(group)
        fixed = [x for x in b["runs"] if x["name"] == "fixed"]
        adaptive = [x for x in b["runs"] if x["name"] == "adaptive"]
        paired = [
            (y["tps"] / x["tps"], y["energy_tok_per_j"] / x["energy_tok_per_j"])
            for x, y in zip(fixed, adaptive)
        ]
        spread.append(
            [
                seed,
                *[f"{min(x):.6f} to {max(x):.6f}" for x in zip(*paired)],
                sum(min(t) >= 1.25 for t in paired),
                f"{sum(x['energy_wh_run'] for x in fixed) / sum(x['energy_wh_run'] for x in adaptive):.6f}",
            ]
        )
        hard = [same(v[1::2], labels[1::2]) for v in pred]
        flips = 2048 - same(pred[1], pred[2])
        speed, eff = perf[4] / perf[2], perf[5] / perf[3]
        rows.append(
            [
                seed,
                *hard,
                flips,
                *[f"{v:.5f}" for v in perf],
                f"{speed:.6f}",
                f"{eff:.6f}",
                verdict(
                    flips == 0
                    and hard[2] == 1024
                    and hard[0] < hard[2]
                    and min(speed, eff) >= 1.25
                ),
            ]
        )
    print(
        "## Direct output at batch one"
        if mode == "direct"
        else "## Separate replication after warmup"
    )
    table(
        "Seed S-hard Fixed-hard Exit-hard Flips S/s S/J Fixed/s Fixed/J Exit/s Exit/J Speed Efficiency Gate",
        rows,
    )
    table("Seed Paired-speed Paired-efficiency Both-of-5 Pooled-efficiency", spread)
    boards.append(board(key, runs))


def ranks(values):
    order = sorted(values)
    return [
        (bisect.bisect_left(order, x) + bisect.bisect_right(order, x) + 1) / 2
        for x in values
    ]


def native():
    d = load("native-dense")
    check(
        len(set(r["state"] for r in d["requests"])) == len(d["answers"]) == 128,
        "requests",
    )
    check(
        d["selected"] == load("quality-dense")["sweep"]["v5"]["selected"], "selection"
    )
    check(sum(d["lengths"]) * 4 == load("native-dense.nvml")["tokens"], "read counts")
    check(len(set(d["input_sha"])) == 128, "rendered prompt uniqueness")
    for k, t in d["evidence"].items():
        check(t["noncausal_layers"] == 34 and t["first_hidden_change"] > 0, k)
    for r, answer in zip(d["requests"], d["answers"]):
        u, v, w, z = map(int, re.findall(r"\d+", r["state"]))
        tag = r["state"].split()[0]
        loss = {
            "Parcel": (u + 2 * v, w + 2 * z),
            "Route": (u + 5 * v, w + 5 * z),
            "Contract": (u * v, w * z),
            "Project": (v - u, z - w),
        }[tag]
        check(loss[0] != loss[1] and int(loss[0] > loss[1]) == answer, "native answer")
    scores = d["scores"]

    def choices(z):
        return [int(b > a) for a, b in z]

    ref = scores["bf16"]
    x = [a for a, b in ref]
    rows = []
    for k, z in scores.items():
        check(
            len(z) == 128 and all(min(t) > 0 and abs(sum(t) - 1) < 1e-12 for t in z), k
        )
        y = [a for a, b in z]
        kl = stats.mean(
            sum(a * math.log(a / b) for a, b in zip(u, v)) for u, v in zip(ref, z)
        )
        rows.append(
            [
                k,
                same(choices(z), d["answers"]),
                same(choices(z), choices(ref)),
                f"{stats.mean((a - b) ** 2 for a, b in zip(x, y)):.9f}",
                f"{stats.mean(abs(a - b) for a, b in zip(x, y)):.9f}",
                f"{stats.correlation(ranks(x), ranks(y)):.7f}",
                f"{stats.correlation(x, y):.7f}",
                f"{kl:.9f}",
            ]
        )
    print("## Bidirectional choices")
    table(
        "Arm BidirectionalLayers FirstChange",
        [
            [k, t["noncausal_layers"], f"{t['first_hidden_change']:.6f}"]
            for k, t in d["evidence"].items()
        ],
    )
    table("Arm Correct Agreement MSE MAE Spearman Pearson KL", rows)
    boards.append(board("native-dense", []))


def language():
    rows = []
    paired = []
    common = []
    for seed in (11, 22, 33):
        key = f"language-{seed}"
        d = load(key)
        common.append(d["splits"])
        check(d["splits"] == common[0], "identical language inputs")
        q = d["quality"]
        near(d["limit"], stats.median_low(d["motion"]))
        check(len(d["targets"]) == 4096 and d["train"] == 262144, "corpus")
        scores = {}
        for name, v in q.items():
            runs = [r for r in d["runs"] if r["name"] == name]
            check(len(runs) == 3 and len(v["nll"]) == 4096, "language repeats")
            ppl = math.exp(stats.mean(v["nll"]))
            scores[name] = ppl, *rates(runs)
            rows.append(
                [
                    seed,
                    name,
                    f"{ppl:.6f}",
                    same(v["pred"], d["targets"]),
                    f"{scores[name][1]:.3f}",
                    f"{scores[name][2]:.6f}",
                ]
            )
        z = q["Bexit"]
        depths = z["depth"]
        for i, k in enumerate(depths):
            check(k in (2, 4), "route")
            near(z["nll"][i], q["B" + str(k)]["nll"][i])
        speed, eff = (x / y for x, y in zip(scores["Bexit"][1:], scores["B4"][1:]))
        ar = scores["A8"][0] / scores["A4"][0]
        br = scores["B8"][0] / scores["B4"][0]
        paired.append(
            [
                seed,
                depths.count(2),
                4096 - same(z["pred"], q["B4"]["pred"]),
                f"{ar:.6f}",
                f"{br:.6f}",
                f"{speed:.6f}",
                f"{eff:.6f}",
                verdict(ar > 1 and br <= 1.05 and br < ar),
                verdict(scores["Bexit"][0] < scores["S2"][0] and speed > 1 and eff > 1),
            ]
        )
        boards.append(board(key, d["runs"]))
    print("## Next subword on held-out text")
    table("Seed Arm PPL Correct tok/s tok/J", rows)
    table("Seed Exits Flips A8/4 B8/4 Speed Efficiency Stability Joint", paired)


def equilibrium():
    rows = []
    deep = []
    for seed in (11, 22, 33):
        key = f"equilibrium-{seed}"
        d = load(key)
        check(d["train_rows"] == 40960 and len(d["test"]) == 2048, "programs")
        for i, t in enumerate(d["test"]):
            z = [t[0]]
            for j in range(4):
                check(t[5 + j] == j * (i % 2), "parent")
                z.append(d["tables"][t[1 + j]][z[t[5 + j]]])
            check(z[1:] == t[9:], "program answer")
        labels = [x[-1] for x in d["test"]]
        runs = []
        for arm, model in d["arms"].items():
            check(model["params"] == 18935808, "parameter match")
            for level, t in model["quality"].items():
                near(math.exp(stats.mean(t["nll"])), t["ppl"])
                hard = same(t["pred"][1::2], labels[1::2])
                check(t["hard"] == hard, "accuracy")
                deep.append(
                    [
                        seed,
                        arm,
                        level,
                        same(t["pred"][::2], labels[::2]),
                        hard,
                        f"{t['ppl']:.7f}",
                    ]
                )
        for batch in ("1", "64", "2048"):
            result = d["batches"][batch]
            check(sorted(result["order"]) == list(range(2048)), "permutation")
            runs.extend(result["runs"])
            perf = []
            pred = []
            for name in ("shallow", "fixed", "adaptive"):
                r = [x for x in result["runs"] if x["name"] == name]
                check(
                    len(r) == 5
                    and all(
                        x["pred"] == r[0]["pred"]
                        and x.get("depth") == r[0].get("depth")
                        for x in r
                    ),
                    "replicates",
                )
                pred.append(r[0]["pred"])
                perf.extend(rates(r))
            depth = r[0]["depth"]
            hard = [same(v[1::2], labels[1::2]) for v in pred]
            flips = 2048 - same(pred[1], pred[2])
            speed, eff = perf[4] / perf[2], perf[5] / perf[3]
            rows.append(
                [
                    seed,
                    batch,
                    *hard,
                    flips,
                    stats.mean(depth[::2]),
                    stats.mean(depth[1::2]),
                    *[f"{v:.4f}" for v in perf],
                    f"{speed:.6f}",
                    f"{eff:.6f}",
                    verdict(
                        flips == 0
                        and hard[2] == 1024
                        and hard[0] < hard[2]
                        and min(speed, eff) >= 1.25
                    ),
                ]
            )
        boards.append(board(key, runs))
    print("## Static graph dispatch")
    table(
        "Seed Batch S-hard Fixed-hard Exit-hard Flips EasyK HardK S/s S/J Fixed/s Fixed/J Exit/s Exit/J Speed Efficiency Gate",
        rows,
    )
    table("Seed Arm Depth Easy Hard PPL", deep)


def cycle_check(r):
    output = []
    accepted = 0
    for c in r["cycles"]:
        p, v = c["draft"], c["verify"]
        check(len(p) == r["gamma"] == len(v) - 1 and min(c["ms"]) >= 0, "width")
        j = next((i for i in range(len(p)) if p[i] != v[i]), len(p))
        check(c["accepted"] == j, "prefix")
        output.extend(p[:j] + [v[j]])
        accepted += j
    check(
        r["ids"][: len(output)] == output
        and 128 - len(output) == r["flush"][0] <= r["gamma"],
        "correction",
    )
    check(
        sum(sum(c["ms"]) for c in r["cycles"]) + r["flush"][1]
        <= 1000 * (r["end"] - r["start"]) + 1.0e-6,
        "phase accounting",
    )
    return accepted


def ssclv(mode="live"):
    key = "ssclv-" + mode
    d = load(key)
    if mode == "scalar":
        initial = load("ssclv-live")
        check(
            all(
                d[k] == initial[k]
                for k in ("prompts", "splits", "weights_sha", "lambda_2", "lambda_3")
            ),
            "common setup",
        )
        for x, y in zip(initial["runs"][:9], d["runs"][:9]):
            check(x["state"] == y["state"] and x["ids"] == y["ids"], "fixed baseline")
    screen = d["screen"]
    n = cycle_check(screen)
    m = len(screen["cycles"]) * screen["gamma"]
    print(
        "## Chunk verification with "
        + ("scalar reductions" if mode == "scalar" else "batched reductions")
        + "\n"
    )
    if mode == "scalar":
        audit = d["audit"]
        print(
            "The first prompt at width three also has a check after every committed block."
        )
        rows = []
        for arm in ("vector", "scalar"):
            a = audit[arm]
            rows.append(
                [
                    arm,
                    len(a["parity"]),
                    sum(a["parity"]),
                    len(a["diff"]),
                    sum(x[0] for x in a["diff"].values()),
                    f"{max([x[1] for x in a['diff'].values()] or [0]):.8g}",
                ]
            )
        table("Reduction Checks Same ChangedTensors ChangedValues MaxAbs", rows)
    print(
        f"The validation continuation contains {len(set(screen['ids']))} distinct token IDs."
    )

    print(
        f"Pass two accepted {n}/{m} proposed tokens ({100 * n / m:.3f}%) on validation. The entry threshold was 70%."
    )
    rows = []
    phases = []
    groups = ["fixed"] + [
        f"p{depth}g{g}"
        for depth in ([3, 2] if n / m >= 0.7 else [3])
        for g in (3, 4, 6, 8)
    ]
    check(len(d["runs"]) == 9 * len(groups), "all arms")
    for name in groups:
        runs = [x for x in d["runs"] if x["name"] == name]
        check(
            [(x["rep"], x["prompt"]) for x in runs]
            == [(i, j) for i in range(3) for j in range(3)],
            "rounds",
        )
        for x in runs:
            y = runs[x["prompt"]]
            check(
                x["ids"] == y["ids"]
                and len(y["ids"]) == 128
                and x["state"] == y["state"],
                "repeat",
            )
        rounds = [runs[i : i + 3] for i in range(0, 9, 3)]
        speed = stats.median(
            384 / sum(x["end"] - x["start"] for x in r) for r in rounds
        )
        eff = stats.median(
            384 / sum(x["energy_wh_run"] * 3600 for x in r) for r in rounds
        )
        if name == "fixed":
            base, bs, be = runs, speed, eff
            counts = ["."] * 5
        else:
            accepted = [cycle_check(t) for t in runs]
            cycles = [c for r in runs[:3] for c in r["cycles"]]
            nc = len(cycles)
            ac = sum(accepted[:3])
            gamma = runs[0]["gamma"]
            check(sum(accepted) == 3 * ac, "acceptance repeats")
            counts = [
                nc,
                f"{ac / nc:.5f}",
                f"{100 * ac / nc / gamma:.4f}",
                f"{1 + ac / nc:.5f}",
                sum(r["flush"][0] for r in runs[:3]),
            ]
            samples = [c["ms"] for r in runs for c in r["cycles"]]
            phase = [stats.mean(col) for col in zip(*samples)]
            phases.append(
                [
                    name,
                    *[f"{v:.5f}" for v in phase],
                    f"{sum(phase):.5f}",
                    f"{1000 * (1 + gamma) / sum(phase):.5f}",
                    f"{sum(x['flush'][1] for x in runs) / 3:.4f}",
                    f"{(sum(1000 * (x['end'] - x['start']) - x['flush'][1] for x in runs) - sum(map(sum, samples))) / 3:.5f}",
                ]
            )
        hits = [same(x["ids"], y["ids"]) for x, y in zip(runs[:3], base[:3])]
        states = sum(x["state"] == y["state"] for x, y in zip(runs, base))
        rows.append(
            [
                name,
                "/".join(map(str, hits)),
                sum(hits),
                states,
                *counts,
                f"{speed:.6f}",
                f"{eff:.7f}",
                f"{speed / bs:.6f}",
                f"{eff / be:.6f}",
                "ref"
                if name == "fixed"
                else verdict(
                    sum(hits) == 384
                    and states == 9
                    and d["first_commit"][name]
                    and speed / bs >= 1.12
                    and eff / be >= 1.1
                ),
            ]
        )
    table(
        "Policy Prompts Matches States Cycles Accepted Rate% Committed Flush tok/s tok/J Speed Efficiency Gate",
        rows,
    )
    table(
        "Policy Snapshot Draft Restore Verify Commit Cycle FullAccept/s Flush/run Other/run",
        phases,
    )
    check(
        load(key + ".nvml")["tokens"]
        == 2048 + 128 + 128 * len(d["runs"]) + (512 if mode == "scalar" else 0),
        "stage count",
    )
    boards.append(board(key, [screen, *d["runs"]]))


boards = []
if __name__ == "__main__":
    ssclv("scalar")
    ssclv()
    columns()
    equilibrium()
    if (ROOT / "single-setup.nvml.json").exists():
        boards.append(board("single-setup", []))
    single()
    single("warm")
    language()
    quant("dense")
    native()
    quant("hybrid")
    fusion()
    print("## Board telemetry\n")
    print(
        "Uncontrolled laptop. Board power excludes CPU and RAM. Temperature, fan speed and dynamic power limits can change between intervals."
    )
    check(
        {x[0] for x in boards}
        == {p.name.split(".")[0] for p in ROOT.glob("*.nvml.json")},
        "stage coverage",
    )
    intervals = sorted(
        (load(x[0] + ".nvml")["start"], load(x[0] + ".nvml")["end"]) for x in boards
    )
    check(
        all(x[1] < y[0] for x, y in zip(intervals, intervals[1:])), "exclusive stages"
    )
    table(
        "Stage Units Samples Hz Gap-ms Peak-MiB W J/unit Units/J Wh Live-B Exit-MiB",
        boards,
    )
