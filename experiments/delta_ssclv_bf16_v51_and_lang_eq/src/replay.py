"""Independent arithmetic on recorded observations, with no tensor dependencies."""

import bisect
import csv
import gzip
import json
import math
import statistics
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from losses import evaluate, quantile

R = Path(__file__).resolve().parents[1] / "results"
median = statistics.median
mean = statistics.mean


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(a, b):
    require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-9), (a, b))


def load(name):
    return json.loads((R / (name + ".json")).read_text())


def power(name):
    meta = load(name + ".nvml")
    with gzip.open(R / (name + ".csv.gz"), "rt") as f:
        samples = [
            (float(r["t"]), float(r["power"]), float(r["memory_mib"]))
            for r in csv.DictReader(f)
        ]
    times = [r[0] for r in samples]
    require(all(a < b for a, b in zip(times, times[1:])), "nonincreasing sample clock")
    peak = max(r[2] for r in samples)
    same(peak, meta["nvml_peak_mib"])
    post = int((R / (name + ".mib")).read_text())
    require(
        peak <= 5.8 * 1024 and post < 50 and meta["cleanup_bytes"] == 0, "resource gate"
    )

    require(
        meta["success"] and meta["unknown_bits"] == 0 and 0 <= post, "stage metadata"
    )

    def interval(row):
        require(row["target_hz"] == 100 and row["measured_hz"] >= 80, "sampling rate")
        require(
            row["disclaimer"] == meta["disclaimer"]
            and row["energy_power_status"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "power attribution",
        )
        if row is not meta:
            require(
                meta["start"] <= row["start"] < row["end"] <= meta["end"]
                and row["max_sample_gap_s"] <= 0.2,
                "timed interval",
            )
        start, end = row["start"], row["end"]
        i = bisect.bisect_left(times, start)
        j = bisect.bisect_right(times, end)
        require(
            times[0] <= start < end <= times[-1] and j - i == row["sample_count"] >= 2,
            "bounds",
        )
        same(
            max(b - a for a, b in zip(times[i:j], times[i + 1 : j])),
            row["max_sample_gap_s"],
        )
        same((j - i - 1) / (times[j - 1] - times[i]), row["measured_hz"])
        energy = 0.0
        for k in range(max(i - 1, 0), min(j, len(times) - 1)):
            t, p, _ = samples[k]
            u, q, _ = samples[k + 1]
            x, y = max(t, start), min(u, end)
            if x < y:
                energy += (y - x) * (p + (q - p) / (u - t) * ((x + y) * 0.5 - t))
        same(energy / 3600, row["energy_wh_run"])
        same(energy / (end - start), row["nvml_avg_power_w"])
        if row["tokens"]:
            same(energy / row["tokens"], row["energy_j_per_tok"])
            same(row["tokens"] / energy, row["energy_tok_per_j"])
            if "tps" in row:
                same(row["tokens"] / (end - start), row["tps"])

    interval(meta)
    rows = load(name).get("runs", []) if (R / (name + ".json")).exists() else []
    for row in rows:
        interval(row)
    return dict(
        **{
            k: meta[k]
            for k in (
                "success",
                "tokens",
                "nvml_avg_power_w",
                "energy_j_per_tok",
                "energy_tok_per_j",
                "energy_wh_run",
                "sample_count",
                "max_sample_gap_s",
                "measured_hz",
                "nvml_peak_mib",
                "pytorch_peak_mib",
                "gpu_temp_c",
                "cleanup_bytes",
            )
        },
        post=post,
        windows=len(rows),
        timed_gap=max((r["max_sample_gap_s"] for r in rows), default=0),
    )


def rates(rows):
    n = sum(t["tokens"] for t in rows)
    return [
        n / sum(t["end"] - t["start"] for t in rows),
        n / sum(3600 * t["energy_wh_run"] for t in rows),
    ]


def pair(runs, names, rounds, base):
    table = {}
    for name in names:
        points = []
        for j in range(rounds):
            rows = [r for r in runs if r["name"] == name and r["round"] == j]
            require(len(rows) == (3 if base == "fixed" else 1), "pair count")
            points.append(rates(rows))
        table[name] = dict(absolute=list(map(median, zip(*points))), rounds=points)
    for x in table.values():
        ratios = [
            [v / w for v, w in zip(a, b)]
            for a, b in zip(x["rounds"], table[base]["rounds"])
        ]
        x["ratios"] = list(map(median, zip(*ratios)))
    return table


def speculation(name):
    obj = load("ssclv-" + name)
    d, w = map(int, name)
    runs = obj["runs"]
    require(len(runs) == 36 and obj["head_bytes"] < 15 * 2**20, "speculation coverage")
    require(
        len({tuple(x) for x in obj["prompts"]}) == 6
        and obj["prompts"] == load("ssclv-24")["prompts"],
        "prompts",
    )
    require(obj["head_bytes"] == load("distill-heads")[str(d)]["bytes"], "head size")
    key = f"p{d}g{w - 1}"
    require(obj["first_commit"] == {key: True}, "rollback check")
    require(
        {(r["name"], r["rep"], r["prompt"]) for r in runs}
        == {(arm, i, j) for arm in ("fixed", key) for i in range(3) for j in range(6)},
        "pairs",
    )
    require(
        all(r["tokens"] == 128 and len(r["state"]) == 64 for r in runs),
        "cache or token count",
    )
    prior = load("reference")
    require(obj["prompts"][:3] == prior["prompts"], "prior prompts")
    original = []
    for r in runs:
        if r["name"] == "fixed" and r["prompt"] < 3:
            previous = prior["reference"][r["prompt"]]
            original.append(
                r["ids"] == previous["ids"] and r["state"] == previous["state"]
            )
    logical = {k: sum(v.values()) for k, v in obj["logical"].items()}

    def cost(c):
        return sum(c.values()) - c["fixed"] + (w - 2) * c["propose"]

    result = dict(
        prior_matches=sum(original),
        head_bytes=obj["head_bytes"],
        bytes=logical,
        kernels=obj["kernels"],
        cycle_bytes=cost(logical),
        cycle_kernels=cost(obj["kernels"]),
    )
    for split, start in (("standard", 0), ("fresh", 3)):
        rows = [
            dict(r, round=r["rep"]) for r in runs if start <= r["prompt"] < start + 3
        ]
        cycles = []
        matches = [0, 0, 0]
        states = 0
        flush = 0
        key = f"p{d}g{w - 1}"
        for r in rows:
            if r["name"] == "fixed":
                continue
            (ref,) = [
                b
                for b in rows
                if b["name"] == "fixed"
                and (b["prompt"], b["rep"]) == (r["prompt"], r["rep"])
            ]
            require(len(r["ids"]) == len(ref["ids"]) == 128, "decode length")
            require(r["depth"] == d and r["gamma"] == w - 1, "configuration")
            states += int(r["state"] == ref["state"])
            matches[r["rep"]] += sum(i == j for i, j in zip(r["ids"], ref["ids"]))
            prefix = []
            for cycle in r["cycles"]:
                p, v = cycle["draft"], cycle["verify"]
                require(len(p) == w - 1 and len(v) == w, "chunk width")
                require(len(cycle["ms"]) == 5 and min(cycle["ms"]) >= 0, "block timing")
                good = next((i for i in range(w - 1) if p[i] != v[i]), w - 1)
                require(good == cycle["accepted"], "prefix length")
                prefix.extend(v[: good + 1])
                cycles.append(cycle)
            require(
                prefix == r["ids"][: len(prefix)]
                and len(prefix) + r["flush"][0] == 128,
                "decoding",
            )
            flush += r["flush"][0]
        paired = pair(rows, ["fixed", key], 3, "fixed")
        times = list(map(mean, zip(*(c["ms"] for c in cycles))))
        accept = sum(c["accepted"] for c in cycles)
        n = len(cycles)
        require(n + accept + flush == 1152, "commit count")
        result[split] = dict(
            paired=paired,
            ratio=paired[key]["ratios"],
            matches=matches,
            states=states,
            flush=flush,
            cycles=n,
            accepted=accept,
            acceptance=accept / ((w - 1) * n),
            committed=1 + accept / n,
            phase_ms=times,
            full_accept_tps=1000 * w / sum(times),
            need=1.15 * paired["fixed"]["absolute"][0] * sum(times) / 1000,
            kernels_per_token=(
                n * cost(obj["kernels"]) + flush * obj["kernels"]["fixed"]
            )
            / 1152,
            bytes_per_token=(n * cost(logical) + flush * logical["fixed"]) / 1152,
            passed=min(matches) == 384
            and states == 9
            and min(paired[key]["ratios"]) >= 1.15,
        )
    return result


def diagnostic():
    d = load("quality-diagnostic")
    n = len(d["v4"])
    require(n == len(d["v5"]) == 2048, "old diagnostic")
    require(
        set(d["revert"]) == {str(i) for i in range(52)}
        and all(len(z) == n for z in d["revert"].values()),
        "layer interventions",
    )
    delta = [y - x for x, y in zip(d["v4"], d["v5"])]
    result = dict(ppl=[math.exp(mean(d[k])) for k in ("v4", "v5")], delta=mean(delta))
    for key in ("v4", "v5"):
        order = sorted(range(n), key=d[key].__getitem__, reverse=True)
        result[key] = [
            sum(delta[i] for i in chunk) / n for chunk in (order[:21], order[21:])
        ]
    result["layer"] = {k: mean(v) - mean(d["v5"]) for k, v in d["revert"].items()}
    return result


def quality():
    dev, test = load("quality-dev"), load("quality-final")
    arms = dev["arms"]
    require(len(arms) == 35, "sweep")
    require(
        test["splits"][-1]["start"] == 180224 and test["splits"][-1]["count"] == 2048,
        "unseen windows",
    )

    def score(row):
        b = arms["v4"]
        return (
            sum(row[k] >= b[k] for k in ("ppl", "cal", "kl"))
            + int(row["top1"] <= b["top1"]),
            math.log(row["ppl"] * row["cal"]) + row["kl"] - row["top1"] / 100,
        )

    choice = min(list(arms.values())[1:], key=score)
    require(choice["recipe"] == dev["selected"] == test["selected"], "selection")
    require(
        len(
            {tuple(a["recipe"]) for a in list(arms.values())[1:] if not a["recipe"][-1]}
        )
        == 32,
        "grid",
    )
    grid = {
        (variant, a, f, False)
        for variant in (0, 1)
        for a in (0.15, 0.30, 0.50, 0.75)
        for f in (0.01, 0.03, 0.05, 0.10)
    }
    for variant in (0, 1):
        best = min(
            (
                r
                for r in arms.values()
                if r["recipe"] and r["recipe"][0] == variant and not r["recipe"][-1]
            ),
            key=score,
        )
        grid.add((*best["recipe"][:3], True))
    require(
        {tuple(row["recipe"]) for row in arms.values() if row["recipe"]} == grid,
        "sweep and tail controls",
    )
    splits = load("quality-diagnostic")["splits"] + dev["splits"] + test["splits"]
    require(
        [(z["split"], z["start"], z["count"]) for z in splits]
        == [
            ("validation", 4096, 4096),
            ("test", 98304, 2048),
            ("validation", 8192, 1024),
            ("validation", 8192, 1024),
            ("test", 180224, 2048),
        ]
        and splits[2] == splits[3]
        and splits[1]["sha"] == splits[4]["sha"]
        and splits[0]["sha"] == splits[2]["sha"],
        "split identity",
    )
    for obj in (dev, test):
        for row in obj["arms"].values():
            obs = row["observations"]
            require(
                len(obs)
                == row["n"]
                == 256 * len(row["windows"])
                == (2048 if obj is test else 1024),
                "positions",
            )
            a, b, c, e = map(mean, zip(*obs))
            for key, v in zip(
                ("ppl", "cal", "kl", "top1"), (math.exp(a), math.exp(b), c, 100 * e)
            ):
                same(row[key], v)
            for i, window in enumerate(row["windows"]):
                for x, y in zip(
                    window[:4], map(sum, zip(*obs[i * 256 : i * 256 + 256]))
                ):
                    same(x, y)
    values = {
        k: {x: r[x] for x in ("ppl", "cal", "top1", "kl", "temperature")}
        for k, r in test["arms"].items()
    }
    wins = {
        key: all(
            (
                values["chosen"][key] > values[b][key]
                if key == "top1"
                else values["chosen"][key] < values[b][key]
            )
            for b in ("v4", "nf")
        )
        for key in ("ppl", "cal", "top1", "kl")
    }
    runs = [dict(r, name=r["arm"]) for r in load("decode-hybrid")["runs"]]
    require(
        len(runs) == 24 and all(len(r["ids"]) == r["tokens"] == 64 for r in runs),
        "decode coverage",
    )
    require(
        all(
            len({tuple(r["ids"]) for r in runs if r["name"] == key}) == 1
            for key in ("native", "v4", "nf", "chosen")
        ),
        "repeat decode",
    )
    paired = pair(runs, ["native", "v4", "nf", "chosen"], 6, "v4")
    native = pair(runs, ["native", "chosen"], 6, "native")["chosen"]["ratios"]
    return dict(
        selected=dev["selected"],
        dev={
            key: [row["ppl"], row["cal"]]
            for key, row in [("v4", arms["v4"]), ("chosen", choice)]
        },
        windows={
            base: [
                sum(
                    (a[i] > b[i] if i == 3 else a[i] < b[i])
                    for a, b in zip(
                        test["arms"]["chosen"]["windows"],
                        test["arms"][base]["windows"],
                        strict=True,
                    )
                )
                for i in (2, 3, 0, 1)
            ]
            for base in ("v4", "nf")
        },
        values=values,
        wins=wins,
        paired=paired,
        native=native,
        passed=all(wins.values()) and min(paired["chosen"]["ratios"]) >= 0.995,
    )


def language(seed):
    name = "language-" + str(seed)
    d = load(name)
    raw = d["losses"]
    require(
        len(set(d["params"].values())) == 1
        and 15000000 <= d["params"]["A"] <= 20000000,
        "matched budget",
    )
    names = ["A", "B", *d["limits"]]
    require(d["splits"] == load("language-11")["splits"], "tokenization")
    require(
        all(d["warm_parity"][policy] == 16 for policy in names),
        "eager graph comparison",
    )
    require(
        d["seed"] == seed and names == ["A", "B", "C25", "C50", "C65", "C80"],
        "policies",
    )
    counts = {k: (v["tokens"] - 1) // 128 * 128 for k, v in d["splits"].items()}
    n = counts["test"]
    require(len(d["runs"]) == 30 and len(d["targets"]) == 2048, "dispatch coverage")
    for policy, threshold in d["limits"].items():
        same(
            quantile(raw["validation"], counts["validation"], int(policy[1:])),
            threshold,
        )
    for key in "AB":
        same(evaluate(raw[key], n)[0], d["full"][key]["ppl"])
    for part, result, size in (
        ("validation", "dev", counts["validation"]),
        ("C", "full", n),
    ):
        for key, threshold in d["limits"].items():
            ppl, exits = evaluate(raw[part], size, threshold)
            same(ppl, d[result][key]["ppl"])
            require(exits == d[result][key]["exits"], "exit count")
    good = [k for k, v in d["dev"].items() if v["ppl"] <= 1.015 * d["dev_base"]]
    chosen = good[-1] if good else min(d["dev"], key=lambda k: d["dev"][k]["ppl"])
    require(chosen == d["selected"], "validation choice")
    table = pair(d["runs"], names, 5, "B")
    for k, v in table.items():
        r = d["rolling"][k]
        require(len(r["nll"]) == len(r["pred"]) == 2048, "rolling coverage")
        if k.startswith("C"):
            require(
                len(r["depth"]) == 2048 and set(r["depth"]) == {2, 4}, "adaptive depth"
            )

        def flips(base):
            return sum(
                a != b
                for a, b in zip(r["pred"], d["rolling"][base]["pred"], strict=True)
            )

        v.update(
            flips_vs_A=flips("A"),
            flips_vs_B=flips("B"),
            depth_switches=sum(
                x != y for x, y in zip(r.get("depth", []), r.get("depth", [])[1:])
            ),
            live_early=r["depth"].count(2)
            if "depth" in r
            else (2048 if k == "A" else 0),
            ppl=d["full"][k]["ppl"],
            rolling=math.exp(mean(r["nll"])),
            exits=d["full"][k].get("exits", n if k == "A" else 0) / n,
            live_exits=r["depth"].count(2) / len(r["depth"])
            if "depth" in r
            else int(k == "A"),
        )
    for k in d["limits"]:
        v = table[k]
        changes = 0
        for depth, other, pred, ref in zip(
            d["rolling"][k]["depth"],
            d["rolling"]["C25"]["depth"],
            d["rolling"][k]["pred"],
            d["rolling"]["C25"]["pred"],
            strict=True,
        ):
            require(
                depth <= other and (depth != other or pred == ref),
                "same-depth prediction",
            )
            changes += depth != other
        v["compared_depths"] = changes
        v["flips_vs_C25"] = sum(
            a != b
            for a, b in zip(
                d["rolling"][k]["pred"], d["rolling"]["C25"]["pred"], strict=True
            )
        )
        v["quality"] = (
            v["ppl"] < table["A"]["ppl"] and v["ppl"] <= 1.015 * table["B"]["ppl"]
        )
        v["delta_vs_A_pct"] = 100 * (v["ppl"] / table["A"]["ppl"] - 1)
        v["delta_vs_B_pct"] = 100 * (v["ppl"] / table["B"]["ppl"] - 1)
        v["dominated_by_A"] = v["ppl"] > table["A"]["ppl"] and all(
            a < b for a, b in zip(v["absolute"], table["A"]["absolute"])
        )
        v["dominates"] = all(
            v["ppl"] < table[b]["ppl"]
            and all(i > j for i, j in zip(v["absolute"], table[b]["absolute"]))
            for b in "AB"
        )
    return dict(
        params=d["params"]["A"],
        train=counts["train"],
        test=n,
        validation=counts["validation"],
        thresholds=d["limits"],
        selected=chosen,
        table=table,
        passed=table[chosen]["quality"] and min(table[chosen]["ratios"]) >= 1.2,
    )


def timing():
    obj = load("columns-timing")
    require(
        obj["maps"] == 77 and len(obj["runs"]) == 30 and obj["warmups"] > 0,
        "timing coverage",
    )
    inventory = load("columns-aligned")["inventory"]
    require(
        obj["weight_bytes"] == sum(v.get("serial", 0) for v in inventory.values()),
        "weight bytes",
    )
    result = {}
    for width in (4, 6, 8):
        rows = [r for r in obj["runs"] if r["width"] == width]
        require(all(r["tokens"] == width * obj["repeats"] for r in rows), "timing work")
        values = (
            sum(
                c["values"]
                for c in load("columns-aligned")["rows"]
                if c["width"] == width
            )
            // 16
        )
        require(
            obj["parity"][str(width)] == dict(diff=0, values=values), "timing parity"
        )
        table = pair(rows, ["scalar", "chunk"], 5, "scalar")
        result[str(width)] = dict(
            ms=[
                1000 * width / table[name]["absolute"][0]
                for name in ("scalar", "chunk")
            ],
            ratio=table["chunk"]["ratios"][0],
            paired=table,
        )
    return result


def summary():
    stages = {p.name[:-10]: power(p.name[:-10]) for p in sorted(R.glob("*.nvml.json"))}
    required = {
        "quality-dev",
        "quality-final",
        "quality-diagnostic",
        "decode-hybrid",
        "independence-live",
        "columns-bf16",
        "columns-aligned",
        "columns-timing",
        "order-scalar",
        "distill-heads",
    }
    ss = {
        str(d) + str(w): speculation(str(d) + str(w)) for d in [2, 3] for w in [4, 6, 8]
    }
    lang = {str(seed): language(seed) for seed in (11, 22, 33)}
    required.update("ssclv-" + k for k in ss)
    required.update("language-" + k for k in lang)
    require(
        set(stages) == required and all(stages[k]["success"] for k in required),
        "incomplete stage",
    )
    columns = load("columns-aligned")["rows"]
    require(
        len(columns) == 231
        and len({x["name"] for x in columns}) == 77
        and len({(x["name"], x["width"]) for x in columns if x["width"] in (4, 6, 8)})
        == 231,
        "projection coverage",
    )
    gemv = {k: sum(x[k] for x in columns) for k in ("diff", "native_diff", "values")}
    gemv["max_ulp"] = max(x["max_ulp"] for x in columns)
    gemv["native_ulp"] = max(x["native_ulp"] for x in columns)
    gemv["first_version_diff"] = sum(
        x["native_diff"] for x in load("columns-bf16")["rows"]
    )
    gemv["timing"] = timing()
    independence = load("independence-live")
    require(
        set(independence) == {"2", "3"}
        and all(
            x["zeroed"] > 0 and max(x["hidden"] + x["cache"]) == x["max_abs_diff"]
            for x in independence.values()
        ),
        "intervention",
    )
    clean = all(max(x["hidden"] + x["cache"]) == 0 for x in independence.values())
    quant = quality()
    return dict(
        stages=stages,
        independence=clean,
        independence_details={
            k: [v["zeroed"], v["max_abs_diff"]] for k, v in independence.items()
        },
        gemv=gemv,
        speculation=ss,
        diagnostic=diagnostic(),
        quality=quant,
        language=lang,
        gates=[
            clean
            and gemv["diff"] == gemv["native_diff"] == 0
            and any(
                x["standard"]["passed"] and x["fresh"]["passed"] for x in ss.values()
            ),
            quant["passed"],
            all(x["passed"] for x in lang.values()),
        ],
    )


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, sort_keys=True, allow_nan=False))
