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
    with gzip.open(R / (name + ".csv.gz"), "rt") as f:
        require(
            all(0 <= int(r["utilization"]) <= 100 for r in csv.DictReader(f)),
            "utilization",
        )
    require(
        meta["board"] == "8 GiB SM 86 GPU"
        and "Uncontrolled laptop. Board only" in meta["disclaimer"],
        "board",
    )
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
    if name.startswith("profile_run"):
        rows = [q[x] for q in load(name).values() for x in ("step", "queued")]
    for row in rows:
        interval(row)
    ordered = sorted(rows, key=lambda row: row["start"])
    require(
        all(a["end"] <= b["start"] for a, b in zip(ordered, ordered[1:])), "overlap"
    )
    if rows and not name.startswith("depth"):
        require(sum(row["tokens"] for row in rows) == meta["tokens"], "stage totals")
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


def proposal(prompt, history, width):
    """Independent exhaustive check of the indexed host search."""
    for length in range(12, 3, -1):
        suffix = history[-length:]
        for end in range(len(prompt) - width + 1, length - 1, -1):
            if prompt[end - length : end] == suffix:
                return prompt[end : end + width - 1]
    return None


def grouped(rows, names, rounds, base, per=1):
    require(len(rows) == len(names) * rounds * per, "row count")
    points = {}
    for arm in names:
        series = []
        for j in range(rounds):
            subset = [r for r in rows if r["round"] == j and r["arm"] == arm]
            require(len(subset) == per, "incomplete pair")
            series.append(rates(subset))
        points[arm] = series
    return {
        a: dict(
            rates=list(map(median, zip(*p))),
            relative=[
                median(u[d] / v[d] for u, v in zip(p, points[base])) for d in (0, 1)
            ],
            paired=p,
        )
        for a, p in points.items()
    }


def compare(table, a, b):
    return [
        median(u[d] / v[d] for u, v in zip(table[a]["paired"], table[b]["paired"]))
        for d in (0, 1)
    ]


def quality():
    data = load("quality-final")
    require(
        [(r["start"], r["count"]) for r in data["splits"]]
        == [(8192, 1024), (180224, 2048)],
        "split",
    )
    out = {}
    for arm, q in data["arms"].items():
        require(
            len(q["windows"]) == 8 and len(q["observations"]) == 2048, "window count"
        )
        for j, window in enumerate(q["windows"]):
            for value, col in zip(
                window[:4], zip(*q["observations"][256 * j : 256 * (j + 1)])
            ):
                same(value, math.fsum(col))
        raw, cal, kl, agree = map(mean, zip(*q["observations"]))
        out[arm] = [kl, 100 * agree, math.exp(raw), math.exp(cal)]
        for key, value in zip(("kl", "top1", "ppl", "cal"), out[arm]):
            same(q[key], value)
    require(out["v4"] == out["turbo"], "shared prefill")
    return out


def profile():
    out = {}
    for name, row in load("profile_run-base").items():
        categories = dict(lut=0, direct=0, dense=0, attention=0, norm_ops=0, other=0)
        for key, v in row["kernel_ms"].items():
            if key.startswith(("void project<", "void gemm_4bit")):
                group = "lut"
            elif key.startswith("void direct<"):
                group = "direct"
            elif "fmha" in key:
                group = "attention"
            elif "gemv" in key or "cutlass::Kernel" in key:
                group = "dense"
            elif "MeanOps" in key or "rsqrt" in key:
                group = "norm_ops"
            else:
                group = "other"
            categories[group] += v
        categories.update(
            wall=1000 / row["step"]["tps"], queued=1000 / row["queued"]["tps"]
        )
        out[name] = categories
    return out


def decoding(name, q):
    data = load("decode-" + name)
    arms = ["v4", "nf", "bnb", "turbo"] + (["bnb_cached"] if name == "final" else [])
    table = grouped(data["runs"], arms, 6, "v4")
    require(len({tuple(r["prompt"]) for r in data["runs"]}) == 6, "distinct prompts")
    flips = hashes = 0
    require(len(data["max_abs"]) == 6, "logit rounds")
    for j in range(6):
        group = {r["arm"]: r for r in data["runs"] if r["round"] == j}
        for r in group.values():
            require(
                len(r["ids"]) == r["tokens"] == 64
                and r["prompt"] == group["v4"]["prompt"],
                "decode prompt",
            )
        a, b = group["turbo"], group["v4"]
        flips += sum(x != y for x, y in zip(a["ids"], b["ids"]))
        hashes += int(a["logit_hash"] == b["logit_hash"])
        if "bnb_cached" in group:
            require(
                group["bnb"]["logit_hash"] == group["bnb_cached"]["logit_hash"],
                "library cache",
            )
    ratios = {key: compare(table, "turbo", key) for key in arms if key != "turbo"}
    wins = {
        key: [
            (u > v if i == 1 else u < v)
            for i, (u, v) in enumerate(zip(q["turbo"], q[key.removesuffix("_cached")]))
        ]
        + [x > 1 for x in ratio]
        for key, ratio in ratios.items()
    }
    exact = flips == 0 and max(data["max_abs"]) < 0.001
    t, e = table["turbo"]["rates"]
    targets = t > 25 and e > 0.36 and ratios["v4"][0] > 1.28 and ratios["v4"][1] > 1
    return dict(
        table=table,
        ratios=ratios,
        axes=wins,
        flips=flips,
        hashes=hashes,
        delta=max(data["max_abs"]),
        targets=targets,
        passed=exact and targets and all(all(wins[k]) for k in ("nf", "bnb")),
        cached_pass=all(wins.get("bnb_cached", [False])),
    )


def micro(name):
    data = load("micro-" + name)
    out = []
    for kind in ("lut", "bf16"):
        for width in (4, 6, 8):
            rows = [
                dict(r, arm=r["method"])
                for r in data["runs"]
                if r["kind"] == kind and r["width"] == width
            ]
            matches = [
                r for r in data["checks"] if r["kind"] == kind and r["width"] == width
            ]
            require(
                len(matches) == 2 and matches[0]["n"] == matches[1]["n"] > 0, "counts"
            )
            tab = grouped(rows, ["serial", "chunk"], 3, "serial")
            out.append(
                dict(
                    kind=kind,
                    width=width,
                    n=matches[0]["n"],
                    diff=sum(r["diff"] for r in matches),
                    table=tab,
                )
            )
    return out


def depth(seed):
    data = load("depth-" + str(seed))
    require(
        len(set(data["splits"])) == 3 and len(set(data["params"].values())) == 1,
        "depth controls",
    )
    lim = min(
        (r for r in data["options"] if r[1] <= 1.005 * data["options"][-1][1]),
        key=lambda r: (-r[2], r[1]),
    )[0]
    require(lim == data["limit"], "margin selection")
    require(data["seed"] == seed and set(data["params"]) == set("ABC"), "arm controls")
    require(
        len(data["predictions"]["C"]["deep"]) == 2048
        and all(x in (0, 1) for x in data["predictions"]["C"]["deep"]),
        "exit flags",
    )
    require(all(r["tokens"] == 2048 for r in data["runs"]), "batch-one coverage")
    table = grouped(data["runs"], "ABC", 5, "B")
    targets = data["targets"]
    h = data["hops"]
    require(len(targets) == len(h) == 2048 and all(1 <= i <= 4 for i in h), "held out")
    for key, row in data["predictions"].items():
        valid = [a == b for a, b in zip(targets, row["pred"], strict=True)]
        require(len(row["loss"]) == 2048, "losses")
        table[key].update(
            acc=100 * mean(valid),
            hard=100 * mean(v for v, d in zip(valid, h) if d > 2),
            loss=mean(row["loss"]),
            repeat=len({r["hash"] for r in data["runs"] if r["arm"] == key}) == 1,
        )
    a, b, c = [table[x] for x in "ABC"]
    gap = [b["acc"] - a["acc"], b["hard"] - a["hard"]]
    gates = [
        gap[0] >= 10 and gap[1] >= 25 and b["loss"] < a["loss"],
        c["acc"] > a["acc"]
        and c["loss"] < a["loss"]
        and c["acc"] >= b["acc"] - 1
        and c["loss"] <= 1.02 * b["loss"],
        min(c["relative"]) >= 1.25 and all(v["repeat"] for v in table.values()),
    ]
    return dict(
        seed=seed,
        table=table,
        limit=lim,
        params=data["params"]["A"],
        exits=100 * (1 - mean(data["predictions"]["C"]["deep"])),
        gap=gap,
        gates=gates,
        passed=all(gates),
    )


def speculative(name, isolation):
    data = load(name)
    width = data["width"]
    require(
        len(data["prompts"]) == 6 and width in (4, 6, 8) and len(data["runs"]) == 45,
        "suites",
    )
    summaries = {}
    for suite in "AB":
        arms = ["fixed", "lookup"] + (["ref"] if suite == "A" else [])
        rows = [r for r in data["runs"] if (r["prompt"] < 3) == (suite == "A")]
        table = grouped(rows, arms, 3, "fixed", 3)
        match, states, ref_matches, ref_states = [], [], [], []
        attempts = accepted = ns = calls = 0
        for rep in range(3):
            total = exact = original = original_states = 0
            for idx in range(3) if suite == "A" else range(3, 6):
                subset = {
                    r["arm"]: r
                    for r in rows
                    if r["round"] == rep and r["prompt"] == idx
                }
                base = subset["fixed"]
                for row in subset.values():
                    require(
                        row["tokens"] == len(row["ids"]) == 128
                        and len(bytes.fromhex(row["state"])) == 32,
                        "trace",
                    )
                if suite == "A":
                    original += sum(
                        a == b for a, b in zip(base["ids"], subset["ref"]["ids"])
                    )
                    original_states += int(base["state"] == subset["ref"]["state"])
                trial = subset["lookup"]
                total += sum(a == b for a, b in zip(base["ids"], trial["ids"]))
                exact += int(base["state"] == trial["state"])
                prompt = data["prompts"][idx]
                pos = cycle = queries = 0
                while pos < 128:
                    proposed = None
                    if pos + width <= 128:
                        queries += 1
                        proposed = proposal(prompt, prompt + trial["ids"][:pos], width)
                    if proposed is None:
                        pos += 1
                        continue
                    where, p, v, n = trial["cycles"][cycle]
                    require(
                        pos == where
                        and proposed == p
                        and len(p) == width - 1
                        and len(v) == width,
                        "draft",
                    )
                    count = next((i + 1 for i, x in enumerate(p) if x != v[i]), width)
                    require(
                        count == n and v[:n] == trial["ids"][pos : pos + n], "commit"
                    )
                    pos += n
                    cycle += 1
                    accepted += n - 1
                require(
                    len(trial["cycles"]) == cycle and queries == trial["calls"],
                    "lookup count",
                )
                attempts += cycle * (width - 1)
                calls += queries
                ns += trial["lookup_ns"]
            match.append(total)
            states.append(exact)
            if suite == "A":
                ref_matches.append(original)
                ref_states.append(original_states)
        ratios = table["lookup"]["relative"]
        over = compare(table, "lookup", "ref") if suite == "A" else []
        passed = (
            (min(ratios) >= 1.5 and min(over) >= 1.9)
            if suite == "A"
            else ratios[0] >= 0.98
        )
        per_prompt = []
        for prompt_id in sorted({r["prompt"] for r in rows}):
            local = [r for r in rows if r["prompt"] == prompt_id]
            pair = grouped(local, arms, 3, "fixed")
            cycles = [c for r in local for c in r["cycles"]]
            per_prompt.append(
                dict(
                    index=prompt_id,
                    ratios=pair["lookup"]["relative"],
                    blocks=len(cycles),
                    accepted=sum(c[-1] - 1 for c in cycles),
                    scalar=384 - sum(c[-1] for c in cycles),
                )
            )
        summaries[suite] = dict(
            prompts=per_prompt,
            table=table,
            match=match,
            states=states,
            ref_match=ref_matches,
            ref_states=ref_states,
            accepted=accepted,
            attempts=attempts,
            calls=calls,
            draft_us=ns / calls / 1000,
            over=over,
            passed=passed and min(match) == 384 and min(states) == 3,
        )
    iso = all(
        r["diff"] == 0
        and (r["kind"] != "lut" or r["table"]["chunk"]["relative"][0] >= 2)
        for r in isolation
    )
    return dict(
        suites=summaries,
        isolated=iso,
        width=width,
        snapshot=data["snapshot_bytes"],
        passed=iso and all(v["passed"] for v in summaries.values()),
    )


def analyse():
    names = [
        "profile_run-base",
        "quality-final",
        "micro-tiles",
        "decode-paired",
        "micro-pairs",
        "decode-final",
        "depth-11",
        "depth-22",
        "depth-33",
        "spec-lookup",
    ]
    require(
        set(names) == {p.name[:-10] for p in R.glob("*.nvml.json")}, "stage inventory"
    )
    stages = {name: power(name) for name in names}
    q = quality()
    iso = micro("pairs")
    depths = [depth(seed) for seed in (11, 22, 33)]
    final = decoding("final", q)
    spec = speculative("spec-lookup", iso)
    return dict(
        profile=profile(),
        quality=q,
        prototype=decoding("paired", q),
        decode=final,
        micro=iso,
        first_micro=micro("tiles"),
        lookup=spec,
        depths=depths,
        stages=stages,
        gates=[final["passed"], spec["passed"], all(d["passed"] for d in depths)],
    )


if __name__ == "__main__":
    import render

    summary = analyse()
    dst = Path(sys.argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (dst / "summary.json").write_text(text)
    (dst / "RESULTS.md").write_text(render.tables(summary))
    (dst / "paired.svg").write_text(render.figure(summary))
    print(text, end="")
