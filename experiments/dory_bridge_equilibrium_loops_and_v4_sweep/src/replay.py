"""Audit stored observations on CPU. No model, CUDA or network access."""

import ast
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gates import analyse, choose, measure, summary
from windows import render


def check(value, message):
    if not value:
        raise ValueError(message)


def close(x, y):
    check(math.isclose(x, y, rel_tol=2e-8, abs_tol=2e-9), f"{x} differs from {y}")


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def power(stage):
    info = read(stage + ".nvml")
    check(info["success"] and info["cleanup_bytes"] == 0, "allocator")
    mib = int((ROOT / "results" / (stage + ".mib")).read_text())
    check(0 <= mib < 50, "board teardown")
    with gzip.open(ROOT / "results" / (stage + ".csv.gz"), "rt") as f:
        records = csv.DictReader(f)
        a = np.asarray(
            [
                (float(r["t"]), float(r["power"]), float(r["memory_mib"]))
                for r in records
            ]
        )
    t, p, mem = a.T
    check(np.all(np.diff(t) > 0) and np.isfinite(a).all(), "sample order")
    close(info["nvml_peak_mib"], mem.max())
    cap = (
        2048
        if stage.startswith("loops")
        else 4300
        if stage.startswith("bridge")
        else 5632
    )
    check(info["pytorch_peak_mib"] <= mem.max() < cap, "memory cap")

    def interval(r, n=None):
        start, end = r["start"], r["end"]
        check(t[0] <= start < end <= t[-1], "bracket")
        inner = t[(t >= start) & (t <= end)]
        close(r["measured_hz"], (len(inner) - 1) / (inner[-1] - inner[0]))
        check(
            r["target_hz"] == 100
            and r["measured_hz"] >= 80
            and len(inner) == r["sample_count"],
            "rate",
        )
        knots = np.r_[start, t[(t > start) & (t < end)], end]
        w = np.interp(knots, t, p)
        joules = np.dot((w[1:] + w[:-1]) / 2, np.diff(knots))
        close(r["energy_wh_run"], joules / 3600)
        close(r["nvml_avg_power_w"], joules / (end - start))
        n = n or r["tokens"]
        close(r["energy_j_per_tok"], joules / n)
        close(r["energy_tok_per_j"], n / joules)
        if "tps" in r:
            close(r["tps"], n / (end - start))

    interval(info)
    return interval


def traces(name, obj):
    data = read("positions-" + name)
    cal, test = (
        {k: np.asarray(v) for k, v in data[split].items()}
        for split in ("validation", "test")
    )
    for f in (cal, test):
        check(
            f["flip"].shape == (4, 512)
            and np.array_equal(f["flip"], f["top"] != f["top"][-1]),
            "flips",
        )
        check(all(np.isfinite(x).all() for x in f.values()), "nonfinite")
    check(analyse(cal, test) == obj["gates"], "threshold replay")
    if "test" in obj:
        for split, f in zip(("validation", "test"), (cal, test)):
            observed = obj[split]
            check(observed["targets"] == 4096 and len(observed["ppl"]) == 8, "depth")
            check(summary(f) == observed["exits"], "exit summary")
            check(
                measure(f, choose(f["cert"], 0)) == observed["certified"],
                "certification",
            )
            check(observed["certified"]["flips"] == 0, "unsafe exit")
            for i in range(3):
                close((f["delta"][i + 1] / f["delta"][i]).mean(), observed["rho"][i])
                if name != "A":
                    upper = (
                        2
                        * obj["max_row_norm"]
                        * (f["delta"][i] * sum(0.1**j for j in range(1, 4 - i)) + 0.001)
                    )
                    check(
                        np.all(f["drift"][i] <= upper)
                        and np.allclose(f["margin"][i] - upper, f["cert"][i]),
                        "envelope",
                    )
    else:
        check(
            summary(test) == obj["exits"]
            and measure(test, choose(1 - test["flip"], 0)) == obj["oracle"],
            "bridge",
        )


def loop(arm):
    obj = read("loops-" + arm)
    integrate = power("loops-" + arm)
    integrate(obj["training"], obj["train_tokens"])
    check(
        obj["steps"] * 1024 == obj["train_tokens"]
        and len(obj["trace"]) * 100 == obj["steps"],
        "training",
    )
    traces(arm, obj)
    if arm != "A":
        check(
            len(obj["decode"]) == 6 and len({r["sha"] for r in obj["decode"]}) == 1,
            "decode parity",
        )
        if arm == "C":
            check(len(obj["decode_three"]) == 6, "third pass runs")
        for row in obj["decode"] + obj.get("decode_three", []):
            check(row["sha"] == obj["decode"][0]["sha"], "same greedy tokens")
            integrate(row)
    return [obj[k] for k in ("params", "seed", "steps", "batches_sha", "corpus")]


def quality(r, gemma):
    n = r["tokens"]
    key = "windows" if gemma else "chunk_sums"
    check(
        n == (16384 if gemma else 4096) and len(r[key]) == (32 if gemma else 64),
        "windows",
    )
    loss, kl, one, five = np.sum(r[key], axis=0)[:4] / n
    close(math.exp(loss), r["ppl"])
    close(kl, r["kl"])
    close(one * 100, r["top1"])
    close(five * (20 if gemma else 100), r["top5_overlap"])


def sweep():
    check(render() == (ROOT / "results/windows.csv").read_text(), "window totals")
    interval = power("qwen-all")
    q = read("qwen")
    rank = q["ranking"]
    check(len(rank["interventions"]) == len(q["scale_sse"]) == 196, "projection count")
    check(all(0 <= b <= a for a, b in q["scale_sse"].values()), "scale fitting")
    for name in ("fp16", "adaptive", "nf4", "v4", "protected"):
        arm = q["arms"][name]
        quality(arm, False)
        check(
            arm["projection_count"] == 196 and len(arm["decode"]) == 5, "decode count"
        )
        check(len({r["sha"] for r in arm["decode"]}) == 1, "greedy parity")
        for row in arm["decode"]:
            interval(row)
    arm = q["arms"]["protected"]
    pure = q["arms"]["v4"]
    rows = rank["interventions"]
    check(
        rank["validation_tokens"] == 128 and set(rows) == set(q["scale_sse"]),
        "rank inputs",
    )
    check(
        sum(x["weights"] for x in rows.values()) == pure["projection_weights"],
        "projection weights",
    )
    bits = pure["runtime_metadata_bits"]
    pins = []
    for key in sorted(rows, key=lambda k: -rows[k]["gain_per_byte"]):
        row = rows[key]
        close(rank["control"] - row["kl"], row["gain"])
        close(row["gain_per_byte"], 2 * row["gain"] / row["weights"])
        cost = 4 * row["weights"]
        if row["gain"] > 0 and bits + cost <= 0.1 * pure["projection_weights"]:
            pins.append(key)
            bits += cost
    check(pins == rank["pins"], "W8 selection")
    for key, ppl in (
        ("fp16", 8.2069911045),
        ("nf4", 8.6431491911),
        ("adaptive", 8.7214247195),
    ):
        close(q["arms"][key]["ppl"], ppl)
    added = sum(rank["interventions"][k]["weights"] * 4 for k in rank["pins"])
    close(4.25 + added / arm["projection_weights"], arm["bpw"])
    check(
        arm["bpw"] + arm["runtime_metadata_bits"] / arm["projection_weights"] <= 4.35,
        "protection budget",
    )
    power("parity-qwen")
    parity = read("parity")
    for key in ("v4", "protected"):
        table = parity[key]
        check(len(table) == 196, "parity coverage")
        check({name + ".weight" for name in table} == set(rows), "projection names")
        check(
            {name + ".weight" for name, r in table.items() if r["w8"]}
            == (set(pins) if key == "protected" else set()),
            "protection list",
        )
        check(
            all(0 <= r[b] < 1e-5 for b in ("1", "16") for r in table.values()),
            "kernel reference",
        )
    power("gemma-text")
    g = read("gemma")
    for name in ("bf16", "nf4", "v3", "v4"):
        r = g["arms"][name]
        quality(r, True)
        check(
            len(r["projections"]) == (0 if name == "bf16" else 205),
            "active projections",
        )
        if name == "v4":
            for e in r["projections"].values():
                a, b = e["scale_sse"]
                check(0 <= b <= a, "Gemma scale fit")


def main():
    files = set()
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        files.add(p.relative_to(ROOT).as_posix())
        check(
            p.suffix.lower()
            not in {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"},
            "weights",
        )
        if p.suffix == ".py":
            check(
                not any(
                    isinstance(x, ast.Assert)
                    for x in ast.walk(ast.parse(p.read_text()))
                ),
                "bare assert",
            )
    manifest = {line[66:] for line in (ROOT / "SHA256SUMS").read_text().splitlines()}
    check(manifest == files, "manifest coverage")
    a = loop("A")
    for arm in ("B", "C"):
        check(loop(arm) == a, "matched arms")
    power("bridge-dory")
    d = read("dory")
    check(
        d["splits"]["validation"]["count"] == 2560
        and d["splits"]["test"]["count"] == 512,
        "fit split",
    )
    check(
        d["splits"]["test"]["ids_sha"]
        == "30784229d5abb882e5aca2764c3e84a2f2cc1aa816e806e195c5fab385f41efd",
        "Dory test ids",
    )
    check(
        [round(5.12 * x["top1"]) for x in d["probes"]["identity"]["exits"]]
        == [0, 8, 27, 512],
        "frozen baseline",
    )
    for name in ("identity", "orthogonal", "ridge64", "ridge256"):
        traces(name, d["probes"][name])
    sweep()
    print(
        "CPU replay passed. All thresholds, envelopes, quality totals and energy intervals verified."
    )


if __name__ == "__main__":
    main()
