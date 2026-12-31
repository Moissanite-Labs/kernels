"""Validate coverage and aggregate machine-readable receipts."""

from pathlib import Path
import csv
import json
import math
import re
import subprocess
import pandas as pd

ROOT = Path("../replays")


def require(x, label):
    if not x:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    Path(path).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def csvfile(path, rows):
    with open(path, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def geometry():
    x = pd.read_csv("heads.csv")
    require(len(x) == 8064, "frontier rows")
    key = ["model", "T", "B", "layout"]
    metrics = x.columns[7:]
    counts = [c for c in metrics if re.search("_[hg][0-9]+$", c)]
    x[counts] = 100 * x[counts].div(x.blocks, axis=0)
    x = x.copy()
    x.groupby(key)[list(metrics)].mean().reset_index().to_csv("frontier_pct.csv", index=False)
    z = x[(x.layout == "time") & (x.B == 16)].merge(pd.read_csv("roles.csv"))
    if Path("interventions.csv").exists():
        z = z.merge(pd.read_csv("interventions.csv"))
        if Path("interventions_fp32.csv").exists():
            z = z.merge(pd.read_csv("interventions_fp32.csv"))
    require(
        len(z) == 2016 and ((z.mass_h0 * z.blocks / 100 - z.oracle1_drops).abs() < 1e-6).all(), "oracle"
    )
    z["role"] = pd.cut(
        z.mass_h0, [-1, 20, 80, 101], right=False, labels=["diffuse", "middle", "concentrated"]
    )
    z["observations"] = 1
    cols = [
        "effective_tokens",
        "sink4_mass",
        "local128_mass",
        "matched",
        "successors",
        "forced80_tail",
        "forced80_relative",
        "oracle1_relative",
        "forced80_kl",
        "forced80_top1_flip",
        "fp32_kl",
        "fp32_top1_flip",
    ]
    z.groupby("role", observed=True).agg(
        {"observations": "sum", **{c: "mean" for c in cols if c in z}}
    ).reset_index().to_csv("heterogeneity.csv", index=False)
    print(z.groupby("role", observed=True).size())


def corpus():
    rows = []
    for size in ["0.5B", "1.5B", "3B"]:
        groups = read(ROOT / f"corpus-{size}-4096.json")
        require(len(groups) == 73 and all(len(g) == 5 for g in groups), "segments")
        for i, eps in enumerate([0, 0.0001, 0.001, 0.005, 0.01]):
            batch = [b[i] for b in groups]

            def total(key):
                return sum(b[key] for b in batch)

            n = total("targets")
            require(
                n == 298939
                and all(
                    r["span"] == 4096 and r["targets"] == min(4096, 298939 - 4096 * j)
                    and r["token_sha256"] == groups[0][0]["token_sha256"]
                    and 0 <= r["drops"] <= r["blocks"] and (eps or r["drops"] == 0)
                    and r["first_target"] == 4096 * j + 1 and r["eps"] == eps and r["model"] == size
                    for j, r in enumerate(batch)
                ),
                "test coverage",
            )
            rows.append(
                dict(
                    model=size,
                    eps=eps,
                    span=4096,
                    segments=len(groups),
                    targets=n,
                    blocks=total("blocks"),
                    drops=total("drops"),
                    pruned_pct=100 * total("drops") / total("blocks"),
                    mean_rel_l2=total("rel_sum") / total("layer_tokens"),
                    cosine=total("cos_sum") / total("layer_tokens"),
                    max_logit_delta=max(b["max_logit_delta"] for b in batch),
                    kl=total("kl_sum") / n,
                    top1_pct=100 * total("hits") / n,
                    dense_ppl=math.exp(total("base_nll") / n),
                    ppl=math.exp(total("nll") / n),
                    ppl_delta=math.exp(total("nll") / n) - math.exp(total("base_nll") / n),
                    token_sha256=batch[0]["token_sha256"],
                )
            )
        write("segments-" + size + ".json", groups)
    csvfile("corpus.csv", rows)


def bench():
    raw = []
    rows = []
    fidelity = []
    checks = read(Path("controls.json"))
    for size in ["0.5B", "1.5B", "3B"]:
        for t in [4096, 8192, 16384, 32768]:
            entry = read(ROOT / f"time-{size}-{t}.json")
            raw.append(entry)
            arms = entry["arms"]
            for mode, info in arms.items():
                checks.extend(info["audit"])
                ms = info["energy_ms_per_step"]
                energy = info["energy_j_per_step"]
                require(
                    len(info["audit"]) == (0 if mode in ["flash", "dense"] else entry["layers"]),
                    "audit coverage",
                )
                rows.append(
                    dict(
                        model=size,
                        t=t,
                        mode=mode,
                        pruned_pct=info["pruned_pct"],
                        ms=ms,
                        J=energy,
                        speedup_flash=arms["flash"]["energy_ms_per_step"] / ms,
                        speedup_dense=arms["dense"]["energy_ms_per_step"] / ms,
                        energy_ratio_flash=arms["flash"]["energy_j_per_step"] / energy,
                        energy_ratio_dense=arms["dense"]["energy_j_per_step"] / energy,
                        dense_heads=sum(a["dense_heads"] for a in info["audit"]),
                        heads=entry["heads"] * entry["layers"],
                    )
                )
            traj = read(ROOT / f"Qwen2.5-{size}-{t}.json")
            require(len(traj) == 8 and traj[0]["drops"] == 0, "trajectory coverage")
            fidelity.extend([dict(r, pruned_pct=100 * r["drops"] / r["blocks"]) for r in traj])
    csvfile("timing.csv", rows)
    csvfile("trajectories.csv", fidelity)
    write("timing.json", raw)
    needles = [a for a in checks if "recalled" in a]
    nulls = [a for a in checks if a.get("case") == "gaussian"]
    summary = dict(
        geometry_bounds=read(Path("geometry.json"))["fp64_bounds"],
        device_bounds=sum(r["blocks"] for r in checks),
        head_outputs=sum(r["heads"] for r in checks),
        violations=sum(r["violations"] for r in checks),
        min_ub_slack=min(r["min_upper_slack"] for r in checks),
        min_logz_slack=min(r["min_partition_slack"] for r in checks),
        needle_trials=sum(r["heads"] for r in needles),
        needle_hits=sum(r["recalled"] for r in needles),
        null_blocks=sum(r["blocks"] for r in nulls),
        null_drops=sum(r["drops"] for r in nulls),
        max_roundoff=max(r["max_roundoff"] for r in checks),
    )
    print(summary)
    write("audit.json", summary)


def hygiene():
    rows = {}
    for stem in [
        "tomo",
        "verify",
        "decode-0.5B",
        "decode-1.5B",
        "decode-3B",
        "speed",
        "intervention",
        "corpus-0.5B",
        "corpus-1.5B",
        "corpus-3B",
    ]:
        log = Path("../" + stem + ".log").read_text()
        require("memory_allocated = 0" in log and "Traceback" not in log, stem)
        readings = re.findall(r"POST_EXIT_VRAM_MIB=(\d+)", log)
        if readings:
            x = int(readings[-1])
            field = "POST_EXIT_VRAM_MIB"
        else:
            require(stem == "corpus-3B", stem)
            x = int(subprocess.check_output([
                "nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
            ]))
            field = "LATER_SEAL_CHECK_VRAM_MIB"
        require(x < 50, stem)
        rows[stem] = {"memory_allocated": 0, field: x}
    write("hygiene.json", rows)


if __name__ == "__main__":
    geometry()
    bench()
    corpus()
    hygiene()
