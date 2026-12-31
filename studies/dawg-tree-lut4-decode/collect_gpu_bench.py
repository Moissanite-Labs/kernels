"""Read the raw evidence and prepare machine-readable and Markdown tables."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_gpu_bench as v

OUT = v.ROOT / "receipts_gpu"
FAMILIES = dict(
    zip(v.GROUPS, ["code", "RAG", "structured/math", "cold_prose", "overall"])
)
ARMS = dict(
    zip(v.ARMS, ["Base", "Linear_PLD4", "Linear_PLD8", "DAWG_8", "DAWG_12", "DAWG_16"])
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tabulate(labels, rows, strings=2):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [
            line(labels),
            line(["---"] * strings + ["---:"] * (len(labels) - strings)),
            *map(line, rows),
        ]
    )


def csvfile(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def headline(group):
    rows = []
    for g, title in FAMILIES.items():
        for a, arm in ARMS.items():
            r = group[g][a]
            rows.append(
                [
                    title,
                    arm,
                    f"{r['tok_s']:.2f}",
                    f"{r['vs_base']:.3f}",
                    f"{r['vs_pld8']:.3f}",
                    f"{r['mean_hits']:.3f}",
                    f"0/{r['tokens']}",
                    f"{r['peak_reserved_mib']:.0f}",
                    f"{r['peak_board_mib']:.0f}",
                    f"{r['watts']:.2f}",
                    f"{r['j_tok']:.3f}",
                    f"{r['tok_j']:.3f}",
                    f"{r['wh']:.4f}",
                ]
            )
    return tabulate(
        [
            "Family",
            "Arm",
            "tok/s",
            "× Base",
            "× PLD8",
            "Hits/step",
            "Diff",
            "Res MiB",
            "Board MiB",
            "W",
            "J/tok",
            "tok/J",
            "Wh",
        ],
        rows,
    )


def tables(runs):
    parts = {}
    for stage in ["initial", "optimized"]:
        parts[stage] = headline(runs[stage]["groups"])
    cold = []
    compare = []
    for a, name in ARMS.items():
        p, q = [runs[s]["groups"]["cold"][a] for s in ("initial", "optimized")]
        delta = lambda r: f"{100 * (r['latency_ratio'] - 1):+.2f}%"
        cold.append(
            [
                name,
                p["blocks"],
                p["steps"],
                f"{p['seconds']:.4f}",
                delta(p),
                f"{q['seconds']:.4f}",
                delta(q),
                ("pass" if p["cold_pass"] else "fail")
                + " / "
                + ("pass" if q["cold_pass"] else "fail")
                if a.startswith("tree")
                else "control",
            ]
        )
    for g, family in FAMILIES.items():
        for a in v.ARMS[3:]:
            p, q = [runs[s]["groups"][g][a] for s in ("initial", "optimized")]
            compare.append(
                [
                    family,
                    ARMS[a],
                    p["steps"],
                    p["blocks"],
                    p["forked"],
                    f"{100 * p['live_fraction']:.1f}%",
                    f"{p['block_interval_ms']:.2f}",
                    f"{q['block_interval_ms']:.2f}",
                    f"{p['seconds']:.3f}",
                    f"{q['seconds']:.3f}",
                    f"{100 * (q['tok_s'] / p['tok_s'] - 1):+.2f}%",
                ]
            )
    parts["cold"] = tabulate(
        [
            "Arm",
            "Blocks",
            "Steps",
            "Initial s",
            "vs Base",
            "After s",
            "vs Base",
            "Gate before / after",
        ],
        cold,
        1,
    )
    parts["delta"] = tabulate(
        [
            "Family",
            "Arm",
            "Steps",
            "Blocks",
            "Forks",
            "Live lanes",
            "Initial block ms",
            "After block ms",
            "Initial s",
            "After s",
            "Δ tok/s",
        ],
        compare,
    )
    device, host = [], []
    for stage, label in (("profile", "Initial"), ("profile_opt", "After")):
        for k, r in runs[stage].items():
            device.append(
                [label, k]
                + [
                    f"{r[key + '_event_ms']:.3f}"
                    for key in [
                        "lut4",
                        "w8",
                        "gdp",
                        "mask",
                        "kv",
                        "sdpa",
                        "attention_other",
                        "restore",
                        "other",
                    ]
                ]
                + [f"{r['instrumented']:.3f}"]
            )
            host.append(
                [label, k]
                + [
                    f"{r[key]:.3f}"
                    for key in (
                        "control",
                        "verify_ms",
                        "commit_ms",
                        "host_residual_ms",
                        "draft_ms",
                        "stage_ms",
                        "launch_ms",
                        "readback_ms",
                        "walk_restore_ms",
                        "drain_ms",
                        "capture_ms",
                    )
                ]
            )
    parts["device"] = tabulate(
        [
            "Pass",
            "K",
            "LUT4",
            "W8",
            "GDP",
            "Mask",
            "KV",
            "SDPA",
            "Attn rest",
            "Restore",
            "Other",
            "Wall",
        ],
        device,
    )
    parts["host"] = tabulate(
        [
            "Pass",
            "K",
            "Wall",
            "GPU verify",
            "GPU commit",
            "Residual",
            "Draft",
            "Stage",
            "Launch",
            "Readback",
            "Walk + enqueue",
            "Drain",
            "Capture",
        ],
        host,
    )
    micro = []
    for row in runs["microbench"]["rows"]:
        if (row["format"], row["inputs"], row["outputs"]) in [
            ("LUT4", 3072, 3072),
            ("LUT4", 3072, 12288),
            ("W8", 3072, 131072),
        ] and row["k"] > 1:
            micro.append(
                [
                    row["format"],
                    str(row["inputs"]) + " → " + str(row["outputs"]),
                    row["k"],
                    f"{row['scalar_us']:.2f}",
                    f"{row['us']:.2f}",
                    f"{row['speedup']:.2f}",
                ]
            )
    parts["kernels"] = tabulate(
        ["Format", "Input → output", "K", "v4 scalar µs", "K-wide µs", "× vs K scalar"],
        micro,
    )
    return parts


def main():
    runs, cleanup = v.audit()
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "metrics.json", runs)
    write_json(v.ROOT / "GPU_TEARDOWN.json", cleanup)
    cases = v.read(v.ROOT / "bench/real_workloads.json")
    csvfile(
        "tasks.csv",
        [
            dict(
                stage=stage,
                task=case["name"],
                family=FAMILIES[case["regime"]],
                arm=arm,
                **runs[stage]["tasks"][case["name"]][a],
            )
            for stage in ("initial", "optimized")
            for case in cases
            for a, arm in ARMS.items()
        ],
    )
    csvfile("microbench.csv", runs["microbench"]["rows"])
    csvfile(
        "headline.csv",
        [
            dict(
                stage=stage, family=FAMILIES[g], arm=arm, **runs[stage]["groups"][g][a]
            )
            for stage in ("initial", "optimized")
            for g in v.GROUPS
            for a, arm in ARMS.items()
        ],
    )
    for name, table in tables(runs).items():
        (OUT / (name + ".md")).write_text(table + "\n")
    print(json.dumps(cleanup, indent=2))


if __name__ == "__main__":
    main()
