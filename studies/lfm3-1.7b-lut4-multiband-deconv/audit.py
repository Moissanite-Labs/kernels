"""Recompute the registered contrasts and gates from unrounded measurements."""

import sys
from pathlib import Path
from statistics import median
import math

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import ARMS, KEYS, RES, read, save, frozen, check
from factorial import contrasts
from telemetry import Sample, energy


def audit():
    sel = frozen()
    winner = sel["winner"]
    valid = sel["SR"]["validation"]
    check(winner == ("S" if valid[0]["kl"] <= valid[1]["kl"] else "S+R"), "selection")
    cleanup = {}

    def result(name):
        r = read(RES / (name + ".json"))
        log = (RES.parent.parent / ("run_" + name + ".log")).read_text()
        post = int(log.strip().split("post_exit_mib=")[-1])
        check(r["cleanup_bytes"] == 0 and post < 50 and r["stage"] == name, name)
        cleanup[name] = dict(cleanup_bytes=r["cleanup_bytes"], post_exit_mib=post)
        return r["result"]

    result("fit")
    teacher = result("teacher")
    interventions = read(RES / "interventions.json")
    check(interventions["mirror_errors"] == interventions["bounds_errors"] == 0, "null")
    check(
        all(interventions["norm_changed"][k] == 0 for k in ("A", "S", "N_scale")),
        "norm",
    )
    for key in ("R", "SR"):
        scores = sel[key]["cv"]
        check(
            sel[key]["best"]
            == min(range(len(scores)), key=lambda i: scores[i]["loss"]),
            "readout",
        )
    for name, row in sel["ridge"].items():
        prefix = name.split(".", 3)[:3]
        pooled = [
            sel["ridge"][".".join(prefix + [proj, "scales_f16"])]
            for proj in row["chunk"]
        ]

        def cost(j):
            return sum(fold[j] for p in pooled for fold in p["sse"])

        check(row["index"] == min(range(12), key=cost), "pooled CV")

    raw = {a: result(a) for a in ARMS}
    arms = {}
    for a, data in raw.items():
        arm = {}
        for k in KEYS:
            r = data[k]
            base = raw["A"][k]
            n, w = (32, 512) if k == "long" else (8, 256)
            check(len(r["windows"]) == n and r["targets"] == n * w, k)
            if k in ("math", "arc"):
                check(
                    len(r["greedy"]) == 8 and all(len(x) == 16 for x in r["greedy"]),
                    "length",
                )
                check(
                    r["exact16"]
                    == sum(
                        x == y
                        for x, y in zip(r["greedy"], teacher["greedy"][k], strict=True)
                    ),
                    "exact",
                )
            fields = ("kl", "nll", "ppl", "top1_pct", "exact16")
            row = {key: r[key] for key in fields if key in r}
            for metric in ("kl", "nll", "top1_pct"):
                check(
                    math.isclose(
                        sum(v[metric] for v in r["windows"]) / n,
                        r[metric],
                        abs_tol=1e-12,
                    ),
                    metric,
                )
            row["wins"] = sum(
                x["kl"] < y["kl"]
                for x, y in zip(r["windows"], base["windows"], strict=True)
            )
            row["reduction_pct"] = 100 * (1 - r["kl"] / base["kl"])
            arm[k] = row
        arm["wins24"] = sum(arm[k]["wins"] for k in KEYS if k != "long")
        arms[a] = arm
    effects = {
        k: {
            m: contrasts({a: arms[a][k][m] for a in ARMS})
            for m in arms["A"][k]
            if m != "reduction_pct"
        }
        for k in KEYS
    }
    for split in effects.values():
        for d in split.values():
            check(
                math.isclose(
                    d["scale"] + d["readout"] + d["interaction"],
                    d["total"],
                    abs_tol=1e-12,
                ),
                "identity",
            )
    proof = result("reload")
    storage = read(RES / "storage.json")
    speed = {}
    for label in ("A", winner):
        trials = [result(f"decode_{i}_{label}") for i in range(1, 4)]
        check(
            all(
                len(t["token_ids"]) == 128 and t["label"] == label and t["pair"] == i
                for i, t in enumerate(trials, 1)
            ),
            label,
        )
        for t in trials:
            trace = [Sample(*r) for r in t["trace"]]
            values = energy(trace, t["start"], t["end"], 128, t["source"])
            check(all(t[k] == v for k, v in values.items()), "energy")
            check(t["nvml_peak_mib"] == max(r.memory_mib for r in trace), "peak")
            check(t["tok_s"] == 128 / (t["end"] - t["start"]), "rate")
        speed[label] = {
            m: (max if m.endswith("mib") else median)(t[m] for t in trials)
            for m in (
                "tok_s",
                "pytorch_peak_mib",
                "nvml_peak_mib",
                "nvml_avg_power_w",
                "energy_j_per_tok",
                "energy_tok_per_j",
                "energy_wh_run",
                "measured_hz",
            )
        }
        speed[label]["trials"] = [t["tok_s"] for t in trials]
    ratios = [
        b / a
        for a, b in zip(speed["A"]["trials"], speed[winner]["trials"], strict=True)
    ]
    gates = dict(
        K1=dict(
            bytes=storage["delta_bytes"] == 0,
            header=storage["same_header"],
            finite=storage["nonfinite"] == 0,
            flops=storage["extra_flops"] == 0,
            speed=median(ratios) >= 0.985,
            memory=max(x["nvml_peak_mib"] for x in speed.values()) <= 5.8 * 1024,
        ),
        K2=dict(null=arms["N_scale"]["wins24"] == 0),
        K3={
            k: proof[k]["hash_match"]
            and proof[k]["max_abs_logit_diff"] == 0
            and proof[k]["targets"] == raw["A"][k]["targets"]
            for k in KEYS
        },
    )
    for key, label, wiki, wins in (("pure", "S", 15, 20), ("selected", winner, 18, 22)):
        gates["K2"][key + "_wins"] = arms[label]["wins24"] >= wins
        for k, threshold in zip(KEYS, (wiki, wiki, 15, 12), strict=True):
            gates["K2"][key + "_" + k] = arms[label][k]["reduction_pct"] >= threshold
    for k in ("wiki", "long"):
        gates["K2"]["ppl_" + k] = arms[winner][k]["ppl"] <= arms["A"][k]["ppl"]
    failed = [
        g + "." + k for g, checks in gates.items() for k, v in checks.items() if not v
    ]
    out = dict(
        winner=winner,
        validation=valid,
        arms=arms,
        effects=effects,
        speed=speed,
        ratios=ratios,
        paired_pct=100 * (median(ratios) - 1),
        gates=gates,
        failed=failed,
        cleanup=cleanup,
    )
    save(RES / "audit.json", out)
    print(winner, failed, speed, ratios)
    return out


if __name__ == "__main__":
    audit()
