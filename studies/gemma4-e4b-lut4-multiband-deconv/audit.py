"""Recompute the locked decisions and thresholds from raw receipts, with no test-time selection."""

from pathlib import Path
import sys, statistics, math

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

ARMS = ["A", "N", "B1", "B2", "B3", "B2+B3"]
SHORT = ["wiki", "math", "arc"]
FIELDS = [
    "tok_s",
    "nvml_avg_power_w",
    "energy_j_per_tok",
    "energy_tok_per_j",
    "energy_wh_run",
    "measured_hz",
]


def audit():
    runs = {}
    post = read(RES / "post_exit.json")
    check(max(post.values()) < 50, "post-exit GPU memory")

    def result(label):
        doc = read(RES / (label + ".json"))
        check(doc["cleanup_bytes"] == 0 and doc["seconds"] > 0, label)
        runs[label] = {k: v for k, v in doc.items() if k != "result"}
        runs[label]["post_exit_mib"] = post[label]
        return doc["result"]

    sel = read(RES / "selection.json")
    win = sel["winner"]
    check(sel["protocol_sha256"] == sha(HERE / "protocol.md"), "protocol")
    check(sel["data_sha256"] == read(RES / "overlap.json")["data_sha256"], "data")
    for arm in ["B1", "B2"]:
        detail = read(RES / (arm + "_ridge.json"))
        fit = result("cascade_" + arm)
        check(len(detail) == fit["projections"] == 343, "coverage")
        check(fit["shared_kv"] == reference["sharing"]["reuse"], "KV map")
        for p in detail.values():
            pooled = [
                sum(
                    row[j] for name in p["chunk"] for row in detail[name]["sse_by_fold"]
                )
                for j in range(12)
            ]
            check(p["pooled"] == min(range(12), key=pooled.__getitem__), "pooled CV")
            check(
                p["index"] == p["pooled" if arm == "B1" else "independent"],
                "ridge policy",
            )
            check(
                p["independent"]
                == min(range(12), key=lambda j: sum(f[j] for f in p["sse_by_fold"])),
                "ridge cv",
            )
        r = result("readout_" + arm)
        for k, v in r["arms"].items():
            check(
                v == sel["arms"][k]
                and v["index"]
                == min(
                    range(9) if k in ("B1", "B2") else range(9, 27),
                    key=lambda j: r["candidates"][j]["loss"],
                ),
                "readout cv",
            )
    check(
        win == min(ARMS[2:], key=lambda k: sel["arms"][k]["validation"]["kl"]), "winner"
    )
    check(
        max(r["start"] + r["seconds"] for r in runs.values())
        < read(RES / "evaluate_teacher.json")["start"],
        "order",
    )
    check(
        result("cascade_B1")["teacher_sha256"]
        == result("cascade_B2")["teacher_sha256"],
        "calibration teacher",
    )
    disk = read(RES / "storage.json")
    check(win == disk["winner"], "checkpoint")
    tf = result("evaluate_teacher")
    metrics = {a: result("evaluate_" + a) for a in ARMS}
    for a, m in metrics.items():
        wins = 0
        for key in SHORT + ["long"]:
            b = metrics["A"][key]
            v = m[key]
            check(v["targets"] == (16384 if key == "long" else 2048), "targets")
            check(len(v["windows"]) == (32 if key == "long" else 8), "windows")
            for metric in ("kl", "top1_pct", "ppl"):
                values = [r[metric] for r in v["windows"]]
                mean = (
                    statistics.mean(values)
                    if metric != "ppl"
                    else statistics.geometric_mean(values)
                )
                check(math.isclose(mean, v[metric], rel_tol=1e-9), "window aggregation")
            v["reduction_pct"] = 100 * (1 - v["kl"] / b["kl"])
            v["wins"] = sum(
                x["kl"] < y["kl"]
                for x, y in zip(v["windows"], b["windows"], strict=True)
            )
            if key in SHORT:
                wins += v["wins"]
            if key in ("math", "arc"):
                check(
                    len(v["greedy"]) == 8 and all(len(s) == 16 for s in v["greedy"]),
                    "prompts",
                )
                check(
                    v["exact16"]
                    == sum(
                        x == y
                        for x, y in zip(v["greedy"], tf["greedy"][key], strict=True)
                    ),
                    "greedy",
                )
        m["wins24"] = wins
    cold = result("evaluate_reload")
    exact = all(
        metrics[win][k]["logit_sha256"] == cold[k]["logit_sha256"]
        and metrics[win][k]["logit_sha256_128"] == cold[k]["logit_sha256_128"]
        and len(cold[k]["logit_sha256_128"]) * 128 == cold[k]["targets"]
        and cold[k]["max_abs_logit_diff"] == 0
        for k in SHORT + ["long"]
    )
    bench = reference["first_16384"]["B"]
    baseline_match = all(
        math.isclose(metrics["A"]["long"][k], bench[k], abs_tol=1e-6, rel_tol=1e-6)
        for k in ("kl", "ppl", "top1_pct")
    )
    speed = {}
    trials = {}
    for label in ("A", "winner"):
        rows = [result(f"decode_{label}_{j}") for j in [1, 2, 3]]
        trials[label] = rows
        check(
            all(
                len(r["token_ids"]) == 128
                and r["token_ids"] == rows[0]["token_ids"]
                and r["target_hz"] == 100
                and r["measured_hz"] >= 80
                for r in rows
            ),
            "decode",
        )
        speed[label] = {k: statistics.median(r[k] for r in rows) for k in FIELDS}
        speed[label].update(
            {k: max(r[k] for r in rows) for k in ("pytorch_peak_mib", "nvml_peak_mib")}
        )
    for i in range(1, 4):
        a, b = [runs[f"decode_{k}_{i}"] for k in ("A", "winner")]
        if i == 2:
            a, b = b, a
        check(
            a["start"] + a["seconds"] < b["start"] and a["pid"] != b["pid"],
            "paired order",
        )
    ratios = [b["tok_s"] / a["tok_s"] for a, b in zip(trials["A"], trials["winner"])]
    speed.update(
        paired_ratios=ratios, paired_delta_pct=100 * (statistics.median(ratios) - 1)
    )
    k1 = dict(
        storage=disk["bytes"] == 6476741268
        and disk["delta_bytes"] == 0
        and disk["raw_header_identical"],
        finite=disk["nonfinite"] == 0,
        flops=disk["extra_inference_flops"] == 0,
        speed=statistics.median(ratios) >= 0.985,
        memory=speed["winner"]["nvml_peak_mib"] <= 5.8 * 1024,
    )
    v = metrics[win]
    k2 = {
        k + "_kl": v[k]["reduction_pct"] >= cut
        for k, cut in zip(SHORT + ["long"], (20, 15, 12, 20))
    }
    k2.update(
        wins=v["wins24"] >= 22,
        null=metrics["N"]["wins24"] == 0,
        baseline_match=baseline_match,
    )
    for k in ("wiki", "long"):
        k2[k + "_ppl"] = v[k]["ppl"] <= metrics["A"][k]["ppl"]
    gates = {
        "check_scale_invariants": k1,
        "check_null_separation": k2,
        "check_reload_parity": dict(exact=exact),
    }
    failed = [g + " " + k for g, row in gates.items() for k, b in row.items() if not b]
    return dict(
        winner=win,
        arms=metrics,
        selection=sel,
        speed=speed,
        gates=gates,
        failed=failed,
        runs=runs,
        model_sha256=disk["model_sha256"],
        eligible_for_staging=not failed,
    )


if __name__ == "__main__":
    a = audit()
    save(RES / "audit.json", a)
    print(a["winner"], a["failed"], a["speed"])
