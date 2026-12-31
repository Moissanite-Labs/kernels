"""Recompute all cold checks and the preregistered paired decode statistic."""

import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import stage
from checks import promote
from common import RES, KEYS, check, read, save
from telemetry import Sample, energy


def parity():
    audit = read(RES / "audit.json")
    storage = read(RES / "storage.json")
    cold = read(RES / "reload.json")["result"]
    warm = read(RES / "BEST.json")
    check(
        all(
            cold[k]["max_abs_logit_diff"] == 0
            and all(cold[k][f] == warm[k][f] for f in ("sha256", "blocks", "targets"))
            for k in KEYS
        ),
        "reload",
    )
    blocks = sum(len(r["blocks"]) for r in cold.values())
    check(blocks == 176, "block count")
    cleanup = {"reload": stage("reload")}
    stats = {}
    for name in ("A", "BEST"):
        trials = []
        for i in (1, 2, 3):
            key = f"decode_{i}_{name}"
            cleanup[key] = stage(key)
            trial = read(RES / (key + ".json"))["result"]
            check(
                trial["label"] == name
                and trial["pair"] == i
                and trial["source"] == "NVML (direct)",
                key,
            )
            check(
                len(trial["token_ids"]) == 128
                and trial["tok_s"] == 128 / (trial["end"] - trial["start"]),
                key,
            )
            replay = energy(
                [Sample(*r) for r in trial["trace"]],
                trial["start"],
                trial["end"],
                128,
                trial["source"],
            )
            check(all(trial[k] == v for k, v in replay.items()), "trace")
            trials.append(trial)
        s = {
            k: median(t[k] for t in trials)
            for k in (
                "tok_s",
                "nvml_avg_power_w",
                "energy_j_per_tok",
                "energy_tok_per_j",
                "energy_wh_run",
                "measured_hz",
            )
        }
        for k in ("pytorch_peak_mib", "nvml_peak_mib", "peak_vram_mib"):
            s[k] = max(t[k] for t in trials)
        stats[name] = dict(**s, trials=[t["tok_s"] for t in trials])
    pairs = [b / a for a, b in zip(stats["A"]["trials"], stats["BEST"]["trials"])]
    targets = sum(r["targets"] for r in cold.values())
    diff = max(r["max_abs_logit_diff"] for r in cold.values())
    order = sorted(
        (read(RES / f"decode_{i}_{label}.json")["result"]["start"], i, label)
        for label in stats
        for i in range(1, 4)
    )
    check(
        [(i, k) for _, i, k in order]
        == [(1, "A"), (1, "BEST"), (2, "BEST"), (2, "A"), (3, "A"), (3, "BEST")],
        "pair order",
    )
    ok = promote(audit["quality_pass"], storage, blocks, targets, diff, pairs)
    result = dict(
        verdict="PROMOTE_V2" if ok else "NO_PROMOTE",
        targets=targets,
        max_abs_logit_diff=diff,
        energy_power_status="UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        quality_and_runtime_pass=ok,
        paired=pairs,
        retention=median(pairs),
        speed=stats,
        blocks=blocks,
        cleanup=cleanup,
    )
    save(RES / "parity.json", result)
    print(result)
    return result


if __name__ == "__main__":
    parity()
