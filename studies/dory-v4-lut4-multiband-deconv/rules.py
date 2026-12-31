"""All comparisons use unrounded values."""

from statistics import mean
from math import isfinite

KEYS = ("eval_in", "eval_ood", "arc")
LIMITS = ((30, 0.036365), (20, 0.031545), (15, 0.027049))


def select(cv):
    stats = {}
    for arm in ("P", "P+N", "M", "M+N"):
        rows = cv[arm]
        if len(rows) != 8 or not all(
            len(row) == 2 and all(isfinite(x) and x >= 0 for x in row) for row in rows
        ):
            raise ValueError("calibration folds")
        w, c = map(mean, zip(*rows))
        stats[arm] = dict(prose=w, code=c, balanced=(w + c) / 2)
    p, m = [min((a, a + "+N"), key=lambda j: stats[j]["balanced"]) for a in ("P", "M")]
    wins = all(stats[p][k] < stats[m][k] for k in ("prose", "code"))
    return dict(means=stats, finalists=[p, m], best=p if wins else m)


def fidelity(scores, arm):
    result = {}
    for k, (drop, ceiling) in zip(KEYS, LIMITS, strict=True):
        t, a, b, n = [scores[k][j] for j in ("teacher", "A", arm, "Null")]
        reduction = 100 * (1 - b["kl"] / a["kl"])
        delta = b["ppl"] - a["ppl"]
        closer = abs(b["ppl"] - t["ppl"]) < abs(a["ppl"] - t["ppl"])
        ppl = (
            (delta < 0 and b["ppl"] < 21.016333 and closer)
            if k == "eval_in"
            else (
                (delta < 0 and b["ppl"] < (5.130874 if k == "eval_ood" else 9.344136))
                or (closer and b["ppl"] <= a["ppl"] + 0.015)
            )
        )
        wins = [x[1] < y[1] for x, y in zip(b["windows"], a["windows"], strict=True)]
        checks = dict(
            kl=reduction >= drop and b["kl"] <= ceiling,
            windows=len(wins) == 8 and all(wins),
            top1=b["top1_pct"] > a["top1_pct"],
            ppl=ppl,
            null=n["kl"] > a["kl"],
        )
        result[k] = dict(
            drop_pct=reduction,
            ppl_delta=delta,
            closer=closer,
            checks=checks,
            passed=all(checks.values()),
        )
    return result


def release_thresholds(scores, arm):
    """The final release also requires the stricter relative and WikiText cutoffs."""
    checks = fidelity(scores, arm)
    return (
        all(
            checks[k]["passed"] and checks[k]["drop_pct"] >= minimum
            for k, minimum in zip(KEYS, (30, 25, 17), strict=True)
        )
        and scores["eval_in"][arm]["ppl"] <= 21.0163
    )
