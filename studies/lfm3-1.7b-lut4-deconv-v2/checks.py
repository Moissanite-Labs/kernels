"""Strict window wins and independent decision thresholds."""

from statistics import median

KEYS = ("wiki", "long", "math", "arc")


def compare(arm, control):
    return [
        x["kl"] < y["kl"]
        for x, y in zip(arm["windows"], control["windows"], strict=True)
    ]


def quality(gains, wins_a, wins_v1, null_short, null_long):
    return (
        all(gains[k] >= (3.5 if k in ("wiki", "long") else 3.0) for k in KEYS)
        and wins_a >= 54
        and wins_v1 >= 48
        and null_short == null_long == 0
    )


def promote(passed, storage, blocks, targets, diff, pairs):
    return (
        passed
        and storage["bytes"] == 1304068752
        and storage["packed"] == storage["scales_changed"] == 153
        and storage["delta_bytes"]
        == storage["extra_flops"]
        == storage["nonfinite"]
        == 0
        and blocks == 176
        and targets == 22528
        and diff == 0
        and len(pairs) == 3
        and median(pairs) >= 0.95
    )
