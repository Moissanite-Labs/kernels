"""Emit the deterministic integer report in the same order as verify.c."""

import json
from pathlib import Path
import sys

# Isolated mode omits the script directory. Load just these local modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth
import doorbell
import tiles


def report():
    data = {"depth": depth.report(), "doorbell": doorbell.report(), "tiles": tiles.report()}
    for name, group in data.items():
        if not group["controls"] == group["killed"] == group["mutants"] > 0:
            raise ValueError(f"non-vacuity failure in {name}")
    if sum(g["mutants"] for g in data.values()) < 64:
        raise ValueError("too few mutants")
    return data


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, separators=(",", ":")))
