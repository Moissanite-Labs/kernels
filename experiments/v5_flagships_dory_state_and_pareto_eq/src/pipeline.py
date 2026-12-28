"""Replicate training and change only the branch dispatch."""

import json
from pathlib import Path
import torch
from loops import train, examples, benchmark, evaluate
from data import save, check


def run(s, mode):
    dataset, test, _ = examples()
    s.tokens = 0
    for seed in (11, 22, 33):
        ref = json.loads(Path(f"tasks-{seed}.json").read_text())["arms"]["B"]
        m = train("B", seed, dataset)
        s.tokens += len(dataset) * 4
        with torch.inference_mode():
            out = dict(seed=seed, quality=evaluate(m, test, "B"))
            s.tokens += len(test)
            check(out["quality"] == ref["quality"], "training replay changed")
            benchmark(s, m, test, "B", out, pipelined=True)
            for a, b in zip(out["runs"], ref["runs"]):
                check(
                    a["name"] == b["name"]
                    and a["passes"] == b["passes"]
                    and a["pred"] == b["pred"],
                    "dispatch mismatch",
                )
        save(f"pipeline-{seed}.json", out)
        del m
