"""Render paired quality windows without loading a model."""

import csv
import io
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def render():
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(
        [
            "model",
            "arm",
            "window",
            "targets",
            "mean_loss",
            "ppl",
            "mean_kl",
            "top1_pct",
            "top5_overlap_pct",
            "loss_minus_nf4",
        ]
    )
    for family in ("qwen", "gemma"):
        report = json.loads((RESULTS / (family + ".json")).read_text())

        def totals(record):
            if family == "gemma":
                return record["windows"]
            blocks = record["chunk_sums"]
            return [
                [sum(x) for x in zip(*blocks[i : i + 8])]
                for i in range(0, len(blocks), 8)
            ]

        baseline = totals(report["arms"]["nf4"])
        for name, item in report["arms"].items():
            for w, (row, nf) in enumerate(zip(totals(item), baseline, strict=True), 1):
                nll, kl, top, five = row[:4]
                out.writerow(
                    [
                        family,
                        name,
                        w,
                        512,
                        nll / 512,
                        math.exp(nll / 512),
                        kl / 512,
                        100 * top / 512,
                        (20 if family == "gemma" else 100) * five / 512,
                        (nll - nf[0]) / 512,
                    ]
                )
    return buf.getvalue()


if __name__ == "__main__":
    (RESULTS / "windows.csv").write_text(render())
