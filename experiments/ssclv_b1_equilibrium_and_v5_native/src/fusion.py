"""Compare against the unmodified byte-sign release loader on the same prompt."""

from pathlib import Path
import gc
import torch
from data import save, check
from models import Source, read
from decode import bench


def run(s, mode):
    src = Source(mode)
    previous = read(Path("decode-hybrid.json"))
    selected = read(Path("quality-hybrid.json"))["sweep"]["v5"]["selected"]
    prompt = torch.tensor(previous["prompt"], device="cuda")[None]
    report = dict(prompt=previous["prompt"], runs=[])
    for j in range(6):
        for arm in ["native", "v5"][:: 1 if j % 2 == 0 else -1]:
            row = bench(s, src, selected if arm == "v5" else arm, prompt)
            row.update(round=j, arm=arm)
            expected = "v4" if arm == "native" else arm
            row["same_decode"] = row["ids"] == next(
                r["ids"] for r in previous["runs"] if r["arm"] == expected
            )
            check(len(row["ids"]) == 64, "length")
            report["runs"].append(row)
            print(j, arm, row["tps"], row["energy_tok_per_j"], row["same_decode"])
            save("fusion-hybrid.json", report)
            gc.collect()
            torch.cuda.empty_cache()
