"""Measure changes due to fresh BF16 prefills versus the prior replay."""

import torch
import sys
import json
from pathlib import Path

torch.set_num_threads(2)
rows = []
for path in sorted(Path(sys.argv[1]).glob("Qwen2.5-*.pt")):
    before, after = [
        torch.load(p, weights_only=True, map_location="cpu")
        for p in [path, Path("../replays") / path.name]
    ]
    for name, i in zip("QKV", range(3)):
        count = diff = norm = err = 0
        for aa, bb in zip(before, after):
            a, b = aa[i].double(), bb[i].double()
            count += a.numel()
            diff += int((a != b).sum())
            norm += float(a.square().sum())
            err += float((a - b).square().sum())
        rows.append(
            dict(case=path.stem, tensor=name, entries=count, changed=diff, rel_l2=(err / norm) ** 0.5)
        )
        print(path.stem, name, diff / count, rows[-1]["rel_l2"])
Path("replay_delta.json").write_text(json.dumps(rows, indent=2))
