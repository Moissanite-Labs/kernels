"""Recover teacher surprisal for the descriptive tail calculation only."""
import json
from pathlib import Path

import torch
from data import check, save
from models import Source
from quality import logits
from experiment import windows


def run(s, mode):
    s.tokens = 0
    src = Source("hybrid")
    report = {}
    targets = windows(src.base.root, report, "test", 212992, 8, 256)
    frozen = json.loads(Path("experiment-lens.json").read_text())
    check(report["inputs"][0] == frozen["inputs"][-1], "teacher input")
    teacher, _ = src.load("bf16")
    ref = logits(s, src, teacher, targets)
    loss = []
    for batch, labels in zip(ref.split(32), targets.flatten().split(32), strict=True):
        z = batch.cuda().float().log_softmax(-1)
        loss.extend((-z.gather(1, labels.cuda()[:, None])).flatten().tolist())
    report["loss"] = loss
    save("reference-lens.json", report)
