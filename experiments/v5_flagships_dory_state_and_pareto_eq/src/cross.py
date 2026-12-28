"""Evaluate the locked follow-up on the first probe, for diagnosis only."""

import hashlib
from pathlib import Path
import torch
from data import check, save
from models import Source, read
from quality import inputs, logits, scores


def run(s, mode):
    source = Source("hybrid")
    prior = read(Path("quality-hybrid.json"))
    locked = read(Path("quality-robust.json"))
    report = {}
    y = inputs(source, report)[-1]
    path = source.cache / "test.raw"
    with path.open("rb") as file:
        check(
            hashlib.file_digest(file, "sha256").hexdigest() == prior["test_logits"],
            "teacher hash",
        )
    ref = (
        torch.from_file(str(path), size=y.numel() * 131072, dtype=torch.int16)
        .view(torch.bfloat16)
        .reshape(-1, 131072)
    )
    source.cache = source.cache.with_name("robust")
    s.tokens = 0
    for key in ("v5", "allv5"):
        m, info = source.load(locked["sweep"][key]["selected"])
        report[key] = dict(
            **info,
            **scores(
                logits(s, source, m, y), ref, y, locked["arms"][key]["temperature"]
            ),
        )
        print(key, report[key]["kl"], report[key]["top1"], flush=True)
        del m
    save("cross.json", report)
