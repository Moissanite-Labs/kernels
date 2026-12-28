import hashlib
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import Source, check, corpus, load, save, tmp


def windows(split, count=None):
    ids, sha = corpus(split)
    ids = ids[:count].contiguous()
    return ids.cuda(), dict(
        tokens=ids.numel(),
        split=split,
        parquet_sha256=sha,
        token_ids_le_i64_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
    )


def batches(ids):
    for start in range(0, len(ids), 2048):
        labels = ids[start : start + 2048]
        b = (len(labels) + 511) // 512
        y = F.pad(labels, (0, b * 512 - len(labels)), value=11).reshape(b, 512)
        yield F.pad(y[:, :-1], (1, 0), value=1), labels


def scores(logits, ref, labels):
    q = F.log_softmax(logits.float(), -1)
    p = F.log_softmax(ref.float(), -1)
    nll = -q.gather(1, labels[:, None]).flatten()
    kl = (p.exp() * (p - q)).sum(-1, dtype=torch.float64)
    correct = logits.argmax(-1) == ref.argmax(-1)
    return torch.stack([torch.ones_like(nll), nll, kl, correct], -1)


def run(s, arm):
    is_base = arm == "bf16"
    full = len(sys.argv) < 4 or sys.argv[3] == "full"
    ids, meta = windows("test", None if full else int(sys.argv[3]))
    print(meta)
    check(
        meta["token_ids_le_i64_sha256"]
        == (
            "ae3b29a290974a975b16b5c375427335cfaa2f60a1e09a4defcc2b833b7e4201"
            if full
            else "4af360d79335f556a37d60c0a5dda6c9c927db7aa326d42f3126f79a6da74a18"
        ),
        "split",
    )
    check(len(ids) >= 16384, "test size")
    model = load(arm, True)
    teacher = None if is_base else Source()["lm_head.weight"].cuda()
    batches_out = []
    totals = np.zeros(4)
    t0 = time.monotonic()
    for i, (inputs, y) in enumerate(batches(ids)):
        x = model.model(input_ids=inputs, num_loops=4)[0].flatten(0, 1)[: len(y)]
        path = tmp / f"bf16-hidden-{i}.raw"
        if is_base:
            x.cpu().view(torch.int16).numpy().tofile(path)
            ref = x
        else:
            ref = (
                torch.from_numpy(np.fromfile(path, dtype=np.int16))
                .view(torch.bfloat16)
                .reshape_as(x)
                .cuda()
            )
        stats = []
        for j in range(0, len(y), 128):
            sl = slice(j, j + 128)
            z = model.lm_head(x[sl])
            z0 = z if is_base else F.linear(ref[sl], teacher)
            stats.append(scores(z, z0, y[sl]))
            del z, z0
        arr = torch.cat(stats).cpu().numpy()
        check(np.isfinite(arr).all(), "nonfinite log prob")
        totals += arr.sum(0)
        batches_out.append(
            dict(windows=[arr[j : j + 512].sum(0).tolist() for j in range(0, len(y), 512)])
        )
        del x, ref
        if i % 8 == 0 or totals[0] == len(ids):
            print(
                i,
                int(totals[0]),
                round(time.monotonic() - t0, 2),
                summary(totals),
                torch.cuda.max_memory_allocated() / 2**20,
            )
            save(f"eval-{arm}.json", dict(**meta, summary=summary(totals), batches=batches_out))
    check(totals[0] == len(ids), "incomplete split")
    s.tokens = len(ids)
    del model, teacher, ids, inputs, y, stats


def summary(totals):
    n, loss, kl, match = totals
    return dict(tokens=int(n), ppl=math.exp(loss / n), kl=kl / n, top1_pct=match * 100 / n)
