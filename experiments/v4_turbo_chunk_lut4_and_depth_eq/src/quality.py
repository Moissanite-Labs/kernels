"""Select equalization and temperature without accessing test losses."""

import gc, math
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F
from models import Source
from data import save, digest, wiki, check


def logits(s, source, m, y):
    ids = F.pad(y[:, :-1], (1, 0), value=1).cuda()
    chunks = []
    for x in ids.split(4):
        h = (
            m.model(input_ids=x, num_loops=4)[0]
            if source.hybrid
            else m.model(input_ids=x, use_cache=False).last_hidden_state
        )
        for t in h.flatten(0, 1).split(32):
            chunks.append(m.lm_head(t).cpu())
    s.tokens += y.numel()
    return torch.cat(chunks)


def temperature(raw, y):
    # Solve the convex loss in inverse temperature on validation alone.
    z = raw.cuda().float()
    y = y.flatten().cuda()
    actual = z.gather(1, y[:, None]).mean()
    lo, hi = 0.25, 4.0
    for _ in range(22):
        mid = (lo + hi) / 2
        if ((z * mid).softmax(1) * z).sum(1).mean() > actual:
            hi = mid
        else:
            lo = mid
    return 2 / (lo + hi)


def top(z):
    floor = z.topk(5).values[:, 4:5]
    keys = z.size(1) - torch.arange(z.size(1), dtype=torch.int32, device=z.device)
    return (
        torch.where(z > floor, keys + z.size(1), torch.where(z == floor, keys, 0))
        .topk(5)
        .indices.sort(1)
        .values
    )


def scores(raw, ref, y, temp):
    parts = []
    for part_z, part_t, labels in zip(
        raw.split(32), ref.split(32), y.flatten().split(32)
    ):
        z, t, label = part_z.cuda().float(), part_t.cuda().float(), labels.cuda()
        p, q = t.log_softmax(-1), z.log_softmax(-1)
        a, b = top(t), top(z)
        parts.append(
            torch.stack(
                (
                    -q.gather(1, label[:, None]).flatten(),
                    F.cross_entropy(z / temp, label, reduction="none"),
                    (p.exp() * (p - q)).sum(1, dtype=torch.double),
                    t.argmax(1) == z.argmax(1),
                    (a == b).all(1),
                    (a[:, :, None] == b[:, None, :]).sum((1, 2)),
                ),
                1,
            ).cpu()
        )
    totals = torch.cat(parts).view(-1, 256, 6).sum(1)
    n = y.numel()
    raw, cal, kl, one, five, overlap = (totals.sum(0) / n).tolist()
    return dict(
        n=n,
        windows=totals.tolist(),
        observations=torch.cat(parts)[:, :4].tolist(),
        ppl=math.exp(raw),
        temperature=temp,
        cal=math.exp(cal),
        kl=kl,
        top1=100 * one,
        top5=20 * overlap,
        set5=100 * five,
    )


def split(source, report, part, offset, n):
    tok = Tokenizer.from_file(str(source.base.root / "tokenizer.json"))
    text, sha = wiki(part)
    ids = torch.tensor(
        tok.encode(text, add_special_tokens=False).ids[offset : offset + n]
    )
    check(len(ids) == n, "token range")
    report.setdefault("splits", []).append(
        dict(
            split=part,
            start=offset,
            count=n,
            sha=sha,
            ids=digest(ids.numpy().tobytes()),
        )
    )
    return ids.view(-1, 256)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def run(s, mode):
    src = Source("hybrid")
    s.tokens = 0
    report = dict(arms={})
    dev = split(src, report, "validation", 8192, 1024)
    test = split(src, report, "test", 180224, 2048)
    teach, _ = src.load("bf16")
    teacher = logits(s, src, teach, test)
    del teach
    free()
    for key in ["v4", "turbo", "nf", "bnb"]:
        model, info = src.load("v4" if key == "turbo" else key)
        v = logits(s, src, model, dev)
        z = logits(s, src, model, test)
        del model
        free()
        if key == "v4":
            gold = z
        elif key == "turbo":
            check(torch.equal(gold, z), "prefill parity")
            del gold
        row = scores(z, teacher, test, temperature(v, dev))
        row.update(**info)
        report["arms"][key] = row
        print(key, *(row[k] for k in ("kl", "top1", "ppl", "cal")))
        save("quality-" + mode + ".json", report)
        del v, z
        free()
