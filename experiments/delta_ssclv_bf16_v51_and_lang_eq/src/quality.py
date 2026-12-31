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


from pathlib import Path
import json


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


def layer(p):
    return int(p.split(".")[2]) if p.startswith("model.layers.") else 52


def convert(src, key, rms, a, f, gentle=False):
    scales = {p: x.clamp_min(f * x.mean()) for p, x in rms.items()}
    exponents = {p: a / 2 if gentle and 38 <= layer(p) < 52 else a for p in src.seeds}
    skip = set()
    if key == "trial":
        prev = getattr(src, "previous", {})
        skip = {
            p
            for p in src.seeds
            if p in prev
            and prev[p][0] == exponents[p]
            and torch.equal(prev[p][1], scales[p])
        }
    src.convert(key, exponents, scales, skip)
    src.previous = {p: (exponents[p], scales[p]) for p in src.seeds}


def collect(s, src, report):
    fit = split(src, report, "validation", 4096, 4096)
    m, _ = src.load("bf16")
    # Weights use a teacher temperature fitted on the activation split alone.
    ref = logits(s, src, m, fit)

    def fit_temp(raw, y):
        # Stream softmax batches since the teacher is resident.
        chunks = list(zip(raw.split(128), y.flatten().split(128)))
        lo, hi = 0.25, 4.0
        for _ in range(16):
            mid = (lo + hi) / 2
            diff = 0.0
            for z, t in chunks:
                u = z.cuda().float()
                diff += ((u * mid).softmax(1) * u).sum() - u.gather(
                    1, t.cuda()[:, None]
                ).sum()
            if diff.item() > 0:
                hi = mid
            else:
                lo = mid
        return 2 / (lo + hi)

    temp = fit_temp(ref, fit)
    loss = torch.cat(
        [
            F.cross_entropy(z.cuda().float() / temp, t.cuda(), reduction="none")
            for z, t in zip(ref.split(128), fit.flatten().split(128))
        ]
    )
    del ref
    weights = (loss / loss.mean()).square().clamp(0.25, 16)
    weights /= weights.mean()
    report.update(
        teacher_temp=temp,
        weight_min=weights.min().item(),
        weight_max=weights.max().item(),
    )
    accum = {}

    def hook(p):
        def capture(mod, args):
            x = args[0].flatten(0, -2).float().square()
            n = len(x)
            w = (
                batch_weights[:n]
                if p != "lm_head"
                else batch_weights[cursor[0] : cursor[0] + n]
            )
            if p == "lm_head":
                cursor[0] += n
            check(n == len(w), "alignment")
            a, b, count = accum.get(p, (0, 0, 0))
            accum[p] = (a + x.sum(0), b + (x * w[:, None]).sum(0), count + n)

        return capture

    handles = [m.get_submodule(p).register_forward_pre_hook(hook(p)) for p in src.seeds]
    for batch, portion in zip(fit.split(4), weights.split(1024)):
        batch_weights = portion
        cursor = [0]
        logits(s, src, m, batch)
    for handle in handles:
        handle.remove()
    check(set(accum) == set(src.seeds), "coverage")
    rms = [{p: (v[j] / v[2]).sqrt().cpu() for p, v in accum.items()} for j in range(2)]
    report["counts"] = {p: v[2] for p, v in accum.items()}
    return rms


def diagnostic(s, src, rms, report):
    old = split(src, report, "test", 98304, 2048)
    convert(src, "prior", rms, 0.25, 0.1)
    m, _ = src.load("v4")

    def losses():
        z = logits(s, src, m, old)
        return torch.cat(
            [
                F.cross_entropy(a.cuda().float(), t.cuda(), reduction="none").cpu()
                for a, t in zip(z.split(128), old.flatten().split(128))
            ]
        ).tolist()

    report["v4"] = losses()
    original = {}
    for p in src.seeds:
        mod = m.get_submodule(p)
        original[p] = mod.parts
        mod.parts = src.packed("prior", p)
    report["v5"] = losses()
    path = "quality-diagnostic.json"
    report["revert"] = {}
    save(path, report)
    # Restore one layer at a time in an otherwise unchanged model.
    for i in sorted(set(map(layer, src.seeds))):
        keep = {}
        for p in src.seeds:
            if layer(p) == i:
                mod = m.get_submodule(p)
                keep[p], mod.parts = mod.parts, original[p]
        report["revert"][str(i)] = losses()
        for p, parts in keep.items():
            m.get_submodule(p).parts = parts
        print("revert", i, flush=True)
        save(path, report)


def run(s, mode):
    src = Source("hybrid")
    s.tokens = 0
    report = {}
    if mode == "diagnostic":
        rms = collect(s, src, report)
        save(
            src.cache / "rms.json",
            [{p: t.tolist() for p, t in arm.items()} for arm in rms],
        )
        free()
        diagnostic(s, src, rms[0], report)
        return
    rms = [
        {p: torch.tensor(t) for p, t in arm.items()}
        for arm in json.loads((src.cache / "rms.json").read_text())
    ]
    dev = split(src, report, "validation", 8192, 1024)
    if mode == "final":
        recipe = json.loads(Path("quality-dev.json").read_text())["selected"]
        report["selected"] = recipe
        convert(src, "chosen", rms[recipe[0]], *recipe[1:])
        src.convert("nf", 0, rms[0])
        test = split(src, report, "test", 180224, 2048)

    def outputs(key):
        m, info = src.load(key)
        v = logits(s, src, m, dev)
        return v, logits(s, src, m, test) if mode == "final" else v, info

    _, teacher, _info = outputs("bf16")
    free()
    rows = report["arms"] = {}
    path = "quality-" + mode + ".json"

    def evaluate(key, name, recipe=None):
        v, z, info = outputs(key)
        free()
        t = temperature(v, dev)
        row = scores(z, teacher, test if mode == "final" else dev, t)
        row.update(recipe=recipe, **info)
        rows[name] = row
        print(name, *(row[k] for k in ("kl", "top1", "ppl", "cal")))
        save(path, report)
        free()

    evaluate("v4", "v4")
    if mode == "final":
        evaluate("nf", "nf")
        evaluate("chosen", "chosen", recipe)
        return

    def candidate(r):
        convert(src, "trial", rms[r[0]], *r[1:])
        evaluate("trial", str(len(rows)), r)

    def score(row):
        b = rows["v4"]
        return (
            sum(row[k] >= b[k] for k in ("ppl", "cal", "kl"))
            + int(row["top1"] <= b["top1"]),
            math.log(row["ppl"] * row["cal"]) + row["kl"] - row["top1"] / 100,
        )

    for variant in (0, 1):
        for alpha in (0.15, 0.30, 0.50, 0.75):
            for floor in (0.01, 0.03, 0.05, 0.10):
                candidate([variant, alpha, floor, False])
        best = min(
            (r for r in rows.values() if r["recipe"] and r["recipe"][0] == variant),
            key=score,
        )
        candidate(best["recipe"][:3] + [True])
    report["selected"] = min(list(rows.values())[1:], key=score)["recipe"]
    save(path, report)
