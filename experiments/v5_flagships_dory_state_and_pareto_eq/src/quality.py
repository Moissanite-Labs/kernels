"""Select equalization and temperature without accessing test losses."""

import gc, math, hashlib
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F
from models import Source
from data import save, digest, wiki, check


def inputs(source, report):
    tok = Tokenizer.from_file(str(source.base.root / "tokenizer.json"))

    def get(split, start, n):
        text, sha = wiki(split)
        ids = torch.tensor(
            tok.encode(text, add_special_tokens=False).ids[start : start + n]
        )
        check(len(ids) == n, split)
        report.setdefault("splits", []).append(
            dict(
                split=split,
                start=start,
                count=n,
                sha=sha,
                ids=digest(ids.numpy().tobytes()),
            )
        )
        return ids.reshape(-1, 256)

    if source.cache.name == "robust":
        return (
            get("validation", 4096, 4096),
            get("validation", 8192, 1024),
            get("test", 65536, 2048),
        )
    return (
        get("validation", 0, 512),
        get("validation", 512, 512),
        get("test", 32768, 2048 if source.hybrid else 1024),
    )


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
    for z, t, label in zip(raw.split(32), ref.split(32), y.flatten().split(32)):
        z, t, label = z.cuda().float(), t.cuda().float(), label.cuda()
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
        ppl=math.exp(raw),
        temperature=temp,
        cal=math.exp(cal),
        kl=kl,
        top1=100 * one,
        top5=20 * overlap,
        set5=100 * five,
    )


def run(s, mode):
    source = Source("hybrid" if mode == "robust" else mode)
    if mode == "robust":
        source.cache = source.cache.with_name(mode)
        source.cache.mkdir(exist_ok=True)
    report = dict(revision=source.revision, arms={}, sweep={})
    s.tokens = 0
    fit, val, test = inputs(source, report)
    path = "quality-" + mode + ".json"
    m, info = source.load("bf16")
    accum = {}
    handles = []

    def record(p):
        def hook(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1])
            a, n = accum.get(p, (0, 0))
            accum[p] = (a + x.float().square().sum(0), n + len(x))

        return hook

    for p in source.extended:
        handles.append(m.get_submodule(p).register_forward_pre_hook(record(p)))
    for batch in fit.split(4):
        logits(s, source, m, batch)
    for handle in handles:
        handle.remove()
    rms = {p: (a / n).sqrt().cpu() for p, (a, n) in accum.items()}
    check(set(rms) == source.extended, "RMS coverage")
    if mode == "robust":
        report["low_fraction"] = {}
        for p, r in rms.items():
            floor = r.mean() * 0.1
            report["low_fraction"][p] = (r < floor).float().mean().item()
            r.clamp_min_(floor)
    accum.clear()
    vref = logits(s, source, m, val)
    tref = logits(s, source, m, test)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    for key, t in (("validation", vref), ("test", tref)):
        raw = t.view(torch.int16).numpy()
        raw.tofile(source.cache / (key + ".raw"))
        report[key + "_logits"] = hashlib.sha256(raw).hexdigest()

    def add(key, info, v, t):
        temp = temperature(v, val)
        row = dict(**info, **scores(t, tref, test, temp))
        report["arms"][key] = row
        print(key, {k: v for k, v in row.items() if k != "windows"})
        save(path, report)

    add("bf16", info, vref, tref)
    base = source.base_arm

    def evaluate(arm):
        m, info = source.load(arm)
        v = logits(s, source, m, val)
        t = logits(s, source, m, test)
        add(arm, info, v, t)
        return scores(v, vref, val, 1.0)["kl"]

    base_kl = evaluate(base)
    source.convert("nf", 0, rms)
    evaluate("nf")
    if source.hybrid:
        source.convert("allnf", 0, rms)
        evaluate("allnf")
    for prefix in ("", "all") if source.hybrid else ("",):
        values = []
        for j in range(4):
            name = prefix + "eq" + str(j)
            if not j and not prefix:
                kl = base_kl
            else:
                source.convert(name, j / 4, rms)
                m, _ = source.load(name)
                v = logits(s, source, m, val)
                del m
                kl = scores(v, vref, val, 1.0)["kl"]
            print("validation", prefix, j, kl)
            values.append(kl)
        best = values.index(min(values))
        selected = prefix + "eq" + str(best) if prefix or best else base
        report["sweep"][prefix + "v5"] = dict(
            kl=values, alpha=best / 4, selected=selected
        )
        if prefix:
            evaluate("alleq0")
        if selected not in report["arms"]:
            evaluate(selected)
        report["arms"][prefix + "v5"] = report["arms"][selected]
        save(path, report)
