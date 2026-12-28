"""Fit the five calibration arms. No test data enters this module."""

import itertools
from contextlib import ExitStack

import torch

import ridge
from lut4 import NORM, Packed, check, fold_pair, groups


@torch.no_grad()
def march(teacher, student, ids):
    """Use the native forward for masks and RoPE. Stream the teacher one block at a time."""
    check(ids.size(0) == 64, "calibration windows")
    t, q = teacher.model, student.model
    device = ids.device
    state = t.embed_tokens(ids.cpu()).to(device)
    reflected, baseline, fitted, audit = {}, {}, {}, {}
    targets = {}

    def block(i, kw):
        nonlocal state
        if ids.is_cuda:
            print("Fitting layer", i, flush=True)
        tl = t.layers[i].to(device)

        def store(name, output):
            targets[name] = output[:48].cpu()

        with ExitStack() as hooks:
            for name, mod in tl.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    hooks.enter_context(
                        mod.register_forward_hook(lambda m, a, y, n=name: store(n, y))
                    )
            state = tl(state, **kw)
        tl.cpu()

    def fit(i, names, x):
        mods = [q.layers[i].get_submodule(n) for n in names]
        results = [ridge.fit(m, x[:48], targets.pop(n)) for m, n in zip(mods, names)]
        score = sum(s for _, s, _ in results)
        check(torch.isfinite(score).all(), "fold SSE")
        idx = int(score.sum(0).argmin())
        for name, mod, (d, s, b) in zip(names, mods, results):
            key = f"model.layers.{i}.{name}.scales_f16"
            old = mod.scales
            new, null = fold_pair(old, d[:, :, idx])
            baseline[key] = old.cpu().clone()
            fitted[key] = new.cpu()
            reflected[key] = null.cpu()
            audit[key] = {
                "index": idx,
                "chunk": names,
                "sse": (s + b[:, None]).tolist(),
                "changed": int((old != new).sum()),
            }
            old.copy_(new)

    with ExitStack() as hooks:
        for i, layer in enumerate(q.layers):
            hooks.enter_context(
                layer.register_forward_pre_hook(
                    lambda m, a, kw, i=i: block(i, kw), with_kwargs=True
                )
            )
            for names in groups(q.config.layer_types[i]):
                hooks.enter_context(
                    layer.get_submodule(names[0]).register_forward_pre_hook(
                        lambda m, a, i=i, n=names: fit(i, n, a[0])
                    )
                )
        output = tail(q, ids)
    check(
        not targets and len(fitted) == sum(isinstance(m, Packed) for m in q.modules()),
        "coverage",
    )
    return (
        baseline,
        fitted,
        reflected,
        audit,
        output,
        t.embedding_norm.to(device)(state),
    )


def tail(core, ids):
    pre = []

    def capture(m, args):
        z = args[0].float()
        pre.append(
            (
                z * torch.rsqrt(z.square().mean(-1, keepdim=True) + m.variance_epsilon)
            ).bfloat16()
        )

    with core.embedding_norm.register_forward_pre_hook(capture):
        actual = core(ids, use_cache=False).last_hidden_state
    check(torch.equal(pre[0] * core.embedding_norm.weight, actual), "readout rounding")
    return pre[0]


def proposals(g, h, m, hinge, w):
    for gamma in [0.0, 0.01, 0.05]:
        grad = g + gamma * hinge
        scalar = -grad.sum() / m.sum().clamp_min(1.0e-12)
        for step, penalty in itertools.product([0.5, 1.0, 1.5], [0.002, 0.02, 0.2]):
            s = (scalar * step).clamp(-0.1, 0.1)
            d = -(grad + s * m) / (h.clamp_min(0) + penalty)
            new = (
                w.float() * (1 + s + (d - d.mean()).clamp(-0.08, 0.08)).float()
            ).bfloat16()
            check(torch.isfinite(new).all(), "norm")
            yield {"gamma": gamma, "step": step, "penalty": penalty}, new


@torch.no_grad()
def readout(student, x, th, labels, hinge):
    head = student.lm_head
    w = student.model.embedding_norm.weight
    length = labels.size(1)
    check(
        labels.size(0) == 64 and x.shape == th.shape and x.shape[:2] == labels.shape,
        "shape",
    )

    def batches(start, end):
        for left in range(start, end, 4):
            for j in range(0, 4 * length, 64):

                def piece(t, left=left, j=j):
                    return t[left : left + 4].flatten(0, 1)[j : j + 64]

                logits = head(piece(th)).float()
                yield (
                    (left - start) // 4,
                    piece(x),
                    piece(labels),
                    logits,
                    logits.log_softmax(1),
                )

    stats = torch.zeros(4, len(w), dtype=torch.float64, device=w.device)
    for _, u, y, t, lp in batches(0, 48):
        v = u * w
        logits = head(v).float()
        q = logits.softmax(1)
        r = 1.05 * q - lp.exp()
        r.scatter_add_(
            1, y[:, None], torch.full_like(y[:, None], -0.05, dtype=torch.float)
        )
        tv, idx = t.topk(2, dim=1)
        gaps = logits.gather(1, idx)
        active = gaps[:, 0] - gaps[:, 1] < (tv[:, 0] - tv[:, 1]).clamp(max=1)
        hg = (head.weight[idx[:, 1]].float() - head.weight[idx[:, 0]].float()) * active[
            :, None
        ]
        center = q * (logits - (q * logits).sum(1, keepdim=True))
        g, h, b, m = [torch.zeros_like(u, dtype=torch.float) for _ in range(4)]
        for j, weight in enumerate(head.weight.split(8192)):
            sl = slice(8192 * j, 8192 * (j + 1))
            wt = weight.float()
            g.addmm_(r[:, sl], wt)
            b.addmm_(q[:, sl], wt)
            h.addmm_(q[:, sl], wt.square())
            m.addmm_(center[:, sl], wt)
        v = v.float()
        stats += torch.stack(
            [g * v, 1.05 * (h - b.square()) * v.square(), 1.05 * m * v, hg * v]
        ).sum(1, dtype=torch.float64) / (48 * length)

    def score(items, start):
        sums = torch.zeros(len(items), 2, 2, dtype=torch.float64, device=w.device)
        for fold, u, y, _, lp in batches(start, start + 8):
            p = lp.exp()
            for i, (_, norm) in enumerate(items):
                lq = head(u * norm).float().log_softmax(1)
                sums[i, fold, 0] += (p * (lp - lq)).sum(dtype=torch.float64) / (
                    4 * length
                )
                sums[i, fold, 1] -= lq.gather(1, y[:, None]).sum(
                    dtype=torch.float64
                ) / (4 * length)
        check(torch.isfinite(sums).all(), "selection")
        return [
            {
                "settings": item[0],
                "folds": folds,
                "kl": kl,
                "nll": nll,
                "loss": kl + 0.05 * nll,
            }
            for item, folds, (kl, nll) in zip(
                items, sums.tolist(), sums.mean(1).tolist()
            )
        ]

    candidates = [p for p in proposals(*stats, w) if hinge or p[0]["gamma"] == 0]
    cv = score(candidates, 48)
    best = min(range(len(cv)), key=lambda j: cv[j]["loss"])
    valid = score([({}, w), candidates[best]], 56) if hinge else None
    return candidates[best][1].cpu(), {"cv": cv, "best": best, "validation": valid}


@torch.no_grad()
def calibrate(teacher, student, labels):
    """Teacher stays on CPU between blocks. Student holds A on entry and S on return."""
    ids = labels.roll(1, 1)
    ids[:, 0] = teacher.config.bos_token_id
    a_tail = tail(student.model, ids)
    a, s, n, audit, s_tail, th = march(teacher, student, ids)
    r, rcv = readout(student, a_tail, th, labels, False)
    sr, scv = readout(student, s_tail, th, labels, True)
    orig = student.model.embedding_norm.weight.cpu().clone()
    arms = {
        "A": a | {NORM: orig},
        "S": s | {NORM: orig},
        "N_scale": n | {NORM: orig},
        "R": a | {NORM: r},
        "S+R": s | {NORM: sr},
    }
    valid = scv["validation"]
    winner = "S" if valid[0]["kl"] <= valid[1]["kl"] else "S+R"
    return arms, {"winner": winner, "ridge": audit, "R": rcv, "SR": scv}


def contrasts(values):
    a, n, s, r, both = (values[k] for k in ("A", "N_scale", "S", "R", "S+R"))
    return {
        "scale": s - a,
        "readout": r - a,
        "null": n - a,
        "total": both - a,
        "readout_after_scale": both - s,
        "scale_with_refit": both - r,
        "interaction": (both - s) - (r - a),
    }
