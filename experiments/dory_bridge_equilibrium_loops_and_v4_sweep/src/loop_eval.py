import math

import numpy as np
import torch

from data import check, digest, save, timed
from gates import analyse, choose, features, measure, summary, unpack
from loops import D, Q, T


def bound(delta, k, lipschitz):
    # Conservative padding for the observed FP32 arithmetic. The theorem
    # applies in real arithmetic. Also audit each bound against actual drift.
    return 2 * lipschitz * (delta * sum(Q**i for i in range(1, 5 - k)) + 0.001)


def examine(m, ids, L):
    rows = []
    total = torch.zeros(8, device="cuda", dtype=torch.double)
    for start in range(0, 4096, 512):
        inputs = ids[start : start + 512].reshape(-1, T)
        y = ids[start + 1 : start + 513]
        hs = m(inputs, 8)
        if start == 0:
            delta = torch.diff(torch.stack(hs), dim=0).norm(dim=-1).flatten(1)
            norms = torch.stack(hs).norm(dim=-1).mean((1, 2)).tolist()
            ref = m.read(hs[4].flatten(0, 1))
            p = ref.log_softmax(-1)
        for k, h in enumerate(hs[1:]):
            z = m.read(h.flatten(0, 1))
            lp = z.log_softmax(-1)
            nll = -lp.gather(1, y[:, None]).flatten()
            total[k] += nll.double().sum()
            if start == 0:
                pair = z.topk(2).values
                rows.append(
                    dict(
                        top=z.argmax(-1).cpu().numpy(),
                        margin=(pair[:, 0] - pair[:, 1]).cpu().numpy(),
                        nll=nll.cpu().numpy(),
                        kl=(p.exp() * (p - lp)).sum(-1).cpu().numpy(),
                        drift=(2 * (ref - z).abs().amax(-1)).cpu().numpy(),
                    )
                )
    delta = delta.cpu().numpy().astype(float)
    f = features(rows[:4], delta[:4])
    f["cert"] = np.full((4, 512), -1.0)
    if m.arm != "A":
        for i in range(3):
            upper = bound(delta[i], i + 1, L)
            check(np.all(f["drift"][i] <= upper), "envelope violation")
            f["cert"][i] = f["margin"][i] - upper
    certified = measure(f, choose(f["cert"], 0))
    check(certified["flips"] == 0, "certificate")
    return f, dict(
        ppl=(total / 4096).exp().tolist(),
        targets=4096,
        state_norms=norms,
        rho=(delta[1:] / np.maximum(delta[:-1], 1.0e-12)).mean(1).tolist(),
        exits=summary(f),
        certified=certified,
    )


def decode(s, m, ids, L, exit_depth=2):
    # Each prompt has an independent causal key/value cache. The first graph
    # evaluates the prefix. A second graph only runs for undecided tokens.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pos = torch.zeros(1, dtype=torch.long, device="cuda")
        tok = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        grid = torch.arange(T, device="cuda")
        cache = torch.zeros(2, 1, 6, T, 64, device="cuda")
        memory = cache.unbind()
        done = torch.empty(1, dtype=torch.bool, device="cuda")
        tmp = torch.empty((1, 1, D), device="cuda")

        def begin():
            h, kv = m.start(tok, pos)
            for c, w in zip(memory, kv):
                c.index_copy_(2, pos, w)
            return h, (grid <= pos).view(1, 1, 1, T)

        def finish(h):
            tok.copy_(m.read(h).argmax(-1))
            pos.add_(1)

        def pair(h, mask, prev):
            x = m.update(h, memory, prev, mask)
            y = m.update(x, memory, (x - h).norm(dim=-1, keepdim=True), mask)
            return y, (y - x).norm(dim=-1, keepdim=True)

        def fixed():
            h, mask = begin()
            h, d = pair(h, mask, None)
            finish(pair(h, mask, d)[0])

        last = torch.empty((1, 1, 1), device="cuda")

        def early():
            h, mask = begin()
            z, d = pair(h, mask, None)
            if exit_depth == 3:
                v = m.update(z, memory, d, mask)
                d = (v - z).norm(dim=-1, keepdim=True)
                z = v
            tmp.copy_(z)
            last.copy_(d)
            values, indices = m.read(z).topk(2)
            done.copy_(
                (
                    (values[..., 0] - values[..., 1])
                    > bound(d.flatten(), exit_depth, L)
                ).flatten()
            )
            tok.copy_(indices[..., 0])
            pos.add_(1)

        def late():
            mask = (grid < pos).view(1, 1, 1, T)
            finish_h = (
                pair(tmp, mask, last)[0]
                if exit_depth == 2
                else m.update(tmp, memory, last, mask)
            )
            tok.copy_(m.read(finish_h).argmax(-1))

        graphs = []
        for fn in (fixed, early, late):
            for _ in range(4):
                fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn()
            graphs.append(g)

        def series(adapt):
            out = torch.empty((16, 64), device="cuda", dtype=torch.long)
            exits = []

            def generate():
                for j in range(16):
                    prompt = ids[j * T : j * T + 64].view(1, -1)
                    cache.zero_()
                    for c, w in zip(memory, m.start(prompt[:, :-1], grid[:63])[1]):
                        c[:, :, :63].copy_(w)
                    tok.copy_(prompt[:, -1:])
                    pos.fill_(63)
                    skipped = 0
                    for dst in out[j].unbind():
                        if adapt:
                            graphs[1].replay()
                            if done.item():
                                skipped += 1
                            else:
                                graphs[2].replay()
                        else:
                            graphs[0].replay()
                        dst.copy_(tok[0, 0])
                    exits.append(skipped)

            result = timed(s, out.numel(), generate)
            result.update(
                adaptive=adapt,
                skipped=sum(exits),
                sha=digest(out.cpu().numpy().tobytes()),
            )
            return result

        runs = [series(flag) for flag in (False, True, True, False, False, True)]
        check(len({r["sha"] for r in runs}) == 1, "greedy drift")
    stream.synchronize()
    return runs


def evaluate(s, m, data, stats):
    L = m.read.weight.double().norm(dim=1).max().item()
    if m.arm == "C":
        L *= math.sqrt(D)
    stats["max_row_norm"] = L
    cal, stats["validation"] = examine(m, data["validation"], L)
    test, stats["test"] = examine(m, data["test"], L)
    s.tokens += 8192
    stats["gates"] = analyse(cal, test)
    save(f"positions-{m.arm}.json", dict(validation=unpack(cal), test=unpack(test)))
    print(stats["test"])
    save(f"loops-{m.arm}.json", stats)
    if m.arm != "A":
        stats["decode"] = decode(s, m, data["test"], L)
    if m.arm == "C":
        stats["decode_three"] = decode(s, m, data["test"], L, 3)
