import math

import torch
from data import check, timed
from loops import D, T
from policy import decide


def examine(m, ids, L):
    deltas = []
    tops = []
    nll = []
    margins = []
    drifts = []
    for i in range(0, 4096, 512):
        hs = m(ids[i : i + 512].reshape(-1, T), 8)
        y = ids[i + 1 : i + 513, None]
        deltas.append(
            torch.diff(torch.stack(hs[:5]), dim=0).double().norm(dim=-1).flatten(1)
        )
        # Offline audit only, after all eight iterations.
        logits = [m.read(h.flatten(0, 1)) for h in hs[1:]]
        tops.append(torch.stack([z.argmax(-1) for z in logits[:4]]))
        nll.append(
            torch.stack([-z.log_softmax(-1).gather(1, y).flatten() for z in logits])
        )
        margins.append(
            torch.stack([-z.topk(2).values.diff(dim=1).flatten() for z in logits[:3]])
        )
        drifts.append(torch.stack([(z - logits[3]).abs().amax(-1) for z in logits[:3]]))
    d, top, loss, gap, drift = [
        torch.cat(v, 1).cpu().double() for v in (deltas, tops, nll, margins, drifts)
    ]
    flip = top[:3] != top[3]
    rho = d[1:] / d[:-1].clamp_min(1e-30)
    bounds = []
    for i in range(3):
        # A posteriori envelope using measured maxima for each future step.
        rem = torch.cumprod(rho[i:].amax(1), dim=0).sum() * d[i]
        upper = math.sqrt(2) * L * rem
        certified = gap[i] > upper
        bounds.append(
            dict(
                mean_hidden=rem.mean().item(),
                mean_gap_bound=upper.mean().item(),
                certified=certified.sum().item(),
                certified_flips=(certified & flip[i]).sum().item(),
                violations=(drift[i] > L * rem).sum().item(),
            )
        )
    return dict(
        delta=d.tolist(),
        flip=flip.tolist(),
        ppl=loss.mean(1).exp().tolist(),
        rho_mean=rho.mean(1).tolist(),
        rho_max=rho.amax(1).tolist(),
        bound=bounds,
        nll=loss[[0, 1, 2, 3, 7]].tolist(),
    )


def decode(s, m, ids, policies):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pos = torch.zeros(1, dtype=torch.long, device="cuda")
        tok = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        grid = torch.arange(T, device="cuda")
        cache = torch.zeros(2, 1, 8, T, 64, device="cuda")
        memory = cache.unbind()
        tmp = torch.zeros(1, 1, D, device="cuda")
        prev = torch.zeros(1, 1, 1, device="cuda")
        done = torch.zeros(1, dtype=torch.bool, device="cuda")

        def begin():
            h, kv = m.start(tok, pos)
            for c, w in zip(memory, kv):
                c.index_copy_(2, pos, w)
            return h

        def passes(h, d, n, gate=False):
            mask = (grid <= pos).view(1, 1, 1, T)
            for j in range(n):
                z = m.update(h, memory, d, mask)
                if gate or (m.arm != "A" and j + 1 < n):
                    d = (z - h).norm(dim=-1, keepdim=True)
                h = z
            return h, d

        def finish(h):
            tok.copy_(m.read(h).argmax(-1))
            pos.add_(1)

        def fixed():
            finish(passes(begin(), None, 4)[0])

        def capture(fn):
            for _ in range(3):
                fn()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn()
            return graph

        baseline = capture(fixed)
        graphs = {}
        for name, rule in policies.items():
            k = rule["k"]

            def early(k=k, rule=rule):
                h, d = passes(begin(), None, k, True)
                tmp.copy_(h)
                prev.copy_(d)
                done.copy_(d.flatten() <= rule["tau"])

            graphs[name] = (
                capture(early),
                capture(lambda: finish(tmp)),
                capture(lambda k=k: finish(passes(tmp, prev, 4 - k)[0])),
            )

        def series(name):
            out = torch.empty((16, 64), device="cuda", dtype=torch.long)
            depths = []

            def generate():
                for j in range(16):
                    prompt = ids[j * T : j * T + 64].view(1, -1)
                    cache.zero_()
                    for c, w in zip(memory, m.start(prompt[:, :-1], grid[:63])[1]):
                        c[:, :, :63].copy_(w)
                    tok.copy_(prompt[:, -1:])
                    pos.fill_(63)
                    for dst in out[j].unbind():
                        depth = 4
                        if name == "fixed":
                            baseline.replay()
                        else:
                            a, b, c = graphs[name]
                            a.replay()
                            if done.item():
                                b.replay()
                                depth = policies[name]["k"]
                            else:
                                c.replay()
                        depths.append(depth)
                        dst.copy_(tok[0, 0])

            row = timed(s, 1024, generate)
            row.update(name=name, ids=out.flatten().tolist(), passes=sum(depths) / 1024)
            return row

        names = ["fixed", *policies]
        runs = [series(name) for j in range(3) for name in names[j:] + names[:j]]
        for r in runs:
            r["match"] = sum(a == b for a, b in zip(r["ids"], runs[0]["ids"]))
            check(
                r["ids"] == next(x["ids"] for x in runs if x["name"] == r["name"]),
                "unstable graph",
            )
    stream.synchronize()
    return runs


def evaluate(s, m, data, stats):
    w = m.read.weight.detach().cpu().double()
    L = torch.linalg.eigvalsh(w.T @ w)[-1].sqrt().item() * (
        math.sqrt(D) if m.arm == "C" else 1
    )
    stats["spectral"] = L
    cal = stats["validation"] = examine(m, data["validation"], L)
    gates = stats["gates"] = {
        name: decide(cal, n) for name, n in (("strict", 0), ("budget", 20))
    }
    test = stats["test"] = examine(m, data["test"], L)
    for rule in gates.values():
        k = rule["best"]["k"]
        take = [v <= rule["best"]["tau"] for v in test["delta"][k - 1]]
        rule.update(
            test_flips=sum(t and f for t, f in zip(take, test["flip"][k - 1])),
            test_passes=4 - (4 - k) * sum(take) / 4096,
        )
    s.tokens += 8192
    print(test["ppl"], gates, flush=True)
    stats["decode"] = decode(
        s, m, data["test"], {n: g["best"] for n, g in gates.items()}
    )
