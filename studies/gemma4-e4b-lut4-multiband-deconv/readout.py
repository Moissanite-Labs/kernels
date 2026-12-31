"""Calibrate the final RMSNorm using the actual rounded, soft-capped head."""

from engine import *
import itertools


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
            yield dict(gamma=gamma, step=step, penalty=penalty), new


def run(data, arm):
    a = changes(arm + "_activations")
    core = packed()
    norm = core.model.norm.cuda()
    head = core.lm_head
    push(head)
    w0 = norm.weight
    teacher_head = teacher().lm_head.cuda()
    z = a["tail"].cuda()
    x = norm._norm(z.float()).flatten(0, 1)
    check(
        torch.equal((x * w0.float()).bfloat16(), norm(z).flatten(0, 1)), "norm rounding"
    )
    th = a["teacher"].cuda().flatten(0, 1)
    labels = torch.tensor(data["cal"], device="cuda").flatten()

    def batches(start, end):
        for i in range(256 * start, 256 * end, 64):
            sl = slice(i, i + 64)
            t = capped(teacher_head, th[sl]).float()
            yield (i - 256 * start) // 1024, x[sl], labels[sl], t, t.log_softmax(1)

    stats = torch.zeros(4, x.size(1), device="cuda", dtype=torch.float64)
    dense = torch.empty_like(teacher_head.weight)
    for j in range(0, len(dense), 4096):
        dense[j : j + 4096] = head.rows(j, j + 4096, BF)
    for _, u, y, t, lp in batches(0, 48):
        v = (u * w0.float()).bfloat16()
        raw = head(v)
        logits = (torch.tanh(raw / 30) * 30).float()
        deriv = 1 - (logits / 30).square()
        q = logits.softmax(1)
        r = 1.05 * q - lp.exp()
        r.scatter_add_(
            1, y[:, None], torch.full_like(y[:, None], -0.05, dtype=torch.float)
        )
        r.mul_(deriv)
        tv, idx = t.topk(2, dim=1)
        d = logits.gather(1, idx)
        active = (d[:, 0] - d[:, 1] < (tv[:, 0] - tv[:, 1]).clamp(max=1)).float()
        dv = deriv.gather(1, idx)
        hinge = (
            dense[idx[:, 1]].float() * dv[:, 1:] - dense[idx[:, 0]].float() * dv[:, :1]
        ) * active[:, None]
        scale = raw.float() * deriv
        mu = q * deriv
        center = mu * (scale - (q * scale).sum(1, keepdim=True))
        g, h, b, m = [torch.zeros_like(u) for _ in range(4)]
        for j, weight in enumerate(dense.split(8192)):
            sl = slice(8192 * j, 8192 * (j + 1))
            wt = weight.float()
            g.addmm_(r[:, sl], wt)
            b.addmm_(mu[:, sl], wt)
            h.addmm_(mu[:, sl] * deriv[:, sl], wt.square())
            m.addmm_(center[:, sl], wt)
        v = v.float()
        stats += torch.stack(
            [g * v, 1.05 * (h - b.square()) * v.square(), 1.05 * m * v, hinge * v]
        ).sum(1, dtype=torch.float64) / (48 * 256)
    del dense
    candidates = list(proposals(*stats, w0))

    def score(items, start):
        sums = torch.zeros(len(items), 2, 2, dtype=torch.float64, device="cuda")
        for fold, u, y, _, lp in batches(start, start + 8):
            p = lp.exp()
            for j, (_, w) in enumerate(items):
                lq = capped(head, (u * w.float()).bfloat16()).float().log_softmax(1)
                sums[j, fold, 0] += (p * (lp - lq)).sum(dtype=torch.float64) / 1024
                sums[j, fold, 1] -= (
                    lq.gather(1, y[:, None]).sum(dtype=torch.float64) / 1024
                )
        return [
            dict(folds=folds, kl=kl, nll=nll, loss=kl + 0.05 * nll)
            for folds, (kl, nll) in zip(sums.tolist(), sums.mean(1).tolist())
        ]

    cv = score(candidates, 48)
    for r, (settings, _) in zip(cv, candidates):
        r.update(settings)
    selected = [
        min(domain, key=lambda i: cv[i]["loss"]) for domain in (range(9), range(9, 27))
    ]
    valid = score([candidates[i] for i in selected], 56)
    arms = {}
    for label, idx, metrics in zip(
        [arm, "B3" if arm == "B1" else "B2+B3"], selected, valid
    ):
        path = TMP / (label + "_norm.safetensors")
        save_file({NORM: candidates[idx][1].cpu()}, str(path))
        arms[label] = dict(
            index=idx, chosen=cv[idx], validation=metrics, sha256=sha(path)
        )
    print(arms)
    return dict(candidates=cv, arms=arms)
