"""Leave one balanced block out for the readout. The upstream cascade stays fixed."""

import torch
from data import check
from scoring import head_weight

WEIGHT = 0.05
PENALTIES = (0.002, 0.02, 0.2)
STEPS = (0.5, 1.0, 1.5)


def proposals(stats):
    # One Newton step in the scalar direction. Diagonal proposals use
    # Fisher curvature and the mixed derivative with respect to the scalar.
    g, h, m = stats[:3]
    ds = -g.sum() / m.sum().clamp_min(1e-12)
    scalars = [(step * ds).clamp(-0.1, 0.1) for step in STEPS]
    rows = [torch.ones_like(g)]
    for s in scalars:
        rows.append(torch.ones_like(g) * (1 + s))
    for s in scalars:
        for reg in PENALTIES:
            delta = -(g + s * m) / (h.clamp_min(0) + reg)
            rows.append(1 + s + (delta - delta.mean()).clamp(-0.08, 0.08))
    return torch.stack(rows)


def folds(stats):
    return torch.stack(
        [proposals(torch.cat([stats[:j], stats[j + 1 :]]).mean(0)) for j in range(8)]
    )


def fit_norm(model, src, tail, tcal, y, report):
    norm = model.model.norm_f
    w0 = norm.weight.detach()
    x = tail.cuda().float()
    x = (
        (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps))
        .bfloat16()
        .flatten(0, 1)
        .cuda()
    )
    check(torch.equal(x * w0, norm(tail.cuda()).flatten(0, 1)), "RMS rounding")
    w = head_weight(model)
    teacher = src.base["lm_head.weight"].cuda()
    y = y.flatten().cuda()
    tcal = tcal.flatten(0, 1).cuda()

    def batches(size=128):
        for j in range(0, len(x), size):
            sl = slice(j, j + size)
            p = (tcal[sl] @ teacher.T).float().log_softmax(1)
            yield j // 2048, x[sl], y[sl], p

    stats = torch.zeros(8, 3, x.shape[-1], device=x.device, dtype=torch.double)
    for f, u, t, lp in batches():
        v = u * w0
        z = (v @ w.T).float()
        q = z.softmax(1)
        r = (1 + WEIGHT) * q - lp.exp()
        r.scatter_add_(
            1, t[:, None], torch.full_like(t[:, None], -WEIGHT, dtype=torch.float32)
        )
        # Accumulate vocabulary tiles in float32.
        g, h, m, mu = [torch.zeros_like(v, dtype=torch.float32) for _ in range(4)]
        centered = q * (z - (q * z).sum(1, keepdim=True))
        for j, b in enumerate(w.split(8192)):
            sl = slice(j * 8192, (j + 1) * 8192)
            b = b.float()
            g.addmm_(r[:, sl], b)
            h.addmm_(q[:, sl], b.square())
            mu.addmm_(q[:, sl], b)
            m.addmm_(centered[:, sl], b)
        stats[f] += (
            torch.stack(
                [
                    g * v,
                    (1 + WEIGHT) * (h - mu.square()) * v.float().square(),
                    (1 + WEIGHT) * m * v,
                ]
            ).sum(1, dtype=torch.double)
            / 2048
        )
    gains = folds(stats).float()
    values = (w0 * gains).bfloat16()
    cv = torch.zeros(8, values.shape[1], 2, device=x.device, dtype=torch.double)
    for f, u, t, lp in batches():
        p = lp.exp()
        for j, v in enumerate(values[f]):
            lq = ((u * v) @ w.T).float().log_softmax(1)
            cv[f, j, 0] += (p * (lp - lq)).sum(dtype=torch.double) / 2048
            cv[f, j, 1] -= lq.gather(1, t[:, None]).sum(dtype=torch.double) / 2048
    score = cv.mean(0)
    loss = score[:, 0] + WEIGHT * score[:, 1]
    scalar = 1 + int(loss[1:4].argmin())
    diag = 4 + int(loss[4:].argmin())
    winner = min([0, scalar, diag], key=lambda j: float(loss[j]))
    final = proposals(stats.mean(0)).float()
    params = (w0 * final).bfloat16()
    check(torch.isfinite(params).all(), "finite norm")
    report["readout"] = dict(
        weight=WEIGHT,
        steps=STEPS,
        penalties=PENALTIES,
        cv=cv.tolist(),
        loss=loss.tolist(),
        scalar=scalar,
        diagonal=diag,
        winner=winner,
        scale=final[scalar, 0].item(),
        diag_scale=final[1 + (diag - 4) // 3, 0].item(),
        changed=[int((p != w0).sum()) for p in params],
    )
    print("readout CV", report["readout"]["loss"], flush=True)
    return {"T": params[scalar].cpu(), "3": params[diag].cpu()}, (
        "T" if winner == scalar else "3" if winner == diag else None
    )
