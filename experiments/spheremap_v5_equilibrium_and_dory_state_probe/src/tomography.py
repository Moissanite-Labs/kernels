"""One-dimensional convex calibration and aligned next-token diagnostics."""

import math

import torch
from data import check


def calibrate(head, h, y):
    labels = y.flatten().cuda()
    blocks = [head(x.cuda()).float() for x in h.reshape(512, -1).split(32)]
    # Solve d(NLL)/d(beta)=0 for inverse temperature beta.
    lo, hi = 0.0, 8.0
    trace = []
    beta = 1.0
    for _ in range(24):
        sums = []
        for z, label in zip(blocks, labels.split(32)):
            target = z.gather(1, label[:, None])
            lp = (beta * z).log_softmax(-1)
            p = lp.exp()
            mean = (p * z).sum(1, keepdim=True)
            sums.append(
                torch.stack(
                    [
                        (mean - target).double().mean(),
                        ((z - mean).square() * p).sum(1).double().mean(),
                        -lp.gather(1, label[:, None]).double().mean(),
                    ]
                )
            )
        g, curvature, nll = torch.stack(sums).mean(0).tolist()
        trace.append([beta, nll, g, curvature])
        if abs(g) < 2e-6:
            break
        if g > 0:
            hi = beta
        else:
            lo = beta
        update = beta - g / curvature
        beta = update if lo < update < hi else (lo + hi) * 0.5
    check(abs(g) < 1e-5, "temperature optimum")
    return dict(temperature=1 / trace[-1][0], validation_nll=trace[0][1], fit=trace)


def measure(head, h, ref, y, cal):
    names = "nll kl top1 top5 std entropy calibrated_nll matched_nll teacher_std_ratio residual".split()
    chunks = []
    beta = 1 / cal["temperature"]
    for x, r, t in zip(
        h.reshape(y.numel(), -1).split(32),
        ref.reshape(y.numel(), -1).split(32),
        y.flatten().split(32),
    ):
        target = t[:, None].cuda()
        a = head(r.cuda()).float()
        z = head(x.cuda()).float()
        p = a.log_softmax(-1)
        q = z.log_softmax(-1)
        u = a.topk(5).indices
        v = z.topk(5).indices
        sigma = z.std(-1, correction=0)
        ratio = a.std(-1, correction=0) / sigma

        def loss(lp, target=target):
            return -lp.gather(1, target).flatten()

        chunks.append(
            torch.stack(
                [
                    x.double().sum()
                    for x in (
                        loss(q),
                        (p.exp() * (p - q)).sum(-1),
                        100
                        * (
                            (u[:, 0] == v[:, 0])
                            if y.numel() == 4096
                            else (a.argmax(-1) == z.argmax(-1))
                        ),
                        20 * (u[:, :, None] == v[:, None, :]).sum((1, 2)),
                        sigma,
                        -(q.exp() * q).sum(-1),
                        loss((z * beta).log_softmax(-1)),
                        loss((z * ratio[:, None]).log_softmax(-1)),
                        ratio,
                        (p.exp() * (z - a)).sum(-1) + loss(z - a),
                    )
                ]
            )
        )
        del a, z, p, q
    sums = torch.stack(chunks).cpu()
    metrics = dict(zip(names, (sums.sum(0) / y.numel()).tolist()))
    for key in ["", "calibrated_", "matched_"]:
        metrics[key + "ppl"] = math.exp(metrics[key + "nll"])
    return dict(
        **cal,
        **metrics,
        columns=names,
        windows=sums.reshape(-1, 16, len(names)).sum(1).tolist(),
        tokens=y.numel(),
    )


def scales(rms, alpha):
    return rms.float().clamp_min(1e-6).pow(alpha)


def sensitivity(w, decoded, rms):
    # Diagonal approximation to validation projection error. No test inputs.
    err = (w.float() - decoded.float()).square().sum(0)
    power = rms.float().square()
    top = power.topk(math.ceil(len(power) * 0.01)).indices
    weighted = power * err
    return torch.stack(
        [
            err.sum(),
            err[top].sum(),
            weighted.sum(),
            weighted[top].sum(),
            power.sum(),
            power[top].sum(),
        ]
    )
