"""Window-level ridge selection. The final row in each batch uses all windows."""

import torch

ALPHAS = (0.05, 1.0, None)
ETAS = (0.25, 2.0, 16.0)
GRID = [(None, None), (0.05, None), (1.0, None)] + [
    (a, b) for b in ETAS for a in ALPHAS
]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def fold(scale, gain):
    check(scale.shape == gain.shape and scale.dtype == torch.float16, "axes/storage")
    check(torch.isfinite(gain).all().item(), "nonfinite gain")
    value = (scale.float() * gain.float().clamp(0.75, 1.25)).half()
    check(torch.isfinite(value).all().item(), "invalid FP16 scale")
    tiny = torch.finfo(torch.float16).tiny
    return torch.where((scale.abs() < tiny) | (value.abs() < tiny), scale, value)


def shuffled(delta, rng):
    x = delta.flatten()
    y = x[torch.randperm(x.numel(), generator=rng).to(x.device)]
    check(torch.equal(x.sort().values, y.sort().values), "multiset")
    return y.view_as(delta)


def groups(x, w):
    """[window, position, feature] -> [window, row, position, group]."""
    n, t, k = x.shape
    g = k // 64
    a = x.reshape(n * t, g, 64).transpose(0, 1).float()
    b = w.reshape(-1, g, 64).permute(1, 2, 0).float()
    return torch.bmm(a, b).view(g, n, t, -1).permute(1, 3, 2, 0).contiguous()


def exclusions(stat):
    # Independent sums avoid subtracting a large held-out observation from the total.
    n, r = stat.shape[:2]
    check(n == 8, "eight windows")
    mask = torch.ones(n + 1, n, device=stat.device, dtype=stat.dtype)
    mask.diagonal().zero_()
    return (mask @ stat.view(n, -1)).view(-1, *stat.shape[2:])


def solve(gram, cross, etas=ETAS):
    """Return [9*rows, G, candidates]. One Cholesky per finite eta."""
    g = gram.size(-1)
    tau = gram.sum((1, 2)).clamp_min(1.0e-20).view(-1, 1)
    scalar = cross.sum(1, keepdim=True) / tau
    candidates = [torch.zeros_like(cross)] + [
        (scalar / (1 + a)).expand_as(cross) for a in ALPHAS[:-1]
    ]
    rhs = torch.stack([cross, (tau / g).expand_as(cross)], -1)
    for eta in etas:
        m = gram.clone()
        m.diagonal(dim1=-2, dim2=-1).add_(tau * (eta / g))
        L, info = torch.linalg.cholesky_ex(m)
        check(not info.any().item(), "nonpositive system")
        z = torch.linalg.solve_triangular(L, rhs, upper=False)
        v, h = torch.linalg.solve_triangular(L.mT, z, upper=True).unbind(-1)
        vh = v.mean(1, keepdim=True)
        hh = h.mean(1, keepdim=True)
        for a in ALPHAS:
            factor = vh / hh if a is None else vh * (a - eta) / (1 + hh * (a - eta))
            candidates.append(v - h * factor)
        del L, m
    return torch.stack(candidates, -1)


def cv_chunk(z, target):
    n, c, t, g = z.shape
    # The linear model uses the sum of the decoded group contributions.
    e = target.transpose(1, 2).float() - z.sum(-1)
    z = z.view(-1, t, g)
    gram = z.mT @ z
    cross = (z.mT @ e.reshape(-1, t, 1)).squeeze(-1)
    d = solve(exclusions(gram.view(n, c, g, g)), exclusions(cross.view(n, c, g)))
    held = d[:-c].clamp(-0.25, 0.25)
    losses = (held * (gram @ held - 2 * cross.unsqueeze(-1))).sum(1)
    return (
        losses.view(n, c, -1).sum(1, dtype=torch.float64),
        d[-c:].clone(),
        e.square().sum(dtype=torch.float64),
    )


def multiband(mod, x, target, gate):
    q, s, d, lut = mod.parts
    c, g = s.shape
    chunk = 64 if g == 192 else 256
    costs = []
    choices = []
    errors = []
    for i in range(0, c, chunk):
        sl = slice(i, i + chunk)
        w = mod.expand(q[sl], s[sl], d, lut, x.dtype)
        z = groups(x, w)
        if gate is not None:
            z.mul_(gate[:, sl].T[None, :, :, None].repeat_interleave(256, dim=2))
        loss, delta, error = cv_chunk(z, target[:, :, sl])
        del z
        costs.append(loss)
        choices.append(delta)
        errors.append(error)
    scores = torch.stack(costs).sum(0)
    energy = torch.stack(errors).sum()
    idx = int(scores.sum(0).argmin())
    change = torch.cat(choices)[:, :, idx].contiguous()
    check(torch.isfinite(scores).all() and torch.isfinite(change).all(), "ridge output")
    return (1 + change).clamp(0.75, 1.25), dict(
        pair=GRID[idx],
        index=idx,
        base_sse=energy.item(),
        cv_sse=(scores.sum(0) + energy).tolist(),
        cv_delta_by_window=scores[:, idx].tolist(),
        clip_fraction=(change.abs() > 0.25).float().mean().item(),
    )


DOWN_ETAS = (1.0, 8.0, 64.0)


def block_stats(x, w, gate, y):
    # One macro-fold contains eight complete windows, each with all visits.
    c, g = len(w), x.shape[-1] // 64
    # Equivalent to groups with the GEMM transposed. A single contiguous
    # 2D transpose avoids a scattered three-axis copy for long blocks.
    a = x.reshape(-1, g, 64).transpose(0, 1).float()
    b = w.reshape(c, g, 64).transpose(0, 1).float()
    z = torch.bmm(b, a.mT).flatten(1).T.contiguous().view(c, -1, g)
    del a, b
    if gate is not None:
        z.view(c, 8, -1, 256, g).mul_(gate.T[:, None, :, None, None])
    e = y.flatten(0, 1).T.float() - z.sum(-1)
    return (
        z.mT @ z,
        (z.mT @ e.unsqueeze(2)).squeeze(2),
        e.square().sum(dtype=torch.double),
    )


def _diverse(mod, x, target, gate, regularized, divisor):
    q, s, d, lut = mod.parts
    c, g = s.shape
    etas = DOWN_ETAS if regularized and g == 192 else ETAS
    grid = GRID[:3] + [(a, b) for b in etas for a in ALPHAS]
    check(len(x) == 64 and x.shape[:2] == target.shape[:2], "macro design")
    chunk = (64 if g == 192 else 256) * (1 if x.size(1) > 256 else 2) // divisor
    scores, choices, energy = [], [], []
    for i in range(0, c, chunk):
        sl = slice(i, i + chunk)
        w = mod.expand(q[sl], s[sl], d, lut, x.dtype)
        gate_i = None if gate is None else gate[:, sl]
        stats = [
            block_stats(x[j : j + 8], w, gate_i, target[j : j + 8, :, sl])
            for j in range(0, 64, 8)
        ]
        gram, cross, err = map(torch.stack, zip(*stats))
        del stats
        coef = solve(exclusions(gram), exclusions(cross), etas)
        held = coef[: -len(w)].clamp(-0.25, 0.25)
        loss = (
            held * (gram.flatten(0, 1) @ held - 2 * cross.flatten(0, 1).unsqueeze(2))
        ).sum(1)
        scores.append(loss.view(8, len(w), -1).sum(1, dtype=torch.double))
        choices.append(coef[-len(w) :].clone())
        energy.append(err)
        del coef, held, gram, cross
    score = torch.stack(scores).sum(0)
    err = torch.stack(energy).sum(0)
    idx = int(score.sum(0).argmin())
    change = torch.cat([v[:, :, idx] for v in choices])
    check(
        torch.isfinite(score).all() and torch.isfinite(change).all(),
        "nonfinite solution",
    )
    return (1 + change).clamp(0.75, 1.25), dict(
        index=idx,
        pair=grid[idx],
        etas=etas,
        cv_sse=(score.sum(0) + err.sum()).tolist(),
        base_sse=err.sum().item(),
        cv_delta_by_fold=score[:, idx].tolist(),
        base_by_fold=err.tolist(),
        clip_fraction=(change.abs() > 0.25).float().mean().item(),
    )


def diverse(mod, x, target, gate, regularized):
    for divisor in (1, 2, 4, 8):
        try:
            return _diverse(mod, x, target, gate, regularized, divisor)
        except torch.cuda.OutOfMemoryError:
            if divisor == 8:
                raise
        torch.cuda.empty_cache()
        print("retrying with smaller row batch", divisor * 2, flush=True)
