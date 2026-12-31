import torch

from lut4 import check

ALPHA = (0.05, 1.0, None)


def grid(g):
    etas = (1.0, 8.0, 64.0) if g >= 160 else (0.25, 2.0, 16.0)
    return [(None, None), (0.05, None), (1.0, None)] + [
        (a, b) for b in etas for a in ALPHA
    ]


def solve(gram, cross):
    # Each finite eta needs one factorization and a rank-one correction.
    g = cross.size(1)
    tau = gram.sum((1, 2)).clamp_min(1.0e-20)[:, None]
    cols = [torch.zeros_like(cross)]
    for a in ALPHA[:2]:
        cols.append((cross.sum(1, keepdim=True) / ((1 + a) * tau)).expand_as(cross))
    rhs = torch.stack([cross, (tau / g).expand_as(cross)], -1)
    for _, eta in grid(g)[3::3]:
        mat = gram.clone()
        mat.diagonal(dim1=1, dim2=2).add_(tau * (eta / g))
        L, info = torch.linalg.cholesky_ex(mat)
        check(not info.any().item(), "Cholesky")
        y = torch.linalg.solve_triangular(L, rhs, upper=False)
        v, u = torch.linalg.solve_triangular(L.mT, y, upper=True).unbind(-1)
        vm, um = v.mean(1, True), u.mean(1, True)
        for a in ALPHA:
            t = vm / um if a is None else (a - eta) * vm / (1 + (a - eta) * um)
            cols.append(v - u * t)
    return torch.stack(cols, -1)


def stats(x, w, y, token=None):
    c, g = w.shape[0], w.shape[1] // 64
    u = x.reshape(-1, g, 64).transpose(0, 1).float()
    v = w.reshape(c, g, 64).transpose(0, 1).float()
    z = torch.bmm(v, u.mT).flatten(1).T.contiguous().view(c, -1, g)
    e = y.flatten(0, 1).T.float() - z.sum(-1)
    if token is not None:
        root = token.reshape(1, -1).sqrt()
        z.mul_(root[..., None])
        e.mul_(root)
    return (
        z.mT @ z,
        (z.mT @ e.unsqueeze(-1)).squeeze(-1),
        e.square().sum(dtype=torch.float64),
    )


def folds(t):
    n = t.shape[0]
    m = t.new_ones(n + 1, n)
    m.diagonal().zero_()
    return (m @ t.flatten(1)).view(-1, *t.shape[2:])


def fit(mod, x, target, token=None, row=None):
    rows, g = mod.scales.shape
    # Bound the largest grouped partial-dot tile and the batched system.
    tile = min(512, 32768 // g, max(8, 4194304 // (g * g)))
    choices = []
    scores = []
    baseline = []
    for start in range(0, rows, tile):
        w = mod.rows(start, start + tile, x.dtype)
        c = len(w)
        gg, r, e = map(
            torch.stack,
            zip(
                *(
                    stats(
                        x[f : f + 12],
                        w,
                        target[f : f + 12, :, start : start + c].to(x.device),
                        None if token is None else token[f : f + 12],
                    )
                    for f in range(0, 48, 12)
                )
            ),
        )
        d = solve(folds(gg), folds(r))
        held = d[:-c].clamp(-0.25, 0.25)
        cost = (
            held * (gg.flatten(0, 1) @ held - 2 * r.flatten(0, 1).unsqueeze(-1))
        ).sum(1)
        cost = cost.reshape(4, c, -1)
        if row is not None:
            cost = cost * row[None, start : start + c, None]
        scores.append(cost.sum(1, dtype=torch.float64))
        baseline.append(e)
        choices.append(d[-c:].clone())
        del d, held, gg, r
    return torch.cat(choices), torch.stack(scores).sum(0), torch.stack(baseline).sum(0)
