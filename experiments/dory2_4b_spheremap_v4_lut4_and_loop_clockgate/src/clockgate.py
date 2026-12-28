"""Teacher-forced exit traces. The four-loop budget conditioning stays fixed."""

import hashlib
import numpy as np
import torch

from common import check, load, save
from evaluate import batches, windows


def collect(m, split):
    ids, meta = windows(split, 512)
    inputs, y = next(batches(ids))
    net = m.model
    seam = net.loop_seam
    states = []
    exit_fn = seam.exit

    def capture(state, *args):
        if not states:
            states.append(state)
        v = exit_fn(state, *args)
        states.append(v)
        return v

    seam.exit = capture
    try:
        final = net(input_ids=inputs, num_loops=4)[0]
    finally:
        del seam.exit
    check(len(states) == 5, "seams")
    cond = net.loop_conditions(4)[4]
    outputs = []
    for k, h in enumerate(states[1:]):
        for layer in net.layers[38:]:
            h = layer(h, cond=cond, slot=layer.layer_idx)
        h = net.norm_f(h)
        if k == 3:
            check(torch.equal(h, final), "output replay")
        outputs.append(h[0])
    delta = torch.diff(torch.stack(states).float(), dim=0).norm(dim=-1)[:, 0]
    ratios = delta[1:] / delta[:-1].clamp_min(1e-12)
    rows = []
    hashes = [hashlib.sha256() for _ in range(4)]
    meta["seam_bf16_sha256"] = [
        hashlib.sha256(v.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()
        for v in states
    ]
    for start in range(0, 512, 64):
        z = torch.stack([m.lm_head(h[start : start + 64]) for h in outputs]).float()
        for i, item in enumerate(z):
            hashes[i].update(item.bfloat16().view(torch.int16).cpu().numpy().tobytes())
        logp = z.log_softmax(-1)
        p = logp.exp()
        top = z.argmax(-1)
        pair = z.topk(2, dim=-1).values
        margin = pair[..., 0] - pair[..., 1]
        entropy = -(p * logp).sum(-1)
        kl = (p[-1:] * (logp[-1:] - logp)).sum(-1, dtype=torch.float64)
        bound = 2 * (z - z[-1:]).abs().amax(-1)
        rows.append(torch.stack([top, margin, entropy, kl, bound]).cpu())
        del z, logp, p
    top, margin, entropy, kl, bound = torch.cat(rows, dim=2).numpy()
    flips = top != top[-1]
    meta["exit_bf16_sha256"] = [h.hexdigest() for h in hashes]
    residual = delta.cpu().numpy().astype(float)
    rho = ratios.cpu().numpy().astype(float)
    # History-only estimate of remaining movement. No future deltas or exit
    # logits enter an individual decision, even when the series expands.
    r = np.vstack([np.ones(512), rho])
    travel = residual * np.stack(
        [sum((r[k] ** i for i in range(1, 4 - k)), start=np.zeros(512)) for k in range(4)]
    )
    features = dict(
        delta=residual,
        rho=rho,
        argmax=top.astype(int),
        margin=margin,
        entropy=entropy,
        kl=kl,
        bound=bound,
        travel=travel,
        flips=flips,
    )
    save(split + "-positions.json", dict(**meta, **{k: v.tolist() for k, v in features.items()}))
    return features, dict(
        **meta,
        mean_delta=residual.mean(1).tolist(),
        mean_rho=rho.mean(1).tolist(),
        median_rho=np.median(rho, 1).tolist(),
        stable=(~flips).sum(1).tolist(),
        mean_kl=kl.mean(1).tolist(),
        mean_margin=margin.mean(1).tolist(),
        mean_bound=bound.mean(1).tolist(),
    )


def choose(score, threshold):
    eligible = score[:3] > np.asarray(threshold).reshape(-1, 1)
    return np.argmax(np.vstack([eligible, np.ones(512, dtype=bool)]), axis=0)


def measure(feat, exit_at):
    loc = (exit_at, np.arange(512))
    n = int(feat["flips"][loc].sum())
    return dict(
        flips=n,
        flip_pct=100 * n / 512,
        kl=float(feat["kl"][loc].mean()),
        avg_loops=float(exit_at.mean() + 1),
        saved_pct=float((3 - exit_at.mean()) * 25),
        exit_counts=np.bincount(exit_at, minlength=4).tolist(),
    )


def calibrate(score, feat, budget):
    thresholds = np.unique(score[:3])
    # Search all strict cutoffs including the reject-all endpoint. Once the
    # calibration flip cap is enforced, maximise saved recurrent steps.
    candidates = np.r_[np.nextafter(thresholds[0], -np.inf), thresholds]
    best = (-1, -513)
    for t in candidates:
        exit_at = choose(score, t)
        flips = int(feat["flips"][exit_at, np.arange(512)].sum())
        rank = (int((3 - exit_at).sum()), -flips)
        if flips <= budget and rank > best:
            best = rank
            threshold = t
    return float(threshold)


def analyse(cal, test):
    # A strict margin > 2*||z_k-z_4||_inf suffices with an exact bound.
    # The past-only envelope below is empirical and can fail out of sample.
    mult = (cal["bound"][:3] / np.maximum(cal["travel"][:3], 1e-12)).max(1)

    def scores(f):
        return dict(
            clock=f["margin"][:3] / np.maximum(f["travel"][:3], 1e-12),
            margin=f["margin"][:3],
            entropy=-f["entropy"][:3],
            residual=-f["delta"][:3],
        )

    a, b = scores(cal), scores(test)
    gates = {}

    def add(name, key, t):
        gates[name] = dict(
            threshold=t,
            calibration=measure(cal, choose(a[key], t)),
            held_out=measure(test, choose(b[key], t)),
        )

    add("strict", "clock", mult.tolist())
    check(gates["strict"]["calibration"]["flips"] == 0, "strict envelope failed calibration")
    for key in a:
        for budget in (0, 2, 10):
            add(key + "_" + str(budget), key, calibrate(a[key], cal, budget))
    return gates


def run(s, mode):
    m = load("v4")
    cal, c = collect(m, "validation")
    test, t = collect(m, "test")
    gates = analyse(cal, test)
    qualifying = [
        k for k, g in gates.items() if g["held_out"]["saved_pct"] >= 10 and g["held_out"]["flips"] <= 5
    ]
    print(t, gates, qualifying)
    save("clock.json", dict(validation=c, test=t, gates=gates, qualifying=qualifying))
    del m
