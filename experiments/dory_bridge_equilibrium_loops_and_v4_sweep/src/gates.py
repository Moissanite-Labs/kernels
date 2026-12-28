"""Calibrate on validation only. Every trace has one row per exit depth."""

import math

import numpy as np


def choose(score, t):
    return np.argmax(np.vstack([score[:3] > t, np.ones(score.shape[1], bool)]), axis=0)


def measure(f, idx):
    loc = (idx, np.arange(len(idx)))
    return dict(
        flips=int(f["flip"][loc].sum()),
        mean_loops=float(idx.mean() + 1),
        saved_pct=float((3 - idx.mean()) * 25),
        kl=float(f["kl"][loc].mean()),
        counts=np.bincount(idx, minlength=4).tolist(),
    )


def analyse(cal, test):
    result = {}
    for name in ("margin", "clock"):
        a, b = cal[name][:3], test[name][:3]
        options = np.unique(a)
        cutoffs = np.r_[np.nextafter(options[0], -np.inf), options]
        ranks = []
        for t in cutoffs:
            idx = choose(a, t)
            errors = int(cal["flip"][idx, np.arange(len(idx))].sum())
            ranks.append((int((3 - idx).sum()), -errors, float(t)))
        for budget in (0, 5, 10):
            threshold = max(x for x in ranks if -x[1] <= budget)[2]
            result[f"{name}_{budget}"] = dict(
                threshold=threshold,
                validation=measure(cal, choose(a, threshold)),
                test=measure(test, choose(b, threshold)),
            )
    return result


def summary(f):
    return [
        dict(
            top1=float(100 * (1 - flip.mean())),
            kl=float(kl.mean()),
            ppl=math.exp(float(loss.mean())),
        )
        for flip, kl, loss in zip(f["flip"], f["kl"], f["nll"])
    ]


def features(rows, delta):
    f = {k: np.stack([r[k] for r in rows]).astype(float) for k in rows[0]}
    f["flip"] = f["top"] != f["top"][-1]
    r = np.vstack(
        [np.ones(delta.shape[1]), delta[1:] / np.maximum(delta[:-1], 1.0e-12)]
    )
    travel = np.stack(
        [delta[k] * sum(r[k] ** i for i in range(1, 4 - k)) for k in range(4)]
    )
    f.update(delta=delta, clock=f["margin"] / np.maximum(travel, 1.0e-12))
    return f


def unpack(f):
    return {k: v.tolist() for k, v in f.items()}
