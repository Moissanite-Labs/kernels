"""Match the Round 2 FP64 oracle diagnostics to all twelve HQK inputs on CPU."""
import csv
import itertools
from pathlib import Path
import numpy as np
import torch


def frontier(cost, mass):
    eligible = (cost + .01*mass)[:, 1:-8]
    return (np.sort(eligible, axis=1).cumsum(axis=1) <= .01*mass.sum(1, keepdims=True)).sum()


def compare(q, k):
    g, d = q.shape
    q = q / np.sqrt(d)
    scores = (q @ k.T).reshape(g, -1, 16)
    peak = scores.max(-1)
    shift = peak.max(axis=1, keepdims=True)
    mass = np.exp(scores-shift[:, :, None]).sum(-1)
    x = k.reshape(-1, 16, d)
    mid = x.mean(1)
    diff = x-mid[:, None]
    radius = np.sqrt(np.einsum("btd,btd->bt", diff, diff).max(1))
    ball = q @ mid.T + np.outer(np.linalg.norm(q, axis=1), radius) + 1e-9
    y = x.reshape(-1, 8, d)
    lo, hi = y.min(1), y.max(1)

    def box(low, high):
        return (q @ (high+low).T + np.abs(q) @ (high-low).T)/2 + 1e-9

    sub = box(lo, hi).reshape(g, -1, 2)
    full = box(np.minimum(lo[::2], lo[1::2]), np.maximum(hi[::2], hi[1::2]))
    if not ((ball >= peak).all() and (full >= peak).all() and
            (sub >= scores.reshape(g, -1, 2, 8).max(-1)).all()):
        raise ArithmeticError("geometric upper bound")
    # A cost above exp(40) already exceeds every possible budget in this gauge.
    # Mark these blocks unaffordable before exponentiation to avoid overflow.
    def charge(a):
        return np.exp(np.where(a > 40, np.inf, a))

    return [peak.size, frontier(16*charge(ball-shift), mass), frontier(16*charge(full-shift), mass),
            frontier(8*charge(sub-shift[:, :, None]).sum(2), mass), frontier(16*charge(peak-shift), mass),
            frontier(mass, mass), (ball-peak).sum(), (full-peak).sum(), (sub.max(2)-peak).sum()]


def main():
    torch.set_num_threads(1)
    out = []
    for model, t in itertools.product(("3B", "1.5B", "0.5B"), (32768, 16384, 8192, 4096)):
        path = Path("../replays") / f"Qwen2.5-{model}-{t}.pt"
        data = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        total = np.zeros(9)
        for q, k, _ in data:
            g = q.shape[1]//2
            for i in range(2):
                total += compare(q[0, i*g:(i+1)*g, 0].double().numpy(), k[0, i].double().numpy())
        blocks = int(total[0])
        row = dict(model=model, T=t, heads=blocks*16//t, blocks=blocks)
        for i, name in enumerate(("ball", "box", "half", "peak", "mass")):
            row[name+"_drops"] = int(total[1+i])
            row[name+"_pct"] = 100*total[1+i]/blocks
            if i < 3:
                row[name+"_slack"] = total[6+i]/blocks
        out.append(row)
        print(row, flush=True)
    with open("hqk_baselines.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
