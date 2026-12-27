"""Exact-cost, per-head cardinality frontiers on real dense BF16 replays."""

import csv
import sys
import json
import hashlib
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_run import run

EPS = [0.01, 0.005, 0.001, 0.0001, 0.000001]
TAU = [6, 8, 10, 12, 14, 18]
ROOT = Path("../replays")


def clusters(k):
    # Invert the ideal RoPE on rounded keys only to form the permutation.
    n, t, d = k.shape
    angles = torch.arange(t, device=k.device)[:, None] * 1e6 ** (
        -torch.arange(d // 2, device=k.device, dtype=k.dtype) * 2 / d
    )
    c, s = angles.cos(), angles.sin()
    a, b = k.chunk(2, -1)
    pre = torch.cat((a * c + b * s, b * c - a * s), -1)
    x = pre[:, 64 : t - 128]
    x = x - x.mean(1, keepdim=True)
    gen = torch.Generator(device=k.device).manual_seed(41)
    bits = (x @ torch.randn(d, 16, device=k.device, dtype=k.dtype, generator=gen) > 0).long()
    order = torch.arange(t, device=k.device).repeat(n, 1)
    order[:, 64:-128] = (bits * (1 << torch.arange(16, device=k.device))).sum(-1).argsort(
        stable=True, dim=1
    ) + 64
    return order


def layer(q, k, v):
    q = q[0, :, 0].double()
    k, v = k[0].double(), v[0].double()
    n, t, d = k.shape
    h = len(q)
    g = h // n
    Q = q.reshape(n, g, d) / d**0.5
    scores = Q @ k.mT
    p = scores.softmax(-1)
    sink = p[:, :, :4].sum(-1)
    local = p[:, :, -128:].sum(-1)
    base = p @ v
    alt = p[:, :, 4:] @ v[:, 4:] / p[:, :, 4:].sum(-1, keepdim=True)
    effect = (base - alt).norm(dim=-1) / base.norm(dim=-1)
    common = [sink, local, effect, 1 / p.square().sum(-1)]
    cols = ["sink4_mass", "local128_mass", "forced_no4_rel", "effective_tokens"]
    results = []
    limits = torch.tensor(EPS, device=k.device, dtype=k.dtype)
    gaps = torch.tensor(TAU, device=k.device, dtype=k.dtype)
    calls = 0
    for layout in ["time", "semantic"]:
        if layout == "semantic":
            perm = clusters(k)
            k, v = [z.gather(1, perm[:, :, None].expand_as(z)) for z in [k, v]]
            p, scores = [z.gather(2, perm[:, None].expand_as(z)) for z in [p, scores]]
        for B in (64, 16):
            m = t // B
            pp = p.view(n, g, m, B)
            mass = pp.sum(-1)
            peak = scores.reshape(n, g, m, B).amax(-1)
            mx = scores.amax(-1, keepdim=True)
            logz = scores.logsumexp(-1, keepdim=True)
            vm = v.norm(dim=-1).view(n, m, B).amax(-1)[:, None, :]
            vmax = vm.amax(-1, keepdim=True)
            x = k.view(n, m, B, d)
            mu = x.mean(-2)
            r = (x - mu[:, :, None]).norm(dim=-1).amax(-1)
            ball = Q @ mu.mT + Q.norm(dim=-1, keepdim=True) * r[:, None, :]

            def box(x):
                lo, hi = x.amin(-2), x.amax(-2)
                return Q @ ((lo + hi) / 2).mT + Q.abs() @ ((hi - lo) / 2).mT

            aabb = box(x)
            sub = box(k.view(n, m * 2, B // 2, d)).view(n, g, m, 2)
            subpeak = scores.view(n, g, m, 2, B // 2).amax(-1)
            # Outward slack for FP64 recomputation.
            ball = ball + 1e-9
            aabb = aabb + 1e-9
            sub = sub + 1e-9
            if not ((ball >= peak).all() & (aabb >= peak).all() & (sub >= subpeak).all()):
                raise ArithmeticError("geometry")
            calls += 4 * peak.numel()
            j = torch.arange(m, device=k.device)
            bos = j == 0
            win = j >= m - 128 // B
            protect = bos | win
            data = common.copy()
            names = cols.copy()

            def save(name, a):
                names.append(name)
                data.append(a.expand(n, g))

            def masks(name, labels, drop):
                grouped = drop.all(1, keepdim=True)
                for s, z in [("h", drop), ("g", grouped)]:
                    for i, l in enumerate(labels):
                        save(f"{name}_{s}{l}", z[..., i].sum(-1))

            def cost(name, upper, mask=protect, weighted=False):
                # U_drop <= eps Z_keep iff sum(U_i + eps Z_i) <= eps Z.
                w = (upper[..., None] + mass[..., None] * limits).masked_fill(mask[:, None], torch.inf)
                ordered, indices = w.sort(dim=2, stable=True)
                drop = ordered.cumsum(2) <= limits
                masks(name, range(len(EPS)), torch.zeros_like(drop).scatter_(2, indices, drop))
                if name == "mass":
                    wc = w.amax(1, keepdim=True).sort(dim=2).values.cumsum(2)
                    for i in range(len(EPS)):
                        save("worst_g" + str(i), (wc[..., i] <= limits[i]).sum(2))

            for name, u in [("ball", ball), ("box", aabb), ("half", sub.amax(-1)), ("peak", peak)]:
                save(name + "_slack", (u - peak).mean(-1))
                masks(name + "Tau", TAU, ((mx - u)[..., None] > gaps) & ~protect[:, None])
                upper = B * (u - logz).exp()
                if name == "half":
                    upper = (B // 2) * (sub - logz[..., None]).exp().sum(-1)
                cost(name, upper)
                if name in ("peak", "half"):
                    cost(name + "V", upper * (1 + vm / vmax) / 2)
            cost("mass", mass)
            cost("massV", mass * (1 + vm / vmax) / 2)
            cost("noBOS", mass, win)
            cost("noWin", mass, bos)
            cost("free", mass, win & bos)
            masks("freeTau", TAU, (mx - peak)[..., None] > gaps)
            results.append((layout, B, names, torch.stack(data, -1).reshape(h, -1).cpu().tolist()))
    return results, calls


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    count = 0
    checks = {}
    with open("heads.csv", "w") as f:
        writer = csv.writer(f)
        for size in ("0.5B", "1.5B"):
            for t in (4096, 8192, 16384):
                path = src / f"Qwen2.5-{size}-{t}.pt"
                replay = torch.load(path, map_location="cpu", weights_only=True)
                digest = hashlib.sha256()
                for l, triple in enumerate(replay):
                    for z in triple:
                        digest.update(z.contiguous().view(torch.uint8).numpy().tobytes())
                    out, checks_n = layer(*(z.cuda() for z in triple))
                    count += checks_n
                    for layout, b, cols, data in out:
                        if f.tell() == 0:
                            writer.writerow(
                                ["model", "T", "layer", "head", "layout", "B", "blocks"] + cols
                            )
                        for i, row in enumerate(data):
                            writer.writerow(
                                [size, t, l, i, layout, b, t // b]
                                + [int(a) if a.is_integer() else a for a in row]
                            )
                checks[path.stem] = digest.hexdigest()
                f.flush()
                print(size, t, count)
    Path("geometry.json").write_text(
        json.dumps(dict(eps=EPS, tau=TAU, fp64_bounds=count, violations=0, qkv_sha256=checks), indent=2)
    )


if __name__ == "__main__":
    run(main)
