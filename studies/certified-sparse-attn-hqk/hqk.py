"""Audit HQK on CPU. Run from this directory with BLAS threads set to one."""
import csv
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path("../replays")
MODELS = {"3B": (36, 16, 128), "1.5B": (28, 12, 128), "0.5B": (24, 14, 64)}
LENGTHS = (32768, 16384, 8192, 4096)
EPS = np.array([.01, .005, .001])
PAD = 1e-7
H = np.array([[1.]])
for _ in range(6):
    H = np.block([[H, H], [H, -H]])
SIGNS = np.random.default_rng(6401).choice([-1., 1.], 128)
HD = SIGNS.reshape(2, 64, 1) * H / 8


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def rotate(x):
    return np.hstack([x[:, i:i+64] @ HD[i//64] for i in range(0, x.shape[1], 64)])


def norm(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def moments(x):
    # Mean within-key Pearson kurtosis and peak / RMS, one vote per token.
    c = x - x.mean(axis=1, keepdims=True)
    c2 = c*c
    var = c2.mean(1)
    rms = norm(x) / np.sqrt(x.shape[1])
    return [(np.einsum("ij,ij->i", c2, c2) / x.shape[1] / np.maximum(var**2, 1e-50)).mean(),
            (np.abs(x).max(1) / np.maximum(rms, 1e-25)).mean()]


def encode(k, bits, width, mode):
    # Store integer codes plus binary64 parameters and full residual statistics.
    x = k.reshape(-1, width)
    levels = 2**bits - 1
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    if mode == "symmetric":
        scale, offset = np.maximum(-lo, hi) / (levels//2), 0.
        low, high = -(levels//2), levels//2
    else:
        scale, offset = (hi-lo) / levels, lo
        low, high = 0, levels
    denom = np.where(scale == 0, 1., scale)
    code = np.rint((x-offset)/denom).clip(low, high).astype(np.int8)
    decoded = (code * scale + offset).reshape(k.shape)
    e = k - decoded
    return decoded, norm(e), np.abs(e).max(1), norm(e.reshape(-1, 8)).reshape(len(k), -1)


def select(q, k, u, pivot):
    g, d = q.shape
    m = len(k)//16
    keep_lb, spent = np.empty((2, 3, g))
    drops = np.zeros((3, g, m), dtype=np.bool_)
    args = q, k, pivot, np.ascontiguousarray(u), drops, keep_lb, spent
    require(all(a.flags.c_contiguous for a in args), "layout")
    rc = screen(g, d, m, *(a.ctypes.data for a in args))
    require(rc == 0, f"screen {rc}")
    return drops, keep_lb, spent


def audit(q, k, score, mass, peak, u, lower, needle, pivot, shift):
    # Independent unrotated FP64 oracle. Selection has no score or mass argument.
    g, m = peak.shape
    drops, lb, spent = select(q, k, u, pivot)
    slack = u.reshape(g, m, 16).max(2) - peak
    min_up, min_lo = (u-score).min(), (score-lower).min()
    require(min_up >= 0 and min_lo >= 0 and slack.min() >= 0, "score interval")
    require(not (drops[:, :, 0].any() or drops[:, :, -8:].any()), "protection")
    removed = (mass*drops).sum(-1)
    retained = (mass*~drops).sum(-1)
    ratio = removed/retained
    rescale = np.exp(pivot - shift)
    # If an unprotected outlier dominates by > 700 logits, compare costs in
    # log space. A zero normalized removed mass is automatically affordable.
    log_rm = np.log(removed, where=removed > 0, out=np.full_like(removed, -np.inf))
    log_cap = np.log(spent, where=spent > 0, out=np.full_like(spent, -np.inf))
    require((lb*rescale <= retained).all() and (log_rm <= log_cap + (pivot-shift)).all(), "partition")
    require((spent <= EPS[:, None]*lb).all() and (ratio <= EPS[:, None]).all(), "mass")
    if needle is not None:
        require((score.argmax(1) == needle).all() and not drops[:, :, needle//16].any()
                and (np.exp(score[:, needle]-shift)/mass.sum(1) > .99).all(), "needle")
    return [slack.mean(), slack.min(), min_up, min_lo, (1-lb*rescale/retained).min(),
            *drops.sum((1, 2)), *drops.all(1).sum(1), *ratio.max(1), *(spent/lb).max(1)]


def oracle(cost, mass):
    cost = cost[:, 1:-8] + .01*mass[:, 1:-8]
    return int((np.sort(cost, axis=1).cumsum(1) <= .01*mass.sum(1, keepdims=True)).sum())


def worker(index):
    q, k, needle = source(index)
    g, d = q.shape
    t = len(k)
    require(norm(q).max() < 256 and norm(k).max() < 1024, "norm cap")
    score = (q @ k.T) / np.sqrt(d)
    peak = score.reshape(g, -1, 16).max(2)
    # Selection may use only the protected witness for a change of origin.
    # Use the unshifted path on 3B, whose logits fit the original range.
    pivot = np.zeros(g)
    if model != "3B":
        anchors = np.vstack((k[:16], k[-128:]))
        pivot = np.max(q @ anchors.T / np.sqrt(d), axis=1)
    shift = np.zeros(g) if model == "3B" else peak.max(1)
    mass = np.exp(score-shift[:, None]).reshape(g, -1, 16).sum(2)
    require(np.isfinite(mass).all() and mass.sum(1).min() > 0, "reference range")
    info = [oracle(mass, mass), oracle(16*np.exp(peak-shift[:, None]), mass)]
    rows = []
    for rot in (False, True):
        qr, kr = (rotate(q), rotate(k)) if rot else (q, k)
        dot_error = np.abs(qr @ kr.T / np.sqrt(d) - score).max()
        require(dot_error < PAD, "rotation")
        info.extend([*moments(kr), dot_error])
        q2, q1 = norm(qr), np.abs(qr).sum(1)
        q8 = norm(qr.reshape(-1, 8)).reshape(g, -1)
        for bits in (2, 3, 4):
            for mode in ("symmetric", "affine"):
                for width in sorted({64, d}):
                    khat, r2, rinf, r8 = encode(kr, bits, width, mode)
                    require(norm(khat).max() < 4096, "decoded norm cap")
                    center = qr @ khat.T
                    for name, radius in (("CS", np.outer(q2, r2)), ("Holder", np.outer(q1, rinf)),
                                         ("sub8", q8 @ r8.T)):
                        u = (center+radius)/np.sqrt(d) + PAD
                        lower = (center-radius)/np.sqrt(d) - PAD
                        rows.append(((int(rot), bits, mode, width, name),
                                     audit(q, k, score, mass, peak, u, lower, needle, pivot, shift)))
    return info, rows


def source(index):
    if case == "real":
        q, k, _ = replay[index//2]
        i = index % 2
        return (q[0, i*g:(i+1)*g, 0].double().contiguous().numpy(),
                k[0, i].double().contiguous().numpy(), None)
    rng = np.random.default_rng(913+index)
    q, k = rng.standard_normal((g, d)), rng.standard_normal((t, d))
    needle = None
    if case == "needle":
        needle = t//3 + 7
        q[:, 0], k[:, 0] = np.sqrt(d), 0
        k[t//2, 0] = 16
        k[needle//16*16:needle//16*16+16, 0] = -6
        k[needle, 0] = 32
    return q, k, needle


def aggregate(results):
    stats = np.array([i for i, _ in results])
    n = len(results)
    heads, blocks = g*n, g*n*t//16
    base = dict(case=case, model=model, T=t, d=d, heads=heads, blocks=blocks)
    ref = dict(base, mass_drops=int(stats[:, 0].sum()), peak_drops=int(stats[:, 1].sum()),
               kurt_raw=stats[:, 2].mean(), outlier_raw=stats[:, 3].mean(),
               kurt_hd=stats[:, 5].mean(), outlier_hd=stats[:, 6].mean(),
               max_rotation_error=stats[:, 7].max())
    for config in zip(*(rows for _, rows in results)):
        key = config[0][0]
        require(all(k == key for k, _ in config), "alignment")
        a = np.array([r for _, r in config])
        rot, bits, mode, width, bound = key
        row = dict(base, hd=rot, bits=bits, mode=mode, width=width, bound=bound,
                   slack=a[:, 0].mean(), min_peak=a[:, 1].min(), min_upper=a[:, 2].min(),
                   min_lower=a[:, 3].min(), min_relative_z_margin=a[:, 4].min(), violations=0)
        for j, eps in enumerate(EPS):
            drops, shared = int(a[:, 5+j].sum()), int(a[:, 8+j].sum())
            yield ref, dict(row, eps=eps, drops=drops, pruned_pct=100*drops/blocks,
                            kv_blocks=blocks//g, shared_drops=shared, shared_pct=100*shared*g/blocks,
                            max_removed_over_kept=a[:, 11+j].max(), max_certificate=a[:, 14+j].max(),
                            needle_hits=heads if case == "needle" else 0)


def write(name, rows):
    with open(name, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, refs, manifest = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = str(Path(tmp)/"screen.so")
        subprocess.run(["g++", "-std=c++17", "-march=native", "-O3", "-ffp-contract=off",
                        "-fno-math-errno", "-fopenmp-simd", "-fPIC", "-shared",
                        "hqk_screen.cpp", "-o", lib], check=True)
        screen = ct.CDLL(lib).screen
        screen.argtypes = [ct.c_int]*3 + [ct.c_void_p]*7
        for case in ("real", "needle", "gaussian"):
            for model, (layers, h, d) in MODELS.items():
                g = h//2
                for t in (LENGTHS if case == "real" else (8192,)):
                    if case == "real":
                        path = ROOT/f"Qwen2.5-{model}-{t}.pt"
                        replay = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                        require(len(replay) == layers and all(
                            q.shape == (1, h, 1, d) and k.shape == v.shape == (1, 2, t, d)
                            and q.dtype == k.dtype == v.dtype == torch.bfloat16
                            for q, k, v in replay), "replay shape")
                        with path.open("rb") as f:
                            manifest[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
                    with mp.get_context("fork").Pool(8) as pool:
                        results = pool.map(worker, range(layers*2 if case == "real" else 8), chunksize=1)
                    for ref, row in aggregate(results):
                        rows.append(row)
                    refs.append(ref)
                    write("hqk.csv", rows)
                    write("hqk_reference.csv", refs)
                    print(case, model, t, max((r["pruned_pct"], r["slack"], r["bits"], r["mode"],
                          r["width"], r["bound"], r["hd"]) for r in rows if
                          r["case"] == case and r["model"] == model and r["T"] == t), flush=True)
    Path("hqk_inputs.json").write_text(json.dumps(manifest, indent=2)+"\n")
