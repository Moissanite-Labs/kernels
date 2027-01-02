import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from dory_lut4 import GAUSSIAN
from safetensors import safe_open

from common import Source, base, check, digest, read, rev, save, src, tmp


@triton.jit
def _nearest(z, LUT):
    # Four comparisons, exact ties assigned left.
    i = tl.full(z.shape, 0, tl.int32)
    for bit in tl.static_range(4):
        pos = i + (8 >> bit)
        mid = (tl.load(LUT + pos).to(tl.float32) + tl.load(LUT + pos - 1).to(tl.float32)) * 0.5
        i = tl.where(z > mid, pos, i)
    return i


@triton.jit
def _pack(W, LUT, Q, S, STEPS: tl.constexpr):
    g = tl.program_id(0) * 8 + tl.arange(0, 8)
    w = tl.load(W + g[:, None] * 64 + tl.arange(0, 64)[None, :])
    s = tl.sqrt(tl.sum(w * w, 1) * (1.0 / 64)).to(tl.float16).to(tl.float32)
    for _ in tl.static_range(STEPS):
        ids = _nearest(tl.div_rn(w, tl.maximum(s[:, None], 1.0e-8)), LUT)
        c = tl.load(LUT + ids).to(tl.float32)
        s = tl.div_rn(tl.sum(w * c, 1), tl.sum(c * c, 1)).to(tl.float16).to(tl.float32)
    ids = _nearest(tl.div_rn(w, tl.maximum(s[:, None], 1.0e-8)), LUT)
    low, high = tl.split(tl.reshape(ids, (8, 32, 2)))
    tl.store(Q + g[:, None] * 32 + tl.arange(0, 32)[None, :], low | (high << 4))
    tl.store(S + g, s)


def pack(w, lut, steps):
    n, k = w.shape
    check(w.is_contiguous() and w.dtype == torch.float32 and n % 8 == 0 and k % 64 == 0, "packing")
    q = torch.empty(n, k // 2, dtype=torch.uint8, device="cuda")
    s = torch.empty(n, k // 64, dtype=torch.float16, device="cuda")
    _pack[(s.numel() // 8,)](w, lut, q, s, steps, enable_fp_fusion=False)
    return q, s


def protect(w):
    g = w.view(*w.shape[:1], -1, 64)
    s = (g.abs().amax(2) / 127).half()
    q = (g / s.float().clamp_min(1e-8)[:, :, None]).round().clamp_(-127, 127).to(torch.int8)
    return q.view(w.shape), s


def signvec(width, seed):
    return (torch.randint(0, 2, (width,), generator=torch.Generator().manual_seed(seed)) * 2 - 1).to(
        device="cuda", dtype=torch.int8
    )


def had():
    h = torch.ones(1, 1)
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return (h / 8).cuda()


def rotate(w, h):
    return (w.reshape(-1, 64) @ h).reshape(w.shape)


def projections(source):
    paths = sorted(n[:-7] for n in source.keys if ".mixer." in n and n.endswith("_proj.weight"))
    check(len(paths) == 231, "projection inventory")
    by_layer = [[] for i in range(52)]
    for p in paths:
        by_layer[int(p.split(".")[2])].append(p)
    for i, group in enumerate(by_layer):
        for j, name in enumerate(group):
            yield i, name, 20261227 + 23 * i + j


import shutil

from safetensors.torch import save_file


def fit(z):
    """Lloyd-Max fixed point on the entire empirical group-normalised distribution."""
    hist = torch.zeros(32768, dtype=torch.float64, device=z.device)
    for block in z.view(-1, 64).split(65536):
        unit = block / block.square().mean(1, keepdim=True).sqrt().clamp_min_(1e-8)
        hist.add_(torch.histc(unit, bins=32768, min=-8, max=8))
    bins = (np.arange(32768) + 0.5) / 2048 - 8
    count = hist.cpu().numpy()
    check(count.sum() == z.numel(), "histogram mass")
    mass = np.r_[0, count.cumsum()]
    moment = np.r_[0, (count * bins).cumsum()]
    c = np.array(GAUSSIAN)
    for _ in range(256):
        cut = np.r_[0, bins.searchsorted((c[:-1] + c[1:]) / 2, side="right"), len(bins)]
        nxt = np.divide(
            np.diff(moment[cut]), np.diff(mass[cut]), out=c.copy(), where=np.diff(mass[cut]) > 0
        )
        if np.array_equal(c, nxt):
            break
        c = nxt
    half = c.astype(np.float16)
    check(np.all(np.diff(half) > 0), "invalid fitted levels")
    return torch.from_numpy(half).cuda()


def bookhash(books):
    msg = json.dumps(books, sort_keys=True, separators=(",", ":")).encode()
    return torch.tensor(list(hashlib.sha256(msg).digest()), dtype=torch.uint8)


def write_arm(arm, recipe, out):
    folder = tmp / arm
    folder.mkdir(exist_ok=True)
    cfg = read(src / "config.json")
    cfg["lut4_config"] = recipe
    save(folder / "config.json", cfg)
    for name in ["modeling_dory2.py", "configuration_dory2.py"]:
        shutil.copyfile(Path(__file__).with_name(name), folder / name)
    out["lut4.digest"] = bookhash(recipe["books"])
    dest = folder / "model.safetensors"
    save_file(out, str(dest), metadata={"format": "pt"})
    size = dest.stat().st_size
    check(size <= 2950000000, "file cap")
    info = dict(
        arm=arm,
        model_bytes=size,
        model_sha256=digest(dest),
        config_bytes=(folder / "config.json").stat().st_size,
        config_sha256=digest(folder / "config.json"),
        w8=recipe["w8"],
        tables=len(recipe["books"]),
    )
    print(info)
    save("build-" + arm + ".json", info)


def convert(arm, pins):
    folder = tmp / "pure_adaptive"
    recipe = read(folder / "config.json")["lut4_config"]
    source = Source()
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        out = {k: f.get_tensor(k) for k in f.keys()}
        for path in pins:
            recipe["books"].pop(path)
            recipe["diagonal_seeds"].pop(path)
            out.pop(path + ".qindices_u4")
            q, s = protect(source[path + ".weight"].cuda().float())
            out[path + ".qweight_i8"] = q.cpu()
            out[path + ".scales_f16"] = s.cpu()
            del q, s
        recipe["w8"] = pins
        write_arm(arm, recipe, out)


def run(s, arm):
    if arm == "ranked_multistart":
        return multistart()
    if arm == "protected_6down":
        convert(arm, read(base / "config.json")["lut4_config"]["w8_down"])
        return
    if arm == "recurrent_protected":
        convert(arm, read("ranking.json")["pins"])
        return
    check(arm == "pure_adaptive", "unknown candidate")
    source = Source()
    h = had()
    projs = list(projections(source))
    recipe = dict(
        group_size=64,
        w8=[],
        scale_iterations=3,
        codebook="empirical-lloyd-max",
        transform="D64 then H64",
        base_revision=rev,
        diagonal_seeds={},
        books={},
    )
    skip = {p + ".weight" for _, p, _ in projs} | {"model.embed_tokens.weight", "lm_head.weight"}
    out = {k: source[k] for k in source.keys if k not in skip}
    check(
        digest(base / "model.safetensors")
        == "fdebde35d5d4942e4af790c4214005f9f4501c494e5aea45311981dba134c098",
        "previous file",
    )
    previous = safe_open(base / "model.safetensors", framework="pt")
    for path in ("model.embed_tokens", "lm_head"):
        for suffix in (".qweight_i8", ".scales_f16"):
            out[path + suffix] = previous.get_tensor(path + suffix)
    rows = {}
    for i, path, seed in projs:
        w = source[path + ".weight"].cuda().float()
        d = signvec(w.shape[1], seed)
        z = rotate(w * d, h)
        del w
        lut = fit(z)
        q, sc = pack(z, lut, 3)
        check(sc.isfinite().all().item(), "nonfinite scale")
        out[path + ".qindices_u4"] = q.cpu()
        out[path + ".scales_f16"] = sc.cpu()
        recipe["diagonal_seeds"][path] = seed
        recipe["books"][path] = lut.tolist()
        rows[path] = dict(
            shape=list(z.shape), seed=seed, levels=lut.tolist(), **validate_pack(z, q, sc, lut, 3)
        )
        del q, sc, lut, z, d
        if len(rows) % 25 == 0:
            print(len(rows), torch.cuda.max_memory_allocated() / 2**20)
    save("fit.json", rows)
    write_arm(arm, recipe, out)
    del out, h


def validate_pack(w, q, s, lut, steps):
    # Independent first and last row reconstruction of assignment and scale fit.
    ix = [0, len(w) - 1]
    g = w[ix].reshape(-1, 64)
    sf = g.square().mean(-1, keepdim=True).sqrt().half().float()
    mids = 0.5 * (lut.float()[1:] + lut.float()[:-1])
    for t in range(steps + 1):
        ids = torch.bucketize(g / sf.clamp_min(1e-8), mids)
        if t == steps:
            break
        code = lut[ids].float()
        sf = ((g * code).sum(1, keepdim=True) / code.square().sum(1, keepdim=True)).half().float()
    b = (ids[:, ::2] | (ids[:, 1::2] << 4)).byte().reshape_as(q[ix])
    return dict(
        bytes_different=(b != q[ix]).sum().item(),
        scales_different=(sf.flatten() != s[ix].flatten()).sum().item(),
    )


@triton.jit
def _search(W, LUT, Q, S, GAIN):
    g = tl.program_id(0) * 8 + tl.arange(0, 8)
    x = tl.load(W + g[:, None] * 64 + tl.arange(0, 64)[None, :])
    initial = tl.sqrt(tl.sum(x * x, 1) * (1.0 / 64))
    best = tl.full((8,), float("inf"), tl.float32)
    best_scale = tl.zeros((8,), tl.float32)
    first = tl.zeros((8,), tl.float32)
    # Visit 1.0 first to preserve the baseline on ties. Then all other
    # multiples of 1/16 between 10/16 and 26/16 inclusive.
    for t in range(17):
        factor = tl.where(t == 0, 16, tl.where(t < 7, t + 9, t + 10))
        scale = (initial * (factor * (1.0 / 16))).to(tl.float16).to(tl.float32)
        for _ in tl.static_range(3):
            ids = _nearest(tl.div_rn(x, tl.maximum(scale[:, None], 1.0e-8)), LUT)
            code = tl.load(LUT + ids).to(tl.float32)
            scale = tl.div_rn(tl.sum(x * code, 1), tl.sum(code * code, 1)).to(tl.float16).to(tl.float32)
        code = tl.load(LUT + _nearest(tl.div_rn(x, tl.maximum(scale[:, None], 1.0e-8)), LUT)).to(
            tl.float32
        )
        delta = x - (code * scale[:, None]).to(tl.float16).to(tl.float32)
        loss = tl.sum(delta * delta, 1)
        first = tl.where(t == 0, loss, first)
        best_scale = tl.where(loss < best, scale, best_scale)
        best = tl.minimum(loss, best)
    ids = _nearest(tl.div_rn(x, tl.maximum(best_scale[:, None], 1.0e-8)), LUT)
    lo, hi = tl.split(tl.reshape(ids, (8, 32, 2)))
    tl.store(Q + g[:, None] * 32 + tl.arange(0, 32)[None, :], lo | (hi << 4))
    tl.store(S + g, best_scale)
    tl.store(GAIN + g * 2, first)
    tl.store(GAIN + g * 2 + 1, best)


def multistart():
    source = Source()
    folder = tmp / "recurrent_protected"
    recipe = read(folder / "config.json")["lut4_config"]
    recipe["initial_rms_factors"] = [1.0] + [j / 16 for j in range(10, 27) if j != 16]
    h = had()
    errors = {}
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        out = {key: f.get_tensor(key) for key in f.keys()}
        for path, seed in recipe["diagonal_seeds"].items():
            w = source[path + ".weight"].cuda().float()
            n, k = w.shape
            z = rotate(w * signvec(k, seed), h)
            del w
            lut = torch.tensor(recipe["books"][path], device="cuda", dtype=torch.float16)
            q = torch.empty(n, k // 2, dtype=torch.uint8, device="cuda")
            sc = torch.empty(n, k // 64, dtype=torch.float16, device="cuda")
            e = torch.empty(sc.numel(), 2, device="cuda")
            _search[(sc.numel() // 8,)](z, lut, q, sc, e, enable_fp_fusion=False)
            check((e[:, 1] <= e[:, 0]).all().item() and sc.isfinite().all().item(), path)
            errors[path] = e.sum(0, dtype=torch.float64).tolist()
            out[path + ".qindices_u4"] = q.cpu()
            out[path + ".scales_f16"] = sc.cpu()
            del q, sc, e, z, lut
        save("scale_search.json", errors)
        write_arm("ranked_multistart", recipe, out)
        del out, h
