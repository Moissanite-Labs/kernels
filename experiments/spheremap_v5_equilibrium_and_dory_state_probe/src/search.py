import numpy as np
import torch
import triton
import triton.language as tl
from books import levels

GAUSSIAN = levels(4)

from data import check


@triton.jit
def _nearest(z, LUT):
    # Four comparisons, exact ties assigned left.
    i = tl.full(z.shape, 0, tl.int32)
    for bit in tl.static_range(4):
        pos = i + (8 >> bit)
        mid = (
            tl.load(LUT + pos).to(tl.float32) + tl.load(LUT + pos - 1).to(tl.float32)
        ) * 0.5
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
    check(
        w.is_contiguous() and w.dtype == torch.float32 and n % 8 == 0 and k % 64 == 0,
        "packing",
    )
    q = torch.empty(n, k // 2, dtype=torch.uint8, device="cuda")
    s = torch.empty(n, k // 64, dtype=torch.float16, device="cuda")
    _pack[(s.numel() // 8,)](w, lut, q, s, steps, enable_fp_fusion=False)
    return q, s


def protect(w):
    g = w.view(*w.shape[:1], -1, 64)
    s = (g.abs().amax(2) / 127).half()
    q = (
        (g / s.float().clamp_min(1e-8)[:, :, None])
        .round()
        .clamp_(-127, 127)
        .to(torch.int8)
    )
    return q.view(w.shape), s


def signvec(width, seed):
    return (
        torch.randint(0, 2, (width,), generator=torch.Generator().manual_seed(seed)) * 2
        - 1
    ).to(device="cuda", dtype=torch.int8)


def had():
    h = torch.ones(1, 1)
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return (h / 8).cuda()


def rotate(w, h):
    return (w.reshape(-1, 64) @ h).reshape(w.shape)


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
            np.diff(moment[cut]),
            np.diff(mass[cut]),
            out=c.copy(),
            where=np.diff(mass[cut]) > 0,
        )
        if np.array_equal(c, nxt):
            break
        c = nxt
    half = c.astype(np.float16)
    check(np.all(np.diff(half) > 0), "invalid fitted levels")
    return torch.from_numpy(half).cuda()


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
            scale = (
                tl.div_rn(tl.sum(x * code, 1), tl.sum(code * code, 1))
                .to(tl.float16)
                .to(tl.float32)
            )
        code = tl.load(
            LUT + _nearest(tl.div_rn(x, tl.maximum(scale[:, None], 1.0e-8)), LUT)
        ).to(tl.float32)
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


def encode(w, seed, version="v4"):
    n, k = w.shape
    check(n % 8 == 0 and k % 64 == 0, "shape")
    signs = signvec(k, seed)
    z = rotate(w.float() * signs, had())
    if version == "v3":
        lut = torch.tensor(GAUSSIAN, dtype=torch.half, device="cuda")
        q, s = pack(z, lut, 3)
        errors = None
    else:
        lut = fit(z)
        q = torch.empty(n, k // 2, dtype=torch.uint8, device="cuda")
        s = torch.empty(n, k // 64, dtype=torch.half, device="cuda")
        e = torch.empty(s.numel(), 2, device="cuda")
        _search[(s.numel() // 8,)](z, lut, q, s, e, enable_fp_fusion=False)
        check(
            (e[:, 1] <= e[:, 0]).all().item() and s.isfinite().all().item(),
            "scale regression",
        )
        errors = e.sum(0, dtype=torch.double).tolist()
    return (q, s, signs.float(), lut.float()), errors


@triton.jit
def _expand(Q, S, D, LUT, W, K: tl.constexpr, W8: tl.constexpr, ROTATE: tl.constexpr):
    group = tl.program_id(0) * 8 + tl.arange(0, 8)
    lane = tl.arange(0, 64)
    idx = group[:, None] * 64 + lane[None, :]
    s = tl.load(S + group).to(tl.float32)
    if W8:
        value = tl.load(Q + idx).to(tl.float32)
    else:
        byte = tl.load(Q + idx // 2).to(tl.int32)
        code = (byte >> ((lane[None, :] & 1) * 4)) & 15
        value = tl.load(LUT + code).to(tl.float32)
    y = (value * s[:, None]).to(tl.float16).to(tl.float32)
    if ROTATE:
        for h in tl.static_range(6):
            bit = 1 << h
            pair = tl.gather(y, tl.broadcast_to((lane ^ bit)[None, :], (8, 64)), 1)
            y = tl.where((lane[None, :] & bit) == 0, y, -y) + pair
        y *= 0.125 * tl.load(D + idx % K).to(tl.float32)
    tl.store(W + idx, y)


@triton.jit
def _row(W, LUT, Q, S, K: tl.constexpr, BLOCK: tl.constexpr, NORMAL: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    x = tl.load(W + row * K + lane, mask=lane < K, other=0.0).to(tl.float32)
    if NORMAL:
        best_scale = tl.max(tl.abs(x), 0).to(tl.float16).to(tl.float32)
    else:
        rms = tl.sqrt(tl.sum(x * x, 0) / K)
        best = tl.full((), float("inf"), tl.float32)
        best_scale = tl.full((), 0.0, tl.float32)
        for t in range(17):
            factor = tl.where(t == 0, 16, tl.where(t < 7, t + 9, t + 10))
            scale = (rms * (factor * (1.0 / 16))).to(tl.float16).to(tl.float32)
            for _ in tl.static_range(3):
                ids = _nearest(tl.div_rn(x, tl.maximum(scale, 1.0e-8)), LUT)
                c = tl.where(lane < K, tl.load(LUT + ids).to(tl.float32), 0.0)
                scale = (
                    tl.div_rn(tl.sum(x * c, 0), tl.sum(c * c, 0))
                    .to(tl.float16)
                    .to(tl.float32)
                )
            ids = _nearest(tl.div_rn(x, tl.maximum(scale, 1.0e-8)), LUT)
            c = tl.where(lane < K, tl.load(LUT + ids).to(tl.float32), 0.0)
            e = x - (c * scale).to(tl.float16).to(tl.float32)
            loss = tl.sum(e * e, 0)
            best_scale = tl.where(loss < best, scale, best_scale)
            best = tl.minimum(best, loss)
    idx = _nearest(tl.div_rn(x, tl.maximum(best_scale, 1.0e-8)), LUT)
    lo, hi = tl.split(tl.reshape(idx, (BLOCK // 2, 2)))
    j = tl.arange(0, BLOCK // 2)
    tl.store(Q + row * (K // 2) + j, lo | (hi << 4), mask=j < K // 2)
    tl.store(S + row, best_scale)


def row_pack(w, lut, normal):
    n, k = w.shape
    check(k % 64 == 0 and w.is_contiguous(), "row shape")
    data = torch.empty(n, k // 2, device="cuda", dtype=torch.uint8)
    scale = torch.empty(n, 1, device="cuda", dtype=torch.half)
    _row[(n,)](
        w,
        lut,
        data,
        scale,
        k,
        triton.next_power_of_2(k),
        normal,
        num_warps=8,
        enable_fp_fusion=False,
    )
    check(scale.isfinite().all().item(), "row scale")
    return data, scale


def adaptive(w, seed, scale, row):
    if row:
        sign = signvec(w.size(1), seed)
        z = rotate(w.float() * scale * sign, had())
        lut = fit(z)
        q, s = row_pack(z, lut, False)
        return q, s, sign.float() / scale, lut.float()
    (q, s, sign, lut), _ = encode(w.float() * scale, seed)
    # The input transform already multiplies by the random sign.
    return q, s, sign / scale, lut


def expanded(parts, dtype):
    q, s, d, lut = parts
    k = q.shape[1] * 2
    if s.shape[1] == 1:
        s = s.expand(-1, k // 64).contiguous()
    out = torch.empty((q.shape[0], k), device="cuda", dtype=dtype)
    _expand[(s.numel() // 8,)](q, s, d, lut, out, k, False, True)
    return out
