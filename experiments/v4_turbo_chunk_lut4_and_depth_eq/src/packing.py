"""Group scale fitting and single-vector dispatch."""

import os
import ctypes as ct
import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl
from data import check
from functools import lru_cache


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


def had():
    h = torch.ones(1, 1)
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return (h / 8).cuda()


def rotate(w, h):
    return (w.reshape(-1, 64) @ h).reshape(w.shape)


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


NF = [
    -1.0,
    -0.696192801,
    -0.52507305,
    -0.394917488,
    -0.28444138,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.722956836,
    1.0,
]
POS = [
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
]
GAUSS = [-v for v in reversed(POS)] + POS


@triton.jit
def _normal(W, LUT, Q, S):
    g = tl.program_id(0) * 8 + tl.arange(0, 8)
    w = tl.load(W + g[:, None] * 64 + tl.arange(0, 64)[None, :])
    scale = tl.max(tl.abs(w), 1).to(tl.float16).to(tl.float32)
    ids = _nearest(tl.div_rn(w, tl.maximum(scale[:, None], 1.0e-8)), LUT)
    lo, hi = tl.split(tl.reshape(ids, (8, 32, 2)))
    tl.store(Q + g[:, None] * 32 + tl.arange(0, 32)[None, :], lo | (hi << 4))
    tl.store(S + g, scale)


def compress(w, rms, alpha, seed, levels, h, multi):
    n, k = w.shape
    nf = seed is None
    lut = torch.tensor(NF if nf else levels, dtype=torch.float16, device="cuda")
    if not nf:
        power = rms.cuda().float().clamp_min(1.0e-6).pow(alpha)
        # Geometric centering removes an arbitrary global scale.
        power = (power / power.log().mean().exp()).clamp(1 / 128, 128)
        sign = (
            torch.randint(0, 2, (k,), generator=torch.Generator().manual_seed(seed)) * 2
            - 1
        ).cuda()
        diag = (sign / power).half()
    q = torch.empty((n, k // 2), dtype=torch.uint8)
    s = torch.empty((n, k // 64), dtype=torch.float16)
    for i in range(0, n, 2048):
        x = w[i : i + 2048].cuda().float()
        a = torch.empty_like(q[i : i + 2048], device="cuda")
        b = torch.empty_like(s[i : i + 2048], device="cuda")
        grid = (b.numel() // 8,)
        if nf:
            _normal[grid](x, lut, a, b, enable_fp_fusion=False)
        else:
            z = rotate(x * power * sign, h)
            if multi:
                e = torch.empty((b.numel(), 2), device="cuda")
                _search[grid](z, lut, a, b, e, enable_fp_fusion=False)
            else:
                _pack[grid](z, lut, a, b, 3, enable_fp_fusion=False)
        q[i : i + len(a)].copy_(a)
        s[i : i + len(b)].copy_(b)
    check(s.isfinite().all().item(), "scales")
    return q, s, None if nf else diag.cpu(), lut.cpu()


@lru_cache(None)
def kernel():
    launch = ct.CDLL(os.environ["NATIVE_LIB"]).launch
    launch.argtypes = [ct.c_void_p] * 6 + [
        ct.c_size_t,
        ct.c_size_t,
        ct.c_int,
        ct.c_void_p,
    ]
    launch.restype = ct.c_int
    return launch


class Linear(nn.Module):
    def __init__(self, parts, bias, expand, resident):
        super().__init__()
        q, s, d, lut = parts
        self.parts = tuple(x.cuda() if resident and x is not None else x for x in parts)
        self.bias = bias
        self.expand = expand
        self.mode = 2 if q.dtype == torch.int8 else (4 if d is None else 0)
        self.n, self.k = len(q), s.shape[1] * 64
        self.register_buffer(
            "weight", torch.empty(0, device="cuda", dtype=torch.bfloat16)
        )

    def forward(self, x):
        q, s, d, lut = (t.cuda() if t is not None else None for t in self.parts)
        if x.numel() == self.k:
            x = x.contiguous()
            y = x.new_empty((*x.shape[:-1], self.n))
            rc = kernel()(
                *(
                    t.data_ptr() if t is not None else None
                    for t in (x, d, q, s, lut, y)
                ),
                self.n,
                self.k,
                self.mode,
                torch.cuda.current_stream().cuda_stream,
            )
            check(rc == 0, "projection launch")
        else:
            outs = []
            tile = 2048 if self.k >= 14336 and self.parts[0].is_cuda else 8192
            for i in range(0, self.n, tile):
                w = self.expand(q[i : i + tile], s[i : i + tile], d, lut, x.dtype)
                outs.append(F.linear(x, w))
                del w
            y = outs[0] if len(outs) == 1 else torch.cat(outs, -1)
        return y if self.bias is None else y + self.bias
