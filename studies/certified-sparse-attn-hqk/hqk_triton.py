"""Packed affine INT4 screen fused with conditional BF16 K/V attention, SM86."""
import math

import torch
import triton
import triton.language as tl

from triton_aabb_csd_attn import _witness, _merge, _values


@triton.jit
def _rotate_query(Q, HD, Y, Q8, QN):
    h = tl.program_id(0)
    i = tl.arange(0, 64)
    q0 = tl.load(Q + h*128 + i).to(tl.float32)
    q1 = tl.load(Q + h*128 + 64 + i).to(tl.float32)
    ix = i[:, None]*64+i[None, :]
    a = tl.sum(tl.load(HD + ix) * q0[:, None], 0)
    b = tl.sum(tl.load(HD + 4096 + ix) * q1[:, None], 0)
    tl.store(Y + h*128 + i, a)
    tl.store(Y + h*128 + 64 + i, b)
    j = tl.arange(0, 8)
    tl.store(Q8 + h*16 + j, tl.sqrt(tl.sum(tl.reshape(a*a, (8, 8)), 1)))
    tl.store(Q8 + h*16 + 8 + j, tl.sqrt(tl.sum(tl.reshape(b*b, (8, 8)), 1)))
    tl.store(QN + h, tl.sqrt(tl.sum(q0*q0 + q1*q1, 0)))


@triton.jit
def _fused(Q, K, V, Pack, Meta, R, Y, Q8, QN, Lower, Upper, LogCost, Drop,
           Part, Top, Mass, T: tl.constexpr, G: tl.constexpr, S: tl.constexpr,
           LIMIT: tl.constexpr, ONLY_SCREEN: tl.constexpr):
    h, s = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 128)
    i = tl.arange(0, 64)
    j = tl.arange(0, 16)
    q = tl.load(Q + h*128 + d).to(tl.float32)
    a = tl.load(Y + h*128 + i)
    b = tl.load(Y + h*128 + 64 + i)
    q8 = tl.load(Q8 + h*16 + j)
    qn = tl.load(QN + h)
    lb = tl.load(Lower + h)
    acc = tl.full((128,), 0., tl.float32)
    mass = 0.
    top = -float("inf")
    for block in range(s, T//16, S):
        t = (h//G)*T + block*16 + j
        # One byte stores two codes, one from each 64-coordinate group.
        code = tl.load(Pack + t[:, None]*64 + i[None, :]).to(tl.int32)
        scale0 = tl.load(Meta + t*5)
        scale1 = tl.load(Meta + t*5 + 1)
        min0 = tl.load(Meta + t*5 + 2)
        min1 = tl.load(Meta + t*5 + 3)
        kn = tl.load(Meta + t*5 + 4)
        k0 = (code & 15).to(tl.float32)*scale0[:, None] + min0[:, None]
        k1 = (code >> 4).to(tl.float32)*scale1[:, None] + min1[:, None]
        center = tl.sum(a[None, :]*k0 + b[None, :]*k1, 1)
        r = tl.load(R + t[:, None]*16 + j[None, :])
        radius = tl.sum(r*q8[None, :], 1)
        u = (center + radius + 0.0001*qn*kn)*0.08838834764831845 + 0.0001
        peak = tl.max(u, 0)
        cost = peak + tl.log(tl.sum(tl.exp(u - peak), 0))
        skip = (block > 0) & (block < T//16-8) & ((cost - lb) < LIMIT)
        off = h*(T//16) + block
        tl.store(Upper + off, peak)
        tl.store(LogCost + off, cost)
        if not ONLY_SCREEN:
            tl.store(Drop + off, skip)
            if not skip:
                idx = t[:, None]*128 + d[None, :]
                keys = tl.load(K + idx).to(tl.float32)
                vals = tl.load(V + idx).to(tl.float32)
                scores = tl.sum(keys*q[None, :], 1)*0.08838834764831845
                hi = tl.maximum(top, tl.max(scores, 0))
                w = tl.exp(scores-hi)
                alpha = tl.exp(top-hi)
                acc = acc*alpha + tl.sum(w[:, None]*vals, 0)
                mass = mass*alpha + tl.sum(w, 0)
                top = hi
    if not ONLY_SCREEN:
        z = h*S+s
        tl.store(Part + z*128 + d, acc)
        tl.store(Top + z, top)
        tl.store(Mass + z, mass)


@triton.jit
def _anchors(Q, K, Cost, Anchor, LogA, T: tl.constexpr, G: tl.constexpr):
    # Select 32 disjoint witnesses from interleaved eligible block lists.
    h, r = tl.program_id(0), tl.program_id(1)
    j = r + 32*tl.arange(0, T//512)
    prices = tl.load(Cost + h*(T//16) + j)
    i = tl.argmax(tl.where((j > 0) & (j < T//16-8), prices, -float("inf")), 0)
    block = r + i*32
    tl.store(Anchor + h*32 + r, block)
    d = tl.arange(0, 128)
    t = (h//G)*T + block*16 + tl.arange(0, 16)
    q = tl.load(Q + h*128 + d).to(tl.float32)
    k = tl.load(K + t[:, None]*128 + d[None, :]).to(tl.float32)
    terms = k*q[None, :]*0.08838834764831845
    score = tl.sum(terms, 1) - 0.00005*(1 + tl.sum(tl.abs(terms), 1))
    p = tl.max(score, 0)
    z = p + tl.log(tl.sum(tl.exp(score - p), 0))
    tl.store(LogA + h*32 + r, z - 0.000005*(1 + tl.abs(p)))


@triton.jit
def _sorted(Cost, Lower, Anchor, LogA, Mask, Index, Count, M: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, M)
    a = tl.load(LogA + h*32 + tl.arange(0, 32))
    prev = tl.load(Lower + h)
    p = tl.maximum(prev, tl.max(a, 0))
    lb = p + tl.log(tl.exp(prev-p) + tl.sum(tl.exp(a-p), 0)) - 0.000005*(1+tl.abs(p))
    tl.store(Lower + h, lb)
    anchor = tl.load(Anchor + h*32 + j%32)
    allow = (j != anchor) & (j > 0) & (j < M-8)
    logcost = tl.load(Cost + h*M + j)
    cost = tl.where(allow, tl.exp(tl.maximum(logcost-lb, -70.)), float("inf"))
    order = tl.sort(cost)
    cutoff = tl.min(tl.where(tl.cumsum(order, 0) > 0.0099, order, float("inf")), 0)
    proposed = cost < cutoff
    drop = proposed & (tl.sum(tl.where(proposed, cost, 0.), 0) <= 0.0099)
    tl.store(Mask + h*M + j, drop)
    pos = tl.cumsum((~drop).to(tl.int32), 0)-1
    tl.store(Index + h*M + pos, j, ~drop)
    tl.store(Count + h, tl.sum((~drop).to(tl.int32), 0))


class HQK:
    def __init__(self, k, v, heads, hd, sorted_mode=False):
        if k.shape != v.shape or k.shape[:2] != (1, 2) or k.shape[-1] != 128 or k.size(2) not in (16384, 32768):
            raise ValueError("expected a full 16K or 32K replay")
        if not k.is_contiguous() or not v.is_contiguous() or k.dtype != v.dtype or k.dtype != torch.bfloat16:
            raise ValueError("expected BF16 contiguous KV")
        self.k, self.v, self.hd = k, v, hd
        self.h, self.g, self.t, self.s = heads, heads//2, k.size(2), 128
        # Static cache initialization. Compute radii against the actual stored parameters.
        x = torch.bmm(k.reshape(-1, 2, 64).transpose(0, 1).double(), hd.double()).transpose(0, 1)
        low, high = x.amin(2), x.amax(2)
        scales = ((high-low)/15).float()
        mins = low.float()
        codes = ((x-mins[..., None]) / torch.where(scales > 0, scales, 1.)[..., None]).round().clamp(0, 15)
        rep = codes*scales.double()[..., None] + mins.double()[..., None]
        self.r = ((x-rep).reshape(-1, 16, 8).norm(dim=-1)*1.00001 + 1e-10).float().contiguous()
        c = codes.byte()
        self.packed = (c[:, 0] | (c[:, 1] << 4)).contiguous()
        self.meta = torch.cat((scales, mins, x.reshape(-1, 128).norm(dim=1, keepdim=True).float()), 1)

        def buf(*dims, dtype=torch.float32):
            return torch.empty(*dims, dtype=dtype, device=k.device)
        self.y, self.q8, self.qn = buf(heads, 128), buf(heads, 16), buf(heads)
        self.sorted_mode = sorted_mode
        if sorted_mode:
            self.anchor = buf(heads, 32, dtype=torch.int32)
            self.loga = buf(heads, 32)
            self.index = buf(heads, self.t//16, dtype=torch.int32)
            self.count = buf(heads, dtype=torch.int32)
        self.lb = buf(heads)
        self.upper, self.cost = [buf(heads, self.t//16) for _ in range(2)]
        self.drop = buf(heads, self.t//16, dtype=torch.bool)
        self.part = buf(heads, self.s, 128)
        self.top, self.mass = [buf(heads, self.s) for _ in range(2)]
        self.out = buf(1, heads, 1, 128)

    def decode(self, q):
        h, g, t, s = self.h, self.g, self.t, self.s
        _rotate_query[(h,)](q, self.hd, self.y, self.q8, self.qn)
        _witness[(h,)](q, self.k, self.meta, self.lb, t, t, t//16, g, 128, num_warps=8)
        _fused[(h, s)](q, self.k, self.v, self.packed, self.meta, self.r, self.y, self.q8, self.qn,
                       self.lb, self.upper, self.cost, self.drop, self.part, self.top, self.mass,
                       t, g, s, math.log(.0099/(t//16-9)), self.sorted_mode, num_warps=4, num_stages=1)
        if self.sorted_mode:
            _anchors[(h, 32)](q, self.k, self.cost, self.anchor, self.loga, t, g)
            _sorted[(h,)](self.cost, self.lb, self.anchor, self.loga, self.drop, self.index, self.count,
                           t//16, num_warps=4)
            _values[(h, s)](q, self.k, self.v, self.cost, self.index, self.count, self.part,
                              self.top, self.mass, t, t, t//16, g, 128, s, True, num_stages=2)
        _merge[(h,)](self.part, self.top, self.mass, self.out, 128, s)
        return self.out
