"""Inference adapters for Door 30. One cache per linear continuation chain.

Each RoPE step writes the first unused slot. Keep distinct caches for
divergent prefixes. All state, rates, diagnostics and recurrence are FP32.
"""
from contextlib import nullcontext
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import triton.language as tl

from door30_models import D, HEADS, ByteModel, WordModel, ADJ, ROPE, DIAG, unit
from triton_csp1_scan import _mul, _read, _write, hamilton, conj, diag_scan
import triton_kalman_csp1_scan as k

RESERVE = 64


class Cache(NamedTuple):
    n: int
    layers: tuple
    owner: int
    angles: tuple

    def nbytes(self):
        return sum(t.nbytes for group in (*self.layers, self.angles) for t in group)


@triton.jit
def _step(X, M0, P0, M, P, Y, BETA, NIS, H: tl.constexpr, EPSILON: tl.constexpr):
    """One batch row per warp. X contains the 15H projected features, bias included."""
    row = tl.program_id(0)
    j = tl.arange(0, H)
    pos = row*H+j
    live = j < H
    off = row*(15*H)
    a, b, c, d = _read(X, off+4*j, live)
    length = tl.sqrt(a*a+b*b+c*c+d*d)
    safe = tl.where(length == 0., 1., length)
    u = tl.where(length == 0., 1., a/safe)
    i, t, l = b/safe, c/safe, d/safe
    z0, z1, z2, z3 = _read(X, off+4*H+4*j, live)
    h0, h1, h2, h3 = _read(M0, 4*pos, live)
    e, f, g, h = _mul(u, i, t, l, h0, h1, h2, h3)
    rho = 0.05+0.95*tl.sigmoid(tl.load(X+off+12*H+j))
    q = 0.01+tl.sigmoid(tl.load(X+off+13*H+j))
    r = 0.01+tl.sigmoid(tl.load(X+off+14*H+j))
    v = rho*rho*tl.load(P0+pos)+q
    inv = 1./(v+r)
    beta = v*inv
    keep = r*inv
    tl.store(P+pos, r*beta)
    if NIS is not None:
        tl.store(BETA+pos, beta)
        s0, s1, s2, s3 = z0-rho*e, z1-rho*f, z2-rho*g, z3-rho*h
        tl.store(NIS+pos, (s0*s0+s1*s1+s2*s2+s3*s3)*inv)
    alpha = rho*keep
    w, x, y, z = alpha*e+beta*z0, alpha*f+beta*z1, alpha*g+beta*z2, alpha*h+beta*z3
    _write(M, 4*pos, live, w, x, y, z)
    v0, v1, v2, v3 = _read(X, off+8*H+4*j, live)
    scale = 1./(w*w+x*x+y*y+z*z+EPSILON)
    r0, r1, r2, r3 = _mul(w, x, y, z, v0, v1, v2, v3)
    t0, t1, t2, t3 = _mul(r0, r1, r2, r3, w, -x, -y, -z)
    _write(Y, 4*pos, live, t0*scale, t1*scale, t2*scale, t3*scale)


def _channels(x):
    a, b, v, rates = x.split((D, D, D, 3*HEADS), -1)
    rho, q, r = rates.sigmoid().chunk(3, -1)
    return (.05+.95*rho, q+.01, r+.01, unit(a.unflatten(-1, (HEADS, 4))),
            b.unflatten(-1, (HEADS, 4)), v.unflatten(-1, (HEADS, 4)))


def _summary(nis, p, beta):
    return dict(nis=nis.mean(-1), p=p.mean(-1), beta=beta.mean(-1))


def _one_ref(x, m0, p0, report):
    rho, q, r, u, z, probe = _channels(x[:, 0])
    v = rho.square()*p0+q
    beta = v/(v+r)
    p = r*beta
    prior = rho[..., None]*hamilton(u, m0)
    m = (r/(v+r))[..., None]*prior+beta[..., None]*z
    stats = _summary((z-prior).square().sum(-1)/(v+r), p, beta) if report else None
    return k.adjoint(m, probe).unsqueeze(1), (m, p), stats


def _one_fused(x, m0, p0, report):
    if x.shape != (len(m0), 1, 15*HEADS) or x.dtype != torch.float32:
        raise ValueError('expected FP32 fused decode projection [B,1,15*HEADS]')
    m, p = torch.empty_like(m0), torch.empty_like(p0)
    y = torch.empty_like(m)
    beta = torch.empty_like(p) if report else None
    nis = torch.empty_like(p) if report else None
    _step[(len(x),)](x.contiguous(), m0, p0, m, p, y, beta, nis, HEADS, k.EPS,
                     num_warps=1, enable_fp_fusion=False)
    return y.unsqueeze(1), (m, p), _summary(nis, p, beta) if report else None


def _tiled(rho, q, r, u, z, probe):
    """Same calls as _Observer.forward, retaining its pre-readout mean."""
    rho, q, r, u, z, probe = (t.contiguous() for t in (rho, q, r, u, z, probe))
    p, beta = torch.empty_like(rho), torch.empty_like(rho)
    m, y = torch.empty_like(z), torch.empty_like(z)
    k._launch(k._variance, 4, rho, q, r, p)
    k._launch(k._mean, 8, rho, q, r, u, z, probe, p, beta, m, y)
    return y, p, beta, m


def _initial(x, report):
    rho, q, r, u, z, probe = _channels(x)
    if x.is_cuda:
        y, p, beta, m = _tiled(rho, q, r, u, z, probe)
    else:
        m, p, beta = k.kalman_ref(rho, q, r, u, z)
        y = k.adjoint(m, probe)
    stats = None
    if report:
        p0 = p[:, -2] if x.size(1) > 1 else torch.zeros_like(p[:, 0])
        m0 = m[:, -2] if x.size(1) > 1 else torch.zeros_like(m[:, 0])
        innovation = z[:, -1]-rho[:, -1, :, None]*hamilton(u[:, -1], m0)
        variance = rho[:, -1].square()*p0+q[:, -1]+r[:, -1]
        stats = _summary(innovation.square().sum(-1)/variance, p[:, -1], beta[:, -1])
    # A final-row view would keep the full prefill allocation alive even at B=1.
    state = tuple(t[:, -1].clone(memory_format=torch.contiguous_format) for t in (m, p))
    return y, state, stats


def _angles(x, n):
    f = 10000.**(-torch.arange(0, 16, 2, device=x.device, dtype=x.dtype)/16)
    phase = torch.outer(torch.arange(n, device=x.device, dtype=x.dtype), f)
    return phase.cos(), phase.sin()


def _rope_mix(block, t, prev, start, angles):
    stop = start+t.size(1)
    c, s = (z[start:stop] for z in angles)

    def rotate(x):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a*c-b*s, b*c+a*s), -1).flatten(-2)

    q, key, value = (v.unflatten(-1, (-1, 16)).transpose(1, 2)
                     for v in block.attention.qkv(t).chunk(3, -1))
    q, key = rotate(q), rotate(key)
    if prev is None or prev[0].size(-2) < stop:
        kv = tuple(v.new_empty((*v.shape[:2], len(angles[0]), 16)) for v in (key, value))
        if prev is not None:
            for dest, source in zip(kv, prev, strict=True):
                dest[:, :, :start].copy_(source[:, :, :start])
    else:
        kv = prev
    for dest, source in zip(kv, (key, value), strict=True):
        dest[:, :, start:stop].copy_(source)
    # A singleton continuation may attend to every cached key, including itself.
    backend = (sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])
               if t.is_cuda and prev is None else nullcontext())
    with backend:
        y = F.scaled_dot_product_attention(q, kv[0][:, :, :stop], kv[1][:, :, :stop],
                                           is_causal=prev is None)
    return block.attention.out(y.transpose(1, 2).flatten(-2)), kv


def _run(model, ids, prev):
    if ids.ndim != 2 or not min(ids.shape) or (prev is not None and ids.size(1) != 1):
        raise ValueError('expected [batch,length] or one next token per cache row')
    if prev is not None and (prev.owner != id(model) or prev.layers[0][0].size(0) != len(ids)):
        raise ValueError('wrong model or batch for this cache')
    arm = ADJ if isinstance(model, ByteModel) else model.arm
    if arm not in (ROPE, DIAG, ADJ):
        raise ValueError('unsupported byte arm')
    x = model.embed(ids)
    if x.dtype != torch.float32:
        raise TypeError('cached stream must be FP32')
    start = 0 if prev is None else prev.n
    stop = start+ids.size(1)
    angles = () if prev is None else prev.angles
    if arm == ROPE and (not angles or len(angles[0]) < stop):
        angles = _angles(x, stop+RESERVE)
    layers, stats = [], None
    for i, block in enumerate(model.blocks):
        old = prev.layers[i] if prev is not None else None
        if arm == ADJ:
            if not block.calibrated or block.attention is not None:
                raise ValueError('only calibrated attention-free observer supported')
            projected = block.inp(block.norm(x))
            report = i == len(model.blocks)-1
            if old is None:
                y, state, stats = _initial(projected, report)
            else:
                advance = _one_fused if x.is_cuda else _one_ref
                y, state, stats = advance(projected, *old, report)
            x = block.ff(x+block.out(y.flatten(-2)))
        else:
            t = block.norm1(x)
            if arm == ROPE:
                mix, state = _rope_mix(block, t, old, start, angles)
            else:
                a, b, g = block.inp(t).chunk(3, -1)
                h = diag_scan(a.sigmoid(), b) if old is None else a.sigmoid()*old[0]+b
                state = (h[:, -1:].clone(memory_format=torch.contiguous_format),)
                mix = block.out(h*g.sigmoid())
            x = x+mix
            a, b = block.up(block.norm2(x)).chunk(2, -1)
            x = x+block.down(F.silu(a)*b)
        layers.append(state)
    return model.output(model.norm(x[:, -1])), Cache(stop, tuple(layers), id(model), angles), stats


@torch.no_grad()
def prefill(model, ids):
    """Return next-byte logits [B,256], cache and top-layer final-token statistics."""
    return _run(model, ids, None)


@torch.no_grad()
def step(model, ids, cache):
    """Consume one more byte per row. Return the same tuple as prefill."""
    if not isinstance(cache, Cache):
        raise TypeError('expected a prefill cache')
    return _run(model, ids, cache)


@torch.no_grad()
def byte_diagnostics(model, ids):
    """Full logits and all posterior covariances and gains [B,L,depth,H]."""
    x, ps, bs = model.embed(ids), [], []
    for block in model.blocks:
        if block.attention is not None or not block.calibrated:
            raise ValueError('expected calibrated ADJ')
        y, p, beta = k.kalman_scan(*_channels(block.inp(block.norm(x))))
        x = block.ff(x+block.out(y.flatten(-2)))
        ps.append(p)
        bs.append(beta)
    return model.output(model.norm(x)), torch.stack(ps, -2), torch.stack(bs, -2)


@torch.no_grad()
def word_diagnostics(model, letters):
    """Door 30 WordModel.forward with both observer diagnostics exposed."""
    if not isinstance(model, WordModel) or model.attention is not None:
        raise ValueError('expected attention-free WordModel')
    x = model.embed(letters)
    z, gates = model.observe(model.encoder(x)).split((D, 3*HEADS), -1)
    z = unit(z.unflatten(-1, (HEADS, 4)))
    u = unit(model.transition(letters).unflatten(-1, (HEADS, 4)))
    a, b, c = gates.sigmoid().chunk(3, -1)
    first = (torch.arange(x.size(1), device=x.device) == 0)[None, :, None]
    rho = 1.-.0002*a
    q = torch.where(first, .5+b, (1.+b)*2.**-20)
    r = torch.where(first, (1.+c)*2.**-12, 2.+4.*c)
    frame = unit(model.frame)
    probe = frame.expand_as(u) if model.quotient else None
    y, p, beta = k.kalman_scan(rho, q, r, u, z, probe)
    y = y[:, -1]
    if not model.quotient:
        y = hamilton(y, conj(frame))
    return model.output(model.norm(y.flatten(-2))), p, beta
