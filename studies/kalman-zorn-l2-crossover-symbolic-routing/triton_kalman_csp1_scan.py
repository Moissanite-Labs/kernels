"""Scalar channels [B,L,H], quaternions [B,L,H,4], scalar first.

Two forward and two reverse scans. Long scans use independent tiles, a
parallel scan of their summaries and parallel application of the carries.
Stability domain: 1/32 <= rho <= 1, 2**-20 <= Q,R <= 2**10.
"""
import os
from contextlib import nullcontext
import torch
import triton
import triton.language as tl
from triton_csp1_scan import (conj, hamilton, csp1_scan_ref, diag_scan_ref,
                              _affine, _mul, _read, _write, _scalar_affine)

EPS, TILE = 1.e-6, 128


def adjoint(m, probe, eps=EPS):
    return hamilton(hamilton(m, probe), conj(m)) / (m.square().sum(-1, True) + eps)


def so4(left, probe, right):
    """Spin(4) pair of unit quaternions. Simultaneous sign reversal is invisible."""
    return hamilton(hamilton(left, probe), conj(right))


def _normalize(mat):
    exponent = torch.frexp(mat.detach().amax(-1, keepdim=True)).exponent
    return torch.ldexp(mat, 1-exponent)


def projective(early, late):
    a, b, c, d = early.unbind(-1)
    e, f, g, h = late.unbind(-1)
    return _normalize(torch.stack((e*a+f*c, e*b+f*d, g*a+h*c, g*b+h*d), -1))


def _tree(m):
    n = m.size(1)
    if n == 1:
        return m
    odd = _tree(projective(m[:, :n-1:2], m[:, 1::2]))
    even = torch.cat((m[:, :1], projective(odd[:, :(n-1)//2], m[:, 2::2])), 1)
    y = torch.stack((even[:, :n//2], odd), 2).flatten(1, 2)
    return torch.cat((y, even[:, -1:]), 1) if n % 2 else y


def previous(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)


def riccati_ref(rho, q, r):
    f = rho.square()
    mat = _tree(_normalize(torch.stack((r*f, r*q, f, q+r), -1)))
    p = mat[..., 1] / mat[..., 3]
    v = f*previous(p) + q
    return p, v/(v+r)


def kalman_ref(rho, q, r, u, z, probe=None):
    p, beta = riccati_ref(rho, q, r)
    keep = r / (rho.square()*previous(p) + q + r)
    m = csp1_scan_ref((rho*keep)[..., None]*u, beta[..., None]*z)
    return (m if probe is None else adjoint(m, probe)), p, beta


def analytic_vjp(rho, q, r, u, z, probe, dy, dp, dbeta):
    """Analytic reverse recurrences including both auxiliary outputs."""
    m, p, beta = kalman_ref(rho, q, r, u, z)
    before = previous(p)
    den = rho.square()*before + q + r
    keep = r/den
    a = (rho*keep)[..., None]*u
    dvect = ()
    if probe is not None:
        scale = m.square().sum(-1, True) + EPS
        dvect = (hamilton(hamilton(conj(m), dy), m)/scale,)
        dm = (hamilton(hamilton(dy, m), conj(probe))
              + hamilton(hamilton(conj(dy), m), probe)
              - 2*m*(dy*adjoint(m, probe)).sum(-1, True))/scale
    else:
        dm = dy

    def later(x):
        return previous(x.flip(1)).flip(1)

    lam = csp1_scan_ref(conj(later(a)).flip(1), dm.flip(1)).flip(1)
    last = previous(m)
    inner = (lam*hamilton(u, last)).sum(-1)
    gb = dbeta + (lam*z).sum(-1) - rho*inner
    du = (rho*keep)[..., None]*hamilton(lam, conj(last))
    dz = beta[..., None]*lam
    slope = later((rho*keep).square())
    bias = dp + later(rho.square()*keep*gb/den)
    gp = diag_scan_ref(slope.flip(1), bias.flip(1)).flip(1)
    dq = keep.square()*gp + keep*gb/den
    dr = beta.square()*gp - beta*gb/den
    return (keep*inner + 2*rho*before*dq, dq, dr, du, dz, *dvect)


@triton.jit
def _norm(a, b, c, d):
    # Exact binary32 2**(-floor(log2(max))). Common multiplier cancels.
    high = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    bits = high.to(tl.int32, bitcast=True)
    s = (0x7f000000 - (bits & 0x7f800000)).to(tl.float32, bitcast=True)
    return a*s, b*s, c*s, d*s


@triton.jit
def _pgl(a, b, c, d, e, f, g, h):
    return _norm(e*a+f*c, e*b+f*d, g*a+h*c, g*b+h*d)


@triton.jit
def _scan_tuple(vals, K: tl.constexpr):
    if K == 4:
        return tl.associative_scan(vals, 0, _pgl)
    elif K == 8:
        return tl.associative_scan(vals, 0, _affine)
    else:
        return tl.associative_scan(vals, 0, _scalar_affine)


@triton.jit
def _save_tile(T, vals, i, live, K: tl.constexpr):
    for k in tl.static_range(K):
        tl.store(T+i*K+k, vals[k], live)


@triton.jit
def _load_tile(T, i, live, K: tl.constexpr):
    vals = ()
    for k in tl.static_range(K):
        vals += (tl.load(T+i*K+k, live, 1. if K == 4 and (k == 0 or k == 3) else 0.),)
    return vals


@triton.jit
def _spine(T, S, L, K: tl.constexpr, C: tl.constexpr):
    """Only complete tiles preceding a later tile contribute a carry."""
    stream = tl.program_id(0)
    tile = tl.arange(0, C)
    count = (L-1)//C
    i = stream*L + (tile+1)*C - 1
    vals = _load_tile(T, i, tile < count, K)
    out = _scan_tuple(vals, K)
    _save_tile(S, out, stream*count + tile, tile < count, K)


@triton.jit
def _resolve(T, S, stream, tile, i, live, L, K: tl.constexpr, C: tl.constexpr):
    vals = _load_tile(T, i, live, K)
    prior = _load_tile(S, stream*((L-1)//C)+tile-1, tile > 0, K)
    if K == 4:
        a, b, c, d = vals
        return (a*prior[1]+b*prior[3])/(c*prior[1]+d*prior[3])
    elif K == 8:
        w, x, y, z = _mul(vals[0], vals[1], vals[2], vals[3],
                          prior[4], prior[5], prior[6], prior[7])
        return w+vals[4], x+vals[5], y+vals[6], z+vals[7]
    else:
        return vals[0]*prior[1]+vals[1]


@triton.jit
def _locations(L, H: tl.constexpr, C: tl.constexpr, BACK: tl.constexpr):
    stream, tile = tl.program_id(0), tl.program_id(1)
    lane = tile*C + tl.arange(0, C)
    t = L-1-lane if BACK else lane
    pos = ((stream//H)*L+t)*H + stream%H
    return stream, tile, stream*L+lane, t, pos, lane < L


@triton.jit
def _variance(RHO, Q, R, P, T, S, L, H: tl.constexpr, C: tl.constexpr, PHASE: tl.constexpr):
    stream, tile, i, t, pos, live = _locations(L, H, C, False)
    if PHASE == 2:
        p = _resolve(T, S, stream, tile, i, live, L, 4, C)
    else:
        rho = tl.load(RHO+pos, live, 1.)
        q = tl.load(Q+pos, live, 1.)
        r = tl.load(R+pos, live, 1.)
        f = rho*rho
        vals = _scan_tuple(_norm(r*f, r*q, f, q+r), 4)
        if PHASE == 1:
            _save_tile(T, vals, i, live, 4)
            return
        p = vals[1]/vals[3]
    tl.store(P+pos, p, live)


@triton.jit
def _coeff(RHO, Q, R, P, pos, live, has_prev, H: tl.constexpr):
    rho = tl.load(RHO+pos, live, 0.)
    q = tl.load(Q+pos, live, 0.)
    r = tl.load(R+pos, live, 1.)
    last = tl.load(P+pos-H, live & has_prev, 0.)
    v = rho*rho*last+q
    inv = 1./(v+r)
    return rho, v*inv, r*inv, inv, last


@triton.jit
def _mean(RHO, Q, R, U, Z, V, P, BETA, M, Y, T, S, L,
          H: tl.constexpr, C: tl.constexpr, PHASE: tl.constexpr, EPSILON: tl.constexpr):
    stream, tile, i, t, pos, live = _locations(L, H, C, False)
    if PHASE == 2:
        w, x, y, z = _resolve(T, S, stream, tile, i, live, L, 8, C)
    else:
        rho, beta, keep, _, _ = _coeff(RHO, Q, R, P, pos, live, t > 0, H)
        tl.store(BETA+pos, beta, live)
        a = rho*keep
        u0, u1, u2, u3 = _read(U, pos*4, live)
        b0, b1, b2, b3 = _read(Z, pos*4, live)
        vals = _scan_tuple((a*u0, a*u1, a*u2, a*u3, beta*b0, beta*b1, beta*b2, beta*b3), 8)
        if PHASE == 1:
            _save_tile(T, vals, i, live, 8)
            return
        w, x, y, z = vals[4], vals[5], vals[6], vals[7]
    _write(M, pos*4, live, w, x, y, z)
    if V is not None:
        v0, v1, v2, v3 = _read(V, pos*4, live)
        s = 1./(w*w+x*x+y*y+z*z+EPSILON)
        a0, a1, a2, a3 = _mul(w, x, y, z, v0, v1, v2, v3)
        f, g, h, j = _mul(a0, a1, a2, a3, w, -x, -y, -z)
        _write(Y, pos*4, live, f*s, g*s, h*s, j*s)


@triton.jit
def _sandwich_vjp(M, V, Y, DY, DV, i, live, EPSILON: tl.constexpr):
    w, x, y, z = _read(M, i, live)
    v, a, b, c = _read(V, i, live)
    g, d, e, f = _read(DY, i, live)
    t, l, n, o = _read(Y, i, live)
    s = 1./(w*w+x*x+y*y+z*z+EPSILON)
    dot = 2.*(g*t+d*l+e*n+f*o)
    h, j, k, r = _mul(w, -x, -y, -z, g, d, e, f)
    p0, p1, p2, p3 = _mul(h, j, k, r, w, x, y, z)
    _write(DV, i, live, s*p0, s*p1, s*p2, s*p3)
    # conjugate(conj(m) * g) = conj(g) * m
    a0, a1, a2, a3 = _mul(h, -j, -k, -r, v, a, b, c)
    u0, u1, u2, u3 = _mul(g, d, e, f, w, x, y, z)
    b0, b1, b2, b3 = _mul(u0, u1, u2, u3, v, -a, -b, -c)
    return s*(a0+b0-w*dot), s*(a1+b1-x*dot), s*(a2+b2-y*dot), s*(a3+b3-z*dot)


@triton.jit
def _mean_back(RHO, Q, R, U, Z, V, P, M, Y, DY, DBETA, DRHO, DU, DZ, DV, GB, T, S, L,
               H: tl.constexpr, C: tl.constexpr, PHASE: tl.constexpr, EPSILON: tl.constexpr):
    stream, tile, i, t, pos, live = _locations(L, H, C, True)
    if PHASE == 2:
        w, x, y, z = _resolve(T, S, stream, tile, i, live, L, 8, C)
    else:
        nxt = live & (t+1 < L)
        rn, _, kn, _, _ = _coeff(RHO, Q, R, P, pos+H, nxt, t >= 0, H)
        a = rn*kn
        u0, u1, u2, u3 = _read(U, (pos+H)*4, nxt)
        if V is None:
            f, g, h, j = _read(DY, pos*4, live)
        else:
            f, g, h, j = _sandwich_vjp(M, V, Y, DY, DV, pos*4, live, EPSILON)
        vals = _scan_tuple((a*u0, -a*u1, -a*u2, -a*u3, f, g, h, j), 8)
        if PHASE == 1:
            _save_tile(T, vals, i, live, 8)
            return
        w, x, y, z = vals[4], vals[5], vals[6], vals[7]
    rho, beta, keep, _, _ = _coeff(RHO, Q, R, P, pos, live, t > 0, H)
    m0, m1, m2, m3 = _read(M, (pos-H)*4, live & (t > 0))
    d0, d1, d2, d3 = _mul(w, x, y, z, m0, -m1, -m2, -m3)
    mult = rho*keep
    _write(DU, pos*4, live, mult*d0, mult*d1, mult*d2, mult*d3)
    _write(DZ, pos*4, live, beta*w, beta*x, beta*y, beta*z)
    l0, l1, l2, l3 = _read(U, pos*4, live)
    inner = d0*l0+d1*l1+d2*l2+d3*l3
    tl.store(DRHO+pos, keep*inner, live)
    z0, z1, z2, z3 = _read(Z, pos*4, live)
    gb = w*z0+x*z1+y*z2+z*z3-rho*inner
    if DBETA is not None:
        gb += tl.load(DBETA+pos, live, 0.)
    tl.store(GB+pos, gb, live)


@triton.jit
def _variance_back(RHO, Q, R, P, DP, GB, DRHO, DQ, DR, T, S, L,
                   H: tl.constexpr, C: tl.constexpr, PHASE: tl.constexpr):
    stream, tile, i, t, pos, live = _locations(L, H, C, True)
    if PHASE == 2:
        gp = _resolve(T, S, stream, tile, i, live, L, 2, C)
    else:
        nxt = live & (t+1 < L)
        rn, _, kn, invn, _ = _coeff(RHO, Q, R, P, pos+H, nxt, t >= 0, H)
        gbn = tl.load(GB+pos+H, nxt, 0.)
        bias = rn*rn*kn*invn*gbn
        if DP is not None:
            bias += tl.load(DP+pos, live, 0.)
        vals = _scan_tuple((rn*rn*kn*kn, bias), 2)
        if PHASE == 1:
            _save_tile(T, vals, i, live, 2)
            return
        gp = vals[1]
    rho, beta, keep, inv, last = _coeff(RHO, Q, R, P, pos, live, t > 0, H)
    gb = tl.load(GB+pos, live, 0.)
    dq = keep*(keep*gp+inv*gb)
    tl.store(DQ+pos, dq, live)
    tl.store(DR+pos, beta*(beta*gp-inv*gb), live)
    local = tl.load(DRHO+pos, live, 0.)
    tl.store(DRHO+pos, local+2.*rho*last*dq, live)


def _launch(fn, k, *args):
    rho = args[0]
    b, n, h = rho.shape
    c = TILE
    if n > c*c or rho.numel() >= 2**28:
        raise ValueError('CUDA tree requires <= 16384 steps and 32-bit scratch offsets')
    grid = (b*h, triton.cdiv(n, c))
    opts = dict(num_warps=4, enable_fp_fusion=False)
    if k == 8:
        opts.update(EPSILON=EPS)
    if n <= c:
        fn[grid](*args, None, None, n, h, c, 0, **opts)
    else:
        tile = rho.new_empty((b*h, n, k))
        spine = rho.new_empty((b*h, (n-1)//c, k))
        fn[grid](*args, tile, spine, n, h, c, 1, **opts)
        _spine[(b*h,)](tile, spine, n, k, c, num_warps=4, enable_fp_fusion=False)
        fn[grid](*args, tile, spine, n, h, c, 2, **opts)


class _Observer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, q, r, u, z, probe):
        ctx.set_materialize_grads(False)
        p, beta, m = torch.empty_like(rho), torch.empty_like(rho), torch.empty_like(z)
        y = m if probe is None else torch.empty_like(m)
        _launch(_variance, 4, rho, q, r, p)
        _launch(_mean, 8, rho, q, r, u, z, probe, p, beta, m, y)
        ctx.save_for_backward(rho, q, r, u, z, probe, p, m, y)
        return y, p, beta

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dp, dbeta):
        rho, q, r, u, z, v, p, m, y = ctx.saved_tensors
        with torch.cuda.device(rho.device) if rho.is_cuda else nullcontext():
            dy = torch.zeros_like(y) if dy is None else dy.contiguous()
            drho, dq, dr, gb = (torch.empty_like(rho) for _ in range(4))
            du, dz = torch.empty_like(u), torch.empty_like(z)
            dv = None if v is None else torch.empty_like(v)
            _launch(_mean_back, 8, rho, q, r, u, z, v, p, m, y, dy,
                    None if dbeta is None else dbeta.contiguous(), drho, du, dz, dv, gb)
            _launch(_variance_back, 2, rho, q, r, p, None if dp is None else dp.contiguous(),
                    gb, drho, dq, dr)
        return drho, dq, dr, du, dz, dv


def kalman_scan(rho, q, r, u, z, probe=None):
    """Return (state or adjoint, p, beta). Zero initial state and covariance."""
    if rho.ndim != 3 or min(rho.shape) < 1 or rho.dtype not in (torch.float32, torch.float64):
        raise ValueError('expected nonempty FP32/FP64 [B,L,H]')
    xs = (rho, q, r, u, z) + (() if probe is None else (probe,))
    for i, x in enumerate(xs):
        shape = rho.shape if i < 3 else (*rho.shape, 4)
        if x.shape != shape or x.dtype != rho.dtype or x.device != rho.device:
            raise ValueError('incompatible observer channels')
    if rho.device.type == 'cpu':
        return kalman_ref(*xs)
    if not rho.is_cuda or rho.dtype != torch.float32 or os.getenv('TRITON_INTERPRET') == '1':
        raise ValueError('live fused execution requires compiled CUDA FP32')
    with torch.cuda.device(rho.device):
        return _Observer.apply(*(x.contiguous() for x in xs), *((None,) if probe is None else ()))
