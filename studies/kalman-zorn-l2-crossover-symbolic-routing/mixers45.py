"""Door 40 step generalized to many head tiles and sequential prefill."""
import torch
import torch.nn.functional as F
from contextlib import nullcontext
from torch.nn.attention import sdpa_kernel, SDPBackend
import triton
import triton.language as tl
from triton_csp1_scan import _mul, _read, _write
from triton_kalman_csp1_scan import kalman_ref


@triton.jit(do_not_specialize=['N'])
def _observer(X, M0, P0, M, P, Y, N, H: tl.constexpr, STEP: tl.constexpr):
    j = tl.program_id(0)*32 + tl.arange(0, 32)
    live = j < H
    w, x, y, z = _read(M0, 4*j, live)
    p = tl.load(P0+j)
    for timestep in range(1 if STEP else N):
        off = timestep*15*H
        a, b, c, d = _read(X, off+4*j, live)
        length = tl.sqrt(a*a+b*b+c*c+d*d)
        safe = tl.where(length == 0., 1., length)
        u = tl.where(length == 0., 1., a/safe)
        i, t, l = b/safe, c/safe, d/safe
        z0, z1, z2, z3 = _read(X, off+4*H+4*j, live)
        e, f, g, h = _mul(u, i, t, l, w, x, y, z)
        rho = 0.05+0.95*tl.sigmoid(tl.load(X+off+12*H+j))
        q = 0.01+tl.sigmoid(tl.load(X+off+13*H+j))
        r = 0.01+tl.sigmoid(tl.load(X+off+14*H+j))
        v = rho*rho*p+q
        inv = 1./(v+r)
        beta = v*inv
        keep = r*inv
        p = r*beta
        alpha = rho*keep
        w, x, y, z = alpha*e+beta*z0, alpha*f+beta*z1, alpha*g+beta*z2, alpha*h+beta*z3
        v0, v1, v2, v3 = _read(X, off+8*H+4*j, live)
        scale = 1./(w*w+x*x+y*y+z*z+1.e-6)
        r0, r1, r2, r3 = _mul(w, x, y, z, v0, v1, v2, v3)
        t0, t1, t2, t3 = _mul(r0, r1, r2, r3, w, -x, -y, -z)
        _write(Y, 4*(timestep*H+j), live, t0*scale, t1*scale, t2*scale, t3*scale)
    _write(M, 4*j, live, w, x, y, z)
    tl.store(P+j, p)


@triton.jit
def _rope_append(X, Angles, Query, K, V, D: tl.constexpr, CAP: tl.constexpr):
    # K,V are views starting at the next free slot of every head.
    head = tl.program_id(0)
    j = tl.arange(0, 32)
    co, si = tl.load(Angles+j), tl.load(Angles+j+32)
    a = head*64+2*j
    b = head*CAP*64+2*j
    x, y = tl.load(X+a).to(tl.float32), tl.load(X+a+1).to(tl.float32)
    tl.store(Query+a, co*x-si*y)
    tl.store(Query+a+1, co*y+si*x)
    x, y = tl.load(X+D+a).to(tl.float32), tl.load(X+D+a+1).to(tl.float32)
    tl.store(K+b, co*x-si*y)
    tl.store(K+b+1, co*y+si*x)
    tl.store(V+b, tl.load(X+2*D+a))
    tl.store(V+b+1, tl.load(X+2*D+a+1))


def zeros(d, device):
    return torch.zeros(d//4, 4, device=device), torch.zeros(d//4, device=device)


def advance(features, state):
    m, p = state
    n, h = len(features), len(p)
    out = torch.empty(n, h, 4, device=m.device)
    end = torch.empty_like(m), torch.empty_like(p)
    _observer[(h//32,)](features, m, p, *end, out, n, h, n == 1, num_warps=1,
                        enable_fp_fusion=False)
    return out.flatten(1), end


def reference(features, state, prefill):
    from triton_csp1_scan import hamilton
    from triton_kalman_csp1_scan import adjoint
    m, p = state
    h = len(p)
    a, z, probe, rates = features.split((4*h, 4*h, 4*h, 3*h), -1)
    a, z, probe = [arr.reshape(1, -1, h, 4) for arr in (a, z, probe)]
    mag = a.norm(dim=-1, keepdim=True)
    identity = torch.zeros_like(a)
    identity[..., 0] = 1
    u = torch.where(mag > 0, a/mag.clamp_min(1e-30), identity)
    f, q, r = rates[None].sigmoid().chunk(3, -1)
    rho, q, r = .05+.95*f, q+.01, r+.01
    if prefill:
        m, p, _ = kalman_ref(rho, q, r, u, z)
    else:
        v = rho.square()*p+q
        prior = rho[..., None]*hamilton(u, m)
        p = r*v/(v+r)
        m = (r[..., None]*prior+v[..., None]*z)/(v+r)[..., None]
    return adjoint(m, probe)[0].flatten(1), (m[0, -1].clone(), p[0, -1].clone())


def angles(capacity, device):
    phase = torch.outer(torch.arange(capacity, device=device),
                        10000.**(-torch.arange(0, 64, 2, device=device)/64))
    return torch.cat((phase.cos(), phase.sin()), -1)


def rotate(x, table):
    c, s = table.chunk(2, -1)
    a, b = x.float().reshape(*x.shape[:-1], 32, 2).unbind(-1)
    return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2).half()


def append(x, table, kv, pos):
    k, v = kv
    d, cap = x.size(-1)//3, k.size(1)
    query = x.new_empty((d//64, 1, 64))
    _rope_append[(d//64,)](x, table[pos], query, k[:, pos:], v[:, pos:], d, cap,
                            num_warps=1, enable_fp_fusion=False)
    return query


def attention(x, table, kv, pos, fast):
    k, v = kv
    stop = pos + len(x)
    if pos and fast:
        query = append(x, table, kv, pos)
    else:
        q, key, value = (a.reshape(len(x), -1, 64).transpose(0, 1) for a in x.chunk(3, -1))
        query = rotate(q, table[pos:stop])
        k[:, pos:stop].copy_(rotate(key, table[pos:stop]))
        v[:, pos:stop].copy_(value)
    backend = (sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])
               if x.is_cuda and pos == 0 else nullcontext())
    with backend:
        y = F.scaled_dot_product_attention(query[None], k[None, :, :stop], v[None, :, :stop],
                                           is_causal=(pos == 0))
    return y[0].transpose(0, 1).reshape(len(x), -1)
