"""Inclusive affine scans. Public layout is [batch, time, heads, 4].

One persistent program per independent stream. Within a chunk the lanes
compose maps in parallel. Only the action of the chunk summary on the
incoming state is needed across chunks. No global summary tape or atomics.
"""
import os

os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import torch
import triton
import triton.language as tl

CHUNK = 128


def hamilton(a, b):
    w, x, y, z = a.unbind(-1)
    u, i, j, k = b.unbind(-1)
    return torch.stack((w*u-x*i-y*j-z*k, w*i+x*u+y*k-z*j,
                        w*j-x*k+y*u+z*i, w*k+x*j-y*i+z*u), -1)


def conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def compose(a2, b2, a1, b1):
    """Return the affine map at time 2 composed after the map at time 1."""
    return hamilton(a2, a1), hamilton(a2, b1) + b2


def _validate(a, b, diagonal):
    if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
        raise ValueError("scan inputs must have identical shape, device and dtype")
    if a.ndim < 3 or min(a.shape) == 0 or not a.is_floating_point():
        raise ValueError("expected nonempty floating [B,L,...] tensors")
    if not diagonal and a.shape[-1] != 4:
        raise ValueError("quaternions have four coordinates")


def _prefix(a, b, mul):
    """Work-efficient pair reduction and reconstruction of skipped prefixes."""
    n = a.size(1)
    if n == 1:
        return b + 0*a  # keep the zero derivative w.r.t. a connected
    r = a[:, 1::2]
    odd = _prefix(mul(r, a[:, :n-1:2]), b[:, 1::2] + mul(r, b[:, :n-1:2]), mul)
    even = b[:, 2::2] + mul(a[:, 2::2], odd[:, :(n-1)//2])
    even = torch.cat((b[:, :1], even), 1)
    pairs = torch.stack((even[:, :n//2], odd), 2).flatten(1, 2)
    return torch.cat((pairs, even[:, -1:]), 1) if n % 2 else pairs


def csp1_scan_ref(a, b):
    """Differentiable pure PyTorch scan, initial state zero. Preserves FP64."""
    _validate(a, b, False)
    return _prefix(a, b, hamilton)


def diag_scan_ref(a, b):
    _validate(a, b, True)
    return _prefix(a, b, torch.mul)


def adjoint_ref(a, h, grad, diagonal=False):
    """Independent check of the two gradients used by the fused backward."""
    zero = torch.zeros_like(a[:, :1])
    shifted = torch.cat((a[:, 1:], zero), 1).flip(1)
    prev = torch.cat((zero, h[:, :-1]), 1)
    if diagonal:
        db = diag_scan_ref(shifted, grad.flip(1)).flip(1)
        return db * prev, db
    db = csp1_scan_ref(conj(shifted), grad.flip(1)).flip(1)
    return hamilton(db, conj(prev)), db


@triton.jit
def _mul(w, x, y, z, u, i, j, k):
    return (w*u-x*i-y*j-z*k, w*i+x*u+y*k-z*j,
            w*j-x*k+y*u+z*i, w*k+x*j-y*i+z*u)


@triton.jit
def _affine(aw, ax, ay, az, bw, bx, by, bz, cw, cx, cy, cz, dw, dx, dy, dz):
    # tl.associative_scan passes the earlier segment first.
    w, x, y, z = _mul(cw, cx, cy, cz, aw, ax, ay, az)
    u, i, j, k = _mul(cw, cx, cy, cz, bw, bx, by, bz)
    return w, x, y, z, u+dw, i+dx, j+dy, k+dz


@triton.jit
def _read(ptr, offset, mask):
    return (tl.load(ptr + offset, mask, 0.), tl.load(ptr + offset + 1, mask, 0.),
            tl.load(ptr + offset + 2, mask, 0.), tl.load(ptr + offset + 3, mask, 0.))


@triton.jit
def _write(ptr, offset, mask, w, x, y, z):
    tl.store(ptr + offset, w, mask)
    tl.store(ptr + offset + 1, x, mask)
    tl.store(ptr + offset + 2, y, mask)
    tl.store(ptr + offset + 3, z, mask)


@triton.jit
def _scan(A, B, OUT, H, DA, L, D: tl.constexpr, C: tl.constexpr, BACK: tl.constexpr):
    stream = tl.program_id(0)
    base = (stream // (D//4)).to(tl.int64) * L * D + (stream % (D//4)) * 4
    lane = tl.arange(0, C)
    sw, sx, sy, sz = 0., 0., 0., 0.
    for chunk in range(0, tl.cdiv(L, C)):
        t = chunk*C + lane
        if BACK:
            t = L-1-t
        live = (t >= 0) & (t < L)
        pos = base + t.to(tl.int64)*D
        if BACK:
            # db[t] = dy[t] + conj(a[t+1]) * db[t+1].
            w, x, y, z = _read(A, pos+D, live & (t+1 < L))
            x, y, z = -x, -y, -z
        else:
            w, x, y, z = _read(A, pos, live)
        u, i, j, k = _read(B, pos, live)
        pw, px, py, pz, bw, bx, by, bz = tl.associative_scan(
            (w, x, y, z, u, i, j, k), 0, _affine)
        rw, rx, ry, rz = _mul(pw, px, py, pz, sw, sx, sy, sz)
        ow, ox, oy, oz = rw+bw, rx+bx, ry+by, rz+bz
        _write(OUT, pos, live, ow, ox, oy, oz)
        if BACK:
            # Right multiplication by conj(h[t-1]) is the action adjoint.
            v, f, g, r = _read(H, pos-D, live & (t > 0))
            dw, dx, dy, dz = _mul(ow, ox, oy, oz, v, -f, -g, -r)
            _write(DA, pos, live, dw, dx, dy, dz)
        # Broadcast the last action. Masked padding occurs only in the final chunk.
        sw = tl.sum(tl.where(lane == C-1, ow, 0.), 0)
        sx = tl.sum(tl.where(lane == C-1, ox, 0.), 0)
        sy = tl.sum(tl.where(lane == C-1, oy, 0.), 0)
        sz = tl.sum(tl.where(lane == C-1, oz, 0.), 0)


@triton.jit
def _scalar_affine(a, b, c, d):
    return c*a, c*b+d


@triton.jit
def _diag(A, B, OUT, H, DA, L, D: tl.constexpr, C: tl.constexpr, BACK: tl.constexpr):
    stream = tl.program_id(0)
    base = (stream // D).to(tl.int64) * L * D + stream % D
    lane = tl.arange(0, C)
    state = 0.
    for chunk in range(0, tl.cdiv(L, C)):
        t = chunk*C + lane
        if BACK:
            t = L-1-t
        live = (t >= 0) & (t < L)
        pos = base + t.to(tl.int64)*D
        if BACK:
            a = tl.load(A + pos+D, live & (t+1 < L), 0.)
        else:
            a = tl.load(A + pos, live, 0.)
        b = tl.load(B + pos, live, 0.)
        p, q = tl.associative_scan((a, b), 0, _scalar_affine)
        out = p * state + q
        tl.store(OUT + pos, out, live)
        if BACK:
            tl.store(DA + pos, out * tl.load(H + pos-D, live & (t > 0), 0.), live)
        state = tl.sum(tl.where(lane == C-1, out, 0.), 0)


def _launch(a, b, diagonal, h=None):
    batch, n = a.shape[:2]
    d = a.numel() // (batch*n)
    out = torch.empty_like(a)
    back = h is not None
    da = torch.empty_like(a) if back else None
    kernel = _diag if diagonal else _scan
    grid = (batch * (d if diagonal else d//4),)
    kernel[grid](a, b, out, h, da, n, d, CHUNK, back, num_warps=4, enable_fp_fusion=False)
    return da, out


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, diagonal):
        a = a.contiguous()
        _, h = _launch(a, b.contiguous(), diagonal)
        ctx.save_for_backward(a, h)
        ctx.diagonal = diagonal
        return h

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        a, h = ctx.saved_tensors
        da, db = _launch(a, grad.contiguous(), ctx.diagonal, h)
        return da, db, None


def _dispatch(a, b, diagonal):
    _validate(a, b, diagonal)
    if a.device.type == 'cpu':
        return (diag_scan_ref if diagonal else csp1_scan_ref)(a, b)
    if a.device.type != 'cuda' or a.dtype != torch.float32:
        raise ValueError('fused scan requires CUDA FP32')
    if os.getenv('TRITON_INTERPRET') == '1':
        raise RuntimeError('GPU benchmark requires compiled Triton')
    with torch.cuda.device(a.device):
        return _Fused.apply(a, b, diagonal)


def csp1_scan(a, b):
    return _dispatch(a, b, False)


def diag_scan(a, b):
    return _dispatch(a, b, True)
