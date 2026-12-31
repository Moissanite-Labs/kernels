"""Causal affine scans on contiguous FP32 [batch, channels, time].

Adjacent channels encode the real/imaginary components. The two equal
channel groups may use different delays. Each program is a single warp
responsible for one (batch, channel or pair, residue) chain. No workspaces.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _product_sum(a, b, c, d, correction):
    # Carry the product residual in a second FP32 component. Dekker/TwoSum
    # on the two rounded products, with explicit FMA for their low parts.
    p = a*b
    q = c*d
    s = p+q
    z = s-p
    e = ((p-(s-z))+(q-z)) + (tl.fma(a,b,-p) + tl.fma(c,d,-q)) + correction
    high = s+e
    return high, e-(high-s)


@triton.jit
def _complex_compose(ar, ai, al, am, br, bi, cr, ci, cl, cm, er, ei):
    # Later map (c,e) acts on earlier (a,b). Track the extra components
    # only on products (each can represent hundreds of near-unit links).
    pr, pl = _product_sum(cr,ar,-ci,ai, (cr*al-ci*am)+(cl*ar-cm*ai))
    pi, pm = _product_sum(ci,ar,cr,ai, (ci*al+cr*am)+(cm*ar+cl*ai))
    return (pr, pi, pl, pm, tl.fma(cr,br,tl.fma(-ci,bi,er)),
            tl.fma(ci,br,tl.fma(cr,bi,ei)))


@triton.jit
def _real_compose(a, b, c, e):
    return c*a, c*b+e


@triton.jit
def _scan(V, W, X, O, DW, STATE, SB, SC, ST, T: tl.constexpr, C: tl.constexpr,
          LEFT: tl.constexpr, RIGHT: tl.constexpr, REAL: tl.constexpr,
          REV: tl.constexpr, BLOCK: tl.constexpr, CAP: tl.constexpr):
    # V is the cotangent in the reverse pass. X is the saved solution.
    pid = tl.program_id(0)
    N: tl.constexpr = C if REAL else C // 2
    GROUP: tl.constexpr = N // 2
    CHAINS: tl.constexpr = GROUP * (LEFT + RIGHT)
    b = pid // CHAINS
    inner = pid % CHAINS
    second = inner >= GROUP * LEFT
    local = tl.where(second, inner - GROUP * LEFT, inner)
    d = tl.where(second, RIGHT, LEFT)
    pair = tl.where(second, GROUP, 0) + local // d
    lane = pair if REAL else 2 * pair
    residue = local % d
    length = (T - 1 - residue) // d + 1
    i = tl.arange(0, BLOCK)
    carry_r = 0.
    carry_i = 0.
    # Slabs end at a complete BLOCK of every residue chain. Preserve the
    # predecessor of the first byte of each chain, including its coefficient.
    if CAP > 0:
        offset = (b*C+lane)*CAP+residue
        carry_r = tl.load(STATE+offset)
        carry_i = tl.load(STATE+offset+CAP)
    for base in range(0, length, BLOCK):
        step = base + i
        live = step < length
        time = residue + (length-1-step if REV else step) * d
        idx = (b*C + lane) * T + time
        iv = b*SB + lane*SC + time*ST
        # The adjoint transports the conjugate of the NEXT coefficient.
        iw = idx + d if REV else idx
        link = live if CAP > 0 else live & (step > 0)
        wr = tl.load(W + iw, link, 0.)
        vr = tl.load(V + iv, live, 0.)
        if REAL:
            vr += tl.where(i == 0, wr * carry_r, 0.)
            _, zr = tl.associative_scan((wr, vr), 0, _real_compose)
        else:
            wi = tl.load(W + iw + T, link, 0.)
            if REV:
                wi = -wi
            vi = tl.load(V + iv + SC, live, 0.)
            vr += tl.where(i == 0, wr*carry_r - wi*carry_i, 0.)
            vi += tl.where(i == 0, wi*carry_r + wr*carry_i, 0.)
            zero = tl.full((BLOCK,), 0., tl.float32)
            _, _, _, _, zr, zi = tl.associative_scan((wr, wi, zero, zero, vr, vi), 0, _complex_compose)
            carry_i = tl.sum(tl.where(i == BLOCK-1, zi, 0.), 0)
            tl.store(O + idx + T, zi, live)
        carry_r = tl.sum(tl.where(i == BLOCK-1, zr, 0.), 0)
        tl.store(O + idx, zr, live)
        if REV:
            xr = tl.load(X + idx - d, live & (time >= d), 0.)
            if REAL:
                tl.store(DW + idx, zr*xr, live)
            else:
                xi = tl.load(X + idx - d + T, live & (time >= d), 0.)
                # dW = dV * conj(X_previous)
                tl.store(DW + idx, zr*xr + zi*xi, live)
                tl.store(DW + idx + T, zi*xr - zr*xi, live)


@triton.jit
def _step(V, W, STATE, O, POS, C: tl.constexpr, LEFT: tl.constexpr,
          RIGHT: tl.constexpr, CAP: tl.constexpr, REAL: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.program_id(1)*32 + tl.arange(0, 32)
    channel = lane if REAL else 2*lane
    valid = channel < C
    d = tl.where(channel < C//2, LEFT, RIGHT)
    j = batch*C + channel
    k = j*CAP + POS % d
    a = tl.load(STATE + k, valid, 0.)
    wr = tl.load(W + j, valid, 0.)
    vr = tl.load(V + j, valid, 0.)
    if REAL:
        re = wr*a + vr
    else:
        b = tl.load(STATE + k + CAP, valid, 0.)
        wi = tl.load(W + j + 1, valid, 0.)
        vi = tl.load(V + j + 1, valid, 0.)
        re = wr*a - wi*b + vr
        im = wi*a + wr*b + vi
        tl.store(STATE + k + CAP, im, valid)
        tl.store(O + j + 1, im, valid)
    tl.store(STATE + k, re, valid)
    tl.store(O + j, re, valid)


# Keep the actual compiler metadata for every specialization, including
# alignment and incoming cotangent stride variants, once per worker.
COMPILED = {}
def _record(fn, direction, shape, delays, real):
    if fn.hash not in COMPILED:
        COMPILED[fn.hash] = dict(direction=direction, channels=shape[1],
            t=shape[2] if len(shape)==3 else None, delays=list(delays), real=real,
            registers=fn.n_regs, spills=fn.n_spills, shared=fn.metadata.shared,
            warps=fn.metadata.num_warps)
    return fn.hash


def _launch(v, w, x, ds, real, trace, state=None):
    b, c, t = v.shape
    o = torch.empty_like(w)
    dw = torch.empty_like(w) if x is not None else None
    n = c if real else c//2
    block = 32 if t <= 32*min(ds) else 64
    fn = _scan[(b*(n//2)*sum(ds),)](v, w, x, o, dw, state, *v.stride(), t, c, *ds,
                                         real, x is not None, block, 0 if state is None else max(ds), num_warps=1, num_stages=1, enable_fp_fusion=real)
    ident = _record(fn, 'vjp' if dw is not None else 'forward', v.shape, ds, real)
    if trace is not None:
        trace.append(ident)
    return o, dw


def _validate(v, w, ds, ndim):
    if not (v.ndim == ndim and v.shape == w.shape and v.numel() and
            v.device == w.device and v.is_cuda and v.dtype == w.dtype == torch.float32 and
            v.shape[1] % 4 == 0 and v.is_contiguous() and w.is_contiguous() and
            len(ds) == 2 and all(d in (1, 2, 4, 8, 16, 32) for d in ds)):
        raise RuntimeError('expected matching contiguous CUDA FP32 tensors, 4 | C, supported delays')


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w, ds, real, trace):
        _validate(v, w, ds, 3)
        with torch.cuda.device(v.device):
            z, _ = _launch(v, w, None, ds, real, trace)
        ctx.save_for_backward(z, w)
        ctx.args = ds, real, trace
        return z

    @staticmethod
    def backward(ctx, grad):
        z, w = ctx.saved_tensors
        with torch.cuda.device(w.device):
            dv, dw = _launch(grad, w, z, *ctx.args)
        return dv, dw, None, None, None


def dilated_scan(v, w, d=1, real=False, trace=None):
    """One launch per direction. d is a scalar or two delays for channel halves."""
    ds = (d, d) if isinstance(d, int) else tuple(d)
    return _Scan.apply(v, w, ds, real, trace)


def ring_step(v, w, state, position, d=1, real=False):
    """Inference only. In-place [B,C,max(d)] ring, first absolute position zero."""
    ds = (d, d) if isinstance(d, int) else tuple(d)
    _validate(v, w, ds, 2)
    b, c = v.shape
    if not (position >= 0 and c <= 256 and state.shape == (b,c,max(ds)) and
            state.dtype == v.dtype and state.is_contiguous() and state.device == v.device):
        raise RuntimeError('bad position, state or step width')
    out = torch.empty_like(v)
    with torch.cuda.device(v.device):
        fn = _step[(b, triton.cdiv(c if real else c//2, 32))](v, w, state, out, position, c, *ds, max(ds), real,
                         num_warps=1, num_stages=1)
    _record(fn, 'step', v.shape, ds, real)
    return out


def continued(v,w,state,pos,ds):
    _validate(v,w,ds,3)
    if (state.shape!=(v.size(0),v.size(1),max(ds)) or not state.is_contiguous()
        or pos%(64*max(ds)) or v.size(2)%(64*max(ds)) or torch.is_grad_enabled()):
        raise RuntimeError('unaligned or non-inference scan')
    return _launch(v,w,None,ds,False,None,state)[0]
