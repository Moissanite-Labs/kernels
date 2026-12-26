"""One query per row, preclustered KV cache. See DESIGN_AND_BOUNDS.md.

K is the residual key if key_bias is supplied. Fold projections before cache
construction. Never modify indexed tensors in place. No implicit dense fallback.
"""
import math
import os
import struct
from dataclasses import dataclass

if os.environ.setdefault("FLA_TILELANG", "0") != "0":
    raise RuntimeError("Set FLA_TILELANG=0 before importing the decode engine")

import torch
import triton
import triton.language as tl
from packaging.version import Version

if Version(triton.__version__) < Version("3.7.1"):
    raise RuntimeError("Triton >= 3.7.1 required")


@triton.jit
def _wd_csd_screen_kernel(
    Q, Mu, Radius, Box, Lengths, UB, LB, Ids, Counts, Pivot, scale, margin,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, BOXED: tl.constexpr, MASKED: tl.constexpr,
    AUDIT: tl.constexpr, TILE: tl.constexpr, PACK: tl.constexpr,
):
    # One CTA owns the row, including the global scratch and stable compaction.
    row = tl.program_id(0)
    kv = row // G
    d = tl.arange(0, D)
    q = tl.load(Q + row * D + d).to(tl.float32)
    norm = tl.sqrt(tl.sum(q * q, 0) + 1.0e-34)
    length = N
    if MASKED:
        length = tl.minimum(tl.load(Lengths + row), N)
    anchor = tl.full((), -float("inf"), tl.float32)
    pivot = tl.full((), 0, tl.int32)
    for start in range(0, C, TILE):
        c = start + tl.arange(0, TILE)
        live = (c < C) & (c * BC < length)
        ci = kv * C + c
        offset = ci[:, None] * D + d[None, :]
        center = tl.load(Mu + offset, live[:, None], 0.)
        prod = center * q[None, :]
        mid = tl.sum(prod, 1) * scale
        radius = tl.load(Radius + ci, live, 0.)
        half = norm * radius
        if BOXED:
            box = tl.load(Box + offset, live[:, None], 0.)
            half = tl.minimum(half, tl.sum(tl.abs(q)[None, :] * box, 1))
        width = half * scale
        # Cancellation-safe error budget for both endpoints and the token dot.
        mag = tl.sum(tl.abs(prod), 1) * scale + width
        pad = (16.0 * D * 1.1920928955078125e-7) * (1.0 + mag)
        hi = tl.where(live, (mid + width) + pad, -float("inf"))
        lo = tl.where(live, (mid - width) - pad, -float("inf"))
        best, at = tl.max(lo, 0, return_indices=True)
        pivot = tl.where(best > anchor, start + at, pivot)
        anchor = tl.maximum(anchor, best)
        tl.store(UB + row * C + c, hi, c < C)
        if AUDIT:
            tl.store(LB + row * C + c, lo, c < C)

    tl.debug_barrier()
    tau = anchor - margin
    total = tl.full((), 0, tl.int32)
    for start in range(0, C, PACK):
        c = start + tl.arange(0, PACK)
        hi = tl.load(UB + row * C + c, c < C, -float("inf"))
        keep = (c < C) & (c * BC < length) & (hi >= tau)
        flag = keep.to(tl.int32)
        rank = tl.cumsum(flag, 0)
        tl.store(Ids + row * C + total + rank - 1, c, keep)
        total += tl.sum(flag, 0)
    tl.store(Counts + row, total)
    tl.store(Pivot + row, pivot)


@triton.jit
def _wd_csd_sparse_flash_decode_kernel(
    Q, K, V, KS, VS, Lengths, Ids, Counts, Mu, Pivot, Out, M, Z, scale,
    skb, skh, skn, skd, svb, svh, svn, svd,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, MODE: tl.constexpr, MASKED: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    batch = row // H
    head = (row % H) // G
    kv = row // G
    d = tl.arange(0, D)
    q = tl.load(Q + row * D + d).to(tl.float32)
    # Translate logits by one common constant *before* the reduction. This
    # preserves fine differences between high-scoring, nearly identical keys.
    pivot = tl.load(Pivot + row)
    origin = tl.load(Mu + (kv * C + pivot) * D + d)
    count = tl.load(Counts + row)
    length = N
    if MASKED:
        length = tl.minimum(tl.load(Lengths + row), N)
    m = tl.full((), -float("inf"), tl.float32)
    z = tl.full((), 0., tl.float32)
    acc = tl.full((D,), 0., tl.float32)
    for i in range(split, count, SPLITS):
        cid = tl.load(Ids + row * C + i)
        token = cid * BC + tl.arange(0, BC)
        ok = token < length
        koff = batch * skb + head * skh + token[:, None] * skn + d[None, :] * skd
        k = tl.load(K + koff, ok[:, None], 0).to(tl.float32)
        if MODE == 1:
            k = k * tl.load(KS + kv * C + cid)
        elif MODE == 2:
            k = k * tl.load(KS + kv * N + token, ok, 0.)[:, None]
        logits = tl.sum((k - origin[None, :]) * q[None, :], 1) * scale
        score = tl.where(ok, logits, -float("inf"))
        next_m = tl.maximum(m, tl.max(score, 0))
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        a = tl.exp(m - safe_m)
        p = tl.exp(score - safe_m)
        voff = batch * svb + head * svh + token[:, None] * svn + d[None, :] * svd
        v = tl.load(V + voff, ok[:, None], 0).to(tl.float32)
        if MODE == 1:
            v = v * tl.load(VS + kv * C + cid)
        elif MODE == 2:
            v = v * tl.load(VS + kv * N + token, ok, 0.)[:, None]
        acc = acc * a + tl.sum(p[:, None] * v, 0)
        z = z * a + tl.sum(p, 0)
        m = next_m
    part = row * SPLITS + split
    if SPLITS == 1:
        tl.store(Out + part * D + d, acc / tl.where(z > 0., z, 1.))
    else:
        tl.store(Out + part * D + d, acc)
        tl.store(M + part, m)
        tl.store(Z + part, z)


@triton.jit
def _wd_csd_splitk_reduce_kernel(
    Part, M, Z, Out, D: tl.constexpr, SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    s = row * SPLITS + tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    m = tl.load(M + s)
    z = tl.load(Z + s)
    next_m = tl.max(m, 0)
    safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
    w = tl.exp(m - safe_m)
    denom = tl.sum(w * z, 0)
    part = tl.load(Part + s[:, None] * D + d[None, :])
    acc = tl.sum(w[:, None] * part, 0)
    tl.store(Out + row * D + d, acc / tl.where(denom > 0., denom, 1.))


_FLOAT = (torch.float32, torch.bfloat16, torch.float16)
_LIMIT = 2.0 ** 50
_LAUNCH = dict(num_warps=4, num_stages=1, enable_fp_fusion=False)


def _decode_warps(d, bc):
    return 8 if d * bc == 8192 else 4


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _check(x, msg):
    # Never extract CUDA scalars.
    if x.device.type == "cpu":
        _require(bool(x), msg)
    else:
        torch._assert_async(x, msg)


def _bounded(x):
    _check(x.abs().amax().float() <= _LIMIT, "nonfinite or oversized input")


def _layout(k, v, bc):
    _require(k.shape == v.shape and k.ndim in (3, 4) and k.device == v.device
             and k.dtype == v.dtype, "expected matching [B?,Hkv,N,D] K,V")
    _require(type(bc) is int and bc in (32, 64) and k.shape[-1] in (64, 128), "unsupported BC or D")
    _require(0 < k.shape[-2] <= 131072 and min(k.shape) > 0, "invalid KV size")
    for x in (k, v):
        _require(x.layout == torch.strided and not x.is_neg()
                 and sum(n * s for n, s in zip(x.shape, x.stride())) < 2**31
                 and x.numel() < 2**31, "unsupported strides or address range")


def _versions(*xs):
    return tuple(x._version for x in xs if x is not None and not x.is_inference())


@dataclass(frozen=True)
class ClusterIndex:
    k: torch.Tensor
    v: torch.Tensor
    mu: torch.Tensor
    radius: torch.Tensor
    box: torch.Tensor | None
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    key_bias: torch.Tensor | None
    cluster_size: int
    mode: int
    versions: tuple


@dataclass(frozen=True)
class Selection:
    active_ids: torch.Tensor
    active_count: torch.Tensor
    ub: torch.Tensor
    lb: torch.Tensor


def _blocks(x, size):
    """Chunk construction, preserving arbitrary input strides and a partial tail."""
    n, d = x.shape[-2:]
    step = max(1, (4 * 1024**2) // (math.prod(x.shape[:-2]) * size * d))
    for lo in range(0, n, size * step):
        hi = min(lo + size * step, n)
        yield lo, hi, slice(lo // size, triton.cdiv(hi, size))


def _group(x, size):
    extra = -x.shape[-2] % size
    if extra:
        x = torch.nn.functional.pad(x, (0, 0, 0, extra))
    return x.unflatten(-2, (-1, size))


@torch.no_grad()
def quantize_kv(k, v, *, cluster_size=32, per_token=False):
    """Symmetric INT8. Scales are FP32 multipliers, one per token or cluster."""
    _layout(k, v, cluster_size)
    _require(k.dtype in _FLOAT, "expected floating KV")
    size = 1 if per_token else cluster_size

    def quantize(x):
        scales = torch.empty((*x.shape[:-2], triton.cdiv(x.size(-2), size)),
                             dtype=torch.float32, device=x.device)
        dst = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        for lo, hi, sl in _blocks(x, size):
            a = _group(x[..., lo:hi, :].float(), size)
            peak = a.abs().amax((-2, -1))
            _bounded(peak)
            s = (peak / 127.).clamp_min(2.0**-120)
            scales[..., sl] = s
            codes = (a / s[..., None, None]).round().clamp_(-127, 127)
            dst[..., lo:hi, :] = codes.flatten(-3, -2)[..., :hi-lo, :]
        return dst, scales

    ki, ks = quantize(k)
    vi, vs = quantize(v)
    return ki, vi, ks, vs


def _outward(x):
    # Inflate for the binary64 calculation, then round up to binary32.
    y = x * (1. + 2.**-40)
    f = y.float()
    return torch.where(f.double() < y, torch.nextafter(f, torch.full_like(f, math.inf)), f)


@torch.no_grad()
def build_index(k, v, *, cluster_size=32, use_box=True, k_scale=None,
                v_scale=None, key_bias=None):
    """Offline summaries of the stored (or FP32 dequantized) keys.

    Each contiguous run of cluster_size keys is one cluster. Keys exclude the
    optional constant per-head bias. It cancels algebraically in both stages.
    The returned cache borrows K/V. Rebuild after any mutation.
    """
    bc = cluster_size
    _layout(k, v, bc)
    n, d = k.shape[-2:]
    c = triton.cdiv(n, bc)
    prefix = k.shape[:-2]
    if key_bias is not None:
        _require(key_bias.shape == (k.size(-3), d) and key_bias.dtype == torch.float32
                 and key_bias.device == k.device, "bias must be FP32 [Hkv,D]")
        _bounded(key_bias)
    if k.dtype == torch.int8:
        _require(k_scale is not None and v_scale is not None and k_scale.shape == v_scale.shape
                 and k_scale.shape in ((*prefix, c), (*prefix, n)), "missing/invalid INT8 scales")
        for s in (k_scale, v_scale):
            _require(s.device == k.device and s.dtype == torch.float32, "invalid scale dtype/device")
            _check(((s >= 2.**-120) & (s <= _LIMIT / 127)).all(), "bad INT8 scale")
        mode = 1 if k_scale.size(-1) == c else 2
        k_scale, v_scale = k_scale.resolve_neg().contiguous(), v_scale.resolve_neg().contiguous()
    else:
        _require(k.dtype in _FLOAT and k_scale is None and v_scale is None, "invalid KV format")
        mode = 0

    mu = torch.empty((*prefix, c, d), dtype=torch.float32, device=k.device)
    box = torch.empty_like(mu) if use_box else None
    radius = mu.new_empty((*prefix, c))
    for lo, hi, sl in _blocks(k, bc):
        x = k[..., lo:hi, :].float()
        if mode == 2:
            x = x * k_scale[..., lo:hi, None]
        elif mode == 0:
            _bounded(x)
            _bounded(v[..., lo:hi, :])
        block = _group(x, bc)
        if mode == 1:
            block = block * k_scale[..., sl, None, None]
        block = block.double()
        center = block.sum(-2)
        count = hi - lo
        if count % bc:
            center[..., -1, :] /= count % bc
            center[..., :-1, :] /= bc
        else:
            center /= bc
        stored = center.float()
        mu[..., sl, :] = stored
        block.sub_(stored.unsqueeze(-2))
        if count % bc:
            block[..., -1, count % bc:, :] = 0.
        radius[..., sl] = _outward(block.square().sum(-1).amax(-1).sqrt())
        if use_box:
            box[..., sl, :] = _outward(block.abs().amax(-2))
    return ClusterIndex(k, v, mu, radius, box, k_scale, v_scale, key_bias, bc, mode,
                        _versions(k, v, mu, radius, box, k_scale, v_scale))


def _ceil_f32(val):
    if val == math.inf:
        return val
    buf = struct.pack("f", val)
    rounded = struct.unpack("f", buf)[0]
    if rounded < val:
        rounded = struct.unpack("f", struct.pack("I", struct.unpack("I", buf)[0] + 1))[0]
    return rounded


def margin_for_mass(n, delta):
    """Conservative FP32 log(n/delta). Zero budget keeps every live cluster."""
    _require(type(n) is int and 1 <= n <= 131072 and type(delta) in (int, float)
             and 0. <= delta <= 1., "invalid mass budget")
    return math.inf if not delta else _ceil_f32(math.log(n) - math.log(delta) + 1.e-12)


@torch.no_grad()
def decode(q, index, *, scale=None, margin=20., split_k=1, lengths=None, return_selection=False):
    """Decode [B,Hq,D] -> FP32 [B,Hq,D]. K/V batch matches B (omitted for B=1).

    lengths: optional int32 [B,Hq] valid prefix lengths, zero for fully masked.
    return_selection: also return Selection, with valid IDs up to active_count.
    """
    k, v = index.k, index.v
    _require(index.versions == _versions(k, v, index.mu, index.radius, index.box,
                                         index.k_scale, index.v_scale), "stale index, rebuild")
    _require(q.ndim == 3 and q.device == k.device and q.dtype in _FLOAT, "invalid Q")
    _require((q.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") == "1")
             or (q.device.type == "cuda" and os.environ.get("TRITON_INTERPRET") != "1"),
             "use TRITON_INTERPRET=1 before importing Triton on CPU only")
    if k.ndim == 3:
        k, v = k.unsqueeze(0), v.unsqueeze(0)
    b, h, d = q.shape
    bk, hk, n, dk = k.shape
    c = index.radius.size(-1)
    _require(b == bk and d == dk and h > 0 and h % hk == 0, "batch/D/GQA mismatch")
    _require(type(split_k) is int and split_k in (1, 2, 4, 8, 16), "bad split_k")
    _require(b * h * max(c, split_k * d) < 2**31, "row offsets too large")
    scale = d ** -0.5 if scale is None else scale
    _require(type(scale) in (float, int) and 2.**-20 <= scale <= 4096, "bad scale")
    _require(type(margin) in (float, int) and (0. <= margin <= 1.e30 or margin == math.inf),
             "bad margin")
    scale = float(scale)
    margin = _ceil_f32(margin)
    q = q.resolve_neg().float().contiguous()
    _bounded(q)
    masked = lengths is not None
    if masked:
        _require(lengths.shape == (b, h) and lengths.dtype == torch.int32
                 and lengths.device == q.device, "invalid lengths")
        lengths = lengths.resolve_neg().contiguous()
        _check(((lengths >= 0) & (lengths <= n)).all(), "length outside [0,N]")

    rows, bc = b * h, index.cluster_size
    dims = dict(H=h, G=h // hk, D=d, BC=bc, N=n, C=c, MASKED=masked)
    ids = q.new_empty((b, h, c), dtype=torch.int32)
    count = ids.new_empty((b, h))
    pivot = torch.empty_like(count)
    ub = q.new_empty((b, h, c))
    lb = torch.empty_like(ub) if return_selection else None
    lens = lengths if masked else count
    _wd_csd_screen_kernel[(rows,)](
        q, index.mu, index.radius, index.box if index.box is not None else index.mu,
        lens, ub, lb if return_selection else ub, ids, count, pivot, scale, margin,
        **dims, BOXED=index.box is not None, AUDIT=return_selection,
        TILE=16, PACK=128, **_LAUNCH)
    out = torch.empty_like(q)
    part = q.new_empty((rows, split_k, d)) if split_k > 1 else out
    m = q.new_empty((rows, split_k)) if split_k > 1 else ub
    z = torch.empty_like(m) if split_k > 1 else ub
    _wd_csd_sparse_flash_decode_kernel[(rows, split_k)](
        q, k, v, index.k_scale if index.mode else index.radius,
        index.v_scale if index.mode else index.radius, lens, ids, count, index.mu, pivot, part, m, z, scale,
        *k.stride(), *v.stride(), **dims, MODE=index.mode, SPLITS=split_k,
        **dict(_LAUNCH, num_warps=_decode_warps(d, bc)))
    if split_k > 1:
        _wd_csd_splitk_reduce_kernel[(rows,)](part, m, z, out, D=d, SPLITS=split_k, **_LAUNCH)
    if return_selection:
        return out, Selection(ids, count, ub, lb)
    return out


@torch.no_grad()
def fold_nope(wq, wk, L_q, L_k_inv):
    """Fold calibrator matrices into [heads,D,in] projection rows, in FP64.

    For a projection bias, append it as one more input column before folding.
    """
    _require(wq.ndim == wk.ndim == 3 and wq.shape[1:] == wk.shape[1:], "projection shape")
    hk, d, _ = wk.shape
    _require(hk > 0 and wq.size(0) % hk == 0 and L_q.shape == L_k_inv.shape == (hk, d, d),
             "one transform pair per KV head required")
    a, b = L_q.double(), L_k_inv.double()
    eye = torch.eye(d, dtype=torch.float64, device=a.device)
    _check((a @ b - eye).abs().amax() <= 1.e-12, "invalid congruence")
    group = wq.size(0) // hk
    return (a.mT.repeat_interleave(group, 0) @ wq.double(), b @ wk.double())


@torch.no_grad()
def fold_rope_gains(gamma_q, gamma_k, gain, *, interleaved=False, rotary_dim=None):
    """Fold positive per-pair gains into post-normalization weights [heads,D].

    gain is [Hkv,D], repeated within each rotation plane. For shared weights
    use one row. Non-rotating coordinates can have independent gains.
    """
    _require(gamma_q.ndim == gamma_k.ndim == 2 and gamma_k.shape == gain.shape,
             "gain shape mismatch")
    hk, d = gamma_k.shape
    r = d if rotary_dim is None else rotary_dim
    _require(hk > 0 and gamma_q.size(0) % hk == 0 and gamma_q.size(1) == d
             and 0 < r <= d and r % 2 == 0, "invalid heads or rotary_dim")
    g = gain.double()
    _check(((g > 0.) & torch.isfinite(g)).all(), "invalid gain")
    rot = g[:, :r]
    x, y = (rot[:, ::2], rot[:, 1::2]) if interleaved else rot.chunk(2, -1)
    _check((x == y).all(), "gains must match in each rotary plane")
    return gamma_q.double() * g.repeat_interleave(gamma_q.size(0) // hk, 0), gamma_k.double() / g
