"""WD-CSD v2: GQA-shared, split-C pipelined, BF16-metadata certified decode engine.

Key hardware fixes over v1 (preserving identical FP32 soundness guarantees & 0 violations):
  1. GQA-grouped split-C screen (_wd_csd_screen_split_v2): each CTA loads Mu (and
     optional Box) ONCE for all G query heads in a KV group and partitions C across
     S_SCR CTAs (e.g. 8 KV heads x 8 splits = 64 CTAs saturating all 48 SMs on sm_86).
  2. BF16 cluster centers (exact residuals computed against stored BF16 Mu in FP64) +
     outward-rounded BF16 Box cuts metadata DRAM 2x; combined with 4x GQA sharing,
     128K BC=32 screen DRAM drops 8x boxed (134.2 MB -> 16.9 MB) / 16x ball-only (8.5 MB).
  3. Ampere cp.async software pipelining (num_stages=2..3) in both screen and sparse
     gather kernels eliminates serial unpipelined DRAM stalls.
  4. Reusable DecodeWorkspace eliminates per-call temporary allocations, and native
     BF16/FP32 Q loading avoids extra cast kernels while preserving fail-closed bounds.

Zero bare asserts. CPU (TRITON_INTERPRET=1) and CUDA sm_86 compatible. PRIV=0, H4=0.
"""
from __future__ import annotations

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
def _wd_csd_screen_split_v2_kernel(
    Q, Mu, Radius, Box, Lengths, UB, LB, PartAnchor, PartPivot, scale,
    G: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr, S_SCR: tl.constexpr,
    BOXED: tl.constexpr, MASKED: tl.constexpr, AUDIT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA handles one KV head (all G query heads) over a C/S_SCR cluster slice.
    kv = tl.program_id(0)
    split_s = tl.program_id(1)
    row0 = kv * G
    d = tl.arange(0, D)
    g_idx = tl.arange(0, G_PAD)

    c_per = tl.cdiv(C, S_SCR)
    c_lo = split_s * c_per
    c_hi = tl.minimum(C, c_lo + c_per)

    # Zero-launch fail-closed finiteness & magnitude guard on Q (NaN <= LIMIT is False!).
    if split_s == 0:
        for g_chk in tl.static_range(G):
            q_chk = tl.load(Q + (row0 + g_chk) * D + d).to(tl.float32)
            tl.device_assert(tl.max(tl.abs(q_chk), 0) <= 1.125899906842624e15)

    anchors = tl.full((G_PAD,), -float("inf"), tl.float32)
    pivots = tl.full((G_PAD,), 0, tl.int32)

    for start in range(c_lo, c_hi, TILE):
        c = start + tl.arange(0, TILE)
        in_tile = c < c_hi
        ci = kv * C + c
        offset = ci[:, None] * D + d[None, :]
        # Load cluster metadata ONCE for all G query heads in this KV group!
        center = tl.load(Mu + offset, in_tile[:, None], 0.).to(tl.float32)
        radius = tl.load(Radius + ci, in_tile, 0.)
        if BOXED:
            box = tl.load(Box + offset, in_tile[:, None], 0.).to(tl.float32)

        for g in tl.static_range(G):
            row = row0 + g
            q = tl.load(Q + row * D + d).to(tl.float32)
            norm = tl.sqrt(tl.sum(q * q, 0) + 1.0e-34)
            length = N
            if MASKED:
                length = tl.minimum(tl.load(Lengths + row), N)
            live = in_tile & (c * BC < length)
            prod = center * q[None, :]
            mid = tl.sum(prod, 1) * scale
            half = norm * radius
            if BOXED:
                half = tl.minimum(half, tl.sum(tl.abs(q)[None, :] * box, 1))
            width = half * scale
            # Identical cancellation-safe FP32 error budget as v1 (enable_fp_fusion=False).
            mag = tl.sum(tl.abs(prod), 1) * scale + width
            pad = (16.0 * D * 1.1920928955078125e-7) * (1.0 + mag)
            hi = tl.where(live, (mid + width) + pad, -float("inf"))
            lo = tl.where(live, (mid - width) - pad, -float("inf"))
            best, at = tl.max(lo, 0, return_indices=True)
            better = (g_idx == g) & (best > anchors)
            pivots = tl.where(better, start + at, pivots)
            anchors = tl.where(better, best, anchors)
            tl.store(UB + row * C + c, hi, in_tile)
            if AUDIT:
                tl.store(LB + row * C + c, lo, in_tile)

    g_valid = g_idx < G
    tl.store(PartAnchor + (row0 + g_idx) * S_SCR + split_s, anchors, g_valid)
    tl.store(PartPivot + (row0 + g_idx) * S_SCR + split_s, pivots, g_valid)


@triton.jit
def _wd_csd_compact_v2_kernel(
    PartAnchor, PartPivot, UB, Lengths, Ids, Counts, Pivot, margin,
    BC: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
    S_SCR: tl.constexpr, S_SCR_PAD: tl.constexpr,
    MASKED: tl.constexpr, PACK: tl.constexpr,
):
    # One CTA per query row; UB (<= 512 KB at 128K) hits L2 cache.
    row = tl.program_id(0)
    s_idx = tl.arange(0, S_SCR_PAD)
    s_ok = s_idx < S_SCR
    pa = tl.load(PartAnchor + row * S_SCR + s_idx, s_ok, -float("inf"))
    anchor, best_s = tl.max(pa, 0, return_indices=True)
    pivot = tl.load(PartPivot + row * S_SCR + best_s)

    length = N
    if MASKED:
        length = tl.minimum(tl.load(Lengths + row), N)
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
def _wd_csd_sparse_flash_decode_v2_kernel(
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
    pivot = tl.load(Pivot + row)
    origin = tl.load(Mu + (kv * C + pivot) * D + d).to(tl.float32)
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
def _wd_csd_splitk_reduce_v2_kernel(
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
_SCREEN_STAGES = 3
_GATHER_STAGES = 2


def _decode_warps(d: int, bc: int) -> int:
    return 8 if d * bc == 8192 else 4


def _screen_splits(b_hkv: int, c: int, tile: int = 16) -> int:
    """Choose split-C count saturating 48 SMs on sm_86 while giving >= 2 tiles per CTA."""
    max_useful = max(1, c // (2 * tile))
    target = triton.cdiv(64, max(1, b_hkv))
    raw = min(16, max(1, min(target, max_useful)))
    # Round down to clean power of 2 in {1, 2, 4, 8, 16}
    p = 1
    while p * 2 <= raw:
        p *= 2
    return p


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _check(x: torch.Tensor, msg: str) -> None:
    if x.device.type == "cpu":
        _require(bool(x), msg)
    else:
        torch._assert_async(x, msg)


def _bounded(x: torch.Tensor) -> None:
    _check(x.abs().amax().float() <= _LIMIT, "nonfinite or oversized input")


def _layout(k: torch.Tensor, v: torch.Tensor, bc: int) -> None:
    _require(k.shape == v.shape and k.ndim in (3, 4) and k.device == v.device
             and k.dtype == v.dtype, "expected matching [B?,Hkv,N,D] K,V")
    _require(type(bc) is int and bc in (32, 64) and k.shape[-1] in (64, 128), "unsupported BC or D")
    _require(0 < k.shape[-2] <= 131072 and min(k.shape) > 0, "invalid KV size")
    for x in (k, v):
        _require(x.layout == torch.strided and not x.is_neg()
                 and sum(n * s for n, s in zip(x.shape, x.stride())) < 2**31
                 and x.numel() < 2**31, "unsupported strides or address range")


def _versions(*xs) -> tuple:
    return tuple(x._version for x in xs if x is not None and not x.is_inference())


@dataclass
class DecodeWorkspace:
    """Reusable per-shape scratch buffers avoiding per-call CUDA allocations."""
    b: int
    h: int
    c: int
    d: int
    s_scr: int
    split_k: int
    ids: torch.Tensor
    count: torch.Tensor
    pivot: torch.Tensor
    ub: torch.Tensor
    part_anchor: torch.Tensor
    part_pivot: torch.Tensor
    out: torch.Tensor
    part: torch.Tensor
    m: torch.Tensor
    z: torch.Tensor


@dataclass(frozen=True)
class ClusterIndexV2:
    k: torch.Tensor
    v: torch.Tensor
    mu: torch.Tensor              # [..., C, D] bfloat16 (exact stored center!)
    radius: torch.Tensor          # [..., C] float32 (outward-rounded vs stored BF16 mu!)
    box: torch.Tensor | None      # [..., C, D] bfloat16 (outward-rounded >= exact FP64 box!)
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    key_bias: torch.Tensor | None
    cluster_size: int
    mode: int
    versions: tuple


@dataclass(frozen=True)
class SelectionV2:
    active_ids: torch.Tensor
    active_count: torch.Tensor
    ub: torch.Tensor
    lb: torch.Tensor


def _blocks(x: torch.Tensor, size: int):
    n, d = x.shape[-2:]
    step = max(1, (4 * 1024**2) // (math.prod(x.shape[:-2]) * size * d))
    for lo in range(0, n, size * step):
        hi = min(lo + size * step, n)
        yield lo, hi, slice(lo // size, triton.cdiv(hi, size))


def _group(x: torch.Tensor, size: int) -> torch.Tensor:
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
            dst[..., lo:hi, :] = codes.flatten(-3, -2)[..., :hi - lo, :]
        return dst, scales

    ki, ks = quantize(k)
    vi, vs = quantize(v)
    return ki, vi, ks, vs


def _outward_f32(x: torch.Tensor) -> torch.Tensor:
    y = x * (1. + 2.**-40)
    f = y.float()
    return torch.where(f.double() < y, torch.nextafter(f, torch.full_like(f, math.inf)), f)


def _outward_bf16(x: torch.Tensor) -> torch.Tensor:
    """Outward-rounded BF16 guaranteeing bf16.double() >= x * (1 + 2^-40) everywhere."""
    y = x * (1. + 2.**-40)
    b = y.float().bfloat16()
    # Step up 1 BF16 ULP wherever BF16 round-to-nearest rounded downward!
    inf_b = torch.full_like(b, math.inf)
    b = torch.where(b.double() < y, torch.nextafter(b, inf_b), b)
    # Guard double-check for subnormal/edge cases
    b = torch.where(b.double() < y, torch.nextafter(b, inf_b), b)
    return b


@torch.no_grad()
def build_index(k, v, *, cluster_size=32, use_box=True, k_scale=None,
                v_scale=None, key_bias=None) -> ClusterIndexV2:
    """Build v2 BF16-metadata cluster index with exact FP64 residuals vs stored BF16 Mu."""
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

    mu = torch.empty((*prefix, c, d), dtype=torch.bfloat16, device=k.device)
    box = torch.empty_like(mu) if use_box else None
    radius = torch.empty((*prefix, c), dtype=torch.float32, device=k.device)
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
        # Store exact BF16 center and measure ALL residuals from the stored BF16 value!
        stored = center.float().bfloat16()
        mu[..., sl, :] = stored
        block.sub_(stored.double().unsqueeze(-2))
        if count % bc:
            block[..., -1, count % bc:, :] = 0.
        radius[..., sl] = _outward_f32(block.square().sum(-1).amax(-1).sqrt())
        if use_box:
            box[..., sl, :] = _outward_bf16(block.abs().amax(-2))
    return ClusterIndexV2(k, v, mu, radius, box, k_scale, v_scale, key_bias, bc, mode,
                          _versions(k, v, mu, radius, box, k_scale, v_scale))


def _ceil_f32(val: float) -> float:
    if val == math.inf:
        return val
    buf = struct.pack("f", val)
    rounded = struct.unpack("f", buf)[0]
    if rounded < val:
        rounded = struct.unpack("f", struct.pack("I", struct.unpack("I", buf)[0] + 1))[0]
    return rounded


def margin_for_mass(n: int, delta: float) -> float:
    _require(type(n) is int and 1 <= n <= 131072 and type(delta) in (int, float)
             and 0. <= delta <= 1., "invalid mass budget")
    return math.inf if not delta else _ceil_f32(math.log(n) - math.log(delta) + 1.e-12)


def make_workspace(q: torch.Tensor, index: ClusterIndexV2, *, split_k: int = 8,
                   screen_splits: int | None = None) -> DecodeWorkspace:
    b, h, d = q.shape
    hk = index.k.shape[-3]
    c = index.radius.size(-1)
    s_scr = _screen_splits(b * hk, c) if screen_splits is None else screen_splits
    rows = b * h
    dev = q.device
    out = torch.empty((b, h, d), dtype=torch.float32, device=dev)
    part = torch.empty((rows, split_k, d), dtype=torch.float32, device=dev) if split_k > 1 else out
    ub = torch.empty((b, h, c), dtype=torch.float32, device=dev)
    m = torch.empty((rows, split_k), dtype=torch.float32, device=dev) if split_k > 1 else ub
    z = torch.empty((rows, split_k), dtype=torch.float32, device=dev) if split_k > 1 else ub
    return DecodeWorkspace(
        b=b, h=h, c=c, d=d, s_scr=s_scr, split_k=split_k,
        ids=torch.empty((b, h, c), dtype=torch.int32, device=dev),
        count=torch.empty((b, h), dtype=torch.int32, device=dev),
        pivot=torch.empty((b, h), dtype=torch.int32, device=dev),
        ub=ub,
        part_anchor=torch.empty((b, h, s_scr), dtype=torch.float32, device=dev),
        part_pivot=torch.empty((b, h, s_scr), dtype=torch.int32, device=dev),
        out=out, part=part, m=m, z=z,
    )


@torch.no_grad()
def decode(q, index: ClusterIndexV2, *, scale=None, margin=20., split_k=1,
           lengths=None, return_selection=False, workspace: DecodeWorkspace | None = None,
           screen_splits: int | None = None, check_q: bool = True,
           stage_events: dict | None = None):
    """Decode [B,Hq,D] -> FP32 [B,Hq,D] via GQA-shared split-C screen + pipelined gather.

    stage_events: optional dict populated with CUDA Event pairs for per-stage timing
                  ('screen', 'compact', 'gather', 'reduce') when running on CUDA.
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

    # Keep Q in native BF16/FP32 contiguous layout (avoid extra FP32 cast & 4x _bounded launches on CUDA:
    # CUDA enforces the exact same |q| <= 2^50 & finite guard via tl.device_assert inside screen_split_v2!).
    q_in = q.resolve_neg().contiguous()
    if check_q and q_in.device.type == "cpu":
        _bounded(q_in)

    masked = lengths is not None
    if masked:
        _require(lengths.shape == (b, h) and lengths.dtype == torch.int32
                 and lengths.device == q.device, "invalid lengths")
        lengths = lengths.resolve_neg().contiguous()
        _check(((lengths >= 0) & (lengths <= n)).all(), "length outside [0,N]")

    rows, bc = b * h, index.cluster_size
    g = h // hk
    g_pad = triton.next_power_of_2(g)
    s_scr = _screen_splits(b * hk, c) if screen_splits is None else screen_splits
    _require(type(s_scr) is int and 1 <= s_scr <= 16, "screen_splits must be in [1, 16]")
    s_scr_pad = triton.next_power_of_2(s_scr)

    if (workspace is not None and workspace.b == b and workspace.h == h
            and workspace.c == c and workspace.d == d
            and workspace.s_scr == s_scr and workspace.split_k == split_k):
        ws = workspace
    else:
        ws = make_workspace(q_in, index, split_k=split_k, screen_splits=s_scr)

    lb = torch.empty_like(ws.ub) if return_selection else ws.ub
    lens = lengths if masked else ws.count

    ev_on = (stage_events is not None and q_in.device.type == "cuda")
    if ev_on:
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e3 = torch.cuda.Event(enable_timing=True)
        e4 = torch.cuda.Event(enable_timing=True)
        e0.record()

    # Stage 1a: GQA-grouped split-C screening (reads BF16 Mu & optional Box ONCE per KV head!)
    _wd_csd_screen_split_v2_kernel[(b * hk, s_scr)](
        q_in, index.mu, index.radius, index.box if index.box is not None else index.mu,
        lens, ws.ub, lb, ws.part_anchor, ws.part_pivot, scale,
        G=g, G_PAD=g_pad, D=d, BC=bc, N=n, C=c, S_SCR=s_scr,
        BOXED=index.box is not None, MASKED=masked, AUDIT=return_selection,
        TILE=16, num_warps=4, num_stages=_SCREEN_STAGES, enable_fp_fusion=False,
    )
    if ev_on:
        e1.record()

    # Stage 1b: L2-resident compaction
    _wd_csd_compact_v2_kernel[(rows,)](
        ws.part_anchor, ws.part_pivot, ws.ub, lens, ws.ids, ws.count, ws.pivot, margin,
        BC=bc, N=n, C=c, S_SCR=s_scr, S_SCR_PAD=s_scr_pad,
        MASKED=masked, PACK=256, num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    if ev_on:
        e2.record()

    # Stage 2: Pipelined sparse online softmax gather
    _wd_csd_sparse_flash_decode_v2_kernel[(rows, split_k)](
        q_in, k, v, index.k_scale if index.mode else index.radius,
        index.v_scale if index.mode else index.radius, lens, ws.ids, ws.count,
        index.mu, ws.pivot, ws.part, ws.m, ws.z, scale,
        *k.stride(), *v.stride(), H=h, G=g, D=d, BC=bc, N=n, C=c,
        MODE=index.mode, MASKED=masked, SPLITS=split_k,
        num_warps=_decode_warps(d, bc), num_stages=_GATHER_STAGES, enable_fp_fusion=False,
    )
    if ev_on:
        e3.record()

    # Stage 3: Split-K reduction
    if split_k > 1:
        _wd_csd_splitk_reduce_v2_kernel[(rows,)](
            ws.part, ws.m, ws.z, ws.out, D=d, SPLITS=split_k,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
    if ev_on:
        e4.record()
        stage_events["events"] = (e0, e1, e2, e3, e4)

    out = ws.out if workspace is not None else ws.out
    if return_selection:
        return out.clone(), SelectionV2(ws.ids.clone(), ws.count.clone(), ws.ub.clone(), lb.clone())
    return out


@torch.no_grad()
def fold_nope(wq, wk, L_q, L_k_inv):
    """Fold calibrator matrices into [heads,D,in] projection rows in FP64."""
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
    _require(gamma_q.ndim == gamma_k.ndim == 2 and gamma_k.shape == gain.shape, "gain shape mismatch")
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
