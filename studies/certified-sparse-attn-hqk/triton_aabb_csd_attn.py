"""SM86 causal decode. Sorted mass, value-weighted, or two-box screening."""

import torch
import triton
import triton.language as tl


@triton.jit
def _metadata(
    K,
    V,
    Lo,
    Hi,
    KN,
    VN,
    T,
    CAP: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    TAIL: tl.constexpr,
    BOX: tl.constexpr,
):
    h = tl.program_id(0)
    j = (T - 1) // 16 if TAIL else tl.program_id(1)
    t = 16 * j + tl.arange(0, 16)
    d = tl.arange(0, D)
    pos = (h * CAP + t[:, None]) * D + d[None, :]
    k = tl.load(K + pos, t[:, None] < T, 0.0).to(tl.float32)
    v = tl.load(V + pos, t[:, None] < T, 0.0).to(tl.float32)
    i = h * M + j
    tl.store(KN + i, tl.sqrt(tl.max(tl.sum(k * k, 1), 0)) * 1.00003 + 1e-12)
    tl.store(VN + i, tl.sqrt(tl.max(tl.sum(v * v, 1), 0)) * 1.00003 + 1e-12)
    if BOX:
        x = tl.reshape(k, (2, 8, D))
        off = (i * 2 + tl.arange(0, 2)[:, None]) * D + d[None, :]
        tl.store(Lo + off, tl.min(x, 1))
        tl.store(Hi + off, tl.max(x, 1))


@triton.jit
def _score(
    Q,
    K,
    Score,
    Peak,
    LogZ,
    T,
    CAP: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
):
    kv, i = tl.program_id(0), tl.program_id(1)
    g = tl.arange(0, 16)
    h = kv * G + g
    t = i * C + tl.arange(0, C)
    d = tl.arange(0, D)
    q = tl.load(Q + h[:, None] * D + d[None, :], g[:, None] < G, 0.0)
    k = tl.load(K + (kv * CAP + t[:, None]) * D + d[None, :], t[:, None] < T, 0.0)
    a = tl.dot(q, tl.trans(k)) * (D**-0.5)
    a = tl.where(t[None, :] < T, a, -float("inf"))
    tl.store(Score + h[:, None] * CAP + t[None, :], a, (g[:, None] < G) & (t[None, :] < T))
    x = tl.reshape(a, (16, C // 16, 16))
    p = tl.max(x, 2)
    lz = p + tl.log(tl.sum(tl.exp(x - p[:, :, None]), 2))
    j = i * (C // 16) + tl.arange(0, C // 16)
    ix = h[:, None] * M + j[None, :]
    live = (g[:, None] < G) & (16 * j[None, :] < T)
    tl.store(Peak + ix, p, live)
    tl.store(LogZ + ix, lz, live)


@triton.jit
def _boxes(Q, Lo, Hi, Peak, LogZ, T, M: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    h, i = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    b = i * 32 + tl.arange(0, 32)
    q = tl.load(Q + h * D + d).to(tl.float32)
    ix = ((h // G) * 2 * M + b[:, None]) * D + d[None, :]
    lo = tl.load(Lo + ix, b[:, None] < 2 * M, 0.0).to(tl.float32)
    hi = tl.load(Hi + ix, b[:, None] < 2 * M, 0.0).to(tl.float32)
    # Sign-selected endpoint is exactly the center plus signed half-width.
    u = tl.sum(tl.where(q[None, :] >= 0, hi, lo) * q[None, :], 1) * (D**-0.5)
    x = tl.reshape(u, (16, 2))
    peak = tl.max(x, 1)
    z = peak + tl.log(8.0 * tl.sum(tl.exp(x - peak[:, None]), 1))
    j = i * 16 + tl.arange(0, 16)
    tl.store(Peak + h * M + j, peak, 16 * j < T)
    tl.store(LogZ + h * M + j, z, 16 * j < T)


@triton.jit
def _witness(Q, K, KN, Lower, T, CAP: tl.constexpr, M: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, 256)
    t = tl.where(i < 16, i, T - 144 + i)
    valid = (i < 144) & (t < T) & ((i < 16) | (t >= 16))
    d = tl.arange(0, D)
    q = tl.load(Q + h * D + d).to(tl.float32)
    k = tl.load(K + ((h // G) * CAP + t[:, None]) * D + d[None, :], valid[:, None], 0.0).to(tl.float32)
    dot = k * q[None, :] * (D**-0.5)
    a = tl.where(valid, tl.sum(dot, 1) - 0.00005 * (1.0 + tl.sum(tl.abs(dot), 1)), -float("inf"))
    p = tl.max(a, 0)
    tl.store(Lower + h, p + tl.log(tl.sum(tl.exp(a - p), 0)) - 0.000005 * (1.0 + tl.abs(p)))


@triton.jit
def _select(
    Q,
    KN,
    VN,
    Peak,
    LogZ,
    Lower,
    Upper,
    Idx,
    Count,
    Cert,
    T,
    Eps,
    M: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    MODE: tl.constexpr,
):
    h = tl.program_id(0)
    j = tl.arange(0, N)
    ok = j * 16 < T
    pos = h * M + j
    q = tl.load(Q + h * D + tl.arange(0, D)).to(tl.float32)
    kn = tl.load(KN + (h // G) * M + j, ok, 0.0)
    vn = tl.load(VN + (h // G) * M + j, ok, 0.0)
    vmax = tl.max(vn, 0)
    gap = 0.00005 * (1.0 + kn * tl.sqrt(tl.sum(q * q, 0)) * (D**-0.5))
    p = tl.load(Peak + pos, ok, -float("inf"))
    z = tl.load(LogZ + pos, ok, -float("inf"))
    tl.store(Upper + pos, p + gap, ok)
    if MODE == 2:
        lower = tl.load(Lower + h)
    else:
        a = tl.max(z - gap, 0)
        lower = a + tl.log(tl.sum(tl.exp(z - gap - a), 0)) - 0.000005 * (1.0 + tl.abs(a))
        tl.store(Lower + h, lower)
    # Floor tiny tails upward. Never clip a large cost into the admissible range.
    price = tl.exp(tl.maximum(-70.0, (z + gap) - lower))
    if MODE == 1:
        price = price * (0.5 + 0.5 * vn / vmax)
    allowed = ok & (j != 0) & ((j + 1) * 16 <= T - 128)
    cost = tl.where(allowed, price, float("inf"))
    budget = Eps * 0.998 / (1.0 + Eps)
    if MODE == 3:
        # Same real-arithmetic prefix quota as the parallel corpus kernel.
        pivot = tl.max(z, 0)
        full = tl.cumsum(tl.sum(tl.reshape(tl.exp(z - pivot), (N // 4, 4)), 1), 0)
        end = tl.reshape(tl.broadcast_to(full[:, None], (N // 4, 4)), (N,))
        fraction = budget * tl.exp(-2.0 * tl.max(gap, 0)) / tl.maximum(1, (T - 128) // 16 - 1)
        drop = allowed & (tl.exp(z - pivot) < fraction * end)
    else:
        ordered = tl.sort(cost)
        cutoff = tl.min(tl.where(tl.cumsum(ordered, 0) > budget, ordered, float("inf")), 0)
        drop = cost < cutoff
    num = tl.sum(drop.to(tl.int32), 0)
    # Route diffuse heads through the contiguous loop.
    sparse = (num * 5 >= tl.cdiv(T, 16)) & (tl.sum(tl.where(drop, price, 0.0), 0) <= budget)
    if MODE == 3:
        sparse = tl.sum(tl.where(drop, price, 0.0), 0) <= budget
    keep = ok & (~drop | ~sparse)
    loc = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(Idx + pos - j + loc, j, keep)
    tl.store(Count + h, tl.sum(keep.to(tl.int32), 0))
    spend = tl.sum(tl.where(allowed & ~keep, price, 0.0), 0)
    tl.store(Cert + h, 2.003 * vmax * spend)


@triton.jit
def _values(
    Q,
    K,
    V,
    Score,
    Idx,
    Count,
    Part,
    Max,
    Mass,
    T,
    CAP: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    BOX: tl.constexpr,
):
    h, s = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    n = tl.load(Count + h)
    acc = tl.full((D,), 0.0, tl.float32)
    mass = 0.0
    top = -float("inf")
    if BOX:
        q = tl.load(Q + h * D + d).to(tl.float32)
    for i in range(s * 4, n, S * 4):
        r = i + tl.arange(0, 64) // 16
        if n == tl.cdiv(T, 16):
            t = i * 16 + tl.arange(0, 64)
        else:
            j = tl.load(Idx + h * M + r, r < n, 0)
            t = j * 16 + tl.arange(0, 64) % 16
        live = (r < n) & (t < T)
        off = ((h // G) * CAP + t[:, None]) * D + d[None, :]
        if BOX:
            k = tl.load(K + off, live[:, None], 0.0).to(tl.float32)
            a = tl.where(live, tl.sum(k * q[None, :], 1) * (D**-0.5), -float("inf"))
        else:
            a = tl.load(Score + h * CAP + t, live, -float("inf"))
        v = tl.load(V + off, live[:, None], 0.0).to(tl.float32)
        hi = tl.maximum(top, tl.max(a, 0))
        w = tl.exp(a - hi)
        alpha = tl.exp(top - hi)
        acc = acc * alpha + tl.sum(w[:, None] * v, 0)
        mass = mass * alpha + tl.sum(w, 0)
        top = hi
    ix = h * S + s
    tl.store(Part + ix * D + d, acc)
    tl.store(Max + ix, top)
    tl.store(Mass + ix, mass)


@triton.jit
def _group_decode(
    Q,
    K,
    V,
    Id,
    Count,
    Part,
    Max,
    Mass,
    T,
    SCALE: tl.constexpr,
    CAP: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BK: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    SPARSE: tl.constexpr,
    FULL: tl.constexpr,
):
    kv, s = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    g = tl.arange(0, 16)
    q = tl.load(Q + (kv * G + g[:, None]) * D + d[None, :], g[:, None] < G, 0.0)
    n = tl.load(Count + kv) if SPARSE else tl.cdiv(T, BK)
    acc = tl.full((16, D), 0.0, tl.float32)
    top = tl.full((16,), -float("inf"), tl.float32)
    mass = tl.full((16,), 0.0, tl.float32)
    for i in range(s, n, S):
        m = tl.load(Id + kv * M + i) if SPARSE else i
        t = m * BK + tl.arange(0, BK)
        ix = (kv * CAP + t[:, None]) * D + d[None, :]
        if FULL:
            k = tl.load(K + ix)
            v = tl.load(V + ix)
        else:
            k = tl.load(K + ix, t[:, None] < T, 0.0)
            v = tl.load(V + ix, t[:, None] < T, 0.0)
        a = tl.dot(q, tl.trans(k)) * SCALE
        if not FULL:
            a = tl.where(t[None, :] < T, a, -float("inf"))
        new = tl.maximum(top, tl.max(a, 1))
        w = tl.exp(a - new[:, None])
        c = tl.exp(top - new)
        acc = tl.dot(w.to(v.dtype), v, acc * c[:, None])
        mass = mass * c + tl.sum(w, 1)
        top = new
    z = (kv * G + g) * S + s
    tl.store(Part + z[:, None] * D + d[None, :], acc, g[:, None] < G)
    tl.store(Max + z, top, g < G)
    tl.store(Mass + z, mass, g < G)


@triton.jit
def _merge(Part, Max, Mass, Out, D: tl.constexpr, S: tl.constexpr):
    h = tl.program_id(0)
    j = h * S + tl.arange(0, S)
    d = tl.arange(0, D)
    peak = tl.load(Max + j)
    a = tl.exp(peak - tl.max(peak, 0))
    z = tl.sum(a * tl.load(Mass + j), 0)
    x = tl.load(Part + j[:, None] * D + d[None, :])
    tl.store(Out + h * D + d, tl.sum(a[:, None] * x, 0) / z)


class Plan:
    """One stream, one contiguous KV prefix. Output scratch is reused."""

    def __init__(self, k, v, heads, length=None, mode="mass", eps=0.01):
        b, n, c, d = k.shape
        if not (
            k.is_cuda
            and k.shape == v.shape
            and k.device == v.device
            and k.dtype == v.dtype
            and k.dtype in (torch.float16, torch.bfloat16)
            and k.is_contiguous()
            and v.is_contiguous()
            and 0 < heads <= 16 * n
            and heads % n == 0
            and d in (64, 128)
            and 1 <= c <= 32768
        ):
            raise ValueError("unsupported layout")
        self.mode = ("mass", "value", "box", "quota").index(mode)
        self.k, self.v = k, v
        self.hk, self.h, self.g, self.cap, self.d = b * n, b * heads, heads // n, c, d
        self.m = m = triton.cdiv(c, 16)
        self.s = s = min(64, triton.next_power_of_2(triton.cdiv(c, 64)))
        self.eps = eps

        def buf(*shape, dtype=torch.float32):
            return torch.empty(shape, device=k.device, dtype=dtype)

        self.lo, self.hi = [
            buf(self.hk, m, 2, d, dtype=k.dtype) if self.mode == 2 else None for _ in range(2)
        ]
        self.kn, self.vn = [buf(self.hk, m) for _ in range(2)]
        self.peak, self.z, self.ub = [buf(self.h, m) for _ in range(3)]
        self.lb, self.cert = [buf(self.h) for _ in range(2)]
        self.scores = buf(self.h, c)
        self.idx = buf(self.h, m, dtype=torch.int32)
        self.count = buf(self.h, dtype=torch.int32)
        self.part = buf(self.h, s, d)
        self.top, self.mass = [buf(self.h, s) for _ in range(2)]
        self.out = buf(b, heads, 1, d)
        self.rebuild(c if length is None else length)

    def rebuild(self, t, tail=False):
        if not 1 <= t <= self.cap:
            raise ValueError("invalid length")
        _metadata[(self.hk, 1 if tail else triton.cdiv(t, 16))](
            self.k,
            self.v,
            self.lo,
            self.hi,
            self.kn,
            self.vn,
            t,
            self.cap,
            self.m,
            self.d,
            tail,
            self.mode == 2,
        )
        self.length = t

    def decode(self, q, length=None, dense=False):
        if (
            q.shape != self.out.shape
            or q.device != self.k.device
            or q.dtype != self.k.dtype
            or not q.is_contiguous()
        ):
            raise ValueError("invalid query")
        t = self.length if length is None else length
        if (
            t not in (self.length, self.length + 1)
            or (dense and t != self.length)
            or not 0 <= self.eps <= 0.01
        ):
            raise ValueError("invalid append or epsilon")
        c, m, g, d, s = self.cap, self.m, self.g, self.d, self.s
        if dense:
            _group_decode[(self.hk, s)](
                q,
                self.k,
                self.v,
                self.idx,
                self.count,
                self.part,
                self.top,
                self.mass,
                t,
                d**-0.5,
                c,
                m,
                g,
                64,
                d,
                s,
                False,
                t % 64 == 0,
                num_warps=4,
                num_stages=2,
            )
        else:
            self.rebuild(t, True)
            if self.mode == 2:
                _boxes[(self.h, triton.cdiv(t, 256))](
                    q, self.lo, self.hi, self.peak, self.z, t, m, g, d
                )
                _witness[(self.h,)](q, self.k, self.kn, self.lb, t, c, m, g, d, num_warps=8)
            else:
                _score[(self.hk, triton.cdiv(t, 64))](
                    q, self.k, self.scores, self.peak, self.z, t, c, m, g, d, 64
                )
            n = max(4, triton.next_power_of_2(m))
            _select[(self.h,)](
                q,
                self.kn,
                self.vn,
                self.peak,
                self.z,
                self.lb,
                self.ub,
                self.idx,
                self.count,
                self.cert,
                t,
                float(self.eps),
                m,
                n,
                g,
                d,
                self.mode,
                num_warps=4,
            )
            _values[(self.h, s)](
                q,
                self.k,
                self.v,
                self.scores,
                self.idx,
                self.count,
                self.part,
                self.top,
                self.mass,
                t,
                c,
                m,
                g,
                d,
                s,
                self.mode == 2,
                num_stages=2,
            )
        _merge[(self.h,)](self.part, self.top, self.mass, self.out, d, s)
        return self.out
