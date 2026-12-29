"""Exact interval and differential checks for the fixed-size ML-DSA helpers."""

import ctypes as ct
from math import gcd

Q = 8380417
N = 256


def check(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def i32(name, lo, hi):
    check(-(1 << 31) <= lo <= hi < 1 << 31, (name, lo, hi))
    return lo, hi


def split(x, width):
    """Centered remainder including the positive midpoint."""
    raw, low = divmod(x, width)
    if 2 * low > width:
        raw, low = raw + 1, low - width
    if raw * width == Q - 1 and width != 8192:
        return 0, low - 1
    return raw, low


def bins(width):
    """Closed intervals of constant unwrapped quotient on [0,q)."""
    half = width // 2
    qmax, remainder = divmod(Q - 1, width)
    check(remainder == 0, width)
    start = 0
    for raw in range(qmax + 1):
        a = max(0, raw * width - half + 1)
        b = min(Q - 1, raw * width + half)
        check(a == start and a <= b, (width, raw))
        start = b + 1
        yield raw, a, b
    check(start == Q, width)


def common_bounds():
    # Quotient monotone, low part affine within each cell.
    i32("bias", 4095, Q - 1 + 4095)
    for high, a, b in bins(8192):
        check((a + 4095) >> 13 == (b + 4095) >> 13 == high, high)
        i32("power scaled", 0, high << 13)
        lo, hi = i32("power residual", a - high * 8192, b - high * 8192)
        check(-4096 < lo <= hi <= 4096, high)
    # Eager hint uses signed subtraction followed by unsigned minimum.
    i32("sum", 0, 2 * (Q - 1))
    i32("sum minus q", -Q, Q - 2)
    check(2**32 - Q > Q - 1 and Q - 2 < Q, "unsigned selection")
    # min(x,q-x) increases then decreases with the switch between
    # floor(q/2) and ceil(q/2). Maximum preserves the same hull.
    i32("q minus x", 1, Q)
    i32("norm lower half", 0, Q // 2)
    i32("norm upper half", 1, Q - (Q // 2 + 1))
    i32("centered scalar", -(Q // 2), Q // 2)
    i32("bound", 0, Q)
    i32("bit or flag", 0, 1)
    check(gcd(65537, Q) == 1 and (Q - 1) * 65537 + 12345 < 2**63, "test z")


def gap_proof(m):
    """Every pair (r,z) maps to (H,u) with u=L+z and r=H*alpha+L mod q.
    Split u at every HighBits transition or modular wrap and at both
    gap_hint comparisons. Both decisions are constant inside each cell.
    """
    alpha = (Q - 1) // m
    g = alpha // 2
    starts = [a for _, a, _ in bins(alpha)]
    count = 0
    for high in range(m):
        lower = -g + (high != 0)
        lo, hi = i32("shifted low", lower, g + Q - 1)
        center = high * alpha
        check(-Q <= center + lo <= center + hi < 2 * Q, "periods")
        upper = Q - g - (high == 0)
        i32("gap limit", Q - g - 1, Q - g)
        cuts = {lo, hi + 1, g + 1, upper + 1}
        for k in (-1, 0, 1):
            for start in starts:
                cut = start + k * Q - center
                if lo <= cut <= hi:
                    cuts.add(cut)
        edges = sorted(cuts)
        for a, end in zip(edges, edges[1:]):
            for u in (a, end - 1):
                want = split((center + u) % Q, alpha)[0] != high
                check(want == (g < u <= upper), (m, high, u))
            count += 1
    return count


def decompose_bounds(m, shift, reciprocal, bits):
    alpha = (Q - 1) // m
    g = alpha // 2
    _, max_input = i32("bias", g - 1, Q + g - 2)
    _, coarse = i32("first shift", 0, max_input >> shift)
    divisor = alpha >> shift
    check(divisor << shift == alpha, "factor")
    _, product = i32("reciprocal product", 0, coarse * reciprocal)
    for x in range(coarse + 1):
        check((x * reciprocal) >> bits == x // divisor, (m, x))
    check(product >> bits == m, "raw upper")
    i32("raw times alpha", 0, m * alpha)
    # Shift/add strength reductions in this GCC build.
    if m == 44:
        for c in (2, 3, 96, 93, 93 << 11):
            i32("raw scaled", 0, c * m)
    else:
        for c in (1024, 1025, 16400, 16401):
            i32("coarse scaled", 0, c * coarse)
        for c in (1024, 1023, 1023 << 9):
            i32("raw scaled", 0, c * m)
    for raw, a, b in bins(alpha):
        high = raw % m
        lo, hi = i32("unadjusted low", a - raw * alpha, b - raw * alpha)
        check(-g < lo <= hi <= g, raw)
        for x, low in ((a, lo), (b, hi)):
            quotient = (((x + g - 1) >> shift) * reciprocal) >> bits
            low -= raw == m
            i32("corrected low", low, low)
            check(quotient == raw and split(x, alpha) == (high, low), (m, x))
            check(-g + (high != 0) <= low <= g, (m, x, low))
            check((high * alpha + low) % Q == x, "reconstruction")
    i32("step", -1, 1)
    i32("high plus step", -1, m)
    i32("masked plus m", m - 1, m - 1)
    i32("scalar before mod", 0, 2 * m - 2)
    for t in range(-1, m + 1):
        if m == 16:
            reduced = t & 15
        else:
            reduced = m - 1 if t < 0 else (0 if t == m else t)
        check(reduced == t % m, "hint wrap")
    count = gap_proof(m)
    print(f"Rounding m={m} gamma2={g} int32 PASS max reciprocal product={product} "
          f"MakeHint all {Q**2} pairs covered by {count} exact intervals")


def edges(lib, m):
    """Independent Python comparisons on both sides of every split."""
    alpha = (Q - 1) // m
    points = {0, Q // 2, Q - 1}
    for width in (8192, alpha):
        for _, a, b in bins(width):
            points.update((a, b))
    xs = sorted(points)
    word = ct.c_int32
    poly = word * N
    out = (word * (6 * N))()
    for start in range(0, len(xs), N):
        r = poly(*xs[start:start + N])
        z = poly(*((37 * x + 5) % Q for x in r))
        expected = [[] for _ in range(6)]
        for x, y in zip(r, z):
            high, low = split(x, alpha)
            bit = int(split((x + y) % Q, alpha)[0] != high)
            use = (high + (bit if low > 0 else -bit)) % m
            values = (*split(x, 8192), high, low, bit, use)
            for part, value in zip(expected, values):
                part.append(value)
        reference = [v for part in expected for v in part]
        peak = max(min(x, Q - x) for x in r)
        for name in ("scalar", "eager", "fast"):
            fn = getattr(lib, f"round{m}_{name}")
            fn.argtypes = [ct.POINTER(word)] * 3 + [ct.c_uint32]
            fn.restype = ct.c_uint32
            for bound in (0, peak, peak + 1, Q):
                flag = fn(out, r, z, bound)
                check(flag == (peak >= bound) and list(out) == reference, (m, name, start))
    norm = lib.round_norm
    norm.argtypes = [ct.POINTER(word), ct.c_uint32]
    norm.restype = ct.c_uint32
    r = poly()
    for index in range(N):
        for mag in (1, alpha // 2, Q // 2):
            for x in (mag, Q - mag):
                r[index] = x
                check(norm(r, mag) == 1 and norm(r, mag + 1) == 0, (mag, index))
        r[index] = 0


def verify(lib):
    common_bounds()
    decompose_bounds(44, 11, 2819, 18)
    decompose_bounds(16, 9, 16401, 24)
    edges(lib, 44)
    edges(lib, 16)
    sweep = lib.round_verify
    sweep.argtypes = []
    sweep.restype = ct.c_int64
    result = sweep()
    check(result == 0, ("round sweep failure", result))
    print(f"Native FIPS 204 PASS each gamma2 r={Q} MakeHint 9 offsets per r "
          f"(one permutation of z) UseHint both bits norm all tiles and positions")
