"""Exact finite checks for the hybrid inference contract. Run directly with -B."""

import ast
from fractions import Fraction
from itertools import product
from pathlib import Path
from struct import Struct

F = Fraction


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def check_source():
    tree = ast.parse(Path(__file__).read_bytes())
    for node in ast.walk(tree):
        require(not isinstance(node, ast.Assert), "optimization-dependent check")
        if isinstance(node, ast.Constant):
            require(not isinstance(node.value, (float, complex)), "inexact literal")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            require(node.func.id not in ("float", "complex", "eval", "exec"), "numeric discipline")


def tr(a):
    return tuple(zip(*a, strict=True))


def dot(x, y):
    return sum(u*v for u, v in zip(x, y, strict=True))


def norm2(x):
    return dot(x, x)


def mv(a, x):
    return tuple(dot(row, x) for row in a)


def mm(a, b):
    cols = tr(b)
    return tuple(mv(cols, row) for row in a)


def eye(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


def sub(a, b):
    return tuple(tuple(x-y for x, y in zip(row, other, strict=True))
                 for row, other in zip(a, b, strict=True))


def complement(a):
    return sub(eye(len(a[0])), mm(tr(a), a))


def spd(a):
    """Symmetric elimination by positive pivots, with exact divisions."""
    if not a or a != tr(a):
        return False
    while a:
        pivot = F(a[0][0])
        if pivot <= 0:
            return False
        a = tuple(tuple(row[j] - row[0]*a[0][j]/pivot for j in range(1, len(a)))
                  for row in a[1:])
    return True


def gate(m):
    (a, b), (c, d) = m
    p, q = 1-a*a-c*c, 1-b*b-d*d
    return p, q, 1-a*a-b*b-c*c-d*d+(a*d-b*c)**2


SCALE = 1024
SQUARE = SCALE**2


def device_gate(a, b, c, d):
    if any(type(v) is not int or abs(v) > 2*SCALE for v in (a, b, c, d)):
        return False
    p, q, h = SQUARE-a*a-c*c, SQUARE-b*b-d*d, a*b+c*d
    return p > 0 and q > 0 and p*q > h*h


def arrow_gate(a, c, e, d):
    """Strict 3-lane test with repeated secondary rate d."""
    if any(type(v) is not int or abs(v) > 2*SCALE for v in (a, c, e, d)):
        return False
    p, q = SQUARE-a*a, SQUARE-d*d
    return p > 0 and q > 0 and p*q > SQUARE*(c*c+e*e)


def arrow(a, c, e, d):
    return ((F(a, SCALE), 0, 0), (F(c, SCALE), F(d, SCALE), 0),
            (F(e, SCALE), 0, F(d, SCALE)))


def rounded(n, den):
    """Nearest integer with half ties away from zero."""
    return (-1 if n < 0 else 1) * ((2*abs(n) + den) // (2*den))


def check_gates():
    grid = (-2048, -1024, -512, 0, 512, 1024, 2048)
    for a, b, c, d in product(grid, repeat=4):
        m = ((F(a, SCALE), F(b, SCALE)), (F(c, SCALE), F(d, SCALE)))
        require(device_gate(a, b, c, d) == (min(gate(m)) > 0) == spd(complement(m)),
                "fixed and rational Sylvester")
        require(arrow_gate(a, b, c, d) == spd(complement(arrow(a, b, c, d))),
                "shared old column")
    require(not device_gate(2049, 0, 0, 0) and not device_gate(0, True, 0, 0),
            "invalid device coefficients")
    require(gate(((2, 0), (0, 2)))[2] == 9 and not device_gate(2048, 0, 0, 2048),
            "determinant alone")
    require(device_gate(1023, 0, 32, 512)
            and not arrow_gate(1023, 32, 32, 512), "pairwise pass, joint failure")
    w = (48, 1, 1)
    require(norm2(mv(arrow(1023, 32, 32, 512), w)) > norm2(w), "joint gain")
    a = F(4095, 4096)
    require(min(gate(((a, 0), (0, 0)))) > 0
            and not device_gate(rounded(a.numerator*SCALE, a.denominator), 0, 0, 0),
            "gate must follow coefficient quantization")
    return (f"fixed vs exact matrices={len(grid)**4} per shape joint clash=32+32",)


def check_switching():
    up = ((0, 2), (0, 0))
    modes = (up, tr(up))
    for m in modes:
        require(mm(m, m) == ((0, 0), (0, 0)) and not spd(complement(m)),
                "one-step rejection but two-step extinction")
    require(mm(modes[1], modes[0]) == ((0, 0), (0, 4)), "alternating product")
    # A one-bit latch is flipped by x. The latch selects both matrix and injection.
    for enabled in (False, True):
        x, bit = (0, F(1, 2)), 0
        for k in range(1, 17):
            command = int(enabled and sum(x) > 0)
            y = list(mv(modes[bit], x))
            y[bit] += F(1, 4)
            x, bit = tuple(y), bit ^ command
            value = (3*2**k-1)*F(1, 4) if enabled else (F(5, 4) if k == 1 else F(1, 4))
            require(sum(x) == value and norm2(x) == value*value, "closed switched run")
            require((norm2(x) > 2) == (enabled and k >= 2), "ratchet first cap breach")
    # Strict factors need not have uniform slack.
    x = F(0)
    for t in range(1, 129):
        x = F(t, t+1)*x + 1
        require(x == F(t*(t+3), 2*(t+1)), "nonuniform strict scalars")
    for signs in product((-1, 1), repeat=8):
        v = (0, 0)
        for s in signs:
            v = tuple(y+s for y in mv(up, v))
            require(norm2(v) <= 10, "nilpotent bounded response")
    require({g ^ g for g in range(2)} == {0}
            and all({g ^ h for g in range(2)} == {0, 1} for h in range(2)),
            "freeze external trigger")
    return ("switch gain per pair=4 first cap breach=2 fixed-mode control bounded",)


def check_precision():
    for bits in (2, 8, 16, 32):
        maximum = 2**bits-1
        x, y, z = maximum, 1, 0
        for k in range(1, 2*bits+1):
            x //= 2
            y, z = rounded(3*y, 4), rounded(3*z, 4)
            require((x > 0) == (k < bits) == (maximum >= 2**k), "horizon boundary")
            require((y, z) == (1, 0), "rounding fixed points")
        for depth in (bits, bits+1, bits+4):
            v = 2**bits
            for _ in range(depth):
                v = (v+1)//2
            require(F((v << depth) - 2**bits, 2**bits) == 2**(depth-bits)-1,
                    "rounded uncomputation")
    obs = (2, 4)
    clipped = tuple(min(1, x) for x in obs)
    require(clipped == (1, 1) and sum((x-3)**2 for x in obs) == 2, "clipping risk")
    require([int(x >= 3) for x in obs] == [0, 1], "lost trigger distinction")
    # Unit perturbation exceeds a signed 8-bit positive limit on a Schur shear.
    r = F(9, 10)
    m = ((r, 0), (33, r))
    x = (1, 0)
    for k in range(1, 11):
        x = mv(m, x)
        require(x[1] == 33*k*r**(k-1), "shear transient")
        require((x[1] > 127) == (k >= 9), "signed byte range")
    require(33*100*r**99 < 1, "eventual shear decay")
    return ("precision floor horizon=b-1 nearest fixed bits=0,1 shear range breach=9",)


def check_dwell_and_lift():
    """Two-pass dwell, one-pass transient and the price of preserving J."""
    s, v = F(4, 3), F(99, 100)
    u, inv = ((1, s), (0, 1)), ((1, -s), (0, 1))
    for k in range(1, 32):
        for reverse in (True, False):
            r, t = v ** (9 * k), v ** k
            if not reverse:
                r, t = t, r
            d = ((r, 0), (0, t))
            m = mm(mm(inv, d), mm(u, d))
            b = s * (r - t) * t
            require(m == ((r*r, b), (0, t*t)) and 0 < r < 1 and 0 < t < 1,
                    "dwell eigenvalues strictly inside")
            p, q, delta = gate(m)
            require(delta == (1 - r**4) * (1 - t**4) - b*b, "dwell margin")
            if reverse and 4 <= k <= 17:
                require(p > 0 and delta < 0, "reverse expansive interval")
                w = (r*r*b / p, 1)
                require(norm2(w) - norm2(mv(m, w)) == delta / p, "gain witness")
            else:
                require(min(p, q, delta) > 0, "dwell safe interval")
    # z = v^(2k) <= v^64. Bound the squared Frobenius norms in both orders.
    z = v**64
    require(z**18 + (1 + s*s) * z*z < 1, "reverse infinite tail")
    require(z*z + z**18 + s*s*z**10 < 1, "forward infinite tail")

    j = ((0, 0, 1, 0), (0, 0, 0, 1), (-1, 0, 0, 0), (0, -1, 0, 0))
    r1, t1 = F(3, 4), F(1, 4)
    require(18 * r1**12 < 1 < 18 * r1**10, "one-pass tail starts by six")
    for k in range(9):
        r, t = r1**k, t1**k
        b = 4 * (r - t)
        m = ((r, b), (0, t))
        gain = norm2(mv(m, (0, 1)))
        require(r*r + gain <= 18 * r*r, "one-pass Frobenius majorant")
        if k < 3:
            require(gain == (1, F(65, 16), F(1025, 256))[k], "one-pass peak")
        if 1 <= k <= 4:
            require(gain > 1 and gate(m)[2] < 0, "one-pass transient")
        elif k >= 5:
            require(min(gate(m)) > 0, "one-pass contraction")
        lift = ((r, b, 0, 0), (0, t, 0, 0),
                (0, 0, 1/r, 0), (0, 0, -b/(r*t), 1/t))
        require(mm(mm(tr(lift), j), lift) == j, "symplectic form")
        require(mv(lift, (0, 0, 0, 1)) == (0, 0, 0, 4**k), "dual expansion")
        require((r*t == 1) == (k == 0), "bare block loses area")


def check_direct_feedback():
    a, lam, q = F(5, 4), F(1023, 1024), F(1, 2)
    g, h = a - lam, 1 - lam
    bound, cap = g + h, 2
    require(g == F(257, 1024) and bound == F(129, 512) < cap, "feedback budget")
    require(min(gate(((lam, 0), (0, q)))) > 0 > min(gate(((a, 0), (0, q)))),
            "direct feedback closes unstable mode")
    require(a**2 <= cap < a**4, "removing feedback breaks cap at step two")
    for mode in ("persistent", "pulse", "alternating"):
        x, y = F(1), F(0)
        for k in range(1, 513):
            s, z = (1, 0) if mode == "persistent" else (0, 0)
            if mode == "alternating":
                s = 1 if k % 2 else -1
                z = F(s, 2)
            u = -g*x + h*s
            x, y = a*x + u, q*y + (1 - q)*z
            require(abs(u) <= bound and abs(x) <= 1 and abs(y) <= F(1, 2)
                    and x*x + y*y <= F(5, 4) < cap, "closed feedback invariants")
            if mode == "persistent":
                require(x == 1 and y == 0 and u == -F(1, 4), "forced retention")
            elif mode == "pulse":
                require(x > F(3, 5) and y == 0, "one-shot finite retention")
            elif k == 64:
                require(abs(x - 1) > F(1, 100), "alternating target loss at 64")
            elif k == 512:
                require(abs(x - 1) >= F(1, 4), "alternating target loss at 512")
        if mode == "pulse":
            require(x == lam**512, "unforced decay")


def check_schur_feedback():
    a, q, g = F(5, 4), F(1, 4), F(1, 2)
    low, high = (a - 1) * (1 - q), 1 - a*q
    require(2*low < g < high and -g < low, "DC suppression and wrong sign")
    m = ((a, 1), (-g, q))
    t, inv = ((g, 1), (g, 0)), ((0, 2), (1, -1))
    p, pinv = mm(tr(t), t), mm(inv, tr(inv))
    scale = F(13, 16)
    require(mm(t, inv) == eye(2) and spd(p) and spd(pinv), "metric factors")
    for step, metric in ((m, p), (tr(m), pinv)):
        target = tuple(tuple(scale*x for x in row) for row in metric)
        require(mm(tr(step), mm(metric, step)) == target, "metric contraction")
    normal = mm(t, mm(m, inv))
    require(normal == ((F(3, 4), -g), (g, F(3, 4))) and min(gate(normal)) > 0,
            "Schur loop in shared coordinates")
    require(gate(m)[2] == -F(311, 256), "raw transpose switching ratchet")
    c, gap = (1 - a) / g, g - low
    ell = (g, a - 1)
    dual = norm2(mv(tr(inv), ell))
    source = norm2(mv(t, (c, 1)))
    require(c == -g and dual == source == F(5, 8), "dual and input norms")
    require(scale < F(10, 11)**2 and 121*source == F(605, 8)
            and 22*source/gap == 44, "Schur bounds")
    x = y = F(0)
    sums, potentials = [0], [0]
    for d in (1, 1, -1, F(1, 2), 1, 1) * 10:
        sums.append(sums[-1] + y)
        x, y = a*x + y + c*d, q*y + d - g*x
        potentials.append((ell[0]*x + ell[1]*y) / gap)
        require(norm2(mv(t, (x, y))) <= 121*source, "Schur energy")
    peak = 0
    for end in range(1, len(sums)):
        for start in range(end):
            total = sums[end] - sums[start]
            require(total == potentials[end] - potentials[start], "interval identity")
            peak = max(peak, abs(total))
    require(peak == F(15265, 4096) < 44, "interval peak")
    # With c=0, DC attenuation coexists with period-four amplification.
    quarter = (1 + a*a) / ((a*q + g - 1)**2 + (a + q)**2)
    require((1 - a)/gap == -F(4, 5) and 1/(1 - q) == F(4, 3), "DC gain")
    require(quarter == F(656, 585) > 1 > 1/(1 + q*q) == F(16, 17), "period four")
    for gain, target in ((g, 13), (0, 21), (-g, 29)):
        x = y = F(0)
        total = 0
        for k in range(1, 201):
            total += y
            x, y = a*x + y, q*y + 1 - gain*x
            if k == 3:
                require(y == F(target, 16), "matched step response")
        require(abs(total) > 100, "loss of interval bound on unit input")


def check_dynamics():
    check_dwell_and_lift()
    check_direct_feedback()
    check_schur_feedback()
    return ("reverse unsafe=4..17 forward safe=all k>=1 one-pass unsafe=1..4 J4 dual=4^k",
            "direct B=129/512 C=2 open breach=2 Schur intervals=1830 max=15265/4096")


# The path summary is a separate record from the stamped event log.
GRAPH_MOD = 65521
GRAPH_WIDTHS = (1056,) * 62 + (64,)
_GRAPH_CHECKS = tuple(1 << j for j in range(10))
_GRAPH_COLUMNS = _GRAPH_CHECKS + tuple(
    j for j in range(1, 640) if j & (j - 1)
) + (0,)
_GRAPH_INDEX = {col: i for i, col in enumerate(_GRAPH_COLUMNS)}
_GRAPH_MASKS = tuple(
    sum(1 << i for i, col in enumerate(_GRAPH_COLUMNS) if col & bit)
    for bit in _GRAPH_CHECKS
)


def _graph_exit(entry, width, count):
    """Masks 1, 2, 3 represent possible last bits {0}, {1}, {0,1}."""
    if not entry or type(count) is not int or not 0 <= count <= width:
        return 0
    if count <= width - 2:
        return 3
    if count == width:
        return entry & 2
    return ((entry & 1) << 1) | (entry >> 1)


def _graph_rank(counts):
    if type(counts) is not tuple or len(counts) != len(GRAPH_WIDTHS):
        return None
    entry, rank = 1, 0
    for w, c in zip(GRAPH_WIDTHS, counts):
        entry = _graph_exit(entry, w, c)
        if not entry:
            return None
        rank = (w + 1) * rank + c
    return rank


def _graph_syndrome(word):
    return sum(((word & mask).bit_count() & 1) << j
               for j, mask in enumerate(_GRAPH_MASKS))


def _graph_code(rank):
    word = rank << 10
    word |= _graph_syndrome(word)
    return word | ((word.bit_count() & 1) << 639)


def graph_encode(counts):
    rank = _graph_rank(counts)
    if rank is None:
        raise ValueError("unreachable path counts")
    return _graph_code(rank)


def graph_decode(word):
    """Fail closed on a bad length/range, syndrome or unreachable digits."""
    if type(word) is not int or not 0 <= word < 1 << 640:
        return None
    syn = _graph_syndrome(word)
    if word.bit_count() & 1:
        if syn not in _GRAPH_INDEX:
            return None
        word ^= 1 << _GRAPH_INDEX[syn]
    elif syn:
        return None
    rank = (word >> 10) & ((1 << 629) - 1)
    q, digits = rank, []
    for w in reversed(GRAPH_WIDTHS):
        q, digit = divmod(q, w + 1)
        digits.append(digit)
    counts = tuple(reversed(digits))
    return counts if q == 0 and _graph_rank(counts) == rank else None


def graph_read(tape, answer, counts, j, sign=1, trace=None):
    """Apply the path translation or its inverse. Log residue writes if requested."""
    k, p = len(GRAPH_WIDTHS), GRAPH_MOD
    if (type(tape) is not tuple or len(tape) != k or
            any(type(w) is not int or not 0 <= w < 65536 for w in tape) or
            type(answer) is not int or not 0 <= answer < p or
            type(j) is not int or not 0 <= j < k or
            type(sign) is not int or sign not in (-1, 1) or
            _graph_rank(counts) is None):
        raise ValueError("bad graph read operands")
    x = [w % p for w in tape]
    flags = tuple(w // p for w in tape)

    def add(i, delta):
        x[i] = (x[i] + delta) % p
        if trace is not None:
            trace.append((i, x[i]))

    for translated in (False, True):
        if translated:
            for i, c in enumerate(counts):
                add(i, sign * c)
        for i in range(1, k):
            add(i, x[i - 1])
        answer = (answer + (x[j] if translated else -x[j])) % p
        for i in range(k - 1, 0, -1):
            add(i, -x[i - 1])
        if translated:
            for i, c in enumerate(counts):
                add(i, -sign * c)
    restored = tuple(r + p * f for r, f in zip(x, flags))
    require(restored == tape, "borrowed path tape changed")
    return restored, answer


def graph_address(d):
    if type(d) is not int or not 1 <= d < 65536:
        raise ValueError("distance outside shell range")
    s = d.bit_length() - 1
    return s, d - (1 << s)


def graph_link(rows, clock, event, reverse=False):
    """Write only a vacant slot. On rejection keep the preallocated rows unchanged."""
    if (type(clock) is not int or not 0 <= clock <= 65536 or
            type(event) is not tuple or len(event) != 4 or
            any(type(z) is not int for z in event) or type(reverse) is not bool):
        return None
    i, src, dst, op = event
    if (not 1 <= i <= 65536 or i != clock + (0 if reverse else 1)
            or src != i - 1 or dst != i or op not in (1 << 31, (1 << 31) + 1)):
        return None
    d = 65536 - i
    s, off = graph_address(d) if d else (16, 0)
    if rows[s][off] != (event if reverse else None):
        return None
    rows[s][off] = None if reverse else event
    return clock - 1 if reverse else clock + 1


def _graph_storage_checks():
    # Independent oracle for the tile transition rule, including both entry bits.
    for w in range(2, 10):
        for entry in (1, 2, 3):
            exits = [0] * (w + 1)
            for z in range(1 << (w + 1)):
                if (1 << (z >> w)) & entry:
                    exits[(z & (z >> 1)).bit_count()] |= 1 << (z & 1)
            require(exits == [_graph_exit(entry, w, c) for c in range(w + 1)],
                    "tile endpoint automaton")
    # Count distinct count vectors, never the multiplicity of realizing streams.
    paths = [0, 1, 0, 0]
    for w in GRAPH_WIDTHS:
        nxt = [0] * 4
        for entry in (1, 2, 3):
            for c in range(w + 1):
                dest = _graph_exit(entry, w, c)
                if dest:
                    nxt[dest] += paths[entry]
        paths = nxt
    low, high = 1056**62 * 64, 1057**62 * 65
    require(639 * 2**628 < 2**638 < 639 * low and
            low <= sum(paths) <= high < 2**629, "boundary packing and ball bounds")
    require(len(_GRAPH_COLUMNS) == len(_GRAPH_INDEX) == 640 and
            set(_GRAPH_INDEX) == set(range(640)), "check columns")
    u, v, w = 1, 0, 0
    for _ in range(65535):
        u, v, w = u + w, u + v, v
    require(2**53173 < u + v + w < 2**53174, "every-position class count")
    require((GRAPH_MOD - 1).bit_length() == 16, "endpoint class count")
    invalid = (1056 * 1057**61) * 65
    for bad in (-1, 1 << 640, _graph_code(high), _graph_code(invalid), 769):
        require(graph_decode(bad) is None, "bad length, syndrome or path accepted")


def _graph_fault_checks(counts):
    code = graph_encode(counts)
    require(graph_decode(code) == counts and _graph_syndrome(code) == 0 and
            code.bit_count() % 2 == 0, "clean SECDED record")
    pairs = 0
    for i, col in enumerate(_GRAPH_COLUMNS):
        flip = code ^ (1 << i)
        require(_graph_syndrome(flip) == col and graph_decode(flip) == counts,
                "single-bit correction")
        for j in range(i):
            require(graph_decode(flip ^ (1 << j)) is None, "double-bit rejection")
            pairs += 1
    require(pairs == 204480, "pair coverage")
    # Data bit 10 has column 3. Removing global parity makes 0,1 mimic 10.
    require(_graph_syndrome(3) == _graph_syndrome(1 << 10) == 3,
            "uncorrectable pair without extension")
    other = (0,) * 62 + (1,)
    require(graph_decode(3 ^ (1 << 10)) == other and
            graph_encode(other) == (3 ^ (1 << 10) ^ (1 << 639)),
            "three-bit channel exceeds guarantee")


def _graph_path_checks():
    # The final row has the distance-zero head. Earlier rows have width 2**s.
    rows = [[None] * (1 << s) for s in range(16)] + [[None]]
    require(sum(GRAPH_WIDTHS) == sum(map(len, rows)) == 65536, "shell geometry")
    cursor = prev = 0
    digits, answers = [], []
    for w in GRAPH_WIDTHS:
        subtotal = 0
        for _ in range(w):
            stamp = cursor + 1
            bit = int(stamp % 5 in (0, 1, 3))
            edge = prev * bit
            event = (stamp, stamp - 1, stamp, (2 << 30) | edge)
            cursor = graph_link(rows, cursor, event)
            require(cursor == stamp, "stamped append")
            prev = bit
            subtotal += edge
        digits.append(subtotal)
        # Products are one exactly at stamps 6,11,16,... .
        answers.append(((cursor - 1) // 5) % GRAPH_MOD)
    tail = rows[16][0]
    require(graph_link(rows, cursor - 1, tail) is None and
            graph_link(rows, cursor, tail) is None and
            graph_link(rows, cursor, tail[:3] + (tail[3] ^ 1,), True) is None and
            rows[16][0] == tail, "overwrite, stale stamp or wrong inverse")
    rotated = 0
    for s, row in enumerate(rows):
        for off, event in enumerate(row):
            d = (1 << s) + off if s < 16 else 0
            i = 65536 - d
            c = int(i > 1 and i % 5 == 1)
            require(event == (i, i - 1, i, (2 << 30) + c), "stamped LINK retrieval")
            rotated += row[(off + 1) % len(row)] != event
    require(rotated == 65534 and sum(len(row) - 1 for row in rows) == 65519,
            "rotated-offset and shell-only nulls")
    for i in range(65536, 0, -1):
        d = 65536 - i
        s, off = graph_address(d) if d else (16, 0)
        cursor = graph_link(rows, cursor, rows[s][off], reverse=True)
        require(cursor == i - 1, "inverse stamp")
    require(cursor == 0 and all(e is None for row in rows for e in row), "log undo")
    mixed = tuple(digits)
    ones = (1055,) + GRAPH_WIDTHS[1:]
    require(sum(ones) % GRAPH_MOD == 14 and
            sum(w - 1 for w in GRAPH_WIDTHS) == sum(ones) - 62, "lost carry null")
    _graph_fault_checks(ones)
    tape = tuple(range(65521, 65536)) + tuple((i * 1999) % 65536 for i in range(48))
    wrapped = [(j * 1056 - 1) % GRAPH_MOD for j in range(1, 63)] + [14]
    for counts, oracle in ((mixed, answers), (ones, wrapped)):
        clean = graph_decode(graph_encode(counts))
        require(clean == counts, "packed count round trip")
        for j, expected in enumerate(oracle):
            first, second = [], []
            restored, y = graph_read(tape, 0, clean, j, trace=first)
            _, y2 = graph_read(tape, 9, clean, j, trace=second)
            require(y == expected and y2 == (9 + y) % GRAPH_MOD and
                    first == second and len(first) == 374, "read oracle and trace")
            require(graph_read(restored, y, clean, j, -1) == (tape, 0), "inverse read")
    require(all(w % GRAPH_MOD + (w // GRAPH_MOD) * GRAPH_MOD == w
                for w in range(65536)) and 0 % GRAPH_MOD == 65521 % GRAPH_MOD,
            "overflow bank required")


def _graph_dirty_checks():
    def clean(x, b, hi, lo):
        lo ^= x
        b ^= lo
        lo ^= x
        return x, b, hi, lo

    def dirty(x, b, hi, lo):
        return x, b ^ x, hi, lo ^ hi

    damaged = 0
    for i in range(16):
        state = tuple((i >> j) & 1 for j in (3, 2, 1, 0))
        x, b, hi, lo = state
        a, z = clean(*state), dirty(*state)
        require(clean(*a) == dirty(*z) == state and a[2:] == state[2:]
                and a[1] == b ^ lo ^ x and z[1] == b ^ x, "four-bit gates")
        damaged += z[2:] != state[2:]
    require(damaged == 8 and dirty(0, 0, 1, 0) == (0, 0, 1, 1), "dirty word")
    # Borrow the overall parity bit illegally. Just one later channel error now fails.
    leaked = dirty(0, 0, 1, 0)[3] << 639
    require(graph_decode(1) == (0,) * 63 and graph_decode(leaked ^ 1) is None,
            "aliased parity consumes correction budget")

    def swap_twice(y):
        x, y = y, 0
        during = x
        x, y = y, x
        return (x, y), during

    require(swap_twice(0) == ((0, 0), 0) and swap_twice(1) == ((0, 1), 1),
            "two swaps restore endpoints but leak mid-flight")


def _graph_dtn_checks():
    # Interior block [[36,-12],[-12,48]], contacts indexed by interior then port.
    def transfer(a, b, c, d):
        return tuple(Fraction(z, 1584) for z in
                     (48*a + 12*c, 48*b + 12*d, 12*a + 36*c, 12*b + 36*d))

    a, b, c, d = transfer(6, 6, 8, 8)
    require(a == b != 0 and c == d != 0, "common-mode rank-one null")
    a, b, c, d = transfer(5, 1, 2, 7)
    require(a*d - b*c == Fraction(1, 48) and (8*a - 4*b, 8*c - 4*d) == (1, 0),
            "differential steering")
    s = 7 - 5*a - 2*c, -5*b - 2*d, -a - 7*c, 8 - b - 7*d
    require(s == (6, Fraction(-3, 4), Fraction(-3, 4), Fraction(27, 4)),
            "reciprocal DtN map")
    dissipation = 5*7**2 + 5**2 + 2*8**2 + 7*4**2 + 12 + 18
    currents = 8*s[0] - 4*s[1], 8*s[2] - 4*s[3]
    require(currents == (51, -33) and
            8*currents[0] - 4*currents[1] == dissipation == 540, "steering budget")


def check_graph():
    _graph_storage_checks()
    _graph_path_checks()
    _graph_dirty_checks()
    _graph_dtn_checks()
    return (
        "path bits 16 / 629 / 53174 | protected 630 / 639 / 640",
        "SECDED corrected 640 singles, rejected 204480 pairs | dirty 8/16",
        "65536 stamped reads | 126 boundary inverses | DtN rank 1/2, power 540",
    )


def block_lower(a, s, d):
    return (tuple(row + (0,)*len(d) for row in a)
            + tuple(u+v for u, v in zip(s, d, strict=True)))


def schur_gate(a, s, d):
    """Independent lower-block criterion with a two-dimensional new block."""
    h = complement(tr(d))
    if not spd(h):
        return False
    (p, q), (_, r) = h
    det = F(p*r-q*q)
    inv = ((r/det, -q/det), (-q/det, p/det))
    return spd(sub(complement(a), mm(tr(s), mm(inv, s))))


def transfer(ro, rn, s, k):
    return s*sum(ro**j * rn**(k-1-j) for j in range(k))


def check_expansion():
    rates = (-2, -1, -F(1, 2), 0, F(1, 2), 1, 2)
    for ro, rn, s in product(rates, repeat=3):
        m = ((ro, 0), (s, rn))
        margin = (1-ro*ro)*(1-rn*rn) - s*s
        strict = abs(ro) < 1 and abs(rn) < 1 and margin > 0
        require(margin == gate(m)[2] and strict == spd(complement(m)),
                "scalar expansion domain")
    h = F(3, 4)
    slow = ((h, 0), (0, 0))
    nil = ((0, h), (0, 0))
    zero = ((0, 0), (0, 0))
    grid = (zero, slow, nil, tr(nil), eye(2), ((F(1, 2), F(1, 4)), (0, h)))
    for a, s, d in product(grid, repeat=3):
        require(schur_gate(a, s, d) == spd(complement(block_lower(a, s, d))),
                "full block Schur comparison")
    bypass = ((0, 0), (0, F(1, 2)))
    require(schur_gate(slow, bypass, slow) and F(1, 4) > (1-h*h)**2,
            "misaligned scalar norm bound")
    require(not schur_gate(zero, slow, nil) and schur_gate(zero, slow, tr(nil)),
            "left versus right defect")
    rn, s = F(3, 5), F(12, 25)
    windows, energies = [], []
    for ro in (rn, F(7, 10), F(4, 5), F(9, 10)):
        m = ((ro, 0), (s, rn))
        require((min(gate(m)) > 0) == (ro < F(4, 5)), "rate interval")
        u = ((1, 0), (s/ro, 1))
        inv = ((1, 0), (-s/ro, 1))
        power, gains = eye(2), []
        for k in range(1, 13):
            power = mm(m, power)
            b = transfer(ro, rn, s, k)
            require(power == ((ro**k, 0), (b, rn**k))
                    and b == transfer(rn, ro, s, k), "true triangular transfer")
            d = ((ro**k, 0), (0, rn**k))
            phase = mm(mm(inv, d), mm(u, d))
            require(phase[1][0] == -ro**(k-1)*(ro-rn)*b and phase != power,
                    "phase separation changes transfer")
            gains.append(b)
        require(gains[-1] < gains[-2] < rn, "window tail")
        windows.append(tuple(i for i, b in enumerate(gains, 1) if b >= rn))
        energies.append(norm2(gains))
    require(windows[:2] == [(), (2, 3)] and energies[1] > energies[0],
            "safe rate change crosses wake threshold")
    require(gate(((F(7, 10), 0), (s, rn)))[2] == F(12, 125)
            and gate(((F(4, 5), 0), (s, rn)))[2] == 0, "strict boundary")
    require(transfer(rn, rn, s, 2) == F(72, 125) < rn
            < transfer(F(7, 10), rn, s, 2) == F(78, 125), "trigger flip")
    return ("expansion scalar=343 blocks=216 wake window empty -> 2..3 strict edge=4/5",)


def check_dwell_switch():
    v = F(99, 100)
    for ro, k, den, entries, scaled in (
            (F(3, 5), 3, 32, (19, -9, 0, 30), -732),
            (F(7, 10), 4, 128, (62, -43, 0, 118), 554384)):
        wake = transfer(ro, F(3, 5), F(12, 25), 2)
        require(k == 3 + int(wake >= F(3, 5)), "endogenous dwell")
        z = v**(2*k)
        m = ((z**9, F(4, 3)*(z**5-z)), (F(0), z))
        actual = tuple(rounded(t.numerator*den, t.denominator) for row in m for t in row)
        require(actual == entries, "nearest dyadic dwell block")
        a, b, _, d = actual
        require((den**2-a*a)*(den**2-d*d) - den**2*b*b == scaled,
                "rounded determinant")
        exact_pass = min(gate(m)) > 0
        device_pass = device_gate(*(t*(SCALE//den) for t in actual))
        require(exact_pass == (k == 3) and device_pass == (scaled > 0)
                and exact_pass != device_pass, "opposing dwell decisions")
    return ("trigger dwell 3 -> 4 | rounded determinant numerators -732,+554384",)


# Four independent binary factors for matched composition checks.
ECC, SHEAR, ROUTE, GROW = 1, 2, 4, 8
BOX = (1024, 768, 256)
TAPE = tuple(65535 - 13*j for j in range(63))
START = (0, 0, 0, (0, 0), (128, -256, 0))


def in_box(x):
    return all(type(t) is int and abs(t) <= b for t, b in zip(x, BOX, strict=True))


def advance(x, s, z, c, e):
    if (not in_box(x) or not arrow_gate(1023, c, e, 512)
            or any(type(t) is not int or t not in (-1, 1) for t in (s, z))):
        return None
    a, b, n = x
    if abs(-257*a + SCALE*s) > 258*SCALE:
        return None
    raw = (1023*a + SCALE*s, c*a + 512*b + 256*SCALE*z, e*a + 512*n)
    nxt = tuple(rounded(t, SCALE) for t in raw)
    if not in_box(nxt) or norm2(nxt) > 2*SQUARE:
        return None
    return nxt


def unpack(bank, mask):
    if mask & ECC:
        return graph_decode(bank)
    if type(bank) is not int or not 0 <= bank < 1 << 629:
        return None
    q, digits = bank, []
    for w in reversed(GRAPH_WIDTHS):
        q, c = divmod(q, w+1)
        digits.append(c)
    counts = tuple(reversed(digits))
    return counts if not q and _graph_rank(counts) == bank else None


def pack(counts, mask):
    return graph_encode(counts) if mask & ECC else _graph_rank(counts)


def clean_candidate(packet, digits, mask):
    """An output record must have a fresh error budget at publication."""
    if type(packet) is not int or not 0 <= packet < 1 << 640:
        return False
    if mask & ECC and (_graph_syndrome(packet) or packet.bit_count() & 1):
        return False
    return unpack(packet, mask) == digits


def swap(pair, h):
    a, b = pair
    mask = (a ^ b) & -h
    return a ^ mask, b ^ mask


def hybrid_step(state, event, mask, tape=TAPE):
    """Immutable boundary transaction. None publishes no data and advances no clock."""
    j, prev, bank, pair, x = state
    stamp, entry, tile = event
    if (type(mask) is not int or not 0 <= mask < 16
            or type(j) is not int or not 0 <= j < 63
            or type(stamp) is not int or stamp != j+1
            or type(entry) is not int or entry != prev or type(prev) is not int or prev not in (0, 1)
            or type(tile) is not int or not 0 <= tile < (1 << GRAPH_WIDTHS[j])
            or len(x) != 3 or not in_box(x) or len(pair) != 2
            or ((j <= 21 or not (mask & GROW)) and x[2] != 0)
            or any(type(a) is not int or not 0 <= a < GRAPH_MOD for a in pair)):
        return None
    old = unpack(bank, mask)
    if old is None or any(old[j:]):
        return None
    possible = 1
    for w, digit in zip(GRAPH_WIDTHS[:j], old[:j]):
        possible = _graph_exit(possible, w, digit)
    if not (possible & (1 << prev)):
        return None
    h = int(bool(mask & ROUTE) and x[0]+x[1] >= 0)
    count = (tile & ((tile << 1) | prev)).bit_count()
    new = old[:j] + (count,) + old[j+1:]
    packet = pack(new, mask)
    if not clean_candidate(packet, new, mask):
        return None
    if mask & ROUTE:
        restored, y = graph_read(tape, pair[0], new, j)
        require(restored == tape, "tape before publication")
    else:
        y = (pair[0] + sum(new)) % GRAPH_MOD
    routed = swap((y, pair[1]), h)
    s = 2*(routed[0] & 1)-1
    z = 2*((routed[0] ^ routed[1]) & 1)-1
    c = 16*s if mask & SHEAR else 0
    e = 16 if mask & GROW and j >= 21 else 0
    nxt = advance(x, s, z, c, e)
    if nxt is None:
        return None
    last = tile >> (GRAPH_WIDTHS[j]-1)
    return (j+1, last, packet, routed, nxt), (y-pair[0]) % GRAPH_MOD, h


def undo_graph(after, event, h, mask):
    """Reverse on logical records with retained input and the frozen control bit."""
    tick, last, packet, pair, _ = after
    stamp, entry, tile = event
    j = tick-1
    digits = unpack(packet, mask)
    require(stamp == tick and last == tile >> (GRAPH_WIDTHS[j]-1), "inverse port")
    y, other = swap(pair, h)
    if mask & ROUTE:
        _, y = graph_read(TAPE, y, digits, j, -1)
    else:
        y = (y-sum(digits)) % GRAPH_MOD
    edge_sum = (tile & (tile >> 1)).bit_count() + (entry & tile)
    require(digits[j] == edge_sum, "inverse digit")
    before = digits[:j] + (0,) + digits[j+1:]
    return j, entry, pack(before, mask), (y, other)


def stream_cases():
    """Independent scalar replay. Low bit of a tile is its earliest event."""
    i = prev = total = 0
    for j, w in enumerate(GRAPH_WIDTHS):
        entry = prev
        tile = 0
        for bit in range(w):
            i += 1
            value = int(i % 5 in (0, 1, 3))
            tile |= value << bit
            total += prev*value
            prev = value
        yield (j+1, entry, tile), total % GRAPH_MOD


def reference_tick(x, pair, answer, mask, j):
    """Rational plant plus feedback, separate direct-prefix route and rounding."""
    a, b, n = (F(t, SCALE) for t in x)
    h = int(bool(mask & ROUTE) and a >= -b)
    pair = ((pair[0]+answer) % GRAPH_MOD, pair[1])
    if h:
        pair = pair[::-1]
    s = 1 if pair[0] % 2 else -1
    z = 1 if sum(pair) % 2 else -1
    u = -F(257, 1024)*a + F(s, 1024)
    require(abs(u) <= F(129, 512), "reference channel")
    raw = (F(5, 4)*a+u, b/2 + F(z, 4) + (s*a/64 if mask & SHEAR else 0),
           n/2 + (a/64 if mask & GROW and j >= 21 else 0))

    def nearest(t):
        v = abs(t)*SCALE + F(1, 2)
        i = v.numerator // v.denominator
        return i if t >= 0 else -i

    result = tuple(map(nearest, raw))
    require(all(abs(t*SCALE-q)*2 <= 1 for t, q in zip(raw, result)), "rounding budget")
    return pair, result, h


def check_envelope():
    for x in product(*[(-bound, bound) for bound in BOX]):
        for s, z, c, e in product((-1, 1), (-1, 1), (-16, 0, 16), (0, 16)):
            require(advance(x, s, z, c, e) is not None, "invariant box corners")
    require(norm2(BOX) == 13*SQUARE//8, "joint energy bound")
    require(advance(START[-1], 1, 1, 32, 32) is None, "joint veto before commit")
    for n in range(-2*SCALE, 2*SCALE+1):
        q = rounded(n, SCALE)
        require(abs(q*SCALE-n) <= SCALE//2 and q == -rounded(-n, SCALE),
                "rounding symmetry")
    require(rounded(-512, SCALE) == -1 and rounded(512, SCALE) == 1, "tie policy")
    return ("box corners=192 closed energy<=13/8 B=129/512 C=2",)


def check_hybrid():
    zeros = (0,)*63
    require(all(not clean_candidate(1 << i, zeros, 15) for i in range(640)),
            "correctable but dirty candidate")
    cases = tuple(stream_cases())
    # Control with the second sign supplied by register 1 alone. With no
    # swaps it stays even. Verify this trajectory rather than assuming it.
    control_x, y = START[-1], 0
    for j, (_, answer) in enumerate(cases):
        require(sum(control_x[:2]) < 0, "inactive trigger null")
        y = (y+answer) % GRAPH_MOD
        s = 2*(y & 1)-1
        control_x = advance(control_x, s, -1, 16*s, 16 if j >= 21 else 0)
        require(control_x is not None, "control budgets")
    runs = {}
    for mask in range(16):
        state = START
        log = []
        for j, (event, correct) in enumerate(cases):
            result = hybrid_step(state, event, mask)
            require(result is not None, "valid boundary rejected")
            nxt, answer, trigger = result
            require(answer == correct and undo_graph(nxt, event, trigger, mask) == state[:4],
                    "composite answer or inverse")
            require((nxt[3], nxt[4], trigger) ==
                    reference_tick(state[4], state[3], correct, mask, j), "hybrid oracle")
            digits = unpack(nxt[2], mask)
            require(sum(digits) % GRAPH_MOD == correct and not any(digits[j+1:]),
                    "boundary invariant")
            if mask & ECC:
                bit = 1 << ((17*j + 5) % 640)
                require(bit != 1 << 639, "distinct errors")
                faulty = state[:2] + (state[2] ^ bit,) + state[3:]
                require(hybrid_step(faulty, event, mask) == result, "single before trigger")
                double = state[:2] + (faulty[2] ^ (1 << 639),) + state[3:]
                require(hybrid_step(double, event, mask) is None, "double before trigger")
            log.append((nxt[1], digits, nxt[3], nxt[4][:2], trigger, nxt[4][2]))
            state = nxt
        runs[mask] = log
    for mask, log in runs.items():
        require(log == runs[mask ^ ECC], "intact transport equivalence")
        require([r[:-1] for r in log] == [r[:-1] for r in runs[mask ^ GROW]],
                "growth changed old output, graph or trigger")
    full = runs[15]
    require({row[4] for row in full} == {0, 1}
            and any(row[-1] for row in full[21:]) and not any(row[-1] for row in full[:21]),
            "nonvacuous trigger and growth")
    require(any(a[3] != b[3] for a, b in zip(full, runs[11])) and
            any(a[3] != b[3] for a, b in zip(full, runs[13])), "route and shear effects")
    for bad in ((2, 0, 0), (1, 1, 0), (1, 0, 1 << 1056)):
        require(hybrid_step(START, bad, 15) is None, "malformed transaction")
    require(sum(r[4] for r in full) == 42, "swap count")
    return (f"hybrid masks=16 pairs=6 triples=4 ticks=1008 swaps=0->{sum(r[4] for r in full)}",
            "online correct/reject pairs=504 zero-shock growth at tile 22")


def check_shell_commit():
    """Replay the wrapping stream with both shell and protected boundary storage."""
    rows = [[None]*(1 << s) for s in range(16)] + [[None]]
    state, clock, direct = START, 0, 0
    for j, width in enumerate(GRAPH_WIDTHS):
        event = j+1, int(j > 0), (1 << width)-1
        staged = hybrid_step(state, event, 15)
        require(staged is not None, "wrapping stream")
        after, answer, h = staged
        require(undo_graph(after, event, h, 15) == state[:4], "wrap inverse")
        # Build an unpublished suffix. No clock is advanced on an ECC veto.
        staged_clock = clock
        for i in range(clock+1, clock+width+1):
            row = (i, i-1, i, (2 << 30) + int(i > 1))
            staged_clock = graph_link(rows, staged_clock, row)
            require(staged_clock == i, "shell staging")
        if j == 21:
            bad = state[:2] + (state[2] ^ 3,) + state[3:]
            require(hybrid_step(bad, event, 15) is None, "birth veto")
            for i in range(staged_clock, clock, -1):
                row = (i, i-1, i, (2 << 30) + 1)
                staged_clock = graph_link(rows, staged_clock, row, reverse=True)
            require(staged_clock == clock, "shell rollback")
            for i in range(clock+1, clock+width+1):
                row = (i, i-1, i, (2 << 30) + 1)
                staged_clock = graph_link(rows, staged_clock, row)
            require(staged_clock == clock+width, "vacancies restored")
        for i in range(clock+1, staged_clock+1):
            d = 65536-i
            s, off = graph_address(d) if d else (16, 0)
            row = rows[s][off]
            require(row[0] == i, "full shell address")
            direct = (direct + (row[3] & 1)) % GRAPH_MOD
        require(answer == direct == (staged_clock-1) % GRAPH_MOD, "joint shell and code")
        state, clock = after, staged_clock
    require(clock == 65536 and direct == 14 and (clock-2) % GRAPH_MOD == 13,
            "inclusive versus exclusive endpoint")
    return ("shell + protected growth wrap=14 truncated=13 birth rollback=1056",)


def check_isolation():
    def latch(base, opened, read):
        if not opened:
            return base
        return base + read()

    def poison():
        raise ArithmeticError("closed branch evaluated")

    base = F(1, 2)
    require(latch(base, False, poison) is base and latch(base, True, lambda: F(1, 4)) == F(3, 4),
            "branch before side evaluation")
    old, extra = (128, -129), 2
    require(sum(old) < 0 <= sum(old)+extra, "new lane changes trigger")
    require(F(sum(old), 2) != F(sum(old), 3), "shared normalization at zero birth")
    # A negative sub-grid observation rounds to the nonnegative branch.
    score = -F(1, SCALE)
    require(score < 0 <= rounded(score.numerator, score.denominator), "rounding changes branch")
    return ("closed gate isolated | shared normalization and new trigger killed",)


# Reference wire format uses byte offsets, without native padding.
META = Struct("<hhhHHBBI")
REPORT = Struct("<IIII")
LOAN = Struct("<64H")
TAPE_IMAGE = LOAN.pack(*TAPE, 0)
NONE32 = (1 << 32)-1


def serialize(state):
    j, prev, bank, pair, x = state
    return bank.to_bytes(80, "little") + META.pack(*x, *pair, prev, j, 0)


def wire_tick(before, port, mask, tape_image=TAPE_IMAGE):
    """Return (published image, status record). Rejects preserve the input image."""
    reject = before, REPORT.pack(1, NONE32, NONE32, NONE32)
    if len(before) != 96 or len(port) != 144 or len(tape_image) != 128:
        return reject
    a, b, n, y, z, prev, j, reserved = META.unpack_from(before, 80)
    words = LOAN.unpack(tape_image)
    if reserved or words[-1] or any(port[140:]):
        return reject
    bank = int.from_bytes(before[:80], "little")
    state = j, prev, bank, (y, z), (a, b, n)
    event = (int.from_bytes(port[:4], "little"), int.from_bytes(port[4:8], "little"),
             int.from_bytes(port[8:140], "little"))
    result = hybrid_step(state, event, mask, words[:-1])
    if result is None:
        return reject
    after, answer, h = result
    corrected = int(bool(mask & ECC) and bank.bit_count() % 2)
    return serialize(after), REPORT.pack(0, answer, h, corrected)


def limb_rank(digits):
    """Least significant limb first. Test the proposed fixed-width multiply and divide."""
    limbs = [0]*20
    for w, digit in zip(GRAPH_WIDTHS, digits, strict=True):
        carry = digit
        for i, v in enumerate(limbs):
            t = v*(w+1) + carry
            require(0 <= t < 1 << 43, "limb multiply width")
            carry, limbs[i] = divmod(t, 1 << 32)
        require(not carry, "rank overflow")
    rank = sum(v << (32*i) for i, v in enumerate(limbs))
    for w, digit in reversed(tuple(zip(GRAPH_WIDTHS, digits, strict=True))):
        rem = 0
        for i in range(19, -1, -1):
            t = (rem << 32) | limbs[i]
            require(t < 1 << 43, "limb divide width")
            limbs[i], rem = divmod(t, w+1)
        require(rem == digit, "unpacked limb")
    require(not any(limbs), "rank residual")
    return rank


def independent_code(rank):
    """Generate parity by enumerating the set data columns, without parity masks."""
    checks = index = 0
    for column in range(3, 640):
        if column.bit_count() == 1:
            continue
        if (rank >> index) & 1:
            checks ^= column
        index += 1
    require(index == 629, "data column count")
    word = (rank << 10) + checks
    return word + ((word.bit_count() % 2) << 639)


def check_wire_oracle():
    """Check the full output images, even fields shared by the two execution paths."""
    cases = []
    digits = [0]*63
    cursor = prev_sum = 0
    for (order, carry, tile), answer in stream_cases():
        cursor += GRAPH_WIDTHS[order-1]
        direct = (cursor-1)//5
        require(direct == answer, "analytic stream prefix")
        digits[order-1] = direct-prev_sum
        prev_sum = direct
        rank = limb_rank(digits)
        last = int(cursor % 5 in (0, 1, 3))
        port = order.to_bytes(4, "little") + carry.to_bytes(4, "little")
        port += tile.to_bytes(136, "little")
        cases.append((port, answer, last, rank, independent_code(rank)))
    tested = 0
    for mask in range(16):
        frame = serialize(START)
        pair, x = (0, 0), (128, -256, 0)
        for j, (port, answer, last, rank, protected) in enumerate(cases):
            pair, x, h = reference_tick(x, pair, answer, mask, j)
            payload = protected if mask & ECC else rank
            expected = payload.to_bytes(80, "little")
            expected += b"".join(t.to_bytes(2, "little", signed=True) for t in x)
            expected += b"".join(t.to_bytes(2, "little") for t in pair)
            expected += bytes([last, j+1]) + bytes(4)
            report = (answer << 32 | h << 64).to_bytes(16, "little")
            frame, msg = wire_tick(frame, port, mask)
            require(frame == expected and msg == report, "all state and report bytes")
            tested += 1
    require(tested == 1008, "wire scope")
    return (f"wire differential transactions={tested} compared bytes={tested*112}",)


def check_wire():
    frame = serialize(START)
    require(len(frame) == 96 and frame[80:84] == bytes((128, 0, 0, 255)), "state ABI")
    rejects = 0
    for event, expected in stream_cases():
        j, prev, tile = event
        port = Struct("<II").pack(j, prev) + tile.to_bytes(132, "little") + bytes(4)
        after, msg = wire_tick(frame, port, 15)
        ok, answer, trigger, corrected = REPORT.unpack(msg)
        require((ok, answer, corrected) == (0, expected, 0) and trigger in (0, 1), "wire output")
        require(wire_tick(frame, port, 15, bytes(128)) == (after, msg), "tape independence")
        single = bytes([frame[0] ^ 1]) + frame[1:]
        require(wire_tick(single, port, 15) ==
                (after, REPORT.pack(0, expected, trigger, 1)), "wire corrected image")
        double = bytes([frame[0] ^ 3]) + frame[1:]
        for bad, packet in ((double, port), (frame[:-1], port), (frame, port[:-1]),
                            (frame, port[:-1]+bytes([1])), (frame[:-1]+bytes([1]), port)):
            require(wire_tick(bad, packet, 15) ==
                    (bad, REPORT.pack(1, NONE32, NONE32, NONE32)), "wire abort")
            rejects += 1
        for loan in (TAPE_IMAGE[:-1], TAPE_IMAGE[:-1]+bytes([1])):
            require(wire_tick(frame, port, 15, loan) ==
                    (frame, REPORT.pack(1, NONE32, NONE32, NONE32)), "tape veto")
            rejects += 1
        frame = after
        bank = int.from_bytes(frame[:80], "little")
        digits = graph_decode(bank)
        require(limb_rank(digits) == (bank >> 10) & ((1 << 629)-1), "wire limbs")
    ones = (1055,) + GRAPH_WIDTHS[1:]
    require(limb_rank(ones) == _graph_rank(ones), "high rank limbs")
    require(rejects == 441, "wire rejection coverage")
    return (f"wire state=96 input=144 tape=128 status=16 bytes | no-write vetoes={rejects}",)


def main():
    check_source()
    for group in (check_gates, check_switching, check_dynamics, check_precision,
                  check_graph, check_expansion, check_dwell_switch, check_envelope,
                  check_hybrid, check_shell_commit, check_isolation, check_wire_oracle,
                  check_wire):
        for message in group():
            print("PASS", message)
    print("PASS exact reference only | NO_FORCED_LINK")


if __name__ == "__main__":
    main()
