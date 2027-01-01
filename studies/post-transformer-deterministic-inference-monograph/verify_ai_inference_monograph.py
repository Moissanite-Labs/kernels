"""Exact finite certificates for the deterministic reversible-contraction envelope.

No files or third-party modules are read. Run with python3 -I -B.
All checks remain active with optimisation. Only integer and rational data
are used. The infinite-quantifier arguments are in the accompanying text.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


class Failure(Exception):
    """An expectation failed, including a deliberately falsified one."""


def require(ok, label):
    if not ok:
        raise Failure(label)


def equal(actual, expected, label):
    if actual != expected:
        raise Failure(f"{label} ({actual!r} != {expected!r})")


def ceilq(x):
    return -(-x.numerator // x.denominator)


def width(n):
    require(n > 0, "positive alphabet")
    return (n - 1).bit_length()


# Exact dense arithmetic. Matrices are tuples of rows.
def matrix(m, n, fn):
    return tuple(tuple(fn(i, j) for j in range(n)) for i in range(m))


def eye(n):
    return matrix(n, n, lambda i, j: int(i == j))


def tr(a):
    return tuple(zip(*a))


def scale(c, a):
    return tuple(tuple(c * x for x in row) for row in a)


def plus(a, b, c=1):
    require(len(a) == len(b) and len(a[0]) == len(b[0]), "sum shape")
    return matrix(len(a), len(a[0]), lambda i, j: a[i][j] + c * b[i][j])


def mul(a, b):
    require(len(a[0]) == len(b), "product shape")
    cols = tr(b)
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in cols)
                 for row in a)


def kron(a, b):
    return tuple(tuple(x * y for x in row for y in r) for row in a for r in b)


def power(a, n):
    out = eye(len(a))
    for _ in range(n):
        out = mul(out, a)
    return out


def inverse(a):
    n = len(a)
    aug = [list(r + s) for r, s in zip(a, eye(n))]
    for i in range(n):
        p = next(j for j in range(i, n) if aug[j][i])
        aug[i], aug[p] = aug[p], aug[i]
        aug[i] = [F(v, aug[i][i]) for v in aug[i]]
        for j in range(n):
            if i != j:
                aug[j] = [x - aug[j][i] * y for x, y in zip(aug[j], aug[i])]
    out = tuple(tuple(r[n:]) for r in aug)
    equal(mul(a, out), eye(n), "inverse")
    return out


def det2(a):
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def defect(a, cap=1):
    return plus(scale(cap ** 2, eye(len(a[0]))), mul(tr(a), a), -1)


def psd(a, strict=False):
    equal(a, tr(a), "symmetric input")
    rows = [list(r) for r in a]
    for i, row in enumerate(rows):
        pivot = row[i]
        if pivot < 0 or (pivot == 0 and (strict or any(row[i:]))):
            return False
        if pivot:
            for lower in rows[i+1:]:
                ratio = F(lower[i], pivot)
                for j in range(i, len(row)):
                    lower[j] -= ratio * row[j]
    return True


def energy(column):
    return sum(row[0] ** 2 for row in column)


def column(a, j):
    return tuple((r[j],) for r in a)


def woodbury(U, V):
    n, f = len(U), len(U[0])
    equal(mul(tr(V), V), eye(f), "frame")
    x = tuple(u + v for u, v in zip(U, V))
    y = tuple(v + tuple(-z for z in u) for u, v in zip(U, V))
    h = plus(mul(U, tr(V)), mul(V, tr(U)), -1)
    equal(mul(x, tr(y)), h, "skew factors")
    small = plus(eye(2 * f), mul(tr(y), x))
    z = mul(mul(x, inverse(small)), tr(y))
    rot = plus(eye(n), z, -2)
    equal(mul(rot, plus(eye(n), h)), plus(eye(n), h, -1), "Cayley order")
    equal(mul(tr(rot), rot), eye(n), "orthogonality")
    return rot


def rotation_checks():
    V = ((1,), (0,))
    equal(woodbury(((0,), (0,)), V), eye(2), "zero shock")
    equal(woodbury(V, V), eye(2), "dependent columns")
    R = woodbury(((0,), (F(1, 2),)), V)
    equal(R, scale(F(1, 5), ((3, 4), (-4, 3))), "rotation")
    for G, expected in ((((0, 0), (1, 0)), -2), (((1, 0), (0, 0)), 0)):
        grad = scale(-2, mul(plus(G, tr(G), -1), V))
        equal(grad[1][0], expected, "projected derivative")
    return R


# Typed snapshots and field-lane correction. All field calculations use ints.
P = 65521
LANES = range(1, 6)


def walk(events, start, relations):
    table = {}
    clock = 0
    for stamp, u, rel, v in events:
        require(stamp > clock, "strict event order")
        table[u, rel] = (v, stamp)
        clock = stamp
    trace = []
    for rel in relations:
        if (start, rel) not in table:
            return None
        start, stamp = table[start, rel]
        trace.append((start, stamp))
    return tuple(trace)


def fit(samples):
    for triple in combinations(LANES, 3):
        def value(t):
            total = 0
            for i in triple:
                term = samples[i - 1]
                for j in triple:
                    if j != i:
                        term = term * (t - j) * pow(i - j, -1, P) % P
                total += term
            return total % P
        if sum(value(i) == samples[i - 1] for i in LANES) >= 4:
            return value(0)
    return None


def route_checks():
    require(all(P % n for n in range(2, 256)), "field")
    events = [(1, 0, 3, 1), (2, 1, 4, 2), (3, 1, 4, 5)]
    equal(walk(events, 0, [3, 4]), ((1, 1), (5, 3)), "typed rebind")
    equal(walk(events, 0, [3, 5]), None, "missing key")
    # One path against a chord, with nonquadratic vertex gauges.
    for residual, faulty in product((0, 3, P-1), range(6)):
        def probe(u, v, d, i):
            return (d + u*i + v*i*i + (v-u)*i**4) % P
        sample = []
        for i in LANES:
            path = probe(0, 1, 9, i) + probe(1, 2, 17, i)
            chord = probe(0, 2, 26 + residual, i)
            sample.append((chord - path + 19 * (faulty == i)) % P)
        equal(fit(sample), residual, "cycle intercept")
    equal(fit([0, 0, 2, 6, 0]), 2, "no double-lane promise")
    return events


# Column number equals bit position. Position zero is overall parity.
def payload(n):
    return n - 1 - width(n)


def syndrome(word):
    out = 0
    while word:
        low = word & -word
        out ^= low.bit_length() - 1
        word ^= low
    return out


def encode(data, n):
    require(n >= 4 and 0 <= data < 1 << payload(n), "page capacity")
    word = 0
    for i in range(1, n):
        if i & (i-1):
            word |= (data & 1) << i
            data >>= 1
    check = syndrome(word)
    while check:
        low = check & -check
        word |= 1 << low
        check ^= low
    return word | (word.bit_count() & 1)


def repair(word, n):
    c = syndrome(word)
    if word.bit_count() & 1:
        return word ^ (1 << c) if c < n else None
    return None if c else word


def unpack(word, n):
    val = 0
    for i in reversed(range(1, n)):
        if i & (i-1):
            val = 2 * val + ((word >> i) & 1)
    return val


def page_checks():
    for n in range(4, 705):
        p = payload(n)
        require((n << p) <= 1 << (n-1) < (n << (p+1)), "punctured bound")
        data = (1 << p) - 1
        code = encode(data, n)
        require(code.bit_length() <= n, "word length")
        equal(repair(code, n), code, "clean page")
        equal(unpack(code, n), data, "systematic payload")
    n = 640
    word = encode(19, n)
    for i in range(n):
        equal(repair(word ^ (1 << i), n), word, "single bit")
    for i, j in combinations(range(n), 2):
        equal(repair(word ^ (1 << i) ^ (1 << j), n), None, "double bit")
    equal(repair((1 << 512) | (1 << 128) | 1, n), None, "absent column")
    equal(payload(640), 629, "page bits")
    return word


HALF, QUARTER, RATE = F(1, 2), F(1, 4), F(7, 8)


def block(ro, rn, S):
    return ((ro, 0), (S, rn))


def core(L, ro, rn, S, b):
    shift = matrix(L, L, lambda i, j: int(i == j+1))
    return plus(kron(eye(L), block(ro, rn, S)), kron(shift, eye(2)), b)


def birth(ro, rn, S):
    return max(ro, rn) < 1 and S*S < (1-ro*ro)*(1-rn*rn)


def depth(u, v, s):
    return max(u, v) <= 1 and not (u == v == 1 and s != 0)


def beta(k, h, ro, rn, b, S):
    if k <= h:
        return 0
    t = k-h
    return comb(k, h)*b**h*S*sum(ro**i * rn**(t-1-i) for i in range(t))


def peak(gain, N, M):
    return M * (N if not gain else min(N, ceilq(F(1, gain))))


def bins(gain, N, M):
    out = {}
    for j, ell in product(range(N), range(M)):
        y = (gain*j) // 1
        out.setdefault(y, []).append((j, ell))
    return out


def rank_check(gain, N, M, page_size=None):
    fibres = bins(gain, N, M)
    largest = max(map(len, fibres.values()))
    equal(largest, peak(gain, N, M), "composite multiplicity")
    for y, pairs in fibres.items():
        start = ceilq(F(y, gain)) if gain else 0
        for rank, pair in enumerate(pairs):
            j, ell = pair
            equal((j-start)*M + ell, rank, "rank")
            if page_size is not None:
                require(y < 16, "metadata bin")
                data = (rank << 626) | y
                recovered = repair(encode(data, page_size) ^ (1 << 9), page_size)
                decoded = unpack(recovered, page_size)
                equal(decoded & 15, y, "published bin")
                rank = decoded >> 626
            offset, history = divmod(rank, M)
            equal((start+offset, history), pair, "undo")
    return width(largest)


def recovery_checks(R):
    cases = 0
    for ro, rn, b, S in ((HALF, HALF, QUARTER, F(1, 3)), (0, 0, 0, 1),
                         (QUARTER, HALF, HALF, QUARTER), (1, 0, 1, 2)):
        T = kron(core(3, ro, rn, S, b), R)
        state = column(eye(12), 0)
        feature = column(eye(2), 0)
        for k in range(7):
            for h in range(3):
                gain = beta(k, h, ro, rn, b, S)
                idx = 4*h+2
                equal(mul(tr(feature), state[idx:idx+2])[0][0], gain,
                      "projected matrix power")
                rank_check(gain, 9, 3)
                cases += 1
            state, feature = mul(T, state), mul(R, feature)
    for num, den, N, M in product(range(10), range(1, 8), (1, 2, 13), (1, 2, 3)):
        gain = F(num, den)
        bits = rank_check(gain, N, M)
        for W in range(8):
            D = (1 << W) // M
            equal(bits <= W, D >= N or (D >= 1 and D*gain >= 1), "inverse threshold")
    return cases


# Stein certificates. For triangular Z solve the actual linear equations
# by a traversal of both indices. No spectral or floating-point routine.
def stein(Z, q, forward):
    n = len(Z)
    indices = range(n-1, -1, -1) if forward else range(n)
    left = tr(Z) if forward else Z
    right = tr(left)
    p = [[0]*n for _ in indices]
    for i in indices:
        for j in indices:
            rest = sum(left[i][l]*p[l][m]*right[m][j]
                       for l in range(n) if left[i][l]
                       for m in range(n) if right[m][j])
            p[i][j] = F(int(i == j) + q*rest, 1-q*Z[i][i]*Z[j][j])
    result = tuple(map(tuple, p))
    equal(result, plus(eye(n), mul(mul(left, result), right), q), "Stein residual")
    require(psd(result, True), "positive solution")
    return result


def phi(u, v, s, C, q):
    w, A, B, D = 1-q, 1-q*u*u, 1-q*v*v, 1-q*u*v
    return D**2*(C*A-w)*(C*B-w) - q*w*s*s*(C*(1-q*q*u*u*v*v)-w)


def stein_checks():
    cases = 0
    for u, v, s, q in product((0, F(6, 7), 1), (0, F(4, 7), F(6, 7), 1),
                              (0, QUARTER, F(4, 7)), (QUARTER, HALF, F(4, 5))):
        J = block(u, v, s)
        A, B, D = 1-q*u*u, 1-q*v*v, 1-q*u*v
        for forward in (True, False):
            p = stein(J, q, forward)
            equal(det2(p), F(1+q*s*s/D**2, A*B), "Stein determinant")
            equal(p[0][0]+p[1][1], F(A+B+q*s*s*(1+q*u*v)/D, A*B), "Stein trace")
            for C in (1, F(3, 2), 2):
                test = plus(scale(C, eye(2)), p, q-1)
                equal(det2(test)*A*B*D**2, phi(u, v, s, C, q), "budget polynomial")
                equal(psd(test), phi(u, v, s, C, q) >= 0, "closed pivots")
                cases += 1
    for L, q in product((1, 2, 4), (F(1, 3), F(4, 5), F(19, 20))):
        Z = scale(1/RATE, core(L, HALF, HALF, HALF, QUARTER))
        for direction in (True, False):
            p = stein(Z, q, direction)
            require(psd(plus(scale(2, eye(2*L)), p, q-1)), "full depth budget")
    require(depth(1, HALF, 2) and depth(1, 1, 0), "scaled contacts")
    require(not depth(1, 1, QUARTER), "scaled Jordan exclusion")
    require(not psd(((0, 1), (1, 1))), "reject nonzero residual row")
    equal(phi(F(6, 7), F(6, 7), F(4, 7), F(3, 2), F(4, 5)) < 0,
          True, "smaller budget veto")
    return cases


def polynomial_product(*args):
    out = [1]
    for factor in args:
        r = [0]*(len(out)+len(factor)-1)
        for i, a in enumerate(out):
            for j, b in enumerate(factor):
                r[i+j] += a*b
        out = r
    return out


def polynomial_value(p, x):
    return sum(c*x**i for i, c in enumerate(p))


def patch_certificate():
    u = v = F(6, 7)
    s, C = F(4, 7), 2
    # Homogenise Phi with q=x/(1+x), multiplying by (1+x)^4.
    D = [1, 1-u*v]
    positive = polynomial_product(D, D, [C-1, C*(1-u*u)], [C-1, C*(1-v*v)])
    negative = polynomial_product([0, s*s], [C-1, 2*C-1, C*(1-u*u*v*v)]) + [0]
    p = [7**8*(a-b) for a, b in zip(positive, negative)]
    equal(p, [5764801, 7294238, -372155, -440804, 114244], "quartic")
    left = [sum(p[i]*4**i*comb(4-i, j-i) for i in range(j+1)) for j in range(5)]
    right = [sum(p[i]*4**(i-j)*comb(i, j) for i in range(j, 5)) for j in range(5)]
    equal(left, [5764801, 52236156, 116165182, 70469644, 30022281], "left patch")
    equal(right, [30022281, 12404870, 5305621, 1387100, 114244], "right patch")
    require(min(left+right) > 0, "all-discount certificate")
    # Five-point identity test is conclusive here since degree <= 4.
    for x in range(5):
        equal(polynomial_value(p, x), 7**8*(1+x)**4*phi(u, v, s, C, F(x, 1+x)),
              "homogenisation")
        equal(polynomial_value(left, x),
              (1+x)**4*polynomial_value(p, F(4*x, 1+x)), "compact interval")
        equal(polynomial_value(right, x), polynomial_value(p, 4+x), "tail")


TABLE = (
    (F(1, 8), F(3, 32), 22, 5, 642, F(35, 64), True, True, False),
    (QUARTER, F(3, 16), 12, 4, 641, HALF, False, True, False),
    (F(1, 3), QUARTER, 8, 3, 640, F(65, 144), False, True, True),
    (HALF, F(3, 8), 6, 3, 640, F(5, 16), False, True, True),
)


def integer_projection(T, R, gain):
    # Pre-evaluated integer coefficients. All subsequent operations use ints.
    def scaled(a):
        rows = scale(120, a)
        require(all(v.denominator == 1 for row in rows for v in row), "exact lift")
        require(max(sum(map(abs, row)) for row in rows) <= 210, "row sum")
        return tuple(tuple(int(v) for v in row) for row in rows)

    step, axis = scaled(T), scaled(R)
    require(120**6 <= 30*210**6 < 2**52, "signed width")
    for j in range(16):
        z = scale(j, column(eye(8), 0))
        e = ((1,), (0,))
        for i in range(1, 4):
            z, e = mul(step, z), mul(axis, e)
            require(max(abs(x[0]) for x in z) <= j*210**i, "state bound")
            require(max(abs(x[0]) for x in e) <= 210**i, "axis bound")
        dot = mul(tr(e), z[6:])[0][0]
        equal(F(dot, 120**6), j*gain, "integer read")
        equal(dot // 120**6, (j*gain) // 1, "integer floor")


def table_checks(R):
    patch_certificate()
    for row in TABLE:
        S = row[0]
        gain = beta(3, 1, HALF, HALF, QUARTER, S)
        T = kron(core(2, HALF, HALF, S, QUARTER), R)
        integer_projection(T, R, gain)
        projected = mul(tr(column(power(R, 3), 0)), column(power(T, 3), 0)[6:])
        equal(projected[0][0], gain, "table transfer")
        size = max(map(len, bins(gain, 16, 2).values()))
        bits = width(size)
        n = next(n for n in range(4, 700) if payload(n) >= 626+bits)
        equal(rank_check(gain, 16, 2, n), bits, "protected rank")
        A = block(HALF, HALF, S)
        margin = det2(defect(A))
        require(birth(HALF, HALF, S) and psd(defect(A), True), "strict birth")
        unit = psd(defect(plus(A, eye(2), QUARTER), RATE))
        equal(unit, S <= F(13, 56), "C=1 ceiling")
        # For fixed retentions the certificate at S=1/2 covers all smaller S.
        budget = 0 <= S <= HALF and depth(F(6, 7), F(6, 7), S/RATE)
        fits = n <= 640 and budget and margin > 0
        equal((S, gain, size, bits, n, margin, unit, budget, fits), row, "table")
    equal((RATE**2-F(3, 4)**2)/RATE, F(13, 56), "unit contact")
    equal(psd(defect(block(F(3, 4), F(3, 4), F(13, 56)), RATE)), True,
          "unit equality allowed")
    gains = [beta(k, 1, HALF, HALF, QUARTER, F(1, 3)) for k in range(20)]
    equal(gains[2:6], [F(1, 6), QUARTER, QUARTER, F(5, 24)], "window edges")
    equal([k for k, g in enumerate(gains) if g >= QUARTER], [3, 4], "window")
    for ro, rn in ((HALF, HALF), (F(2, 3), QUARTER)):
        delta = [beta(i, 0, ro, rn, 0, 1) for i in range(15)]
        for i in range(1, 14):
            equal(delta[i]**2-delta[i-1]*delta[i+1], (ro*rn)**(i-1), "ratio")
    for nu in (F(1, 24), F(1, 12), HALF):
        risks = [(1-F(d, 2))**2 + nu*d*d for d in (0, 1, 2)]
        equal(risks[2] < min(risks[:2]), nu < F(1, 12), "conditional risk")
    equal([2*r[1] <= HALF for r in TABLE[2:]], [True, False], "projected cap")
    equal(((1-F(1, 8))*(1-0), (1-HALF)**2), (F(7, 8), QUARTER), "finite rates")
    require(not birth(1, HALF, 0), "frozen contact")


def transactions(R, events):
    """Follow two snapshots all the way from probes to a restored pair."""
    menu = {((1, 1), (2, 2)): F(1, 3), ((1, 1), (5, 3)): HALF}
    for snap, expected in enumerate(((1, 4, 7), (2, 6, 3))):
        trace = walk(events[:2+snap], 0, [3, 4])
        # Chord minus two signed tree samples, one corrupted lane.
        samples = [(26 + 3*i*i + 2*i**4 + 11*(i == 4)
                    - (9+i+i**4) - (17+2*i*i+i**4)) % P for i in LANES]
        equal(fit(samples), 0, "corrected consistency veto")
        S = menu[trace]
        step = kron(core(2, HALF, HALF, S, QUARTER), R)
        new = column(power(step, 3), 0)[6:]
        reader = tr(column(power(R, 3), 0))
        y = (7*mul(reader, new)[0][0]) // 1
        first = ceilq(F(y, beta(3, 1, HALF, HALF, QUARTER, S)))
        rank = 2*(7-first)+1
        equal((y, first, rank), expected, "stamped route and bin")
        word = encode((rank << 626) | (snap << 4) | y, 640)
        fixed = repair(word ^ (1 << 639), 640)
        require(fixed is not None, "one rank fault")
        data = unpack(fixed, 640)
        restored = walk(events[:2+((data >> 4) & 1)], 0, [3, 4])
        equal(restored, trace, "restored provenance")
        slope = beta(3, 1, HALF, HALF, QUARTER, menu[restored])
        j0 = ceilq(F(data & 15, slope))
        offset, ell = divmod(data >> 626, 2)
        equal((j0+offset, ell), (7, 1), "end-to-end recovery")
        equal(repair(word ^ 3, 640), None, "withhold double fault")


def witnesses():
    # Two hidden positions of I. The source contains precisely these terms.
    one = ("I", ("a", "b"))
    two = (("I", "a"), "b")
    require(one != two, "distinct terms")
    equal(one[1], (two[0][1], two[1]), "same contractum")
    equal(rank_check(0, 1, 2), 1, "one necessary bit")
    equal(payload(4) - 1, 0, "reserved field leaves no rank bit")
    require(psd(defect(block(HALF, HALF, QUARTER), RATE), True), "safe local rate")
    equal((encode(0, 4), encode(1, 4)), (0, 15), "minimum binary page")
    for mask in range(16):
        count = mask.bit_count()
        equal(repair(mask, 4), 0 if count < 2 else None if count == 2 else 15,
              "distance-four decision")
    equal(repair(14, 4), 15, "triple changes history")
    # The other two failures retain the entire input bit.
    equal(rank_check(0, 2, 1), payload(4), "sufficient protected rank")
    require(birth(HALF, HALF, QUARTER), "link failure keeps birth")
    require(depth(F(6, 7), F(6, 7), QUARTER/RATE), "matched baseline")
    require(not depth(F(3, 2)/RATE, F(3, 2)/RATE, QUARTER/RATE), "depth fails")
    T = core(2, HALF, HALF, QUARTER, 1)
    equal(energy(column(T, 0)), F(21, 16), "first link")
    for L in range(1, 10):
        T = core(L, HALF, HALF, QUARTER, 1)
        old = column(power(T, L-1), 0)[::2]
        equal(sum(abs(v[0]) for v in old), F(3, 2)**(L-1), "binomial sum")
        require(energy(old)*L >= F(3, 2)**(2*L-2), "energy lower bound")
    for S in (F(3, 4), 1):
        require(not birth(HALF, HALF, S), "birth veto")
        require(depth(HALF/RATE, HALF/RATE, S/RATE), "scaled family bounded")
        require(not psd(defect(block(HALF, HALF, S)), True), "strictness fails")
    contact = block(HALF, HALF, F(3, 4))
    equal(mul(contact, ((2,), (1,))), ((1,), (2,)), "contact direction")
    require(psd(defect(contact)), "weak contact")
    equal(energy(column(block(HALF, HALF, 1), 0)), F(5, 4), "local expansion")


def mutations(R, events, page):
    # Replace one rule at a time. Each probe must first accept the real rule.
    # A mutant is killed only by a failed expectation, never by a runtime error.
    trials = []

    def add(label, good, bad, probe):
        require(probe(good), "control " + label)
        trials.append((label, bad, probe))

    add("stale stamp", walk, lambda ev, st, rel: walk(ev[:-1], st, rel),
        lambda fn: fn(events, 0, [3, 4]) == ((1, 1), (5, 3)))
    add("ignore parity", repair, lambda word, n: word ^ (1 << syndrome(word)),
        lambda fn: fn(page ^ 3, 640) is None)
    add("skip overall bit", payload, lambda n: n-width(n), lambda fn: fn(640) == 629)
    add("merge histories", peak, lambda g, n, m: peak(g, n, 1),
        lambda fn: fn(QUARTER, 16, 2) == 8)
    add("floor reciprocal", peak, lambda g, n, m: m*min(n, 1//g),
        lambda fn: fn(F(3, 16), 16, 2) == 12)
    add("drop path count", beta, lambda k, h, *p: beta(k, h, *p)/comb(k, h),
        lambda fn: fn(3, 1, HALF, HALF, QUARTER, F(1, 3)) == QUARTER)
    add("wrong Cayley sign", R, tr(R),
        lambda r: mul(r, ((1, -HALF), (HALF, 1))) == ((1, HALF), (-HALF, 1)))
    add("closed birth", birth, lambda o, n, s: s*s <= (1-o*o)*(1-n*n),
        lambda fn: not fn(HALF, HALF, F(3, 4)))
    add("spectrum only", birth, lambda o, n, s: max(o, n) < 1,
        lambda fn: not fn(HALF, HALF, 1))
    add("omit Jordan exclusion", depth, lambda u, v, s: max(u, v) <= 1,
        lambda fn: not fn(1, 1, QUARTER))
    add("unscaled test", depth, lambda u, v, s: depth(u*RATE, v*RATE, s*RATE),
        lambda fn: not fn(F(15, 14), HALF, 0))
    add("omit shear cost", phi, lambda u, v, s, C, q: phi(u, v, 0, C, q),
        lambda fn: fn(F(6, 7), F(6, 7), F(4, 7), F(3, 2), F(4, 5)) < 0)
    for label, bad, probe in trials:
        require(not probe(bad), "surviving mutation " + label)
    return len(trials)


def main():
    R = rotation_checks()
    events = route_checks()
    page = page_checks()
    transactions(R, events)
    projections = recovery_checks(R)
    steins = stein_checks()
    table_checks(R)
    witnesses()
    killed = mutations(R, events, page)
    print("PASS typed routes, field cycles, Cayley and Woodbury")
    print("PASS page 640 singles 204480 doubles and two routed rollbacks")
    print(f"PASS projections {projections} Stein defects {steins} quartic patches 2")
    print("S beta fibre bits page birth_det C1 C2 fits")
    for row in TABLE:
        print(*row[:6], *("yes" if x else "no" for x in row[6:]))
    print("PASS dwell {3,4} risk and gain")
    print(f"PASS minimal failures 3 mutations {killed}/{killed}")


if __name__ == "__main__":
    main()

