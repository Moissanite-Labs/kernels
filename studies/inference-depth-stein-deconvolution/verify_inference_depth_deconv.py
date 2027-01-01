"""Exact certificates for depth, conditional observation, and structured errors."""

import ast
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def source_check():
    tree = ast.parse(Path(__file__).read_bytes())
    for node in ast.walk(tree):
        check(not isinstance(node, (ast.Assert, ast.Div)), "unchecked test or division")
        if isinstance(node, ast.Constant):
            check(type(node.value) in (str, int, bool, type(None)), "inexact literal")
        if isinstance(node, ast.Name):
            check(node.id not in ("float", "complex", "eval", "exec"), "inexact path")


# Small dense matrices. All entries are fractions, including intermediate zeros.
def mat(*rows):
    check(rows and rows[0] and all(len(r) == len(rows[0]) for r in rows), "shape")
    return tuple(tuple(Q(x) for x in r) for r in rows)


def tab(n, m, f):
    return mat(*[[f(i, j) for j in range(m)] for i in range(n)])


def eye(n):
    return tab(n, n, lambda i, j: int(i == j))


def tr(a):
    return tuple(zip(*a))


def add(a, b, scale=1):
    check((len(a), len(a[0])) == (len(b), len(b[0])), "sum dimensions")
    return tab(len(a), len(a[0]), lambda i, j: a[i][j] + scale * b[i][j])


def times(c, a):
    return tab(len(a), len(a[0]), lambda i, j: c * a[i][j])


def sub(a, b):
    return add(a, b, -1)


def mul(a, *rest):
    for b in rest:
        check(len(a[0]) == len(b), "product dimensions")
        cols = tr(b)
        a = tuple(tuple(sum(x * y for x, y in zip(row, col))
                        for col in cols) for row in a)
    return a


def power(a, n):
    check(n >= 0 and len(a) == len(a[0]), "power")
    p = eye(len(a))
    while n:
        if n % 2:
            p = mul(p, a)
        n //= 2
        if n:
            a = mul(a, a)
    return p


def solve(a, b):
    n = len(a)
    check(len(b) == n == len(a[0]), "solve dimensions")
    rows = [list(x + y) for x, y in zip(a, b)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if rows[i][j]), None)
        check(pivot is not None, "singular linear system")
        rows[j], rows[pivot] = rows[pivot], rows[j]
        d = rows[j][j]
        rows[j] = [Q(x, d) for x in rows[j]]
        for i in range(n):
            if i != j:
                c = rows[i][j]
                rows[i] = [x - c * y for x, y in zip(rows[i], rows[j])]
    result = mat(*(r[n:] for r in rows))
    check(mul(a, result) == b, "linear residual")
    return result


def inv(a):
    return solve(a, eye(len(a)))


def gram(a):
    return mul(tr(a), a)


def defect(a, cap=1):
    return sub(times(cap ** 2, eye(len(a[0]))), gram(a))


def pos(a, strict=False):
    """Symmetric elimination, including the zero-pivot compatibility test."""
    check(a == tr(a), "symmetry")
    while a:
        p = a[0][0]
        if p < 0 or (p == 0 and (strict or any(a[0]))):
            return False
        if len(a) == 1:
            return True
        a = tab(len(a) - 1, len(a) - 1, lambda i, j:
                a[i+1][j+1] - (Q(a[i+1][0] * a[0][j+1], p) if p else 0))
    return True


def safe(a, cap=1, strict=True):
    return pos(defect(a, cap), strict)


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def f2(a):
    return sum(x*x for row in a for x in row)


def det2(a):
    return a[0][0]*a[1][1] - a[0][1]*a[1][0]


def blocks(a, b, c, d):
    check(len(a) == len(b) and len(c) == len(d), "block rows")
    return mat(*(x+y for x, y in zip(a+c, b+d)))


def low(r, t, s):
    return mat([r, 0], [s, t])


def shift(n, r, b):
    return tab(n, n, lambda i, j: r if i == j else b if i == j+1 else 0)


def strict_link(a, b, d, cap):
    if not safe(d, cap):
        return False
    cost = mul(tr(b), inv(defect(tr(d), cap)), b)
    return pos(add(defect(a, cap), cost, -cap**2), True)


def stein(t, q):
    # Solve P - q T' P T = I in row-major order, then check the equation.
    d = len(t)
    def entry(row, col):
        i, j = divmod(row, d)
        k, l = divmod(col, d)
        return int(row == col) - q*t[k][i]*t[l][j]
    flat = solve(tab(d*d, d*d, entry), tab(d*d, 1, lambda i, j:
                 int(i // d == i % d)))
    p = tab(d, d, lambda i, j: flat[d*i+j][0])
    check(p == add(eye(d), mul(tr(t), p, t), q), "Stein residual")
    return times(1-q, p)


def prefix_sum(word, q):
    p = eye(len(word[0][0]))
    g = p
    for k, a in enumerate(word, 1):
        p = mul(a, p)
        g = add(g, gram(p), q**k)
    return p, times(1-q, g)


def depth():
    h, b = Q(1, 2), Q(2, 3)
    check(not pos(mat([0, 1], [1, 1])) and pos(mat([0, 0], [0, 1])), "PSD pivot")
    for r, t, s in product((0, h, -h, 1, 2), (0, h, 1, 2), (0, b, Q(3, 4), 1, -1)):
        a = low(r, t, s)
        margin = (1-r*r)*(1-t*t)-s*s
        check(det2(defect(a)) == margin, "Sylvester identity")
        check(safe(a) == (abs(r) < 1 and abs(t) < 1 and margin > 0), "rates")
    check(not safe(low(2, 2, 0)) and det2(defect(low(2, 2, 0))) == 9, "det only")
    a, d = low(Q(3, 5), Q(2, 5), Q(1, 5)), low(h, h, b)
    z = times(0, eye(2))
    for link, cap in product((z, times(h, eye(2)), eye(2), a, tr(d)),
                             (h, 1, Q(3, 2))):
        check(strict_link(a, link, d, cap) ==
              safe(blocks(a, z, link, d), cap), "block Schur")
    check(safe(a) and safe(d) and safe(mul(a, d, a, d)), "serial products")
    check(not safe(shift(2, h, 1), strict=False), "first added link")
    v = mat([1], [1], [0])
    check(f2(mul(shift(3, h, b), v)) == Q(74, 36) > f2(v), "pairwise trap")
    for n in range(1, 10):
        for r, s in ((h, b), (h, -h), (h, Q(1, 3)), (0, 2)):
            t = shift(n, r, s)
            expected = (n < 3) if (r, s) == (h, b) else (n == 1 or abs(r)+abs(s) <= 1)
            check(safe(t) == expected, "finite chain")
            k = n - 1
            p = power(t, k)
            check(p == tab(n, n, lambda i, j: comb(k, i-j)*r**(k-i+j)*s**(i-j)
                           if i >= j else 0), "path coefficients")
            col = tr(p)[0]
            check(sum(abs(x) for x in col) == (abs(r)+abs(s))**k, "column sum")
            check(n*sum(x*x for x in col) >= (abs(r)+abs(s))**(2*k), "depth lower")
    # A vanishing tail alone says nothing about the first step.
    for n in (2, 8, 32):
        nilpotent = low(0, 0, n)
        check(f2(nilpotent) == n*n and power(nilpotent, 2) == z, "unbounded prefix")
    # The following single stack permits gain followed by contraction.
    t = low(h, h, 1)
    check(not safe(t) and safe(power(t, 4)), "dwell versus first step")
    for q in (Q(1, 3), Q(2, 3), Q(9, 10), Q(99, 100)):
        for x in (a, d, shift(3, h, h), eye(2)):
            for y in (x, tr(x)):
                p = stein(y, q)
                check(pos(p, True) and pos(sub(eye(len(y)), p)), "normalized bound")
        jordan = stein(low(1, 1, 1), q)
        check(jordan[0][0] == 1 + Q(q*(1+q), (1-q)**2), "Jordan loss")
        # A stable eigenvalue alone does not control the two Gramians.
        if q in (Q(1, 3), Q(2, 3)):
            check(pos(sub(eye(3), stein(shift(3, h, b), q))) == (q == Q(2, 3)),
                  "one discount can miss a transient")
    word = (a, d, tr(a), d, a)
    for n in range(1, len(word)+1):
        q = Q(n, n+1)
        front, p = prefix_sum(word[:n], q)
        back, w = prefix_sum(tuple(map(tr, reversed(word[:n]))), q)
        check(back == tr(front) and pos(sub(eye(2), p)) and pos(sub(eye(2), w)),
              "two word directions")
        check(4*q**n > 1, "split factor")
        x, y = mat([1], [-2]), mat([3], [1])
        lhs = ((n+1)*(1-q)*mul(tr(y), front, x)[0][0])**2 * q**n
        check(lhs <= mul(tr(x), p, x)[0][0]*mul(tr(y), w, y)[0][0], "split CS")
    # Noncommuting symbols. Coefficients of F(z)^k act on the subdiagonals.
    t = blocks(a, z, d, a)
    check(mul(a, d) != mul(d, a), "ordered paths")
    for k in range(1, 6):
        link = z
        for j in range(k):
            link = add(link, mul(power(a, j), d, power(a, k-1-j)))
        check(power(t, k) == blocks(power(a, k), z, link, power(a, k)), "band lift")
    # One-way elastic old/new layers with inter-layer coupling b I.
    for c in (Q(1, 5), h):
        pair = blocks(a, z, times(c, eye(2)), a)
        check(safe(pair) and power(pair, 5)[0][1] == 0, "elastic pair")
        check(safe(add(a, eye(2), c)) == (c == Q(1, 5)), "DC symbol flank")
    print("DEPTH PASS | two Stein forms, ordered words, Schur, adjacent trap 74/36")


def sym(a, m):
    # Basis j is the sum of all length-m words with j ones.
    def coefficient(i, j):
        return sum(comb(i, l)*comb(m-i, j-l) * a[1][1]**l * a[1][0]**(i-l)
                   * a[0][1]**(j-l) * a[0][0]**(m-i-j+l)
                   for l in range(max(0, j+i-m), min(i, j)+1))
    return tab(m+1, m+1, coefficient)


def symmetric():
    u, d = low(1, 1, Q(4, 3)), low(Q(4, 5), Q(2, 5), 0)
    base = mul(inv(u), d, u, d)
    r = Q(3, 5)
    for m in range(1, 9):
        su, sd = sym(u, m), sym(d, m)
        check(sym(base, m) == mul(inv(su), sd, su, sd), "two-pass lift")
        metric = tab(m+1, m+1, lambda i, j: comb(m, i) if i == j else 0)
        v = tab(m+1, 1, lambda i, j: r**i)
        for s in (Q(15, 25), Q(16, 25), Q(17, 25)):
            a = low(r, r, s)
            sm = sym(a, m)
            loss = sub(metric, mul(tr(sm), metric, sm))
            check(pos(loss) == (s <= Q(16, 25)) and
                  pos(loss, True) == (s < Q(16, 25)), "symmetric threshold")
            check(mul(tr(v), loss, v)[0][0] ==
                  (1+r*r)**m - (r*r+(s+r*r)**2)**m, "pure tensor")
        # Ascending arithmetic rates 64, 64+17, ...
        a0, step, last = 64, 17, 64+17*m
        full = Q(16*a0*last, m*step**2)
        adj = min(Q(16*(a0+j*step)*(a0+(j+1)*step)*m, step**2*(j+1)*(m-j))
                  for j in range(m))
        check((full == adj) if m == 1 else (full < adj), "adjacent ratio")
        if m == 2:
            check(full == Q(224, 17)**2 and adj == Q(288, 17)**2 and
                  Q(full, adj) == Q(7, 9)**2, "calibration")
    print("LIFT PASS | degrees 1..8, weighted tensor metric, shear ratio 7/9")


def risk(k, h, signal, noise, target):
    e = sub(mul(k, h), target)
    return trace(add(mul(e, signal, tr(e)), mul(k, noise, tr(k))))


def wiener(h, signal, noise, target):
    v = add(mul(h, signal, tr(h)), noise)
    cross = mul(target, signal, tr(h))
    k = mul(cross, inv(v))
    residual = sub(mul(target, signal, tr(target)), mul(k, tr(cross)))
    check(pos(residual) and trace(residual) == risk(k, h, signal, noise, target),
          "conditional Schur complement")
    return k, v


def observer():
    i = eye(2)
    zero = times(0, i)
    m = low(1, 1, Q(3, 2))
    phase = mat([Q(3, 5), Q(-4, 5)], [Q(4, 5), Q(3, 5)])
    rotated = mul(phase, m)
    check(gram(phase) == i and gram(rotated) == gram(m), "same singular data")
    check(trace(gram(m)) == Q(17, 4) and det2(gram(m)) == 1, "singular values")
    for h in (m, rotated):
        k = inv(h)
        check(safe(k, 2, False) and not safe(k, 2) and
              not safe(k, Q(199, 100), False), "noise cap")
        check(f2(sub(h, i)) == (Q(9, 4) if h == m else Q(25, 4)), "phase bias")
        cutoff = 1 if h == m else Q(9, 25)
        for theta in (0, Q(1, 8), Q(9, 25), Q(1, 2), Q(99, 100), 1, Q(101, 100),
                      2, Q(17, 8), Q(9, 4), 4):
            sig = times(theta, i)
            opt, v = wiener(h, sig, i, i)
            best = risk(opt, h, sig, i, i)
            raw, undo, graph = (risk(w, h, sig, i, i) for w in (i, k, zero))
            check(undo == Q(17, 4) and graph == 2*theta, "baseline risks")
            check(raw-undo == (theta-cutoff)*f2(sub(h, i)), "raw crossover")
            check(graph-undo == 2*(theta-Q(17, 8)), "graph crossover")
            check(best < undo and best <= graph, "shrinkage")
            for w in (i, k, zero):
                e = sub(w, opt)
                check(risk(w, h, sig, i, i)-best ==
                      trace(mul(e, v, tr(e))), "excess risk")
            if theta == Q(1, 2):
                check((raw > undo) == (h == rotated), "condition number alone")
            if theta == 4:
                for w in (opt, k, i, zero):
                    total = 0
                    for a, b, c, d in product((-1, 1), repeat=4):
                        x, eta = mat([2*a], [2*b]), mat([c], [d])
                        y = add(mul(h, x), eta)
                        total += f2(sub(mul(w, y), x))
                    check(Q(total, 16) == risk(w, h, sig, i, i), "bounded law")
    for s in (0, 1, Q(-3, 2), 10, 100):
        h = low(1, 1, s)
        check(risk(inv(h), h, i, i, i) == risk(i, h, i, i, i) == 2+s*s,
              "unit SNR tie")
        check(risk(inv(h), h, times(Q(1, 10), i), i, i) -
              risk(i, h, times(Q(1, 10), i), i, i) == Q(9, 10)*s*s, "noise blowup")
    # Same condition number despite arbitrarily different inverse norms.
    tiny = times(Q(1, 100), i)
    check(f2(inv(tiny)) == 20000 and not safe(inv(tiny), 2, False), "absolute scale")
    # If a shear was fitted at 3/2 but true shear is 1/2, the nominal win reverses.
    k, sig = inv(m), times(4, i)
    true = low(1, 1, Q(1, 2))
    check(risk(k, m, sig, i, i) < risk(i, m, sig, i, i)
          and risk(k, true, sig, i, i) > risk(i, true, sig, i, i), "model mismatch")
    # Singular covariance and rank loss. A noiseless duplicated observation.
    h = mat([1, 0], [1, 0])
    partial, alt = mat([1, 0], [0, 0]), mat([0, 1], [0, 0])
    for k in (partial, alt):
        check(mul(k, h, tr(h)) == tr(h) and risk(k, h, i, zero, i) == 1,
              "singular normal equations")
        check(mul(k, h) != i, "unrecoverable nullspace")
    # Propagate both inverse and raw error through a non-normal downstream map.
    d = low(1, 1, -2)
    check(not safe(mul(d, inv(m)), 2, False), "composite noise cap")
    w, _ = wiener(m, sig, i, d)
    local, _ = wiener(m, sig, i, i)
    check(w == mul(d, local), "linear placement")
    print("OBSERVER PASS | raw ties 1 and 9/25, graph tie 17/8, inverse cap 2")


MOD = 65521
WIDTHS = (1056,)*62 + (64,)
LIMIT = 1057**62 * 65
# Positions 0..638 have check columns 1..639. Last position is overall parity.
DATA = tuple(j-1 for j in range(1, 640) if j & (j-1))


def encode(counts):
    check(len(counts) == len(WIDTHS), "boundary geometry")
    payload = 0
    for x, w in zip(counts, WIDTHS):
        check(0 <= x <= w, "count range")
        payload = payload*(w+1)+x
    word, parity_checks = 0, 0
    for j, p in enumerate(DATA):
        if (payload >> j) & 1:
            word |= 1 << p
            parity_checks ^= p+1
    for j in range(10):
        if (parity_checks >> j) & 1:
            word |= 1 << ((1 << j)-1)
    return word | ((word.bit_count() & 1) << 639)


MASKS = tuple(sum(1 << j for j in range(639) if (j+1) & (1 << b)) for b in range(10))


def decode(word):
    if not 0 <= word < 1 << 640:
        return None
    s = sum(((word & m).bit_count() & 1) << i for i, m in enumerate(MASKS))
    if word.bit_count() & 1:
        if s > 639:
            return None
        word ^= 1 << (s-1 if s else 639)
    elif s:
        return None
    payload = sum(((word >> p) & 1) << j for j, p in enumerate(DATA))
    if payload >= LIMIT:
        return None
    values = []
    for width in reversed(WIDTHS):
        payload, r = divmod(payload, width+1)
        values.append(r)
    return tuple(reversed(values))


def borrow(words, labels, j, answer):
    check(len(words) == len(labels) and 0 <= j < len(labels), "read coordinates")
    check(all(0 <= x < 1 << 16 for x in words), "word range")
    flags, bank = map(list, zip(*(divmod(x, MOD) for x in words)))
    path = []
    for sign in (-1, 1):
        if sign == 1:
            bank = [(a+b) % MOD for a, b in zip(bank, labels)]
        path.append(tuple(bank))
        for i in range(1, len(bank)):
            bank[i] = (bank[i]+bank[i-1]) % MOD
        path.append(tuple(bank))
        answer = (answer+sign*bank[j]) % MOD
        for i in range(len(bank)-1, 0, -1):
            bank[i] = (bank[i]-bank[i-1]) % MOD
        path.append(tuple(bank))
    bank = [(a-b) % MOD for a, b in zip(bank, labels)]
    restored = tuple(f*MOD+x for f, x in zip(flags, bank))
    check(restored == words, "restored tape")
    return answer, path


def graph():
    check(639 * 1056**62 * 64 > 2**638 and LIMIT < 2**629 and len(DATA) == 629,
          "packing and sphere lower bound")
    counts = (1055,)+WIDTHS[1:]
    code = encode(counts)
    check(decode(code) == counts and sum(counts) % MOD == 14, "all ones")
    for j in range(640):
        check(decode(code ^ (1 << j)) == counts, "correction")
    for i, j in combinations(range(640), 2):
        check(decode(code ^ (1 << i) ^ (1 << j)) is None, "double rejection")
    for word in range(1 << 16):
        flag, residue = divmod(word, MOD)
        check(flag in (0, 1) and flag*MOD+residue == word, "overflow round trip")
    check(0 % MOD == MOD % MOD and 0 != MOD, "discarded flag collision")
    tape = (0, MOD, 65535)*21
    protected = decode(code ^ (1 << 511))
    check(protected is not None, "gate")
    for j in range(len(protected)):
        y, path = borrow(tape, protected, j, 0)
        z, path2 = borrow(tape, protected, j, 123)
        check(y == sum(counts[:j+1]) % MOD and z == (y+123) % MOD and path == path2,
              "exact read and trace")
        check(borrow(tape, tuple(-x for x in protected), j, y)[0] == 0, "inverse")
    # Graph side information supplies component one of (q,x1,x2) after a flip.
    q = borrow(tape, protected, 62, 0)[0]
    x = mat([q], [2], [-2])
    h = mat([1, 0, 0], [0, 1, 0], [0, Q(3, 2), 1])
    split = mat([0, 0, 0], [0, 1, 0], [0, Q(-3, 2), 1])
    for signs in product((-1, 1), repeat=3):
        y = add(mul(h, x), tr(mat(signs)))
        joint = add(mat([q], [0], [0]), mul(split, y))
        check(f2(sub(mul(inv(h), y), x)) == 1 + f2(sub(joint, x)), "hard fact")
    wrong = (1054,)+counts[1:]
    check(decode(encode(wrong)) == wrong and
          borrow(tape, wrong, 62, 0)[0] == 13 != q, "semantic corruption")
    check(decode(code ^ 3) is None, "gate rejects before read")
    # Flips at columns 1, 2 and the overall bit imitate a single flip at 3.
    check(encode((0,)*63) == 0 and decode(3 | (1 << 639)) == (0,)*62+(1,),
          "silent triple beyond the fault budget")
    print("GRAPH PASS | 629 into 640, 640 corrected, 204480 rejected, 63 reads restored")


def split2(x):
    n = len(x) // 2
    return tuple(tab(n, n, lambda i, j: x[i+r][j+c])
                 for r in (0, n) for c in (0, n))


def seven(x, y):
    a, b, c, d = split2(x)
    e, f, g, h = split2(y)
    p = mul(add(a, d), add(e, h))
    q = mul(add(c, d), e)
    r = mul(a, sub(f, h))
    s = mul(d, sub(g, e))
    t = mul(add(a, b), h)
    u = mul(sub(c, a), add(e, f))
    v = mul(sub(b, d), add(g, h))
    return blocks(add(sub(add(p, s), t), v), add(r, t),
                  add(q, s), add(add(sub(p, q), r), u))


def radius_test(a, e, delta, eps):
    check(f2(e) == delta**2 and 0 < eps < delta, "radius calibration")
    check(safe(a), "safe center")
    for shift_by in (-eps, 0, eps):
        perturbed = add(a, e, 1 + Q(shift_by, delta))
        check(safe(perturbed) == (shift_by < 0), "open radius")
        check(safe(perturbed, strict=False) == (shift_by <= 0), "closed contact")
        if shift_by > 0:
            check(det2(defect(perturbed)) < 0, "indefinite witness")


def perturbations():
    for n in (2, 4):
        units = [tab(n, n, lambda i, j: int(i*n+j == k)) for k in range(n*n)]
        for x, y in product(units, repeat=2):
            check(seven(x, y) == mul(x, y), "bilinear coefficients")
    eps = Q(1, 2**40)
    r = Q(3, 5)
    a = low(r, r, Q(7, 20))
    u, v = mat([r], [Q(4, 5)]), mat([Q(4, 5)], [r])
    e = times(Q(1, 5), mul(u, tr(v)))
    check(mul(a, v) == times(Q(4, 5), u) and safe(a, Q(4, 5), False), "leading pair")
    check(det2(e) == 0 and e[0][1] != 0, "rank one needs full error space")
    radius_test(a, e, Q(1, 5), eps)
    # Compare a proposed positive radius to 1 - sigma_max without radicals.
    for d in (Q(1, 5)-eps, Q(1, 5), Q(1, 5)+eps):
        check(safe(a, 1-d, False) == (d <= Q(1, 5)), "open ball guarantee")
    leak = mat([0, eps], [0, 0])
    check(safe(add(a, leak)) and mul(leak, mat([0], [1]))[0][0] == eps, "leak")
    check(safe(add(a, tr(leak))) and tr(leak)[0] == (0, 0), "frozen control")
    old = mat([eps, 0], [0, 0])
    check(add(a, old)[0][1] == 0 and mul(old, mat([1], [0]))[0][0] == eps,
          "mask alone does not freeze old weights")
    # A sharp rank-one direction with both free entries in the new row.
    for lam in (Q(1, 16), Q(1, 2**20)):
        r = Q(3, 4)
        c = 1-r*r
        center = low(r, r*(1-lam), c-lam)
        e = low(0, r*lam, lam)
        check(c > lam and add(center, e) == low(r, r, c) and det2(e) == 0,
              "ellipse normal")
        radius_test(center, e, Q(5, 4)*lam, eps)
        # Rational boundary parametrization checks the distance identity.
        for k in range(-10, 11):
            t = Q(k, 4)
            w = (1, t)
            # Project a rational line through (c,r) onto the same ellipse.
            alpha = Q(-2*c*(w[0]+r*w[1]), w[0]**2+c*w[1]**2)
            x, y = alpha*w[0], alpha*w[1]
            check((c+x)**2+c*(r+y)**2 == c, "ellipse boundary")
            check((x+lam)**2+(y+r*lam)**2 ==
                  f2(e)+(1-Q(lam, c))*x*x+(1-lam)*y*y, "nearest boundary")
    # All lower-triangular errors can move old retention but preserve the zero entry.
    r, lam = Q(4, 7), Q(1, 32)
    boundary, normal = low(r, r, 1-r*r), low(r, r, 1)
    check(3*lam < 1-r*r, "lower-mask curvature")
    radius_test(add(boundary, normal, -lam), times(lam, normal), Q(9, 7)*lam, eps)
    # Rounding the incoming link to tenths crosses a 12/25 threshold.
    a = low(Q(4, 5), Q(3, 5), Q(47, 100))
    radius_test(a, low(0, 0, Q(1, 100)), Q(1, 100), eps)
    quantized = Q(round(10*a[1][0]), 10)
    check(quantized == Q(1, 2) and not safe(low(a[0][0], a[1][1], quantized)),
          "quantized reversal")
    # Endpoint of the frozen-row multiplier interval, with two nearest contacts.
    a = low(Q(4, 5), Q(64, 125), 0)
    c = 1-a[0][0]**2
    shape = low(Q(1, c), 1, 0)
    residual = add(eye(2), shape, -c)
    check(safe(a) and pos(residual) and not pos(residual, True), "singular endpoint")
    for sign in (-1, 1):
        boundary = low(a[0][0], Q(4, 5), sign*c)
        check(safe(boundary, strict=False) and not safe(boundary), "contact")
        check(mul(residual, tr(mat(boundary[1]))) == tr(mat(a[1])) and
              f2(sub(boundary, a)) == Q(3321, 15625), "two nearest rows")
    # Neglecting the product of factor errors misses this loss of strictness.
    factor = low(Q(4, 5), Q(1, 2), 0)
    change = low(Q(21, 100), 0, 0)
    linear = add(gram(factor), mul(factor, change), 2)
    actual = gram(add(factor, change))
    check(safe(linear) and not safe(actual) and actual == add(linear, gram(change)),
          "factor cross term")
    i, z = eye(2), times(0, eye(2))
    j = blocks(z, i, times(-1, i), z)
    k = mat([0, 1], [1, 0])
    symplectic = blocks(i, z, k, i)
    damped = times(Q(1, 2), symplectic)
    check(seven(seven(tr(symplectic), j), symplectic) == j and
          not safe(symplectic), "symplectic volume")
    conformal = times(Q(1, 4), j)
    check(mul(tr(damped), j, damped) == conformal and safe(damped), "damping")
    for delta, invariant in ((leak, False), (add(leak, tr(leak)), True)):
        candidate = add(damped, blocks(z, z, delta, z))
        check(safe(candidate) and candidate[:2] == damped[:2], "safe frozen readout")
        check((mul(tr(candidate), j, candidate) == conformal) == invariant,
              "symplectic structure")
    print("ERROR PASS | 272 bilinear pairs, radii 1/5, 5/64, 9/224, 1/100, J4")


if __name__ == "__main__":
    source_check()
    depth()
    symmetric()
    observer()
    graph()
    perturbations()
    print("PASS | exact finite controls | NO_FORCED_LINK")
