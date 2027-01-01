"""Independent exact attacks. No project imports, subprocesses or saved outputs."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import comb


def demand(test, context):
    if not test:
        raise ArithmeticError(context)


def same(actual, target, context):
    if actual != target:
        raise ArithmeticError((context, actual, target))


def array(n, m, entry):
    return tuple(tuple(entry(i, j) for j in range(m)) for i in range(n))


def diag(*d):
    return array(len(d), len(d), lambda i, j: d[i] if i == j else 0)


def eye(n):
    return diag(*([1] * n))


def tr(a):
    return tuple(zip(*a, strict=True))


def dot(x, y):
    return sum((u*v for u, v in zip(x, y, strict=True)), Q(0))


def act(a, x):
    return tuple(dot(row, x) for row in a)


def times(a, b):
    return tr(tuple(act(a, col) for col in tr(b)))


def scale(c, a):
    return tuple(tuple(c*x for x in row) for row in a)


def plus(a, b, factor=1):
    return tuple(tuple(x+factor*y for x, y in zip(s, t, strict=True))
                 for s, t in zip(a, b, strict=True))


def power(a, n):
    out = eye(len(a))
    for _ in range(n):
        out = times(out, a)
    return out


def loss(a, bound2=1, metric=None):
    w = eye(len(a)) if metric is None else metric
    return plus(scale(bound2, w), times(tr(a), times(w, a)), -1)


def det(a):
    # Subset expansion of the alternating sum. Append one column per row.
    n = len(a)
    frontier = {0: Q(1)}
    for row in a:
        nxt = {}
        for mask, acc in frontier.items():
            for j, x in enumerate(row):
                bit = 1 << j
                if x and not mask & bit:
                    sign = (-1)**((mask >> j).bit_count())
                    nxt[mask | bit] = nxt.get(mask | bit, 0) + sign*acc*x
        frontier = nxt
    return frontier.get((1 << n)-1, Q(0))


def inertia_test(a):
    """+1 for PD, 0 for singular PSD, -1 if a negative direction exists."""
    same(a, tr(a), "symmetric form required")
    n = len(a)
    for size in range(1, n+1):
        for ids in combinations(range(n), size):
            if det(tuple(tuple(a[i][j] for j in ids) for i in ids)) < 0:
                return -1
    return int(det(a) > 0)


def chain(m, r, b):
    return array(m, m, lambda i, j: r if i == j else b if i == j+1 else 0)


def stein_lower(a, q):
    # Fill in reverse index order, no vectorized linear system.
    n = len(a)
    p = [[None]*n for _ in range(n)]
    for i, j in product(reversed(range(n)), repeat=2):
        tail = sum(a[k][i]*a[l][j]*p[k][l]
                   for k in range(i, n) for l in range(j, n) if (k, l) != (i, j))
        p[i][j] = Q(int(i == j)+q*tail, 1-q*a[i][i]*a[j][j])
    return tuple(map(tuple, p))


def flip(a):
    return tuple(row[::-1] for row in a[::-1])


def stein_attacks():
    for a in (chain(3, Q(1, 2), Q(2, 3)), chain(3, 1, 1),
              ((Q(-1, 3), 0, 0), (2, Q(2, 3), 0), (-3, -2, Q(1, 4)))):
        for n in (1, 2, 6, 13):
            q = Q(n, n+1)
            p = stein_lower(a, q)
            dual = flip(stein_lower(flip(tr(a)), q))
            pn = power(a, n)
            for b, h in ((a, p), (tr(a), dual)):
                same(inertia_test(h), 1, "Stein positivity")
                acc = eye(len(b))
                for _ in range(n-1):
                    acc = plus(eye(len(b)), times(tr(b), times(acc, b)), q)
                tail = power(b, n)
                same(plus(acc, times(tr(tail), times(h, tail)), q**n), h,
                     "finite sum plus exact infinite tail")
            # Smallest integer C certifying both normalized inequalities.
            def admissible(k):
                return all(inertia_test(plus(scale(k, eye(3)), h, q-1)) >= 0
                           for h in (p, dual))
            lo, c = 0, 1
            while not admissible(c):
                lo, c = c, 2*c
            while c-lo > 1:
                mid = (c+lo)//2
                if admissible(mid):
                    c = mid
                else:
                    lo = mid
            demand(inertia_test(loss(pn, 4*c*c)) >= 0, "two-sided bound")
    same(inertia_test(stein_lower(((2,),), Q(1, 2))), -1, "unstable Stein solution")
    # A Jordan block at 1 passes every fixed discount but has no uniform bound.
    for k in (2, 8, 32):
        q = 1-Q(1, k)
        h = stein_lower(chain(2, 1, 1), q)
        same((1-q)*h[0][0], 1+(k-1)*(2*k-1), "uniformity in discount")

    # Te_j = a(j)/a(j-1) e_{j-1}, j>1. Forward power averages are bounded.
    def weight(j):
        return 1 << ((j.bit_length()-1)//3)

    for j in range(1, 129):
        total = 0
        for h in range(1, j+1):
            total += Q(weight(j), weight(j+1-h))**2
            demand(total <= 28*h, "forward prefix")
    for m in (1, 2, 3):
        length = 2*8**m
        q = 1-Q(1, length)
        # Dual orbit from e_1 reaches e_L with multiplier a(L).
        gain = 1
        dual = 0
        for j in range(1, length+1):
            if j > 1:
                gain *= Q(weight(j), weight(j-1))
            dual += (1-q)*q**(j-1)*gain**2
        same(gain, 2**m, "nilpotent transient")
        demand(dual >= Q(4**m, 8), "dual obstruction")
    print("STEIN  two-sided tails, discount and one-sided failures pass")


def product_attacks():
    # Use rectangular maps and test each subword by materializing its splits.
    expand = ((Q(1, 2), 0), (0, Q(1, 3)), (Q(-1, 2), Q(1, 3)))
    op = chain(3, Q(1, 2), Q(1, 3))
    select = ((0, 1, 0), (0, 0, -1))
    schedule = (expand, op, select, ((Q(3, 5), Q(4, 5)),))
    for start, stop in combinations(range(5), 2):
        word = schedule[start:stop]
        n = len(word)
        q = Q(n, n+1)
        x = tuple(range(1, len(word[0][0])+1))
        y = tuple(range(2, len(word[-1])+2))
        front, back = [x], [y]
        for a in word:
            front.append(act(a, front[-1]))
        for a in reversed(word):
            back.append(act(tr(a), back[-1]))
        pairing = dot(front[-1], y)
        same([dot(u, v) for u, v in zip(front, reversed(back))],
             [pairing]*(n+1), "rectangular prefix and suffix order")
        energies = [sum((1-q)*q**i*dot(z, z) for i, z in enumerate(path))
                    for path in (front, back)]
        demand(energies[0] <= dot(x, x) and energies[1] <= dot(y, y), "word ceiling")
        demand(q**n*pairing**2 <= energies[0]*energies[1], "weighted splits")
    # A singular pivot does not admit arbitrary off-diagonal couplings.
    same(inertia_test(((0, 1), (1, 0))), -1, "off-diagonal obstruction")
    same(inertia_test(diag(0, 1)), 0, "compatible pivot")
    a = chain(2, Q(1, 2), Q(2, 3))
    for cap, b, d in product((1, Q(3, 2)), ((0, 0), (1, 0), (Q(1, 4), -1)),
                             (0, Q(1, 2), 1, Q(3, 2))):
        t = tuple(row+(0,) for row in a)+(b+(d,),)
        slack = cap*cap-d*d
        if slack > 0:
            defect = plus(loss(a, cap*cap), times(tr((b,)), (b,)), -Q(cap*cap, slack))
            same(det(loss(t, cap*cap)), slack*det(defect), "Schur identity")
            same(inertia_test(loss(t, cap*cap)), inertia_test(defect), "Schur sign")
        else:
            demand(inertia_test(loss(t, cap*cap)) <= 0, "bad trailing block")
    for n in (2, 3, 8, 32):
        spike = chain(2, 0, n)
        same((act(spike, (1, 0)), power(spike, 2)), ((0, n), diag(0, 0)),
             "uniform tail without a bounded prefix")
        slow = chain(2, 1-Q(1, n), 1)
        gain = power(slow, n)[1][0]
        demand(Q(n, 4) <= gain <= n, "linear peak")
        equal = chain(2, 1, Q(1, 5))
        same(power(equal, n)[1][0], Q(n, 5), "defective critical block symbol")
    print("PRODUCTS  10 rectangular subwords  Schur contacts and early spikes pass")


def depth_attacks():
    r, b = Q(1, 2), Q(2, 3)
    pair = chain(2, r, b)
    same(det(loss(pair)), Q(17, 144), "adjacent determinant")
    same(inertia_test(loss(pair)), 1, "adjacent strict")
    triple = chain(3, r, b)
    for q, sign in ((Q(1, 3), -1), (Q(2, 3), 1)):
        g = stein_lower(triple, q)
        same(inertia_test(plus(eye(3), g, q-1)), sign, "single discount ambiguity")
    same(dot(act(triple, (1, 1, 0)), act(triple, (1, 1, 0))), Q(74, 36), "second ray")
    x = (1, 1, r)
    y = act(triple, x)
    same((dot(x, x), dot(y, y)), (Q(9, 4), Q(353, 144)), "first failure")
    for n in range(1, 8):
        same(inertia_test(loss(chain(n, r, r))), 1, "finite critical contraction")
        same(inertia_test(loss(chain(n, r, b))), 1 if n < 3 else -1, "chain threshold")
        same(inertia_test(loss(power(pair, n))), 1, "plain product")
    for a, d, s in product((Q(-1, 2), 0, Q(1, 2), 1, 2), repeat=3):
        matr = ((a, 0), (s, d))
        strict = abs(a) < 1 and abs(d) < 1 and s*s < (1-a*a)*(1-d*d)
        same(inertia_test(loss(matr)) == 1, strict, "Sylvester grid")
    # Independent time stepping on the whole chain, including both signs.
    for n in (4, 8, 32, 128):
        t = n//2
        for u, v in ((r, b), (-r, b), (r, -r), (r, r), (r, Q(1, 3))):
            state = tuple((-1 if u*v < 0 else 1)**i for i in range(n))
            for _ in range(t):
                state = tuple(u*p+v*q for p, q in zip(state, (0,)+state[:-1]))
            gain = (abs(u)+abs(v))**t
            same(tuple(map(abs, state[t:])), (gain,)*(n-t), "bulk witness")
            demand((n-t)*gain**2 <= dot(state, state) <= n*gain**2, "energy bracket")
        # Endpoint path counts must match the impulse recurrence.
        col = [1]+[0]*(n-1)
        for _ in range(t):
            col = [r*p+b*q for p, q in zip(col, [0]+col[:-1])]
        same(col[:t+1], [comb(t, j)*r**(t-j)*b**j for j in range(t+1)], "paths")
    # Extra coupling and signs matter. Fixed schedule cancels the first band.
    alternating = times(chain(5, r, -b), chain(5, r, b))
    demand(inertia_test(loss(alternating, Q(25, 36)**2)) >= 0, "signed cancellation")
    # Missing the phase i would say the polynomial vanishes at both real endpoints.
    band = array(6, 6, lambda i, j: Q(3, 4)*(int(i == j)-int(i == j+2)))
    mode = (1, 0, -1, 0, 1, 0)
    same(act(band, mode)[2:], (Q(-3, 2), 0, Q(3, 2), 0), "interior phase")
    same(inertia_test(loss(band)), -1, "real endpoints insufficient")
    # One-step gain in a block symbol does not force growth in time.
    nil = ((0, 2), (0, 0))
    same((inertia_test(loss(nil)), power(nil, 2)), (-1, diag(0, 0)), "nilpotent")
    # Block band compression. The first component ignores the new component.
    old_new = ((Q(3, 5), 0), (Q(1, 5), Q(2, 5)))
    for link, sign in ((Q(1, 5), 1), (Q(1, 2), -1)):
        symbol = plus(old_new, eye(2), link)
        same(inertia_test(loss(symbol)), sign, "positive block symbol")
        finite = array(6, 6, lambda i, j: old_new[i % 2][j % 2] if i//2 == j//2
                       else link if i == j+2 else 0)
        if sign == 1:
            same(inertia_test(loss(finite)), 1, "strict block compression")
        for h in range(1, 4):
            product_band = power(finite, h)
            for i, j in product(range(3), repeat=2):
                gap = i-j
                factor = (scale(comb(h, gap)*link**gap, power(old_new, h-gap))
                          if 0 <= gap <= h else diag(0, 0))
                same(tuple(row[2*j:2*j+2] for row in product_band[2*i:2*i+2]), factor,
                     "block path compression")
        states = [(1, -1)]*32
        for _ in range(16):
            states = [translated(act(old_new, x), y, link)
                      for x, y in zip(states, [(0, 0)]+states[:-1])]
        same(tuple(x[0] for x in states[16:]), ((Q(3, 5)+link)**16,)*16, "old path")
        same(sum(dot(x, x) for x in states) > 64, link == Q(1, 2), "block witness")
    print("DEPTH  adjacent det=17/144  L=3 energy 324/144 -> 353/144  bulk=(7/6)^t")


def symmetric(a, n):
    # Coordinates are common entries of a tensor on orbits of binary words.
    words = list(product((0, 1), repeat=n))
    out = []
    for i in range(n+1):
        rep = (1,)*i+(0,)*(n-i)
        row = [0]*(n+1)
        for col in words:
            coefficient = 1
            for u, v in zip(rep, col):
                coefficient *= a[u][v]
            row[sum(col)] += coefficient
        out.append(tuple(row))
    return tuple(out)


def tensor_attacks():
    r, t = Q(1, 2), Q(1, 4)
    for shear in (0, 1, 8, 16):
        u = ((1, shear), (0, 1))
        inv = ((1, -shear), (0, 1))
        d = diag(r, t)
        base = times(times(inv, d), times(u, d))
        same(base, ((r*r, shear*t*(r-t)), (0, t*t)), "two-pass order")
        for n in range(1, 6):
            lifted = symmetric(base, n)
            w = diag(*(comb(n, j) for j in range(n+1)))
            ud = times(symmetric(inv, n), symmetric(d, n))
            same(lifted, times(ud, times(symmetric(u, n), symmetric(d, n))),
                 "symmetric product")
            same(inertia_test(loss(lifted, metric=w)), inertia_test(loss(base)), "metric")
    for sigma in (Q(4, 5), 1, Q(5, 4)):
        a = scale(sigma, ((Q(3, 4), 0), (Q(7, 16), Q(3, 4))))
        for n in (1, 2, 3, 4, 5):
            w = diag(*(comb(n, i) for i in range(n+1)))
            lifted = symmetric(a, n)
            v = tuple(4**(n-i)*3**i for i in range(n+1))
            y = act(lifted, v)
            same(dot(y, act(w, y)), sigma**(2*n)*dot(v, act(w, v)), "sharp lower")
            same(inertia_test(loss(lifted, sigma**(2*n), w)), 0, "sharp upper")
    sample = symmetric(scale(Q(15, 16), ((Q(3, 5), Q(4, 5)), (0, 0))), 2)
    same((inertia_test(loss(sample, metric=diag(1, 2, 1))), inertia_test(loss(sample))),
         (1, -1), "unweighted false alarm")
    a, mid, c = 64, 81, 98
    # Read generator weights from the action of a unit shear, using orbit sizes.
    for m in range(1, 9):
        sheared = symmetric(((1, 1), (0, 1)), m)
        for j in range(m):
            link2 = Q(comb(m, j)*sheared[j][j+1]**2, m*comb(m, j+1))
            same(link2, Q((m-j)*(j+1), m), "induced link normalization")
            for start, step in ((1, 101), (64, 17), (37, 1)):
                last = start+m*step
                x = start+j*step
                full2 = Q(16*m*start*last, (last-start)**2)
                pair2 = Q(16*x*(x+step), step**2*link2)
                same(full2 < pair2, m > 1, "adjacent continuous ceilings")
                same(Q(full2, pair2), Q(start*(m-j)*(j+1)*last, x*m*m*(x+step)),
                     "adjacent quotient")
    same((Q(32*a*c, (c-a)**2), Q(16*a*mid, (mid-a)**2)),
         (Q(224, 17)**2, Q(288, 17)**2), "equal gaps")
    same(Q(224, 288), Q(7, 9), "continuous ratio")
    print("TENSOR  orbit metric and sharp gains n=1..5  reference ratio=7/9")


MODULUS = 65521
WIDTHS = (1056,)*62+(64,)
DATA = tuple(j for j in range(1, 640) if j & (j-1))


def syndrome(word):
    # Fold a zero-padded block in half. The upper parity gives the next bit.
    index = 0
    for half in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        high = word >> half
        index = 2*index+(high.bit_count() & 1)
        word = (word ^ high) & ((1 << half)-1)
    return index


def pack(counts):
    index = 0
    for count, width in zip(counts, WIDTHS, strict=True):
        demand(0 <= count <= width, "tile overflow")
        index = (width+1)*index+count
    demand(index.bit_length() <= len(DATA), "index overflow")
    word = sum(((index >> j) & 1) << pos for j, pos in enumerate(DATA))
    syn = 0
    for pos in DATA:
        if word & (1 << pos):
            syn ^= pos
    for bit in range(10):
        if syn & (1 << bit):
            word |= 1 << (1 << bit)
    return word | (word.bit_count() & 1)


def repair(word):
    if word < 0 or word.bit_length() > 640:
        return None
    syn = syndrome(word)
    if word.bit_count() & 1:
        return (word ^ (1 << syn)) if syn < 640 else None
    return None if syn else word


def unpack(word):
    if word is None:
        return None
    z = sum(((word >> pos) & 1) << j for j, pos in enumerate(DATA))
    counts = []
    for width in reversed(WIDTHS):
        z, r = divmod(z, width+1)
        counts.append(r)
    return None if z else tuple(reversed(counts))


def query(word, tape, answer, j, direction=1):
    # Parallel prefix stages use descending writes. Undo in reverse gate order.
    control = unpack(repair(word))
    if control is None:
        return None, tape, ()
    flags, registers = zip(*(divmod(x, MODULUS) for x in tape))
    registers = list(registers)
    trace = []
    ops = [(i, i-h) for h in (1, 2, 4, 8, 16, 32)
           for i in reversed(range(h, len(tape)))]
    for sign in (-1, 1):
        if sign == 1:
            for i, c in enumerate(control):
                registers[i] = (registers[i]+direction*c) % MODULUS
        for dst, src in ops:
            registers[dst] = (registers[dst]+registers[src]) % MODULUS
            trace.append(registers[dst])
        answer = (answer+sign*registers[j]) % MODULUS
        for dst, src in reversed(ops):
            registers[dst] = (registers[dst]-registers[src]) % MODULUS
            trace.append(registers[dst])
        if sign == 1:
            for i, c in enumerate(control):
                registers[i] = (registers[i]-direction*c) % MODULUS
    restored = tuple(f*MODULUS+x for f, x in zip(flags, registers))
    return answer, restored, trace


def graph_attacks():
    same((len(DATA), sum(WIDTHS)), (629, 65536), "boundary geometry")
    demand(639*1056**62*64 > 2**638 and 1057**62*65 < 2**629, "packing bounds")
    ones = (1055,)+WIDTHS[1:]
    word = pack(ones)
    same(unpack(repair(word)), ones, "intact summary")
    same(pack((0,)*63), 0, "zero codeword")
    singles = pairs = 0
    for j in range(640):
        single = word ^ (1 << j)
        same(repair(single), word, ("correct", j))
        singles += 1
        for k in range(j):
            same(repair(single ^ (1 << k)), None, ("reject", k, j))
            pairs += 1
    same((singles, pairs), (640, 204480), "fault census")
    same(repair(1 << 640), None, "excess bit")
    same(repair((1 << 512) | (1 << 128) | 1), None, "shortened column")
    # 0,1,2 give syndrome 3. A valid but wrong final count results.
    same(unpack(repair(7)), (0,)*62+(1,), "three flips miscorrect")
    tape = (65535, 65521, 65520, 0, 1, 3, 4)*9
    for j in range(63):
        answer, saved, trace = query(word ^ (1 << (j*10)), tape, 17, j)
        same((answer, saved), ((16+sum(WIDTHS[:j+1])) % MODULUS, tape), "read")
        same(query(word, tape, 11, j)[2], trace, "answer-independent scratch")
        same(query(word, saved, answer, j, -1)[:2], (17, tape), "unread")
    same(query(word ^ 3, tape, 0, 62), (None, tape, ()), "reject before use")
    value = query(word ^ 1, tape, 0, 62)[0]
    same(value, 14, "wrapped boundary")
    false = pack((1054,)+WIDTHS[1:])
    same(query(false, tape, 0, 62)[0], 13, "semantic fault accepted")
    # Compare full inversion against supplying the first coordinate from the graph.
    channel = ((1, 0, 0), (0, 1, 0), (0, Q(3, 2), 1))
    restore = ((1, 0, 0), (0, 1, 0), (0, Q(-3, 2), 1))
    x = (sum(ones) % MODULUS, 3, -7)
    for err in product((-1, 1), repeat=3):
        readout = translated(act(channel, x), err)
        inv = act(restore, readout)
        gate = (value,)+inv[1:]
        e1, e2 = translated(x, inv, -1), translated(x, gate, -1)
        same(dot(e1, e1)-dot(e2, e2), 1, "exact graph lane")
    print("GRAPH  63 queries restored  640 corrected  204480 rejected  triple 0 -> 1")
    return value


def translated(x, y, factor=1):
    return tuple(a+factor*b for a, b in zip(x, y, strict=True))


def experiment(m, g, signal, noise):
    # Enumerate actual x, y, then subtract the graph prediction in sensor space.
    atoms = []
    for (s, p), (e, q) in product(signal, noise):
        x = translated(g, s)
        y = translated(act(m, x), e)
        atoms.append((x, translated(y, act(m, g), -1), p*q))
    same(sum(a[-1] for a in atoms), 1, "probability")
    return atoms


def risk(atoms, g, filt):
    total = 0
    for x, z, p in atoms:
        residual = translated(translated(g, act(filt, z)), x, -1)
        total += p*dot(residual, residual)
    return total


def isotropic(variance):
    # One active signed coordinate at a time, variance up to eight per axis.
    demand(0 <= variance <= 8, "probability range")
    return [((0, 0), 1-Q(variance, 8))]+[
        (v, Q(variance, 32)) for v in ((4, 0), (0, -4), (-4, 0), (0, 4))]


def fit(atoms, g):
    # Orthogonalize the two sensor columns in the finite probability space.
    def inner(u, v):
        return sum(p*a*b for a, b, (_, _, p) in zip(u, v, atoms, strict=True))

    z1, z2 = tr([z for _, z, _ in atoms])
    targets = tr([translated(x, g, -1) for x, _, _ in atoms])
    c = Q(inner(z1, z2), inner(z1, z1))
    v = translated(z2, z1, -c)
    fitted = []
    for t in targets:
        slope = Q(inner(t, v), inner(v, v))
        fitted.append((Q(inner(t, z1), inner(z1, z1))-c*slope, slope))
    return tuple(fitted)


def observer_attacks(value):
    g = (value, -value)
    m = ((1, 0), (Q(3, 2), 1))
    inverse = ((1, 0), (Q(-3, 2), 1))
    raw, graph = eye(2), diag(0, 0)
    same(times(inverse, m), raw, "left inverse")
    same(inertia_test(loss(inverse, 4)), 0, "norm two")
    same(inertia_test(loss(inverse, 4-Q(1, 2**20))), -1, "cap too small")
    noise = [(z, Q(1, 4)) for z in product((-1, 1), repeat=2)]
    eps = Q(1, 2**20)
    for theta in (0, Q(1, 2), 1-eps, 1, 1+eps, 2,
                  Q(17, 8)-eps, Q(17, 8), Q(17, 8)+eps, 4):
        atoms = experiment(m, g, isotropic(theta), noise)
        inv, fwd, prior = [risk(atoms, g, w) for w in (inverse, raw, graph)]
        same((inv, fwd, prior), (Q(17, 4), 2+Q(9, 4)*theta, 2*theta), "shear risks")
        same((inv < fwd, inv < prior), (theta > 1, theta > Q(17, 8)), "strict tests")
        w = fit(atoms, g)
        r = risk(atoms, g, w)
        same(r, Q(theta, 1+4*theta)+Q(4*theta, 4+theta), "Schur risk")
        demand(r <= min(inv, fwd, prior), "Wiener dominance")
        for k in (raw, inverse, graph, ((-2, 7), (3, -4))):
            delta = plus(k, w, -1)
            cost = sum(p*dot(act(delta, z), act(delta, z)) for _, z, p in atoms)
            same(risk(atoms, g, k)-r, cost, "orthogonal residual")
    # Half turn switches the raw comparison, preserving singular values.
    rotated = experiment(scale(-1, m), g, isotropic(Q(1, 2)), noise)
    same((risk(rotated, g, scale(-1, inverse)), risk(rotated, g, raw)),
         (Q(17, 4), Q(57, 8)), "phase")
    demand(risk(rotated, g, inverse) > risk(rotated, g, raw), "mismatched medium")
    phase = scale(Q(1, 5), ((3, -4), (4, 3)))
    phased = times(phase, m)
    undo = times(inverse, tr(phase))
    same(times(undo, phased), eye(2), "order-sensitive undo")
    for gap in (-eps, 0, eps):
        obs = experiment(phased, g, isotropic(Q(9, 25)+gap), noise)
        same(risk(obs, g, raw)-risk(obs, g, undo), Q(25, 4)*gap, "rotation threshold")
    # Test rank loss by a collision and two different optimal reconstructors.
    duplicate = ((1, 0), (1, 0))
    same(act(duplicate, (1, 1)), act(duplicate, (1, -1)), "unobservable sign")
    singular = experiment(duplicate, g, isotropic(1), [((0, 0), 1)])
    for k in (((1, 0), (0, 0)), ((0, 1), (0, 0))):
        same(risk(singular, g, k), 1, "rank loss")
    # Conditioning can induce nonzero cross-covariance despite zero means.
    selected = [(u, e) for u, e in product((-1, 1), repeat=2) if u+e == 0]
    same(tuple(map(sum, tr(selected))), (0, 0), "conditional means")
    same(sum(Q(u*e, 2) for u, e in selected), -1, "selection bias")
    same(sum(Q((Q(u+e, 2)-u)**2, 2) for u, e in selected), 1, "naive prediction fails")
    target = ((1, 0), (-2, 1))
    same(inertia_test(loss(times(target, inverse), 4)), -1, "downstream cap")
    actual = experiment(m, g, isotropic(4), noise)
    projected = [(act(target, x), z, p) for x, z, p in actual]
    same(fit(projected, act(target, g)), times(target, fit(actual, g)), "target placement")
    # Vertex comparisons for two distinct risks can reverse in the interior.
    def advantage(h):
        def loss_at(k):
            return sum(Q((k*(h*x+Q(e, 2))-x)**2, 4)
                       for x, e in product((-1, 1), repeat=2))
        return loss_at(1)-loss_at(Q(1, 2))
    demand(min(advantage(Q(1, 8)), advantage(2)) > 0, "endpoint wins")
    same(advantage(Q(2, 3)), Q(-7, 48), "interior defeat")
    # Wrongly centered sensor has an extra squared bias after filtering.
    biased = [(x, translated(z, (2, -1)), p) for x, z, p in actual]
    same(risk(biased, g, inverse)-risk(actual, g, inverse), 20, "centering")

    # Keep channel, trace noise, and signal fixed. Swap noise orientations.
    weak = diag(1, Q(1, 4))
    for count, exact in ((1, 31), (15, 241)):
        colored = [((0, 0), Q(3, 4))]
        for sign in (-1, 1):
            colored += [((sign, 0), Q(16-count, 128)), ((0, sign), Q(count, 128))]
        obs = experiment(weak, g, isotropic(1), colored)
        same(tuple(risk(obs, g, k) for k in (diag(1, 4), raw, graph)),
             (Q(exact, 64), Q(13, 16), 2), "fixed SNR and condition")
    # Minimal 1D example and an unbounded inverse blow-up family.
    for divisor in (4, 16, 256):
        a = Q(1, divisor)
        tie = Q(a*a*(1-a), 1+a)
        for v in (tie-eps, tie, tie+eps, a*a, Q(1, 2)):
            samples = [(s, a*s+e, Q(p, 2)) for s in (-1, 1)
                       for e, p in ((-1, Q(v, 2)), (0, 1-v), (1, Q(v, 2)))]
            demand(all(p >= 0 for _, _, p in samples), "scalar noise law")
            def scalar(k):
                return sum(p*(k*y-s)**2 for s, y, p in samples)
            same(scalar(divisor)-scalar(1), (divisor**2-1)*(v-tie), "scalar tie")
            same(scalar(divisor) < scalar(0), v < a*a, "graph tie")
            same(scalar(Q(a, a*a+v)), Q(v, a*a+v), "scalar linear optimum")
            # Disjoint signal supports permit perfect nonlinear decoding.
            same(len({y for _, y, _ in samples}), 6, "linear is not unrestricted")
            if divisor == 4 and v == Q(1, 2):
                same((scalar(4), scalar(1), scalar(0)), (8, Q(17, 16), 1), "blow-up")
    print("RISK  shear ties=1,17/8  scalar inverse/raw/graph=8,17/16,1  orientation flips")


def fro2(a):
    return sum(dot(row, row) for row in a)


def support_contact(center, point, v, allowed, radius2):
    # Common scaling for the two singular vectors cancels from the quotient.
    u = act(point, v)
    same(dot(u, u), dot(v, v), "norm contact")
    same(act(tr(point), u), v, "maximizer")
    masked = array(2, 2, lambda i, j: u[i]*v[j] if (i, j) in allowed else 0)
    gap = dot(u, u)-dot(u, act(center, v))
    demand(gap > 0 and fro2(masked) > 0, "nonzero projection")
    same(gap*gap, radius2*fro2(masked), "support distance")
    same(plus(center, masked, Q(gap, fro2(masked))), point, "projected contact")


def border(a, center, contact, radius, normal):
    # Compare distances to each OTHER point on the ellipse via a PSD form.
    d = diag(Q(1, 1-a*a), 1)
    outward = act(d, contact)
    same(dot(contact, outward), 1, "ellipse membership")
    same(dot(normal, normal), 1, "unit normal")
    same(translated(center, normal, radius), contact, "nearest contact")
    lam = Q(radius*normal[0], outward[0])
    same(tuple(lam*x for x in outward), translated(contact, center, -1), "stationary")
    residual = plus(eye(2), d, -lam)
    same(inertia_test(residual), 1, "global distance certificate")
    base = ((a, 0), center)
    same(inertia_test(loss(base)), 1, "strict center")
    support_contact(base, ((a, 0), contact), outward, {(1, 0), (1, 1)}, radius**2)
    for offset, expected in ((-Q(1, 2**40), 1), (0, 0), (Q(1, 2**40), -1)):
        size = radius+offset
        change = ((0, 0), tuple(size*x for x in normal))
        new = plus(base, change)
        same((det(change), fro2(change), new[0]), (0, size**2, base[0]), "rank one mask")
        same(inertia_test(loss(new)), expected, "frozen old row margin")
        if expected < 0:
            demand(det(loss(new)) < 0, "genuinely indefinite")
    # Check distances independently along a rational parametrization.
    for u in (Q(-3, 2), Q(-1, 2), 0, Q(4, 7), 1, 2):
        line = (1, u)
        step = Q(-2*dot(line, outward), dot(line, act(d, line)))
        point = translated(contact, line, step)
        same(dot(point, act(d, point)), 1, "second intersection")
        offset = translated(point, contact, -1)
        delta = translated(point, center, -1)
        same(dot(delta, delta)-radius**2, dot(offset, act(residual, offset)),
             "distance identity")


def perturb_attacks():
    tiny, tick = Q(1, 2**20), Q(1, 2**40)
    left, right = (Q(3, 5), Q(4, 5)), (Q(4, 5), Q(3, 5))
    ray = array(2, 2, lambda i, j: left[i]*right[j])
    same((det(ray), fro2(ray)), (0, 1), "unit rank one")
    for radius in (Q(1, 5), tiny):
        a = scale(1-radius, ((Q(3, 4), 0), (Q(7, 16), Q(3, 4))))
        same(act(a, right), tuple((1-radius)*x for x in left), "singular direction")
        same(inertia_test(loss(a, (1-radius)**2)), 0, "no larger singular value")
        for h, target in ((-tick, 1), (0, 0), (tick, -1)):
            moved = plus(a, ray, radius+h)
            same(inertia_test(loss(moved)), target, "unrestricted margin")
            if h > 0:
                demand(det(loss(moved)) < 0, "indefinite after rank one")
        leak = plus(a, ((0, tick), (0, 0)))
        same((inertia_test(loss(leak)), act(leak, (0, 1))[0]), (1, tick), "shock")
        drift = plus(a, diag(tick, 0))
        same(act(drift, (1, 0))[0]-act(a, (1, 0))[0], tick, "old block drift")
    border(Q(3, 4), (Q(3, 8), Q(45, 64)), (Q(7, 16), Q(3, 4)), Q(5, 64), right)
    border(Q(3, 4), (Q(7, 16)-tiny, Q(3, 4)*(1-tiny)),
           (Q(7, 16), Q(3, 4)), 5*Q(tiny, 4), right)
    z = (Q(168, 221), Q(33, 65))
    normal = (Q(952, 1073), Q(495, 1073))
    border(Q(8, 17), translated(z, normal, -tiny), z, tiny, normal)
    # Endpoint multiplier. Two distinct nearest contacts and singular certificate.
    k2 = Q(9, 25)
    d = diag(Q(1, k2), 1)
    center = (0, Q(64, 125))
    same(inertia_test(plus(eye(2), d, -k2)), 0, "hard case")
    for sign in (-1, 1):
        z = (sign*k2, Q(4, 5))
        same(dot(z, act(d, z)), 1, "contact")
        same(translated(z, act(d, z), -k2), center, "nearest double contact")
        delta = translated(z, center, -1)
        same(dot(delta, delta), Q(3321, 15625), "multiple minimizers")
    for sign, h in product((-1, 1), (-tick, 0, tick)):
        moved = ((Q(4, 5), 0), (sign*(Q(12, 25)+h), Q(3, 5)))
        same(inertia_test(loss(moved)), (h < 0)-(h > 0), "shear-only")
    before = ((Q(4, 5), 0), (Q(47, 100), Q(3, 5)))
    point = ((Q(4, 5), 0), (Q(12, 25), Q(3, 5)))
    support_contact(before, point, (4, Q(9, 5)), {(1, 0)}, Q(1, 100)**2)
    rounded = (before[0], (Q(round(10*before[1][0]), 10), before[1][1]))
    same((rounded[1][0], inertia_test(loss(rounded))), (Q(1, 2), -1), "tenths")
    # Nearest grid, all positive non-ties. Individually safe entries need not compose.
    sample = ((Q(47, 64), 0), (Q(29, 64), Q(47, 64)))
    grid = tuple(tuple(Q(round(8*x), 8) for x in row) for row in sample)
    diff = plus(grid, sample, -1)
    same((inertia_test(loss(sample)), inertia_test(loss(grid))), (1, -1), "rounding flip")
    same(fro2(diff), Q(11, 4096), "rounding error")
    demand(fro2(diff) < Q(3, 256), "three-entry budget")
    # All lower triangular errors allowed. Certify separation without a Hessian.
    r, lam = Q(4, 7), Q(1, 32)
    s = 1-r*r
    hit = ((r, 0), (s, r))
    direction = ((r, 0), (1, r))
    center = plus(hit, direction, -lam)
    distance2 = fro2(plus(hit, center, -1))
    support_contact(center, hit, (1, r), {(0, 0), (1, 0), (1, 1)}, distance2)
    same(distance2, Q(9*lam, 7)**2, "lower triangular radius")
    demand(3*lam < s, "global separation constant")
    for h, target in ((-tick, 1), (0, 0), (tick, -1)):
        same(inertia_test(loss(plus(center, direction, lam+h))), target, "masked sign")
    for a, b in product((r, -r, 0, 1, -1, Q(7, 8)), repeat=2):
        for u in (-1, 0, s, 1):
            other = ((a, 0), (u, b))
            da, db, ds = a-r, b-r, u-s
            remainder = s*(da**2+db**2)+ds**2-(a+r)*(b+r)*da*db
            same(-det(loss(other)), 2*s*(r*(da+db)+ds)+remainder, "exact remainder")
            demand(remainder <= 3*fro2(plus(other, hit, -1)), "remainder bound")
            if det(loss(other)) == 0 and other != hit:
                demand(fro2(plus(other, center, -1)) > distance2, "other contacts")
    print("MARGIN  rank-one frozen-row radius=1/1048576  overshoot=1/1099511627776")
    print("ROUND  nearest eighths switch strict contraction to indefinite")


def arithmetic_attacks():
    # Check the entire multiplication tensor by signed term incidence.
    terms = (
        ((1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
        ((0, 0, 1, 1), (1, 0, 0, 0), (0, 0, 1, -1)),
        ((1, 0, 0, 0), (0, 1, 0, -1), (0, 1, 0, 1)),
        ((0, 0, 0, 1), (-1, 0, 1, 0), (1, 0, 1, 0)),
        ((1, 1, 0, 0), (0, 0, 0, 1), (-1, 1, 0, 0)),
        ((-1, 0, 1, 0), (1, 1, 0, 0), (0, 0, 0, 1)),
        ((0, 1, 0, -1), (0, 0, 1, 1), (1, 0, 0, 0)),
    )
    misses = [0]*7
    tensor = {}
    for i, j, k in product(range(4), repeat=3):
        expected = int(i % 2 == j//2 and k//2 == i//2 and k % 2 == j % 2)
        contributions = [u[i]*v[j]*w[k] for u, v, w in terms]
        same(sum(contributions), expected, "bilinear coefficients")
        tensor[i, j, k] = sum(contributions)
        for index in range(7):
            misses[index] += int(sum(contributions)-contributions[index] != expected)
    demand(min(misses) > 0, "every single term omission detected")
    # Tensor the two-bit coefficient law twice, regrouping indices by matrix axis.
    for i, j, k, l in product(range(4), repeat=4):
        for p, q in product(range(4), repeat=2):
            coef = 1
            for bit in (0, 1):
                coords = [(x >> bit) & 1 for x in (i, j, k, l, p, q)]
                a, b, c, d, e, f = coords
                coef *= tensor[2*a+b, 2*c+d, 2*e+f]
            same(coef, int(i == p and j == k and l == q), "four-dimensional tensor")
    # The mixed factor error can push the true update beyond the linear estimate.
    factor = diag(Q(3, 4), Q(1, 2))
    shift = diag(Q(13, 50), 0)
    linear = plus(times(factor, factor), times(factor, shift), 2)
    actual = power(plus(factor, shift), 2)
    same(plus(linear, times(shift, shift)), actual, "mixed term")
    same((inertia_test(loss(linear)), inertia_test(loss(actual))), (1, -1),
         "linearized error alone")
    j = ((0, 0, 1, 0), (0, 0, 0, 1), (-1, 0, 0, 0), (0, -1, 0, 0))
    symp = diag(2, 3, Q(1, 2), Q(1, 3))
    same(times(tr(symp), times(j, symp)), j, "symplectic")
    same((det(symp), inertia_test(loss(symp))), (1, -1), "volume")
    damped = scale(Q(1, 4), symp)
    same(inertia_test(loss(damped)), 1, "damped block")
    same(times(tr(damped), times(j, damped)), scale(Q(1, 16), j), "conformal")
    leak = plus(damped, diag(Q(1, 2**40), 0, 0, 0))
    same(inertia_test(loss(leak)), 1, "still strict")
    demand(times(tr(leak), times(j, leak)) != scale(Q(1, 16), j), "form fails")
    for h, conformal in ((0, True), (Q(1, 2**40), False)):
        l = Q(1, 2)+h
        for k in (l, Q(1, 2)):
            a = ((Q(1, 2), 0, 0, 0), (0, Q(1, 2), 0, 0),
                 (0, l, Q(1, 2), 0), (k, 0, 0, Q(1, 2)))
            same(inertia_test(loss(a)), 1, "damped shear")
            same(times(tr(a), times(j, a)) == scale(Q(1, 4), j),
                 conformal or k == l, "symmetric link")
    print("ARITHMETIC  64/64 coefficient identities  7/7 deletions detected  J4 checked")


def main():
    product_attacks()
    depth_attacks()
    stein_attacks()
    tensor_attacks()
    observer_attacks(graph_attacks())
    perturb_attacks()
    arithmetic_attacks()
    print("PASS  exact finite witnesses  NO_FORCED_LINK")


if __name__ == "__main__":
    main()
