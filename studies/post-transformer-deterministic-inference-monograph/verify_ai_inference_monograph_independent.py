#!/usr/bin/env python3
"""Independent exact checks of a deterministic inference envelope.

Only finite regressions live here. The uniform estimates require the proofs.
Run with python3 -I -B, with or without -O or -W error.
"""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


def insist(condition, message):
    if not condition:
        raise ArithmeticError(message)


def dot(x, y):
    return sum((s * t for s, t in zip(x, y, strict=True)), F(0))


def energy(x):
    return dot(x, x)


def blend(*terms):
    return tuple(sum(c * v[i] for c, v in terms)
                 for i in range(len(terms[0][1])))


def turn(x, u=(0, F(1, 2)), v=(1, 0)):
    """Rank-one chart via the two scalar unknowns v'z and -u'z."""
    p, q = 1 + dot(v, u), energy(v)
    r, s = -energy(u), 1 - dot(u, v)
    delta = p * s - q * r
    insist(delta >= 1, "Gram determinant")
    alpha = (s * dot(v, x) + q * dot(u, x)) / delta
    beta = (-p * dot(u, x) - r * dot(v, x)) / delta
    return blend((1, x), (-2 * alpha, u), (-2 * beta, v))


def chart_checks():
    insist(turn((1, 0)) == (F(3, 5), -F(4, 5)), "turn sign")
    insist(turn((0, 1)) == (F(4, 5), F(3, 5)), "turn orientation")
    for u in ((0, 0, 0), (3, 0, 0), (0, F(1, 2), 1), (1, -3, 2)):
        v = (1, 0, 0)
        for x in product((-1, 0, 2), repeat=3):
            y = turn(x, u, v)
            z = blend((1, y), (1, x))
            # Check the unreduced implicit equation directly in ambient space.
            left = blend((1, y), (dot(v, z), u), (-dot(u, z), v))
            insist(left == x and energy(y) == energy(x), "Cayley equation")
            if u[1:] == (0, 0):
                insist(y == x, "dependent columns")
    # Exact directional derivative from differentiating (I+A)y=(I-A)x.
    e = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for x, g in product(e, repeat=2):
        d_loss = tuple(-2 * (dot(g, h) * dot(v, x) - dot(g, v) * dot(h, x))
                       for h in e)
        adjoint = tuple(tuple(a * b for b in x) for a in g)
        expected = tuple(-2 * (adjoint[i][0] - adjoint[0][i]) for i in range(3))
        insist(d_loss == expected and (any(d_loss) == ((x == v) != (g == v))),
               "projected gradient")


def evolve(sites, old, new, shear, link):
    """An actual simultaneous update on pairs of two-component vectors."""
    out = []
    prev_x = prev_y = (0, 0)
    for x, y in sites:
        out.append((turn(blend((old, x), (link, prev_x))),
                    turn(blend((new, y), (shear, x), (link, prev_y)))))
        prev_x, prev_y = x, y
    return tuple(out)


def propagate(j, depth, steps, params):
    state = (((j, 0), (0, 0)),) + (((0, 0), (0, 0)),) * (depth - 1)
    axis = (1, 0)
    for _ in range(steps):
        state = evolve(state, *params)
        axis = turn(axis)
    return tuple(dot(y, axis) for x, y in state)


def predicted(params, k, h):
    ro, rn, shear, link = params
    if k <= h:
        return F(0)
    n = k - h
    return shear * comb(k, h) * link ** h * sum(
        ro ** i * rn ** (n - i - 1) for i in range(n))


def reserve(slope, count, multiplicity, width):
    slots = (1 << width) // multiplicity
    return slots >= count or slots * slope >= 1


def classify(values, multiplicity, slope):
    # Construct actual classes in a different ordering from the input stream.
    classes = defaultdict(list)
    for secret, (j, z) in product(range(multiplicity), enumerate(values)):
        classes[z // 1].append((j, secret))
    n = len(values)
    largest = max(map(len, classes.values()))
    possible = n if not slope else min(n, -((-slope.denominator) // slope.numerator))
    insist(largest == len(classes[0]) == possible * multiplicity, "fibre maximum")
    width = 0
    while (1 << width) < largest:
        width += 1
    for bits in range(width + 2):
        fits = all(len(group) <= 1 << bits for group in classes.values())
        insist(fits == reserve(slope, n, multiplicity, bits), "inclusive threshold")
    return classes, width


# The high syndrome bit records parity. Data bits are addressed systematically.
COLUMNS = tuple(1 << i for i in range(10)) + tuple(
    i for i in range(1, 640) if i.bit_count() > 1) + (0,)
SINGLE = {1024 + v: 1 << i for i, v in enumerate(COLUMNS)}


def syndrome(word):
    syn = 0
    while word:
        bit = word & -word
        syn ^= 1024 + COLUMNS[bit.bit_length() - 1]
        word -= bit
    return syn


def pack(payload):
    insist(0 <= payload < 1 << 629, "payload range")
    page = payload << 10
    page |= syndrome(page) & 1023
    return page | ((page.bit_count() % 2) << 639)


def recover(word):
    s = syndrome(word)
    if s and s not in SINGLE:
        return None
    corrected = word ^ SINGLE.get(s, 0)
    return (corrected >> 10) % (1 << 629)


def pages():
    insist(len(SINGLE) == 640 and 639 * 2**629 > 2**638, "punctured packing")
    for i in range(629):
        w = pack(1 << i)
        insist(recover(w) == 1 << i and syndrome(w) == 0 and w.bit_count() >= 4,
               "basis page")
    # Translation by a valid codeword leaves the complete syndrome unchanged.
    ones = (1 << 629) - 1
    full = pack(ones)
    for p in range(640):
        insist(recover(full ^ (1 << p)) == ones, "single error")
    doubles = 0
    for p, q in combinations(range(640), 2):
        insist(recover((1 << p) + (1 << q)) is None, "double error")
        doubles += 1
    insist(doubles == 204480 and recover(3 + (1 << 10)) == 1, "triple alias")
    insist(recover((1 << 9) + (1 << 8) + (1 << 639)) is None, "absent column")
    # The two source trees reduce at the root and at its left child.
    originals = (("I", ("a", "b")), (("I", "a"), "b"))
    targets = (originals[0][1], (originals[1][0][1], originals[1][1]))
    insist(originals[0] != originals[1] and targets[0] == targets[1] == ("a", "b"),
           "hidden sites")
    for keep in (0, 1):
        tags = {(target, i % (1 << keep)) for i, target in enumerate(targets)}
        insist((len(tags) == 2) == bool(keep), "site recovery")
    # For two messages and length <= 4, translation fixes one word at zero.
    for n in range(1, 5):
        def obligations(w):
            return {z for z in range(1 << n) if (w ^ z).bit_count() <= 1}

        def forbidden(w):
            return {z for z in range(1 << n) if (w ^ z).bit_count() == 2}

        feasible = [w for w in range(1, 1 << n)
                    if obligations(0).isdisjoint(obligations(w) | forbidden(w))
                    and obligations(w).isdisjoint(forbidden(0))]
        insist(feasible == ([15] if n == 4 else []), "minimum binary distance")
    insist(7 in obligations(15) and (7 ^ 0).bit_count() == 3, "forced error")


def cycle_checks():
    """Two third differences give a parity check for the degree-two probes."""
    modulus = 65521
    insist(all(modulus % i for i in range(2, 256)), "field")
    cols = ((-1, 0), (3, -1), (-3, 3), (1, -3), (0, 1))
    for (a, b), (c, d) in combinations(cols, 2):
        insist((a * d - c * b) % modulus != 0, "projective separation")

    def decode(samples):
        u, v = (int(dot(row, samples)) % modulus for row in zip(*cols))
        clean = list(samples)
        if u or v:
            for i, (a, b) in enumerate(cols):
                if (u * b - v * a) % modulus == 0:
                    err = (u if a else v) * pow(a or b, -1, modulus)
                    clean[i] -= err
                    break
            else:
                return None
        return (3 * clean[0] - 3 * clean[1] + clean[2]) % modulus

    def probe(start, end, value, lane):
        def gauge(z):
            return (z + 2) ** (lane + 3)
        return (value + start * lane + (end + 1) * lane**2
                + gauge(end) - gauge(start)) % modulus

    for chord in (14, 15, 0):
        packet = [(probe(0, 2, chord, i) - probe(0, 1, 11, i) - probe(1, 2, 3, i))
                  % modulus for i in range(1, 6)]
        for j, error in product(range(5), (0, 1, 8, modulus - 1)):
            noisy = packet.copy()
            noisy[j] = (noisy[j] + error) % modulus
            insist(decode(noisy) == (chord - 14) % modulus, "cycle subtraction")
    insist(decode([0, 0, 2, 6, 0]) == 2, "two bad lanes can alias")


def rows_by_columns(left, right):
    columns = list(zip(*right, strict=True))
    return [[dot(row, col) for col in columns] for row in left]


def transposed(m):
    return [list(row) for row in zip(*m, strict=True)]


def trace(m):
    return sum(row[i] for i, row in enumerate(m))


def defect(m, cap=1, weight=1):
    return [[(cap if i == j else 0) - weight * entry
             for j, entry in enumerate(row)] for i, row in enumerate(m)]


def spectrum_coefficients(m):
    """Coefficients of det(I+tM) by Newton identities, including the constant."""
    insist(m == transposed(m), "real symmetric test required")
    traces = []
    coeff = [F(1)]
    power = m
    for k in range(1, len(m) + 1):
        traces.append(trace(power))
        coeff.append(sum((-1)**i * val * coeff[k-i-1]
                         for i, val in enumerate(traces)) / k)
        if k < len(m):
            power = rows_by_columns(power, m)
    return coeff


def is_psd(m):
    # A negative eigenvalue would give a positive root.
    return min(spectrum_coefficients(m)) >= 0


def is_strict(m):
    return min(spectrum_coefficients(defect(rows_by_columns(transposed(m), m)))) > 0


def discounted(m, q, forward):
    """Solve G = I + q B G B' entry by entry in triangular dependency order."""
    b = transposed(m) if forward else m
    n = len(m)
    order = range(n - 1, -1, -1) if forward else range(n)
    support = [[k for k, val in enumerate(row) if val] for row in b]
    g = [[None] * n for _ in b]
    for i in order:
        for j in order:
            rhs = F(i == j)
            for z, w in product(support[i], support[j]):
                if (z, w) != (i, j):
                    rhs += q * b[i][z] * g[z][w] * b[j][w]
            pivot = 1 - q * b[i][i] * b[j][j]
            insist(pivot > 0, "discounted pivot")
            g[i][j] = rhs / pivot
    recon = rows_by_columns(rows_by_columns(b, g), transposed(b))
    insist(g == defect(recon, 1, -q), "Stein residual")
    insist(min(spectrum_coefficients(g)) > 0, "Stein positivity")
    return g


def collapsed(u, v, s, q, cap):
    # Compare both implicit solutions with the proposed scalar determinant.
    m = [[u, 0], [s, v]]
    a, b, d = 1 - q*u*u, 1 - q*v*v, 1 - q*u*v
    w = 1 - q
    polynomial = (d*d * (cap*a-w) * (cap*b-w)
                  - q*w*s*s * (cap*(1-q*q*u*u*v*v)-w))
    spectra = []
    for side in (True, False):
        g = discounted(m, q, side)
        coefficients = spectrum_coefficients(defect(g, cap, w))
        spectra.append(coefficients)
        insist(coefficients[2] * a*b*d*d == polynomial, "cleared determinant")
        insist((min(coefficients) >= 0) == (polynomial >= 0), "contact pivot")
    insist(spectra[0] == spectra[1], "two-mode spectra")
    return polynomial


def interpolate_at_integers(fn):
    # Integer abscissae 0,...,4 fix a polynomial of degree at most four.
    diffs = [fn(i) for i in range(5)]
    coeff = [F(0)] * 5
    basis = [F(1)]
    for k in range(5):
        for j, entry in enumerate(basis):
            coeff[j] += diffs[0] * entry
        diffs = [y - x for x, y in zip(diffs, diffs[1:])]
        basis = [(x - k*y) / (k+1) for x, y in zip([F(0)] + basis, basis + [F(0)])]
    return coeff


def patches():
    u, s = F(6, 7), F(4, 7)

    def value(x):
        q = x / (1+x)
        # Work directly from the forward Gram matrix rather than its formula.
        g = discounted([[u, 0], [s, u]], q, True)
        det = spectrum_coefficients(defect(g, 2, 1-q))[-1]
        return 7**8 * (1+x)**4 * (1-q*u*u)**4 * det

    base = interpolate_at_integers(lambda i: value(F(i)))
    small = interpolate_at_integers(lambda i: (1+i)**4 * value(F(4*i, 1+i)))
    large = interpolate_at_integers(lambda i: value(F(4+i)))
    insist(base == [5764801, 7294238, -372155, -440804, 114244], "quartic")
    insist(small == [5764801, 52236156, 116165182, 70469644, 30022281],
           "bounded interval")
    insist(large == [30022281, 12404870, 5305621, 1387100, 114244], "tail")
    for x in (F(1, 99), F(13, 7), F(19, 4), F(80)):
        insist(value(x) == sum(t*x**i for i, t in enumerate(base)), "quartic sample")


HALF = F(1, 2)
RATE = F(7, 8)
TABLE = ((F(1, 8), F(3, 32), 22, 5, 642),
         (F(1, 4), F(3, 16), 12, 4, 641),
         (F(1, 3), F(1, 4), 8, 3, 640),
         (F(1, 2), F(3, 8), 6, 3, 640))


def systematic_bits(n):
    # Remove the overall parity coordinate. Count dyadic check positions.
    return sum(i.bit_count() != 1 for i in range(1, n))


def table_checks():
    for n in range(4, 660):
        k = systematic_bits(n)
        insist(n * (1 << k) <= 1 << (n-1) < n * (2 << k), "full service")
    for shear, slope, peak, bits, shortest in TABLE:
        params = (HALF, HALF, shear, F(1, 4))
        projections = [propagate(j, 2, 3, params)[1] for j in range(16)]
        insist(projections == [j * slope for j in range(16)], "calibrated read")
        groups, width = classify(projections, 2, slope)
        insist(len(groups[0]) == peak and bits == width, "table")
        insist(max(groups) < 16, "metadata bin range")
        for observed, group in groups.items():
            start = min(j for j, secret in group)
            ratios = [divmod(label, 2) for label in range(len(group))]
            insist({(start+j, h) for j, h in ratios} == set(group), "amplitude rank")
            insist(start == -((-observed) // slope), "first amplitude")
        raw_cell = [[HALF, 0], [shear, HALF]]
        expected = {F(1, 8): F(35, 64), F(1, 4): HALF, F(1, 3): F(65, 144), HALF: F(5, 16)}
        gram = rows_by_columns(transposed(raw_cell), raw_cell)
        insist(spectrum_coefficients(defect(gram))[-1] == expected[shear], "table birth")
        scaled = [[F(6, 7), 0], [shear/RATE, F(6, 7)]]
        unit = is_psd(defect(rows_by_columns(transposed(scaled), scaled)))
        insist(unit == (shear == F(1, 8)), "table unit cap")
        insist(systematic_bits(shortest-1) < 626 + width <= systematic_bits(shortest),
               "packet width")
        if shortest == 640:
            for observed, group in groups.items():
                for label, original in enumerate(group):
                    metadata = (1 << 626) - 6
                    payload = metadata * 8 + label
                    for fault in (0, 1, 10, 11, 521, 639):
                        raw = pack(payload) ^ (1 << fault)
                        decoded = recover(raw)
                        info, index = divmod(decoded, 8)
                        insist(info == metadata and groups[observed][index] == original,
                               "page to original")
        print(f"S={shear} projection={slope} peak={peak} bits={width} length={shortest}")

    for r, t, s, b in product((0, HALF, F(2, 3)), (0, HALF), (0, HALF, 2), (0, F(1, 4))):
        params = (r, t, s, b)
        for k in (0, 1, 2, 4, 6):
            for h, actual in enumerate(propagate(1, 4, k, params)):
                insist(actual == predicted(params, k, h), "path coefficient")
                for n, m in ((1, 1), (3, 5), (10, 2)):
                    classify([j * actual for j in range(n)], m, actual)
    # Tightness on either side of the inclusive width threshold.
    for slope, fits in ((F(249, 1000), False), (F(1, 4), True), (F(251, 1000), True)):
        _, width = classify([j*slope for j in range(16)], 2, slope)
        insist((width <= 3) == fits, "inclusive endpoint")


def finite_depth(layers, params, scale):
    ro, rn, s, b = params
    m = [[F(0)] * (2*layers) for _ in range(2*layers)]
    for i, row in enumerate(m):
        row[i] = (rn if i % 2 else ro) / scale
        if i % 2:
            row[i-1] = s / scale
        if i >= 2:
            row[i-2] = b / scale
    return m


def gram_checks():
    for u, v, s, q, c in product((0, HALF, F(6, 7), 1), (0, F(2, 3), 1),
                                 (0, F(4, 7), 1), (F(1, 19), HALF, F(31, 32)),
                                 (1, F(5, 4), 2)):
        collapsed(u, v, s, q, c)

    for shear, *_ in TABLE:
        params = (HALF, HALF, shear, F(1, 4))
        for layers, q in product((1, 2, 3), (F(1, 5), F(4, 5), F(19, 20))):
            m = finite_depth(layers, params, RATE)
            for side in (True, False):
                g = discounted(m, q, side)
                insist(is_psd(defect(g, 2, 1-q)), "finite depth C=2")
    patches()
    for shear in (F(13, 56), F(13, 56) + F(1, 1000), F(1, 3)):
        j = [[F(6, 7), 0], [shear / RATE, F(6, 7)]]
        ok = is_psd(defect(rows_by_columns(transposed(j), j)))
        insist(ok == (shear <= F(13, 56)), "unit scaled cap")
    insist(collapsed(F(6, 7), F(6, 7), F(8, 21), F(1, 10), 1) < 0,
           "width three cannot meet C=1")


def separation_checks():
    for a, d, s in product((0, HALF, F(3, 4), 1, F(5, 4)), repeat=3):
        ok = is_strict([[a, 0], [s, d]])
        insist(ok == (max(a, d) < 1 and s*s < (1-a*a)*(1-d*d)), "birth guard")

    contact = F(3, 4)
    for s in (contact, 1):
        m = [[HALF, 0], [s, HALF]]
        insist(not is_strict(m), "strict contact")
        insist(is_psd(defect(rows_by_columns(transposed(m), m))) == (s == contact),
               "strict versus closed")
        z = (2, 1)
        y = tuple(dot(row, z) for row in m)
        insist(y == (1, 2*s+HALF) and (energy(y) == energy(z)) == (s == contact),
               "critical direction")
        for q in (F(1, 100), HALF, F(99, 100)):
            bound = (1 + s / (RATE - HALF)) ** 2
            insist(collapsed(HALF/RATE, HALF/RATE, s/RATE, q, bound) >= 0,
                   "bounded transient at birth failure")

    insist(is_strict([[HALF, 0], [F(1, 4), HALF]]), "isolated cell")
    # At b=1 the old channel alone grows. New and old lanes are orthogonal.
    start = (((1, 0), (0, 0)), ((0, 0), (0, 0)))
    out = evolve(start, HALF, HALF, F(1, 4), 1)
    insist(sum(energy(x) for x, y in out) == F(5, 4), "old projection")
    insist(sum(energy(x) + energy(y) for x, y in out) == F(21, 16), "full gain")

    # Finite support impulse, including the scaled spectral boundary.
    for link in (1, RATE-HALF):
        x, y = [1], [0]
        for k in range(1, 21):
            y = [a*F(1, 4) + b*HALF + c*link
                 for a, b, c in zip(x+[0], y+[0], [0]+y)]
            x = [a*HALF + b*link for a, b in zip(x+[0], [0]+x)]
            insist(sum(x) == (link+HALF)**k, "old binomial mass")
            insist(sum(y) == k*F(1, 4)*(link+HALF)**(k-1), "critical mass")
            insist((k+1)*energy(x) >= sum(x)**2 and (k+1)*energy(y) >= sum(y)**2,
                   "column bound")
    # A rectangular transfer with a non-normal new block catches a wrong inverse.
    witness = (1, 0, F(6, 7))
    image = (F(3, 4), HALF + F(3, 4)*witness[2], 0)
    insist(energy(image) - energy(witness) == F(15, 112), "orientation")
    insist(1-F(3, 4)**2 - HALF**2 > 0, "wrong inverse would pass")


def route_and_window():
    # A new write can leave the endpoint fixed while changing the authorised trace.
    snapshot = {(0, "a"): (1, 1), (1, "b"): (3, 2), (2, "b"): (3, 3)}

    def read():
        node, stamps = 0, []
        for relation in ("a", "b"):
            if (node, relation) not in snapshot:
                return None
            node, stamp = snapshot[node, relation]
            stamps.append(stamp)
        return node, tuple(stamps)

    first = read()
    saved = snapshot[0, "a"]
    snapshot[0, "a"] = (2, 4)
    second = read()
    insist(first == (3, (1, 2)) and second == (3, (4, 3)), "route provenance")
    del snapshot[0, "a"]
    insist(read() is None, "missing hop")
    snapshot[0, "a"] = saved
    insist(first == read(), "restore snapshot")

    params = (HALF, HALF, F(1, 3), F(1, 4))
    gains = [propagate(1, 2, k, params)[1] for k in range(24)]
    insist(gains[2:6] == [F(1, 6), F(1, 4), F(1, 4), F(5, 24)], "dwell gains")
    insist([k for k, x in enumerate(gains) if reserve(x, 16, 2, 3)] == [3, 4],
           "window")
    insist(2 * 2 * RATE**24 < F(1, 4), "tail exclusion")
    insist(reserve(HALF, 16, 2, 2) and not reserve(HALF-F(1, 100), 16, 2, 2),
           "one fewer rank bit")
    for r, t in ((HALF, HALF), (F(1, 3), F(4, 5)), (F(5, 6), F(2, 3))):
        delta = [0, 1]
        for j in range(1, 20):
            delta.append(r * delta[-1] + t**j)
            insist(delta[j]**2 - delta[j-1]*delta[j+1] == (r*t)**(j-1),
                   "transfer ratio")
    insist((1 - F(1, 8))*(1 - 0) == F(7, 8) and (1 - HALF)**2 == F(1, 4),
           "remaining relaxation")


def conditional_risk():
    # Centred three-point noise law with unit support radius.
    for variance in (0, F(1, 13), F(1, 12), F(1, 11), F(1, 4)):
        weights = ((-1, HALF*variance), (0, 1-variance), (1, HALF*variance))
        risk = [sum(HALF * weight * (d*(z*HALF+noise)-z)**2
                    for z in (-1, 1) for noise, weight in weights) for d in range(3)]
        insist(risk == [1, F(1, 4)+variance, 4*variance], "conditional risks")
        insist((risk[2] < min(risk[:2])) == (variance < F(1, 12)), "strict win")
    for shear, slope, *_ in TABLE[2:]:
        displacement = propagate(2, 2, 3, (HALF, HALF, shear, F(1, 4)))[1]
        insist(displacement == 2*slope and (displacement <= HALF) == (shear == F(1, 3)),
               "composed inverse")


def main():
    chart_checks()
    cycle_checks()
    pages()
    print("PASS chart, cycle probes, binary page (640 singles, 204480 doubles), site ambiguity")
    route_and_window()
    table_checks()
    conditional_risk()
    gram_checks()
    separation_checks()
    print("PASS two discounted forms, quartic, independent failure cases")
    print("Finite exact regressions only. NO_FORCED_LINK")


if __name__ == "__main__":
    main()
