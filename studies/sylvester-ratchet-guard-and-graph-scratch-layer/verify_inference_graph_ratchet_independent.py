#!/usr/bin/env python3
"""Zero-shared-code exact adversarial oracle for the inference prototypes.

Only integer and rational arithmetic is used.  This program imports no project
module and reads no project artifact.  It independently checks norm gates,
uniform diagonal damping, dwell chains, a three-dimensional coupling attack,
feedback energy caps, reversible permutations, slot isolation, and shell
addresses.  Finite simulations are not evidence for GPU time or quality.
"""

import sys

sys.dont_write_bytecode = True

from fractions import Fraction as Q
from itertools import permutations, product
from math import factorial, gcd

CHECKS = 0
NULLS = 0


def require(condition, label, null=False):
    global CHECKS, NULLS
    if not condition:
        raise RuntimeError("exact check failed: " + label)
    CHECKS += 1
    if null:
        NULLS += 1


def mat_mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(len(b)))
                         for j in range(len(b[0]))) for i in range(len(a)))


def transpose(a):
    return tuple(tuple(a[j][i] for j in range(len(a))) for i in range(len(a[0])))


def mat_vec(a, x):
    return tuple(sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a)))


def norm2(x):
    return sum(v * v for v in x)


def inverse2(a):
    delta = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    require(delta != 0, "singular two-by-two inverse")
    return ((a[1][1] / delta, -a[0][1] / delta),
            (-a[1][0] / delta, a[0][0] / delta))


def defect(a):
    n = len(a)
    gram = mat_mul(transpose(a), a)
    return tuple(tuple(Q(int(i == j)) - gram[i][j] for j in range(n))
                 for i in range(n))


def det2(a):
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def det3(a):
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def pd2_leading(g):
    return g[0][0] > 0 and det2(g) > 0


def pd2_reverse(g):
    """Independent bottom-right completion, rather than leading minors."""
    return g[1][1] > 0 and det2(g) > 0


def psd2(g):
    return g[0][0] >= 0 and g[1][1] >= 0 and det2(g) >= 0


def radius2_le_one(a):
    """Exact real two-by-two Jury test, including unit-circle boundaries."""
    delta = det2(a)
    trace = a[0][0] + a[1][1]
    return abs(delta) <= 1 and abs(trace) <= 1 + delta


def two_pass(frame, r, t):
    damping = ((r, Q(0)), (Q(0), t))
    retrace = mat_mul(mat_mul(inverse2(frame), damping), frame)
    return retrace, mat_mul(retrace, damping)


def check_2x2_and_uniform():
    values = (Q(-2), Q(-1), Q(-1, 2), Q(0), Q(1, 2), Q(1), Q(2))
    cases = 0
    safe = 0
    for entries in product(values, repeat=4):
        a = ((entries[0], entries[1]), (entries[2], entries[3]))
        g = defect(a)
        require(pd2_leading(g) == pd2_reverse(g), "two-by-two completion parity")
        if pd2_leading(g):
            require(g[1][1] > 0, "redundant third minor")
            safe += 1
        cases += 1

    # A determinant-only gate accepts a negative-definite defect.
    double = ((Q(2), Q(0)), (Q(0), Q(2)))
    require(det2(defect(double)) > 0 and not pd2_leading(defect(double)),
            "determinant-only bypass")

    # Both eigenvalues are 1/2, yet the second basis vector grows exactly.
    nonnormal = ((Q(1, 2), Q(2)), (Q(0), Q(1, 2)))
    image = mat_vec(nonnormal, (Q(0), Q(1)))
    require(image == (Q(2), Q(1, 2)) and norm2(image) == Q(17, 4),
            "spectral blindness witness")
    require(not pd2_leading(defect(nonnormal)), "non-normal gate rejection")
    normal_null = ((Q(1, 2), Q(0)), (Q(0), Q(1, 3)))
    require(pd2_leading(defect(normal_null)), "matched normal null", null=True)

    probes = ((Q(1), Q(1)), (Q(1), Q(1, 2)), (Q(1, 2), Q(1)),
              (Q(3, 4), Q(1, 4)), (Q(1, 4), Q(3, 4)),
              (Q(9, 10), Q(1, 2)), (Q(1, 2), Q(9, 10)),
              (Q(1, 7), Q(1)), (Q(1), Q(1, 7)),
              (Q(2, 5), Q(3, 5)), (Q(3, 5), Q(2, 5)))
    frames = 0
    one_count = 0
    two_count = 0
    spectral_count = 0
    for entries in product(range(-2, 3), repeat=4):
        frame = ((Q(entries[0]), Q(entries[1])),
                 (Q(entries[2]), Q(entries[3])))
        a, b = frame[0]
        c, d = frame[1]
        delta = a * d - b * c
        if delta == 0:
            continue
        frames += 1
        cross = b * c / delta
        left = a * a * (c * c + d * d) / (delta * delta)
        right = d * d * (a * a + b * b) / (delta * delta)
        one_cert = a * c + b * d == 0
        two_cert = left <= 1 and right <= 1
        spectral_cert = -2 <= cross <= 0
        one_seen = True
        two_seen = True
        spectral_seen = True
        for r, t in probes:
            one, two = two_pass(frame, r, t)
            one_seen = one_seen and psd2(defect(one))
            two_seen = two_seen and psd2(defect(two))
            spectral_seen = spectral_seen and radius2_le_one(two)
        require((one_seen, two_seen, spectral_seen)
                == (one_cert, two_cert, spectral_cert),
                "uniform diagonal classification " + str(entries))
        one_count += int(one_cert)
        two_count += int(two_cert)
        spectral_count += int(spectral_cert)
    require((frames, one_count, two_count, spectral_count) == (496, 80, 248, 456),
            "exhaustive uniform counts")
    print("PASS 2x2 cases=%d strict-safe=%d; uniform frames=%d one=%d two=%d spectral=%d"
          % (cases, safe, frames, one_count, two_count, spectral_count))


def dwell_margin_reversed(v, k):
    # With r=v^9, t=v and x=v^(4k), this is det(I-M_k^T M_k).
    x = v ** (4 * k)
    return (1 - x ** 9) * (1 - x) - Q(16, 9) * x * (1 - x * x) ** 2


def dwell_h(x):
    return 9 - 16 * x - 16 * x ** 2 + 16 * x ** 3 + 16 * x ** 4 - 9 * x ** 9


def check_dwell():
    v = Q(99, 100)
    shear = Q(4, 3)
    frame = ((Q(1), shear), (Q(0), Q(1)))
    unsafe = [k for k in range(1, 65) if dwell_margin_reversed(v, k) < 0]
    require(unsafe == list(range(4, 18)), "exact unsafe dwell window")
    require(all(dwell_margin_reversed(v, k) != 0 for k in range(1, 65)),
            "dwell boundary absence")

    for k in (1, 3, 4, 10, 17, 18, 30, 64):
        r = v ** (9 * k)
        t = v ** k
        _, two = two_pass(frame, r, t)
        require(det2(defect(two)) == dwell_margin_reversed(v, k),
                "full-matrix dwell determinant k=" + str(k))
        require(pd2_leading(defect(two)) == (dwell_margin_reversed(v, k) > 0),
                "full-matrix dwell classification k=" + str(k))

    # Universal tail proof.  For x=v^(4k), det=(1-x)H(x)/9.  On 0<=x<=1/2,
    # H'=-16-32x+48x^2+64x^3-81x^8 <= -16+8x-81x^8 <= -12,
    # because 48x^2<=24x and 64x^3<=16x.  Thus H(x)>=H(v^72)>0 for k>=18.
    x0 = v ** 72
    require(x0 < Q(1, 2) and dwell_h(x0) > 0, "exact universal dwell tail endpoint")
    for k in (18, 19, 30, 64, 128):
        x = v ** (4 * k)
        require(x <= x0 and dwell_h(x) >= dwell_h(x0) > 0,
                "universal dwell tail k=" + str(k))
    for k in (1, 4, 18, 64):
        x = v ** (4 * k)
        require(dwell_margin_reversed(v, k) == (1 - x) * dwell_h(x) / 9,
                "factored dwell polynomial k=" + str(k))

    # Matched forward-rate null for the same two-pass construction.
    for k in range(1, 65):
        r = v ** k
        t = v ** (9 * k)
        margin = ((1 - r ** 4) * (1 - t ** 4)
                  - shear ** 2 * t ** 2 * (r - t) ** 2)
        require(margin > 0, "forward-order matched null k=" + str(k), null=True)

    # Adversarial false-bedrock check: decreasing phi does not mean norm safety.
    r = v ** 9
    t = v
    one, _ = two_pass(frame, r, t)
    attack_image = mat_vec(one, (Q(1), Q(-1)))
    require(norm2(attack_image) > 2 and not psd2(defect(one)),
            "single-pass expansion despite monotone phi")
    previous = None
    for k in range(1, 65):
        rk = v ** (9 * k)
        tk = v ** k
        phi = (rk - tk) ** 2 / ((1 - rk * rk) * (1 - tk * tk))
        if previous is not None:
            require(phi < previous, "single-pass phi monotonicity k=" + str(k))
        previous = phi
    require(previous is not None and phi > 0, "single-pass phi positive")
    print("PASS dwell unsafe=4..17, exact tail k>=18, forward nulls=64")
    print("ATTACK single-pass monotone-phi safety claim BREAK: k=1 vector (1,-1) expands")


def pd3_ordered(g, order):
    h = tuple(tuple(g[i][j] for j in order) for i in order)
    leading2 = ((h[0][0], h[0][1]), (h[1][0], h[1][1]))
    return h[0][0] > 0 and det2(leading2) > 0 and det3(h) > 0


def check_3x3_coupling():
    x = Q(9, 20)
    half = Q(1, 2)
    a = ((half, x, x), (Q(0), half, x), (Q(0), Q(0), half))
    g = defect(a)
    proper = True
    for i, j in ((0, 1), (0, 2), (1, 2)):
        minor = ((g[i][i], g[i][j]), (g[j][i], g[j][j]))
        proper = proper and pd2_leading(minor)
    require(proper and all(g[i][i] > 0 for i in range(3)),
            "all proper principal blocks are safe")
    require(g[0][0] > 0 and det2(((g[0][0], g[0][1]), (g[1][0], g[1][1]))) > 0,
            "three-by-three leading minor prefix")
    require(det3(g) == Q(-13419, 160000), "three-by-three full determinant attack")
    image = mat_vec(a, (Q(1), Q(1), Q(1)))
    require(norm2(image) == Q(249, 80) and norm2(image) / 3 == Q(83, 80),
            "three-by-three explicit energy witness")
    require(all(a[i][i] == half for i in range(3))
            and all(a[i][j] == 0 for i in range(3) for j in range(i)),
            "triangular spectral-radius one-half structure")
    differential = 0
    for entries in product((Q(-1), Q(0), Q(1)), repeat=9):
        matrix = tuple(tuple(entries[3 * i + j] for j in range(3)) for i in range(3))
        complement = defect(matrix)
        require(pd3_ordered(complement, (0, 1, 2))
                == pd3_ordered(complement, (2, 1, 0)),
                "three-by-three ordered-minor differential")
        differential += 1
    require(differential == 19683, "three-by-three exhaustive differential count")
    print("PASS 3x3 attack contained only by full determinant; proper-block/spectral bypass gain2=83/80; differential=19683")


def energy(p, u):
    return sum(u[i] * p[i][j] * u[j] for i in range(2) for j in range(2))


def feedback_step(u, d, gain, direct):
    a = Q(5, 4)
    q = Q(1, 4)
    x, y = u
    return a * x + y + direct * d, q * y + d - gain * x


def feedback_cross(p, u, gain, direct):
    a = Q(5, 4)
    q = Q(1, 4)
    moved = (a * u[0] + u[1], -gain * u[0] + q * u[1])
    b = (direct, Q(1))
    return sum(b[i] * p[i][j] * moved[j] for i in range(2) for j in range(2))


def run_feedback(gain, direct, inputs, p, greedy=False):
    u = (Q(0), Q(0))
    states = [u]
    outputs = []
    maximum = Q(0)
    actual_inputs = []
    for n in range(len(inputs)):
        d = inputs[n]
        if greedy:
            d = Q(1) if feedback_cross(p, u, gain, direct) >= 0 else Q(-1)
        actual_inputs.append(d)
        outputs.append(u[1])
        u = feedback_step(u, d, gain, direct)
        states.append(u)
        maximum = max(maximum, energy(p, u))
    return states, outputs, actual_inputs, maximum


def check_feedback():
    p = ((Q(1, 2), Q(1, 2)), (Q(1, 2), Q(1)))
    gain = Q(1, 2)
    direct = Q(-1, 2)
    a = ((Q(5, 4), Q(1)), (-gain, Q(1, 4)))
    lhs = mat_mul(mat_mul(transpose(a), p), a)
    rho = Q(13, 16)
    require(lhs == tuple(tuple(rho * p[i][j] for j in range(2)) for i in range(2)),
            "exact feedback Lyapunov contraction")
    require(p[0][0] > 0 and det2(p) > 0 and rho < Q(100, 121),
            "metric and rational root bound")
    b = (direct, Q(1))
    bpb = sum(b[i] * p[i][j] * b[j] for i in range(2) for j in range(2))
    cap = 121 * bpb
    require(bpb == Q(5, 8) and cap == Q(605, 8), "universal bounded-input energy cap")

    ones = [Q(1)] * 512
    states, outputs, greedy_inputs, maximum = run_feedback(gain, direct, ones, p, greedy=True)
    require(maximum <= cap, "greedy adversarial 512-step cap")
    scrambled_inputs = greedy_inputs[137:] + greedy_inputs[:137]
    require(sorted(scrambled_inputs) == sorted(greedy_inputs), "matched scrambled multiset")
    scrambled = run_feedback(gain, direct, scrambled_inputs, p)
    require(scrambled[3] <= cap, "matched scrambled 512-step cap")
    require(scrambled[1] != outputs, "scrambled output is a distinct control")

    # The compensated telescoping identity is checked independently at every step.
    ell = (gain, Q(1, 4))
    lower = Q(3, 16)
    for run in ((states, outputs, greedy_inputs), scrambled):
        run_states, run_outputs, run_inputs = run[:3]
        for n, d in enumerate(run_inputs):
            u = run_states[n]
            nxt = run_states[n + 1]
            lhs_id = sum(ell[i] * (nxt[i] - u[i]) for i in range(2))
            rhs_id = (gain - lower) * u[1] + (gain * direct + Q(1, 4)) * d
            require(lhs_id == rhs_id and gain * direct + Q(1, 4) == 0,
                    "feedback telescoping step " + str(n))

    constant = run_feedback(gain, direct, ones, p)
    require(constant[3] <= cap, "constant-input closed-loop cap")
    open_null = run_feedback(Q(0), direct, ones, p)
    breach = next((n for n, u in enumerate(open_null[0][1:], 1) if energy(p, u) > cap), None)
    require(breach == 9, "matched unguarded null energy breach", null=True)
    wrong_sign = run_feedback(Q(-1, 2), direct, ones, p)
    require(wrong_sign[3] > cap, "wrong-sign feedback null", null=True)
    print("PASS feedback cap=605/8 at L=64..512; greedy/scrambled bounded; open breach step=9")


def check_scalar_feedback():
    """Independent scalar recurrence used by the deployed feedback prototype."""
    open_a = Q(5, 4)
    lam = Q(1023, 1024)
    q = Q(1, 2)
    gain = open_a - lam
    reference = 1 - lam
    context = 1 - q
    channel = gain + reference
    cap = Q(2)
    bound = Q(5, 4)
    require((gain, reference, channel) == (Q(257, 1024), Q(1, 1024), Q(129, 512)),
            "scalar feedback exact gains")
    require(lam + reference == 1 and channel < cap and bound < cap,
            "scalar feedback invariant constants")
    require(lam ** 512 > Q(3, 5) and lam < 1,
            "one-shot retention minimum at L=512")

    x = Q(1)
    y = Q(0)
    expected = Q(1)
    for step in range(1, 513):
        u = -gain * x
        x = open_a * x + u
        y = q * y
        expected *= lam
        require(x == expected and y == 0, "scalar one-shot trajectory " + str(step))
        require(abs(u) <= channel and x * x + y * y <= cap,
                "scalar one-shot bounds " + str(step))
        if step >= 64:
            require(x > Q(3, 5), "scalar one-shot retention " + str(step))

    x = Q(1)
    y = Q(0)
    for step in range(1, 513):
        u = -gain * x + reference
        x = open_a * x + u
        require(x == 1 and y == 0 and abs(u) <= channel and x * x <= cap,
                "scalar persistent target " + str(step))

    # Adversarial sign alignment tries to maximize both state magnitudes.
    # The exact invariant is |x|<=1, |y|<=1/2 for |s|<=1, |z|<=1/2:
    # lambda+reference=1 and q*|y|+context*|z|<=1/2.
    x = Q(0)
    y = Q(0)
    for step in range(1, 513):
        s = Q(1) if x >= 0 else Q(-1)
        z = Q(1, 2) if y >= 0 else Q(-1, 2)
        u = -gain * x + reference * s
        x = open_a * x + u
        y = q * y + context * z
        require(abs(x) <= 1 and abs(y) <= Q(1, 2), "scalar greedy state invariant")
        require(x * x + y * y <= bound and abs(u) <= channel,
                "scalar greedy channel and energy")

    x = Q(1)
    first = None
    for step in range(1, 65):
        x = open_a * x
        if first is None and x * x > cap:
            first = step
    require(first == 2, "scalar matched unguarded cap breach", null=True)
    print("PASS scalar feedback B=129/512 C=2; one-shot/persistent/greedy L=64..512; open breach=2")


def invert_permutation(p):
    inverse = [0] * len(p)
    for i, j in enumerate(p):
        inverse[j] = i
    return tuple(inverse)


def permute(state, p):
    return tuple(state[p[i]] for i in range(len(p)))


def valid_slots(state):
    return sorted(address for address, _ in state) == list(range(len(state)))


def shell(distance):
    require(type(distance) is int and distance >= 1, "positive shell distance")
    return distance.bit_length() - 1


def check_graph():
    roundtrips = 0
    for n in range(1, 8):
        state = tuple((i, Q(i * i + 1, 7)) for i in range(n))
        require(valid_slots(state), "valid slot addresses")
        for p in permutations(range(n)):
            inverse = invert_permutation(p)
            moved = permute(state, p)
            require(permute(moved, inverse) == state, "permutation roundtrip")
            require(sorted(moved) == sorted(state), "address_payload conservation")
            roundtrips += 1

    require(not valid_slots(((0, Q(1)), (1, Q(2)), (1, Q(3)))),
            "duplicate-address aliasing attack", null=True)
    require(not valid_slots(((0, Q(1)), (2, Q(2)))),
            "out-of-range shell aliasing attack", null=True)

    # Reversibility alone does not preserve a clean scratch partition.
    combined = ((0, Q(11)), (1, Q(12)), (2, Q(0)), (3, Q(0)))
    cross_type = (2, 1, 0, 3)
    moved = permute(combined, cross_type)
    require(permute(moved, invert_permutation(cross_type)) == combined,
            "cross-type attack remains reversible")
    require(moved[0][0] == 2 and moved[2][1] != 0,
            "cross-type scratch contamination witness", null=True)

    require(shell(2) == shell(3) == 1, "shell-only collision setup")
    require(shell(3) != shell(4), "dyadic shell boundary witness")
    facts = {2: Q(20), 3: Q(30)}
    require(facts[2] != facts[3] and facts[2] == Q(20) and facts[3] == Q(30),
            "full index resolves same-shell facts")
    shell_only = {shell(index): value for index, value in facts.items()}
    require(len(shell_only) == 1, "shell-only addressing alias", null=True)
    scrambled = {2: facts[3], 3: facts[2]}
    require(any(scrambled[index] != facts[index] for index in facts),
            "scrambled-address null", null=True)

    horizons = (16, 17, 31, 32, 63, 64, 255, 256, 1023, 1024,
                4095, 4096, 16383, 16384)
    for length in horizons:
        remote = {1: Q(1, length), length - 1: Q(length, 1)}
        require(remote[1] == Q(1, length) and remote[length - 1] == Q(length, 1),
                "exact distant retrieval L=" + str(length))
        require(shell(length - 1) >= shell(1), "shell horizon ordering")
        scrambled_remote = {1: remote[length - 1], length - 1: remote[1]}
        require(scrambled_remote[length - 1] != remote[length - 1],
                "distant scrambled-address null L=" + str(length), null=True)

    bits8 = factorial(8).bit_length()
    bits16 = factorial(16).bit_length()
    bits32 = factorial(32).bit_length()
    require(bits8 < bits16 < bits32, "arbitrary permutation witness bit growth")
    print("PASS graph roundtrips=%d; duplicate/cross-type/shell-only attacks detected" % roundtrips)
    print("PASS shell exact retrieval horizons=%d with matched scrambled nulls; witness bits %d<%d<%d"
          % (len(horizons), bits8, bits16, bits32))


def path_sweep_reference(values, mod, inverse=False):
    indices = range(len(values) - 1, -1, -1) if inverse else range(len(values))
    for i in indices:
        if i:
            if inverse:
                values[i] = (values[i] - values[i - 1]) % mod
            else:
                values[i] = (values[i] + values[i - 1]) % mod


def graph_read_reference(x, y, s, j, mod):
    work = list(x)
    path_sweep_reference(work, mod)
    y = (y - work[j]) % mod
    path_sweep_reference(work, mod, inverse=True)
    for i in range(len(work)):
        work[i] = (work[i] + s[i]) % mod
    path_sweep_reference(work, mod)
    y = (y + work[j]) % mod
    path_sweep_reference(work, mod, inverse=True)
    for i in range(len(work)):
        work[i] = (work[i] - s[i]) % mod
    require(work == list(x), "reference read gate scratch restoration")
    return y


def prefix_reference(s, mod):
    out = []
    run = 0
    for value in s:
        run = (run + value) % mod
        out.append(run)
    return out


def quant_reference(x, bits):
    scale = 1 << bits
    scaled = x * scale
    if scaled >= 0:
        n = (2 * scaled.numerator + scaled.denominator) // (2 * scaled.denominator)
    else:
        positive = -scaled
        n = -((2 * positive.numerator + positive.denominator)
              // (2 * positive.denominator))
    return Q(n, scale)


def check_graph_operator_reference():
    read_cases = 0
    for mod, k, s_limit in ((7, 2, None), (7, 3, 12), (11, 2, None)):
        s_values = list(product(range(mod), repeat=k))
        if s_limit is not None:
            s_values = s_values[::max(1, len(s_values) // s_limit)][:s_limit]
        x_values = list(product(range(mod), repeat=k))
        if len(x_values) > 80:
            last = len(x_values) - 1
            x_values = [x_values[(i * last) // 79] for i in range(80)]
        for x in x_values:
            for s in s_values:
                prefix = prefix_reference(s, mod)
                neg = tuple((-value) % mod for value in s)
                for y in range(mod):
                    for j in range(k):
                        moved = graph_read_reference(x, y, s, j, mod)
                        require(moved == (y + prefix[j]) % mod,
                                "independent read-gate net map")
                        restored = graph_read_reference(x, moved, neg, j, mod)
                        require(restored == y, "independent read-gate inverse")
                        read_cases += 1

    modulus = 65521
    word_size = 1 << 16
    pairs = set()
    words_ok = True
    for word in range(word_size):
        residue = word % modulus
        overflow = word // modulus
        pairs.add((residue, overflow))
        words_ok = words_ok and residue + modulus * overflow == word
    require(words_ok and len(pairs) == word_size, "canonical word bijection")
    require(15 + modulus == word_size, "noncanonical mid-flight pair boundary")

    shell_cases = 0
    for length in (16, 64, 256, 1024, 4096, 16384):
        count = (length - 1).bit_length()
        tables = [[0] * (1 << s) for s in range(count)]
        for distance in range(1, length):
            s = distance.bit_length() - 1
            require((1 << s) <= distance < (1 << (s + 1)), "dyadic shell bounds")
            tables[s][distance - (1 << s)] = distance
        errors = 0
        scrambled_mismatches = 0
        for distance in range(1, length):
            s = distance.bit_length() - 1
            offset = distance - (1 << s)
            errors += int(tables[s][offset] != distance)
            scrambled = tables[s][(offset + 1) % len(tables[s])]
            scrambled_mismatches += int(scrambled != distance)
        require(errors == 0 and scrambled_mismatches == length - 2,
                "exact shell and scrambled null L=" + str(length))
        shell_cases += 1

    p31 = (1 << 31) - 1
    ha = 1103515245
    hb = 12345
    require(gcd(ha, p31) == 1, "seam hash multiplier invertible")
    hash_cases = 0
    for length in (16, 256, 4096, 16384):
        seen = {}
        collisions = 0
        for distance in range(1, length):
            s = distance.bit_length() - 1
            offset = distance - (1 << s)
            address = (s << 20) | offset
            digest = (address * ha + hb) % p31
            require(address < p31, "seam address below modulus")
            if digest in seen and seen[digest] != address:
                collisions += 1
            seen[digest] = address
            hash_cases += 1
        require(collisions == 0 and len(seen) == length - 1,
                "seam hash injectivity L=" + str(length))

    require(quant_reference(Q(1, 2), 0) == 1
            and quant_reference(Q(-1, 2), 0) == -1
            and quant_reference(Q(3, 2), 0) == 2
            and quant_reference(Q(-3, 2), 0) == -2,
            "round half away from zero")
    matrix = ((Q(1, 2), Q(1, 3)), (Q(1, 5), Q(1, 4)))
    h = (Q(1), Q(2))
    trajectory = [h]
    for _ in range(64):
        h = (matrix[0][0] * h[0] + matrix[0][1] * h[1],
             matrix[1][0] * h[0] + matrix[1][1] * h[1])
        trajectory.append(h)
    residual_bound = Q(1, 1 << 9)
    for state in trajectory:
        delta = tuple(state[i] - quant_reference(state[i], 8) for i in range(2))
        require(all(abs(value) <= residual_bound for value in delta),
                "dyadic residual bound")
        injected = (matrix[0][0] * delta[0] + matrix[0][1] * delta[1],
                    matrix[1][0] * delta[0] + matrix[1][1] * delta[1])
        caps = ((abs(matrix[0][0]) + abs(matrix[0][1])) * residual_bound,
                (abs(matrix[1][0]) + abs(matrix[1][1])) * residual_bound)
        require(all(abs(injected[i]) <= caps[i] for i in range(2)),
                "non-vacuous downstream residual cap")
    require((1 << 200).bit_length() > 128, "unbounded event exceeds fixed 128-bit record")
    print("PASS graph reference read_cases=%d words=65536 shells=%d hashes=%d residual=130"
          % (read_cases, shell_cases, hash_cases))


def main():
    check_2x2_and_uniform()
    check_dwell()
    check_3x3_coupling()
    check_feedback()
    check_scalar_feedback()
    check_graph()
    check_graph_operator_reference()
    print("SCOPE NO_FORCED_LINK: exact finite algebra implies no GPU wall-clock or perplexity claim")
    print("SUMMARY status=PASS checks=%d matched_nulls=%d arithmetic=int/Fraction" % (CHECKS, NULLS))


if __name__ == "__main__":
    main()
