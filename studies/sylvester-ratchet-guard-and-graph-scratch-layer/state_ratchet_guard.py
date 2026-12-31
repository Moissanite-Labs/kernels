#!/usr/bin/env python3
"""Exact rational certificates for non-normal state-space ratchet guards."""

from fractions import Fraction
from hashlib import sha256
from itertools import product

F = Fraction
CHECKS = 0
TRANSCRIPT = []


def require(condition, label):
    global CHECKS
    CHECKS += 1
    TRANSCRIPT.append(label)
    if not condition:
        raise RuntimeError(label)


def record(label, value):
    TRANSCRIPT.append(label + "=" + str(value))


def m2(a, b, c, d):
    return (F(a), F(b), F(c), F(d))


def mul2(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return m2(a * e + b * g, a * f + b * h,
              c * e + d * g, c * f + d * h)


def transpose2(x):
    a, b, c, d = x
    return m2(a, c, b, d)


def inverse2(x):
    a, b, c, d = x
    delta = a * d - b * c
    require(delta != 0, "inverse2:nonzero-determinant")
    return m2(d / delta, -b / delta, -c / delta, a / delta)


def diagonal2(x, y):
    return m2(x, 0, 0, y)


def transport2(u, x, y):
    """Return (U^-1 diag(x,y) U) diag(x,y)."""
    d = diagonal2(x, y)
    return mul2(mul2(mul2(inverse2(u), d), u), d)


def sylvester2(x):
    """The three exact scalars for I - M^T M, M=(a,b;c,d)."""
    a, b, c, d = x
    p = 1 - a * a - c * c
    q = 1 - b * b - d * d
    delta = 1 - (a * a + b * b + c * c + d * d) + (a * d - b * c) ** 2
    return p, q, delta


def strict_contraction2(x):
    p, q, delta = sylvester2(x)
    return p > 0 and q > 0 and delta > 0


def non_expansive2(x):
    p, q, delta = sylvester2(x)
    return p >= 0 and q >= 0 and delta >= 0


def rho_lt_one2(x):
    """Exact real 2x2 Jury test: |det|<1 and |trace|<1+det."""
    a, b, c, d = x
    trace = a + d
    det = a * d - b * c
    return abs(det) < 1 and abs(trace) < 1 + det


def clip_triangular_eigenvalues(x):
    """Clip only diagonal eigenvalues; deliberately leave coupling untouched."""
    a, b, c, d = x
    require(c == 0, "clip:triangular-input")
    def clip(z):
        if abs(z) <= 1:
            return z
        return F(1) if z > 0 else F(-1)
    return m2(clip(a), b, c, clip(d))


def vector_gain2(x, v):
    a, b, c, d = x
    vx, vy = v
    ux = a * vx + b * vy
    uy = c * vx + d * vy
    return (ux * ux + uy * uy) / (vx * vx + vy * vy)


def expansive_witness2(x):
    """Construct an exact rational vector with gain > 1 when det(I-M^TM)<0."""
    a, b, c, d = x
    p, q, delta = sylvester2(x)
    off = a * b + c * d
    require(p > 0 and delta < 0, "expansive-witness:indefinite-branch")
    v = (off / p, F(1))
    qform = p * v[0] * v[0] - 2 * off * v[0] * v[1] + q * v[1] * v[1]
    require(qform == delta / p, "expansive-witness:exact-quadratic-identity")
    require(qform < 0, "expansive-witness:negative-complement")
    gain = vector_gain2(x, v)
    require(gain > 1, "expansive-witness:gain-above-one")
    return v, gain


def transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def matmul(x, y):
    rows = len(x)
    inner = len(y)
    cols = len(y[0])
    out = [[F(0) for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            for j in range(cols):
                out[i][j] += x[i][k] * y[k][j]
    return out


def norm_complement(matrix):
    n = len(matrix)
    mtm = matmul(transpose(matrix), matrix)
    return [[F(1 if i == j else 0) - mtm[i][j] for j in range(n)]
            for i in range(n)]


def strict_pd(matrix):
    """Exact no-pivot LDL^T test; valid for symmetric real matrices."""
    work = [list(row) for row in matrix]
    n = len(work)
    for k in range(n):
        pivot = work[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                work[i][j] -= work[i][k] * work[k][j] / pivot
    return True


def generic_strict_contraction(matrix):
    return strict_pd(norm_complement(matrix))


def block_triangular(beta):
    a = m2(F(1, 2), 0, 0, F(1, 3))
    d = m2(F(1, 4), 0, 0, F(1, 5))
    return [
        [a[0], a[1], beta, F(0)],
        [a[2], a[3], F(0), beta],
        [F(0), F(0), d[0], d[1]],
        [F(0), F(0), d[2], d[3]],
    ]


def dwell_matrix(v, r, t, s, k, forward=False):
    if forward:
        r, t = t, r
    rk = r ** k
    tk = t ** k
    return m2(rk * rk, s * (rk - tk) * tk, 0, tk * tk)


def basis_certificate(u):
    a, b, c, d = u
    delta = a * d - b * c
    if delta == 0:
        return False, None, None, None
    denominator = delta * delta
    first = F(a * a * (c * c + d * d), denominator)
    second = F(d * d * (a * a + b * b), denominator)
    spectral = F(b * c, delta)
    ok = first <= 1 and second <= 1 and F(-2) <= spectral <= 0
    return ok, first, second, spectral


def check_two_by_two_and_blocks():
    values = (F(-1), F(-1, 2), F(0), F(1, 2), F(1))
    for entries in product(values, repeat=4):
        x = m2(*entries)
        matrix = [[x[0], x[1]], [x[2], x[3]]]
        require(strict_contraction2(x) == generic_strict_contraction(matrix),
                "2x2-generic-equivalence:" + str(entries))
        a, b, c, d = x
        p, q, delta = sylvester2(x)
        complement = norm_complement(matrix)
        exact_det = complement[0][0] * complement[1][1] - complement[0][1] * complement[1][0]
        require(delta == exact_det, "2x2-determinant-identity:" + str(entries))
        require(complement[0][0] == p and complement[1][1] == q,
                "2x2-diagonal-identity:" + str(entries))

    nilpotent = m2(0, 2, 0, 0)
    require(rho_lt_one2(nilpotent), "nilpotent:spectral-radius-blind")
    require(not strict_contraction2(nilpotent), "nilpotent:sylvester-rejects")
    require(vector_gain2(nilpotent, (F(0), F(1))) == 4,
            "nilpotent:exact-gain-four")

    for beta, expected in ((F(1, 4), True), (F(2), False)):
        matrix = block_triangular(beta)
        upper = m2(matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1])
        lower = m2(matrix[2][2], matrix[2][3], matrix[3][2], matrix[3][3])
        require(strict_contraction2(upper), "block:upper-safe:" + str(beta))
        require(strict_contraction2(lower), "block:lower-safe:" + str(beta))
        require(generic_strict_contraction(matrix) == expected,
                "block:full-gate:" + str(beta))
    unsafe = block_triangular(F(2))
    gain = sum(row[2] ** 2 for row in unsafe)
    require(gain > 1, "block:coupling-expansive-witness")
    record("block_safe_coupling", F(1, 4))
    record("block_rejected_coupling", F(2))


def check_dwell():
    v = F(99, 100)
    r = v ** 9
    t = v
    s = F(4, 3)
    u = m2(1, s, 0, 1)
    for k in range(1, 32):
        x = dwell_matrix(v, r, t, s, k)
        require(rho_lt_one2(x), "dwell:spectral-radius-below-one:" + str(k))
        safe = strict_contraction2(x)
        if 4 <= k <= 17:
            require(not safe, "dwell:expansive:" + str(k))
            _, gain = expansive_witness2(x)
            require(gain > 1, "dwell:exact-expansive-gain:" + str(k))
            clipped = clip_triangular_eigenvalues(x)
            require(clipped == x, "dwell:clipping-no-op:" + str(k))
            require(not strict_contraction2(clipped),
                    "dwell:clipping-still-unsafe:" + str(k))
        else:
            require(safe, "dwell:safe-finite:" + str(k))
        if k in (1, 4, 18, 31):
            require(x == transport2(u, r ** k, t ** k),
                    "dwell:generic-composition:" + str(k))
        forward = dwell_matrix(v, r, t, s, k, forward=True)
        require(rho_lt_one2(forward), "forward:null-rho:" + str(k))
        require(strict_contraction2(forward), "forward:null-safe:" + str(k))
        if k in (1, 4, 18, 31):
            require(forward == transport2(u, t ** k, r ** k),
                    "forward:generic-composition:" + str(k))

    # Reverse chain, k>=32: put x=v^(2k), so x<=v^64 and
    # M=(x^9, s*(x^5-x); 0, x).  Dropping nonnegative terms gives
    # p>0, q>=1-(25/9)x^2, det>=1-x^18-(25/9)x^2.
    require(1 - v ** 1152 > 0, "dwell:tail-p-positive")
    require(1 - F(25, 9) * v ** 128 > 0, "dwell:tail-q-positive")
    require(1 - v ** 1152 - F(25, 9) * v ** 128 > 0,
            "dwell:tail-determinant-positive")
    require(strict_contraction2(dwell_matrix(v, r, t, s, 32)),
            "dwell:tail-boundary-k32")

    # Forward null, k>=32: M=(x,s*(x^5-x^9);0,x^9), x=v^(2k).
    # Its three complement scalars are bounded below by the exact
    # positive quantities checked here; finite k=1..31 passed above.
    require(1 - v ** 128 > 0, "forward:tail-p-positive")
    require(1 - v ** 1152 - F(16, 9) * v ** 640 > 0,
            "forward:tail-q-positive")
    require(1 - v ** 128 - v ** 1152 - F(16, 9) * v ** 640 > 0,
            "forward:tail-determinant-positive")
    require(strict_contraction2(dwell_matrix(v, r, t, s, 32, forward=True)),
            "forward:tail-boundary-k32")
    record("dwell_v", v)
    record("dwell_r", "v^9")
    record("dwell_t", "v")
    record("dwell_s", s)
    record("dwell_safe_intervals", "1..3,18..infinity")
    record("dwell_expansive_interval", "4..17")


def check_safe_bases():
    witness = m2(2, 1, -1, 1)
    ok, witness_first, witness_second, witness_spectral = basis_certificate(witness)
    require(ok, "basis:nonnormal-witness-accepted")
    require(witness_first == F(8, 9) and witness_second == F(5, 9) and witness_spectral == F(-1, 3),
            "basis:witness-exact-scalars")
    require(mul2(transpose2(witness), witness) != mul2(witness, transpose2(witness)),
            "basis:witness-is-nonnormal")
    endpoint10 = transport2(witness, F(1), F(0))
    endpoint01 = transport2(witness, F(0), F(1))
    require(vector_gain2(endpoint10, (F(1), F(0))) == witness_first,
            "basis:first-endpoint-identity")
    require(vector_gain2(endpoint01, (F(0), F(1))) == witness_second,
            "basis:second-endpoint-identity")

    shear = m2(1, F(4, 3), 0, 1)
    shear_ok, _, shear_second, _ = basis_certificate(shear)
    require(not shear_ok and shear_second == F(25, 9),
            "basis:shear-rejected")
    identity_ok, _, _, _ = basis_certificate(m2(1, 0, 0, 1))
    require(identity_ok, "basis:identity-boundary-accepted")

    grid = (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))
    certified = 0
    for entries in product(range(-2, 3), repeat=4):
        u = m2(*entries)
        if u[0] * u[3] - u[1] * u[2] == 0:
            continue
        ok, first, second, _ = basis_certificate(u)
        endpoint10 = transport2(u, F(1), F(0))
        endpoint01 = transport2(u, F(0), F(1))
        require(vector_gain2(endpoint10, (F(1), F(0))) == first,
                "basis:exhaustive-first-endpoint:" + str(entries))
        require(vector_gain2(endpoint01, (F(0), F(1))) == second,
                "basis:exhaustive-second-endpoint:" + str(entries))
        if ok:
            certified += 1
            for x in grid:
                for y in grid:
                    require(non_expansive2(transport2(u, x, y)),
                            "basis:certified-grid:" + str(entries) + ":" + str(x) + ":" + str(y))
    require(certified > 0, "basis:exhaustive-nonempty")
    record("basis_witness_first", witness_first)
    record("basis_witness_second", witness_second)
    record("basis_witness_spectral", witness_spectral)
    record("basis_certified_small_integer_count", certified)
    record("basis_grid_schedule_count_per_basis", len(grid) ** 2)


def check_feedback():
    open_a = F(5, 4)
    lam = F(1023, 1024)
    q = F(1, 2)
    feedback_gain = open_a - lam
    reference_gain = 1 - lam
    context_gain = 1 - q
    channel_bound = feedback_gain + reference_gain
    energy_cap = F(2)
    energy_bound = F(5, 4)
    closed = diagonal2(lam, q)
    opened = diagonal2(open_a, q)
    require(rho_lt_one2(closed), "feedback:closed-rhobelow-one")
    require(not rho_lt_one2(opened), "feedback:open-rho-above-one")
    require(strict_contraction2(closed), "feedback:closed-sylvester-safe")
    require(not strict_contraction2(opened), "feedback:open-sylvester-rejects")
    require(channel_bound < energy_cap, "feedback:B-less-than-C")
    require(energy_bound < energy_cap, "feedback:energy-bound-below-cap")
    require(feedback_gain == F(257, 1024), "feedback:exact-gain")
    require(reference_gain == F(1, 1024), "feedback:exact-reference-gain")
    require(channel_bound == F(129, 512), "feedback:exact-B")

    # Persistent reference: s=1,z=0 and x0=1 give x=1,y=0 exactly.
    x = F(1)
    y = F(0)
    max_feedback = F(0)
    max_energy = F(0)
    for step in range(1, 513):
        s = F(1)
        z = F(0)
        u = -feedback_gain * x + reference_gain * s
        old_x = x
        x = open_a * x + u
        y = q * y + context_gain * z
        require(x == lam * old_x + reference_gain * s,
                "feedback:persistent-closed-equation:" + str(step))
        energy = x * x + y * y
        max_feedback = max(max_feedback, abs(u))
        max_energy = max(max_energy, energy)
        require(abs(u) <= channel_bound, "feedback:persistent-channel:" + str(step))
        require(energy <= energy_cap, "feedback:persistent-energy:" + str(step))
        if step >= 64:
            require(x == 1 and y == 0,
                    "feedback:persistent-target-retention:" + str(step))
    require(max_feedback <= channel_bound and max_energy <= energy_cap,
            "feedback:persistent-aggregate-bounds")

    # One-shot target: zero subsequent input, x_L=lambda^L>3/5 for 64<=L<=512.
    x = F(1)
    y = F(0)
    expected = F(1)
    for step in range(1, 513):
        u = -feedback_gain * x
        x = open_a * x + u
        y = q * y
        expected *= lam
        require(x == expected and y == 0,
                "feedback:one-shot-exact-trajectory:" + str(step))
        require(abs(u) <= channel_bound, "feedback:one-shot-channel:" + str(step))
        require(x * x + y * y <= energy_cap,
                "feedback:one-shot-energy:" + str(step))
        if step >= 64:
            require(x > F(3, 5), "feedback:one-shot-retention:" + str(step))
    require(expected == lam ** 512, "feedback:one-shot-L512-identity")

    # Matched scrambled input: same magnitudes and initial energy, alternating signs.
    x = F(1)
    y = F(0)
    errors = {}
    for step in range(1, 513):
        s = F(1 if step % 2 == 1 else -1)
        z = s / 2
        u = -feedback_gain * x + reference_gain * s
        x = open_a * x + u
        y = q * y + context_gain * z
        energy = x * x + y * y
        require(abs(x) <= 1 and abs(y) <= F(1, 2),
                "feedback:scrambled-state-invariant:" + str(step))
        require(energy <= energy_bound and energy <= energy_cap,
                "feedback:scrambled-energy:" + str(step))
        require(abs(u) <= channel_bound, "feedback:scrambled-channel:" + str(step))
        if step in (64, 512):
            errors[step] = abs(x - 1)
    require(errors[64] > F(1, 100), "feedback:scrambled-null-L64")
    require(errors[512] >= F(1, 4), "feedback:scrambled-null-L512")

    # Unguarded one-shot null: identical initial state and zero input, no -g*x term.
    x = F(1)
    y = F(0)
    first_violation = None
    for step in range(1, 65):
        x = open_a * x
        y = q * y
        energy = x * x + y * y
        if first_violation is None and energy > energy_cap:
            first_violation = step
    require(first_violation == 2, "feedback:unguarded-first-cap-violation")
    require(x * x + y * y > energy_cap, "feedback:unguarded-L64-cap-violation")

    record("feedback_open_a", open_a)
    record("feedback_closed_lambda", lam)
    record("feedback_q", q)
    record("feedback_g", feedback_gain)
    record("feedback_B", channel_bound)
    record("feedback_C", energy_cap)
    record("feedback_one_shot_lower_bound", F(3, 5))
    record("feedback_scrambled_L64_threshold", F(1, 100))
    record("feedback_scrambled_L512_threshold", F(1, 4))
    record("feedback_unguarded_first_violation", first_violation)
    return channel_bound, energy_cap, first_violation


def main():
    check_two_by_two_and_blocks()
    check_dwell()
    check_safe_bases()
    channel_bound, energy_cap, first_violation = check_feedback()
    digest = sha256("\n".join(TRANSCRIPT).encode("utf-8")).hexdigest()
    lines = [
        "STATE_RATCHET_GUARD_EXACT_V1",
        "checks=" + str(CHECKS),
        "dwell=safe:1..3;expansive:4..17;safe:18..infinity",
        "forward_null=safe:1..infinity",
        "block_triangular_full_gate=PASS",
        "feedback_B=" + str(channel_bound),
        "feedback_C=" + str(energy_cap),
        "one_shot_retention_lower_bound=3/5",
        "unguarded_first_cap_violation=" + str(first_violation),
        "transcript_sha256=" + digest,
        "PASS",
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
