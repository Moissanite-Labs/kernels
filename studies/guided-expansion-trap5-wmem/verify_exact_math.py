"""Exact rational witnesses. No imports from training or audit code.

All numbers are rational. Irrationals are handled by polynomial identities
or certified enclosures. See math_notes.md for the statements and proofs.
"""

from fractions import Fraction as Q
from math import factorial, isqrt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rejected(check, expected):
    try:
        check()
    except ValueError as error:
        if str(error) == expected:
            return
        raise
    raise RuntimeError(f"mutant escaped {expected}")


def dot(x, y):
    return sum((u * v for u, v in zip(x, y, strict=True)), Q(0))


def norm2(x):
    return dot(x, x)


def minus(x, y):
    return tuple(u - v for u, v in zip(x, y, strict=True))


def sphere(z):
    """Rational stereographic chart at p=(0,...,0,1)."""
    s = norm2(z)
    q = tuple(2 * v / (1 + s) for v in z) + ((1 - s) / (1 + s),)
    require(norm2(q) == 1, "sphere norm")
    return q


def moments(states, velocities, keep):
    pole = sphere((Q(0),) * (len(states[0]) - 1))
    t = sum(norm2(minus(p, pole)) for p in states[:keep]) / len(states)
    v = sum(norm2(y) for y in velocities[:keep]) / len(states)
    return t, v


def pulse(states, velocities, keep, gate):
    a, b, theta = gate
    t, v = moments(states, velocities, keep)
    return a * t + b * v - theta


def square_in_q(x):
    return (x >= 0 and isqrt(x.numerator) ** 2 == x.numerator
            and isqrt(x.denominator) ** 2 == x.denominator)


def dilution():
    gate = (Q(3, 5), Q(2, 5), Q(1, 10))
    a, b, theta = gate
    for dim in (2, 3):
        pole = sphere((Q(0),) * dim)
        for c, enlarged in ((48, 64), (64, 96), (48, 96), (16, 36)):
            states = tuple(sphere((Q(i + 1, c),) + (Q(0),) * (dim - 1))
                           for i in range(c))
            vel = tuple((Q(0), Q(i + 2, c)) + (Q(0),) * (dim - 1) for i in range(c))
            require(all(dot(p, v) == 0 for p, v in zip(states, vel, strict=True)),
                    "non-tangent input")
            ext = states + (pole,) * (enlarged - c)
            pushed = vel + ((Q(0),) * (dim + 1),) * (enlarged - c)
            require(sum(map(norm2, pushed)) == sum(map(norm2, vel)), "metric")
            ratio = Q(c, enlarged)
            t, v = moments(states, vel, c)
            s, w = moments(ext, pushed, enlarged)
            require((s, w) == (ratio * t, ratio * v), "dilution")
            corrected = (a / ratio, b / ratio, theta)
            old = pulse(states, vel, c, gate)
            require(pulse(ext, pushed, enlarged, corrected) - old == 0, "gate shock")
            rejected(lambda: require(pulse(ext, pushed, enlarged, gate) == old,
                                     "uncorrected dilution"), "uncorrected dilution")
            # True RMS with a positive coefficient encoded by its square.
            b2_prime = b * b / ratio
            require(b2_prime * w == b * b * v, "RMS radical identity")
            require(square_in_q(b2_prime) == (c == 16), "rationality of RMS gain")
            if c == 16:
                require((b * Q(3, 2)) ** 2 * w == b * b * v, "square ratio")


def advance(states, velocities, weights, inputs, mask, gains):
    """Exact test recurrence. Check equality before nonlinear activation."""
    h = pulse(states, velocities, mask, gains)
    gain = Q(1, 2) + h / (2 * (1 + abs(h)))
    features = tuple(q[0] for q in states)
    result = []
    for q, row, drive in zip(states, weights, inputs, strict=True):
        z = (q[0] / 5 + gain * (drive + dot(row, features)), q[1] / 5, q[2] / 5)
        result.append(sphere(z))
    return tuple(result), tuple(minus(q, p) for q, p in zip(result, states, strict=True))


def trajectory(leak=Q(0), pool_live=False, read_leak=Q(0)):
    states = (sphere((Q(1, 3), Q(1, 4), Q(-1, 6))),
              sphere((Q(-2, 7), Q(1, 5), Q(0))))
    zero = (Q(0),) * 4
    vel = (zero, zero)
    extended, extra_vel = states + (sphere(zero[:3]),), vel + (zero,)
    old_w = ((Q(1, 2), Q(1, 3)), (Q(-1, 6), Q(1, 4)))
    new_w = tuple(row + (leak,) for row in old_w) + ((Q(1), Q(-1, 2), Q(1, 4)),)
    gains = (Q(3, 5), Q(2, 5), Q(1, 10))
    corrected = (Q(9, 10), Q(3, 5), Q(1, 10))
    out = (Q(2), Q(-1))
    for k in range(3):
        inputs = (Q(k + 1, 5), Q(2 - k, 7))
        keep = 3 if pool_live else 2
        require(pulse(states, vel, 2, gains) == pulse(extended, extra_vel, keep, corrected),
                "live gate leak")
        states, vel = advance(states, vel, old_w, inputs, 2, gains)
        extended, extra_vel = advance(extended, extra_vel, new_w,
                                      inputs + (Q(1),), keep, corrected)
        require(extended[:2] == states and extra_vel[:2] == vel, "outgoing leak")
        require(extended[-1][0] != 0, "inactive birth")
        old_logits = dot(out, tuple(q[0] for q in states))
        new_logits = dot(out + (read_leak,), tuple(q[0] for q in extended))
        require(old_logits - new_logits == 0, "readout leak")
        target = Q(1, 5)
        require((old_logits - target) ** 2 - (new_logits - target) ** 2 == 0,
                "loss shock")


def wake_up():
    error = (Q(3, 5), Q(-4, 5))
    active = sphere((Q(1, 2), Q(0), Q(0)))[:3]
    passive = sphere((Q(1, 1000), Q(0), Q(0)))[:3]

    def gradient(e, z):
        return tuple(u * v for u in e for v in z)

    g = gradient(error, active)
    p = gradient(error, passive)
    require(norm2(g) == norm2(error) * norm2(active) == Q(16, 25), "outer product")
    require(0 < norm2(p) <= Q(4, 1000 ** 2) and norm2(g) > 100 * norm2(p),
            "wake-up ratio")
    canceled = tuple((x + y) / 2 for x, y in
                     zip(g, gradient(tuple(-v for v in error), active), strict=True))
    require(norm2(canceled) == 0, "batch cancellation")
    # L = (r + w z(u))^2 / 2. Hessian at w=u=0 has mixed entry 2r for z'(0)=2.
    h = ((Q(0), Q(2)), (Q(2), Q(0)))
    require(h[0][0] * h[1][1] - h[0][1] * h[1][0] < 0, "passive saddle")


def rms_floor():
    eps = Q(1, 10 ** 8)
    v2 = Q(3) * eps
    r = Q(1, 4)
    require((r * v2 + r * eps) / r == v2 + eps, "scaled RMS floor")
    # The asymptotic gain must be 2. An offset correction of sqrt(eps)
    # matches v=0 but then matching v²=3eps would require 7eps=9eps.
    require(4 * (r * v2 + eps) != 9 * eps, "fixed RMS floor counterexample")


def atan_bounds(z, pairs):
    """For 0<z<1, sums of 2m and 2m+1 alternating terms enclose atan(z)."""
    lower = sum((-1) ** i * z ** (2 * i + 1) / (2 * i + 1) for i in range(2 * pairs))
    return lower, lower + z ** (4 * pairs + 1) / (4 * pairs + 1)


def horizon():
    # Machin identity via the tangent of 4 atan(1/5) - atan(1/239).
    a, b = Q(1, 5), Q(1, 239)
    t2 = 2 * a / (1 - a ** 2)
    t4 = 2 * t2 / (1 - t2 ** 2)
    require((t4 - b) / (1 + t4 * b) == 1, "Machin identity")
    al, ah = atan_bounds(a, 8)
    bl, bh = atan_bounds(b, 3)
    lo, hi = 16 * al - 4 * bh, 16 * ah - 4 * bl
    require(Q(314159, 100000) < lo < hi < Q(314160, 100000), "pi certificate")
    # Normalize time and rate to one. At half-time, sin(pi/2)=1.
    global_bounds = tuple(Q(1, 4) - 1 / (2 * p) for p in (lo, hi))
    fresh_bounds = (1 / hi, 1 / lo)
    require(0 < global_bounds[0] < global_bounds[1] < Q(1, 10), "tail integral")
    require(Q(7, 2) < fresh_bounds[0] / global_bounds[1]
            < fresh_bounds[1] / global_bounds[0] < Q(351, 100), "exposure ratio")
    # Scalar witness in the notes. Taylor terms lower-bound exp(3).
    require(10 * fresh_bounds[0] > 3 and 10 * global_bounds[1] < 1,
            "continuous exposure")
    require(sum(Q(3 ** i, factorial(i)) for i in range(6)) > 17, "exp lower bound")


def schur(a, d, c, u, v):
    require(a > 0 and a * d > c * c, "nonpositive curvature")
    require(u > 0 and v > 0 and u * a < 2 and v * d < 2
            and (2 - u * a) * (2 - v * d) > u * v * c * c, "unstable step")


def stability():
    rho, lam, stiffness, curvature, jacobian = Q(7, 20), Q(3, 20), Q(1), Q(7, 10), Q(1)
    a = curvature + 2 * lam * jacobian ** 2
    d, c = Q(1), Q(1, 16)
    peak, alpha = Q(1, 2), Q(27, 40)
    u, v = alpha * peak / (1 + rho * stiffness), peak
    schur(a, d, c, u, v)
    rejected(lambda: schur(a, d, Q(1), u, v), "nonpositive curvature")
    rejected(lambda: schur(a, d, c, Q(19999, 10000), v), "unstable step")
    require(u * a <= 1 and v * d <= 1, "monotone steps")
    y_max, threshold = Q(1), Q(1, 16)
    x_max = c * y_max / a
    floor = c * x_max / d
    require(floor < threshold and (y_max - floor) / (threshold - floor) == 17,
            "percolation barrier")
    for fresh in (False, True):
        x, y, product = Q(0), y_max, Q(1)
        # Two rational discrete schedules used only to test the envelope.
        steps = (v,) * 6 if fresh else (Q(1, 8),) * 6
        for step in steps:
            schur(a, d, c, u, step)
            x, y = (1 - u * a) * x - u * c * y, (1 - step * d) * y - step * c * x
            product *= 1 - step * d
            require(abs(jacobian * x) <= jacobian * x_max, "equilibrium residual")
            require(product <= y <= floor + (y_max - floor) * product,
                    "spectral envelope")
        require((y <= threshold) == fresh, "percolation test")
    beta, residual, k = Q(2, 3), Q(1, 6), 4
    s = [Q(0)]
    for _ in range(2 * k):
        s.append(beta * s[-1] + residual)
    require(s[-1] - s[k] == beta ** k * (1 - beta ** k) * residual / (1 - beta),
            "doubled-iteration bound")


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def mm(a, b):
    columns = transpose(b)
    return tuple(tuple(dot(row, column) for column in columns) for row in a)


def polar_factor():
    # A high-norm outlier stresses a signed projection onto a would-be pole.
    u = ((Q(1), Q(0)), (Q(-10**6), Q(1, 3)), (Q(0), Q(0)))
    for d in (3, 4):
        p = (Q(0),) * (d - 1) + (Q(1),)
        v = tuple(tuple(Q(i - k, 7) for i in range(2*d)) for k in range(2))
        old = mm(u, v)
        uu = tuple(row + (Q(1),) for row in u)
        vv = tuple(row + (Q(0),)*len(p) for row in v) + ((Q(0),)*(2*d) + p,)
        extended = mm(uu, vv)
        require(extended == tuple(row + p for row in old), "constant polar column")
        unprotected = tuple(row + (row[0],) for row in u)
        rejected(lambda: require(mm(unprotected, vv) == extended, "nonconstant pole"),
                 "nonconstant pole")


def scale(factor, matrix):
    return tuple(tuple(factor * value for value in row) for row in matrix)


def eye(size):
    return tuple(tuple(Q(i == j) for j in range(size)) for i in range(size))


def trace(matrix):
    return sum((row[i] for i, row in enumerate(matrix)), Q(0))


def shifted(matrix, offset):
    return tuple(tuple(x + offset * (i == j) for j, x in enumerate(row))
                 for i, row in enumerate(matrix))


def solve(matrix, rhs):
    """Exact pivoted elimination, with a separate residual test."""
    n = len(matrix)
    rows = [list(a + b) for a, b in zip(matrix, rhs, strict=True)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        require(pivot is not None, "singular system")
        rows[i], rows[pivot] = rows[pivot], rows[i]
        denom = rows[i][i]
        rows[i] = [v / denom for v in rows[i]]
        for j in range(n):
            if j != i:
                c = rows[j][i]
                rows[j] = [x - c * y for x, y in zip(rows[j], rows[i], strict=True)]
    answer = tuple(tuple(row[n:]) for row in rows)
    require(mm(matrix, answer) == rhs, "linear solve residual")
    return answer


def smoother(gram, lam):
    require(lam > 0, "positive regularization required")
    return solve(shifted(gram, lam), gram)


def salience():
    x = ((Q(1), Q(2)), (Q(0), Q(1)), (Q(2), Q(-1)))
    n = len(x)
    xx = tuple(row + row for row in x)
    g = scale(Q(1, n), mm(x, transpose(x)))
    gg = scale(Q(1, n), mm(xx, transpose(xx)))
    cov = scale(Q(1, n), mm(transpose(x), x))
    lam = Q(1, 25)
    s = smoother(g, lam)
    require(gg == scale(2, g) and smoother(gg, 2 * lam) == s, "doubled Gram")
    require(trace(s) == trace(smoother(cov, lam)), "dual/primal trace")
    require(trace(smoother(gg, lam)) > trace(s), "fixed penalty response")
    # Added directions need not be copies of previous directions.
    g0 = ((Q(1), Q(0)), (Q(0), Q(0)))
    g1 = eye(2)
    require(trace(smoother(g0, Q(1))) == Q(1, 2)
            and trace(smoother(g1, Q(2))) == Q(2, 3), "rank counterexample")
    rejected(lambda: require(trace(smoother(g0, Q(1))) == trace(smoother(g1, Q(2))),
                             "universal width law"), "universal width law")
    # A whitened rank-r kernel is a projector. Check a non-coordinate projector.
    projection = mm(x, solve(mm(transpose(x), x), transpose(x)))
    require(mm(projection, projection) == projection and trace(projection) == 2,
            "whitening projector")
    for proj in (projection, eye(3)):
        target = Q(3, 2)
        require(trace(smoother(proj, trace(proj) / target - 1)) == target,
                "exact projected df")
    # 64 orthogonal unit rows yield K=I/64 and df=16 at lambda=3/64.
    require(64 * Q(1, 64) / (Q(1, 64) + Q(3, 64)) == 16, "df16")
    # K=diag(1,2). The root for df=1 is irrational. Certify its bracket.
    gram = ((Q(1), Q(0)), (Q(0), Q(2)))
    lo, hi = Q(1), Q(2)
    for _ in range(80):
        mid = (lo + hi) / 2
        if trace(smoother(gram, mid)) > 1:
            lo = mid
        else:
            hi = mid
    require(lo * lo < 2 < hi * hi and hi - lo == Q(1, 2 ** 80),
            "irrational ridge root")
    require(trace(smoother(gram, lo)) > 1 > trace(smoother(gram, hi)),
            "effective df bracket")


def main():
    polar_factor()
    dilution()
    rms_floor()
    trajectory()
    rejected(lambda: trajectory(leak=Q(1, 100)), "outgoing leak")
    rejected(lambda: trajectory(pool_live=True), "live gate leak")
    rejected(lambda: trajectory(read_leak=Q(1, 100)), "readout leak")
    wake_up()
    print("PASS  polar embedding, pulse compensation, one-way trajectory and wake-up")
    horizon()
    stability()
    print("PASS  cosine integral bounds, local stability and conditional percolation")
    salience()
    print("PASS  ridge trace identities, whitening and certified root bracket")
    print("PASS  independent rational checks and adversarial cases")


if __name__ == "__main__":
    main()
