"""Independent finite-horizon and cycle checks. Integer costs in quarters."""
from fractions import Fraction as Q
from itertools import product
import json


def require(ok):
    if not ok:
        raise ValueError("certificate failed")


def audit(limit, wait):
    # Nonnegative states count deficit. -1 probes, -(j+1) waits j more steps.
    period = wait + 1
    states = range(-period, limit)
    cap = 1 + Q(1, 4 * period)

    def actions(s):
        width = 3 if s >= 0 else int(s == -1)
        for accepted in range(width + 1):
            tokens = 1 + accepted
            ticks = 4 + width
            if s < -1:
                target = s + 1
            elif s == -1:
                target = limit - 1 if accepted else -period
            else:
                pending = max(0, s + ticks - 4 * tokens)
                target = pending if pending < limit else -period
            # Exact excess over cap, scaled by 4 * period.
            yield target, period * ticks - (4 * period + 1) * tokens

    def potential(s):
        if s >= 0:
            return period * s
        return period * (limit + 2) - 1 - (period + s)

    edges = {s: list(actions(s)) for s in states}
    for s in states:
        for t, weight in edges[s]:
            require(t in states and weight <= potential(t) - potential(s))
    require(edges[-1] == [(-period, wait), (limit - 1, -3 * period - 2)])
    require(all(edges[s] == [(s + 1, -1)] for s in range(-period, -1)))
    require(edges[limit - 1][0][0] == -period and edges[0][-1][0] == 0)
    require(all((edges[s][0][0] == -period) == (s >= limit - 3)
                for s in range(limit)))
    # Backward recursion maximizes over every legal suffix for every start.
    # The empty suffix has no ratio and exactly zero excess.
    best = dict.fromkeys(states, 0)
    counts = dict.fromkeys(states, 0)
    peak = 0
    for horizon in range(1, 201):
        best = {s: max(w + best[t] for t, w in edges[s]) for s in states}
        for s in states:
            counts[s] += int(best[s] > 0)
            require(best[s] <= potential(-period) - potential(s))
        peak = max(peak, best[0])
        if horizon == 1:
            require(best[0] == 3 * period - 1 and best[-1] == wait)
        if horizon % period == 0:
            require(best[-period] == 0)
    require(counts[-period] == 0 and counts[0] == 200)
    return dict(D=limit, R=wait, cycle_cap=str(cap), horizons=200,
                starts=len(states), violating_lengths_spec0=counts[0],
                violating_lengths_cool_start=counts[-period],
                violating_lengths_probe=counts[-1],
                max_excess_plain_steps_from_spec0=str(Q(peak, 4 * period)),
                max_excess_bound=str(Q(potential(-period), 4 * period)),
                excess_at_200_spec0=str(Q(best[0], 4 * period)))


def admit(h, g, d, margin):
    # h stores the two diagonal entries and one shared off-diagonal.
    a, b, c = map(Q, h)
    x, y = map(Q, g)
    u, v = map(Q, d)
    m = Q(margin)
    det = a * c - b * b
    if a <= 0 or det <= 0 or m <= 0:
        return False
    dual = c*x*x - 2*b*x*y + a*y*y
    energy = a*u*u + 2*b*u*v + c*v*v
    return dual * energy < det*m*m


def margins():
    hits = tight = 0
    for h in [(2, 1, 2), (1, -2, 5), (1, 1, 1 + Q(1, 2**60)), (1, 0, 1)]:
        a, b, c = h
        for x, y in [(1, 3), (-2, 1), (0, 1), (1, -1)]:
            u, v = c*x - b*y, a*y - b*x
            for sign in (-1, 1):
                for offset in (-1, 0, 1):
                    k = sign * (2 + Q(offset, 2**60)) / (u*x + v*y)
                    d = (k*u, k*v)
                    require(admit(h, (x, y), d, 2) == (offset < 0))
                    require(abs(x*d[0] + y*d[1]) == 2 + Q(offset, 2**60))
                    tight += int(offset == 0)
            for i, j in product(range(-12, 13), repeat=2):
                d = Q(i, 10), Q(j, 10)
                if admit(h, (x, y), d, 2):
                    require(abs(x*d[0] + y*d[1]) < 2)
                    hits += 1
    # A pseudoinverse loses the entire perturbation on the null axis.
    for h in [(1, 0, 0), (1, 2, 1), (-1, 0, -1)]:
        require(not admit(h, (0, 1), (0, -3), 2))
    require(not admit((1, 0, 1), (0, 0), (0, 0), 0))
    # Separate binary64 stress test. The certificate above stays rational.
    x, u, m = 1e-170, -1e150, 1e-21
    require((x*x)*(u*u) < m*m and x*u < -m)
    require(not admit((1, 0, 1), (x, 0), (u, 0), m))
    require(float(1 + Q(1, 2**60)) == 1)
    return dict(grid=10000, admitted=hits, unsafe_admissions=0,
                equalities_rejected=tight, binary64_false_admission_reproduced=True)


if __name__ == "__main__":
    print(json.dumps(dict(
        spec_first_rejection="7/4", probe_first_rejection="5/4",
        cases=[audit(d, r) for d, r in product((1, 2, 4, 9, 12, 15, 18), (8, 16))],
        margin=margins()), indent=2, sort_keys=True))
