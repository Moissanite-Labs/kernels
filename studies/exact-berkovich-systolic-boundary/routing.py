# SPDX-License-Identifier: Apache-2.0
"""Finite routing census. All scores include the mass of ties at the cutoff."""
from fractions import Fraction as Q
from itertools import accumulate, combinations
from math import comb

IDS = range(32)
DEPTHS = range(1, 9)
PERMS = 10_000
MASK = (1 << 64) - 1


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ball_tree():
    """Paths from exact leaves to the root through their nested residue balls."""
    paths = []
    for x in IDS:
        centre = int(f"{x:05b}"[::-1], 2)
        chain = [(centre, Q(0))]
        for depth in reversed(range(5)):
            chain.append((centre % (1 << depth), Q(1, 1 << depth)))
        paths.append(chain)
    # Explicit weighted-tree walks, checked against the valuation of x' - y'.
    distances = {}
    for i, j in combinations(IDS, 2):
        a, b = paths[i], paths[j]
        meet = next(v for v in a if v in b)
        length = sum(v[1] - u[1] for path in (a, b)
                     for u, v in zip(path, path[1:]) if v[1] <= meet[1])
        delta = abs(a[0][0] - b[0][0])
        check(length == 2 * Q(1, delta & -delta), "tree join")
        distances[i, j] = length * length
    return distances


def circle():
    octant = [(1100, 105), (1073, 264), (975, 520), (855, 700)]
    points = octant + [(y, x) for x, y in reversed(octant)]
    for _ in range(3):
        points.extend([(-y, x) for x, y in points[-8:]])
    points = [(Q(x, 1105), Q(y, 1105)) for x, y in points]
    check(len(set(points)) == len(IDS), "duplicates")
    for i, (x, y) in enumerate(points):
        check(x*x + y*y == 1 and points[(i+16) % 32] == (-x, -y), "unit/antipode")
    check(sum(x*y for x, y in points) == 0 and
          sum(x*x for x, y in points) == 16, "second moment")
    return points


def hop(x, y):
    return min(abs(x-y), 32-abs(x-y))


def top_four(row):
    cut = sorted(row)[3]
    share = Q(4 - sum(d < cut for d in row), row.count(cut))
    return [share if d == cut else Q(int(d < cut)) for d in row]


def geometry():
    tree, points = ball_tree(), circle()
    stretch = [[] for _ in range(4)]
    hits = []
    for x in IDS:
        row = [tree.get((min(x, y), max(x, y)), Q(0)) for y in IDS]
        t = top_four(row)
        s = [Q(0)] * 32
        for phase in range(8):
            a, b = points[(x + phase) % 32]
            chord = [(a-c)*(a-c) + (b-d)*(b-d)
                     for c, d in points[phase:] + points[:phase]]
            s = [u + v for u, v in zip(s, top_four(chord))]
            for y in range(x + 1, 32):
                for j, ref in enumerate((x ^ y, hop(x, y))):
                    for k, d in enumerate((row[y], chord[y])):
                        stretch[2*j+k].append(Q(d, ref*ref))
        # At every query the orbit average buys exactly four candidates.
        check(sum(t) == 4 and sum(s) == 32, "budget")
        check(all(t[y] == (x//4 == y//4) and
                  s[y] == (8 if hop(x, y) < 2 else 4 if hop(x, y) == 2 else 0)
                  for y in IDS), "top four")
        hits.append([(int(8*u), int(v)) for u, v in zip(t, s)])
    distortion = [Q(max(a), min(a)) for a in stretch]
    check(distortion[0] < distortion[1] and distortion[3] < distortion[2], "distortion")
    print("distortion^2 A.tree A.circle B.tree B.circle", *distortion)
    return hits


def channels():
    # Same multiplicities, diagonal, and column sums. No distances or rankings.
    a = [0, 0] + [1]*4 + [2]*4 + [3]*2 + [4]*2 + [8, 16]
    # A uniform sub-bin phase rounds a continuous shift up with probability
    # equal to its fractional part. Integrate each interval by its midpoint.
    b = []
    for sign in (-1, 1):
        for j, mass, frac in [(0, Q(1, 2), Q(3, 4)),
                              (1, Q(1, 4), Q(1, 2)),
                              (2, Q(1, 4), Q(1, 2))]:
            for step, p in [(j, 1-frac), (j+1, frac)]:
                tickets = 8 * mass * p
                check(tickets.denominator == 1, "nonintegral shift mass")
                b.extend([sign*step] * int(tickets))
    regimes = [[[x ^ m for m in a] for x in IDS],
               [[(x + j) % 32 for j in b] for x in IDS]]
    for rows in regimes:
        check(all(row.count(x) == 2 and
                  sorted(row.count(y) for y in set(row)) == [1, 1, 2, 2, 2, 4, 4]
                  for x, row in enumerate(rows)), "ticket histogram")
        check(all(sum(row.count(y) for row in rows) == 16 for y in IDS), "marginal")
    return regimes


def gaps(a, b):
    # A: tree minus circle. B: circle minus tree. Mixture: gate minus each solo.
    values = [a, b]
    for h in DEPTHS:
        n, miss = 4**h, 3**h
        values.extend((n*b - miss*a, (n-miss)*a))
    return values


def census(hits, regimes):
    totals, blocks = [], []
    for rows in regimes:
        per_id = []
        for x, row in enumerate(rows):
            t, s = map(sum, zip(*(hits[x][y] for y in row)))
            per_id.append((t, s))
        totals.append(tuple(Q(sum(column), 4096) for column in zip(*per_id)))
        blocks.append([t - s for t, s in per_id])
    (at, ac), (bt, bc) = totals
    check(at > ac and bc > bt, "solo regime sign")
    print("top4 A.tree A.circle B.tree B.circle", at, ac, bt, bc)
    print("solo gaps", at-ac, bc-bt)
    # Integrate independent context probes exactly, including the stale control.
    quiet = [Q(sum(hop(x, y) < 4 for x in IDS for y in rows[x]), 512) for rows in regimes]
    check(quiet == [Q(3, 4), Q(1)], "gate law")
    for h in DEPTHS:
        a, b = (q**h for q in quiet)
        gate = Q(at + a*(ac-at) + bt + b*(bc-bt), 2)
        stale = Q(at + b*(ac-at) + bt + a*(bc-bt), 2)
        print("history", h, "gate", gate, "vs_tree", gate-Q(at+bt, 2),
              "vs_circle", gate-Q(ac+bc, 2), "stale", stale)
    return blocks[0], [-v for v in blocks[1]]


def words():
    state = 0x243f6a8885a308d3
    while True:
        state = (state + 0x9e3779b97f4a7c15) & MASK
        z = ((state ^ (state >> 30)) * 0xbf58476d1ce4e5b9) & MASK
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
        yield z ^ (z >> 31)


def permute(rng):
    order = list(IDS)
    for size in range(32, 1, -1):
        z = next(rng)
        while z < (1 << 64) % size:
            z = next(rng)
        j = z % size
        order[size-1], order[j] = order[j], order[size-1]
    return order


def holm(counts):
    raw = [Q(c + 1, PERMS + 1) for c in counts]
    order = sorted(range(len(raw)), key=raw.__getitem__)
    scaled = [min(1, raw[i]*(len(raw)-rank)) for rank, i in enumerate(order)]
    adjusted = dict(zip(order, accumulate(scaled, max)))
    return [adjusted[i] for i in range(len(raw))]


def exact_paired(a, b):
    # Collapse all 2^32 assignments into two independent binomial counts.
    check(sorted(zip(a, b)) == [(16, 0)]*16 + [(32, 24)]*16, "source blocks")
    target = list(map(abs, gaps(sum(a), sum(b))))
    tails = [0] * len(target)
    for i in range(17):
        for j in range(17):
            outer, inner = 2*i-16, 2*j-16
            stats = gaps(32*outer + 16*inner, 24*outer)
            for k, v in enumerate(stats):
                if abs(v) >= target[k]:
                    tails[k] += comb(16, i) * comb(16, j)
    print("paired exact raw", *(Q(c, 1 << 32) for c in tails))


def calibrate(hits, regimes, a, b):
    exact_paired(a, b)
    rng = words()
    target = list(map(abs, gaps(sum(a), sum(b)))) * 2
    counts = [0] * len(target)
    fingerprint = 0
    delta = [[t-s for t, s in row] for row in hits]
    edges = [(x, y, row.count(y)) for row_group in regimes
             for x, row in enumerate(row_group) for y in sorted(set(row))]
    for _ in range(PERMS):
        bits = next(rng)
        signs = [1 - 2*((bits >> x) & 1) for x in IDS]
        signed = [sum(u*v for u, v in zip(signs, column)) for column in (a, b)]
        ids = permute(rng)
        relabel = [delta[ids[x]][ids[y]] * weight for x, y, weight in edges]
        half = len(relabel)//2
        shuffled = [sum(relabel[:half]), -sum(relabel[half:])]
        for z in signed + shuffled:
            fingerprint = (fingerprint*65599 + z) & MASK
        for j, v in enumerate(gaps(*signed) + gaps(*shuffled)):
            counts[j] += abs(v) >= target[j]
    check(holm([0, 0, 1, PERMS]) == [Q(4, 10001)]*3 + [1], "Holm step-down")
    print("permutations", PERMS, "trace", fingerprint)
    print("exceedances", *counts)
    print("Holm", *holm(counts))


if __name__ == "__main__":
    matrix, samples = geometry(), channels()
    calibrate(matrix, samples, *census(matrix, samples))
