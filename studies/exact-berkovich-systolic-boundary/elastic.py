# SPDX-License-Identifier: Apache-2.0
"""Elementary-cycle oracle and a clocked FIFO simulator for the four-cell array."""

from collections import deque
from fractions import Fraction
from itertools import groupby, product

LINKS = ((0, 1), (1, 3), (0, 2), (2, 3))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def graph(delays, initial, capacity):
    edges = [(i, i, 1, 1) for i in range(4)]
    for (u, v), m, cap in zip(LINKS, initial, capacity, strict=True):
        require(0 <= m <= cap, "illegal FIFO marking")
        edges.extend(((u, v, m, delays[u]), (v, u, cap - m, 1)))
    return edges


def cycles(edges):
    # Root each elementary cycle at its smallest vertex.
    def walk(path, tokens, delay):
        for u, v, m, d in edges:
            if u != path[-1]:
                continue
            if v == path[0]:
                yield tokens + m, delay + d
            elif v > path[0] and v not in path:
                yield from walk(path + [v], tokens + m, delay + d)
    return [c for i in range(4) for c in walk([i], 0, 0)]


def solve(edges):
    circuits = cycles(edges)
    require(len(circuits) == 10, "missing elementary circuit")
    return (min(Fraction(m, d) for m, d in circuits),
            min(Fraction(d, m) for m, d in circuits if m))


def repair(delays, initial, capacity, limit):
    for budget in range(limit + 1):
        for extra in product(range(budget + 1), repeat=4):
            if sum(extra) != budget:
                continue
            candidate = graph(delays, initial, [c + x for c, x in zip(capacity, extra)])
            if solve(candidate)[0] == 1:
                return extra, candidate
    raise ValueError("capacity budget insufficient")


def trace(edges, period, work):
    # Consume ready tokens in parallel. Delayed data and credits stay in flight.
    ready = [m for _, _, m, _ in edges]
    due = [deque() for _ in edges]
    fired, masks = [[] for _ in range(4)], []
    incoming = [[(u, m, d) for u, v, m, d in edges if v == i] for i in range(4)]
    first, counts = None, [0] * 4
    for tick in range(3 * period):
        mask = 15
        for i, (_, v, _, _) in enumerate(edges):
            if due[i] and due[i][0] == tick:
                due[i].popleft()
                ready[i] += 1
            if not ready[i]:
                mask &= ~(1 << v)
        for i, (u, v, _, d) in enumerate(edges):
            if mask & (1 << v):
                ready[i] -= 1
            if mask & (1 << u):
                due[i].append(tick + d)
        if first is None and mask != 15:
            first = tick
        for v in range(4):
            if mask & (1 << v):
                k = len(fired[v])
                earliest = max(0 if k < m else fired[u][k-m] + d
                               for u, m, d in incoming[v])
                require(earliest == tick, "max-plus firing recurrence")
                fired[v].append(tick)
                counts[v] += tick >= 2 * period
        masks.append(mask)
    require(counts == [work] * 4, "last firing window")
    if first:
        for end in (100, 1000, 4096):
            require(masks[:end] == [15] * end, "prefix stall")
    return first, ",".join(f"{m:x}*{len(list(run))}" for m, run in groupby(masks))


def witness(lag, gap):
    # The clockwise square uses AB, BD, the credit for CD and the credit for AC.
    if lag:
        delays = (2, lag + gap, 1, 1)
        initial = (2, lag, 2, 1)
        capacity = (3, lag + gap + 1, 3, 2)
    else:
        delays, initial, capacity = (1, 2, 2, 1), (0, 0, 2, 3), (2, 3, 2, 3)
    edges = graph(delays, initial, capacity)
    rate, diagnostic = solve(edges)
    period = delays[0] + delays[1] + 2
    work = period - gap
    require(rate == Fraction(work, period), "wrong critical circuit")
    first, before = trace(edges, period, work)
    require(first == lag, "wrong first stall")
    extra, fixed = repair(delays, initial, capacity, gap)
    require(sum(extra) == gap, "nonminimal repair")
    restored, post = solve(fixed)
    _, after = trace(fixed, period, period)
    print(f"elastic first_stall={first} square={work}/{period} rate={rate} "
          f"min_D_M={diagnostic} blocked={4 if not rate else 0} "
          f"delta={sum(extra)} slots={','.join(map(str, extra))} "
          f"restored={restored} post_min_D_M={post}")
    print(f"  before={before}")
    print(f"  after={after}")


def sweep():
    # Exercise both orientations and every initial fill at fixed capacity.
    capacity = (2, 3, 2, 3)
    digest = blocked = 0
    for initial in product(*(range(c+1) for c in capacity)):
        rate, diagnostic = solve(graph((1, 2, 2, 1), initial, capacity))
        blocked += rate == 0
        for r in (rate, diagnostic):
            digest = (digest * 31 + r.numerator * 16 + r.denominator) & 0xffffffff
    require(blocked == 2, "empty square controls")
    print(f"elastic fills=144 deadlocks={blocked} ratios={digest:08x}")


if __name__ == "__main__":
    witness(4096, 1)
    witness(8192, 3)
    witness(0, 5)
    sweep()
