"""Exact typed writes and additive constraints on a bounded vertex universe.

Only authorized, canonical operands enter this module. Sequence numbers are
external provenance handles, strictly increasing in each stream. There is
no eviction, hidden history, learned extractor or implicit ID hashing.
"""

from fractions import Fraction
from itertools import combinations
from struct import Struct

P = 65521
MAX = (1 << 32) - 1
EVENT = Struct("<IIII")  # sequence, source, destination, opcode:2 | argument:30
PUT, DROP, LINK, SKIP = range(4)
MASK = (1 << 30) - 1
CONFLICT = "conflict"


def _index(value, size):
    if type(value) is not int or not 0 <= value < size:
        raise ValueError("out of range")
    return value


def _field(x):
    if type(x) is not int:
        raise ValueError("integer required")
    return x % P


def couple(base, delta, gate):
    """Zero is a control-flow bypass. The experimental open arm is rational."""
    if type(gate) not in (int, Fraction):
        raise ValueError("inexact gate")
    if gate == 0:
        return base
    if len(base) != len(delta) or any(type(x) not in (int, Fraction)
                                      for row in (base, delta) for x in row):
        raise ValueError("exact equal-width operands required")
    return tuple(x + gate * y for x, y in zip(base, delta))


def decode(samples):
    """Recover the intercept of a quadratic on lanes 1 to 5 with one fault."""
    ys = tuple(_field(x) for x in samples)
    if len(ys) != 5:
        raise ValueError("five lanes required")
    for i, j, k in combinations(range(1, 6), 3):
        slope = (ys[j-1] - ys[i-1]) * pow(j-i, -1, P) % P
        other = (ys[k-1] - ys[j-1]) * pow(k-j, -1, P) % P
        b = (other - slope) * pow(k-i, -1, P) % P
        a = (slope - (i+j)*b) % P
        d = (ys[i-1] - i*(a+i*b)) % P
        if sum((d + t*(a+t*b)) % P == y for t, y in enumerate(ys, 1)) >= 4:
            return d
    raise ValueError("outside decoding radius")


class Graph:
    """Functional relations and an independent append-only equation sort."""

    def __init__(self, n, r):
        _index(n, MAX + 1)
        _index(r, MASK + 2)
        if not n or not r:
            raise ValueError("empty universe")
        self.n, self.r, self.clock = n, r, 0
        self.slots = [None] * (n * r)
        self.parent = list(range(n))
        self.size = [1] * n
        self.offset = [0] * n
        self.bad = [None] * n
        self.tree = []

    def _slot(self, u, rel):
        return _index(u, self.n) * self.r + _index(rel, self.r)

    def _tick(self, stamp):
        if stamp is None:
            stamp = self.clock + 1
        if type(stamp) is not int or not self.clock < stamp <= MAX:
            raise ValueError("stamp exhausted or unordered")
        self.clock = stamp
        return stamp

    def put(self, u, rel, v, *, stamp=None):
        key = self._slot(u, rel)
        _index(v, self.n)
        self.slots[key] = (v, self._tick(stamp))

    def drop(self, u, rel, expected=None, *, stamp=None):
        key = self._slot(u, rel)
        if expected is not None:
            _index(expected, self.n)
        self._tick(stamp)
        row = self.slots[key]
        if row is None or (expected is not None and row[0] != expected):
            return False
        self.slots[key] = None
        return True

    def walk(self, u, rels, *, trace=False):
        """With trace, also return the successful (destination, stamp) prefix."""
        _index(u, self.n)
        path = []
        for rel in rels:
            row = self.slots[self._slot(u, rel)]
            if row is None:
                u = None
                break
            if trace:
                path.append(row)
            u = row[0]
        return (u, tuple(path)) if trace else u

    def find(self, u):
        """Return root and x[u] minus x[root] on the accepted forest."""
        _index(u, self.n)
        d = 0
        while u != self.parent[u]:
            d = (d + self.offset[u]) % P
            u = self.parent[u]
        return u, d

    def diff(self, u, v):
        a, s = self.find(u)
        b, t = self.find(v)
        if a != b:
            return None
        return CONFLICT if self.bad[a] else (t - s) % P

    def link(self, u, v, d, *, stamp=None):
        a, s = self.find(u)
        b, t = self.find(v)
        d = _field(d)
        edge = (self._tick(stamp), u, v, d)
        shift = (d + s - t) % P
        if a == b:
            if shift and self.bad[a] is None:
                self.bad[a] = edge
        else:
            if self.size[a] < self.size[b]:
                a, b, shift = b, a, (-shift) % P
            self.parent[b], self.offset[b] = a, shift
            self.size[a] += self.size[b]
            self.tree.append(edge)
            if self.bad[b] and (not self.bad[a] or self.bad[b] < self.bad[a]):
                self.bad[a] = self.bad[b]
            self.bad[b] = None
        return self.bad[a] is None

    def witness(self, u):
        """Return the earliest bad chord of the current component, or None."""
        return self.bad[self.find(u)[0]]

    def certificate(self):
        """Canonical sorted constraint records, including original forest edges."""
        return tuple(sorted(self.tree + [e for e in self.bad if e]))

    def apply(self, packet):
        stamp, u, v, word = EVENT.unpack(packet)
        op, arg = word >> 30, word & MASK
        if op == PUT:
            return self.put(u, arg, v, stamp=stamp)
        if op == DROP:
            return self.drop(u, arg, None if v == MAX else v, stamp=stamp)
        if op == LINK:
            return self.link(u, v, _index(arg, P), stamp=stamp)
        if u or v or arg:
            raise ValueError("noncanonical skip")
        self._tick(stamp)
        return None

    def checkpoint(self):
        """Sparse semantic snapshot for future continuation from this prefix."""
        records = [(s, u, v, (LINK << 30) | d) for s, u, v, d in self.certificate()]
        for key, row in enumerate(self.slots):
            if row is not None:
                v, stamp = row
                records.append((stamp, key // self.r, v, key % self.r))
        records.sort()
        if self.clock and (not records or records[-1][0] < self.clock):
            records.append((self.clock, 0, 0, SKIP << 30))
        return b"".join(EVENT.pack(*row) for row in records)

    @classmethod
    def replay(cls, n, r, tape):
        if len(tape) % EVENT.size:
            raise ValueError("partial event")
        graph = cls(n, r)
        for pos in range(0, len(tape), EVENT.size):
            graph.apply(tape[pos:pos + EVENT.size])
        return graph


def fold(n, *parts):
    """Merge disjoint constraint summaries in global stamp order."""
    g = Graph(n, 1)
    for stamp, u, v, d in sorted(e for part in parts for e in part):
        g.link(u, v, d, stamp=stamp)
    return g.certificate()


class CycleObserver:
    """Cancel independent vertex gauges per lane before correcting a cycle.

    The state stores tree-normalized labels. Its differences are not the
    physical open-path differences. Query witness or link for contradictions.
    """

    def __init__(self, n):
        self.lanes = tuple(Graph(n, 1) for _ in range(5))
        self.state = Graph(n, 1)

    def link(self, u, v, samples):
        ys = tuple(_field(y) for y in samples)
        if len(ys) != 5 or self.state.clock == MAX:
            raise ValueError("bad packet or exhausted clock")
        paths = tuple(g.diff(u, v) for g in self.lanes)
        if paths[0] is None:
            for g, y in zip(self.lanes, ys):
                g.link(u, v, y)
            d = 0
        else:
            d = decode(y - z for y, z in zip(ys, paths))
        return self.state.link(u, v, d)


if __name__ == "__main__":
    demo = Graph(3, 2)
    demo.put(0, 0, 1)
    demo.put(1, 1, 2)
    demo.link(0, 1, 3)
    demo.link(1, 2, 4)
    demo.link(2, 0, -6)
    print("endpoint", demo.walk(0, (0, 1)), "bad chord", demo.witness(0))
