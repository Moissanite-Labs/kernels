"""Rebuild every symbolic fixture in process. No network, data files or weights."""

import os
import sys
from collections import deque
from fractions import Fraction
from itertools import product

# Isolated mode drops the script directory. Only load the sibling implementation.
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
layer = __import__("graph_det_layer")
sys.path.pop(0)
Graph, P, EVENT = layer.Graph, layer.P, layer.EVENT

counts = {}


def check(group, actual, expected):
    if actual != expected:
        raise RuntimeError((group, actual, expected))
    counts[group] = counts.get(group, 0) + 1


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def oracle(n, rows, start):
    """Independent integrability test by solving all equations from one anchor."""
    adj = [[] for _ in range(n)]
    for _, u, v, d in rows:
        adj[u].append((v, d))
        adj[v].append((u, -d))
    values, todo, bad = {start: 0}, [start], False
    while todo:
        u = todo.pop()
        for v, d in adj[u]:
            z = (values[u] + d) % P
            if v not in values:
                todo.append(v)
                values[v] = z
            elif values[v] != z:
                bad = True
    return [None if j not in values else "conflict" if bad else values[j]
            for j in range(n)]


def constraints():
    alphabet = ((0, 0, 1), (0, 1, 1), (1, 0, -1), (0, 1, 0),
                (1, 2, 2), (2, 0, -3), (2, 0, -2), (2, 2, 1))
    for stream in product(alphabet, repeat=4):
        g, rows = Graph(3, 1), []
        for stamp, (u, v, d) in enumerate(stream, 1):
            rows.append((stamp, u, v, d))
            check("cycle", g.link(u, v, d), oracle(3, rows, u)[u] == 0)
        for u in range(3):
            check("cycle", [g.diff(u, v) for v in range(3)], oracle(3, rows, u))
        cert = g.certificate()
        check("fold", len(cert) <= 3, True)
        for stride in (2, 3):
            parts = [layer.fold(3, rows[j::stride]) for j in range(stride)]
            check("fold", layer.fold(3, *reversed(parts)), cert)
        check("fold", layer.fold(3, layer.fold(3, *parts[:2]), parts[2]), cert)
        check("fold", Graph.replay(3, 1, g.checkpoint()).certificate(), cert)
    # Balanced unions realize the logarithmic height bound.
    g = Graph(65536, 1)
    for i in range(16):
        for u in range(0, g.n, 2 << i):
            check("deep", g.link(u, u + (1 << i), 1 << i), True)
    for v in range(g.n):
        check("deep", g.diff(0, v), v % P)
    check("deep", g.link(65535, 0, -65534), False)
    check("deep", g.witness(1), (65536, 65535, 0, (-65534) % P))


def actions():
    put = lambda v: (0, v, 0)
    guard = lambda v: (0, v, 1 << 30)
    alphabet = (put(0), put(1), guard(0), guard(1), guard(layer.MAX),
                (0, 0, 3 << 30), (0, 1, (2 << 30) | 7))
    for ops in product(alphabet, repeat=4):
        tape = b"".join(EVENT.pack(i, *op) for i, op in enumerate(ops, 1))
        g = Graph.replay(2, 1, tape)
        row = None
        for i, (_, v, word) in enumerate(ops, 1):
            if word == 0:
                row = (v, i)
            elif word == 1 << 30 and row and v in (row[0], layer.MAX):
                row = None
        check("edit", g.slots[0], row)
        snapshot = g.checkpoint()
        h = Graph.replay(2, 1, snapshot)
        check("edit", (h.clock, h.slots, h.certificate()), (4, g.slots, g.certificate()))
        check("edit", h.checkpoint(), snapshot)
        for op in alphabet:
            packet = EVENT.pack(5, *op)
            check("continue", Graph.replay(2, 1, snapshot + packet).checkpoint(),
                  Graph.replay(2, 1, tape + packet).checkpoint())
    g = Graph(2, 1)
    g.put(0, 0, 1)
    before = g.checkpoint()
    corrupt = ((1, 0, 0, 0), (2, 0, 2, 0), (2, 2, 0, 0), (2, 0, 0, 1),
               (2, 0, 0, (2 << 30) | P), (2, 0, 0, (3 << 30) | 1),
               (2, 0, 2, 1 << 30), (0, 0, 0, 0))
    for event in corrupt:
        check("mutation", (rejects(g.apply, EVENT.pack(*event)), g.checkpoint()),
              (True, before))
    check("mutation", rejects(Graph.replay, 2, 1, before[:-1]), True)
    g.put(0, 0, 0, stamp=layer.MAX)
    check("mutation", rejects(g.drop, 0, 0), True)
    check("mutation", rejects(g.put, -1, 0, 1), True)
    check("mutation", rejects(g.link, 0, 1, True), True)


def channel():
    check("field", all(P % j for j in range(2, 256)), True)
    for d, a, b, bad in product((0, 1, -1, P-2), repeat=4):
        for pos in range(1, 6):
            ys = [d + t*(a+b*t) + bad*(t == pos) for t in range(1, 6)]
            check("decode", layer.decode(ys), d % P)
    # Zero codeword vs (t-1)(t-2), distance three. Two faults can miscorrect.
    check("limit", layer.decode([0, 0, 2, 6, 0]), 2)
    check("limit", rejects(layer.decode, [0, 0, 0, 1, 1]), True)
    check("limit", rejects(layer.decode, [1, 1, 1, 1]), True)
    for seed, lane, defect in product(range(7), range(1, 6), (0, 1)):
        n = 33
        obs = layer.CycleObserver(n)
        exact = Graph(n, 1)
        edges = [(i, (i-1)//2) for i in range(1, n)]
        edges += [(i, (11*i+seed) % n) for i in range(n)]
        for s, (u, v) in enumerate(edges, 1):
            d = v*v - u*u + defect*(s == n+4)
            ys = [d + s*t - (s+2)*t*t + (v-u)*t**4 + (s*s+1)*(t == lane)
                  for t in range(1, 6)]
            check("observer", obs.link(u, v, ys), exact.link(u, v, d))
            check("observer", (obs.state.witness(u) or ())[:3],
                  (exact.witness(u) or ())[:3])
    # Independent lane faults on different edges exceed the cycle guarantee.
    obs = layer.CycleObserver(2)
    obs.link(0, 1, [0, 0, -2, 0, 0])
    check("limit", obs.link(0, 1, [0, 0, 0, 6, 0]), False)


def binding():
    for hops in range(1, 5):
        g, shuffled = Graph(160, 4), Graph(160, 4)
        for rel in range(hops):
            for i in range(32):
                u = rel*32 + i
                v = (rel+1)*32 + (5*i + rel + 1) % 32
                g.put(u, rel, v)
                shuffled.put(u, rel, v if rel else 32 + (v+1) % 32)
        for i in range(32):
            u, path = i, []
            for rel in range(hops):
                stamp = u+1
                u = (rel+1)*32 + (5*u + rel + 1) % 32
                path.append((u, stamp))
            check("bind", g.walk(i, range(hops), trace=True), (u, tuple(path)))
            check("scramble", shuffled.walk(i, range(hops)) == u, False)
    # Same endpoint, different proofs. Alias by one shared mutable intermediate.
    g = Graph(5, 2)
    for u, v in ((0, 1), (4, 1), (1, 3), (2, 3)):
        g.put(u, int(u in (1, 2)), v)
    old = g.walk(0, (0, 1), trace=True)
    g.put(0, 0, 2)
    new = g.walk(0, (0, 1), trace=True)
    check("alias", (old[0] == new[0], old[1] == new[1]), (True, False))
    g.drop(1, 1, 3)
    check("alias", (g.walk(4, (0, 1)), g.walk(0, (0, 1))), (None, 3))
    print("chains hops=1,2,3,4 strict=128/128 scrambled=0/128")


def index_family():
    # Each suffix sees a fresh copy of the same state.
    images = set()
    for x in product((0, 1), repeat=5):
        g = Graph(15, 2)
        for i, bit in enumerate(x):
            g.put(i, 0, 5+i)
            g.put(5+i, 1, 1-bit)
            g.put(5+i, 1, bit)
            g.link(i, 5+i, bit)
            g.link(5+i, 10+i, 0)
        out = []
        for i in range(5):
            h = Graph.replay(15, 2, g.checkpoint())
            bit = int(not h.link(10+i, i, 0))
            check("index", (bit, g.walk(i, (0, 1)), g.walk(5+i, (1,))), (x[i],)*3)
            out.append(bit)
        images.add(tuple(out))
    check("index", len(images), 32)


def quantized(num, den):
    return (512*num + den) // (2*den)


def long_context():
    check("wall", (quantized(16, 8177+15), quantized(16, 8178+15)), (1, 0))
    for n in (4096, 8192, 16384, 32768, 65536):
        observations = []
        for bit in (0, 1):
            g = Graph(32, 1)
            fifo = deque(maxlen=32)
            buckets = [0]*4
            tape = bytearray()
            weighted = total = 0
            for t in range(n):
                key = (0, 4)[t] if t < 2 else 1 + (t % 3)
                value = bit if not t else (1-bit if t == 1 else 0)
                packet = EVENT.pack(t+1, key, value, 0)
                g.apply(packet)
                tape.extend(packet)
                fifo.append((key, value))
                buckets[key % 4] += value
                weight = 16 if key == 0 else 1
                weighted += weight * value
                total += weight
                check("stream", g.walk(key, (0,)), value)
            # Hard attention with exact key mask and latest-position tie rule.
            fixed = [None]*32
            cache = None
            for _, u, v, _ in EVENT.iter_unpack(tape):
                fixed[u] = v
                if u == 0:
                    cache = v
            check("long", (cache, fixed[0], g.walk(0, (0,))), (bit,)*3)
            check("long", (len(tape), len(g.checkpoint())), (16*n, 80))
            check("long", (weighted, total), (1+15*bit, n+15))
            observations.append((quantized(weighted, total), tuple(buckets), tuple(fifo)))
        correct = [1 + int(a != b) for a, b in zip(*observations)]
        check("null", correct, [1+int(n < 8178), 1, 1])
        print("events", n, "graph/fixed/cache 2/2 each, pooled/bucket/fifo hits of 2",
              *correct, "grid", *(row[0] for row in observations))


def coupling():
    def logits(h):
        return (sum(h), sum((i % 7 - 3)*x for i, x in enumerate(h)), h[-1])
    for j in range(32):
        base = tuple((i+j) % 11 - 5 for i in range(1536))
        delta = (1,) + (0,)*1535
        z = layer.couple(base, None, 0)
        check("gate", (z is base, logits(z)), (True, logits(base)))
        y = layer.couple(base, delta, Fraction(1, 2))
        check("gate", tuple(a-b for a, b in zip(logits(y), logits(base))),
              (Fraction(1, 2), Fraction(-3, 2), 0))


if __name__ == "__main__":
    constraints()
    actions()
    channel()
    binding()
    index_family()
    long_context()
    coupling()
    print("checks", " ".join(f"{k}={counts[k]}" for k in sorted(counts)))
    print("PASS", sum(counts.values()))
