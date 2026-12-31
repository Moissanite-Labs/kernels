"""Merge noisy equation shards without exchanging per-shard gauges.

Each part is stamp sorted. Retain raw probes on selected edges so another
worker can form a different spanning forest when two parts interleave.
"""

from heapq import merge
from itertools import product
import os
from struct import Struct
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
layer = __import__("graph_det_layer")
sys.path.pop(0)
WIRE = Struct("<III5H2x")


def fold_probes(n, *parts):
    observer = layer.CycleObserver(n)
    forest, bad = [], [None] * n
    previous = 0
    for row in merge(*parts):
        stamp, u, v, samples = row
        if type(stamp) is not int or not previous < stamp <= layer.MAX:
            raise ValueError("unordered or repeated stamp")
        if type(samples) is not tuple or any(not 0 <= y < layer.P for y in samples):
            raise ValueError("noncanonical samples")
        previous = stamp
        a = observer.state.find(u)[0]
        b = observer.state.find(v)[0]
        ok = observer.link(u, v, samples)
        if a != b:
            forest.append(row)
            keep = min((edge for edge in (bad[a], bad[b]) if edge), default=None)
            bad[a] = bad[b] = None
            bad[observer.state.find(u)[0]] = keep
        elif not ok and bad[a] is None:
            bad[a] = row
    return tuple(sorted(forest + [e for e in bad if e]))


def probes(row, lane):
    stamp, u, v, d = row
    ys = tuple((d + stamp*t + (u+v)*t*t + (v-u)*t**4
                + (stamp+7)*(t == lane)) % layer.P for t in range(1, 6))
    return stamp, u, v, ys


def verify():
    count = 0
    edges = ((0, 1, 1), (1, 2, 2), (2, 0, -3), (2, 0, -2), (1, 1, 1))
    for tape in product(edges, repeat=4):
        clean = tuple((i, *edge) for i, edge in enumerate(tape, 1))
        lane = count % 5 + 1
        noisy = tuple(probes(row, lane) for row in clean)
        keep = tuple(probes(row, lane) for row in layer.fold(3, clean))
        halves = [fold_probes(3, noisy[i::2]) for i in range(2)]
        if fold_probes(3, *halves) != keep or fold_probes(3, noisy) != keep:
            raise RuntimeError(("merge mismatch", tape))
        count += 1

    def burst():
        for i in range(65536):
            u, v = i % 32, (i+1) % 32
            yield probes((i+1, u, v, v-u + int(i == 32771)), 2)

    summary = fold_probes(32, burst())
    data = b"".join(WIRE.pack(s, u, v, *ys) for s, u, v, ys in summary)
    if [s for s, *_ in summary] != list(range(1, 32)) + [32772] or len(data) != 768:
        raise RuntimeError("long burst")
    print("interleavings", count, "burst", 65536, "wire_B", WIRE.size*65536,
          "retained_B", len(data), "first_bad", summary[-1][0])


if __name__ == "__main__":
    verify()
