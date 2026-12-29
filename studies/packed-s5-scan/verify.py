# SPDX-License-Identifier: Apache-2.0
"""Exact tuple oracle. Supplying a compiled library also runs the device trials."""
import argparse
from array import array
import ctypes as ct
from itertools import permutations
import json
from pathlib import Path
import random

SEEDS = (17, 29, 43)
TIMED = (1024, 2048, 4096, 8192, 16384, 65536)
LENGTHS = (1, 2, 7, 31, 32, 33, 64, 255, 256, 257, 512, 1023, 1024, 1025,
           2047, 2048, 2049, 4096, 8192, 16384, 65535, 65536)
ROWS = 32
CLOSE = 65535
IDENTITY = tuple(range(5))
GROUP = list(permutations(IDENTITY))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compose(f, g):
    return tuple(f[x] for x in g)


def inverse(g):
    return tuple(g.index(x) for x in IDENTITY)


def pack(g):
    return sum(x << (3 * i) for i, x in enumerate(g))


CODES = list(map(pack, GROUP))
RANK = {g: i for i, g in enumerate(GROUP)}
# Transition indices come from tuple indexing, independent of the device bit fields.
NEXT = [[RANK[compose(f, g)] for g in GROUP] for f in GROUP]


def prefixes(word):
    state = IDENTITY
    result = []
    for f in word:
        state = compose(f, state)
        result.append(state)
    return result


def replay(events, maps):
    """Restore the saved pre-open state without ever computing an inverse."""
    state = 0
    stack, out = [], []
    for e in events:
        if e == CLOSE:
            require(stack, "unmatched close")
            state = stack.pop()
        else:
            stack.append(state)
            state = NEXT[RANK[maps[e]]][state]
        out.append(CODES[state])
    require(not stack and state == 0, "unclosed row")
    return out


def ordered_pairs(maps):
    pairs = []
    for a, b in permutations(maps, 2):
        if compose(b, a) == compose(a, b):
            continue
        ia, ib = inverse(a), inverse(b)
        nested = prefixes([a, b, ib, ia])
        crossing = prefixes([a, b, ia, ib])
        require(nested == [a, compose(b, a), a, IDENTITY], "nesting")
        require(crossing[-1] != IDENTITY, "crossing")
        pairs.append([a, b, ia, ib])
    return pairs


def faults(a, b):
    # The first event of each following segment is identity. Losing a carry
    # therefore changes its very first prefix, even if the final state recovers.
    ia, ib = inverse(a), inverse(b)
    nested = [a, b, ib, ia]
    expected = replay([0, 1, CLOSE, CLOSE], [a, b])
    caught = {}

    def check(label, got, reference):
        require(len(got) == len(reference), "invalid fault length")
        wrong = sum(pack(x) != y for x, y in zip(got, reference))
        require(wrong, "undetected " + label)
        caught[label] = wrong

    state = IDENTITY
    reversed_order = []
    for x in nested:
        state = compose(state, x)
        reversed_order.append(state)
    check("reversed_composition", reversed_order, expected)
    check("wrong_identity", prefixes([a] + nested)[1:], expected)
    check("wrong_inverse", prefixes([a, b, ia, ia]), expected)
    for width, label in [(32, "lost_warp_carry"), (256, "lost_tile_carry")]:
        word = [a] + [IDENTITY] * width + [ia]
        check(label, prefixes(word[:width]) + prefixes(word[width:]), list(map(pack, prefixes(word))))
    return caught


def exact():
    require(len(set(CODES)) == 120 and CODES[0] == 18056, "encoding")
    for i, f in enumerate(GROUP):
        require(compose(f, inverse(f)) == IDENTITY, "inverse")
        for j, g in enumerate(GROUP):
            word = CODES[NEXT[i][j]]
            require(all(((word >> (3 * x)) & 7) == f[g[x]] for x in IDENTITY), "image")
    counts = []
    for seed in SEEDS:
        maps = random.Random(seed).sample(GROUP, 8)
        pairs = ordered_pairs(maps)
        counts.append(len(pairs))
        for a, b, ia, ib in pairs:
            require(list(map(pack, prefixes([a, b, ib, ia]))) ==
                    replay([0, 1, CLOSE, CLOSE], [a, b]), "close")
    require(counts == [56, 54, 56], "ordered pair coverage")
    return dict(products=120 * 120, ordered=counts, crossing=sum(counts),
                faults=faults(*pairs[0][:2]), WEIGHTS=0)


def fixture(seed, length, kind, maps):
    rng = random.Random(seed * 100000 + length)
    data, expected = array("H"), array("H")
    for _ in range(ROWS):
        if kind == "packed":
            state = 0
            for i in rng.choices(range(120), k=length):
                data.append(CODES[i])
                state = NEXT[i][state]
                expected.append(CODES[state])
        else:
            depth, row = 0, []
            for remaining in range(length, 0, -1):
                opening = (remaining > length // 2 if kind == "deep" else
                           depth == 0 or (remaining > depth and rng.getrandbits(1)))
                depth += 1 if opening else -1
                row.append(rng.randrange(8) if opening else CLOSE)
            data.extend(row)
            expected.extend(replay(row, maps))
    return data, expected


def device(library):
    evaluate = ct.CDLL(str(library.resolve())).evaluate
    evaluate.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.POINTER(ct.c_longlong)]
    evaluate.restype = ct.c_int

    def run(data, expected, table=None, timed=False):
        require(len(data) == len(expected) and len(data) % ROWS == 0, "shape")
        samples = (ct.c_longlong * 125)() if timed else None
        rc = evaluate(data.buffer_info()[0], expected.buffer_info()[0],
                      table.buffer_info()[0] if table is not None else None,
                      len(data) // ROWS, samples)
        require(rc == 0, "device trial failed")
        if timed:
            return [samples[i:i + 25] for i in range(0, 125, 25)]

    totals = dict(packed=0, deep=0, walk=0)
    order = 0
    for seed in SEEDS:
        maps = random.Random(seed).sample(GROUP, 8)
        table = array("H", map(pack, maps + list(map(inverse, maps))))
        pairs = ordered_pairs(maps)
        for start in range(0, len(pairs), ROWS):
            batch = pairs[start:start + ROWS]
            order += len(batch)
            batch += [[IDENTITY] * 4] * (ROWS - len(batch))
            run(array("H", (pack(x) for word in batch for x in word)),
                array("H", (pack(x) for word in batch for x in prefixes(word))))
        for length in LENGTHS:
            for kind in (totals if length % 2 == 0 else ["packed"]):
                data, expected = fixture(seed, length, kind, maps)
                samples = run(data, expected, None if kind == "packed" else table, length in TIMED)
                totals[kind] += len(data)
                if samples:
                    emit(dict(seed=seed, length=length, kind=kind, ns=samples))
    require(order == 166, "device pair count")
    emit(dict(prefixes=totals, wrong_images=0, ordered=order, crossing=order, WEIGHTS=0))


def emit(record):
    print(json.dumps(record, separators=(",", ":"), sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    result = exact()
    if args.library:
        device(args.library)
    else:
        emit(result)
