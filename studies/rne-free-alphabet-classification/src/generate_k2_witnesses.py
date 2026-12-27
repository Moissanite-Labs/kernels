#!/usr/bin/env python3
"""Writes the raw integer witnesses under data/. Integers only, no clock, no random numbers.

The model has one rounding boundary at zero. An offset x counts units of the last place below a power of two.
Offsets at most zero are exact. Above zero only even offsets exist, and ties go to the multiple of four.
Words are in execution order.

An output must be a free name or a plain file with a single name. All four are checked before the first write, and
each file is written under a new name and then renamed into place.
"""
from __future__ import annotations

import itertools
import json
import os
import stat
import sys
from pathlib import Path

TOP = 20
FULL = 128
DUAL = 14
PAIRS = 32


class GenerateError(Exception):
    pass


def require(cond: bool, text: str) -> None:
    if not cond:
        raise GenerateError(text)


def rem(a: int, m: int) -> int:
    return divmod(a, m)[1]


def settle(y: int) -> int:
    """Round an integer offset to the grid."""
    if y <= 0:
        return y
    return y + (0, -1, 0, 1)[y & 3]


def run(word: tuple, x: int) -> int:
    for t in word:
        x = settle(x + t)
    return x


# ------------------------------------------------------ search for two words with one map


def up_edge(phase: int, witness: tuple, a: int) -> tuple:
    """Put letter a in front of a word. Returns the new unit increments and the new value of F(2) - F(0)."""
    word = (a,) + witness
    row = [run(word, x) for x in range(-a, 1)]
    return tuple(q - p for p, q in zip(row, row[1:])), run(word, 2) - row[-1]


def down_edge(phase: int, witness: tuple, b: int) -> tuple:
    """Put letter -b after a word that sends the seeds 0, 4, 8, ... to phase, phase + 4, ... ."""
    marks = [0] * b
    h = phase
    while h < b:
        marks[h] = 1
        h += 4
    return tuple(marks), settle(h - b)


def find_collision(letters: tuple, up: bool) -> tuple | None:
    """Breadth-first search over pairs of partial records. One side is ahead by a residual string."""
    start = 2 if up else 0
    edge = up_edge if up else down_edge
    reach: dict = {start: ()}
    phases = [start]
    table: dict = {}

    def extend(word: tuple, a: int) -> tuple:
        return (a,) + word if up else word + (-a,)

    for p in phases:
        table[p] = []
        for a in letters:
            text, q = edge(p, reach[p], a)
            table[p].append((text, q, a))
            if q not in reach:
                reach[q] = extend(reach[p], a)
                phases.append(q)
    queue: list = []
    seen: set = set()

    def push(s: tuple, p: int, t: tuple, q: int, w: tuple, v: tuple) -> None:
        n = min(len(s), len(t))
        key = (s[n:], p, t[n:], q)
        if s[:n] == t[:n] and key not in seen:
            seen.add(key)
            queue.append((key, w, v))

    for p in phases:
        for (s, q, a), (t, r, b) in itertools.combinations(table[p], 2):
            push(s, q, t, r, extend(reach[p], a), extend(reach[p], b))
    for (s, p, t, q), w, v in queue:
        if not s and not t and p == q:
            return w, v
        if not s:
            for text, r, a in table[p]:
                push(text, r, t, q, extend(w, a), v)
        else:
            for text, r, a in table[q]:
                push(s, p, text, r, w, extend(v, a))
    return None


def down_all_seeds(letters: tuple, pair: tuple) -> tuple:
    """The search uses seeds 0, 4, 8, ... only. A common odd first letter makes the words agree on every seed."""
    odd = [b for b in letters if b & 1]
    if not odd:
        return pair
    return (-odd[0],) + pair[0], (-odd[0],) + pair[1]


def up_patterns(s: tuple) -> list:
    z, u, e, d = ([a for a in s if a & 3 == r] for r in range(4))
    odd = u + d
    tests = (
        len(z) > 1,
        any(rem(a - b, m) == 0 for m in z for a, b in itertools.combinations(odd + e, 2)),
        any(rem(a - b, 4) for a in odd for b in odd + e) and bool(z),
        any(rem(a - b, 4) == 0 and rem(a - c, 4) for a, b in itertools.combinations(odd, 2) for c in odd + e),
        any(2 * a in s for a in odd),
        any(rem(m - 2 * t, a + b) == 0 for a in u for b in d for m in e for t in (a, b)),
        any(rem(m - n, a + b) == 0 for a in u for b in d for m, n in itertools.combinations(e, 2)),
        bool(d) and (1 in s or 2 in s),
        1 in s and len(e) > 1,
        2 in s and bool(u) and len(e) > 1,
    )
    return [i for i, hit in enumerate(tests, 1) if hit]


def down_patterns(s: tuple) -> list:
    z, u, e, d = ([a for a in s if a & 3 == r] for r in range(4))
    tests = (
        len(z + e) > 1,
        any(rem(a - b, m) == 0 for m in z + e for a, b in itertools.combinations(u + d, 2)),
        3 in s and bool(z) and bool(u),
        3 in s and bool(e),
        1 in s and 2 in s,
        3 in s and len(u) > 1,
        any(rem(a - b, c + 3) == 0 for c in u for a, b in itertools.combinations(d, 2)) and 3 in s,
    )
    return [i for i, hit in enumerate(tests, 1) if hit]


def sweep(up: bool) -> dict:
    """Every nonempty set of magnitudes up to TOP, smallest first. Supersets of a bad set are bad."""
    bad = bytearray(1 << TOP)
    minimal = []
    maximal = []
    free = [0] * (TOP + 1)
    alone: dict = {}
    searches = 0
    for mask in range(1, 1 << TOP):
        rest = mask
        while rest:
            bit = rest & -rest
            if bad[mask ^ bit]:
                bad[mask] = 1
                break
            rest ^= bit
        if bad[mask]:
            continue
        letters = tuple(i + 1 for i in range(TOP) if mask >> i & 1)
        pair = find_collision(letters, up)
        hits = up_patterns(letters) if up else down_patterns(letters)
        searches += 1
        require((pair is not None) == bool(hits), "table and search disagree on " + str(letters))
        if pair is None:
            free[len(letters)] += 1
            continue
        bad[mask] = 1
        w, v = pair if up else down_all_seeds(letters, pair)
        minimal.append({"set": list(letters), "patterns": hits, "left": list(w), "right": list(v)})
        if len(hits) == 1:
            alone.setdefault(hits[0], list(letters))
    for mask in range(1, 1 << TOP):
        if not bad[mask] and all(mask >> i & 1 or bad[mask | 1 << i] for i in range(TOP)):
            maximal.append([i + 1 for i in range(TOP) if mask >> i & 1])
    minimal.sort(key=lambda row: (len(row["set"]), row["set"]))
    return {
        "sets": (1 << TOP) - 1,
        "free": sum(free),
        "not_free": sum(bad),
        "direct_searches": searches,
        "free_by_size": free[1:max(i for i, n in enumerate(free) if n) + 1],
        "minimal_by_size": [sum(1 for row in minimal if len(row["set"]) == n) for n in (2, 3, 4)],
        "needed_rule_examples": [alone[i] for i in sorted(alone)],
        "minimal_obstructions": minimal,
        "maximal_free": sorted(maximal),
    }


# --------------------------------------------------------------- the family {a, 2a}


def six_states(last: int) -> list:
    """Number of distinct maps of length n over {a, 2a}, a odd, from the six-state recursion."""
    rows = []
    f = h = j = k = m = t = 1
    for _ in range(last + 1):
        rows.append((f, h))
        f, h, j, k, m, t = h + f, h + j, k + h, m + j, m + t, m
    return rows


def class_sizes(last: int) -> list:
    """For each length, the sorted pairs (class size, number of classes), counted from raw maps of {1, 2}."""
    seeds = [x for x in range(-2 * last, 1)] + [2]
    level = [tuple(seeds)]
    out = []
    for _ in range(last + 1):
        tally: dict = {}
        for row in level:
            tally[row] = tally.get(row, 0) + 1
        sizes: dict = {}
        for n in tally.values():
            sizes[n] = sizes.get(n, 0) + 1
        out.append([[size, sizes[size]] for size in sorted(sizes)])
        level = [tuple(settle(x + a) for x in row) for row in level for a in (1, 2)]
    return out


# ---------------------------------------------------------------- mixed signs


def mixed_row(a: int, b: int) -> list:
    """Drift, high threshold, repetition count and word length for the letters a and -b."""
    x, y = a, b
    while y:
        x, y = y, rem(x, y)
    r, s = divmod(2 * b, x)[0], divmod(2 * a, x)[0]
    shift = (0, -1, 0, 1)
    drift = r * (a + shift[a & 3]) + s * (shift[-b & 3] - b)
    high = 2 * s * (b + 1) + 4
    count = r * a + high + 1
    length = 4 if a == b else 2 * (r + s) if drift == 0 else (count + 2) * (r + s)
    return [a, b, drift, high, count, length]


# ---------------------------------------------------------------- binary32 words


def nearest(n: int) -> int:
    """Nearest binary32 value to a positive integer, ties to even."""
    drop = max(0, n.bit_length() - 24)
    q, r = divmod(n, 1 << drop)
    half = (1 << drop) >> 1
    if drop and (r > half or (r == half and q & 1)):
        q += 1
    return q << drop


def pattern(n: int) -> int:
    """Bit pattern of a positive integer that binary32 holds exactly."""
    size = n.bit_length()
    body = n >> (size - 24) if size > 24 else n << (24 - size)
    return ((size + 126) << 23) + body - (1 << 23)


def fp32(word: tuple, seed: int) -> str:
    x = seed
    for t in word:
        x = nearest(x + t)
    return pattern(x).to_bytes(4, "big").hex()


def controls() -> list:
    b, c = 1 << 24, 1 << 25
    rows = (
        ("up_3_5_order", (3, 5) * 16, (5, 3) * 16, b - 122),
        ("down_5_7_order", (-5, -7) * 16, (-7, -5) * 16, b + 8),
        ("down_3_5_order", (-3, -5) * 16, (-5, -3) * 16, b + 4),
        ("down_1_5_order", (-1, -5), (-5, -1), b + 4),
        ("phase_trap", (-2, -2, -1, -2, -1), (-1, -2, -1, -2, -2), b + 2),
        ("second_boundary_6_1_1_10_1", (6, 1, 1, 10, 1), (10, 1, 1, 6, 1), c - 4),
        ("second_boundary_6_5_7_5", (6, 5, 7, 5), (18, 5), c - 16),
    )
    out = []
    for name, w, v, seed in rows:
        require(sum(w) == sum(v), name)
        out.append({"name": name, "left": list(w), "right": list(v), "seed": seed, "left_bits": fp32(w, seed),
                    "right_bits": fp32(v, seed), "sum_first_bits": fp32((sum(w),), seed)})
    return out


def row_counts() -> list:
    """Distinct rows of all 1,024 words of length ten, from seeds in steps of four and of two."""
    out = []
    for letters in ((-5, -7), (-3, -5), (-3, -7), (-1, -2), (-2, -4), (1, 2), (3, 5)):
        m = max(abs(t) for t in letters)
        up = letters[0] > 0
        entry: dict = {"letters": list(letters)}
        for step in ((1,) if up else (4, 2)):
            seeds = [x for x in range(-10 * m, 1)] + [2] if up else list(range(0, 10 * m + 15, step))
            rows = {tuple((1 << 24) + x for x in seeds)}
            level = list(rows)
            for _ in range(10):
                level = [tuple(nearest(x + t) for x in row) for row in level for t in letters]
            entry["step_" + str(step)] = len(set(level))
        out.append(entry)
    return out


def check_target(root: Path, name: str) -> None:
    """Refuses links, pipes, devices, folders and files with a second name. Nothing is opened here."""
    folder = root.joinpath("data")
    require(stat.S_ISDIR(os.lstat(folder).st_mode), "data is not a plain folder")
    target = folder.joinpath(name)
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return
    require(stat.S_ISREG(info.st_mode), name + " is not a plain file")
    require(info.st_nlink == 1, name + " is a hard link")
    for path in root.rglob("*"):
        other = os.lstat(path)
        require(path == target or (other.st_dev, other.st_ino) != (info.st_dev, info.st_ino), name + " is shared")


def store(root: Path, name: str, raw: bytes) -> None:
    """Exclusive creation of a new file, then a rename. No existing file is opened."""
    fresh = root.joinpath("data", "." + name + "." + str(os.getpid()) + ".tmp")
    handle = fresh.open("xb")
    try:
        with handle:
            handle.write(raw)
        check_target(root, name)
        os.replace(fresh, root.joinpath("data", name))
    except (OSError, GenerateError):
        os.unlink(fresh)
        raise


def as_bytes(payload: dict) -> bytes:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).replace("},{", "},\n{")
    return (text + "\n").encode("ascii")


def witnesses() -> dict:
    counts = six_states(FULL)
    rows = [mixed_row(a, b) for a in range(1, PAIRS + 1) for b in range(1, PAIRS + 1)]
    return {
        "k2_classification.json": {
            "schema": "k2.classification.v1", "largest_magnitude": TOP, "up": sweep(True), "down": sweep(False)},
        "k2_double_family.json": {
            "schema": "k2.double_family.v1", "last_length": FULL,
            "classes": [str(f) for f, _ in counts], "classes_after_a": [str(h) for _, h in counts],
            "class_sizes": class_sizes(DUAL)},
        "k2_mixed_pairs.json": {
            "schema": "k2.mixed_pairs.v1", "largest_magnitude": PAIRS,
            "columns": ["a", "b", "drift", "high", "repetitions", "length"], "rows": rows},
        "k2_fp32_controls.json": {
            "schema": "k2.fp32_controls.v1", "controls": controls(), "length_ten_rows": row_counts()},
    }


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    try:
        blobs = {name: as_bytes(payload) for name, payload in witnesses().items()}
        for name in blobs:
            check_target(root, name)
        for name, raw in blobs.items():
            store(root, name, raw)
    except GenerateError as exc:
        sys.stdout.write("FAIL " + str(exc) + "\n")
        return 1
    except OSError as exc:
        sys.stdout.write("FAIL " + type(exc).__name__ + "\n")
        return 1
    sys.stdout.write("wrote " + str(len(blobs)) + " witness files\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
