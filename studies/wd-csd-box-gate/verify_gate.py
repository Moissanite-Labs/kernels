"""Compare gate.h against exact arithmetic on small lattices and stored-key fixtures."""
import argparse
import itertools
import math
import random
import struct
import subprocess
from collections import Counter
from fractions import Fraction as F


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def ceil_root(m):
    return math.isqrt(m - 1) + 1 if m else 0


def exact_code(b, radius, scale):
    """Use integer square roots and fractions, including the two outward ceilings."""
    if radius == 0:
        return 255
    n = len(b)
    t = max(1, (math.isqrt(4 * sum(x*x for x in b) // n) + 1) // 2)
    ss = sum(max(t - x, 0)**2 for x in b)
    a = math.ceil(1025 * F(radius) / scale)
    j = min(255, math.ceil(F(a + ceil_root(1025**2 * ss), 64 * t)))
    if j < 255:
        slack = F(64 * j * t, 1025) - F(radius) / scale
        check(slack >= 0 and slack**2 >= ss, "threshold rounded inward")
    return j


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def small_lattice():
    # Every 3D box in [0,3]^3, every nonnegative integer query in [0,3]^3.
    # Explore a ball contained in the box, tied with a face, or outside.
    xyz = list(itertools.product(range(4), repeat=3))
    for b, q, r in itertools.product(xyz, xyz, (F(1, 2), 1, 3)):
        yield "grid", b, r, 1, q


def stored_keys():
    # Integers are exact stored keys. These BF16 means are multiples of 1/4096.
    unit = 4096
    rng = random.Random(520057)
    for case in range(64):
        n = 64 if case % 2 else 128
        rows = 13 if case % 5 == 0 else 32
        keys = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(rows)]
        if case % 4 == 1:
            for row in keys:
                row[:4] = [rng.randint(-80, 80) for _ in range(4)]
        if case % 4 == 2:
            keys[0][:8] = [96] * 8
        q = [rng.randint(-8, 8) for _ in range(n)]
        if case % 4 == 1:
            q[:4] = [0] * 4
        if case % 4 == 3:
            q[1:] = [0] * (n - 1)
        for abi in ("asymmetric", "symmetric"):
            # #56 signed endpoints with BScale=1. #57 symmetric deviations
            # from a BF16-rounded mean with an exactly representable half scale.
            if abi == "asymmetric":
                ends = [(min(col), max(col)) for col in zip(*keys)]
                center = [unit // 2 * (lo + hi) for lo, hi in ends]
                b = [hi - lo for lo, hi in ends]
            else:
                means = [bf16(sum(col) / rows) * unit for col in zip(*keys)]
                check(all(x.is_integer() for x in means), "centroid off grid")
                center = list(map(int, means))
                b = [math.ceil(F(max(abs(unit*x - m) for x in col), unit // 2))
                     for col, m in zip(zip(*keys), center)]
            check(max(b) <= 255, "width overflow")
            residuals = [[unit*x - m for x, m in zip(row, center)] for row in keys]
            radius = ceil_root(max(dot(z, z) for z in residuals))
            width = unit // 2 * dot(b, list(map(abs, q)))
            for z in residuals:
                check(all(abs(x) <= unit // 2 * y for x, y in zip(z, b)), "coordinate enclosure")
                value = dot(z, q)
                check(abs(value) <= width and value**2 <= radius**2 * dot(q, q), "key interval")
            check(radius < 2**24, "radius outside exact binary32 grid")
            yield abi, b, F(radius, unit), F(1, 2), q


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def stress():
    rng = random.Random(560057)
    for k in range(512):
        n = rng.choice([64, 128])
        b = [rng.randrange(256) for _ in range(n)]
        q = [F(2)**rng.randint(-50, 50) * rng.choice([-1, 0, 1]) for _ in b]
        if k % 2:
            q = [rng.choice([-1, 1]) * F(2)**(50 if k % 4 == 1 else -50) for _ in b]
        yield "exponents", b, F(2)**rng.randint(-50, 50), F(2)**rng.randint(-50, 50), q
    # An isotropic group plus one sparse query must keep the shared box.
    for q in ([1] * 128, [1] + [0] * 127):
        yield "mixed", [0] + [2] * 127, 4, 1, q
    yield "tie", [1, 1], 1, 1, [1, 0]
    yield "just-over", [1, 1], F(1025, 1024), 1, [1, 0]
    yield "all-zero", [0, 0], 0, 1, [0, 0]


def verify_probe(binary):
    cases = list(itertools.chain(small_lattice(), stored_keys(), stress()))
    lines = []
    for _, b, r, s, q in cases:
        pairs = " ".join(f"{x} {float(v)}" for x, v in zip(b, q))
        lines.append(f"{len(b)} {float(r)} {float(s)} {pairs}\n")
    result = subprocess.run([binary], input="".join(lines), text=True, check=True, stdout=subprocess.PIPE)
    outputs = result.stdout.splitlines()
    check(len(outputs) == len(cases), "missing probe result")
    hits, counts = Counter(), Counter()
    for (name, b, r, s, q), out in zip(cases, outputs):
        j, available, skip = map(int, out.split())
        check(j == exact_code(b, r, s), f"wrong index code on {name}")
        check(0 <= available <= 254 and skip == int(available >= j), "bad decision")
        if skip:
            box = s * dot(b, list(map(abs, q)))
            check(box**2 >= r**2 * dot(q, q), f"false dominance on {name}")
        hits[name] += skip
        counts[name] += 1
    for k in ("grid", "mixed", "symmetric", "asymmetric", "exponents"):
        check(0 < hits[k] < counts[k], f"vacuous test on {k}")
    check(not any(hits[k] for k in ("tie", "just-over", "all-zero")), "unsafe boundary")
    for name in sorted(counts):
        print(f"{name} certified={hits[name]}/{counts[name]}")


def controls():
    delta, guard = F(1, 2**14), F(1025, 1024)
    check((1 + F(1, 2**23))**131 < 1 + delta, "reduction upper")
    check((1 - F(1, 2**23))**131 > 1 - delta, "reduction lower")
    check(guard * (1 - delta) > (1 + delta)**3, "FP32 budget")
    # A mean-width shortcut without the deficit can miss an orthogonal query.
    b, q = [0]*64 + [1]*64, [1]*64 + [0]*64
    check(sum(b)*sum(q) >= 128 * 8 and dot(b, q) == 0, "mean-width counterexample")
    check(exact_code(b, 1, 1) > 16 * 8, "deficit did not protect sparse query")
    # Truncating the threshold would admit a one-hot query with capacity 16.
    check(16 * F(1025, 1024) < 17 and exact_code([1, 1], F(1025, 1024), 1) == 17,
          "integer crossing")
    # Rounded dequantization can pass while the ideal endpoint is inward.
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    s = f32(1 / 127)
    check(f32(127*s) == 1 and 127*F(s) == 1 - F(1, 2**28), "endpoint rounding")
    # The scale product must precede multiplication by the BF16 normal floor.
    tiny = F(1, 2**126)
    ftz = lambda x: 0 if abs(x) < tiny else x
    check(ftz(tiny / 2) * 4096 == 0 and ftz(tiny * 2048) == F(1, 2**115), "FTZ order")
    # A full-cluster mean and a raw asymmetric midpoint can both overestimate.
    keys = [(12, 0, 0), (0, 12, 0), (0, 0, 12)]
    check(dot([6]*3, [1]*3) > max(map(sum, keys)), "raw midpoint")
    scores = [-8, 40]
    check(sum(scores) / 2 > max(scores[:1]), "masked mean")
    # Ball centered at 2 with radius 2, box centered at 0 with half-width 3.
    # Both contain [0,3]. Width-only selection would choose the looser upper bound.
    check(exact_code([3], 2, 1) <= 16 and 2 + 2 > 0 + 3, "different centers")
    # Swapping a valid threshold between versions can suppress a tighter box.
    old, new = [2] * 16, [0] * 8 + [2] * 8
    sparse = [1] * 8 + [0] * 8
    cap = math.isqrt(256 * sum(sparse)**2 // dot(sparse, sparse))
    check(exact_code(old, 4, 1) <= cap < exact_code(new, 4, 1) and dot(new, sparse) == 0,
          "stale metadata")
    # The first pass can miss a winning lower bound. A pivot with max 12,
    # a cluster at 14 +/- 20 orthogonal to q and a candidate at 11 give
    # different masks at margin 2 if the first anchor is frozen.
    before = max(12, 14 - 20, 11)
    after = max(12, 14 - min(20, 0), 11)
    check(before - 2 <= 11 < after - 2, "stale pivot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", help="compiled test_gate.cpp")
    args = parser.parse_args()
    controls()
    verify_probe(args.probe)
