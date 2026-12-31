"""Standalone exact oracle. No project imports or external input fixtures.

This is a high-space test bench. Shadows, backward path counts, fan-out
lists, exhaustive search and integer test vectors do not fit the candidate
packed schedule. All randomized fixtures use only integer draws.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import ceil, isqrt
from random import Random

MOD = 65521
LIMIT = 1 << 16


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


def layout(n):
    length = n.bit_length()
    root = isqrt(length * n)
    width = root + (root * root < length * n)
    return length, width, ceil(F(n, width))


def counts_by_width(widths):
    """Count distinct label vectors, merging possible ending bits per vector."""
    zero, one, either = 1, 0, 0
    for w in widths:
        require(2 <= w < MOD, "tile count can wrap or width is below two")
        single = zero + one
        zero, one, either = one, single + either, (w - 1) * single + w * either
    return zero + one + either


def cache(text):
    """Materialize every prefix answer before taking a subsample."""
    total = [0]
    for end in range(1, len(text) + 1):
        total.append((total[-1] + text.endswith("11", 0, end)) % MOD)
    return total


def labels_at(text, width):
    """Align adjacent pairs all at once, then count set bits per tile."""
    bits = int(text, 2)
    edges = format(bits & (bits >> 1), "0%db" % len(text))
    return [edges[i:i + width].count("1") % MOD for i in range(0, len(text), width)]


def bits_of_parity(labels):
    return [bin(x).count("1") % 2 for x in labels]


def packed_snapshot(n, explicit):
    """Pack a stress snapshot into one bit string, then read every field.

    Indices are relative to fixed typed banks. Host variables used to
    construct this witness are separate from the simulated registers.
    """
    length, width, blocks = layout(n)
    # Geometry, input cursor, LINK stamp/src/dst, tile number/length/cursor,
    # sweep index, both parents, query index, two exclusive loop bounds.
    cursors = (n, width, blocks, n, n, n - 1, n, blocks - 1, width, width,
               blocks, blocks, blocks, blocks - 1, n + 1, blocks)
    # Largest dirty word, quotient, remainder, translated operands, partial
    # sum, corrected subtraction, running answer and eight control slots.
    arithmetic = (65535, 1, 14, 65520, 65520, 131040, 131041, 65520) + (1,) * 8
    fields = [(width, 2**width - 1), (1, 1)]
    fields.extend((length + 1, x) for x in cursors)
    fields.extend((17, x) for x in arithmetic)
    for j in range(blocks):
        label, word = MOD - 1 - j % MOD, MOD + j % 15
        fields.extend(((16, label), (1, label.bit_count() % 2), (16, word), (1, 1)))
        if explicit:
            fields.extend((blocks.bit_length(), x) for x in (j - 1 if j else blocks, blocks))
    packed = size = 0
    for bits, value in fields:
        require(0 <= value < 2**bits, "register overflow")
        packed |= value << size
        size += bits
    restored = int.from_bytes(packed.to_bytes((size + 7) // 8, "little"), "little")
    for bits, value in fields:
        require(restored % 2**bits == value, "overlapping fields")
        restored >>= bits
    require(restored == 0, "terminal padding")
    return size


def ledger():
    for n in (*range(1, 65537), (1 << 32) - 2):
        length, width, blocks = layout(n)
        require(1 << (length - 1) <= n < 1 << length, "index width")
        require((width - 1)**2 < n * length <= width**2, "tile")
        require((blocks - 1) * width < n <= blocks * width, "tail")
        require(blocks * length <= width + length <= 2 * width, "state order")
        require(max(n + 1, blocks, width) < 2 << length, "index overrun")
    length, width, blocks = layout(65536)
    widths = [width] * (blocks - 1) + [65536 % width or width]
    # Cover possible incoming bits and compare against all small strings.
    for shape in ((2,), (2, 2), (3, 2, 3), (2, 4, 2, 3), (4, 3, 5)):
        found = set()
        for candidate in product("01", repeat=sum(shape)):
            sums = cache("".join(candidate))
            found.add(tuple(sums[sum(shape[:i])] for i in range(1, len(shape) + 1)))
        require(counts_by_width(shape) == len(found), "class-count recurrence")
    classes = counts_by_width(widths)
    require(2**628 < 63 * 1055**62 <= classes <= 65 * 1057**62 < 2**629,
            "fixed summary width")
    # Two separate banks of data+check, indices relative to fixed banks.
    path = sum((width, 1, blocks * 16, blocks, blocks * 16, blocks,
                16 * (length + 1), 16 * 17))
    explicit = path + 2 * blocks * blocks.bit_length()
    require((path, explicit) == (3759, 4515), "field ledger")
    require(tuple(packed_snapshot(65536, mode) for mode in (False, True)) ==
            (path, explicit), "bit-addressed snapshot")
    print("boundary classes", classes)
    print("fixed answer bits", (classes - 1).bit_length(), "packed path", path,
          "explicit parents", explicit, "linear edge cache bits", 65536)


def streams():
    rng = Random(1009)
    for n in (1, 2, 8, 17, 127, 1025, 4097, 65535, 65536):
        yield format(rng.getrandbits(n), "0%db" % n)
    yield "1" * 65536
    yield ("01011110111" * 5958)[:65536]


def chains():
    for text in streams():
        _, width, size = layout(len(text))
        ends = [min(j * width, len(text)) for j in range(1, size + 1)]
        table = cache(text)
        yield text, labels_at(text, width), [table[j] for j in ends]


def graphs():
    rng = Random(7307)
    for size in (1, 2, 3, 7, 19, 33, 63):
        for trial in range(8):
            row = [()]
            for vertex in range(1, size):
                degree = 2 if trial == 0 else rng.randrange(3)
                row.append(tuple(rng.randrange(vertex) for _ in range(degree)))
            data = [rng.randrange(MOD) for _ in row]
            if trial == 0:
                data = [MOD - 1] * size
            yield row, data


def reverse_paths(row, data, target):
    """Count directed paths backwards, including parallel edges."""
    multiplicity = [0] * len(row)
    multiplicity[target] = 1
    for v in reversed(range(target + 1)):
        for parent in row[v]:
            multiplicity[parent] += multiplicity[v]
    return sum(x * y for x, y in zip(data, multiplicity)) % MOD


def tapes(n, seed):
    rng = Random(seed)
    yield [rng.getrandbits(16) for _ in range(n)]
    yield [rng.randrange(MOD, LIMIT) for _ in range(n)]
    yield [(0, LIMIT - 1, MOD, MOD - 1)[j % 4] for j in range(n)]


def scatter_read(row, data, dirty, target):
    """Push each source to its successors. Read the shifted arm first."""
    fanout = [[] for _ in data]
    for child, parents in enumerate(row):
        for parent in parents:
            fanout[parent].append(child)
    flags = 0
    for idx, word in enumerate(dirty):
        if word >= MOD:
            flags |= 1 << idx
            dirty[idx] -= MOD
    result = 0
    for shifted in (True, False):
        if shifted:
            for idx, x in enumerate(data):
                dirty[idx] = (dirty[idx] + x) % MOD
        for source, destinations in enumerate(fanout):
            for dest in destinations:
                dirty[dest] = (dirty[dest] + dirty[source]) % MOD
        result += dirty[target] if shifted else -dirty[target]
        for source in reversed(range(len(data))):
            for dest in reversed(fanout[source]):
                dirty[dest] = (dirty[dest] - dirty[source]) % MOD
        if shifted:
            for idx, x in enumerate(data):
                dirty[idx] = (dirty[idx] - x) % MOD
    for idx in range(len(data)):
        if flags >> idx & 1:
            dirty[idx] += MOD
    return result % MOD


def circuit_samples():
    """Compute straight-line expressions in unbounded integers before reduction."""
    rng = Random(1013)
    for _ in range(100):
        values = [rng.randrange(MOD) for _ in range(3)]
        code = [("lit", x) for x in values]
        depths = [0] * 3
        for _ in range(6):
            u, v = (rng.randrange(len(code)) for _ in range(2))
            mul = rng.getrandbits(1)
            code.append(("*" if mul else "+", u, v))
            values.append(values[u] * values[v] if mul else values[u] + values[v])
            depths.append(max(depths[u], depths[v]) + 1)
        yield code, [rng.randrange(MOD) for _ in range(2 * depths[-1])], values[-1] % MOD


def transport():
    # Exercise the actual split at every single-word input, including aliases.
    for word in range(LIMIT):
        dirty = [word]
        out = scatter_read([()], [MOD - 1], dirty, 0)
        require(dirty == [word] and out == MOD - 1, "single dirty word")
    checked = 0
    for row, data in graphs():
        for dirty in tapes(len(data), sum(data)):
            saved = tuple(dirty)
            for j in range(len(data)):
                expected = reverse_paths(row, data, j)
                require(scatter_read(row, data, dirty, j) == expected, "DAG answer")
                require(tuple(dirty) == saved, "dirty DAG word")
                checked += 1
    boundary_reads = 0
    endpoints = []
    for text, data, truth in chains():
        row = [()] + [(i,) for i in range(len(data) - 1)]
        for dirty in tapes(len(row), len(text)):
            original = dirty.copy()
            for j, answer in enumerate(truth):
                require(scatter_read(row, data, dirty, j) == answer, "path answer")
                require(dirty == original, "path restoration")
                boundary_reads += 1
        endpoints.append(truth[-1])
    require(endpoints[-2:] == [14, 29788], "wrapped and reference histories")
    print("restored single words", LIMIT, "DAG reads", checked,
          "boundary reads", boundary_reads, "wrap and reference", *endpoints[-2:])


def nulls():
    scores = [0, 0, 0]
    finals = []
    for text in ("11010100", "00101011"):
        truth = cache(text)
        genuine = labels_at(text, 1)
        wrong = labels_at(text.translate(str.maketrans("01", "10")), 1)
        misplaced = genuine.copy()
        misplaced[1], misplaced[-1] = misplaced[-1], misplaced[1]
        require(text.count("1") == 4 and sum(genuine) == 1, "unbalanced fixture")
        for i, arm in enumerate((genuine, wrong, misplaced)):
            require(sum(arm) == truth[-1], "endpoint changed")
            scores[i] += sum(arm[:6]) == truth[6]
        finals.append((truth[-1], truth[6]))
    require(scores == [2, 0, 0] and sorted(finals) == [(1, 0), (1, 1)], "null scores")
    # A different pair collides even with all declared boundary answers.
    early, late = "11000000", "00011000"
    require(labels_at(early, 6) == labels_at(late, 6) and cache(early)[2] != cache(late)[2],
            "unavailable interior query")
    # A wrong first hop still reaches the same endpoint. Compare traces too.
    paths = [(1, 3), (2, 3)]
    require(all(a != b and a[-1] == b[-1] for a, b in zip(paths, reversed(paths))),
            "trace counterexample")
    print("boundary correct /2 cache, swapped predicate, swapped edges", *scores,
          "endpoint-only ceiling", F(1, 2))


def shock(alias):
    # Gate remains closed. Only the storage binding differs between arms.
    main = [F(1), F(1), F(-1, 2), F(-1, 2)]
    side = main if alias else main.copy()
    before = sum((v - i)**2 for i, v in enumerate(main))
    side[0] += 1

    def outgoing():
        raise ArithmeticError("unexpected read of the diagnostic bank")

    enabled = False
    readout = outgoing() if enabled else main
    after = sum((v - i)**2 for i, v in enumerate(readout))
    return abs(after - before)


def channel_cases():
    rng = Random(191)
    radius = F(1, 6)
    margin = F(1, 1 << 120)
    for symbol in (0, 1, 57, MOD - 2, MOD - 1):
        for nuisance in (F(), F(-31, 79), F(10**70, 3), F(-10**70, 7)):
            for i, j in product((-1, 0, 1), repeat=2):
                yield symbol, nuisance, i * (radius - margin), j * (radius - margin)
    for _ in range(512):
        c, a, b = (F(rng.randint(-1000, 1000), 6001) for _ in range(3))
        yield rng.randrange(MOD), c * 100000, a, b


def sensors(symbol, nuisance, a, b):
    return symbol + a + nuisance, symbol + b + F(nuisance, 2)


def feasible(y, radius):
    """Intersect the intervals for the nuisance at each candidate symbol."""
    first, second = y
    center = 2 * second - first
    nearby = range(max(0, ceil(center - 3 * radius)),
                   min(MOD, (center + 3 * radius) // 1 + 1))
    choices = []
    for symbol in nearby:
        p = first - symbol
        q = 2 * (second - symbol)
        if max(p - radius, q - 2 * radius) <= min(p + radius, q + 2 * radius):
            choices.append(symbol)
    return choices


def observer():
    checked = 0
    for d, c, a, b in channel_cases():
        require(feasible(sensors(d, c, a, b), max(abs(a), abs(b))) == [d], "noise box")
        checked += 1
    radius = F(1, 6)
    for d in (0, 19, MOD - 2):
        for c in (0, F(41, 103)):
            y = sensors(d, c, -radius, radius)
            require(y == sensors(d + 1, c - F(4, 3), radius, -radius), "tie")
            require(feasible(y, radius) == [d, d + 1], "closed radius")
            for excess in (F(1, 1 << 120), F(1, 30)):
                r = radius + excess
                above = sensors(d, c, -r, r)
                require(feasible(above, r) == [d, d + 1], "above ambiguity")
                require(feasible(above, radius) == [d + 1], "silent substitution")
    require(shock(False) == 0 and shock(True) == 3, "closed latch")
    print("observer inside", checked, "at 1/6 ambiguous, above miscorrects by 1",
          "closed shock isolated/aliased", shock(False), shock(True))


def first_ties(width):
    """Walk *backward* from saturation once and index every starting state."""
    size = 1 << width
    inverse = pow(6364136223846793005, -1, size)
    distances = [0] * size
    here = size - 1
    for lag in range(1, size + 1):
        here = (inverse * (here - 1442695040888963407)) % size
        require(not distances[here], "short logit cycle")
        distances[here] = lag
    require(here == size - 1 and all(distances), "incomplete cycle")
    linear = F(size - 1, size - 1 + (LIMIT // size) * sum(range(size)))
    return [distances[(2839 + width * 131 + j * 7919) % size]
            for j in range(1, 9)], linear


def pool_code(n, width, bit):
    # One matched key and one complementary value at a nonmatching key.
    weighted = 16 * bit + (1 - bit)
    return (F(weighted, 16 + n - 1) * 2**width + F(1, 2)) // 1


def damage(bits, depth):
    """Quantize absolute register values. The third arm stays rational."""
    grid = 2**bits
    up = even = exact = F(2)
    for _ in range(depth):
        exact = (1 + exact) / 2
        scaled = (1 + up) * grid / 2
        up = F((scaled + F(1, 2)) // 1, grid)
        even = F(round((1 + even) * grid / 2), grid)
    for _ in range(depth):
        up, even, exact = 2 * up - 1, 2 * even - 1, 2 * exact - 1
    require(exact == 2, "lossless inverse")
    return up - exact, even - exact


def rounded_read(bits, depth):
    """Round only the deposit at the half-step above one."""
    spacing = F(1, 2**bits)
    deposit = spacing / 2
    old = F(1)
    rounded = spacing * round((old + deposit) / spacing)
    gain = 2**depth
    observed = gain * rounded - gain * old
    return deposit * gain - observed, old - (rounded - deposit)


def precision():
    floors = []
    for b in (2, 4, 8, 12, 16):
        hits, share = first_ties(b)
        require(share == F(1, 32769), "linear signal")
        floors.append(sum(sorted(hits)[3:5]) // 2)
    require(floors == [2, 5, 153, 2068, 20651], "strict argmax")
    collision = next(n for n in range(5, 8193) if pool_code(n, 8, 0) == pool_code(n, 8, 1))
    require(collision == 8178, "rounded pool")
    for n in (collision - 1, collision):
        # The complete cache still recovers both possible values at key zero.
        rows = [[x, 0, 0, 0, 1 - x] + [0] * (n - 5) for x in (0, 1)]
        require([r[0] for r in rows] == [0, 1] and all(sum(r) == 1 for r in rows),
                "exact cache control")
        require(len({pool_code(n, 8, row[0]) for row in rows}) == 1 + (n < collision),
                "pooled distinction")
    for b in range(1, 18):
        for h in range(2 * b + 1):
            up, even = damage(b, h)
            require((up, even) == (2**max(0, h - b) - 1, -int(h > b)), "rounding")
    require(rounded_read(8, 16) == (128, F(1, 512)), "answer vs tape damage")
    print("strict median floors", *floors, "pool collision", collision, "accuracy cap 1/2")
    print("b=8 restoration damage at depths 8,9,12,16",
          *(damage(8, h)[0] for h in (8, 9, 12, 16)), "ties-even", damage(8, 16)[1])
    print("nearest-even deposit b=8 h=16, answer loss and tape loss", *rounded_read(8, 16))


def intercept(samples):
    """A quadratic has vanishing third differences. Locate a single error."""
    a, b, c, d, e = samples
    pair = ((d - 3*c + 3*b - a) % MOD, (e - 3*d + 3*c - b) % MOD)
    values = list(samples)
    if pair != (0, 0):
        for i, (x, y) in enumerate(((-1, 0), (3, -1), (-3, 3), (1, -3), (0, 1))):
            if (pair[0] * y - pair[1] * x) % MOD == 0:
                error = (pair[0] if x else pair[1]) * pow(x or y, -1, MOD)
                values[i] -= error
                break
        else:
            raise ValueError("no single bad lane")
    return (3 * values[0] - 3 * values[1] + values[2]) % MOD


def lane_cases():
    for d, a, b in product((0, 2, MOD - 1), repeat=3):
        for pos, err in product(range(5), (1, 51, MOD - 1)):
            yield d, tuple((d + i*a + i*i*b + (i == pos + 1)*err) % MOD
                           for i in range(1, 6))


def walsh(words):
    # H_ij=(-1)^popcount(i AND j) in each group of four.
    return [sum(words[start + j] * (-1)**((i & j).bit_count()) for j in range(4))
            for start in range(0, len(words), 4) for i in range(4)]


def signed_round(x, unit):
    whole, rest = divmod(abs(x), unit)
    return (-1 if x < 0 else 1) * (whole + (rest * 2 >= unit))


def group(words):
    signed = [(w + 32768) % LIMIT - 32768 for w in words]
    coeff = walsh(signed + [0] * (64 - len(words)))
    scale = max(1, ceil(F(max(map(abs, coeff)), 7)))
    levels = [signed_round(x, scale) for x in coeff]
    base = []
    for y in walsh(levels):
        val = signed_round(y * scale, 4)
        base.append(min(32767, max(-32768, val)) % LIMIT)
    return scale, tuple(x + 8 for x in levels), tuple(base)


def frame_oracle(words, cols):
    """Build the entire wire string as text, least significant bit first."""
    n = len(words)
    fields = []
    base = []

    def emit(value, width):
        require(0 <= value < 2**width, "field overflow")
        fields.append(format(value, "0%db" % width)[::-1])

    emit(n, 32)
    emit(cols, 32)
    for pos in range(0, n, 64):
        scale, codes, decoded = group(words[pos:pos + 64])
        emit(scale, 16)
        for code in codes:
            emit(code, 4)
        base.extend(decoded)
    del base[n:]
    pairs = [divmod(x ^ y, 256) for x, y in zip(words, base, strict=True)]
    freq = [0] * 256
    for hi, _ in pairs:
        freq[hi] += 1
    book = sorted(range(256), key=freq.__getitem__, reverse=True)[:15]
    for hi in book:
        emit(hi, 8)
    counts = []
    for start in range(0, n, cols):
        count = 0
        for hi, lo in pairs[start:start + cols]:
            emit(book.index(hi) if hi in book else 15, 4)
            emit(lo, 8)
            if hi not in book:
                emit(hi, 8)
                count += 1
        counts.append(count)
    escapes = sum(counts)
    for count in counts:
        emit(count, max(1, escapes.bit_length()))
    bits = "".join(fields)
    wire = int(bits[::-1], 2).to_bytes(ceil(F(len(bits), 8)), "little")
    require(len(wire) > 2 * n, "archive expansion")
    return wire, escapes, tuple(base)


def word_cases():
    yield (0,) * 64, 32
    yield tuple((11 + 40503 * j) % LIMIT for j in range(1024)), 32
    yield tuple(range(LIMIT)), 32
    rng = Random(2017)
    for n in (1, 5, 31, 63, 64, 65, 129, 385, 1025):
        yield tuple(rng.getrandbits(16) for _ in range(n)), rng.choice((1, 3, 17, 128))


def fidelity():
    lanes = 0
    for symbol, values in lane_cases():
        require(intercept(values) == symbol, "faulty lane")
        lanes += 1
    require(intercept((0, 0, 2, 6, 0)) == 2, "two faults")
    sizes = []
    for words, cols in word_cases():
        wire, count, _ = frame_oracle(words, cols)
        sizes.append((len(wire) * 8, count))
    require(sizes[:3] == [(1232, 0), (19752, 330), (1067192, 0)], "frame costs")
    shared = [group((100,) * 32 + (neighbor,) * 32)[2][0] for neighbor in (100, 32767)]
    require(shared == [102, 0], "scale leakage")
    print("one-fault recoveries", lanes, "two faults 0 -> 2",
          "frame bits and escapes", sizes[:3], "shared scale", *shared)


def attention(probe, keys, values):
    """Direct normalized row from a histogram of *scores*, even for unequal keys."""
    histogram = {}
    for key, value in zip(keys, values, strict=True):
        score = sum(x * y for x, y in zip(probe, key, strict=True))
        histogram.setdefault(score, []).append(value)
    mass = sum(len(rows) * F(2)**score for score, rows in histogram.items())
    answer = [F()] * len(probe)
    for score, rows in histogram.items():
        factor = F(2)**score / mass
        for j, col in enumerate(zip(*rows)):
            answer[j] += sum(col) * factor
    return tuple(answer)


@lru_cache(None)
def partition_cost(remaining, capacity, history):
    """Try all set partitions, fixing the group of the last pending query."""
    if not remaining:
        return 0
    anchor = 1 << (remaining.bit_length() - 1)
    low = remaining ^ anchor
    rest = low
    best = None
    while True:
        if (low ^ rest).bit_count() < capacity:
            candidate = partition_cost(rest, capacity, history)
            if best is None or candidate < best:
                best = candidate
        if rest == 0:
            break
        rest = (rest - 1) & low
    return history + remaining.bit_length() + best


def required_bytes(prompt, generated, goal, quantum, current, unit):
    sizes = [current]
    live = prompt + generated - 1
    for i in range(quantum):
        live += 1
        if generated + i + 1 < goal:
            sizes.append(unit * live)
    return max(sizes) - current


def schedules():
    for n in range(1, 10):
        for cap in range(1, n + 3):
            for past in (0, 1, 5):
                best = partition_cost((1 << n) - 1, cap, past)
                require(best == sum(range(n + past, past, -cap)), "arbitrary partition")
    for n, traffic in zip((2048, 4096, 8192, 16384),
                          (2490368, 9175040, 35127296, 137363456)):
        require(2 * 64 * (n + sum(range(n, 0, -128))) == traffic, "logical transfers")
    signatures = set()
    for x in product(range(4), repeat=3):
        vals = tuple((v,) for v in (*x, 0))
        signatures.add(tuple(attention((q,), ((0,), (1,), (2,), (0,)), vals)
                             for q in range(3)))
    require(len(signatures) == 64, "single-query continuations")
    half = peak = 0
    for p, r in product((512, 2048, 4096), (16, 32)):
        half += 2 * sum(range(1, p + r))
        peak = max(peak, 4 * required_bytes(p, 0, r, r, 0, 65536))
    require((half, peak) == (43096688, 1081606144), "offline relaxation")
    print("arbitrary partitions n<=9, exact history signatures", len(signatures),
          "offline pairs per worker", half, "cohort peak bytes", peak)


if __name__ == "__main__":
    ledger()
    transport()
    nulls()
    observer()
    precision()
    fidelity()
    schedules()
    print("PASS INDEPENDENT SYMBOLIC_ALGORITHMIC_REFERENCE NO_PROMOTION")
