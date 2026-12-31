"""Finite reference for prefix facts, catalytic evaluation and exact recovery.

Run directly with isolated Python. The packed schedule under study is the
path summarizer plus catalytic query. Reference graph, validation copies,
the optional codec and observer examples are accounted separately. All
allocated bit counts describe named fields, not interpreter allocations.
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import gcd, isqrt
from pathlib import Path
from runpy import run_path

M = 65521
LINK = 2


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def uint(x, upper):
    if type(x) is not int or not 0 <= x < upper:
        raise ValueError("noncanonical unsigned integer")
    return x


def exact(x):
    if type(x) not in (int, Q):
        raise ValueError("exact rational required")
    return Q(x)


def geometry(t):
    """Known length. The comparison graph uses unsigned 32-bit IDs."""
    if not uint(t, (1 << 32)-1):
        raise ValueError("empty chain")
    length = t.bit_length()
    b = isqrt(t*length-1) + 1
    return length, b, (t-1)//b + 1


def budget(t, explicit=False):
    """Exact reserved bits in an ideal bit-addressable schedule.

    The caller supplies the geometry. One LINK tuple lives in the slots
    below. Sixteen (L+1)-bit registers cover T,B,K, input cursor, stamp,
    src,dst, tile number, tile length, local cursor, sweep index, two
    parents, query index and two loop endpoints. Two banks of eight
    17-bit registers cover operands, residues, carry/borrow, parity work,
    answer, and loop/control flags. No product of two residues is used.
    Base addresses are fixed per bank. No recursion. The predecessor
    table, if present, uses one sentinel K for each absent parent.
    """
    length, b, k = geometry(t)
    return dict(tile=b, previous=1, labels=16*k, parity=k, tape=16*k,
                overflow=k, indices=16*(length+1), field_and_control=16*17,
                parents=2*k*k.bit_length() if explicit else 0)


def edges(tokens):
    """p(prefix)=1 iff the prefix ends in 11. Typed equation on every step."""
    prev = 0
    for i, bit in enumerate(tokens):
        uint(bit, 2)
        yield i+1, i, i+1, (LINK << 30) | (prev & bit)
        prev = bit


def summarize(tokens, t):
    """Fold contiguous LINKs. Only differences at block boundaries survive."""
    _, b, k = geometry(t)
    stream = edges(tokens)
    tile = bytearray(b)  # one Boolean per position, packed to one bit in budget()
    labels, parity = [], []
    for j in range(k):
        width = min(b, t-j*b)
        for i in range(width):
            event = next(stream, None)
            if event is None:
                raise ValueError("short stream")
            stamp, u, v, word = event
            check(stamp == v == u+1 and word >> 30 == LINK, "edge type")
            tile[i] = word & 1
        val = 0
        for i in range(width):
            val = (val + tile[i]) % M
        labels.append(val)
        parity.append(val.bit_count() & 1)
    if next(stream, None) is not None:
        raise ValueError("long stream")
    return labels, parity


def borrow(labels, parity, tape, parents=None, target=None):
    """Translate the answer by [U s]_target. Tape is caller-owned and dirty.

    With no parents supplied, U is the inclusive prefix sum. Otherwise
    row i adds at most two earlier rows. Each shear is undone in reverse
    topological order. All input banks must be stable, distinct plain
    arrays. Validate before touching the dirty tape. Parity detects any
    one bit flip in a label or its check bit, not arbitrary corruption.
    """
    n = len(labels)
    if (not n or len(tape) != n or len(parity) != n or type(tape) is not list
            or tape is labels or tape is parity or tape is parents):
        raise ValueError("invalid banks")
    if target is None:
        target = n-1
    uint(target, n)
    if parents is not None and len(parents) != n:
        raise ValueError("invalid topology")
    for i in range(n):
        uint(tape[i], 65536)
        if uint(labels[i], M).bit_count() % 2 != uint(parity[i], 2):
            raise ValueError("parity error")
        if parents is not None:
            row = parents[i]
            if type(row) is not tuple or len(row) > 2:
                raise ValueError("invalid fan-in")
            for j in row:
                uint(j, i)

    def sweep(sign):
        order = range(n) if sign == 1 else range(n-1, -1, -1)
        for i in order:
            row = parents[i] if parents is not None else ((i-1,) if i else ())
            for j in row:
                tape[i] = (tape[i] + sign*tape[j]) % M

    high = bytearray(n)
    for i in range(n):
        high[i], tape[i] = divmod(tape[i], M)
    sweep(1)
    answer = -tape[target]
    sweep(-1)
    for i in range(n):
        tape[i] = (tape[i] + labels[i]) % M
    sweep(1)
    answer = (answer + tape[target]) % M
    sweep(-1)
    for i in range(n):
        tape[i] = (tape[i] - labels[i]) % M + high[i]*M
    return answer


def arithmetic_dag(program, root, tape):
    """Nonlinear catalytic evaluation over the same ring (canonical words).

    A read-only topological list has records ('lit', value), ('+', i, j),
    or ('*', i, j). The caller supplies two dirty field words per level
    below the output. Recompute shared children. This is exponential time
    in the worst case, O(h log(T+1)) packed bits including the call stack,
    for fixed modulus. Read-only input and test snapshots are separate.
    """
    uint(root, len(program))
    if type(tape) is not list or tape is program:
        raise ValueError("bad tape")
    for x in tape:
        uint(x, M)
    for i, row in enumerate(program):
        if type(row) is not tuple:
            raise ValueError("immutable instructions required")
        if len(row) == 2 and row[0] == "lit":
            uint(row[1], M)
        elif len(row) == 3 and row[0] in ("+", "*"):
            uint(row[1], i)
            uint(row[2], i)
        else:
            raise ValueError("bad instruction")

    def height(i):
        row = program[i]
        if row[0] == "lit":
            return 0
        return 1 + max(height(row[1]), height(row[2]))

    if 2*height(root) != len(tape):
        raise ValueError("wrong tape size")

    def visit(i, dst, depth, sign):
        row = program[i]
        if row[0] == "lit":
            tape[dst] = (tape[dst] + sign*row[1]) % M
            return
        op, left, right = row
        if op == "+":
            visit(left, dst, depth+1, sign)
            visit(right, dst, depth+1, sign)
            return
        # Four corners cancel ab, ub and av, retaining only uv.
        a, b = 2*depth, 2*depth+1
        for child, slot, step in ((left, a, 1), (right, b, 1),
                                  (left, a, -1), (right, b, -1)):
            val = tape[a]*tape[b] % M
            tape[dst] = (tape[dst] + sign*val) % M
            visit(child, slot, depth+1, step)
            sign = -sign

    tape.append(0)  # one additional clean answer register
    visit(root, len(tape)-1, 0, 1)
    return tape.pop()


def check_products():
    cases = 0
    for u, v in product((0, 1, 6, M-1), repeat=2):
        program = (("lit", u), ("lit", v), ("*", 0, 1),
                   ("+", 2, 0), ("*", 3, 2))
        for x, y in product((0, 2, M-1), repeat=2):
            dirty = [x, y, y, x, x, y]
            before = dirty.copy()
            check(arithmetic_dag(program, 4, dirty) == (u*v+u)*u*v % M and
                  dirty == before, "mixed finite difference")
            cases += 1
    print("nonlinear DAG dirty restorations", cases)


def observe(d, nuisance, e1=0, e2=0):
    """Two samples of modes 1 and 1/2. No modular reduction in the medium."""
    uint(d, M)
    c = exact(nuisance)
    return d + c + exact(e1), d + c/2 + exact(e2)


def recover(y):
    """Cancel the nuisance. At radius 1/6 two distinct symbols can coincide."""
    a, b = map(exact, y)
    z = 2*b-a
    if (2*z).denominator == 1 and z.denominator != 1:
        raise ValueError("ambiguous midpoint")
    return uint((z + Q(1, 2)) // 1, M)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def direction(raw, protected):
    """Fraction-free Gram-Schmidt. Dependent protected rows are harmless."""
    basis = []
    for row in (*protected, raw):
        if len(row) != len(raw) or any(type(x) is not int for x in row):
            raise ValueError("expected aligned integer rows")
        residual = tuple(row)
        for v in basis:
            norm, coeff = dot(v, v), dot(v, residual)
            residual = tuple(norm*x - coeff*y for x, y in zip(residual, v))
            scale = gcd(*residual)
            if scale:
                residual = tuple(x//scale for x in residual)
        if any(residual):
            basis.append(residual)
    if not any(residual):
        raise ValueError("no remaining latch direction")
    return residual


def latch(base, gate, side):
    """Closed gate does not call the side computation or mutate shared state."""
    if exact(gate) == 0:
        return base
    delta = side()
    return tuple(exact(x) + gate*exact(y) for x, y in zip(base, delta, strict=True))


def semantic(x):
    """Frozen nonexpansive orthogonal projection followed by attenuation."""
    a, b, c, d = map(exact, x)
    return ((a+b)/4, (a+b)/4, (c+d)/4, (c+d)/4)


def inference(tokens, t, tape, base, nuisance, noise):
    """Path query -> two-mode medium -> local codec -> isolated readout.

    The side path here is an explicit diagnostic evaluation. In a closed
    deployment, put the entire computation behind the lazy latch instead.
    """
    labels, parity = summarize(tokens, t)
    d = borrow(labels, parity, tape)
    restored = recover(observe(d, nuisance, *noise))
    frozen = semantic(base)
    rows = ((1, 1, 0, 0), (0, 0, 1, 1))
    v = direction((2, 1, 1, -1), rows)
    # Separate banks hold 16-bit words. Read back the discrete answer
    # through the lossless layer before enabling the outgoing connection.
    linked = link(((1, 2, 3, 4), (restored,)), 1)
    signal = unpack(linked[1])[0]
    check(signal == d, "end-to-end symbol error")
    closed = latch(frozen, 0, lambda: (_ for _ in ()).throw(ArithmeticError("leak")))
    opened = latch(frozen, 1, lambda: tuple(signal*x for x in v))
    check(closed is frozen and all(dot(row, opened) == dot(row, frozen)
                                  for row in rows), "isolation")
    return signal, closed, opened


# Local four-bit reference layout. H4 acts on signed integer word patterns,
# not arithmetic 16-bit float values. Every 64-word bank owns a scale. A module
# owns its escape dictionary. This defines a codec, not vendor bit parity.
def h4(a, b, c, d):
    return a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d


def hadamard(values):
    return tuple(y for j in range(0, len(values), 4) for y in h4(*values[j:j+4]))


def nearest(x, scale):
    return (-1 if x < 0 else 1)*((2*abs(x)+scale)//(2*scale))


def base_decode(scale, codes):
    if not scale or 0 in codes:
        raise ValueError("invalid scale or reserved coefficient")
    inv = hadamard([(i-8)*scale for i in codes])
    return tuple(max(-32768, min(32767, nearest(y, 4))) & 65535 for y in inv)


def base_group(words):
    if not 1 <= len(words) <= 64:
        raise ValueError("empty or oversize group")
    signed = [uint(x, 65536) - ((x >> 15) << 16) for x in words]
    coeff = hadamard(signed + [0]*(64-len(words)))
    scale = max(1, (max(map(abs, coeff))+6)//7)
    codes = tuple(8 + nearest(x, scale) for x in coeff)
    return scale, codes, base_decode(scale, codes)


def codec_bits(n, columns, escapes):
    """Header is two uint32. Row entries count escapes in each row."""
    if not uint(n, 1 << 32) or not uint(columns, 1 << 32):
        raise ValueError("invalid dimensions")
    uint(escapes, n+1)
    rows = (n+columns-1)//columns
    base = 272*((n+63)//64)
    split = 12*n + 8*escapes + rows*max(1, escapes.bit_length()) + 120
    return dict(header=64, base=base, split=split, pad=(-base-split) % 8)


class Writer:
    def __init__(self):
        self.data = bytearray()
        self.field = self.bits = 0

    def put(self, x, width):
        self.field |= uint(x, 1 << width) << self.bits
        self.bits += width
        while self.bits >= 8:
            self.data.append(self.field & 255)
            self.field >>= 8
            self.bits -= 8

    def finish(self):
        return bytes(self.data) + (bytes([self.field]) if self.bits else b"")


def pack(words, columns):
    n = len(words)
    codec_bits(n, columns, 0)
    w = Writer()
    w.put(n, 32)
    w.put(columns, 32)
    residual = []
    for j in range(0, n, 64):
        group = words[j:j+64]
        scale, codes, decoded = base_group(group)
        w.put(scale, 16)
        for c in codes:
            w.put(c, 4)
        residual.extend(a ^ b for a, b in zip(group, decoded))
    hist = Counter(x >> 8 for x in residual)
    book = sorted(range(256), key=lambda i: (-hist[i], i))[:15]
    for hi in book:
        w.put(hi, 8)
    tags = {v: i for i, v in enumerate(book)}
    row_counts = [0]*((n+columns-1)//columns)
    for j, x in enumerate(residual):
        hi = x >> 8
        tag = tags.get(hi, 15)
        w.put(tag, 4)
        w.put(x & 255, 8)
        if tag == 15:
            w.put(hi, 8)
            row_counts[j//columns] += 1
    escapes = sum(row_counts)
    for count in row_counts:
        w.put(count, max(1, escapes.bit_length()))
    frame = w.finish()
    fields = codec_bits(n, columns, escapes)
    check(len(frame)*8 == sum(fields.values()), "wire accounting")
    return frame, escapes


def unpack(frame, base_only=False):
    pos = 0

    def get(width):
        nonlocal pos
        if pos + width > len(frame)*8:
            raise ValueError("truncated frame")
        offset, shift = divmod(pos, 8)
        piece = frame[offset:(pos+width+7)//8]
        pos += width
        return (int.from_bytes(piece, "little") >> shift) & ((1 << width)-1)

    n, columns = get(32), get(32)
    if len(frame)*8 < sum(codec_bits(n, columns, 0).values()):
        raise ValueError("short frame")
    words = []
    for _ in range(0, n, 64):
        words.extend(base_decode(get(16), [get(4) for _ in range(64)]))
    del words[n:]
    if base_only:
        return tuple(words)
    book = [get(8) for _ in range(15)]
    if len(set(book)) != 15:
        raise ValueError("duplicate code")
    row_counts = [0]*((n+columns-1)//columns)
    for i in range(n):
        tag, lo = get(4), get(8)
        if tag == 15:
            row_counts[i//columns] += 1
            hi = get(8)
        else:
            hi = book[tag]
        words[i] ^= (hi << 8) | lo
    width = max(1, sum(row_counts).bit_length())
    if any(get(width) != c for c in row_counts):
        raise ValueError("escape count")
    if len(frame)*8 - pos >= 8 or get((-pos) % 8):
        raise ValueError("trailing data")
    return tuple(words)


def link(blocks, columns):
    """Direct sum of independently framed banks, addressed by bank number."""
    return tuple(pack(row, columns)[0] for row in blocks)


def rejected(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ArithmeticError("invalid input accepted")


def check_sweeps():
    cases = 0
    for n in range(1, 6):
        options = [((),) if not i else ((), (i-1,)) if i == 1
                   else ((), (i-1,), (0, i-1)) for i in range(n)]
        for pred in product(*options):
            for labels in product((1, M-1), repeat=n):
                values = []
                parity = [x.bit_count() % 2 for x in labels]
                tape = [0, 65535, M, M-1, 7][:n]
                before = tape.copy()
                for i, row in enumerate(pred):
                    values.append((labels[i] + sum(values[j] for j in row)) % M)
                    out = borrow(labels, parity, tape, pred, i)
                    check(out == values[i] and tape == before, "inverse sweep")
                    cases += 1
    rejected(borrow, [1], [0], [0])
    rejected(borrow, [1], [1], [0], [(0,)])
    rejected(borrow, [1], [1], [65536])
    rejected(summarize, [1, 2], 2)
    rejected(summarize, [1], 2)
    rejected(summarize, [1, 1], 1)
    print("DAG targets and dirty restorations", cases)


def check_medium():
    # d changes by one while c changes by -4/3. Clean readings differ
    # by (-1/3,1/3), so the midpoint belongs to both closed noise boxes.
    tests = 0
    for d, c, i, j in product((0, 1, 42, M-1), (0, Q(-7, 3), M),
                              range(-5, 6), range(-5, 6)):
        check(recover(observe(d, c, Q(i, 31), Q(j, 31))) == d, "decoder")
        tests += 1
    radius = Q(1, 6)
    y = observe(0, 0, -radius, radius)
    check(y == observe(1, Q(-4, 3), radius, -radius), "midpoint")
    rejected(recover, y)
    check(recover(observe(0, 0, Q(-1, 5), Q(1, 5))) == 1, "miscorrection")
    print("medium tests", tests, "sharp open radius", radius, "above", 0, "->", 1)


def check_latch():
    rows = ((1, 2, 3, 4), (1, 0, 2, 3), (2, 4, 6, 8))
    v = direction((1, 0, 1, 0), rows)
    check(all(dot(v, r) == 0 for r in rows), "nonorthogonal")
    rejected(direction, rows[1], rows)
    base = semantic((1, 3, -4, 2))
    def loss(row):
        return sum((x-i)**2 for i, x in enumerate(row))
    closed = latch(base, 0, None)
    leaked = latch(base, 1, lambda: (1, 0, 0, 0))
    check(closed is base and loss(closed) == loss(base) != loss(leaked), "shock")
    print("loss deltas closed", loss(closed)-loss(base), "leaky", loss(leaked)-loss(base))


def check_codec():
    corpus = (tuple([0]*64), tuple((40503*i+11) & 65535 for i in range(1024)),
              (0, 32768, 32767, 65535, 1), tuple(range(65536)))
    for row in corpus:
        frame, e = pack(row, 32)
        fields = codec_bits(len(row), 32, e)
        check(unpack(frame) == row, "bit-for-bit reconstruction")
        rejected(unpack, frame[:-1])
        print("codec n", len(row), "escapes", e, "bits", fields,
              "bpw", Q(len(frame)*8, len(row)))
    # Two independently addressed sub-networks. Compare both their frames
    # and their lossy dot products against every neighboring bank.
    matrices = (corpus[0], corpus[1][:64], tuple([100]*64), tuple([32767]*64))
    probe = tuple(range(64))
    for left, right in product(matrices, repeat=2):
        joined = link((left, right), 32)
        for i, bank in enumerate((left, right)):
            single = pack(bank, 32)[0]
            check(joined[i] == single and dot(unpack(joined[i], True), probe)
                  == dot(unpack(single, True), probe), "cross-bank change")
    # Negative control: one quantization scale straddles the boundary.
    x = (100,)*32
    small = base_group(x+x)[2][:32]
    large = base_group(x + (32767,)*32)[2][:32]
    check(small != large, "shared scale did not leak")
    print("linked bank interference", 0, "shared-scale first word", small[0], large[0])


def check_chain():
    # The materialized graph and validation snapshots are external oracles.
    ref = run_path(str(Path(__file__).resolve().parent / "refs" / "graph_det_layer.py"))
    check((ref["P"], ref["LINK"]) == (M, LINK), "graph contract")
    for t in (1, 2, 7, 63, 512, 4096, 65536):
        _, b, k = geometry(t)
        tokens = tuple(int((i % 11) not in (0, 2, 7)) for i in range(t))
        graph = ref["Graph"](t+1, 1)
        for event in edges(tokens):
            check(graph.apply(ref["EVENT"].pack(*event)), "inconsistent chain")
        tape = [(i*65519+65535) % 65536 for i in range(k)]
        before = tape.copy()
        d, closed, opened = inference(iter(tokens), t, tape, (4, 3, -5, 2),
                                      Q(-7, 5), (Q(-5, 31), Q(5, 31)))
        expected = sum(x*y for x, y in zip(tokens, tokens[1:])) % M
        check(d == graph.diff(0, t) == expected and tape == before, "path result")
        check((closed != opened) == (d != 0), "side signal")
        labels, parity = summarize(iter(tokens), t)
        for i in range(k):
            check(borrow(labels, parity, tape, target=i) == graph.diff(0, min(t, (i+1)*b))
                  and tape == before, "late boundary read")
        print("chain", t, "B", b, "K", k, "reserved_bits", sum(budget(t).values()),
              "residue", d, "restored", tape == before)
    labels, parity = summarize((1 for _ in range(t)), t)
    check(borrow(labels, parity, tape) == 14 and tape == before, "modular wrap")
    check(sum(budget(t).values()) == 3759, "packed bit count")


if __name__ == "__main__":
    check_sweeps()
    check_products()
    check_medium()
    check_latch()
    check_codec()
    check_chain()
    print("PASS SYMBOLIC_ALGORITHMIC_REFERENCE NO_PROMOTION")
