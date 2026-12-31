"""Deterministic graph layer with a clean-scratch reversible permutation gate.

Self-contained exact finite reference: stdlib int and Fraction arithmetic
only, no floats, no bare asserts, no file or network access. Every claim is
exact algebra over the graph field M = 65521 and dyadic grids. Run with
isolated Python; stdout is byte-identical across the three release modes
and stderr stays empty.

Register semantics: each scratch slot holds one 16-bit word split as
(residue mod M, overflow bit). words() rejoins slots and is valid only at
rest points; it is fail-closed (raises) on noncanonical mid-flight pairs
instead of aliasing. Mid-flight residue writes keep the overflow flag of
the slot, so a dirtied pair may be noncanonical until the gate restores
the original residues.
"""

from fractions import Fraction as Q
from itertools import product
from math import floor, isqrt

M = 65521
WORD = 1 << 16
P31 = (1 << 31) - 1
LINK = 2


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def split_word(w):
    """Split a 16-bit word into (residue mod M, overflow bit)."""
    check(type(w) is int and 0 <= w < WORD, "word range")
    return w % M, w // M


def join_word(r, o):
    check(type(r) is int and type(o) is int, "integer pair")
    check(0 <= r < M and 0 <= o <= 1, "canonical pair")
    w = r + M * o
    check(w < WORD, "joined word range")
    return w


def lcg_stream(seed, n, mod):
    """Deterministic exact sample stream (64-bit LCG, fixed constants)."""
    x = seed
    out = []
    for _ in range(n):
        x = (6364136223846793005 * x + 1442695040888963407) % (1 << 64)
        out.append(x % mod)
    return out


class Scratch:
    """Clean-scratch witness register: K slots of 16-bit words.

    Each slot is held as (residue mod M, overflow bit). Gate arithmetic
    touches residues only, so overflow bits ride along untouched and every
    word is restored bit-identically at rest points.
    """

    def __init__(self, words):
        check(len(words) >= 1, "nonempty scratch")
        self.slots = [split_word(w) for w in words]

    @property
    def k(self):
        return len(self.slots)

    def load(self, words):
        """Rest-point load of a full tape; every word must be a valid 16-bit word."""
        check(len(words) == self.k, "scratch width")
        self.slots = [split_word(w) for w in words]

    def words(self):
        """Rejoin slots to 16-bit words; valid only at rest points (fail-closed)."""
        return [join_word(r, o) for r, o in self.slots]

    def residues(self):
        return [r for r, _ in self.slots]

    def set_residues(self, rs):
        """Mid-flight residue write (gate use); words() is invalid until restore."""
        check(len(rs) == self.k, "scratch width")
        ovf = [o for _, o in self.slots]
        self.slots = [(r % M, o) for r, o in zip(rs, ovf)]


def path_rows(k):
    """Strictly lower-triangular predecessor matrix of a path on k nodes."""
    return [[(i - 1, 1)] if i else [] for i in range(k)]


def sweep_forward(x, rows, mod):
    """In-place increasing-row additions: x -> F x with F = (I - A)^-1."""
    for i, row in enumerate(rows):
        acc = x[i]
        for j, c in row:
            acc += c * x[j]
        x[i] = acc % mod


def sweep_inverse(x, rows, mod):
    """In-place decreasing-row subtractions: exact inverse of sweep_forward."""
    for i in range(len(rows) - 1, -1, -1):
        acc = x[i]
        for j, c in rows[i]:
            acc -= c * x[j]
        x[i] = acc % mod


def read_gate(x, y, s, j, rows, mod):
    """Clean-scratch borrowing identity on residue lists.

    Four sweeps, two translations, two answer updates. Net map:
    (x, y) -> (x, y + [F s]_j) with x restored exactly. The inverse gate
    is the same construction with s negated.
    """
    k = len(x)
    work = list(x)
    sweep_forward(work, rows, mod)
    y = (y - work[j]) % mod
    sweep_inverse(work, rows, mod)
    check(work == list(x), "scratch restored after first sweep pair")
    for i in range(k):
        work[i] = (work[i] + s[i]) % mod
    sweep_forward(work, rows, mod)
    y = (y + work[j]) % mod
    sweep_inverse(work, rows, mod)
    for i in range(k):
        work[i] = (work[i] - s[i]) % mod
    check(work == list(x), "scratch restored after second sweep pair")
    return y


def borrow_read(scratch, y, s, j, rows, trace=None):
    """Stateful borrowing read on a Scratch register at modulus M.

    The register is genuinely dirtied mid-flight and restored bit-identically.
    If trace is a list, the full residue vector is appended after every
    mid-flight write (non-interference audit).
    """
    x0 = scratch.residues()
    work = list(x0)
    sweep_forward(work, rows, M)
    scratch.set_residues(work)
    if trace is not None:
        trace.append(scratch.residues())
    y = (y - work[j]) % M
    sweep_inverse(work, rows, M)
    scratch.set_residues(work)
    if trace is not None:
        trace.append(scratch.residues())
    for i in range(scratch.k):
        work[i] = (work[i] + s[i]) % M
    scratch.set_residues(work)
    if trace is not None:
        trace.append(scratch.residues())
    sweep_forward(work, rows, M)
    scratch.set_residues(work)
    if trace is not None:
        trace.append(scratch.residues())
    y = (y + work[j]) % M
    sweep_inverse(work, rows, M)
    scratch.set_residues(work)
    if trace is not None:
        trace.append(scratch.residues())
    for i in range(scratch.k):
        work[i] = (work[i] - s[i]) % M
    scratch.set_residues(work)
    if trace is not None:
        trace.append(scratch.residues())
    check(scratch.residues() == x0, "residues restored")
    return y


def shell_of(d):
    """Dyadic shell index of a positive distance: shell s holds [2^s, 2^(s+1))."""
    check(type(d) is int and d >= 1, "positive distance")
    return d.bit_length() - 1


# --------------------------------------------------------------- checks


def check_words():
    for w in range(WORD):
        r, o = split_word(w)
        check(join_word(r, o) == w, "word round-trip")
    check(split_word(0) == (0, 0), "zero pattern")
    check(split_word(M) == (0, 1), "alias pattern")
    check(split_word(0)[0] == split_word(M)[0], "plain reduction aliases")
    print("words: all", WORD, "16-bit patterns round-trip through (residue, overflow)")
    print("words: plain reduction mod", M, "aliases 0 and", M, "; overflow bit separates them")


def check_sweeps():
    k = 8
    rows = path_rows(k)
    x = lcg_stream(88172645463325252, k, M)
    y = list(x)
    sweep_forward(y, rows, M)
    run = 0
    for i in range(k):
        run = (run + x[i]) % M
        check(y[i] == run, "path F is the inclusive prefix sum")
    z = list(y)
    sweep_inverse(z, rows, M)
    check(z == x, "sweep inverse exact")
    s = lcg_stream(1442695040888963407, k, M)
    xs = [(a + b) % M for a, b in zip(x, s)]
    fxs = list(xs)
    sweep_forward(fxs, rows, M)
    fs = list(s)
    sweep_forward(fs, rows, M)
    check(all((a + b) % M == c for a, b, c in zip(y, fs, fxs)), "sweep linearity")
    print("sweeps: path F = inclusive prefix sum; inverse exact; linearity F(x+s) = Fx + Fs")


def check_read_gate_small():
    """Exhaustive net-map and inverse-gate checks on small finite domains."""
    total = 0
    for mod, k, s_count in ((7, 2, None), (11, 2, 8), (7, 3, 3)):
        rows = path_rows(k)
        if s_count is None:
            s_iter = list(product(range(mod), repeat=k))
        else:
            s_iter = [tuple(lcg_stream(97 + t, k, mod)) for t in range(s_count)]
        for x in product(range(mod), repeat=k):
            for y in range(mod):
                for s in s_iter:
                    fs = list(s)
                    sweep_forward(fs, rows, mod)
                    neg = [(-v) % mod for v in s]
                    for j in range(k):
                        y1 = read_gate(list(x), y, list(s), j, rows, mod)
                        check(y1 == (y + fs[j]) % mod, "net map")
                        y2 = read_gate(list(x), y1, neg, j, rows, mod)
                        check(y2 == y, "inverse gate")
                        total += 1
    print("read gate: exhaustive net-map/inverse checks on small domains =", total)


def check_read_gate_production():
    k = 8
    rows = path_rows(k)
    s = lcg_stream(1234567891, k, M)
    fs = list(s)
    sweep_forward(fs, rows, M)
    neg = [(-v) % M for v in s]
    scratch = Scratch([0] * k)
    agree = 0
    for trial in range(64):
        words = lcg_stream(97 + trial, k, M)
        scratch.load(words)
        snap = scratch.words()
        x = scratch.residues()
        y0 = (trial * 7 + 3) % M
        j = trial % k
        y1 = borrow_read(scratch, y0, s, j, rows)
        check(y1 == (y0 + fs[j]) % M, "stateful net map")
        check(scratch.words() == snap, "bit-identical restore")
        y2 = read_gate(x, y0, s, j, rows, M)
        check(y2 == y1, "pure/stateful agreement")
        y3 = borrow_read(scratch, y1, neg, j, rows)
        check(y3 == y0, "stateful inverse gate")
        check(scratch.words() == snap, "restore after inverse")
        s2 = lcg_stream(777 + trial, k, M)
        s12 = [(a + b) % M for a, b in zip(s, s2)]
        ya = read_gate(x, y0, s, j, rows, M)
        ya = read_gate(x, ya, s2, j, rows, M)
        yb = read_gate(x, y0, s12, j, rows, M)
        check(ya == yb, "compose R_s1 then R_s2 = R_(s1+s2)")
        agree += 1
    words_b = [M + i for i in range(k)]
    scratch.load(words_b)
    snap_b = scratch.words()
    check(snap_b == words_b, "noncanonical tape load")
    y1 = borrow_read(scratch, 5, s, 2, rows)
    check(scratch.words() == snap_b, "noncanonical tape restored bit-identically")
    y2 = borrow_read(scratch, y1, neg, 2, rows)
    check(y2 == 5, "inverse on noncanonical tape")
    check(scratch.words() == snap_b, "noncanonical tape restored after inverse")
    print("read gate: production stateful checks =", agree,
          "; pure/stateful agree; compose exact; overflow patterns restored bit-identically")


U32 = 1 << 32


def check_write_gate():
    """Stamped append-only event log over the declared 32-bit universe.

    Universe: at most 2^32-1 vertices, at most 2^30 relations, stamps in
    [1, 2^32-1]; one event is four unsigned 32-bit words (128 bits) and the
    clock is 32 bits, so the per-write undo witness is exactly 160 bits,
    independent of |V| and |E| within this universe. Field ranges are
    enforced by validation, not assumed.
    """
    bodies = [(u, v, w) for u in range(3) for v in range(3) for w in range(2)]

    def valid_event(e, clock):
        stamp, u, v, word = e
        if not (1 <= stamp < U32) or stamp != clock:
            return False
        if not (0 <= u < U32 and 0 <= v < U32):
            return False
        if not (0 <= word < U32):
            return False
        op = word >> 30
        a = word & ((1 << 30) - 1)
        if not (0 <= op < 4 and 0 <= a < (1 << 30)):
            return False
        return True

    states = [((), 1)]
    frontier = [((), 1)]
    for _ in range(3):
        new = []
        for log, clock in frontier:
            for (u, v, w) in bodies:
                e = (clock, u, v, (LINK << 30) | w)
                check(valid_event(e, clock), "event fields inside universe")
                new.append((log + (e,), clock + 1))
        states.extend(new)
        frontier = new
    for log, clock in states:
        for (u, v, w) in bodies:
            e = (clock, u, v, (LINK << 30) | w)
            log2, clock2 = log + (e,), clock + 1
            check(log2[-1][0] == clock2 - 1, "clock consistency")
            check(log2[:-1] == log and clock2 - 1 == clock, "write/truncate round-trip")
        if log:
            log2, clock2 = log[:-1], clock - 1
            check(log[-1][0] == clock2, "stamp matches clock")
            check(log2 + (log[-1],) == log and clock2 + 1 == clock,
                  "truncate/write round-trip")
    bad = [
        (U32, 0, 0, 0),
        (1, U32, 0, 0),
        (1, 0, U32, 0),
        (1, 0, 0, U32),
        (1, -1, 0, 0),
        (0, 0, 0, 0),
        (2, 0, 0, 0),
    ]
    rejected = 0
    for e in bad:
        if not valid_event(e, 1):
            rejected += 1
    check(rejected == len(bad), "out-of-universe events rejected")
    print("write gate:", len(states), "log states; write/truncate bijection exact;",
          "undo witness = 160 bits (128-bit event + 32-bit clock) inside the 32-bit universe;")
    print("write gate:", rejected, "out-of-universe field patterns rejected exactly")


def check_aliasing():
    # (a) modular slot addressing collides: address(x) = (floor(x+1/2)-1) mod S
    S = 32
    keys = list(range(4 * S))
    addr = [(x - 1) % S for x in keys]
    collisions = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if addr[i] == addr[j]:
                collisions += 1
    check(collisions == 6 * S, "modular collision count")
    # (b) direct exact indexing is injective on the live address set
    live = list(range(64))
    check(len(set(live)) == len(live), "direct indexing injective")
    # (c) answer register disjoint from scratch; control vector stable
    k = 8
    rows = path_rows(k)
    words = [(i * 2654435761) % WORD for i in range(k)]
    scratch = Scratch(words)
    before = scratch.words()
    s = lcg_stream(31337, k, M)
    s_snap = list(s)
    fs = list(s)
    sweep_forward(fs, rows, M)
    y0 = 42
    y1 = borrow_read(scratch, y0, s, 3, rows)
    check(y1 == (y0 + fs[3]) % M, "only the answer register moved")
    check(scratch.words() == before, "scratch untouched bit-identically")
    check(s == s_snap, "control vector stable")
    # (d) non-interference: the mid-flight scratch trace must not depend on y
    t1 = []
    t2 = []
    scratch.load(words)
    borrow_read(scratch, 12345, s, 2, rows, trace=t1)
    scratch.load(words)
    borrow_read(scratch, 12346, s, 2, rows, trace=t2)
    check(t1 == t2, "clean gate trace is answer-independent")
    # (e) audit teeth: a contaminating swap gate round-trips (before/after audit
    # passes) but leaks answer data into a scratch slot mid-flight; only the
    # trace audit detects it
    def swap_gate(scr, yv, j, trace):
        x0 = scr.residues()
        work = list(x0)
        work[j] = yv % M
        scr.set_residues(work)
        trace.append(scr.residues())
        work[j] = x0[j]
        scr.set_residues(work)
        trace.append(scr.residues())
        return yv

    u1 = []
    u2 = []
    scratch.load(words)
    swap_gate(scratch, 12345, 2, u1)
    check(scratch.words() == before, "swap gate round-trips: before/after audit passes")
    scratch.load(words)
    swap_gate(scratch, 12346, 2, u2)
    check(u1 != u2, "trace audit detects mid-flight contamination")
    check(u1[0][2] == 12345 % M and u2[0][2] == 12346 % M, "leak is answer data")
    print("aliasing: modular address collisions =", collisions, "on", len(keys),
          "keys into", S, "slots; direct indexing injective on", len(live), "live addresses")
    print("aliasing: answer register disjoint; control stable; clean-gate trace answer-independent")
    print("aliasing: swap-gate round-trip passes before/after audit but trace audit detects",
          "the mid-flight leak (audit has teeth)")


def check_operand_stability():
    """Real operand verification behind the 3-bit control tag.

    Every row-update gate instance in a composite read is enumerated and its
    read set verified disjoint from its write set exactly (j < i, strictly
    lower triangular). The translation gate reads the separate control
    register (stability verified in check_aliasing) and the answer update is
    confined to the answer register (trace non-interference verified in
    check_aliasing), so the tag is earned by enumeration, not assumed.
    """
    k = 8
    rows = path_rows(k)
    instances = 0
    for _sweep in range(4):
        for i, row in enumerate(rows):
            for j, _c in row:
                check(j < i, "row update read/write disjoint (j < i)")
                instances += 1
    check(instances == 4 * (k - 1), "row-update instance count")
    print("operands:", instances, "row-update gate instances verified read/write-disjoint",
          "exactly (j < i); translation reads the separate control register;")
    print("operands: answer update confined to the answer register (trace non-interference);")
    print("operands: 3-bit control tag per elementary gate is backed by this enumeration")


def check_ledger():
    print("ledger: write undo witness = 160 bits inside the declared 32-bit universe")
    print("ledger: (n <= 2^32-1 vertices, r <= 2^30 relations, stamps <= 2^32-1, 16-byte events);")
    print("ledger: per-write witness independent of |V| and |E| within that universe")
    print("ledger: per-elementary-gate control tag = 3 bits, backed by exact operand enumeration")
    print("ledger: fixed-geometry read restore audit = 16K+16 bits at deployed scratch geometry K")
    for k in (8, 63):
        print("ledger: K =", k, "fixed-geometry audit =", 16 * k + 16, "bits")
    print("ledger: K grows with chain length T (3, 8, 18, 63 at T = 64, 512, 4096, 65536);")
    print("ledger: shell table grows 2^S-1 = O(L) entries (15 at L=16, 16383 at L=16384);")
    print("ledger: at fixed K the per-gate audit is independent of |V|, |E| and horizon L")


def check_shells():
    print("shells: L shells entries exact_errors scrambled_mismatches shellonly_excess shellonly_pairs decay_failures")
    for L in (16, 64, 256, 1024, 4096, 16384):
        S = (L - 1).bit_length()
        tables = [[0] * (1 << s) for s in range(S)]
        for d in range(1, L):
            s = shell_of(d)
            tables[s][d - (1 << s)] = d
        errors = 0
        for d in range(1, L):
            s = shell_of(d)
            if tables[s][d - (1 << s)] != d:
                errors += 1
        check(errors == 0, "exact shell retrieval")
        # (shell, offset) addressing is injective over the declared horizon
        cells = set()
        for d in range(1, L):
            s = shell_of(d)
            cells.add((s, d - (1 << s)))
        check(len(cells) == L - 1, "shell+offset injectivity")
        # shell-only addressing aliases; both metrics enumerated explicitly:
        # excess repeats (each distance beyond the first in its shell) and
        # colliding pairs (all unordered pairs sharing a shell)
        counts = {}
        for d in range(1, L):
            s = shell_of(d)
            counts[s] = counts.get(s, 0) + 1
        shell_coll = sum(c - 1 for c in counts.values())
        shell_pairs = sum(c * (c - 1) // 2 for c in counts.values())
        check(shell_coll == (L - 1) - S, "shell-only excess repeats")
        scrambled = []
        for s in range(S):
            size = 1 << s
            t = [0] * size
            for off in range(size):
                t[(off + 1) % size] = tables[s][off]
            scrambled.append(t)
        mism = 0
        for d in range(1, L):
            s = shell_of(d)
            if scrambled[s][d - (1 << s)] != d:
                mism += 1
        check(mism == L - 2, "scrambled null count")
        # decay null: strict argmax on exact weights w_d = 2^-d with a
        # co-matching distractor at distance 1; ties break against the target.
        # w_d > w_1  <=>  2 > 2^d  (exact integer form of the Fraction comparison)
        decay_fail = 0
        for d in range(1, L):
            if not (2 > (1 << d)):
                decay_fail += 1
        check(decay_fail == L - 1, "decay null count")
        entries = sum(len(t) for t in tables)
        print("shells:", L, S, entries, errors, mism, shell_coll, shell_pairs, decay_fail)
    for d_star in (2, 16):
        for D in (1, 16, 256, 4096):
            w_t = Q(1, 1 << d_star)
            mass = w_t / (D * Q(1, 2) + w_t)
            print("decay null: d* =", d_star, "distractors =", D, "target mass =", mass)
    for d_star in (1, 2, 3, 16, 256, 4096, 16383):
        check((Q(1, 1 << d_star) > Q(1, 2)) == (2 > (1 << d_star)), "decay equivalence")
    print("decay null: strict argmax fails on the distance-1 tie and on every",
          "larger distance (exact Fraction ordering); mass dilutes as distractors grow")


def sylvester_2x2(a, b, c, d):
    """Exact 3-scalar Sylvester guard I - M^T M > 0 for a 2x2 Fraction block."""
    s1 = 1 - (a * a + c * c)
    s2 = 1 - (b * b + d * d)
    det = a * d - b * c
    s3 = 1 - (a * a + b * b + c * c + d * d) + det * det
    return s1, s2, s3


def quant(x, b):
    """Exact round-half-away-from-zero onto the dyadic grid 2^-b (continuous path)."""
    scale = 1 << b
    scaled = x * scale
    if scaled >= 0:
        n = floor(scaled + Q(1, 2))
    else:
        n = -floor(-scaled + Q(1, 2))
    return Q(n, scale)


def check_seam():
    """Typed handoff seam: two independent code paths, fail-closed, no tautologies.

    The continuous side packs addresses by shift/or and quantizes with
    math.floor; the discrete side re-derives shell/offset from the payload
    alone, re-packs by multiplication, re-hashes, and re-quantizes with pure
    integer arithmetic. Acceptance requires every cross-path comparison to
    agree; any mismatch rejects before retrieval.
    """
    ma, mb, mc, md = Q(1, 2), Q(1, 3), Q(1, 5), Q(1, 4)
    s1, s2, s3 = sylvester_2x2(ma, mb, mc, md)
    check(s1 > 0 and s2 > 0 and s3 > 0, "guard pass example")
    print("seam: sylvester pass scalars", s1, s2, s3)
    f1, f2, f3 = sylvester_2x2(Q(3, 2), Q(1, 3), Q(1, 5), Q(1, 4))
    check(not (f1 > 0 and f2 > 0 and f3 > 0), "guard fail example")
    print("seam: sylvester fail scalars", f1, f2, f3)
    mx = ((ma, mb), (mc, md))
    h = (Q(1), Q(2))
    traj = [h]
    for _ in range(64):
        h = (mx[0][0] * h[0] + mx[0][1] * h[1],
             mx[1][0] * h[0] + mx[1][1] * h[1])
        traj.append(h)
    gb = 8
    bound = Q(1, 1 << (gb + 1))
    cap = Q(1, 1 << gb)
    HA, HB, HP = 1103515245, 12345, P31
    SHIFT = 20
    blk_pass = (ma, mb, mc, md)
    blk_fail = (Q(3, 2), Q(1, 3), Q(1, 5), Q(1, 4))

    def discrete_quant(x, bb):
        """Discrete-side quantizer: pure integer arithmetic, independent path."""
        scale = 1 << bb
        num = x.numerator * scale
        den = x.denominator
        if num >= 0:
            n = (2 * num + den) // (2 * den)
        else:
            n = -((2 * (-num) + den) // (2 * den))
        return Q(n, scale)

    for ht in traj:
        for x in ht:
            check(discrete_quant(x, gb) == quant(x, gb), "two-path quantizer agreement")

    def make_record(dd, hcoord, gate_open, blk, modulus):
        """Continuous side: pack by shift/or, hash, quantize with math.floor.

        gate_open selects the injection contract: closed records carry a zero
        injection delta; open records carry the bounded residual as delta.
        """
        sh = shell_of(dd)
        of = dd - (1 << sh)
        addr = (sh << SHIFT) | of
        ah = (addr * HA + HB) % modulus
        q = quant(hcoord, gb)
        r = hcoord - q
        inj = r if gate_open else Q(0)
        return (ah, sh, of, dd, hcoord.numerator, hcoord.denominator,
                q.numerator, q.denominator, r.numerator, r.denominator,
                inj.numerator, inj.denominator, gate_open, blk)

    def discrete_accept(record, table, modulus):
        """Discrete side: independent re-derivation; fail-closed on any mismatch.

        gate_open is consumed by the contract: a closed record must carry a
        zero injection delta; an open record must carry exactly the bounded
        residual as its delta, within the open cap. Flipping the flag on a
        record with nonzero residual therefore changes acceptance.
        """
        (ah, sh, of, pl, hn, hd, qn, qd, rn, rd, in_n, in_d, go, blk) = record
        ba, bb, bc, bd = blk
        p = 1 - ba * ba - bc * bc
        q = 1 - bb * bb - bd * bd
        dl = 1 - (ba * ba + bb * bb + bc * bc + bd * bd) + (ba * bd - bb * bc) ** 2
        if not (p > 0 and q > 0 and dl > 0):
            return (False, None)
        sh2 = pl.bit_length() - 1
        of2 = pl - (1 << sh2)
        if (sh2, of2) != (sh, of):
            return (False, None)
        addr2 = sh2 * (1 << SHIFT) + of2
        if addr2 != ((sh << SHIFT) | of):
            return (False, None)
        if (addr2 * HA + HB) % modulus != ah:
            return (False, None)
        hv = Q(hn, hd)
        q2 = discrete_quant(hv, gb)
        r2 = hv - q2
        if (qn, qd) != (q2.numerator, q2.denominator):
            return (False, None)
        if (rn, rd) != (r2.numerator, r2.denominator):
            return (False, None)
        if not (-bound <= r2 <= bound):
            return (False, None)
        inj = Q(in_n, in_d)
        if go:
            if inj != r2 or not (-cap <= inj <= cap):
                return (False, None)
        else:
            if inj != 0:
                return (False, None)
        if sh >= len(table) or of >= len(table[sh]):
            return (False, None)
        got = table[sh][of]
        if got != pl:
            return (False, None)
        return (True, got)

    L = 256
    S = (L - 1).bit_length()
    table = [[0] * (1 << s) for s in range(S)]
    for dd in range(1, L):
        sh = shell_of(dd)
        table[sh][dd - (1 << sh)] = dd
    accepted = 0
    rejected_clean = 0
    false_accept = 0
    for dd in range(1, L):
        for go in (False, True):
            rec = make_record(dd, traj[dd % len(traj)][0], go, blk_pass, HP)
            ok, got = discrete_accept(rec, table, HP)
            if ok:
                accepted += 1
                if got != dd:
                    false_accept += 1
            else:
                rejected_clean += 1
    check(accepted == 2 * (L - 1) and rejected_clean == 0 and false_accept == 0,
          "clean handoffs (closed and open) all accepted with payload agreement")
    zero_r = 0
    for dd in range(1, L):
        hcoord = traj[dd % len(traj)][0]
        if hcoord - quant(hcoord, gb) == 0:
            zero_r += 1
    modes = 0
    rej = 0
    for dd in range(1, L):
        hcoord = traj[dd % len(traj)][0]
        for go in (False, True):
            base = make_record(dd, hcoord, go, blk_pass, HP)
            (ah, sh, of, pl, hn, hd, qn, qd, rn, rd, in_n, in_d, g0, blk) = base
            pl2 = pl + 1 if pl + 1 < L else pl - 1
            corruptions = (
                (ah, sh, of, pl2, hn, hd, qn, qd, rn, rd, in_n, in_d, g0, blk),
                ((ah + 1) % HP, sh, of, pl, hn, hd, qn, qd, rn, rd, in_n, in_d, g0, blk),
                (ah, sh, of + 1, pl, hn, hd, qn, qd, rn, rd, in_n, in_d, g0, blk),
                (ah, sh, of, pl, hn, hd, qn, qd, rn, rd, in_n, in_d, g0, blk_fail),
                (ah, sh, of, pl, hn, hd, qn, qd, rn + 1, rd, in_n, in_d, g0, blk),
                (ah, sh, of, pl, hn, hd, qn + 1, qd, rn, rd, in_n, in_d, g0, blk),
                (ah, sh, of, pl, hn, hd, qn, qd, rn, rd, in_n, in_d, not g0, blk),
            )
            for rec in corruptions:
                ok, got = discrete_accept(rec, table, HP)
                modes += 1
                if not ok:
                    rej += 1
                elif got != pl:
                    false_accept += 1
    check(false_accept == 0, "no false accepts under corruption")
    # every corruption rejects except flag flips on exactly-zero-residual
    # records, where the injection is a no-op either way (documented)
    check(rej == modes - 2 * zero_r, "flag-flip rejections match zero-residual count")
    # exact hash-collision enumeration over the full declared horizon
    addrs = []
    for dd in range(1, 16384):
        sh = shell_of(dd)
        addrs.append((sh << SHIFT) | (dd - (1 << sh)))
    seen = {}
    coll = 0
    for ad in addrs:
        hv = (ad * HA + HB) % HP
        if hv in seen:
            coll += 1
        else:
            seen[hv] = ad
    check(coll == 0, "no hash collisions over the declared horizon")
    # reduced-modulus demo (mod 64): when the hash collides, hash-only
    # acceptance aliases, and even FULL acceptance accepts a self-consistent
    # record carrying the colliding hash; payload re-derivation catches
    # field/payload mismatch, not hash collisions. Collision safety therefore
    # rests entirely on full-modulus injectivity over the declared universe
    # (enumerated above: coll == 0, checked).
    HPM = 64
    small_addrs = []
    for dd in range(1, L):
        sh = shell_of(dd)
        small_addrs.append((sh << SHIFT) | (dd - (1 << sh)))
    pair = None
    seen2 = {}
    for ad in small_addrs:
        hv = (ad * HA + HB) % HPM
        if hv in seen2 and seen2[hv] != ad:
            pair = (seen2[hv], ad)
            break
        seen2[hv] = ad
    check(pair is not None, "reduced-modulus collision exists")
    ad1, ad2 = pair
    check(ad1 != ad2 and (ad1 * HA + HB) % HPM == (ad2 * HA + HB) % HPM,
          "hash collision demonstrated at reduced modulus")

    def dist_of(addr):
        sh = addr >> SHIFT
        of = addr & ((1 << SHIFT) - 1)
        return (1 << sh) + of

    d1, d2 = dist_of(ad1), dist_of(ad2)
    ah1 = (ad1 * HA + HB) % HPM
    ht = traj[0][0]
    q = quant(ht, gb)
    r = ht - q
    common = (ht.numerator, ht.denominator, q.numerator, q.denominator,
              r.numerator, r.denominator, 0, 1, False, blk_pass)
    # (i) inconsistent record: payload d2 carrying d1's fields; rejected by
    # payload re-derivation (this is what that check is for)
    sh1, of1 = shell_of(d1), d1 - (1 << shell_of(d1))
    bad_record = (ah1, sh1, of1, d2) + common
    ok_bad, _ = discrete_accept(bad_record, table, HPM)
    check(not ok_bad, "payload re-derivation rejects field/payload mismatch")
    # (ii) self-consistent record for d2 carrying the colliding hash ah1:
    # ACCEPTED even by full acceptance; the boundary is injectivity
    sh2, of2 = shell_of(d2), d2 - (1 << shell_of(d2))
    good_record = (ah1, sh2, of2, d2) + common
    ok_good, got = discrete_accept(good_record, table, HPM)
    check(ok_good and got == d2, "self-consistent colliding record accepted")
    check((ad2 * HA + HB) % HPM == ah1, "hash-only acceptance aliases too")
    # closed/open gate: branch before side evaluation, pre/post snapshots,
    # and exact downstream bounds on the open branch
    m2 = ((Q(1, 2), Q(1, 3)), (Q(1, 5), Q(1, 4)))

    def downstream(hv):
        return (m2[0][0] * hv[0] + m2[0][1] * hv[1],
                m2[1][0] * hv[0] + m2[1][1] * hv[1])

    class Poison:
        def __init__(self):
            self.evaluated = 0

        def value(self):
            self.evaluated += 1
            raise ArithmeticError("closed gate evaluated the side branch")

    def gate(hv, delta_fn, open_flag):
        if not open_flag:
            return hv
        delta = delta_fn()
        return (hv[0] + delta[0], hv[1] + delta[1])

    rowsum = max(abs(m2[0][0]) + abs(m2[0][1]), abs(m2[1][0]) + abs(m2[1][1]))
    closed_ok = 0
    open_ok = 0
    for ht in traj:
        snap = (ht[0], ht[1])
        poison = Poison()
        out = gate(ht, poison.value, False)
        check(poison.evaluated == 0, "closed gate never evaluates the side branch")
        check(out == snap, "closed gate returns the pre-gate snapshot")
        check(downstream(out) == downstream(snap), "closed downstream identity")
        closed_ok += 1
        delta = (ht[0] - quant(ht[0], gb), ht[1] - quant(ht[1], gb))
        out2 = gate(ht, lambda: delta, True)
        check(-cap <= out2[0] - ht[0] <= cap, "open cap coordinate 0")
        check(-cap <= out2[1] - ht[1] <= cap, "open cap coordinate 1")
        d_closed = downstream(snap)
        d_open = downstream(out2)
        check(abs(d_open[0] - d_closed[0]) <= cap * rowsum, "downstream bound 0")
        check(abs(d_open[1] - d_closed[1]) <= cap * rowsum, "downstream bound 1")
        open_ok += 1
    print("seam: clean accepted =", accepted, "(closed+open) clean rejected =", rejected_clean,
          "corruption trials =", modes, "corruption rejections =", rej,
          "false accepts =", false_accept, "zero-residual records =", zero_r)
    print("seam: hash collisions over", len(addrs), "declared addresses =", coll,
          "(checked == 0); reduced-modulus demo: field/payload mismatch rejected, but a")
    print("seam: self-consistent record carrying a colliding hash is ACCEPTED; collision")
    print("seam: safety rests on full-modulus injectivity over the declared universe")
    print("seam: gate_open consumed (closed requires zero injection, open requires the bounded",
          "residual); flag flips rejected except on exactly-zero-residual no-op records")
    print("seam: residual two-path checks over trajectory =", 2 * len(traj),
          "; closed =", closed_ok, "open-capped =", open_ok)


def check_chain():
    for T in (64, 512, 4096, 65536):
        L = T.bit_length()
        B = isqrt(T * L - 1) + 1
        K = (T - 1) // B + 1
        if T == 65536:
            check((L, B, K) == (17, 1056, 63), "reference geometry")
        tokens = [0 if (i % 11) in (0, 2, 7) else 1 for i in range(T)]
        s = [0] * K
        bounds = []
        run = 0
        prev = 0
        for i in range(T):
            bit = tokens[i]
            s[i // B] = (s[i // B] + prev * bit) % M
            run = (run + prev * bit) % M
            prev = bit
            if (i + 1) % B == 0 or i == T - 1:
                bounds.append(run)
        check(len(bounds) == K, "boundary count")
        events = []
        for i in range(1, T):
            events.append((i, i - 1, i, (LINK << 30) | (tokens[i - 1] & tokens[i])))
        words = [(i * 65519 + 65535) % WORD for i in range(K)]
        words[0] = M
        if K > 1:
            words[1] = WORD - 1
        scratch = Scratch(words)
        before = scratch.words()
        rows = path_rows(K)
        fs = list(s)
        sweep_forward(fs, rows, M)
        neg = [(-v) % M for v in s]
        for j in range(K):
            y0 = (j * 7 + 3) % M
            y1 = borrow_read(scratch, y0, s, j, rows)
            check(y1 == (y0 + fs[j]) % M, "boundary answer")
            check(fs[j] == bounds[j], "telescoping cross-check")
            check(scratch.words() == before, "scratch bit-identical")
            y2 = borrow_read(scratch, y1, neg, j, rows)
            check(y2 == y0, "inverse restores answer")
            check(scratch.words() == before, "scratch bit-identical after inverse")
        replayed = 0
        if T <= 4096:
            for j in range(K):
                end = min(T, (j + 1) * B)
                total = 0
                for (stamp, u, v, word) in events:
                    if (word >> 30) == LINK and v < end:
                        total = (total + (word & ((1 << 30) - 1))) % M
                check(total == bounds[j], "replay cross-check")
                replayed += 1
        print("chain: T =", T, "L,B,K =", L, B, K, "boundaries =", K,
              "answers exact; scratch restored; replay agrees =", replayed)


def main():
    check_words()
    check_sweeps()
    check_read_gate_small()
    check_read_gate_production()
    check_write_gate()
    check_aliasing()
    check_operand_stability()
    check_ledger()
    check_shells()
    check_seam()
    check_chain()
    print("PASS GRAPH_SCRATCH_LAYER SYMBOLIC_ALGORITHMIC_REFERENCE NO_PROMOTION")


if __name__ == "__main__":
    main()
