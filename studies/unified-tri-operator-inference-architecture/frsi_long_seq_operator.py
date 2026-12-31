"""SYMBOLIC_ALGORITHMIC_REFERENCE. NO_PROMOTION.

This module is a symbolic reference for causal attention cost models and
schedule checks. It gives gates, not hidden tensors, starter implementation
or traces behind individual scores. Trial outcomes alone do not identify
causes of zero reward.

Per head, use positive weights exp(score), where the executable specialization
has score = ln(2) times an integer dot product. The recurrence works for any
positive weights. Rational tests do not certify a floating-point implementation,
the 8% relative error gate on prefill and long history, future-logit tolerance
1/100, trained loss tolerance 1/20 nats, 64 GiB total, or full-model timing.
Count scalar operations and logical data words, excluding address/control,
runtime allocation, tensor layout, caching and implementation workspace.
Fraction numerators need variable precision. A logical word is not a byte.
"""
from fractions import Fraction
from itertools import product
from math import comb


def check(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def ceil_div(a, b):
    return (a + b - 1) // b


def tiles(n, b):
    """Return half-open, consecutive query intervals, short interval first."""
    if min(n, b) <= 0:
        raise ValueError("positive length and tile width required")
    for end in range(1 + (n - 1) % b, n + 1, b):
        yield max(0, end - b), end


def counts(n, d, b, history=0):
    """Closed-form bounds for fresh queries, attending also to prior history.

    P legal pairs. Any direct scalar dot-product plus weighted-value DAG
    performs P(2d-1) score operations and Pd+(P-n)d value operations.
    The sum is a floor within this DAG (FMA counts two). Normalizers add
    P-n additions and nd divisions, with P weight evaluations separate.

    A tile keeps Q, value sums and denominators for <= b rows, one K,V
    and two scalar temporaries. This simultaneous layout REQUIRES the
    indicated SRAM data slots and suffices by reusing the dot accumulator
    for the weight and the second temporary for each product. No overlap
    or retention across query tiles. Let C=ceil(n/b), h=history.
    Each tile ending at 1-based index e requires h+e KV loads. In order
    of increasing maxima, the j-th largest maximum >= n-(j-1)b since
    the larger j-1 groups can contain at most (j-1)b queries. This proves
    the read minimum, even over nonconsecutive groups and extra groups.
    Short-first tiling attains it. Inputs are cold, outputs written once,
    input KV storage can be retained by reference. Additional state copies
    and packing, if needed, are extra. score_spill_extra is the traffic
    of a separate write and read of every legal score, absent in mix.

    General weaker floor for arbitrary ordering in the atomic-row model:
    Q,K load as whole rows with no partial reconstruction. Each pair must
    meet at least once. Assign it to the later load at the first meeting.
    At most floor(S/d)-1 opposite rows are present then. Add compulsory
    V reads and output writes. This is not a bound on all legal mixtures.
    """
    if min(n, d, b) <= 0 or history < 0:
        raise ValueError("invalid geometry")
    p = n * history + n * (n + 1) // 2
    c = ceil_div(n, b)
    reads = c * (history + n) - b * comb(c, 2)
    s = min(n, b) * (2 * d + 1) + 2 * d + 2
    qk = max(2 * n + history, ceil_div(p, s // d - 1))
    return dict(pairs=p, core_flops=(4*d - 1)*p - n*d,
                normalizer_ops=p - n + n*d, weights=p,
                sram_slots=s, kv_reads=reads, io_words=2*d*(n + reads),
                atomic_io_floor=d*(qk + 2*n + history),
                naive_io_words=2*d*(n + p), score_spill_extra=2*p)


def mix(q, k, v, state, offset, layer, extra):
    """Per-head reference with immutable explicit state (past K, past V).

    extra is the tile width. No hidden history. For a row, summing pairs
    (w*v,w) is associative and commutative. Divide just once at the end.
    Causality follows from j <= offset+i. A tensor adapter is out of scope.
    This Python representation copies tuple references when appending history.
    """
    past_k, past_v = ((), ()) if state is None else state
    if not q or type(offset) is not int or type(extra) is not int:
        raise ValueError("nonempty queries and integer schedule required")
    n, d = len(q), len(q[0])
    keys, vals = past_k + tuple(k), past_v + tuple(v)
    if not (len(past_k) == len(past_v) == offset and n == len(k) == len(v)
            and d and all(len(x) == d for seq in (q, keys, vals) for x in seq)):
        raise ValueError("inconsistent history or tensor shape")
    if (any(type(x) is not int for seq in (q, keys) for row in seq for x in row)
            or any(type(x) not in (int, Fraction) for row in vals for x in row)):
        raise ValueError("integer query/key and exact values required")
    out = []
    for start, stop in tiles(n, extra):
        sums = [[0]*d for _ in range(stop-start)]
        mass = [0]*(stop-start)
        for j in range(offset + stop):
            for i in range(max(start, j-offset), stop):
                w = sum(a*b for a, b in zip(q[i], keys[j]))
                w = Fraction(2) ** w
                r = i-start
                if j == 0:
                    mass[r] = w
                    for t in range(d):
                        sums[r][t] = vals[j][t]*w
                else:
                    mass[r] += w
                    for t in range(d):
                        sums[r][t] += vals[j][t]*w
        out.extend(tuple(x/den for x in row) for row, den in zip(sums, mass))
    return tuple(out), (keys, vals)


def direct(q, k, v, offset=0):
    """Independent full causal row by clearing the smallest binary exponent."""
    result = []
    for i, row in enumerate(q, offset+1):
        powers = [sum(row[t]*x[t] for t in range(len(row))) for x in k[:i]]
        low = min(powers)
        weights = [1 << (x-low) for x in powers]
        result.append(tuple(Fraction(sum(a*y for a, y in zip(weights, col)),
                                     sum(weights)) for col in zip(*v[:i])))
    return tuple(result)


def grouped(q, k, v):
    """Structured alternative for repeated keys. No similarity threshold.

    Prefix class c stores (sum V, multiplicity). The sum over all members
    factors by distributivity since their weights coincide for every query.
    R_i distinct keys through i need sum_i R_i weight evaluations overall,
    R_n*(2d+1) payload scalars besides indexing and temporaries. Dictionaries,
    widening sums and lookup work are not free. Distinct keys recover P.
    """
    if not q or len(q) != len(k) or len(q) != len(v) or not q[0] or any(
            len(row) != len(q[0]) or any(type(x) is not int for x in row)
            for seq in (q, k, v) for row in seq):
        raise ValueError("aligned integer rows required")
    classes, result, calls = {}, [], 0
    for row, key, val in zip(q, k, v):
        d = len(row)
        counts_v = classes.setdefault(key, [0]*(d+1))
        for i, x in enumerate(val + (1,)):
            counts_v[i] += x
        acc = [0]*(d+1)
        for rep, totals in classes.items():
            w = Fraction(2) ** sum(a*b for a, b in zip(row, rep))
            calls += 1
            for i, x in enumerate(totals):
                acc[i] += w*x
        result.append(tuple(x/acc[-1] for x in acc[:-1]))
    return tuple(result), calls


def streaming_bits(h, d, bits):
    """Lower bound for an exact continuation state, no access to old inputs.

    Fix keys j*e1 for j=0..h-1. Each value coordinate carries bits independent
    bits. From the same state test h possible single-token continuations with
    query i*e1 (i=0..h-1), new key/value zero. Multiply each output by its
    known denominator. This evaluates each value polynomial of degree <h
    at the h distinct nodes 2**i. Two different histories cannot agree on
    all probes by the polynomial root bound. A fixed-size state thus needs
    h*d*bits bits in the worst case. Query/key magnitudes are unrestricted.
    This does not preclude approximation or history on an external tape.
    """
    if min(h, d, bits) < 1:
        raise ValueError("positive dimensions required")
    return h*d*bits


def reservation(row, q, bpt):
    """Incremental reservation, including release on a completing action."""
    _, p, g, r, _, current, _ = row
    if not 1 <= q <= r-g:
        raise ValueError("quantum out of range")
    s = q - int(g+q == r)
    return max(0, (p+g+s-1)*bpt - current) if s else 0


def plan(now, ready, busy, free_bytes, bytes_per_token):
    """Event-driven policy sketch. Complete equal-length waves when possible.

    Started work first, then locality and longest remaining causal work.
    For each row choose the largest fitting quantum, then admit compatible
    peers. Sequential debits share one reservation pool. No future arrivals
    assumed. Purely symbolic, no runtime policy subset or time guarantee.
    """
    selected, actions = [], []
    for worker in (0, 1):
        if busy[worker]:
            continue
        choices = []
        for row in ready:
            i, p, g, r, owner, size, arrival = row
            if i in selected:
                continue
            q = r-g
            while q and reservation(row, q, bytes_per_token) > free_bytes:
                q -= 1
            if q:
                cost = size if g and owner != worker else 0
                work = (p+r-1)*(p+r) - ((p+g-1)*(p+g) if g else 0)
                choices.append((int(g == 0), cost, -work, arrival, i, q, row))
        if not choices:
            continue
        choices.sort()
        quantum = choices[0][5]
        ids = []
        batch = None
        for _, _, _, _, i, limit, row in choices:
            p, g = row[1], row[2]
            key = (int(g != 0), p+g-1 if g else p)
            if limit < quantum or (ids and batch != key):
                continue
            debit = reservation(row, quantum, bytes_per_token)
            if debit <= free_bytes:
                batch = key
                ids.append(i)
                selected.append(i)
                free_bytes -= debit
                if len(ids) == 8:
                    break
        actions.append((worker, ids, quantum))
    if ready and not actions and not any(busy):
        raise ValueError("no feasible dispatch under reservation cap")
    return actions


def audit(ready, busy, free, bpt, actions):
    """Check simultaneous feasibility, actual transfer bytes and pair work.

    With unique uncompressed ownership, moving a retained row requires at
    least its entire KV payload under the stated copy rule. A local action
    attains zero. Ignore transfer buffers only in the persistent pool.
    """
    rows = {r[0]: r for r in ready}
    workers = set()
    extra = moved = 0
    loads = [0, 0]
    check(actions or not ready or any(busy), "both idle")
    for worker, ids, q in actions:
        check(worker in (0, 1) and not busy[worker] and worker not in workers, "worker")
        workers.add(worker)
        check(1 <= len(ids) <= 8 and type(q) is int and q > 0, "batch")
        keys = set()
        for i in ids:
            _, p, g, r, owner, size, _ = rows.pop(i)
            check(g+q <= r, "overrun")
            keys.add((g == 0, p+g-1 if g else p))
            peak = size
            for t in range(g+1, g+q+1):
                if t < r:
                    peak = max(peak, (p+t-1)*bpt)
                loads[worker] += p*(p+1)//2 if t == 1 else p+t-1
            extra += peak-size
            if g and worker != owner:
                moved += (p+g-1)*bpt
        check(len(keys) == 1, "inhomogeneous")
    check(extra <= free, "reservation exceeded")
    return extra, moved, tuple(loads)


def schedule_witness():
    """Static relaxation of the 24 requests, ignoring release times.

    With additive causal pair cost per worker, each row costs
    triangle(p+r-1). The makespan is >= ceil(total/2). Split each group
    of four equally across workers to attain it with no transfers. Assumed
    bytes/token only. This is a work certificate, not a latency prediction.
    """
    cap, bpt = 2 << 30, 1 << 16
    total = peak = 0
    for p, r in product((512, 2048, 4096), (16, 32)):
        rows = [(i, p, 0, r, -1, 0, 0) for i in range(4)]
        balanced = [(0, [0, 1], r), (1, [2, 3], r)]
        debit, moved, loads = audit(rows, (False, False), cap, bpt, balanced)
        check(debit == 4*(p+r-2)*bpt and moved == 0, "cohort")
        check(loads[0] == loads[1] == 2*comb(p+r, 2), "balance")
        total += sum(loads)
        peak = max(peak, debit)
    # Actual policy checks with waiting, migration, mixed stages and quanta.
    rows = [(i, 512, g, 16, i%2 if g else -1, (511+g)*bpt if g else 0, i)
            for i, g in enumerate((0, 0, 1, 1, 4, 4, 15, 15, 0, 0, 0))]
    for busy in product((False, True), repeat=2):
        for free in (0, bpt, 7*bpt, 512*bpt, cap-sum(r[5] for r in rows)):
            actions = plan(11, rows, busy, free, bpt)
            audit(rows, busy, free, bpt, actions)
    forced = plan(11, [rows[2]], (True, False), bpt, bpt)
    check(audit([rows[2]], (True, False), bpt, bpt, forced)[:2] ==
          (bpt, 512*bpt), "forced transfer")
    return total//2, peak


def verify():
    for n in range(1, 10):
        for b in range(1, n+2):
            # Enumerate all contiguous cuts, independently of the formula.
            ends = [[j for j in range(1, n) if mask >> (j-1) & 1] + [n]
                    for mask in range(1 << (n-1))]
            best = min(sum(e) for e in ends
                       if all(y-x <= b for x, y in zip([0]+e, e)))
            c = counts(n, 3, b)
            check(best == c["kv_reads"] == sum(j for _, j in tiles(n, b)), "reads")
            check(c["atomic_io_floor"] <= c["io_words"] <= c["naive_io_words"], "IO")
    q = tuple((i%3-1, 2-i%5) for i in range(13))
    k = tuple((i%2, i%3-1) for i in range(13))
    v = tuple((2*i-1, 3-i) for i in range(13))
    expected = direct(q, k, v)
    check(grouped(q, k, v) == (expected, 63), "key classes")
    unique = tuple((i, -1) for i in range(len(k)))
    check(grouped(q, unique, v) == (direct(q, unique, v), 91), "distinct keys")
    for b in (1, 2, 5, 13, 14):
        check(mix(q, k, v, None, 0, 0, b)[0] == expected, 'full prefill')
        for i in range(1, len(q)):
            a, state = mix(q[:i], k[:i], v[:i], None, 0, 0, b)
            z, state = mix(q[i:], k[i:], v[i:], state, i, 0, b)
            check(a+z == expected and state == (k, v), "causality or carried state")
    h = 16384
    past = tuple((x*ceil_div(h, len(x)))[:h] for x in (k, v))
    result, _ = mix(q[:1], k[:1], v[:1], past, h, 0, 1)
    check(result == direct(q[:1], past[0]+k[:1], past[1]+v[:1], h), "long history")
    keys = ((0,), (1,), (2,), (0,))
    signatures = set()
    for xs in product(range(4), repeat=3):
        vals = tuple((x,) for x in xs) + ((0,),)
        signatures.add(tuple(direct(((i,),), keys, vals, 3)[0][0] for i in range(3)))
    check(len(signatures) == 1 << streaming_bits(3, 1, 2), "distinct histories")
    check(direct(((1,),), keys, ((1,), (0,), (0,), (0,)), 3) !=
          direct(((1,),), keys, ((0,), (1,), (0,), (0,)), 3), "pool collision")
    print("SYMBOLIC_ALGORITHMIC_REFERENCE NO_PROMOTION")
    print("per head, illustrative d=64 B=128, no history")
    for n in (2048, 4096, 8192, 16384):
        print(n, counts(n, 64, 128))
    print("exact_history_bits_floor h=16384 d=64 b=8", streaming_bits(h, 64, 8))
    print("static_half_work_pairs peak_reserved_bytes bpt=65536", *schedule_witness())
    print("PASS causal tiles, grouped keys, history probes, reservations, dispatch")


if __name__ == "__main__":
    verify()
