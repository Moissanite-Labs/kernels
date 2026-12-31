"""Exact witnesses for conditional barriers and a sufficient separation.

Fix a visible observation. Consider a Cartesian family inside that fiber
with 2**m different late-answer vectors, 2**a recoverable hidden choices
and M**k independently initialized dirty tapes required back verbatim.
If B other bits survive and no input can be reread, each state determines
at most one such triple. Hence 2**B >= 2**(m+a) M**k is necessary. An
enumeration index suffices in the pure storage model. If hidden choices
are irrelevant, drop them. If the tapes are already separate, count their
bits there. The product requires independence, not three counts of the
same information. A small contraction need not be many-to-one.

A closed control-flow gate leaves the entire frozen computation unchanged.
On the side, write block offsets s in an additive ring. For an acyclic
predecessor matrix A in topological order, U=(I-A)^(-1) is a product of
unit triangular shears since A is strictly lower triangular. Add
[U(x+s)]_j - [Ux]_j to the answer, undoing each sweep and the translation.
This is [Us]_j for every dirty x. It is the linear finite-difference
special case of catalytic borrowing. No inversion of an overwrite or
low-precision shear is assumed. See the companion engine for the circuit.
"""

from fractions import Fraction as Q
from itertools import product
from math import isqrt


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def wall(b, seed):
    """First strict-argmax tie, counting distractors only, and linear share.

    Low b bits commute with reducing the recurrence modulo 2**64. Starting
    modulo 2 the step toggles. If f**(2**j)(x)-x has valuation j, doubling
    the iterate multiplies the displacement by 1+A**(2**j), congruent to
    2 modulo 4. Thus the period doubles at every lift, and the first cycle
    contains every residue once. This is a deterministic stress sequence.
    """
    if type(b) is not int or not 1 <= b <= 16 or type(seed) is not int:
        raise ValueError("expected an integer width in 1..16 and integer seed")
    size = 1 << b
    x = x0 = (0xB17 + 131*b + 7919*seed) % size
    first = total = 0
    for i in range(1, size + 1):
        x = (6364136223846793005*x + 1442695040888963407) % size
        total += x
        if x == size - 1:
            check(first == 0, "duplicate saturation")
            first = i
    check(first and x == x0 and 2*total == size*(size-1), "full period")
    return first, Q(size-1, size-1 + (65536//size)*total)


def pool(n, b, bit):
    """Matched complementary value pair with weights 16 and 1, ties up."""
    return ((1 << (b+1))*(1 + 15*bit) + n + 15) // (2*(n + 15))


def retrieval():
    medians = []
    for b in (2, 4, 8, 12, 16):
        rows = [wall(b, j) for j in range(1, 9)]
        check(all(s == Q(1, 32769) for _, s in rows), "linear share")
        hits = sorted(n for n, _ in rows)
        midpoint = Q(hits[3] + hits[4], 2)
        medians.append(midpoint // 1)
        print("b", b, "tie_indices", *hits, "midpoint", midpoint,
              "floor", medians[-1])
    check(medians == [2, 5, 153, 2068, 20651], "strict argmax")
    for b in range(1, 17):
        # Once the larger value rounds to zero, so does the smaller.
        first = (32 << b) - 14
        check([pool(first-1, b, i) for i in (0, 1)] == [0, 1] and
              [pool(first, b, i) for i in (0, 1)] == [0, 0], "pool")
    print("linear_share_at_65536", Q(1, 32769), "b8_pool_first", 8178)


def fiber_bits(m, a, modulus, k):
    if any(type(x) is not int or x < 0 for x in (m, a, modulus, k)) or modulus < 2:
        raise ValueError("invalid fiber dimensions")
    return m + a + (modulus**k - 1).bit_length()


def joint():
    # Exact mixed-radix packing within the fixed observation. The answer
    # vector consists of the m independent final writes to m binary keys.
    m, a, modulus, k = 5, 2, 3, 3
    bits = fiber_bits(m, a, modulus, k)
    states = set()
    for x, hidden, tape in product(range(1 << m), range(1 << a),
                                   product(range(modulus), repeat=k)):
        code = (x << a) | hidden
        for t in tape:
            code = code*modulus + t
        states.add(code)
        for t in reversed(tape):
            code, digit = divmod(code, modulus)
            check(t == digit, "dirty digit")
        check(divmod(code, 1 << a) == (x, hidden), "query or kernel bit")
    check(len(states) == (1 << (m+a))*modulus**k and
          1 << (bits-1) < len(states) <= 1 << bits, "capacity")
    print("fiber", len(states), "minimum_bits", bits, "one_bit_short_ceiling",
          Q(1 << (bits-1), len(states)))


def observer():
    # A has two identical (1,1) rows. A+ has all entries 1/4.
    for s in ((3, 1), (2, 2), (1, 3)):
        measurements = (sum(s),) * 2
        p = (Q(sum(measurements), 4),) * 2
        residual = tuple(x-y for x, y in zip(s, p))
        check(p == (2, 2) and sum(residual) == 0 and
              sum(x*x for x in residual) == 2*(s[0]-2)**2, "nullspace")
    for b, expected in ((0, 3), (Q(1, 2), 13), (Q(9, 10), 381),
                        (Q(99, 100), 39801)):
        # Invert A=((1,1),(1,b)). Squared Frobenius norm equals
        # tr((A^T A)^(-1)), the gain for isotropic unit covariance.
        rows = tuple(tuple(Q(x, b-1) for x in row)
                     for row in ((b, -1), (-1, 1)))
        check(tuple((r+s, r+b*s) for r, s in rows) == ((1, 0), (0, 1)),
              "left inverse")
        check(sum(v*v for row in rows for v in row) == expected, "gain")
    print("projection", (3, 1), "recovered", (2, 2), "residual_squared", 2,
          "inverse_gains", 3, 13, 381, 39801)


def round_trip(b, h):
    """Borrow a word initially 2. Restore via the mathematical inverse.

    On the binade [1,2], store 1+r/2**b. Rounding (1+x)/2 once to the
    nearest grid point, ties upward, gives r <- ceil(r/2). The inverse
    2*x-1 doubles r. Thus r stays stuck at 1 after b forward steps.
    Inverse arithmetic is exact, with sufficient exponent range. Even the
    inverse values above 2 are representable (1 + a power of two for the
    tested h <= 2*b). For greater h the exact inverse is a diagnostic.
    """
    if any(type(i) is not int or i < 0 for i in (b, h)):
        raise ValueError("invalid precision or depth")
    r = 1 << b
    for _ in range(h):
        r = (r+1)//2
    for _ in range(h):
        r *= 2
    return Q(r, 1 << b) - 1


def catalytic_null(b, h):
    """Nearest-even failure in a linear catalytic read, with no tie-up rule.

    U doubles a predecessor at each of h levels. Only word zero is dirty,
    initially one. Deposit eps = half an ulp at one, run the exact sweeps,
    and subtract the deposit to restore. One rounded deposit is sufficient
    to spoil both the answer and the tape. All doubling and the final
    subtraction are representable given exponent range [-b-1, h].
    """
    eps = Q(1, 2 << b)
    old = Q(1)
    word = Q(round((old+eps)*(1 << b)), 1 << b)
    reference, before, after = eps, old, word
    for _ in range(h):
        reference *= 2
        before *= 2
        after *= 2
    return reference - (after-before), old - (word-eps)


def precision():
    for b in range(1, 33):
        for h in range(2*b + 1):
            check(round_trip(b, h) == (1 << max(h-b, 0))-1, "cliff")
            check(catalytic_null(b, h) == (Q(1 << h, 2 << b), Q(1, 2 << b)),
                  "nearest-even catalytic read")
            # Exact reference and a second arm with nearest-even tie at 1.
            # Nearest-even loses the last bit here, then sticks at 1.
            even = 1 << b
            for _ in range(h):
                even = round(Q(even, 2))
            check(Q(even << h, 1 << b)-1 == -(h > b), "tie control")
    error, damage = catalytic_null(8, 16)
    print("nearest_even_h16_b8_answer_error", error, "tape_damage", damage)
    print("b8_depths", 8, 9, 12, 16, "restoration_errors",
          *(round_trip(8, h) for h in (8, 9, 12, 16)), "ties_even_after_8", -1)


def space():
    # B=ceil(sqrt(T L)), K=ceil(T/B). K L <= B + L <= 2B.
    # One bit per tile position, a constant number of fields and addresses
    # per block, and fixed many counters suffice for a blocked linear DAG.
    for t in range(1, 65537):
        length = t.bit_length()
        block = isqrt(t*length-1)+1
        count = (t+block-1)//block
        check((block-1)**2 < t*length <= block**2 and
              count*length <= block+length <= 2*block, "balanced blocks")
    print("space_inequality_checked_through", 65536, "B", block, "K", count)


if __name__ == "__main__":
    retrieval()
    joint()
    observer()
    precision()
    space()
    print("PASS SYMBOLIC_ALGORITHMIC_REFERENCE NO_PROMOTION")
