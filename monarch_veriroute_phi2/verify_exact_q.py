#!/usr/bin/env python3
"""Independent integer and rational certificates. No kernels or model required."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod


def require(condition, reason):
    if not condition:
        raise ArithmeticError(reason)


def walsh_gram(width):
    """The bit in position i of column j encodes the sign (-1)^<i,j>."""
    columns = [sum(((i & j).bit_count() & 1) << i for i in range(width))
               for j in range(width)]
    for i, a in enumerate(columns):
        for j, b in enumerate(columns):
            dot = width - 2 * (a ^ b).bit_count()
            require(dot == (width if i == j else 0), "Walsh Gram entry")
    return width


def rotations():
    # W is block diagonal, W^T W = n I. D^T D = I for *every* sign
    # assignment, since (-1)^2 = 1. Check P^T P = I by exhaustive bijection.
    # Thus (W D2 P W D1)^T (W D2 P W D1) = n^2 I, with integer factors.
    cases = {}
    for n in (32, 64, 128):
        scale = Q(1, n)
        require((walsh_gram(n) * scale)**2 == 1, "dyadic normalization")
        for blocks in range(1, n + 1):
            d = n * blocks
            # At 9x64 the first seven lanes of each octet stay
            # together, with the eight remaining lanes forming group 8.
            offsets = range(n)
            if (blocks, n) == (9, 64):
                offsets = [group for b in range(8) for group in ([b]*7 + [8])]
            seen = bytearray(d)
            for src in range(blocks):
                hits = [0] * blocks
                legacy = [0] * blocks
                for lane in range(n):
                    dst = (src + offsets[lane]) % blocks
                    index = n * dst + lane
                    require(not seen[index], "duplicate destination")
                    seen[index] = 1
                    hits[dst] += 1
                    legacy[((src * n + lane - n // 2) % d) // n] += 1
                # Every input spike gives n nonzero signs after pass one.
                # A destination receiving h signs has exact energy h/n after
                # pass two. No cancellation can erase the entire block.
                require(min(hits) > 0 and max(hits) - min(hits) <= 1,
                        "stride coverage or balance")
                if blocks >= 3:
                    # For any B >= 3, lanes < n/2 go to block src-1
                    # modulo B and the other lanes to src. Both are nonempty.
                    require(legacy[src - 1] == legacy[src] == n // 2 and 2*n < d,
                            "cyclic support bound")
            require(all(seen), "missing destination")
            if (n == 64 and d in (192, 576)) or (
                    n == 128 and d in (768, 896, 1152, 1536, 3072, 3840)):
                cases[d] = dict(dyadic=str(scale), gram="I", covered_blocks=blocks,
                                least_block_energy=str(min(hits) * scale),
                                shift_blocks=2, shift_support_at_most=2*n)
    return cases


def flat_potential():
    # A = ||a||^2, T = <a,delta>, H = ||delta||^2. The first expression
    # is the Bregman remainder of ||a||^4. Identity testing by interpolation
    # on a tensor grid is exact since each variable has degree at most two.
    for a, t, h in product(range(3), repeat=3):
        remainder = (a + 2*t + h)**2 - a**2 - 4*a*t
        gap = 8*remainder - 4*(4*a + 4*t + h)*h
        require(gap == 16*t*t + (4*t + 2*h)**2, "quartic SOS")

    # On [0,1/2], phi2' = 4x, and by reflection phi2' = 4(1-x)
    # on [1/2,1]. Hence for either binary anchor z, integrating the
    # derivative gives |Delta phi2| <= 2 |2a+delta| |delta|, a=x-z.
    # Weighted Cauchy-Schwarz gives the term subtracted in the SOS.
    # The cubic derivative is at most 3/2 as large on both halves.
    phi = (0, 0, 2)
    cubic = (0, 0, 3, -2)

    def value(p, x):
        return sum(c*x**i for i, c in enumerate(p))

    def derivative(p, x):
        return sum(i*c*x**(i-1) for i, c in enumerate(p) if i)

    for i in range(4):  # degree <= 3
        x = Q(i, 6)
        require(value(cubic, x) + value(cubic, 1-x) == 1, "cubic reflection")
        require(derivative(phi, x) == 4*x, "quadratic derivative")
        require(Q(3, 2)*derivative(phi, x) - derivative(cubic, x) == 6*x*x,
                "cubic derivative bound")
    for p in (phi, cubic):
        require(value(p, 0) == 0 and value(p, Q(1, 2)) == Q(1, 2), "endpoints")

    # Two unit weights, a=(x,x), delta=(x^2,-x^2), binary anchor (0,0).
    # Both endpoints lie in the lower half for 0 < x <= 1/4.
    # Check the factorizations as polynomial identities of degree <= 8.
    for i in range(1, 10):
        x = Q(i, 36)
        u, v = x + x*x, x - x*x
        require(value(phi, u) - value(phi, v) == x**3 * 8, "quadratic limit")
        require(value(cubic, u) - value(cubic, v) == x**3 * (12-12*x-4*x**3),
                "cubic limit")
        require((u*u + v*v)**2 - (2*x*x)**2 == x**6 * (8 + 4*x*x),
                "remainder limit")
    # Cancel x^6 and take x down to zero. Both limits meet the upper bounds.
    phi_k, cubic_k = Q(8**2, 8), Q(12**2, 8)
    require(phi_k == 8 and cubic_k == phi_k*Q(3, 2)**2 < 108, "sharp bounds")
    return dict(phi2_sharp=int(phi_k), med3_sharp=int(cubic_k),
                med3_prior_upper_bound=108)


def pade():
    # Nine distinct rational evaluations suffice for a polynomial of degree 8.
    for i in range(-4, 5):
        x = Q(i, 3)
        c = x**4 - 60*x*x + 144
        s = 12*x*(12 - x*x)
        d = x**4 + 12*x*x + 144
        require(c*c + s*s == d*d, "Pade norm")
        require(d - 144 == (x*x)**2 + 12*x**2, "Pade denominator SOS")
    return dict(norm_squared=1, minimum_denominator=144)


def routing():
    slot = 17

    def handle(version, bits):
        return ((version % (1 << bits)) << 32) | slot

    period = 1 << 16
    require(all(handle(1+i, 16) != handle(1, 16) for i in range(1, period)),
            "premature ABA")
    require(handle(1+period, 16) == handle(1, 16), "missing ABA witness")
    require(handle(1+period, 32) != handle(1, 32), "32-bit collision")
    # Reserve version zero. A slot at the upper endpoint must retire.
    def next_version(version):
        return version + 1 if version < (1 << 32) - 1 else None

    require(next_version((1 << 32)-2) == (1 << 32)-1 and
            next_version((1 << 32)-1) is None, "version exhaustion")

    # Query point 0, candidates 3 then 2 on the line, no degree truncation.
    alpha = Q(6, 5)

    def prune(candidates):
        kept = []
        for w in candidates:
            if all(alpha**2 * (u-w)**2 > w*w for u in kept):
                kept.append(w)
        return kept

    order = [3, 2]
    unsorted, ordered = prune(order), prune(sorted(order, key=abs))
    require(unsorted == [3] and ordered == [2], "nearest-neighbor witness")
    require(32768 * 255**2 < 1 << 31, "SQ8 signed accumulator overflow")
    return dict(aba16_period=period, version32_exhaustion="retire",
                alpha=str(alpha), unsorted_kept=unsorted, sorted_kept=ordered)


def crt(moduli):
    modulus = prod(moduli)
    square = 127**2
    limit = (modulus - 1) // (2 * square)
    require(2*limit*square < modulus <= 2*(limit+1)*square, "CRT guard")
    for sign, k in product((-1, 1), (limit, limit + 1)):
        y, base = 0, 1
        for m in moduli:
            residue = k * (127 % m) * ((sign * 127) % m) % m
            digit = (residue - y) * pow(base, -1, m) % m
            y += base * digit
            base *= m
        centered = y - modulus if 2*y > modulus else y
        expected = sign * (k*square - (modulus if k > limit else 0))
        require(centered == expected, "centered Garner boundary")
    return dict(modulus=modulus, k_max=limit, last_safe=limit*square,
                next_exact=(limit+1)*square, next_wrapped=(limit+1)*square-modulus)


def main():
    moduli = (127, 125, 121, 119, 113, 109, 107, 103)
    compact, full = crt(moduli[:3]), crt(moduli)
    require(compact["k_max"] == 59 and full["modulus"] == 31029302227895125 > 2**54,
            "Ozaki modulus sets")
    print(json.dumps(dict(rotations=rotations(), flat=flat_potential(), pade=pade(),
                          routing=routing(), crt3=compact, crt8=full),
                     sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
