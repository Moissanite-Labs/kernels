# SPDX-License-Identifier: Apache-2.0
"""Exact finite laws and nearest-even controls for the speculative guard."""

from fractions import Fraction as Q
from itertools import accumulate


def require(condition):
    if not condition:
        raise ValueError("sampling invariant failed")


def boundaries(name, bits):
    scale = 1 << bits
    h = 64 * scale
    n = 2 * h
    forced = lost = up = down = digest = 0
    for d in range(1, 65):
        # Target transfers d tickets from token 0 to token 1.
        p = [Q(h - d, n), Q(h // 2 + d, n), Q(1, 4)]
        q = [Q(1, 2), Q(1, 4), Q(1, 4)]
        cap = 2 * p[0]
        rounded = Q(round(cap * scale), scale)
        stored = [Q(round(x * 2 * scale), 2 * scale) for x in p]
        require(sum(stored) == 1 and 2 * stored[0] == rounded)
        require(sum(max(0, a - b) for a, b in zip(p, q)) == Q(d, n))
        lost += sum(max(0, a - b) for a, b in zip(stored, q)) == 0
        forced += rounded == 1
        for e in range(1, 129):
            u = Q(n - e, n)
            exact = u <= cap
            approx = u <= rounded
            up += approx and not exact
            down += exact and not approx
            digest = (digest * 257 + 2 * exact + approx) % (1 << 64)
    require((forced, lost, up, down) == (32, 32, 1024, 992))
    print(f"sampling {name} wide=64 forced={forced} lost_z={lost} draws=8192"
          f" false_accept={up} false_reject={down} digest={digest}")

    # Exactly representable a/64 and b/64, drawing at the rounded ratio.
    over = under = equal = digest = 0
    for b in range(2, 65):
        for a in range((b + 1) // 2, b):
            cap = Q(a, b)
            u = Q(round(cap * scale), scale)
            require(u < 1)
            over += u > cap     # <= accepts a draw above the exact cap
            under += u < cap    # < rejects a draw below the exact cap
            equal += u == cap
            digest = (digest * 257 + 2 * (u <= cap) + (u < cap)) % (1 << 64)
    require(over and under and over + under + equal == 1024)
    print(f"sampling {name} native=1024 forced=0 inclusive_false_accept={over}"
          f" strict_false_reject={under} ties={equal} digest={digest}")
    print(f"sampling {name} boundary_checks={8192 + 2*(over+under+equal)} guard_errors=0")

    # Sequential sum of representable selected masses with one unmarked tail.
    selected = [Q(1, 2)] + [Q(33, h)] * 5 + [Q(h // 2 - 192, h)]
    tail = 1 - sum(selected)
    running = selected[0]
    for x in selected[1:]:
        grid = scale if running + x < 1 else scale // 2
        running = Q(round((running + x) * grid), grid)
    require(tail == Q(27, h) and running > 1)
    require(sum(x * (1 + tail) for x in selected) + tail * tail == 1)
    print(f"sampling {name} mask_scale={tail} rounded_scale={1 - running}")


def finite_law(name, p, q):
    """Recover the output measure by exact interval lengths."""
    n = sum(p)
    require(sum(q) == n and min(p + q) >= 0)
    proposal = [Q(x, n) for x in q]
    target = [Q(x, n) for x in p]
    common = [min(x, y) for x, y in zip(proposal, target)]
    residual = [a - b for a, b in zip(target, common)]
    z = sum(residual)
    require(sum(common) + z == 1)
    if z:
        ends = [Q(x, z) for x in accumulate(residual)]
        require(ends[-1] == 1)
        widths = [right - left for left, right in zip([0] + ends, ends)]
        require([x + z * y for x, y in zip(common, widths)] == target)
    else:
        require(common == target)
    weights = ",".join(str(x * n) for x in residual)
    print(f"sampling {name} tickets={n} accepted={sum(common) * n}"
          f" z={z * n} residual={weights} alias_tickets={4 * z * n}")


if __name__ == "__main__":
    boundaries("float32", 24)
    boundaries("bfloat16", 8)
    finite_law("q15", [0, 100, 500, 32168], [73, 3000, 0, 29695])
    base = [Q(1, 1 << -logit) for logit in (-3, -1, -3, -2)]
    mask = (1, 0, 1, 0)
    mass = sum(x * bit for x, bit in zip(base, mask))
    marked = [64 * x * (1 + bit - mass) for x, bit in zip(base, mask)]
    finite_law("marked", marked, [64 * x for x in base])
    finite_law("identity", marked, marked)
