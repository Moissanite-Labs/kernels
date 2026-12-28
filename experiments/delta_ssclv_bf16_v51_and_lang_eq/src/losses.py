"""Lossless sums for the fixed arms and every observed confidence margin."""

from collections import defaultdict
from fractions import Fraction
from math import exp


def compact(raw):
    # Each loss is a finite binary float. Scaling by the largest denominator
    # in the arm makes every addition exact, including across margin buckets.
    result = {}
    for key, columns in raw.items():
        adaptive = key in ("validation", "C")
        late = columns[0]
        early, margins = columns[1:] if adaptive else (late, [0] * len(late))
        scale = max(x.as_integer_ratio()[1] for col in columns[:2] for x in col)
        groups = defaultdict(lambda: [0, 0, 0])
        for i, (a, b, margin) in enumerate(zip(late, early, margins, strict=True)):
            bucket = groups[margin if adaptive else i // 4096]
            bucket[0] += 1
            bucket[1] += int(a * scale)
            if adaptive:
                bucket[2] += int(b * scale)
        result[key] = dict(
            scale=scale,
            rows=[[k, *values] for k, values in sorted(groups.items())],
        )
    return result


def evaluate(arm, count, threshold=None):
    scale = arm["scale"]
    rows = arm["rows"]
    if not isinstance(scale, int) or scale <= 0 or scale & (scale - 1):
        raise ValueError("loss denominator")
    if [row[0] for row in rows] != sorted({row[0] for row in rows}):
        raise ValueError("loss group order")
    n = exits = total = 0
    for key, size, late, early in rows:
        if size <= 0 or min(key, late, early) < 0:
            raise ValueError("invalid loss group")
        n += size
        if threshold is not None and key >= threshold:
            exits += size
            total += early
        else:
            total += late
    if n != count:
        raise ValueError("language split size")
    return exp(float(Fraction(total, n * scale))), exits


def quantile(arm, count, target):
    # Integer percentiles avoid rounding at boundaries of tied margins.
    index, fraction = divmod((count - 1) * (100 - target), 100)

    def at(rank):
        seen = 0
        for margin, size, _, _ in arm["rows"]:
            seen += size
            if rank < seen:
                return margin
        raise ValueError("validation quantile")

    return (at(index) * (100 - fraction) + at(index + 1) * fraction) / 100
