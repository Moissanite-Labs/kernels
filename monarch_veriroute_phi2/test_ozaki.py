"""Check both C dot paths against Python's exact fractions and binary64 rounding."""

from fractions import Fraction
import math
from pathlib import Path
import random
import struct
import subprocess
import sys


def vectors(rng, width):
    fmt = ">f" if width == 32 else ">d"

    def sample():
        while True:
            x, = struct.unpack(fmt, rng.randbytes(width // 8))
            if math.isfinite(x):
                return x

    for n in (1, 2, 3, 7, 16, 32, 64, 127):
        for _ in range(32):
            terms = [(sample(), sample()) for _ in range(n)]
            yield terms
            # Exact cancellation of a prefix with a potentially tiny residue.
            terms.extend([(-x, y) for x, y in terms[:-1]])
            rng.shuffle(terms)
            yield terms
            # Smaller exponents avoid overflow masking final-bit errors.
            yield [(math.frexp(x)[0], math.frexp(y)[0]) for x, y in terms]


def reference(terms):
    total = sum(Fraction(x) * Fraction(y) for x, y in terms)
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def main(binary):
    rng = random.Random(4608)
    rows, expected = [], []
    for width in (32, 64):
        for terms in vectors(rng, width):
            pairs = " ".join(f"{x.hex()} {y.hex()}" for x, y in terms)
            rows.append(f"{width} {len(terms)} {pairs}\n")
            expected.append(reference(terms).hex())
    test = subprocess.run([str(Path(binary).resolve()), "--vectors"],
                          input="".join(rows), text=True, stdout=subprocess.PIPE, check=True)
    actual = test.stdout.splitlines()
    if len(actual) != len(expected):
        raise ValueError(f"Expected {len(expected)} results, got {len(actual)}")
    for i, (c_value, exact) in enumerate(zip(actual, expected)):
        if float.fromhex(c_value).hex() != exact:
            raise ValueError(f"Dot {i}: {c_value} != {exact}, input {rows[i]}")
    print(f"Exact binary64 rounding matched Fraction on {len(expected)} vectors")


if __name__ == "__main__":
    main(sys.argv[1])
