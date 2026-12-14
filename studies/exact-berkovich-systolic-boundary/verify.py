# SPDX-License-Identifier: Apache-2.0
"""Independent checksums of the timed streams and proof-source restrictions."""
import ast
from fractions import Fraction
from pathlib import Path
import re


def audit():
    for path in Path(".").iterdir():
        if path.suffix == ".py":
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, (ast.Assert, ast.Div)) or
                    isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex") or
                    isinstance(node, ast.Name) and node.id in ("float", "complex")):
                    raise ValueError(f"non-integer or removable check in {path}")
        if path.suffix in (".c", ".h"):
            if re.search(r"\b(?:float|double|assert)\b", path.read_text(encoding="utf-8")):
                raise ValueError(f"unexpected C type or removable check in {path}")


def stream(name, block, base, count):
    # Fold a periodic output stream in whole blocks using the polynomial hash.
    modulus = 1 << 64
    def fold(values):
        result = 0
        for value in values:
            result = (result * base + value) % modulus
        return result
    repeats, tail = divmod(count, len(block))
    shift = pow(base, len(block), modulus)
    full, checksum = fold(block), 0
    for _ in range(repeats):
        checksum = (checksum * shift + full) % modulus
    checksum = (checksum * pow(base, tail, modulus) + fold(block[:tail])) % modulus
    print(f"{name} count={count} checksum={checksum}")


def elastic():
    # The varying square has m tokens, with delay m+4 through m+11.
    ratios = (Fraction(m, m + gap) for gap in range(4, 12) for m in range(4096))
    stream("elastic", [q.numerator + q.denominator for q in ratios], 31, 1_000_000)


def sampling():
    # Accepted proposal intervals and the unique nontrivial alias column.
    # Each pass rejects exactly Z times and therefore consumes one column.
    block = []
    for column in range(4):
        rejected = 0
        for i in range(32768):
            ticket = (40503*i) % 32768
            if 73 <= ticket < 173:
                token = 1
            elif ticket >= 3073:
                token = 3
            else:
                token = 2 if column == 2 and rejected < 4*500 else 3
                rejected += 1
            block.append(token)
        if rejected != 2973:
            raise ValueError("wrong correction mass")
    stream("sampling", block, 257, 256*32768)


if __name__ == "__main__":
    audit()
    elastic()
    sampling()
