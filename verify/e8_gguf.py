#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write small, deterministic GGUF v3 sidecar examples using only the standard library."""
import argparse
from hashlib import sha256
from pathlib import Path
from struct import pack


def string(s):
    return pack("<Q", len(s)) + s.encode("ascii")


def aligned(data):
    return data + bytes((-len(data)) % 32)


def example(bits, escaped):
    # Two rows, one full packet each. The scale applies to doubled coordinates.
    ranks = [0, 1, 240, 241, 2400, 2401, 3983, 3984 if bits == 12 else 31360]
    codes = b"".join(sum(v << (bits*i) for i, v in enumerate(row)).to_bytes(bits, "little")
                     for row in [ranks, ranks[::-1]])
    n = 2 if escaped else 0
    fields = [
        ("general.architecture", 8, string("silikernels")),
        ("general.alignment", 4, pack("<I", 32)),
        ("general.quantization_version", 4, pack("<I", 2)),
        ("silikernels.e8.version", 4, pack("<I", 1)),
        ("silikernels.e8.w.bits", 4, pack("<I", bits)),
        ("silikernels.e8.w.columns", 10, pack("<Q", 64)),
        ("silikernels.e8.w.escapes", 10, pack("<Q", n)),
    ]
    tensors = [
        ("w.e8.codes", (bits, 2), 24, codes),
        ("w.e8.scale", (2,), 0, pack("<ff", 1.0, 0.5)),
    ]
    if n:
        tensors.append(("w.e8.coo", (8, n), 24, pack("<IfIf", 0, -1.5, 127, 0.25)))
    header = pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields))
    for key, tag, value in fields:
        header += string(key) + pack("<I", tag) + value
    payload = b""
    for name, shape, typ, data in tensors:
        header += string(name) + pack("<I", len(shape))
        header += b"".join(pack("<Q", d) for d in shape) + pack("<IQ", typ, len(payload))
        payload += aligned(data)
    return aligned(header) + payload, tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", action="store_true", help="also check with installed gguf-py")
    args = parser.parse_args()
    if args.reader:
        from gguf import GGUFReader
    dest = Path("build")
    dest.mkdir(exist_ok=True)
    for bits in (12, 15):
        for escaped in (False, True):
            blob, tensors = example(bits, escaped)
            path = dest / f"e{bits}-{'coo' if escaped else 'dense'}.gguf"
            path.write_bytes(blob)
            if args.reader:
                gg = GGUFReader(path)
                if len(gg.tensors) != len(tensors):
                    raise ValueError("tensor count")
                for actual, (name, shape, typ, raw) in zip(gg.tensors, tensors, strict=True):
                    if (actual.name, tuple(actual.shape), int(actual.tensor_type),
                        actual.data_offset % 32, actual.data.tobytes()) != (name, shape, typ, 0, raw):
                        raise ValueError(f"reader mismatch {name}")
            print(path.name, len(blob), sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
