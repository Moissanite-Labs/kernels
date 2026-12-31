#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent integer oracle for include/e8_gemv.h. Pass the shared library path."""
import argparse
import ctypes as C
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import struct


COUNTS = {12: 3985, 15: 31361}
ISAS = ("auto", "scalar", "avx2", "avx512", "vnni")
Book = C.c_uint8 * (8 * COUNTS[15])


class Escape(C.Structure):
    _fields_ = [("pos", C.c_uint32), ("value", C.c_float)]


class Matrix(C.Structure):
    _fields_ = [("rows", C.c_size_t), ("cols", C.c_size_t), ("count", C.c_size_t),
                ("bits", C.c_uint), ("data", C.POINTER(C.c_uint8)),
                ("scale", C.POINTER(C.c_float)), ("coo", C.POINTER(Escape))]


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def bind(path):
    lib = C.CDLL(str(path.resolve()))
    size, ptr = C.c_size_t, C.POINTER

    def signature(f, *args, result=C.c_bool):
        f.argtypes, f.restype = args, result

    signature(lib.e8_init, ptr(Book))
    signature(lib.e8_stride, C.c_uint, size, result=size)
    signature(lib.e8_pack, C.c_uint, size, ptr(C.c_uint16), ptr(C.c_uint8))
    signature(lib.e8_validate, ptr(Matrix), size, size, size)
    signature(lib.e8_available, C.c_int)
    for run, typ in ((lib.e8_gemv, C.c_int8), (lib.e8_gemv16, C.c_int16)):
        signature(run, ptr(Book), ptr(Matrix), ptr(typ), ptr(C.c_double), C.c_int, C.c_int)
    return lib


def signed_orbit(pattern):
    """Permute magnitudes, then attach all signs satisfying the E8 residue."""
    for magnitudes in set(permutations(pattern + (0,) * (8 - len(pattern)))):
        choices = [(-a, a) if a else (0,) for a in magnitudes]
        for y in product(*choices):
            if sum(y) % 4 == 0:
                yield y


def dictionary():
    # Each group has its own signed lexicographic order. Generate by absolute
    # partitions independently of the decoder's shell search.
    groups = [
        [()], [(2, 2), (1,) * 8], [(4,), (2,) * 4, (3,) + (1,) * 7],
        [(4, 2, 2)], [(6, 2)], [(8,)],
        [(2,) * 6, (3, 3) + (1,) * 6],
        [(4, 4), (4,) + (2,) * 4, (2,) * 8, (5,) + (1,) * 7, (3,) * 3 + (1,) * 5],
        [(6, 2, 2, 2)],
    ]
    words = []
    for i, patterns in enumerate(groups):
        words.extend(sorted(y for pattern in patterns for y in signed_orbit(pattern)))
        if i == 5:
            check(len(words) == COUNTS[12], "E12 prefix")
    check(len(words) == len(set(words)) == COUNTS[15], "E15 orbits")
    # Anchor both implementations to the original e8-wishart-strataflux
    # decoder's concatenated signed LUT (no bias, no encoder hash slots).
    signed = bytes(v & 255 for y in words for v in y)
    check(sha256(signed).hexdigest() ==
          "7a3d547ff1493b12507f88d4d7fb5a2976e270aba94552e5e9e1310ae64d811c",
          "reference LUT digest")
    return words


def binary64(dot):
    """Native binary64 bits of the exact integer dot times 2^-13, including +0."""
    if not dot:
        return bytes(8)
    n = abs(dot).bit_length()
    check(n <= 53, "inexact oracle fixture")
    fraction = (abs(dot) << (53 - n)) - (1 << 52)
    bits = ((dot < 0) << 63) | ((n - 1 - 13 + 1023) << 52) | fraction
    return struct.pack("=Q", bits)


def pack(ids, bits):
    whole = sum(rank << (bits * i) for i, rank in enumerate(ids))
    return whole.to_bytes((bits * len(ids) + 7) // 8, "little")


def matrix(lib, bits, rows, scales, overrides):
    m, k = len(rows), len(rows[0]) * 8
    stride = (bits * k + 63) // 64
    check(lib.e8_stride(bits, k) == stride, "stride")
    # Misalign every first row and check a trailing canary after the final pack.
    backing = bytearray([0xa5]) * (m * stride + 2)
    data = (C.c_uint8 * (m * stride)).from_buffer(backing, 1)
    ids = C.c_uint16 * (k // 8)
    row = C.c_uint8 * stride
    for i, ranks in enumerate(rows):
        dst = row.from_buffer(data, i * stride)
        check(lib.e8_pack(bits, k, ids(*ranks), dst), "pack rejected")
        check(bytes(dst) == pack(ranks, bits), f"packing E{bits} row {i}")
    check(backing[0] == backing[-1] == 0xa5, "pack canary")
    scale = (C.c_float * m)(*(s / 256 for s in scales))
    coo = (Escape * len(overrides))(*(Escape(p, q / 256) for p, q in overrides))
    w = Matrix(m, k, len(coo), bits, data, scale, coo if coo else None)
    check(lib.e8_validate(w, len(data), m, len(coo)), f"validate E{bits} K={k}")
    return w


def invalid(lib, book, bits):
    rejected = 0

    def reject(result, reason):
        nonlocal rejected
        check(not result, f"accepted {reason}")
        rejected += 1

    for b, k in ((bits, 0), (bits, 7), (bits, 65), (bits, 65544), (13, 8)):
        reject(lib.e8_stride(b, k), "bad stride")
    for code in (COUNTS[bits], (1 << bits) - 1, 65535):
        reject(lib.e8_pack(bits, 8, C.pointer(C.c_uint16(code)), (C.c_uint8 * 2)()),
               "reserved rank")

    w = matrix(lib, bits, [[0], [1]], [1, 20000], [(0, 1048576), (15, -1048576)])
    for args in ((3, 2, 2), (4, 1, 2), (4, 2, 1)):
        reject(lib.e8_validate(w, *args), "truncated buffer")

    def bad(name):
        reject(lib.e8_validate(w, 4, 2, 2), name)

    for name, value in (("data", None), ("coo", None), ("scale", None), ("bits", 13),
                        ("rows", 0), ("cols", 0), ("cols", 9), ("rows", 1 << 29)):
        copy = Matrix.from_buffer_copy(w)
        setattr(copy, name, value)
        reject(lib.e8_validate(copy, 4, 2, 2), name)
    w.data[3] |= 128
    bad("high padding")
    w.data[2], w.data[3] = pack([COUNTS[bits]], bits)
    bad("reserved rank")
    w.data[2], w.data[3] = pack([1], bits)
    for s in (0, -1, 1 / 512, 20001 / 256, float("inf"), float("nan")):
        w.scale[0] = s
        bad("scale")
    w.scale[0] = 1 / 256
    for v in (1 / 512, 1048577 / 256, -1048577 / 256, float("inf"), float("nan")):
        w.coo[0].value = v
        bad("COO ticks")
    w.coo[0].value = 0
    for p, q in ((1, 1), (1, 0), (1, 16)):
        w.coo[0].pos, w.coo[1].pos = p, q
        bad("COO position")
    w.coo[0].pos, w.coo[1].pos = 0, 15
    for run, typ in ((lib.e8_gemv, C.c_int8), (lib.e8_gemv16, C.c_int16)):
        args = [book, w, (typ * 8)(), (C.c_double * 2)(), 0, 1]
        for i, val in enumerate((None, None, None, None, 99, 0)):
            reject(run(*args[:i], val, *args[i+1:]), f"GEMV argument {i}")
    return rejected


def compare(lib, book, isas, w, wide, ticks, expected, threads):
    typ, run = (C.c_int16, lib.e8_gemv16) if wide else (C.c_int8, lib.e8_gemv)
    x = (typ * w.cols)(*ticks)
    out = (C.c_double * w.rows)()
    for isa in isas:
        C.memset(out, 255, C.sizeof(out))  # NaN even when a row is never written.
        label = f"E{w.bits} K={w.cols} {ISAS[isa]} {typ.__name__} threads={threads}"
        check(run(book, w, x, out, isa, threads), f"GEMV rejected {label}")
        got = bytes(out)
        if got != expected:
            row = next(i // 8 for i, (a, b) in enumerate(zip(got, expected)) if a != b)
            want = struct.unpack_from("=d", expected, 8 * row)[0]
            raise RuntimeError(f"bit mismatch {label} row {row} got {out[row]} expected {want}")
    return len(isas) * w.rows


def exhaustive(lib, book, isas, words, bits):
    # Row i holds cyclic ranks i..i+7. A unit vector at each of 64 columns
    # observes every rank at every shuffle offset and every LUT coordinate.
    n = COUNTS[bits]
    rows = [[(i + p) % n for p in range(8)] for i in range(n)]
    w = matrix(lib, bits, rows, [256] * n, [])
    checked = 0
    for axis in range(8):
        column = b"".join(binary64(256 * y[axis]) for y in words[:n])
        for p in range(8):
            expected = column[8*p:] + column[:8*p]
            ticks = [0] * 64
            ticks[8*p + axis] = 1
            for wide in (False, True):
                checked += compare(lib, book, isas, w, wide, ticks, expected, 1)
    return checked


def edges(lib, book, isas, words, bits, thread_counts):
    checked = 0
    n = COUNTS[bits]
    for k in (*range(8, 129, 8), 248, 896, 1024, 1152, 4096, 65536):
        m = 3 if k == 65536 else 7
        rows = [[(n - 1 - 53*r - 173*j) % n for j in range(k // 8)] for r in range(m)]
        scales = [20000, 1, 105, 511, 3, 17, 128][:m]
        overrides = [(0, 1048576), (1, -1048576), (k-1, 0), (k, 33),
                     (k+1, -7), (m*k-1, -1048576)]
        if k == 65536:
            # Force overflow if a signed int32 accumulator spans the wide dot.
            rows[0] = [words.index((-1,) * 8)] * (k // 8)
        if k == 64:
            overrides = [(p, (p % 3 - 1) * 1048576) for p in range(m*k)]
        w = matrix(lib, bits, rows, scales, overrides)
        # Apply absolute replacements to a dense integer matrix before the dot.
        dense = [scales[r] * v for r, ids in enumerate(rows) for i in ids for v in words[i]]
        for p, q in overrides:
            dense[p] = q
        for wide in (False, True):
            limit = 32768 if wide else 128
            ticks = [(j*1031 + 12345) % (2*limit) - limit for j in range(k)]
            ticks[:4] = [-limit, limit - 1, 0, -1]
            if k == 65536:
                ticks = [-limit] * k
            expected = b"".join(binary64(sum(a*b for a, b in zip(dense[i:i+k], ticks)))
                                for i in range(0, m*k, k))
            for threads in thread_counts:
                checked += compare(lib, book, isas, w, wide, ticks, expected, threads)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--all", action="store_true", help="require all SIMD backends")
    parser.add_argument("--serial", action="store_true", help="omit OpenMP calls")
    args = parser.parse_args()
    lib = bind(args.library)
    isas = [i for i in range(len(ISAS)) if lib.e8_available(i)]
    check(isas[:2] == [0, 1] and not lib.e8_available(99), "ISA query")
    check(not args.all or len(isas) == len(ISAS), "missing requested SIMD backend")
    book = Book()
    check(lib.e8_init(book), "book init")
    words = dictionary()
    check(bytes(book) == bytes(v + 8 for y in words for v in y), "LUT ranks")
    rejected = sum(invalid(lib, book, bits) for bits in COUNTS)
    thread_counts = (1,) if args.serial else (1, 3)
    edge = sum(edges(lib, book, isas, words, b, thread_counts) for b in COUNTS)
    basis = sum(exhaustive(lib, book, isas, words, bits) for bits in COUNTS)
    print("ISA=" + ",".join(ISAS[i] for i in isas),
          f"rank_width_pairs={sum(COUNTS.values())} rejected={rejected}",
          f"basis_rows={basis} edge_rows={edge} total_rows={basis+edge}",
          "bit_mismatches=0 max_ulp=0")


if __name__ == "__main__":
    main()
