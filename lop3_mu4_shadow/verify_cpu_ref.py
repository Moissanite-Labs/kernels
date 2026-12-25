#!/usr/bin/env python3
"""Run the exact CPU checks and optionally export a CUDA smoke fixture."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_lop3_mu4 as ref

LUTS = (0x10, 0x20, 0x80, 0x40)
CHECKS = Counter()


def eq(group, actual, expected):
    if actual != expected:
        raise RuntimeError(f"{group}: {actual!r} != {expected!r}")
    CHECKS[group] += 1


def raises(group, error, callback, *args):
    try:
        callback(*args)
    except error:
        CHECKS[group] += 1
    else:
        raise RuntimeError(f"{group}: missing {error.__name__} from {callback.__name__}")


def lop3(mask, a, b, lut):
    """Model PTX bitwise minterms independently of the lane-enumeration oracle."""
    result = 0
    for index in range(8):
        if (lut >> index) & 1:
            result |= ((mask if index & 4 else ~mask) & (a if index & 2 else ~a)
                       & (b if index & 1 else ~b))
    return result & ref.U32


def planes_ptx(window):
    pulses, a, b, observed, expected = window
    n0, n1, n2, n3 = (lop3(pulses & observed & expected, a, b, lut).bit_count()
                      for lut in LUTS)
    i, q = n0 - n2, n1 - n3
    return (n0, n1, n2, n3, i, q, n0 + n1 + n2 + n3,
            (i ** 2) + (q ** 2), int(observed & expected != expected),
            int(observed & expected != observed or pulses & observed != pulses))


def verify_quadrature():
    for mask, a, b in product(range(2), repeat=3):
        for phase, lut in enumerate(LUTS):
            eq("truth_table", lop3(mask, a, b, lut) & 1,
               int(mask and ref.GRAY[phase] == (a, b)))
    for window in ref.mask_vectors():
        eq("planes", planes_ptx(window), ref.quad_mask_reference(window))
    for byte in range(256):
        expected = ref.quad_byte_reference(byte)
        counts = tuple((byte & mask).bit_count() for mask in (0x11, 0x22, 0x44, 0x88))
        eq("bytes", ref.quadrature(counts), expected)
        window = ref.window_from_ticks(0, (bool(byte & 1 << j) for j in range(8)))
        eq("byte_to_planes", planes_ptx(window), expected)
    for byte, power in ((0x11, 4), (0x55, 0), (0xff, 0), (0x01, 1), (0x51, 1)):
        eq("byte_power", ref.quad_byte_reference(byte).power, power)
    eq("byte_power", {ref.quad_byte_reference(b).power for b in range(256)}, {0, 1, 2, 4, 5, 8})
    eq("collisions", ref.quad_byte_reference(0x05)[4:], ref.quad_byte_reference(0x0A)[4:])
    eq("collisions", ref.quad_byte_reference(0x05).total, 2)
    eq("collisions", ref.quad_byte_reference(0x0A).total, 2)

    aligned = (True, False, False, False)
    anti_phase = (True, False, True, False)
    for start in (0, 1, 2, 3, ref.U32 - 2, ref.U32):
        straight = ref.quad_mask_reference(ref.window_from_ticks(start, aligned * 8))
        eq("clock", (straight.total, straight.power), (8, 64))
        rotated = [(8, 0), (0, 8), (-8, 0), (0, -8)][start % 4]
        eq("clock", (straight.i, straight.q), rotated)
        anti = ref.quad_mask_reference(ref.window_from_ticks(start, anti_phase * 4))
        eq("clock", (anti.total, anti.power), (8, 0))
        jittered = ref.quad_mask_reference(ref.window_from_ticks(start, aligned + (False, True)))
        eq("clock", (jittered.total, jittered.power), (2, 2))
        missing = ref.quad_mask_reference(ref.window_from_ticks(start, (True, None, False)))
        eq("clock", (missing.total, missing.missing, missing.unexpected), (1, 1, 0))
        eq("clock", ref.quad_mask_reference(ref.window_from_ticks(start, (False,))).missing, 0)
        prefix = (True, None, False)
        snapshot = ref.quad_mask_reference(ref.window_from_ticks(start, prefix + aligned))
        rejected = ref.quad_mask_reference(ref.window_from_ticks(start, prefix + anti_phase))
        eq("replay", rejected.total - snapshot.total, 1)
        eq("replay", ref.quad_mask_reference(ref.window_from_ticks(start, prefix + aligned)), snapshot)

    for exponent in (31, 63, 127, 256, 512):
        n = 1 << exponent
        r = ref.quadrature((n, 0, 1, n))
        eq("widening", r, (n, 0, 1, n, n - 1, -n, 2 * n + 1, 2 * n * (n - 1) + 1, 0, 0))
    bound = ref.quad_mask_reference(ref.Planes(ref.U32, 0, 0, ref.U32, ref.U32))
    eq("widening", (bound.n0, bound.i, bound.power), (32, 32, 1024))
    for shift in (4, 5):
        for period in (2, 4):
            for rule in ("shift", "truncate"):
                cycle = ref.rotor_cycle(shift, period, rule)
                expected = {(0, 0), (1, 0)} if (rule, period) == ("shift", 2) else {(1, 0)}
                eq("rotor_cycles", set(cycle), expected)
        divisor = 1 << shift
        ideal = Fraction(divisor ** 4, (2 * divisor - 1) ** 2)
        eq("ideal_vs_integer", ideal, {4: Fraction(65536, 961), 5: Fraction(1048576, 3969)}[shift])
        eq("ideal_vs_integer", ideal == 1, False)

    raises("invalid", ValueError, ref.quad_byte_reference, -1)
    raises("invalid", ValueError, ref.quad_byte_reference, 256)
    raises("invalid", ValueError, ref.quad_mask_reference, ref.Planes(0, ref.U32 + 1, 0, 0, 0))
    raises("invalid", ValueError, ref.window_from_ticks, 0, (None,) * 33)
    raises("invalid", ValueError, ref.window_from_ticks, 0, (0,))
    raises("invalid", ValueError, ref.quadrature, (0, 0, 0, -1))


def relu_fixture():
    """Inputs mirror the standalone GPU smoke's ragged K and second scale group."""
    width = 159
    rows = [[0] * width for _ in range(2)]
    rows[0][0] = rows[0][64] = 8192
    rows[0][32] = 1
    rows[1][1], rows[1][35], rows[1][-1] = 3, -2, 2
    columns = [[0] * width for _ in range(2)]
    columns[0][0] = columns[0][32] = 1
    columns[0][64], columns[0][1] = -1, -2
    columns[1][1] = columns[1][-1] = 1
    return tuple(ref.sparse_relu2_bf16(tuple(map(ref.bf16_bits, row)), columns[col],
                                       [1] * 128 + [Fraction(1, 1 + col)] * (width - 128))
                 for row in rows for col in range(2))


def verify_ties():
    for bits in range(1 << 16):
        if bits & 0x7f80 == 0x7f80:
            raises("bf16_nonfinite", ValueError, ref.bf16_value, bits)
        else:
            eq("bf16_roundtrip", ref.bf16_bits(ref.bf16_value(bits)), 0 if bits == 0x8000 else bits)
    for lower in range(0x7f7f):
        upper = lower + 1
        midpoint = (ref.bf16_value(lower) + ref.bf16_value(upper)) / 2
        for sign in (0, 0x8000):
            expected = sign | (upper if lower & 1 else lower)
            eq("bf16_midpoints", ref.bf16_bits(-midpoint if sign else midpoint), expected)
    terms = ((1, 1 << 26), (1, 1), (-1, 1 << 26))
    ordered = ref.ordered_dot_bf16(terms)
    eq("fp32_order", ordered, 0)
    values = {ref.ordered_dot_bf16(p) for p in permutations(terms)}
    eq("fp32_order", values, {0, 0x3f80})
    eq("fp32_order", ref.ordered_dot_bf16(((1, 1 << 26), (-1, 1 << 26), (1, 1))), 0x3f80)
    fp32_then_bf16 = ref.ordered_dot_bf16(((1, 1), (Fraction(1, 256) + Fraction(1, 1 << 26), 1)))
    eq("fp32_order", fp32_then_bf16, 0x3f80)
    eq("fp32_order", ref.bf16_bits(1 + Fraction(1, 256) + Fraction(1, 1 << 26)), 0x3f81)
    for schedule in permutations(range(len(terms))):
        compact = [(k, terms[k]) for k in schedule]
        stable = ref.ordered_dot_bf16(term for _, term in sorted(compact))
        eq("stable_compaction", stable, ordered)
        eq("stable_compaction", ref.stable_bf16_winner(((5, stable), (3, 0))), 3)
        eq("stable_compaction", ref.stable_bf16_winner(((5, 0x3f80), (3, 0))), 5)
    eq("sparse_relu2", relu_fixture(), tuple(map(ref.bf16_bits, (0, 0, -18, 11))))
    eq("sparse_relu2", ref.sparse_relu2_bf16((0xc000, 0x4000), (1, 1), (1, 1)), 0x4080)
    eq("sparse_relu2", ref.sparse_relu2_bf16((0xc000, 0x4000), (1, 1), (1, 1), False), 0)
    for schedule in permutations(terms):
        eq("bounded_int32", ref.bounded_int32_dot(*zip(*schedule)), 1)
    eq("bounded_int32", ref.bounded_int32_dot((127,), (ref.INT32_MAX // 127,)),
       127 * (ref.INT32_MAX // 127))
    eq("bounded_int32", ref.bounded_int32_dot((), ()), 0)
    for weights, units in (((128,), (1 << 24,)), ((1, -1), (1 << 30, 1 << 30))):
        raises("bounded_int32", OverflowError, ref.bounded_int32_dot, weights, units)
    raises("bounded_int32", ValueError, ref.bounded_int32_dot, (1,), ())
    eq("margin", ref.min_tie_margin(((1, Fraction(129, 128)), (-5, -3))), Fraction(1, 128))
    eq("margin", ref.min_tie_margin(((1, 3), (ref.bf16_value(0), ref.bf16_value(0x8000)))), 0)
    eq("margin", ref.min_tie_margin((("1.00390625", "1"),)), Fraction(1, 256))
    raises("margin", ValueError, ref.min_tie_margin, ())


def emit_fixture(path):
    windows = tuple(ref.mask_vectors())
    words = (0, ref.U32, 1, 1 << 31, 0x55555555, 0xaaaaaaaa)
    edges = tuple(ref.Planes(*planes) for planes in product(words, repeat=5))
    with path.open("w", encoding="ascii", newline="\n") as out:
        print(len(windows), len(edges), file=out)
        for window in windows + edges:
            print(*window, *ref.quad_mask_reference(window), file=out)
        for byte in range(256):
            print(*ref.quad_byte_reference(byte), file=out)
        print(*relu_fixture(), file=out)
        # Each pair has an all-zero reference column and a contender with
        # three nonzero weights. Other active entries have zero weight.
        cases = 128
        print(cases, file=out)
        for case in range(cases):
            first = (case * 11) % 230
            middle = first + 1 + case % 9
            last = middle + 1 + case % 15
            margin_bits = ref.sparse_relu2_bf16(
                tuple(map(ref.bf16_bits, (8192, 1, 8192))), (1, 1, -1), (1, 1, 1))
            winner = ref.stable_bf16_winner(((0, 0), (1, margin_bits)))
            print(first * 32, middle * 32 + 1, last * 32, margin_bits, winner, file=out)


def diagnose(path):
    """Compare actual picks and their top-two BF16 logits on aligned prefixes."""
    margins = {"baseline": [], "candidate": []}
    mismatch = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            winners = []
            pair_margins = {}
            for arm in margins:
                result = row[arm]
                first, second = result["top_two"]
                if first[0] == second[0]:
                    raise ValueError("top-two token IDs must be distinct")
                winners.append(result["picked"])
                pair = (ref.bf16_value(first[1]), ref.bf16_value(second[1]))
                margins[arm].append(pair)
                pair_margins[arm] = str(ref.min_tie_margin((pair,)))
            if winners[0] != winners[1]:
                mismatch.append({"prompt": row["prompt"], "step": row["step"],
                                 "winners": winners, "margins": pair_margins})
    print(json.dumps({"compared": len(margins["baseline"]),
                      "min_margin": {arm: str(ref.min_tie_margin(pairs)) for arm, pairs in margins.items()},
                      "mismatches": mismatch}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--emit-fixture", type=Path)
    options.add_argument("--diagnose-logits", type=Path)
    args = parser.parse_args()
    if args.diagnose_logits:
        diagnose(args.diagnose_logits)
        return
    for name in ("ref_lop3_mu4.py", "verify_cpu_ref.py"):
        tree = ast.parse((HERE / name).read_text(encoding="utf-8"))
        eq("syntax", sum(isinstance(node, ast.Assert) for node in ast.walk(tree)), 0)
    verify_quadrature()
    verify_ties()
    if args.emit_fixture:
        emit_fixture(args.emit_fixture)
    print(json.dumps({"checks": sum(CHECKS.values()), "groups": dict(CHECKS), "status": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
