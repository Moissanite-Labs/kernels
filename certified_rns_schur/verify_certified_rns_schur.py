#!/usr/bin/env python3
"""Deterministic R4 verification suite for certified_rns_schur.

Pure standard library (optional gcc for the C modular kernel inside
quat_m2_rns). Emits byte-identical JSON across -I -B, -I -O -B, and
-I -B -W error. No wall-clock timings, no hostnames, no bare asserts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certified_rns_schur.aligned_crt_rns import (  # noqa: E402
    K_BLOCK_MAX,
    REDUNDANT_BITS,
    choose_moduli,
    dropped_bit_interval,
    int32_tile_guard,
    kulisch_vs_aligned_bounds,
    plan_summary,
    rns_dot,
)
from certified_rns_schur.ozaki_schur import (  # noqa: E402
    JOIN_ORDER_MAX,
    TREE_ORDER_MAX,
    concat_general_ozaki,
    inertia_sign_flip_witnesses,
    ozaki_schedule_report,
    sum_paired_ozaki,
    surplus_round_crossing,
    symmetric_gram_ozaki,
)
from certified_rns_schur.quat_m2_rns import (  # noqa: E402
    ODD_PRIMES_251,
    hamilton,
    lagrange_witness,
    phi_entries,
    phi_inverse,
    quat_gemm_int,
    quat_gemm_rns,
    quat_mod_gemm,
)


def need(cond: bool, msg: str) -> None:
    if cond is not True:
        raise SystemExit(f"FAIL: {msg}")


def expect_value_error(fn, msg: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise SystemExit(f"FAIL: expected ValueError for {msg}")


def expect_invalid(fn, msg: str) -> None:
    try:
        fn()
    except (TypeError, ValueError):
        return
    raise SystemExit(f"FAIL: expected integer/shape refusal for {msg}")


def check_api_boundaries() -> dict[str, int]:
    checks = 0
    for bits in range(1, 11):
        for complex_ in (False, True):
            moduli = choose_moduli(bits, complex_)
            import math
            need(math.prod(p for p, _ in moduli) >= (1 << (bits + 9)) + 1,
                 "small positive modulus plan")
            need(plan_summary(bits, complex_)["n_mod"] == len(moduli), "small plan summary")
            checks += 1
    q = [[(1, 0, 0, 0)]]
    for fn, label in (
        (lambda: rns_dot([0.5], [2], [251]), "fractional dot"),
        (lambda: rns_dot([1], [2], [4, 2]), "noncoprime dot moduli"),
        (lambda: symmetric_gram_ozaki([[1.9]]), "fractional Gram"),
        (lambda: concat_general_ozaki([[1], [1, 2]], [[1]]), "ragged matrix"),
        (lambda: sum_paired_ozaki([[1]], [[1.9]]), "fractional paired"),
        (lambda: quat_gemm_int([[(1.9, 0, 0, 0)]], q), "fractional quaternion"),
        (lambda: quat_mod_gemm(q, q, 7, 0, 0), "invalid witness"),
        (lambda: quat_mod_gemm(q, q, (1 << 32) + 7, 0, 0), "modulus range"),
        (lambda: quat_gemm_rns(q, q, [7, 7]), "duplicate moduli"),
    ):
        expect_invalid(fn, label)
        checks += 1
    # A legal modulus above the default prime pool also gives an exact result.
    # p=65537 admits the witness x=256,y=0; the default small-modulus path is unchanged.
    q2 = [[(-100, 1, 2, 3)]]
    got = quat_mod_gemm(q2, q2, 65537, 256, 0)
    need(got == [[tuple(v % 65537 for v in quat_gemm_int(q2, q2)[0][0])]], "modular exact result")
    checks += 1
    p_large = 2147483629
    witness = pow(2, (p_large-1)//4, p_large)
    need((witness*witness+1) % p_large == 0, "large prime witness")
    expect_invalid(lambda: quat_mod_gemm([q[0]*8], q*8, p_large, witness, 0),
                   "conservative int64 accumulator bound")
    checks += 1
    budget = surplus_round_crossing(n=1000, delta_denom=10**10)
    coefficient = 10 * 1000 * ((1 << 30) + 1) * 10**10
    passing = budget["dd_max_passing_rounds"]
    failing = budget["dd_first_failing_rounds"]
    need(passing > 10**7 and failing == passing+1 and
         passing*coefficient < (1 << 134) <= failing*coefficient,
         "uncapped strict round boundary")
    checks += 1
    return {"checks": checks}


def _int_matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    m, k, n = len(a), len(a[0]), len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)] for i in range(m)]


def _transpose_int(a: list[list[int]]) -> list[list[int]]:
    m, n = len(a), len(a[0])
    return [[a[i][j] for i in range(m)] for j in range(n)]


def check_ozaki() -> dict[str, object]:
    join = ozaki_schedule_report(JOIN_ORDER_MAX, 102)
    need(join["beta"] == 17 and join["slices"] == 6, "join beta/slices")
    need(join["one_slice_fits_fp64"] is True, "one-slice gram fits fp64")
    need(join["concat_fits_fp64"] is True, "concat fits fp64")
    need(join["sum_pair_fits_fp64"] is False, "sum-pair must overflow at 152642")
    need(join["sum_pair_max_safe_n"] == 131074, "sum-pair safe n cap")
    need(join["symmetric_gram_width_k_calls"] == 21, "symmetric gram calls")
    need(join["concat_launches"] == 21 and join["concat_width_k_flops"] == 36, "concat flops")
    need(join["beta16_sum_pair_fits_fp64"] is True and join["beta16_sum_pair_calls"] == 28, "beta=16 sum-pair")

    tree = ozaki_schedule_report(TREE_ORDER_MAX, 102)
    need(tree["beta"] == 18 and tree["one_slice_fits_fp64"] is True, "tree one-slice")

    # End-to-end exact multi-slice checks with negative entries.
    a = [[(1 << 40) - 13, -(1 << 35) + 7, 123456789, -987654321],
         [-(1 << 38) + 5, (1 << 30) + 19, -(1 << 42) + 3, 424242]]
    b = [[(1 << 37) - 11, -(1 << 29) + 3],
         [-(1 << 33) + 1, (1 << 41) - 17],
         [7777777, -(1 << 20) + 9],
         [-(1 << 39) + 23, 55555]]
    gram_truth = _int_matmul(a, _transpose_int(a))
    gram_got, gram_calls = symmetric_gram_ozaki(a, target_bits=102, beta=17)
    need(gram_got == gram_truth and gram_calls == 21, "symmetric_gram_ozaki exactness")

    gen_truth = _int_matmul(a, b)
    concat_got, concat_launches, concat_flops = concat_general_ozaki(a, b, target_bits=102, beta=17)
    need(concat_got == gen_truth and concat_launches == 21 and concat_flops == 36, "concat_general_ozaki exactness")

    sp_got, sp_calls = sum_paired_ozaki(a, b, target_bits=102, beta=16)
    need(sp_got == gen_truth and sp_calls == 28, "sum_paired_ozaki beta=16 exactness")

    # Guard must refuse sum-paired overflow at K=152642, beta=17 without allocating big matrices.
    expect_value_error(
        lambda: sum_paired_ozaki([[1] * JOIN_ORDER_MAX], [[1]] * JOIN_ORDER_MAX, target_bits=102, beta=17),
        "sum_paired_ozaki overflow guard",
    )

    witnesses = inertia_sign_flip_witnesses()
    need(witnesses["missed_negative"]["sign_flipped"] is True, "missed negative flip")
    need(witnesses["missed_negative"]["dd_exact"] is True, "missed negative dd")
    need(witnesses["spurious_negative"]["sign_flipped"] is True, "spurious negative flip")
    need(witnesses["spurious_negative"]["dd_exact"] is True, "spurious negative dd")

    surplus = surplus_round_crossing(JOIN_ORDER_MAX, complex_front=False)
    need(surplus["fp64_passes_round_1"] is False, "fp64 fails round 1")
    need(surplus["dd_max_passing_rounds"] == 13287, "dd crossing at 13287")
    need(surplus["dd_first_failing_rounds"] == 13288, "dd fails at 13288")

    return {
        "join_beta": join["beta"],
        "sum_pair_overflow": join["sum_pair_overflow"],
        "sum_pair_max_safe_n": join["sum_pair_max_safe_n"],
        "sym_gram_calls": gram_calls,
        "concat_launches": concat_launches,
        "concat_flops": concat_flops,
        "beta16_sum_pair_calls": sp_calls,
        "missed_neg_exact": witnesses["missed_negative"]["exact"],
        "missed_neg_fp64": witnesses["missed_negative"]["fp64"],
        "spurious_neg_exact": witnesses["spurious_negative"]["exact"],
        "spurious_neg_fp64": witnesses["spurious_negative"]["fp64"],
        "dd_max_rounds": surplus["dd_max_passing_rounds"],
    }


def check_rns() -> dict[str, object]:
    p180_r = plan_summary(180, complex_=False)
    p180_c = plan_summary(180, complex_=True)
    p204_r = plan_summary(204, complex_=False)
    p204_c = plan_summary(204, complex_=True)
    need(p180_r["n_chan"] == 25 and p180_r["n_mod"] == 25, "real 180 channels")
    need(p180_c["n_chan"] == 58 and p180_c["split_count"] == 20 and p180_c["inert_count"] == 6, "complex 180 channels")
    need(p204_r["n_chan"] == 28 and p204_c["n_chan"] == 68, "204 channels")

    bounds = kulisch_vs_aligned_bounds(1 << 24)
    need(bounds["aligned_fits_2_131"] is True, "aligned fits 2^131")
    need(bounds["rns62_holds_aligned"] is False and bounds["rns84_holds_aligned"] is False, "rns62/84 too narrow")
    need(bounds["kulisch_fits_2_4221"] is True, "kulisch fits 2^4221")
    need(bounds["unaligned_place_span"] == 4090, "place span 4090")

    mods_122 = [p for p, _ in choose_moduli(131 - REDUNDANT_BITS, complex_=False)]
    # Aligned exact dot passes.
    xs = [100, -80, 40, -20]
    ys = [90, 70, -30, 10]
    got_dot, _ = rns_dot(xs, ys, mods_122)
    need(got_dot == sum(a * b for a, b in zip(xs, ys)), "aligned rns_dot")

    # Unaligned extreme span (2^1500) and saturated row both refused by Cauchy gate.
    expect_value_error(lambda: rns_dot([1 << 1500, 1], [1, 1], mods_122), "unaligned 1501b dot")
    mods_32 = [p for p, _ in choose_moduli(32, complex_=False)]
    expect_value_error(lambda: rns_dot([1 << 16] * (1 << 16), [1 << 16] * (1 << 16), mods_32), "saturated row")

    # Exact dropped-bit interval enclosure.
    fine = [-(1 << 18) + 11, (1 << 20) + 5, 7, -(1 << 16) - 3, (1 << 22) + 9]
    iv = dropped_bit_interval(fine, 1 << 10)
    need(iv["enclosure_holds"] is True and iv["center"] != iv["true_sum"], "dropped-bit enclosure")

    guard = int32_tile_guard(128)
    need(guard["launched_step"] == 130944 and guard["launched_fits_int32"] is True, "launched step fits")
    need(guard["k_block_max"] == K_BLOCK_MAX and guard["k_block_max_fits_int32"] is True, "k_block_max fits")
    need(guard["overflow_step_fits_int32"] is False, "131072 overflows int32")

    return {
        "real_180_chan": p180_r["n_chan"],
        "complex_180_chan": p180_c["n_chan"],
        "real_204_chan": p204_r["n_chan"],
        "complex_204_chan": p204_c["n_chan"],
        "aligned_two_abs_bits": bounds["aligned_two_abs_bits"],
        "kulisch_signed_bits": bounds["kulisch_signed_modulus_bits"],
        "unaligned_place_span": bounds["unaligned_place_span"],
        "dropped_radius": iv["radius"],
        "tile_launched_step": guard["launched_step"],
    }


def check_quaternion() -> dict[str, object]:
    need(len(ODD_PRIMES_251) == 53 and ODD_PRIMES_251[0] == 3 and ODD_PRIMES_251[-1] == 251, "53 odd primes")
    samples = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (3, -5, 7, -11))
    partners = ((2, 1, -3, 5), (-4, 6, 1, -2))
    for p in ODD_PRIMES_251:
        x, y = lagrange_witness(p)
        need((x * x + y * y + 1) % p == 0, f"lagrange witness mod {p}")
        for q in samples:
            need(phi_inverse(phi_entries(q, p, x, y), p, x, y) == tuple(c % p for c in q), f"roundtrip mod {p}")
        for a in samples:
            for b in partners:
                via_h = tuple(c % p for c in hamilton(a, b))
                a00, a01, a10, a11 = phi_entries(a, p, x, y)
                b00, b01, b10, b11 = phi_entries(b, p, x, y)
                prod = (
                    (a00 * b00 + a01 * b10) % p,
                    (a00 * b01 + a01 * b11) % p,
                    (a10 * b00 + a11 * b10) % p,
                    (a10 * b01 + a11 * b11) % p,
                )
                need(phi_inverse(prod, p, x, y) == via_h, f"homomorphism mod {p}")

    # Torture cases that silently wrapped under unreduced ctypes.c_int32 packing.
    torture = [
        ("pow2_31", [[(1 << 31, 0, 0, 0)]], [[(1, 0, 0, 0)]]),
        ("neg_pow2_31_minus_1", [[(-(1 << 31) - 1, 0, 0, 0)]], [[(1, 0, 0, 0)]]),
        ("pow2_100", [[(1 << 100, -(1 << 99), 1 << 98, -(1 << 97))]], [[(-3, 5, -7, 11)]]),
        ("pow2_150", [[(-(1 << 150) - 7, 1 << 149, -(1 << 148), 1 << 147)]], [[(1 << 10, -(1 << 9), 1 << 8, -(1 << 7))]]),
        (
            "cancel_pow2_120",
            [[(1 << 120, -(1 << 120), 1 << 120, -(1 << 120)), (3, -5, 7, -11), (-(1 << 120), 1 << 120, -(1 << 120), 1 << 120)]],
            [[(1 << 40, 1 << 40, -(1 << 40), 1 << 40)], [(2, -4, 6, -8)], [(1 << 40, 1 << 40, -(1 << 40), 1 << 40)]],
        ),
    ]
    for label, left, right in torture:
        got = quat_gemm_rns(left, right, ODD_PRIMES_251)
        exact = quat_gemm_int(left, right)
        need(got == exact, f"quaternion torture {label}")

    expect_value_error(
        lambda: quat_gemm_rns([[(1 << 170, 0, 0, 0)]], [[(1, 0, 0, 0)]], ODD_PRIMES_251),
        "quaternion CRT overflow guard",
    )
    return {
        "odd_primes": len(ODD_PRIMES_251),
        "torture_cases": len(torture),
        "bit_errors": 0,
    }


def main() -> None:
    report = {
        "api_boundaries": check_api_boundaries(),
        "ozaki": check_ozaki(),
        "rns": check_rns(),
        "quaternion": check_quaternion(),
        "verdict": "CERTIFIED_RNS_SCHUR_ALL_PASS",
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
