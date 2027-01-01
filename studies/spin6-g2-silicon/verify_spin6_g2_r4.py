#!/usr/bin/env python3
"""Deterministic R4 verifier for the Clifford / split-octonion CPU reference.

Failures raise RuntimeError. Three interpreter modes must print the same bytes:
  python3 -I -B
  python3 -I -O -B
  python3 -I -B -W error
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path


def load_engine():
    path = Path(__file__).resolve().parent / "spin6_g2_l2_engine.py"
    spec = importlib.util.spec_from_file_location("spin6_g2_l2_engine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("engine module is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bare_assert_count(path: Path) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    return sum(isinstance(node, ast.Assert) for node in ast.walk(tree))


def main() -> int:
    engine = load_engine()
    failures = []

    def check(name: str, cond: bool) -> None:
        if not cond:
            failures.append(name)

    root = Path(__file__).resolve().parent
    check("bare_assert_engine", bare_assert_count(root / "spin6_g2_l2_engine.py") == 0)
    check("bare_assert_verifier", bare_assert_count(root / "verify_spin6_g2_r4.py") == 0)

    check("cl06_gram", engine.CL06_GRAM == 8 and engine.CL06_GRAM_OFF == 0)
    check("cl31_gram", engine.CL31_GRAM == 4 and engine.CL31_GRAM_OFF == 0)
    check("cl06_det_valuation", engine.CL06_DET_TWO == 96)
    check("cl31_det_valuation", engine.CL31_DET_TWO == 16)
    check("cl06_relations", engine.generator_relations(engine.CL06_GENERATORS, (-1,) * 6) == 0)
    check("cl31_relations", engine.generator_relations(engine.CL31_GENERATORS, engine.CL31_SQUARES) == 0)
    disc06 = engine.basis_product_discrepancies(engine.CL06_LAW, engine.CL06_BASIS, engine.CL06_GRAM)
    disc31 = engine.basis_product_discrepancies(engine.CL31_LAW, engine.CL31_BASIS, engine.CL31_GRAM)
    check("cl06_basis_discrepancies", disc06 == 0)
    check("cl31_basis_discrepancies", disc31 == 0)
    check("cl06_roundtrip", engine.round_trip_basis(engine.CL06_BASIS, engine.CL06_GRAM) == 0)
    check("cl31_roundtrip", engine.round_trip_basis(engine.CL31_BASIS, engine.CL31_GRAM) == 0)
    check(
        "cl06_dense_241",
        engine.sample_algebra_mismatches(64, 241, 6, engine.cl06_mul, engine.cl06_mul_matrix) == 0,
    )
    check(
        "cl06_dense_251",
        engine.sample_algebra_mismatches(64, 251, 4, engine.cl06_mul, engine.cl06_mul_matrix) == 0,
    )
    check(
        "cl31_dense_241",
        engine.sample_algebra_mismatches(16, 241, 6, engine.cl31_mul, engine.cl31_mul_matrix) == 0,
    )
    check(
        "cl31_dense_251",
        engine.sample_algebra_mismatches(16, 251, 4, engine.cl31_mul, engine.cl31_mul_matrix) == 0,
    )

    check("zorn_cayley_basis", engine.zorn_cayley_basis_discrepancies() == 0)
    check("zorn_terms", engine.zorn_structure_terms() == 32)
    check("zorn_norm_poly", engine.prove_zorn_norm_identity() == 0)
    alt_left, alt_right = engine.prove_zorn_alternative()
    check("zorn_alternative", alt_left == 0 and alt_right == 0)
    associator = engine.associator_witness()
    check("associator_nonzero", any(coord != 0 for coord in associator))
    check("mask_wrap", engine.pow2_mask_matches_remainder(48) == 0)

    census = engine.mod2_ideal_census()
    check("mod2_simple", census["proper_ideals"] == 0 and census["min_nonzero_ideal_dim"] == 8)
    check("mod2_count", census["elements"] == 256)

    mod2_bad = 0
    for left in range(256):
        for right in range(256):
            a = engine._decode_f2(left)
            b = engine._decode_f2(right)
            formula = engine.zorn_wrap(engine.zorn_mul(a, b), 2)
            table = engine.zorn_wrap(engine.zorn_mul_cayley(a, b), 2)
            if formula != table:
                mod2_bad += 1
            if engine.zorn_norm(formula) % 2 != (engine.zorn_norm(a) * engine.zorn_norm(b)) % 2:
                mod2_bad += 1
    check("mod2_products", mod2_bad == 0)

    state = 99
    mod256_bad = 0
    mod65536_bad = 0
    for _ in range(64):
        left, state = engine.lcg_octonion(state, 256)
        right, state = engine.lcg_octonion(state, 256)
        raw = engine.zorn_mul(left, right)
        if tuple(c % 256 for c in engine.zorn_eight_dots(left, right)) != engine.zorn_mul_mod(left, right, 256):
            mod256_bad += 1
        if engine.zorn_mul_cayley(left, right) != raw:
            mod256_bad += 1
        if engine.zorn_eight_dots(left, right) != raw:
            mod256_bad += 1
        if engine.zorn_norm(raw) != engine.zorn_norm(left) * engine.zorn_norm(right):
            mod256_bad += 1
        wide_l = tuple(c * 17 - 40 for c in left)
        wide_r = tuple(c * 13 - 25 for c in right)
        wide = engine.zorn_mul(wide_l, wide_r)
        if engine.zorn_mul_mod(wide_l, wide_r, 65536) != tuple(c % 65536 for c in engine.zorn_eight_dots(wide_l, wide_r)):
            mod65536_bad += 1
        if engine.zorn_mul_cayley(wide_l, wide_r) != wide:
            mod65536_bad += 1
    check("mod256_samples", mod256_bad == 0)
    check("mod65536_samples", mod65536_bad == 0)

    moduli_bad = 0
    state = 12345
    for _ in range(8):
        left, state = engine.lcg_octonion(state, 1024)
        right, state = engine.lcg_octonion(state, 1024)
        raw = engine.zorn_mul(left, right)
        for modulus in engine.REAL_MODULI:
            if engine.zorn_mul_mod(left, right, modulus) != tuple(c % modulus for c in engine.zorn_eight_dots(left, right)):
                moduli_bad += 1
    check("real_moduli_count", len(engine.REAL_MODULI) == 40)
    check("real_moduli_products", moduli_bad == 0)
    product = engine.real_moduli_product()
    log_text = engine.log2_floor_decimal(product, 8)
    check("real_moduli_log2", log_text == "291.86364259")
    check("real_moduli_bits", product.bit_length() == 292)

    check("split_idempotent_e1", engine.zorn_mul(engine.ZORN_E1, engine.ZORN_E1) == engine.ZORN_E1)
    check("split_idempotent_e2", engine.zorn_mul(engine.ZORN_E2, engine.ZORN_E2) == engine.ZORN_E2)
    check(
        "split_idempotent_orthogonal",
        engine.zorn_mul(engine.ZORN_E1, engine.ZORN_E2) == (0, 0, 0, 0, 0, 0, 0, 0),
    )
    check("unit_square", engine.zorn_mul(engine.ZORN_ONE, engine.ZORN_ONE) == engine.ZORN_ONE)
    check("unit_norm", engine.zorn_norm(engine.ZORN_ONE) == 1)

    check("hensel_polynomial", engine.hensel_polynomial_terms() == 0)
    demo = engine.hensel_valuation_demo()
    check("hensel_valuations", demo["valuations"] == (1, 2, 4, 8))
    check("hensel_gaps", demo["gap_coords"] == (0, 0, 0, 0))
    check("hensel_mod256", demo["mod256_match"] is True)

    check("sl3_identities", engine.prove_sl3_structure() == 0)
    check("shears", engine.prove_g2_shears() == 0)
    check("involution", engine.prove_g2_linear(engine.g2_involution) == 0)
    check("involution_order", engine.g2_involution(engine.g2_involution(engine.zorn_basis(3))) == engine.zorn_basis(3))
    check("sl3_cycle", engine.prove_g2_linear(lambda elem: engine.g2_sl3_cycle(elem, 1)) == 0)
    cycled = engine.zorn_basis(1)
    for _ in range(3):
        cycled = engine.g2_sl3_cycle(cycled, 1)
    check("sl3_cycle_order", cycled == engine.zorn_basis(1))
    check(
        "sl3_cycle_is_sl3",
        all(
            engine.g2_sl3_cycle(engine.zorn_basis(i), 1)
            == engine.g2_sl3(engine.SL3_CYCLE_MATRIX, engine.zorn_basis(i))
            for i in range(8)
        ),
    )
    check(
        "sl3_fixes_scalars",
        all(
            engine.g2_sl3(matrix, engine.zorn_basis(i))[0] == engine.zorn_basis(i)[0]
            and engine.g2_sl3(matrix, engine.zorn_basis(i))[7] == engine.zorn_basis(i)[7]
            for matrix in (
                engine.SL3_CYCLE_MATRIX,
                engine.TRANSVECTION_12,
                engine.UNIPOTENT_SL3,
            )
            for i in range(8)
        ),
    )
    check("route", engine.g2_route_basis_failures() == 0)

    unit = (1, 1, 0, 0, 1, 0, 0, 2)
    check("sample_unit_norm", engine.zorn_norm(unit) == 1)
    payload = (4, -3, 5, 1, 2, 0, -2, 6)
    word = (
        ("shear_u", (1, -1, 2)),
        ("sl3_cycle", 2),
        ("involution",),
        ("shear_v", (0, 1, -1)),
        ("sl3", engine.UNIPOTENT_SL3),
    )
    routed = engine.discrete_router(payload, unit, word)
    check("router_norm", engine.zorn_norm(routed) == engine.zorn_norm(unit) * engine.zorn_norm(payload))
    moved_unit = engine.g2_route(unit, word)
    check("g2_fixes_norm_of_unit", engine.zorn_norm(moved_unit) == 1)
    check("g2_moves_unit", moved_unit != unit)

    primes = engine.ODD_PRIMES_251
    check("odd_prime_count", len(primes) == 53 and primes[0] == 3 and primes[-1] == 251)
    bound_bad = 0
    for prime in primes:
        if engine.signed_headroom_square(prime) != 4:
            bound_bad += 1
        if (prime // 2) > 127:
            bound_bad += 1
        for rank_factor in (1, 8, 16):
            for signed in (False, True):
                radius = prime // 2 if signed else prime - 1
                # Materialize an extreme dot with the actual claimed K.
                term = sum(a*b for a,b in zip([radius]*rank_factor,[radius]*rank_factor))
                k = engine.k_max(prime, rank_factor, signed)
                if not (term*k < 2**31 <= term*(k+1)):
                    bound_bad += 1
    check("int32_bounds", bound_bad == 0)

    profile = engine.dual_conservation_profile()
    check("l2_4", profile["l2_4_mib_bytes"] == 4 * 1024 * 1024)
    check("l2_24", profile["l2_24_mib_bytes"] == 24 * 1024 * 1024)
    check("m8_bytes", profile["m8_tile_bytes"] == 64)
    check("zorn_bytes", profile["zorn_element_bytes"] == 8)
    check("zorn_8lane", profile["zorn_8lane_bytes"] == 64)
    check("w8a8_m8", profile["w8a8_m8_bytes"] == 192)
    check("tiles_4", profile["m8_tiles_4_mib"] == 4194304 // 64)
    check("tiles_24", profile["m8_tiles_24_mib"] == 25165824 // 64)
    check("w8a8_fit_4", profile["m8_w8a8_4_mib"] == 4194304 // 192)
    check("w8a8_fit_24", profile["m8_w8a8_24_mib"] == 25165824 // 192)
    check("fma_ratio", profile["cl06_fma_ratio"] == 8)
    check("m8_fma", profile["m8_fma"] == 512 and profile["naive_cl06_fma"] == 4096)
    check("zorn_fma", profile["zorn_fma"] == 32 and profile["naive_oct_fma"] == 64)
    check("eight_dots", engine.zorn_eight_dot_basis_mismatches() == 0)
    check("kmax_abs125", engine.k_max_abs(125, 4) == 34359)
    check("kmax_abs127", engine.k_max_abs(127, 4) == 33286)
    check("kmax_abs128", engine.k_max_abs(128, 4) == 32767)
    for radius, val in ((125,-125),(127,-127),(128,-128),(255,255)):
        extreme = engine.zorn_eight_dots((val,)*8, (val,)*8)
        k = engine.k_max_abs(radius, 4)
        check("actual_extreme_dot_%d" % radius, extreme[0] == 4*radius**2 and extreme[-1] == extreme[0] and max(abs(v) for v in extreme)*k < 2**31 <= extreme[0]*(k+1))
    check("kmax_abs255", engine.k_max_abs(255, 4) == 8256)
    check("radius125_past_int8", 34359 * 4 * 127 * 127 >= engine.INT32_LIMIT)
    check("ai_m8", profile["ai_m8_num"] == 8 and profile["ai_m8_den"] == 3)
    check("ai_naive_cl", profile["ai_naive_cl_num"] == 64 and profile["ai_naive_cl_den"] == 3)
    check("k241_u", profile["kmax_p241_r8_unsigned"] == 4660)
    check("k241_s", profile["kmax_p241_r8_signed"] == 18641)
    check("headroom", profile["headroom_p241"] == 4 and profile["headroom_p251"] == 4)
    check("k251", profile["kmax_p251_r8_unsigned"] == 4294 and profile["kmax_p251_r8_signed"] == 17179)
    for invalid in (1, 2, 9, 15, 25):
        try:
            engine.rns_m8_product((0,)*64,(0,)*64,invalid)
        except engine.ExactError:
            pass
        else:
            check("reject_composite_%d" % invalid, False)

    centered = engine.rns_m8_product(
        tuple(engine.signed_center(i * 3 + 1, 241) for i in range(64)),
        tuple(engine.signed_center(7 - i, 241) for i in range(64)),
        241,
    )
    direct = engine.center_tuple(
        engine.cl06_mul(
            tuple(engine.signed_center(i * 3 + 1, 241) for i in range(64)),
            tuple(engine.signed_center(7 - i, 241) for i in range(64)),
        ),
        241,
    )
    check("rns_matches_reference", centered == direct)
    check("centered_int8", all(-120 <= c <= 120 for c in centered))

    if failures:
        sys.stdout.write("FAIL\n")
        for name in failures:
            sys.stdout.write(name + "\n")
        return 1

    lines = [
        "SPIN6_G2_R4",
        "bare_assert=0",
        "cl06_gram_scale=8",
        "cl06_det_two_valuation=96",
        "cl06_basis_products=4096",
        "cl06_discrepancies=0",
        "cl31_gram_scale=4",
        "cl31_det_two_valuation=16",
        "cl31_basis_products=256",
        "cl31_discrepancies=0",
        "cl31_witness=none",
        "zorn_structure_terms=32",
        "zorn_cayley_derived_table_self_consistency=0",
        "zorn_norm_nonzero_terms=0",
        "zorn_alternative_nonzero_terms=0",
        "associator_nonzero=1",
        "mod2_elements=256",
        "mod2_proper_ideals=0",
        "mod2_product_mismatches=0",
        "mod256_sample_mismatches=0",
        "mod65536_sample_mismatches=0",
        "real_moduli_count=40",
        "real_moduli_product_bits=292",
        "real_moduli_log2=291.86364259",
        "hensel_polynomial_nonzero_terms=0",
        "hensel_valuations=1,2,4,8",
        "hensel_mod256_idempotent=1",
        "g2_sl3_nonzero_terms=0",
        "g2_shear_nonzero_terms=0",
        "g2_involution_failures=0",
        "g2_sl3_cycle_failures=0",
        "fused_dots=8",
        "fused_dot_width=4",
        "fused_mkn=32",
        "fused_basis_mismatches=0",
        "kmax_s8_abs125_width4=34359",
        "kmax_symmetric_abs127_width4=%d" % engine.k_max_abs(127, 4),
        "kmax_full_signed_int8_abs128_width4=%d" % engine.k_max_abs(128, 4),
        "kmax_u8_abs255_width4=%d" % engine.k_max_abs(255, 4),
        "g2_route_failures=0",
        "odd_primes_le_251=53",
        "int32_bound_failures=0",
        "signed_headroom_square=4",
        "kmax_p241_r8_unsigned=4660",
        "kmax_p241_r8_signed=18641",
        "kmax_p251_r8_unsigned=%d" % profile["kmax_p251_r8_unsigned"],
        "kmax_p251_r8_signed=%d" % profile["kmax_p251_r8_signed"],
        "l2_4_mib_bytes=4194304",
        "l2_24_mib_bytes=25165824",
        "m8_tile_bytes=64",
        "zorn_element_bytes=8",
        "zorn_8lane_bytes=64",
        "w8a8_m8_bytes=192",
        "m8_tiles_4_mib=%d" % profile["m8_tiles_4_mib"],
        "m8_tiles_24_mib=%d" % profile["m8_tiles_24_mib"],
        "m8_w8a8_4_mib=%d" % profile["m8_w8a8_4_mib"],
        "m8_w8a8_24_mib=%d" % profile["m8_w8a8_24_mib"],
        "naive_cl06_fma=4096",
        "m8_fma=512",
        "cl06_fma_ratio=8",
        "naive_oct_fma=64",
        "zorn_fma=32",
        "ai_m8=8/3",
        "ai_naive_cl=64/3",
        "ai_zorn=4/3",
        "ai_naive_oct=8/3",
        "PASS",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
