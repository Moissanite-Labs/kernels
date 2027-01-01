"""Certified RNS and Ozaki Schur arithmetic for exact integer matrix products."""

from __future__ import annotations

from .aligned_crt_rns import (
    DIGIT_BITS,
    INERT_MODULI,
    K_BLOCK_MAX,
    REAL_MODULI,
    REDUNDANT_BITS,
    SPLIT_MODULI,
    TILE_K,
    choose_moduli,
    crt_signed,
    dropped_bit_interval,
    int32_tile_guard,
    kulisch_vs_aligned_bounds,
    plan_summary,
    rns_dot,
)
from .ozaki_schur import (
    concat_general_ozaki,
    dd_dot,
    fp64_dot,
    inertia_sign_flip_witnesses,
    ozaki_schedule_report,
    sum_paired_ozaki,
    surplus_round_crossing,
    symmetric_gram_ozaki,
)
from .quat_m2_rns import (
    ODD_PRIMES_251,
    crt_product_ok,
    lagrange_witness,
    quat_gemm_int,
    quat_gemm_rns,
    quat_mod_gemm,
)

__all__ = [
    "DIGIT_BITS",
    "INERT_MODULI",
    "K_BLOCK_MAX",
    "ODD_PRIMES_251",
    "REAL_MODULI",
    "REDUNDANT_BITS",
    "SPLIT_MODULI",
    "TILE_K",
    "choose_moduli",
    "concat_general_ozaki",
    "crt_product_ok",
    "crt_signed",
    "dd_dot",
    "dropped_bit_interval",
    "fp64_dot",
    "inertia_sign_flip_witnesses",
    "int32_tile_guard",
    "kulisch_vs_aligned_bounds",
    "lagrange_witness",
    "ozaki_schedule_report",
    "plan_summary",
    "quat_gemm_int",
    "quat_gemm_rns",
    "quat_mod_gemm",
    "rns_dot",
    "sum_paired_ozaki",
    "surplus_round_crossing",
    "symmetric_gram_ozaki",
]
