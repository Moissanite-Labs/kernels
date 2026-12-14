"""Standalone deterministic CPU verification suite for DetReduce-Core Fix A / Fix B2 & TSD parity.

Pure Python standard library, zero bare asserts, bit-identical across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from detreduce_core.detreduce_core import (  # noqa: E402
    E2M1_MAX,
    E2M1_POS_VALUES,
    FP8_E4M3_MAX,
    FP8_E4M3_POS_VALUES,
    ceil_pow2,
    fix_a_sequence_global_scale,
    fix_a_split_kv_attention,
    fix_b2_split_k_gemm,
    int64_tree_sum_checked,
    max_ulp_diff_fp32,
    mufu_ex2_fp32,
    quantize_e2m1_rtn,
    quantize_fp8_e4m3_pos_rtn,
    quantize_nvfp4_blocks16,
    round_fp32,
    safe_radix_shift,
    sha256_fp32_bytes,
    simulate_detreduce_tsd_parity,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"DETREDUCE_CHECK_FAILED: {msg}")


def test_fp8_e4m3_and_e2m1_tables() -> dict[str, object]:
    _check(len(FP8_E4M3_POS_VALUES) == 127, "expected 127 FP8 E4M3 non-negative values")
    _check(FP8_E4M3_POS_VALUES[0] == 0.0, "FP8 E4M3 zero mismatch")
    _check(FP8_E4M3_POS_VALUES[1] == (2.0 ** -9), "FP8 E4M3 subnormal mismatch")
    _check(FP8_E4M3_POS_VALUES[-1] == 448.0, "FP8 E4M3 max mismatch")
    _check(len(E2M1_POS_VALUES) == 8 and E2M1_MAX == 6.0, "E2M1 table mismatch")
    # Ties-to-even checks on E2M1 midpoints: 0.25 -> idx 0 (0.0), 0.75 -> idx 2 (1.0), 2.5 -> idx 4 (2.0)
    _check(quantize_e2m1_rtn(0.25) == 0.0, "E2M1 tie-to-even 0.25 failed")
    _check(quantize_e2m1_rtn(0.75) == 1.0, "E2M1 tie-to-even 0.75 failed")
    _check(quantize_e2m1_rtn(2.5) == 2.0, "E2M1 tie-to-even 2.5 failed")
    _check(quantize_e2m1_rtn(-5.0) == -4.0, "E2M1 tie-to-even -5.0 failed")
    # Power-of-2 ceiling associativity
    for v, expected in ((0.5, 0.5), (0.5001, 1.0), (1.0, 1.0), (3.9, 4.0), (4.0, 4.0)):
        _check(ceil_pow2(v) == expected, f"ceil_pow2({v}) != {expected}")
    _check(quantize_fp8_e4m3_pos_rtn(500.0) == FP8_E4M3_MAX, "E4M3 clamp failed")
    return {"pass": True, "fp8_count": len(FP8_E4M3_POS_VALUES), "e2m1_count": len(E2M1_POS_VALUES)}


def test_batch_amax_leak_vs_fix_a() -> dict[str, object]:
    """Reproduce dynamic batch-amax leak (4/4 distinct digests) and verify Fix A 0-ULP invariance (1/4)."""
    rng = random.Random(101)
    seq_target = [rng.gauss(0.0, 1.0) for _ in range(64)]
    sibling_scales = (1.0, 4.0, 16.0, 64.0)

    dyn_digests: list[str] = []
    dyn_outputs: list[list[float]] = []
    fix_a_digests: list[str] = []
    fix_a_outputs: list[list[float]] = []

    for mult in sibling_scales:
        sibling = [rng.gauss(0.0, mult) for _ in range(64)]
        batch_amax = max(max(abs(x) for x in seq_target), max(abs(x) for x in sibling))
        s_dyn = batch_amax / (E2M1_MAX * FP8_E4M3_MAX)
        deq_dyn, _ = quantize_nvfp4_blocks16(seq_target, s_dyn, use_fp32_global=True)
        dyn_outputs.append(deq_dyn)
        dyn_digests.append(sha256_fp32_bytes(deq_dyn))

        s_fix_a = fix_a_sequence_global_scale(seq_target)
        deq_fix_a, _ = quantize_nvfp4_blocks16(seq_target, s_fix_a, use_fp32_global=True)
        fix_a_outputs.append(deq_fix_a)
        fix_a_digests.append(sha256_fp32_bytes(deq_fix_a))

    dyn_unique = len(set(dyn_digests))
    fix_a_unique = len(set(fix_a_digests))
    dyn_max_ulp = max(max_ulp_diff_fp32(dyn_outputs[0], o) for o in dyn_outputs[1:])
    fix_a_max_ulp = max(max_ulp_diff_fp32(fix_a_outputs[0], o) for o in fix_a_outputs[1:])

    _check(dyn_unique == 4 and dyn_max_ulp > 0, "expected dynamic batch amax leak negative control")
    _check(fix_a_unique == 1 and fix_a_max_ulp == 0, "Fix A must be 0-ULP batch invariant")
    return {
        "pass": True,
        "dyn_batch_unique_digests": dyn_unique,
        "dyn_batch_max_ulp": dyn_max_ulp,
        "fix_a_unique_digests": fix_a_unique,
        "fix_a_max_ulp": fix_a_max_ulp,
    }


def test_int64_overflow_vs_q_safe() -> dict[str, object]:
    """Reproduce fixed Q=30 int64 wraparound overflow and verify Q_safe guarantees 0 overflow."""
    n_terms = 4096
    big_terms = [2.5e6] * n_terms
    # Naive fixed Q=30: 4096 * 2.5e6 * 2^30 > 1.09e19 > 2^63 - 1 -> wraparound!
    _, ratio_naive, ovf_naive = int64_tree_sum_checked(big_terms, q_shift=30, n_splits=4)
    _check(ovf_naive and ratio_naive > 1.0, "expected fixed Q=30 overflow negative control")

    # Adaptive Q_safe guarantees L1/2^63 <= 0.5 and zero overflow across arbitrary splits
    q_safe = safe_radix_shift(max(abs(x) for x in big_terms), n_terms)
    ref_sum, ratio_safe, ovf_safe = int64_tree_sum_checked(big_terms, q_shift=q_safe, n_splits=1)
    _check(not ovf_safe and ratio_safe <= 0.5, "Q_safe violated headroom bound")
    for sp in (2, 4, 8, 16):
        s_sp, r_sp, o_sp = int64_tree_sum_checked(big_terms, q_shift=q_safe, n_splits=sp)
        _check(not o_sp and r_sp <= 0.5 and s_sp == ref_sum, f"Q_safe split={sp} mismatch")

    return {
        "pass": True,
        "naive_q30_overflow": ovf_naive,
        "naive_q30_l1_ratio": round(ratio_naive, 4),
        "q_safe": q_safe,
        "q_safe_overflow": ovf_safe,
        "q_safe_l1_ratio": round(ratio_safe, 6),
    }


def _naive_fp32_split_sum(terms: list[float], n_splits: int) -> float:
    chunk = len(terms) // n_splits
    partials: list[float] = []
    for s in range(n_splits):
        acc = 0.0
        for v in terms[s * chunk : (s + 1) * chunk]:
            acc = round_fp32(acc + round_fp32(v))
        partials.append(acc)
    out = 0.0
    for p in partials:
        out = round_fp32(out + p)
    return out


def test_split_kv_and_mufu_ex2_parity() -> dict[str, object]:
    """Verify 0-ULP invariance of Fix A Split-KV attention under splits, 20 KV permutations, and MUFU.EX2."""
    rng = random.Random(2026)
    d_head = 32
    d_val = 16
    n_kv = 32
    query = [rng.gauss(0.0, 0.8) for _ in range(d_head)]
    keys = [[rng.gauss(0.0, 0.8) for _ in range(d_head)] for _ in range(n_kv)]
    values = [[rng.gauss(0.0, 1.2) for _ in range(d_val)] for _ in range(n_kv)]

    # Verify MUFU.EX2 model is genuinely perturbed (+/- 1..2 ULP) yet strictly deterministic
    ex2_diffs = [
        max_ulp_diff_fp32([mufu_ex2_fp32(-0.17 * i, perturb_ulp=2)], [round_fp32(2.0 ** round_fp32(-0.17 * i))])
        for i in range(1, 20)
    ]
    _check(max(ex2_diffs) == 2 and min(ex2_diffs) >= 1, "MUFU.EX2 +/-2 ULP model check failed")
    _check(mufu_ex2_fp32(-1.25, perturb_ulp=2) == mufu_ex2_fp32(-1.25, perturb_ulp=2), "MUFU.EX2 determinism failed")

    # Naive FP32 negative control on non-associative sum across 20 permutations
    fp32_terms = [rng.gauss(0.0, 5.0) + (1e-3 if i % 2 == 0 else -1e-3) for i in range(64)]
    fp32_perm_digests: set[str] = set()
    for _ in range(20):
        perm = list(fp32_terms)
        rng.shuffle(perm)
        fp32_perm_digests.add(sha256_fp32_bytes([_naive_fp32_split_sum(perm, n_splits=1)]))
    _check(len(fp32_perm_digests) > 1, "expected FP32 permutation drift negative control")

    # Fix A Split-KV parity across splits {1, 2, 4, 8} with MUFU.EX2 enabled
    ref = fix_a_split_kv_attention(query, keys, values, n_splits=1, use_mufu_ex2=True, perturb_ulp=2)
    split_digests = {str(ref["sha256"])}
    split_max_ulp = 0
    for sp in (2, 4, 8):
        cur = fix_a_split_kv_attention(query, keys, values, n_splits=sp, use_mufu_ex2=True, perturb_ulp=2)
        split_digests.add(str(cur["sha256"]))
        ulp = max_ulp_diff_fp32(ref["output"], cur["output"])  # type: ignore[arg-type]
        if ulp > split_max_ulp:
            split_max_ulp = ulp
    _check(len(split_digests) == 1 and split_max_ulp == 0, "Fix A Split-KV split parity failed")

    # Fix A Split-KV parity across 20 random KV permutations
    perm_digests = {str(ref["sha256"])}
    perm_max_ulp = 0
    indices = list(range(n_kv))
    for _ in range(20):
        rng.shuffle(indices)
        k_perm = [keys[i] for i in indices]
        v_perm = [values[i] for i in indices]
        cur = fix_a_split_kv_attention(query, k_perm, v_perm, n_splits=4, use_mufu_ex2=True, perturb_ulp=2)
        perm_digests.add(str(cur["sha256"]))
        ulp = max_ulp_diff_fp32(ref["output"], cur["output"])  # type: ignore[arg-type]
        if ulp > perm_max_ulp:
            perm_max_ulp = ulp
    _check(len(perm_digests) == 1 and perm_max_ulp == 0, "Fix A Split-KV 20-perm parity failed")

    # Also check exact exp2 vs MUFU.EX2 stays tightly bounded in absolute error (< 1e-5)
    ref_exact = fix_a_split_kv_attention(query, keys, values, n_splits=1, use_mufu_ex2=False)
    mufu_vs_exact_ulp = max_ulp_diff_fp32(ref["output"], ref_exact["output"])  # type: ignore[arg-type]
    mufu_vs_exact_max_abs = max(
        abs(a - b) for a, b in zip(ref["output"], ref_exact["output"])  # type: ignore[arg-type]
    )
    _check(mufu_vs_exact_max_abs < 1e-5, f"MUFU.EX2 vs exact exp2 abs diff too large: {mufu_vs_exact_max_abs}")

    return {
        "pass": True,
        "fp32_perm_unique_digests": len(fp32_perm_digests),
        "fix_a_split_unique_digests": len(split_digests),
        "fix_a_split_max_ulp": split_max_ulp,
        "fix_a_20perm_unique_digests": len(perm_digests),
        "fix_a_20perm_max_ulp": perm_max_ulp,
        "mufu_vs_exact_ulp": mufu_vs_exact_ulp,
        "mufu_vs_exact_max_abs_diff": round(mufu_vs_exact_max_abs, 9),
        "max_l1_ratio": round(float(ref["max_l1_ratio"]), 6),  # type: ignore[arg-type]
    }


def test_fix_b2_split_k_gemm() -> dict[str, object]:
    """Verify 1-pass Fix B2 unit-scale NVFP4 Split-K GEMM achieves 0-ULP across splits and 64x scale."""
    rng = random.Random(303)
    k_dim = 128
    a_row = [rng.gauss(0.0, 2.0) for _ in range(k_dim)]
    a_row[17] = 120.0  # 60x spike well inside unit-scale E4M3*E2M1=2688 range
    b_cols = [[rng.gauss(0.0, 1.5) for _ in range(k_dim)] for _ in range(8)]

    ref = fix_b2_split_k_gemm(a_row, b_cols, n_splits=1)
    digests = {str(ref["sha256"])}
    max_ulp = 0
    for sp in (2, 4, 8):
        cur = fix_b2_split_k_gemm(a_row, b_cols, n_splits=sp)
        digests.add(str(cur["sha256"]))
        ulp = max_ulp_diff_fp32(ref["output"], cur["output"])  # type: ignore[arg-type]
        if ulp > max_ulp:
            max_ulp = ulp
    _check(len(digests) == 1 and max_ulp == 0, "Fix B2 Split-K GEMM parity failed")
    return {
        "pass": True,
        "split_unique_digests": len(digests),
        "split_max_ulp": max_ulp,
        "max_l1_ratio": round(float(ref["max_l1_ratio"]), 6),  # type: ignore[arg-type]
    }


def test_detreduce_tsd_rl_parity() -> dict[str, object]:
    """Verify DetReduce-TSD eliminates rollout-trainer drift bias and ESS collapse."""
    res = simulate_detreduce_tsd_parity(seed=20261204, g_rollouts=96, n_trials=120)
    regimes = res["regimes"]
    _check(isinstance(regimes, dict), "regimes must be dict")
    l1024 = regimes["L=1024"]
    l2048 = regimes["L=2048"]
    _check(l1024["fix_a_0ulp_rmse"] < 0.5 * l1024["no_is_rmse"], "Fix A must cut L=1024 TSD RMSE >2x vs No-IS")
    _check(abs(l1024["fix_a_0ulp_bias"]) < 0.25 * abs(l1024["no_is_bias"]), "Fix A must cut L=1024 TSD bias >4x")
    _check(l2048["capped_is_ess_frac"] < 0.25, "expected Capped-IS ESS collapse at L=2048")
    _check(l2048["fix_a_ess_frac"] == 1.0, "Fix A must maintain 100% ESS")
    _check(l2048["fix_a_0ulp_rmse"] < 0.5 * l2048["capped_is_rmse"], "Fix A must cut L=2048 RMSE >2x vs Capped-IS")
    return {
        "pass": True,
        "L1024_no_is_rmse": l1024["no_is_rmse"],
        "L1024_fix_a_rmse": l1024["fix_a_0ulp_rmse"],
        "L2048_capped_is_ess_frac": l2048["capped_is_ess_frac"],
        "L2048_capped_is_rmse": l2048["capped_is_rmse"],
        "L2048_fix_a_rmse": l2048["fix_a_0ulp_rmse"],
    }


def test_fail_closed_validation() -> dict[str, object]:
    """Verify invalid/non-finite inputs fail closed with explicit exceptions."""
    caught = 0
    bad_calls = (
        lambda: ceil_pow2(float("nan")),
        lambda: ceil_pow2(float("inf")),
        lambda: quantize_nvfp4_blocks16([1.0] * 15, 1.0),
        lambda: int64_tree_sum_checked([1.0, 2.0, 3.0], q_shift=10, n_splits=2),
        lambda: safe_radix_shift(-1.0, 16),
    )
    for fn in bad_calls:
        try:
            fn()
        except (ValueError, TypeError):
            caught += 1
    _check(caught == len(bad_calls), f"expected {len(bad_calls)} fail-closed rejections, got {caught}")
    return {"pass": True, "rejected_controls": caught}


def run_all() -> dict[str, object]:
    results = {
        "fp8_e2m1_tables": test_fp8_e4m3_and_e2m1_tables(),
        "batch_amax_leak_vs_fix_a": test_batch_amax_leak_vs_fix_a(),
        "int64_overflow_vs_q_safe": test_int64_overflow_vs_q_safe(),
        "split_kv_mufu_ex2_parity": test_split_kv_and_mufu_ex2_parity(),
        "fix_b2_split_k_gemm": test_fix_b2_split_k_gemm(),
        "detreduce_tsd_rl_parity": test_detreduce_tsd_rl_parity(),
        "fail_closed_validation": test_fail_closed_validation(),
    }
    overall = all(bool(v.get("pass")) for v in results.values())
    _check(overall, "one or more checks failed")
    return {"schema": "detreduce_core_verify.v1", "overall_pass": overall, "checks": results}


def main() -> int:
    report = run_all()
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
