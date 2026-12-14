"""Deterministic CPU stress & invariance test suite for qsafe_logbary_tsd.

Pure Python standard library, zero bare asserts, bit-identical JSON across
-I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qsafe_logbary_tsd.detreduce_tsd import (  # noqa: E402
    bf16_anchor_weighted_sum,
    bf16_sterbenz_sub,
    ceil_pow2,
    detreduce_sequence_logprobs,
    evaluate_mopd_grpo_tsd_regime,
    max_ulp_diff_bf16,
    max_ulp_diff_fp32,
    qsafe_int64_tree_sum,
    qsafe_segmented_reduce,
    round_bf16_bits,
    round_bf16_float,
    round_fp32,
    safe_radix_shift,
    sha256_fp32_bytes,
)
from qsafe_logbary_tsd.log_barycenter_kbias import (  # noqa: E402
    RoPELinearBranchObstructionError,
    compute_kbias_log_mass_gauge_shift,
    guard_positive_linear_branch,
    qsafe_hybrid_ark_kbias_attention,
    qsafe_log_barycenter_merge_branches,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"QSAFE_LOGBARY_TSD_TEST_FAIL: {msg}")


def _naive_fp32_sum(xs: list[float]) -> float:
    acc = 0.0
    for v in xs:
        acc = round_fp32(acc + round_fp32(v))
    return acc


def test_t1_detreduce_permutation_split_batch_invariance() -> dict[str, object]:
    """20-permutation, multi-split, and ragged batch-composition 0-ULP stress test."""
    rng = random.Random(202612081)
    seg0 = [rng.gauss(0.0, 4.0) + (5e-4 if i % 2 == 0 else -5e-4) for i in range(64)]
    seg1 = [rng.gauss(0.0, 12.0) for i in range(37)]
    seg2 = [rng.gauss(0.0, 0.25) for i in range(29)]

    # Negative control: naive FP32 sum drifts across permutations
    naive_digests: set[str] = set()
    for _ in range(20):
        perm = list(seg0)
        rng.shuffle(perm)
        naive_digests.add(sha256_fp32_bytes([_naive_fp32_sum(perm)]))
    _check(len(naive_digests) > 1, "expected naive FP32 permutation drift negative control")

    # DetReduce-TSD: 0-ULP across splits {1, 2, 3, 5, 8} and 20 random permutations (fp32 + bf16)
    ref_f32 = qsafe_segmented_reduce(seg0, [64], n_splits=1, dtype="fp32")
    ref_bf16 = qsafe_segmented_reduce(seg0, [64], n_splits=1, dtype="bf16")
    f32_digests = {str(ref_f32["sha256"])}
    bf16_digests = {str(ref_bf16["sha256"])}
    max_ulp_f32 = 0
    max_ulp_bf16 = 0

    for sp in (2, 3, 5, 8):
        for _ in range(5):
            perm = list(seg0)
            rng.shuffle(perm)
            # Embed target segment inside varying ragged batches with huge sibling outliers
            outlier = [x * (10.0 ** sp) for x in seg1]
            packed = outlier + perm + seg2
            cur_f32 = qsafe_segmented_reduce(packed, [len(outlier), len(perm), len(seg2)], n_splits=sp, dtype="fp32")
            cur_bf16 = qsafe_segmented_reduce(packed, [len(outlier), len(perm), len(seg2)], n_splits=sp, dtype="bf16")
            out_f32 = [cur_f32["outputs"][1]]  # type: ignore[index]
            out_bf16 = [cur_bf16["outputs"][1]]  # type: ignore[index]
            u32 = max_ulp_diff_fp32(ref_f32["outputs"], out_f32)  # type: ignore[arg-type]
            u16 = max_ulp_diff_bf16(ref_bf16["outputs"], out_bf16)  # type: ignore[arg-type]
            if u32 > max_ulp_f32:
                max_ulp_f32 = u32
            if u16 > max_ulp_bf16:
                max_ulp_bf16 = u16
            f32_digests.add(sha256_fp32_bytes(out_f32))
            bf16_digests.add(str(qsafe_segmented_reduce(perm, [64], n_splits=sp, dtype="bf16")["sha256"]))

    _check(len(f32_digests) == 1 and max_ulp_f32 == 0, "DetReduce-TSD FP32 invariance failed")
    _check(len(bf16_digests) == 1 and max_ulp_bf16 == 0, "DetReduce-TSD BF16 invariance failed")
    return {
        "pass": True,
        "naive_fp32_perm_unique_digests": len(naive_digests),
        "detreduce_fp32_max_ulp": max_ulp_f32,
        "detreduce_bf16_max_ulp": max_ulp_bf16,
        "configs_verified": 20,
    }


def test_t2_mopd_grpo_rt_eq_1_stress() -> dict[str, object]:
    """Verify r_t == 1.0, 0% MOPD IS clipping, and ESS == 1.0 across multiple schedules."""
    rng = random.Random(202612082)
    configs = ((16, 64, 4, "fp32"), (24, 96, 6, "fp32"), (20, 80, 5, "bf16"))
    max_ratio_err = 0.0
    total_clipped = 0
    min_ess = 1.0
    bf16_naive_drift = 0

    for n_steps, vocab, splits, dt in configs:
        logits_seq = [
            [rng.gauss(0.0, 2.5) + (4.5 if v == (t * 7) % vocab else 0.0) for v in range(vocab)]
            for t in range(n_steps)
        ]
        tids = [(t * 7) % vocab for t in range(n_steps)]
        perm = list(range(vocab))
        rng.shuffle(perm)
        res = evaluate_mopd_grpo_tsd_regime(
            logits_seq,
            tids,
            trainer_vocab_perm=perm,
            trainer_vocab_splits=splits,
            trainer_seq_splits=min(splits, n_steps),
            dtype=dt,
        )
        _check(res["detreduce_max_ulp_diff"] == 0, f"TSD ULP != 0 for {dt}")
        _check(res["detreduce_total_lp_exact_match"] is True, f"total_lp mismatch for {dt}")
        _check(res["detreduce_sha256_match"] is True, f"sha256 mismatch for {dt}")
        max_ratio_err = max(max_ratio_err, float(res["detreduce_max_ratio_err"]))
        total_clipped += int(res["detreduce_is_clipped_count"])
        min_ess = min(min_ess, float(res["detreduce_ess_frac"]))
        if dt == "bf16":
            bf16_naive_drift = int(res["naive_max_ulp_diff"])

    _check(max_ratio_err == 0.0 and total_clipped == 0 and min_ess == 1.0, "r_t == 1 contract broken")
    _check(bf16_naive_drift > 0, "expected naive BF16 vocab-order drift")

    # Verify sequence log-prob repeatability across 3 repeated calls
    sample_logits = [[rng.gauss(0.0, 1.5) for _ in range(32)] for _ in range(8)]
    sample_ids = [i % 32 for i in range(8)]
    r1 = detreduce_sequence_logprobs(sample_logits, sample_ids, vocab_splits=1, seq_splits=1)
    r2 = detreduce_sequence_logprobs(sample_logits, sample_ids, vocab_splits=4, seq_splits=4)
    _check(r1["sha256"] == r2["sha256"] and r1["total_logprob"] == r2["total_logprob"], "repeatability failed")

    return {
        "pass": True,
        "max_ratio_err": max_ratio_err,
        "total_is_clipped": total_clipped,
        "min_ess_frac": min_ess,
        "bf16_naive_max_ulp_drift": bf16_naive_drift,
    }


def test_t3_kbias_gauge_cure_and_perm_invariance() -> dict[str, object]:
    """Verify 0-bpw k_bias gauge shift matches uncentered keys (<1e-6) & beats naive corruption."""
    rng = random.Random(202612083)
    d_head = 32
    d_val = 16
    n_kv = 24
    scale = 1.0 / math.sqrt(float(d_head))

    # Realistic outlier constant key bias b_k (dominant channel offsets) + centered residuals k_tilde
    query = [rng.gauss(0.0, 1.0) for _ in range(d_head)]
    k_bias = [rng.gauss(0.0, 3.0) for _ in range(d_head)]
    k_bias[0] = 6.0
    k_bias[5] = -5.5
    k_tilde = [[rng.gauss(0.0, 0.4) for _ in range(d_head)] for _ in range(n_kv)]
    k_raw = [[k_tilde[j][i] + k_bias[i] for i in range(d_head)] for j in range(n_kv)]
    v_exp = [[rng.gauss(1.5, 0.5) for _ in range(d_val)] for _ in range(n_kv)]
    decays = [-0.08 * (n_kv - 1 - j) for j in range(n_kv)]
    o_lin = [rng.gauss(-1.5, 0.5) for _ in range(d_val)]
    log_z_lin = 1.25

    # Ground truth: uncentered raw keys with zero k_bias
    ref_raw = qsafe_hybrid_ark_kbias_attention(
        query,
        k_raw,
        v_exp,
        [0.0] * d_head,
        o_lin,
        log_z_lin,
        exp_log_decays=decays,
        scale=scale,
        n_splits=1,
        apply_kbias_gauge=True,
        dtype="fp32",
    )
    # Gauge-fixed 0-bpw centered keys
    gauge_fixed = qsafe_hybrid_ark_kbias_attention(
        query,
        k_tilde,
        v_exp,
        k_bias,
        o_lin,
        log_z_lin,
        exp_log_decays=decays,
        scale=scale,
        n_splits=1,
        apply_kbias_gauge=True,
        dtype="fp32",
    )
    # Naive centered keys omitting +s * q^T b_k
    naive_bug = qsafe_hybrid_ark_kbias_attention(
        query,
        k_tilde,
        v_exp,
        k_bias,
        o_lin,
        log_z_lin,
        exp_log_decays=decays,
        scale=scale,
        n_splits=1,
        apply_kbias_gauge=False,
        dtype="fp32",
    )

    err_fixed = max(
        abs(a - b)
        for a, b in zip(ref_raw["output"], gauge_fixed["output"])  # type: ignore[arg-type]
    )
    err_naive = max(
        abs(a - b)
        for a, b in zip(ref_raw["output"], naive_bug["output"])  # type: ignore[arg-type]
    )
    _check(err_fixed < 1e-6, f"gauge-fixed vs uncentered error too large: {err_fixed}")
    _check(err_naive > 0.1, f"expected large naive k_bias corruption (>0.1), got {err_naive}")

    # 16 KV permutations + splits {1, 2, 4, 8} must produce 0-ULP identical gauge-fixed outputs
    perm_digests = {str(gauge_fixed["sha256"])}
    perm_max_ulp = 0
    idxs = list(range(n_kv))
    for k_iter in range(16):
        rng.shuffle(idxs)
        sp = (1, 2, 4, 8)[k_iter % 4]
        cur = qsafe_hybrid_ark_kbias_attention(
            query,
            [k_tilde[i] for i in idxs],
            [v_exp[i] for i in idxs],
            k_bias,
            o_lin,
            log_z_lin,
            exp_log_decays=[decays[i] for i in idxs],
            scale=scale,
            n_splits=sp,
            apply_kbias_gauge=True,
            dtype="fp32",
        )
        perm_digests.add(str(cur["sha256"]))
        ulp = max_ulp_diff_fp32(gauge_fixed["output"], cur["output"])  # type: ignore[arg-type]
        if ulp > perm_max_ulp:
            perm_max_ulp = ulp
    _check(len(perm_digests) == 1 and perm_max_ulp == 0, "gauge-fixed KV permutation parity failed")

    # Verify k_bias gauge dot product itself is 0-ULP split-invariant
    g1 = compute_kbias_log_mass_gauge_shift(query, k_bias, scale=scale, n_splits=1)
    g4 = compute_kbias_log_mass_gauge_shift(query, k_bias, scale=scale, n_splits=4)
    _check(g1 == g4, "k_bias gauge dot product not split-invariant")

    # Constant-value BF16 anchor exactness: identical v across both branches => 0 error in BF16!
    const_v = [1.5] * d_val
    bf16_const = qsafe_hybrid_ark_kbias_attention(
        query,
        k_tilde,
        [const_v for _ in range(n_kv)],
        k_bias,
        const_v,
        log_z_lin,
        exp_log_decays=decays,
        scale=scale,
        n_splits=4,
        apply_kbias_gauge=True,
        dtype="bf16",
    )
    bf16_const_err = max(abs(x - 1.5) for x in bf16_const["output"])  # type: ignore[attr-defined]
    _check(bf16_const_err == 0.0, f"BF16 anchored constant error != 0: {bf16_const_err}")

    return {
        "pass": True,
        "gauge_fixed_vs_raw_max_abs_err": round(err_fixed, 10),
        "naive_omitted_max_abs_err": round(err_naive, 6),
        "perm16_unique_digests": len(perm_digests),
        "perm16_max_ulp": perm_max_ulp,
        "bf16_const_anchor_err": bf16_const_err,
    }


def test_t4_bf16_sterbenz_subnormal_and_anchor() -> dict[str, object]:
    """Verify BF16 bit-level RNE, subnormal boundary, Sterbenz exactness, and anchor compensation."""
    # Exact RNE bit checks
    _check(round_bf16_bits(0.0) == 0x0000, "bf16(0.0) mismatch")
    _check(round_bf16_bits(1.0) == 0x3F80, "bf16(1.0) mismatch")
    _check(round_bf16_bits(-1.0) == 0xBF80, "bf16(-1.0) mismatch")
    _check(round_bf16_bits(1.0 + 1.0 / 256.0) == 0x3F80, "bf16 even tie 1 + 1/256 failed")
    _check(round_bf16_bits(129.0 / 128.0 + 1.0 / 256.0) == 0x3F82, "bf16 odd tie overshoot failed")
    # Subnormal boundary: 2^-133 is min subnormal (0x0001), 2^-134 ties to even (0x0000)
    _check(round_bf16_bits(math.ldexp(1.0, -133)) == 0x0001, "bf16 min subnormal failed")
    _check(round_bf16_bits(math.ldexp(1.0, -134)) == 0x0000, "bf16 half min subnormal RNE failed")
    _check(round_bf16_bits(math.ldexp(1.5, -133)) == 0x0002, "bf16 subnormal odd tie failed")

    # Sterbenz exactness on negative binade as well
    d_neg, in_s = bf16_sterbenz_sub(-1.75, -1.125)
    _check(in_s and d_neg == -0.625, "negative Sterbenz check failed")

    # Anchor weighted sum removes 3/1024 constant error from bf16(1/3)+bf16(2/3)
    anch, raw = bf16_anchor_weighted_sum([1.5, 1.5], [1.0 / 3.0, 2.0 / 3.0])
    _check(anch == 1.5 and abs((raw - 1.5) - (3.0 / 1024.0)) == 0.0, "bf16 anchor check failed")
    return {"pass": True, "bf16_subnormal_checks": 3, "anchored_err": 0.0}


def test_t5_rope_guard_and_fail_closed_controls() -> dict[str, object]:
    """Verify RoPE linear-branch guard and fail-closed rejection on all invalid inputs."""
    rope_caught = 0
    rope_calls = (
        lambda: guard_positive_linear_branch(linear_branch_uses_rope=True),
        lambda: guard_positive_linear_branch(linear_mass=-0.01),
        lambda: guard_positive_linear_branch(linear_log_mass=float("nan")),
        lambda: guard_positive_linear_branch(linear_log_mass=float("inf")),
        lambda: guard_positive_linear_branch(linear_dot_products=[1.0, -394.0 / 125.0]),
        lambda: qsafe_hybrid_ark_kbias_attention(
            [1.0, 2.0], [[0.5, 0.5]], [[1.0]], [0.1, 0.2], [0.5], 0.0, linear_branch_uses_rope=True
        ),
        lambda: qsafe_hybrid_ark_kbias_attention(
            [1.0, 2.0],
            [[0.5, 0.5]],
            [[1.0]],
            [0.1, 0.2],
            [0.5],
            0.0,
            linear_dot_products=[0.2, -394.0 / 125.0],
        ),
    )
    for fn in rope_calls:
        try:
            fn()
        except RoPELinearBranchObstructionError:
            rope_caught += 1
    _check(rope_caught == len(rope_calls), f"expected {len(rope_calls)} RoPE blocks, got {rope_caught}")

    val_caught = 0
    bad_calls = (
        lambda: ceil_pow2(float("nan")),
        lambda: safe_radix_shift(-1.0, 8),
        lambda: qsafe_int64_tree_sum([], n_splits=1),
        lambda: qsafe_segmented_reduce([1.0, 2.0], [3]),
        lambda: qsafe_hybrid_ark_kbias_attention(
            [1.0], [[1.0]], [[1.0]], [0.0], [1.0], 0.0, exp_log_decays=[0.5]
        ),
        lambda: qsafe_log_barycenter_merge_branches([([1.0], float("nan"))]),
    )
    for fn in bad_calls:
        try:
            fn()
        except (ValueError, TypeError):
            val_caught += 1
    _check(val_caught == len(bad_calls), f"expected {len(bad_calls)} value blocks, got {val_caught}")
    return {
        "pass": True,
        "rope_obstruction_guards_triggered": rope_caught,
        "invalid_input_guards_triggered": val_caught,
    }


def test_t6_empty_branch_monoid_and_exact_tie() -> dict[str, object]:
    """Verify -inf empty-branch identity and exact log-mass tie order-invariance."""
    v_a = [1.25, -2.5, 0.75]
    v_b = [-0.5, 3.0, 0.75]
    # Empty branch acts as identity
    m_left = qsafe_log_barycenter_merge_branches([(v_a, 0.5), ([99.0, -99.0, 5.0], float("-inf"))])
    m_right = qsafe_log_barycenter_merge_branches([([99.0, -99.0, 5.0], float("-inf")), (v_a, 0.5)])
    _check(m_left["output"] == v_a and m_right["output"] == v_a, "empty-branch identity failed")
    _check(m_left["sha256"] == m_right["sha256"], "empty-branch digest mismatch")

    # Both empty => zero vector and -inf log mass
    m_empty = qsafe_log_barycenter_merge_branches([(v_a, float("-inf")), (v_b, float("-inf"))])
    _check(m_empty["output"] == [0.0, 0.0, 0.0] and m_empty["log_mass"] == float("-inf"), "all-empty failed")

    # Exact log-mass tie: swapping (v_a, 1.0) and (v_b, 1.0) must be 0-ULP bit-identical!
    t_ab = qsafe_log_barycenter_merge_branches([(v_a, 1.0), (v_b, 1.0)])
    t_ba = qsafe_log_barycenter_merge_branches([(v_b, 1.0), (v_a, 1.0)])
    _check(
        t_ab["sha256"] == t_ba["sha256"]
        and max_ulp_diff_fp32(t_ab["output"], t_ba["output"]) == 0,  # type: ignore[arg-type]
        "exact log-mass tie was not 0-ULP commutative",
    )
    return {"pass": True, "tie_sha256_match": True, "empty_identity_match": True}


def run_all() -> dict[str, object]:
    checks = {
        "T1_detreduce_perm_split_batch": test_t1_detreduce_permutation_split_batch_invariance(),
        "T2_mopd_grpo_rt_eq_1": test_t2_mopd_grpo_rt_eq_1_stress(),
        "T3_kbias_gauge_cure_and_perm": test_t3_kbias_gauge_cure_and_perm_invariance(),
        "T4_bf16_sterbenz_and_anchor": test_t4_bf16_sterbenz_subnormal_and_anchor(),
        "T5_rope_guard_and_fail_closed": test_t5_rope_guard_and_fail_closed_controls(),
        "T6_empty_branch_and_exact_tie": test_t6_empty_branch_monoid_and_exact_tie(),
    }
    overall = all(bool(v.get("pass")) for v in checks.values())
    _check(overall, "one or more stress checks failed")
    payload = {
        "schema": "qsafe_logbary_tsd_test.v1",
        "overall_pass": overall,
        "checks_passed": sum(1 for v in checks.values() if v.get("pass")),
        "checks_total": len(checks),
        "checks": checks,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    report = run_all()
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
