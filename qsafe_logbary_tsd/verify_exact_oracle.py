"""Zero-shared-code exact-Z/Q cross-oracle for DetReduce-TSD & Q_safe k_bias Log-Barycenter.

Recomputes every algebraic invariant independently from first principles using ONLY Python
standard-library exact integer/rational arithmetic (fractions.Fraction, int), then cross-checks
the qsafe_logbary_tsd kernel implementations against those exact witnesses:
- O1: Pure softmax c = 5/2 cancellation (42/43), hybrid gauge-error formula, naive 5376/8023
      corruption vs exact 0 gauge-fixed error (+q^T b_k).
- O2: 3-way log-barycenter merge associativity (-116/3185, 91/18) and decode decay cancellation.
- O3: Pythagorean SO(2) RoPE negative inner product (-394/125 < 0) & fail-closed Law-4 guard.
- O4: Exhaustive 16,384/16,384 bfloat16 Sterbenz binade [1, 2), pre-rounding wipeout (1/256),
      odd-LSB 2x overshoot (129/128 + 1/256 -> 130/128), weight-sum defect 1/512 (3/1024 vs 0),
      and anchor convexity (9/4 vs 7/4).
- O5: Exact integer proof of Q_safe int64 headroom (<= 2^62) vs fixed-Q overflow negative control.
- O6: DetReduce-TSD 0-ULP segmented/permutation/split invariance and r_t == 1 zero-IS-clipping.

Zero bare asserts; bit-identical JSON across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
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
    evaluate_mopd_grpo_tsd_regime,
    max_ulp_diff_bf16,
    max_ulp_diff_fp32,
    qsafe_int64_tree_sum,
    qsafe_segmented_reduce,
    round_bf16_float,
    safe_radix_shift,
)
from qsafe_logbary_tsd.log_barycenter_kbias import (  # noqa: E402
    RoPELinearBranchObstructionError,
    exact_hybrid_gauge_error_formula,
    guard_positive_linear_branch,
    qsafe_hybrid_ark_kbias_attention,
    qsafe_log_barycenter_merge_branches,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"EXACT_ORACLE_FAIL: {msg}")


def _fstr(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def _exact_rne_div(num: int, den: int) -> int:
    """Independent exact round-to-nearest-even of num / den for num >= 0, den > 0."""
    q, r = divmod(num, den)
    twice_r = 2 * r
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        return q + 1
    return q


def _exact_bf16_fraction(x: Fraction) -> Fraction:
    """Independent zero-float exact bfloat16 (p=8) RNE rounding on positive rationals."""
    if x == 0:
        return Fraction(0)
    neg = x < 0
    ax = -x if neg else x
    # Find integer e such that 2^e <= ax < 2^(e+1)
    e = ax.numerator.bit_length() - ax.denominator.bit_length()
    while ax < (Fraction(1 << e, 1) if e >= 0 else Fraction(1, 1 << (-e))):
        e -= 1
    while ax >= (Fraction(1 << (e + 1), 1) if (e + 1) >= 0 else Fraction(1, 1 << (-(e + 1)))):
        e += 1
    # ulp = 2^(e - 7); scaled = ax * 2^(7 - e)
    shift = 7 - e
    scaled = ax * (1 << shift) if shift >= 0 else ax / (1 << (-shift))
    m = _exact_rne_div(scaled.numerator, scaled.denominator)
    if m == 256:
        m = 128
        e += 1
    exp_ulp = e - 7
    res = Fraction(m << exp_ulp, 1) if exp_ulp >= 0 else Fraction(m, 1 << (-exp_ulp))
    return -res if neg else res


def oracle_o1_key_bias_gauge_5376_over_8023() -> dict[str, object]:
    """Independent exact-Q verification of pure softmax invariance & 5376/8023 hybrid bug."""
    c_bias = Fraction(5, 2)
    # Exact witness from KeyBiasGauge.lean:L480-L512
    exp_terms = [
        (Fraction(2, 3) * Fraction(1, 2), Fraction(3)),
        (Fraction(4, 5) * Fraction(3, 4), Fraction(-1)),
        (Fraction(1, 2) * Fraction(1), Fraction(2)),
    ]
    z_lin = Fraction(7, 3)
    o_lin = Fraction(-2)

    z_exp_tilde = sum((w for w, _ in exp_terms), Fraction(0))
    n_exp_tilde = sum((w * v for w, v in exp_terms), Fraction(0))
    z_exp_true = sum((c_bias * w for w, _ in exp_terms), Fraction(0))
    n_exp_true = sum((c_bias * w * v for w, v in exp_terms), Fraction(0))

    o_exp_tilde = n_exp_tilde / z_exp_tilde
    o_exp_true = n_exp_true / z_exp_true
    _check(o_exp_true == o_exp_tilde == Fraction(42, 43), "pure softmax witness != 42/43")

    o_true = (z_lin * o_lin + z_exp_true * o_exp_true) / (z_lin + z_exp_true)
    o_gauge = (z_lin * o_lin + (c_bias * z_exp_tilde) * o_exp_tilde) / (z_lin + c_bias * z_exp_tilde)
    o_naive = (z_lin * o_lin + z_exp_tilde * o_exp_tilde) / (z_lin + z_exp_tilde)

    _check(o_gauge == o_true, "exact gauge-fixed hybrid output mismatch")
    err_naive = o_true - o_naive
    _check(err_naive == Fraction(5376, 8023), f"expected 5376/8023, got {err_naive}")

    # Verify closed-form algebraic error formula over multiple gamma values
    for gamma in (Fraction(1), Fraction(3, 2), Fraction(5, 2), Fraction(4)):
        o_gam = (z_lin * o_lin + (gamma * z_exp_tilde) * o_exp_tilde) / (z_lin + gamma * z_exp_tilde)
        closed = (
            (c_bias - gamma) * z_lin * z_exp_tilde * (o_exp_tilde - o_lin)
            / ((z_lin + c_bias * z_exp_tilde) * (z_lin + gamma * z_exp_tilde))
        )
        _check(o_true - o_gam == closed, f"closed-form identity failed at gamma={gamma}")
        lib_val = exact_hybrid_gauge_error_formula(
            float(z_lin), float(z_exp_tilde), float(o_lin), float(o_exp_tilde), float(c_bias), float(gamma)
        )
        _check(abs(lib_val - float(closed)) < 1e-12, f"library error formula mismatch at gamma={gamma}")

    # Cross-check live kernel qsafe_hybrid_ark_kbias_attention on an exact realization of the witness:
    # Choose query=[1.0], k_bias=[ln(5/2)], scale=1.0, centered_keys=[[ln(w_j)]] => exp(q*k_tilde)=w_j,
    # exp(q*k_bias)=5/2=c_bias!
    q_vec = [1.0]
    k_bias_vec = [math.log(2.5)]
    k_tilde_list = [[math.log(float(w))] for w, _ in exp_terms]
    v_list = [[float(v)] for _, v in exp_terms]
    res_fixed = qsafe_hybrid_ark_kbias_attention(
        q_vec,
        k_tilde_list,
        v_list,
        k_bias_vec,
        [float(o_lin)],
        math.log(float(z_lin)),
        scale=1.0,
        apply_kbias_gauge=True,
        dtype="fp32",
    )
    res_naive = qsafe_hybrid_ark_kbias_attention(
        q_vec,
        k_tilde_list,
        v_list,
        k_bias_vec,
        [float(o_lin)],
        math.log(float(z_lin)),
        scale=1.0,
        apply_kbias_gauge=False,
        dtype="fp32",
    )
    fixed_out = float(res_fixed["output"][0])  # type: ignore[index]
    naive_out = float(res_naive["output"][0])  # type: ignore[index]
    fixed_abs_err = abs(fixed_out - float(o_true))
    naive_diff = fixed_out - naive_out
    _check(fixed_abs_err < 1e-6, f"gauge-fixed kernel error too large: {fixed_abs_err}")
    _check(abs(naive_diff - float(Fraction(5376, 8023))) < 1e-6, f"naive kernel diff mismatch: {naive_diff}")

    return {
        "pass": True,
        "pure_softmax_o_exp": _fstr(o_exp_tilde),
        "exact_naive_corruption": _fstr(err_naive),
        "exact_gauge_fixed_error": "0",
        "kernel_gauge_fixed_abs_err": round(fixed_abs_err, 10),
        "kernel_naive_minus_fixed_err": round(abs(naive_diff - float(err_naive)), 10),
    }


def oracle_o2_merge_monoid_assoc_and_decay() -> dict[str, object]:
    """Independent exact-Q verification of 3-way merge associativity & decay cancellation."""
    def exact_merge(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        oa, za = a
        ob, zb = b
        return ((za * oa + zb * ob) / (za + zb), za + zb)

    b1 = (Fraction(3, 7), Fraction(5, 2))
    b2 = (Fraction(-4, 5), Fraction(7, 3))
    b3 = (Fraction(11, 4), Fraction(2, 9))
    left = exact_merge(exact_merge(b1, b2), b3)
    right = exact_merge(b1, exact_merge(b2, b3))
    _check(left == right, "exact 3-way merge associativity failed")
    _check(left[0] == Fraction(-116, 3185), f"expected -116/3185, got {left[0]}")
    _check(left[1] == Fraction(91, 18), f"expected 91/18, got {left[1]}")

    # Decode decay cancellation: scaling (S, Z) by f = 13/19 > 0 leaves S/Z invariant
    f_decay = Fraction(13, 19)
    s_num = Fraction(-7, 5)
    z_den = Fraction(11, 3)
    _check((f_decay * s_num) / (f_decay * z_den) == s_num / z_den, "decay cancellation failed")

    # Cross-check library merge across all 6 permutations of the 3 branches (0-ULP invariance!)
    branch_list = [([float(o)], math.log(float(z))) for o, z in (b1, b2, b3)]
    ref = qsafe_log_barycenter_merge_branches(branch_list, n_splits=1, dtype="fp32")
    digests = {str(ref["sha256"])}
    max_ulp = 0
    for perm in itertools.permutations(branch_list):
        cur = qsafe_log_barycenter_merge_branches(list(perm), n_splits=2, dtype="fp32")
        digests.add(str(cur["sha256"]))
        ulp = max_ulp_diff_fp32(ref["output"], cur["output"])  # type: ignore[arg-type]
        if ulp > max_ulp:
            max_ulp = ulp
    _check(len(digests) == 1 and max_ulp == 0, "3-branch merge not 0-ULP permutation invariant")
    abs_err = abs(float(ref["output"][0]) - float(left[0]))  # type: ignore[index]
    _check(abs_err < 1e-6, f"3-branch merge vs exact -116/3185 error too large: {abs_err}")

    return {
        "pass": True,
        "exact_merged_x": _fstr(left[0]),
        "exact_merged_Z": _fstr(left[1]),
        "perm6_unique_digests": len(digests),
        "perm6_max_ulp": max_ulp,
        "kernel_abs_err": round(abs_err, 10),
    }


def oracle_o3_rope_linear_obstruction_minus_394_over_125() -> dict[str, object]:
    """Independent exact-Q verification of SO(2) RoPE -394/125 obstruction & fail-closed guard."""
    c, s = Fraction(3, 5), Fraction(4, 5)
    _check(c * c + s * s == 1, "Pythagorean SO(2) check failed")

    def rot(vx: Fraction, vy: Fraction) -> tuple[Fraction, Fraction]:
        return (c * vx - s * vy, s * vx + c * vy)

    kx, ky = Fraction(4), Fraction(1)
    for _ in range(3):
        kx, ky = rot(kx, ky)
    dot = Fraction(1) * kx + Fraction(2) * ky
    _check(dot == Fraction(-394, 125) and dot < 0, f"expected -394/125, got {dot}")

    # Verify static Law-4 guard blocks linear_branch_uses_rope=True
    static_blocked = False
    try:
        qsafe_hybrid_ark_kbias_attention(
            [1.0, 2.0],
            [[0.5, 0.25]],
            [[1.0]],
            [0.3, -0.1],
            [0.5],
            0.0,
            linear_branch_uses_rope=True,
        )
    except RoPELinearBranchObstructionError:
        static_blocked = True
    _check(static_blocked, "static linear_branch_uses_rope=True was NOT blocked")

    # Verify dynamic Law-4 guard blocks the exact -394/125 negative linear dot product
    dynamic_blocked = False
    try:
        guard_positive_linear_branch(linear_dot_products=[0.5, float(dot), 1.2])
    except RoPELinearBranchObstructionError:
        dynamic_blocked = True
    _check(dynamic_blocked, "dynamic negative linear dot product -394/125 was NOT blocked")

    # Verify negative linear_mass is also blocked
    neg_mass_blocked = False
    try:
        guard_positive_linear_branch(linear_mass=float(dot))
    except RoPELinearBranchObstructionError:
        neg_mass_blocked = True
    _check(neg_mass_blocked, "negative linear_mass was NOT blocked")

    return {
        "pass": True,
        "exact_rope_dot": _fstr(dot),
        "static_rope_guard_blocked": static_blocked,
        "dynamic_neg_dot_guard_blocked": dynamic_blocked,
        "neg_mass_guard_blocked": neg_mass_blocked,
    }


def oracle_o4_bf16_sterbenz_and_anchor_invariance() -> dict[str, object]:
    """Independent exact-Q check of 16,384/16,384 BF16 Sterbenz, 1/256 wipeout, & anchor."""
    # Exhaustive 128 * 128 = 16,384 normal bf16 pairs in [1, 2)
    sterbenz_exact_count = 0
    for i in range(128):
        x_q = Fraction(128 + i, 128)
        x_f = float(x_q)
        for j in range(128):
            y_q = Fraction(128 + j, 128)
            diff_q = x_q - y_q
            _check(_exact_bf16_fraction(diff_q) == diff_q, f"exact bf16 Sterbenz failed at ({i},{j})")
            diff_lib, in_s = bf16_sterbenz_sub(x_f, float(y_q))
            _check(in_s and Fraction(diff_lib) == diff_q, f"lib bf16 Sterbenz mismatch at ({i},{j})")
            sterbenz_exact_count += 1
    _check(sterbenz_exact_count == 16384, f"expected 16384 pairs, got {sterbenz_exact_count}")

    # Pre-subtraction wipeout witnesses at w = 1 (even LSB): delta in {1/10000, 1/1000, 1/256}
    for delta in (Fraction(1, 10000), Fraction(1, 1000), Fraction(1, 256)):
        r_q = _exact_bf16_fraction(Fraction(1) + delta) - Fraction(1)
        _check(r_q == 0, f"expected wipeout 0 at delta={delta}, got {r_q}")
        r_lib = round_bf16_float(1.0 + float(delta)) - 1.0
        _check(r_lib == 0.0, f"lib bf16 wipeout mismatch at delta={delta}")

    # Odd-LSB exact 2x overshoot witness at w = 129/128, delta = 1/256
    w_odd = Fraction(129, 128)
    d_half = Fraction(1, 256)
    overshoot_q = _exact_bf16_fraction(w_odd + d_half) - w_odd
    _check(overshoot_q == Fraction(1, 128) == 2 * d_half, f"odd-LSB overshoot mismatch: {overshoot_q}")
    overshoot_lib = round_bf16_float(float(w_odd + d_half)) - float(w_odd)
    _check(Fraction(overshoot_lib) == Fraction(1, 128), "lib odd-LSB overshoot mismatch")

    # Weight-sum defect: bf16(1/3) + bf16(2/3) - 1 = 1/512; raw error 3/1024 vs anchored 0
    w1_q = _exact_bf16_fraction(Fraction(1, 3))
    w2_q = _exact_bf16_fraction(Fraction(2, 3))
    _check(w1_q == Fraction(171, 512) and w2_q == Fraction(171, 256), "bf16(1/3), bf16(2/3) mismatch")
    defect_q = (w1_q + w2_q) - Fraction(1)
    _check(defect_q == Fraction(1, 512), f"expected defect 1/512, got {defect_q}")
    v0_q = Fraction(3, 2)
    raw_err_q = (w1_q * v0_q + w2_q * v0_q) - v0_q
    _check(raw_err_q == Fraction(3, 1024), f"expected raw err 3/1024, got {raw_err_q}")
    anchored_lib, raw_lib = bf16_anchor_weighted_sum([1.5, 1.5], [1.0 / 3.0, 2.0 / 3.0])
    _check(anchored_lib == 1.5, f"anchored bf16 constant error != 0: {anchored_lib}")
    _check(Fraction(raw_lib) - v0_q == Fraction(3, 1024), f"raw bf16 constant error mismatch: {raw_lib}")

    # Anchor convexity witness (KeyBiasGauge.lean:L544): v0=2, v1=1, v2=5, w1=1/2, w2=1/4 -> 9/4 vs 7/4
    v0, v1, v2 = Fraction(2), Fraction(1), Fraction(5)
    w1, w2 = Fraction(1, 2), Fraction(1, 4)
    anch_cvx = v0 + w1 * (v1 - v0) + w2 * (v2 - v0)
    dir_cvx = w1 * v1 + w2 * v2
    _check(anch_cvx == Fraction(9, 4) and dir_cvx == Fraction(7, 4), "anchor convexity mismatch")
    _check(anch_cvx - dir_cvx == Fraction(1, 2), "anchor gap != 1/2")
    _check(v1 <= anch_cvx <= v2, "anchored value left convex hull [1, 5]")

    return {
        "pass": True,
        "sterbenz_unit_binade_exact": sterbenz_exact_count,
        "wipeout_at_one_exact": "0",
        "odd_lsb_overshoot": _fstr(overshoot_q),
        "bf16_weight_sum_defect": _fstr(defect_q),
        "bf16_raw_const_error": _fstr(raw_err_q),
        "bf16_anchored_const_error": "0",
        "anchor_convexity_anchored": _fstr(anch_cvx),
        "anchor_convexity_direct": _fstr(dir_cvx),
    }


def oracle_o5_qsafe_int64_headroom_proof() -> dict[str, object]:
    """Independent exact integer verification of Q_safe overflow-freedom vs naive Q=30."""
    checked_cases = 0
    for n in (1, 2, 3, 7, 16, 64, 256, 1024, 4096, 65536):
        for exp_p in (-40, -10, 0, 10, 22, 30):
            m_val = math.ldexp(1.0, exp_p)
            q = safe_radix_shift(m_val, n)
            # Independent exact rational bound: n * 2^(exp_p + q) <= 2^62
            shift_total = exp_p + q
            term_bound = Fraction(n) * (
                Fraction(1 << shift_total, 1) if shift_total >= 0 else Fraction(1, 1 << (-shift_total))
            )
            _check(term_bound <= Fraction(1 << 62), f"Q_safe bound failed for n={n}, exp={exp_p}, q={q}")
            checked_cases += 1

    # Negative control: naive fixed Q=30 overflows on 4096 * 2.5e6
    big_terms = [2.5e6] * 4096
    _, _, r_naive, ovf_naive = qsafe_int64_tree_sum(big_terms, q_shift=30, n_splits=4)
    _check(ovf_naive and r_naive > 1.0, "expected naive Q=30 overflow negative control")

    # Adaptive Q_safe has zero overflow and exact split invariance across splits {1, 2, 4, 7, 16}
    s_ref, q_safe, r_safe, ovf_safe = qsafe_int64_tree_sum(big_terms, q_shift=None, n_splits=1)
    _check(not ovf_safe and r_safe <= 0.5, "Q_safe overflowed or exceeded 0.5 headroom")
    for sp in (2, 4, 7, 16):
        s_sp, q_sp, r_sp, ovf_sp = qsafe_int64_tree_sum(big_terms, q_shift=None, n_splits=sp)
        _check(not ovf_sp and q_sp == q_safe and s_sp == s_ref and r_sp <= 0.5, f"split {sp} mismatch")

    return {
        "pass": True,
        "exact_headroom_cases_verified": checked_cases,
        "naive_q30_overflow": ovf_naive,
        "q_safe_selected": q_safe,
        "q_safe_l1_ratio": round(r_safe, 6),
    }


def oracle_o6_detreduce_tsd_zero_ulp_and_rt_eq_1() -> dict[str, object]:
    """Verify DetReduce-TSD 0-ULP segmented/permutation/split invariance and r_t == 1 regime."""
    rng = random.Random(20261208)

    # 6A. Segmented ragged reduction: 0-ULP invariance under segment reorder & sibling outliers
    seg_a = [rng.gauss(0.0, 2.0) + (1e-4 if i % 2 == 0 else -1e-4) for i in range(48)]
    seg_b = [rng.gauss(0.0, 50.0) for i in range(31)]
    seg_c = [rng.gauss(0.0, 0.05) for i in range(19)]

    ref_fp32 = qsafe_segmented_reduce(seg_a + seg_b + seg_c, [48, 31, 19], n_splits=1, dtype="fp32")
    ref_bf16 = qsafe_segmented_reduce(seg_a + seg_b + seg_c, [48, 31, 19], n_splits=1, dtype="bf16")

    # Permute segment order + internal order + replace sibling seg_b with 1e5 outlier + n_splits=5
    seg_a_perm = list(seg_a)
    rng.shuffle(seg_a_perm)
    seg_b_huge = [x * 1e4 for x in seg_b]
    alt_fp32 = qsafe_segmented_reduce(seg_b_huge + seg_a_perm, [31, 48], n_splits=5, dtype="fp32")
    alt_bf16 = qsafe_segmented_reduce(seg_b_huge + seg_a_perm, [31, 48], n_splits=5, dtype="bf16")
    _check(
        max_ulp_diff_fp32([ref_fp32["outputs"][0]], [alt_fp32["outputs"][1]]) == 0,  # type: ignore[index]
        "DetReduce-TSD FP32 segmented invariance failed",
    )
    _check(
        max_ulp_diff_bf16([ref_bf16["outputs"][0]], [alt_bf16["outputs"][1]]) == 0,  # type: ignore[index]
        "DetReduce-TSD BF16 segmented invariance failed",
    )

    # 6B. MOPD/GRPO r_t == 1 zero-IS-clipping regime across vocab permutations & block splits
    n_steps = 24
    vocab = 96
    logits_seq = [
        [rng.gauss(0.0, 3.0) + (6.0 if v == (t % vocab) else 0.0) for v in range(vocab)]
        for t in range(n_steps)
    ]
    token_ids = [t % vocab for t in range(n_steps)]
    perm = list(range(vocab))
    rng.shuffle(perm)

    tsd_fp32 = evaluate_mopd_grpo_tsd_regime(
        logits_seq, token_ids, trainer_vocab_perm=perm, trainer_vocab_splits=4, trainer_seq_splits=4, dtype="fp32"
    )
    tsd_bf16 = evaluate_mopd_grpo_tsd_regime(
        logits_seq, token_ids, trainer_vocab_perm=perm, trainer_vocab_splits=4, trainer_seq_splits=4, dtype="bf16"
    )
    _check(tsd_fp32["detreduce_max_ulp_diff"] == 0, "FP32 TSD ULP diff != 0")
    _check(tsd_fp32["detreduce_max_ratio_err"] == 0.0, "FP32 TSD r_t != 1.0")
    _check(tsd_fp32["detreduce_is_clipped_count"] == 0, "FP32 TSD clipped tokens != 0")
    _check(tsd_fp32["detreduce_ess_frac"] == 1.0, "FP32 TSD ESS != 1.0")
    _check(tsd_fp32["detreduce_sha256_match"] is True, "FP32 TSD digest mismatch")

    _check(tsd_bf16["detreduce_max_ulp_diff"] == 0, "BF16 TSD ULP diff != 0")
    _check(tsd_bf16["detreduce_max_ratio_err"] == 0.0, "BF16 TSD r_t != 1.0")
    _check(tsd_bf16["detreduce_is_clipped_count"] == 0, "BF16 TSD clipped tokens != 0")
    _check(tsd_bf16["detreduce_ess_frac"] == 1.0, "BF16 TSD ESS != 1.0")
    # Negative control: naive sequential BF16 drifts on vocab permutation
    _check(int(tsd_bf16["naive_max_ulp_diff"]) > 0, "expected naive BF16 permutation drift")

    return {
        "pass": True,
        "fp32_detreduce_max_ulp": tsd_fp32["detreduce_max_ulp_diff"],
        "fp32_detreduce_ess": tsd_fp32["detreduce_ess_frac"],
        "fp32_detreduce_clipped": tsd_fp32["detreduce_is_clipped_count"],
        "bf16_detreduce_max_ulp": tsd_bf16["detreduce_max_ulp_diff"],
        "bf16_detreduce_ess": tsd_bf16["detreduce_ess_frac"],
        "bf16_naive_max_ulp_drift": tsd_bf16["naive_max_ulp_diff"],
    }


def run_oracle() -> dict[str, object]:
    suites = {
        "O1_key_bias_gauge_5376_over_8023": oracle_o1_key_bias_gauge_5376_over_8023(),
        "O2_merge_monoid_assoc_and_decay": oracle_o2_merge_monoid_assoc_and_decay(),
        "O3_rope_linear_obstruction_minus_394_over_125": oracle_o3_rope_linear_obstruction_minus_394_over_125(),
        "O4_bf16_sterbenz_16384_and_anchor": oracle_o4_bf16_sterbenz_and_anchor_invariance(),
        "O5_qsafe_int64_headroom_proof": oracle_o5_qsafe_int64_headroom_proof(),
        "O6_detreduce_tsd_zero_ulp_rt_eq_1": oracle_o6_detreduce_tsd_zero_ulp_and_rt_eq_1(),
    }
    overall = all(bool(s.get("pass")) for s in suites.values())
    _check(overall, "one or more exact oracle suites failed")
    payload = {
        "schema": "qsafe_logbary_tsd_exact_oracle.v1",
        "overall_pass": overall,
        "suites_passed": sum(1 for s in suites.values() if s.get("pass")),
        "suites_total": len(suites),
        "suites": suites,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    report = run_oracle()
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
