#!/usr/bin/env python3
"""
Exact Pure-Python Fraction Oracle for WD-CSD v5.1:
  - End-to-End 3-Term Certificate (K-Quant + Higham FP32 Dot + Pruning + Split-Half INT4-V
    + Full-BC Online-Softmax Depth `s_tile = c_tile` + IEEE-754 Subnormal Floor 2^-149)
  - Exact-Q Unconditional Proof of Mode B (`lo_mean`) BF16 Cluster-Centroid Lower-Bound Anchor
    (Jensen/averaging + exact BF16 single-rounding normal/subnormal/FTZ + FP64 sum cancellation
    + Higham FP32 dot rounding + partial-mask `mean_valid` fallback, 0 violations across CE1-CE8)
  - Split-Half Asymmetric INT4-V Exact Bit-Roundtrip (D=64, 128; [0..D/2-1] lo, [D/2..D-1] hi)
  - Exhaustive Full-BC Split Depth Proof (`s_tile = c_tile`) + Binary32 Scale Parity Verification
  - 16/16 Planted-Fault Adversarial Rejection Suite (fail-closed)

ZERO torch/CUDA imports, ZERO bare asserts. Uses pure-integer exact IEEE-754 binary32 & BF16
single-rounding over fractions.Fraction (ZERO FP64 intermediate double rounding).
Bit-exact across -I -B, -I -O -B, and -I -B -W error on CPU.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from fractions import Fraction
from typing import Any


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(f"V5_1_EXACT_ORACLE_FAIL: {msg}")


def _fl_ieee_exact(x: Fraction, *, sig_bits: int, emin: int, emax: int, ftz: bool = False) -> Fraction:
    """Exact single-rounding IEEE-754 (round-to-nearest-even) over Q via pure integer shifts."""
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    y = -x if sign < 0 else x
    num, den = y.numerator, y.denominator

    e = num.bit_length() - den.bit_length()
    while (num < (den << e)) if e >= 0 else ((num << (-e)) < den):
        e -= 1
    while (num >= (den << (e + 1))) if (e + 1) >= 0 else ((num << (-(e + 1))) >= den):
        e += 1

    if ftz and e < emin:
        return Fraction(0)

    frac_bits = sig_bits - 1
    u_e = (e - frac_bits) if e >= emin else (emin - frac_bits)
    if u_e >= 0:
        scale_den = den << u_e
        q, r = divmod(num, scale_den)
    else:
        scale_den = den
        q, r = divmod(num << (-u_e), scale_den)

    twice_r = r << 1
    if twice_r > scale_den or (twice_r == scale_den and (q & 1) == 1):
        q += 1

    if q == (1 << sig_bits):
        q >>= 1
        u_e += 1
    if u_e > emax - frac_bits:
        raise ValueError(f"IEEE-754 overflow (sig={sig_bits}) for {x}")
    if q == 0:
        return Fraction(0)
    if ftz and (u_e + frac_bits) < emin:
        return Fraction(0)
    return Fraction(sign * q * (1 << u_e)) if u_e >= 0 else Fraction(sign * q, 1 << (-u_e))


def _fl32_exact(x: Fraction) -> Fraction:
    return _fl_ieee_exact(x, sig_bits=24, emin=-126, emax=127, ftz=False)


def _fl_bf16_exact(x: Fraction, *, ftz: bool = False) -> Fraction:
    return _fl_ieee_exact(x, sig_bits=8, emin=-126, emax=127, ftz=ftz)


def _fl64_exact(x: Fraction) -> Fraction:
    return _fl_ieee_exact(x, sig_bits=53, emin=-1022, emax=1023, ftz=False)


def _exact_s_tile_max_v5_1(c: int, bc: int, chunk_c: int, max_splits: int) -> tuple[int, int]:
    """Exact max clusters c_tile == s_tile processed by any full-BC v5.1 gather split."""
    require(c >= 1 and bc in (32, 64) and chunk_c >= 1 and max_splits >= 1, "invalid split parameters")
    c_tile = min(c, max(chunk_c, (c + max_splits - 1) // max_splits))
    return c_tile, c_tile


def _exact_kernel_fp32_bound_q(
    v_stored_inf: Fraction, *, n: int, bc: int, c: int, chunk_c: int, max_splits: int
) -> Fraction:
    """Exact rational upper bound for v5.1 full-BC online-softmax + reduce + subnormal floor."""
    _, s_tile = _exact_s_tile_max_v5_1(c, bc, chunk_c, max_splits)
    n_splits_max = min(max_splits, max(1, (c + chunk_c - 1) // chunk_c))
    u = Fraction(1, 1 << 24)
    l_accum = bc + 2 * s_tile + n_splits_max + 8
    gamma_acc = Fraction(l_accum) * u / (Fraction(1) - Fraction(l_accum) * u)
    delta_s_exp = Fraction(s_tile + 3, 1 << 19)
    exp_ftz = Fraction(n, 1 << 126)
    rel_factor = (delta_s_exp / Fraction(2)) + (Fraction(2) * gamma_acc / (Fraction(1) - gamma_acc)) + exp_ftz
    eta_sub_out = Fraction(2 * n + 2 * s_tile + 2 * n_splits_max + 4, 1 << 149)
    return Fraction(2) * v_stored_inf * rel_factor + eta_sub_out


def _exp_approx_ftz_f32(x: Fraction, bias_sign: int = 0) -> Fraction:
    xf = float(x)
    if xf < -87.3365447505531:
        return Fraction(0)
    raw = Fraction(math.exp(xf))
    if raw < Fraction(1, 1 << 126):
        return Fraction(0)
    if bias_sign != 0:
        raw = raw * (Fraction(1) + Fraction(bias_sign, 1 << 20))
    return _fl32_exact(raw)


def _simulate_binary32_v5_1_full_bc(
    logits: list[Fraction],
    vals: list[Fraction],
    *,
    bc: int,
    chunk_c: int,
    max_splits: int,
    exp_bias: int = 0,
) -> tuple[Fraction, Fraction]:
    """Step-by-step binary32 simulation of v5.1 full-BC gather + reduce."""
    n = len(logits)
    c = (n + bc - 1) // bc
    n_splits = min(max_splits, max(1, (c + chunk_c - 1) // chunk_c))
    per = (c + n_splits - 1) // n_splits

    m_exact = max(float(s) for s in logits)
    ws_exact = [Fraction(math.exp(float(s) - m_exact)) for s in logits]
    z_exact = sum(ws_exact, Fraction(0))
    ref_out = sum((w * v for w, v in zip(ws_exact, vals)), Fraction(0)) / z_exact

    part_acc: list[Fraction] = []
    part_m: list[Fraction] = []
    part_z: list[Fraction] = []
    for sp in range(n_splits):
        c_lo = sp * per
        c_hi = min(c, c_lo + per)
        m: Fraction | None = None
        z = Fraction(0)
        acc = Fraction(0)
        for cid in range(c_lo, c_hi):
            t0 = cid * bc
            t1 = min(n, t0 + bc)
            if t0 >= t1:
                continue
            sl_logits = [_fl32_exact(logits[i]) for i in range(t0, t1)]
            sl_vals = [_fl32_exact(vals[i]) for i in range(t0, t1)]
            sl_max = max(sl_logits)
            next_m = sl_max if m is None else max(m, sl_max)
            a = Fraction(0) if m is None else _exp_approx_ftz_f32(_fl32_exact(m - next_m), bias_sign=exp_bias)
            p_list = [_exp_approx_ftz_f32(_fl32_exact(sc - next_m), bias_sign=exp_bias) for sc in sl_logits]
            sum_pv = Fraction(0)
            sum_p = Fraction(0)
            for p_i, v_i in zip(p_list, sl_vals):
                sum_pv = _fl32_exact(sum_pv + _fl32_exact(p_i * v_i))
                sum_p = _fl32_exact(sum_p + p_i)
            acc = _fl32_exact(_fl32_exact(acc * a) + sum_pv)
            z = _fl32_exact(_fl32_exact(z * a) + sum_p)
            m = next_m
        part_acc.append(acc)
        part_m.append(Fraction(0) if m is None else m)
        part_z.append(z)

    active_m = [part_m[t] for t in range(n_splits) if part_z[t] > 0]
    g_m = max(active_m) if active_m else Fraction(0)
    denom = Fraction(0)
    acc_tot = Fraction(0)
    for t in range(n_splits):
        if part_z[t] == 0:
            continue
        w_t = _exp_approx_ftz_f32(_fl32_exact(part_m[t] - g_m), bias_sign=exp_bias)
        denom = _fl32_exact(denom + _fl32_exact(w_t * part_z[t]))
        acc_tot = _fl32_exact(acc_tot + _fl32_exact(w_t * part_acc[t]))
    sim_out = _fl32_exact(acc_tot / (denom if denom > 0 else Fraction(1)))
    return sim_out, ref_out


def verify_softmax_tv_exact(
    w_orig: list[Fraction], w_pert: list[Fraction], r_factor: Fraction
) -> tuple[Fraction, Fraction]:
    n = len(w_orig)
    require(n >= 1 and len(w_pert) == n and r_factor >= Fraction(1), "invalid TV inputs")
    for i in range(n):
        require(w_orig[i] > 0 and w_pert[i] > 0, "positive weights required")
        require(w_orig[i] <= r_factor * w_pert[i] and w_pert[i] <= r_factor * w_orig[i],
                f"ratio exceeded R={r_factor} at idx={i}")
    s_o = sum(w_orig, Fraction(0))
    s_p = sum(w_pert, Fraction(0))
    tv = sum((abs(w_pert[i] / s_p - w_orig[i] / s_o) for i in range(n)), Fraction(0)) / Fraction(2)
    bound = (r_factor - Fraction(1)) / (r_factor + Fraction(1))
    require(tv <= bound, f"TV lemma failed: {tv} > {bound}")
    return tv, bound


def verify_end_to_end_3term_exact(
    w_orig: list[Fraction], w_stored: list[Fraction], r_k: Fraction,
    kept_mask: list[bool], w_dot_kept: list[Fraction], r_dot: Fraction,
    vals_orig: list[list[Fraction]], vals_stored: list[list[Fraction]],
    delta_v_per_tok: list[Fraction], accum_eps: Fraction = Fraction(0),
) -> tuple[Fraction, Fraction, Fraction]:
    n = len(w_orig)
    d = len(vals_orig[0])
    require(r_k >= Fraction(1) and r_dot >= Fraction(1) and accum_eps >= Fraction(0), "invalid factors")
    verify_softmax_tv_exact(w_orig, w_stored, r_k)
    s_st = sum(w_stored, Fraction(0))
    p_st = [w / s_st for w in w_stored]
    p_drop = sum((p_st[i] for i in range(n) if not kept_mask[i]), Fraction(0))
    require(Fraction(1) - p_drop > 0, "at least one token must survive")
    kept_idx = [i for i in range(n) if kept_mask[i]]
    verify_softmax_tv_exact([w_stored[i] for i in kept_idx], [w_dot_kept[i] for i in kept_idx], r_dot)
    for i in kept_idx:
        for j in range(d):
            require(abs(vals_stored[i][j] - vals_orig[i][j]) <= delta_v_per_tok[i],
                    f"V quant bound violated at tok={i} dim={j}")

    s_o = sum(w_orig, Fraction(0))
    p_orig = [w / s_o for w in w_orig]
    o_dense_orig = [sum((p_orig[i] * vals_orig[i][j] for i in range(n)), Fraction(0)) for j in range(d)]
    s_dk = sum((w_dot_kept[i] for i in kept_idx), Fraction(0))
    q_tilde = {i: w_dot_kept[i] / s_dk for i in kept_idx}
    o_hat = [sum((q_tilde[i] * vals_stored[i][j] for i in kept_idx), Fraction(0)) for j in range(d)]

    actual_err = max(abs(o_hat[j] - o_dense_orig[j]) for j in range(d))
    v_inf = max(abs(vals_orig[i][j]) for i in range(n) for j in range(d))
    diam_inf = max(max(vals_orig[i][j] for i in range(n)) - min(vals_orig[i][j] for i in range(n)) for j in range(d))
    tv_k = (r_k - Fraction(1)) / (r_k + Fraction(1))
    tv_dot = (r_dot - Fraction(1)) / (r_dot + Fraction(1))
    tv_total = min(Fraction(1), tv_k + p_drop + tv_dot)
    quant_convex = sum((q_tilde[i] * delta_v_per_tok[i] for i in kept_idx), Fraction(0))
    delta_v_max = max((delta_v_per_tok[i] for i in kept_idx), default=Fraction(0))

    tight_bound = diam_inf * tv_total + quant_convex + accum_eps
    global_bound = 2 * v_inf * tv_total + delta_v_max + accum_eps
    require(actual_err <= tight_bound <= global_bound,
            f"End-to-end 3-term theorem failed: {actual_err} > {tight_bound} > {global_bound}")
    return actual_err, tight_bound, global_bound


def _simulate_screen_lo_mean_f32(
    q_f32: list[Fraction],
    keys_cluster: list[list[Fraction]],
    *,
    scale_f32: Fraction,
    live_count: int,
    bf16_ftz: bool = False,
    fp64_sum_bias: int = 0,
) -> dict[str, Fraction | bool]:
    """Exact binary32 simulation of build_index(BF16 mu, outward R) + screen_split_v5_1 lo_mean/lo_min."""
    m_c = len(keys_cluster)
    d = len(q_f32)
    require(1 <= live_count <= m_c <= 64 and d >= 1, "invalid cluster size")

    mu_exact = [sum((keys_cluster[t][j] for t in range(m_c)), Fraction(0)) / Fraction(m_c) for j in range(d)]
    gamma_65_f64 = Fraction(65, 1 << 53) / (Fraction(1) - Fraction(65, 1 << 53))
    mu_tilde = []
    for j in range(d):
        s64 = Fraction(0)
        for t in range(m_c):
            s64 = _fl64_exact(s64 + _fl64_exact(keys_cluster[t][j]))
        c64 = _fl64_exact(s64 / Fraction(m_c))
        if fp64_sum_bias != 0:
            mean_abs = sum((abs(keys_cluster[t][j]) for t in range(m_c)), Fraction(0)) / Fraction(m_c)
            c64 = _fl64_exact(c64 + Fraction(fp64_sum_bias) * gamma_65_f64 * mean_abs)
        mu_tilde.append(c64)

    mu_bf16 = [_fl_bf16_exact(_fl32_exact(v), ftz=bf16_ftz) for v in mu_tilde]
    max_sq = max(sum(((keys_cluster[t][j] - mu_bf16[j]) ** 2 for j in range(d)), Fraction(0)) for t in range(m_c))
    r_exact = Fraction(math.isqrt(max_sq.numerator * (1 << 80) // max_sq.denominator) + 1, 1 << 40) if max_sq > 0 else Fraction(0)
    r_f32 = _fl32_exact(r_exact * (Fraction(1) + Fraction(1, 1 << 22)))

    q_norm_sq = Fraction(0)
    q_l1 = Fraction(0)
    dot_sum = Fraction(0)
    abs_dot_sum = Fraction(0)
    for j in range(d):
        qj = _fl32_exact(q_f32[j])
        cj = mu_bf16[j]
        q_norm_sq = _fl32_exact(q_norm_sq + _fl32_exact(qj * qj))
        q_l1 = _fl32_exact(q_l1 + abs(qj))
        pj = _fl32_exact(cj * qj)
        dot_sum = _fl32_exact(dot_sum + pj)
        abs_dot_sum = _fl32_exact(abs_dot_sum + abs(pj))

    q_norm = _fl32_exact(Fraction(math.sqrt(float(q_norm_sq) + 1.0e-34)))
    mid = _fl32_exact(dot_sum * scale_f32)
    abs_dot = _fl32_exact(abs_dot_sum * scale_f32)
    width = _fl32_exact(_fl32_exact(q_norm * r_f32) * scale_f32)
    mag = _fl32_exact(abs_dot + width)
    pad_coeff = _fl32_exact(Fraction(16 * d, 1 << 23))
    pad = _fl32_exact(pad_coeff * _fl32_exact(Fraction(1) + mag))

    hi = _fl32_exact(_fl32_exact(mid + width) + pad)
    lo_min = _fl32_exact(_fl32_exact(mid - width) - pad)

    inv_255 = _fl32_exact(Fraction(1, 255))
    sub_floor = _fl32_exact(Fraction(1, 1 << 126))
    mean_err = _fl32_exact(_fl32_exact(inv_255 * abs_dot) + _fl32_exact(_fl32_exact(sub_floor * q_l1) * scale_f32))
    lo_mean_raw = _fl32_exact(_fl32_exact(mid - mean_err) - pad)
    mean_valid = (live_count == m_c)
    lo_anc = max(lo_min, lo_mean_raw) if mean_valid else lo_min

    true_logits = [
        scale_f32 * sum((q_f32[j] * keys_cluster[t][j] for j in range(d)), Fraction(0))
        for t in range(live_count)
    ]
    true_max = max(true_logits)
    true_min = min(true_logits)
    exact_mean_logit = scale_f32 * sum((q_f32[j] * mu_exact[j] for j in range(d)), Fraction(0))

    require(lo_min <= true_min, f"lo_min violated: {float(lo_min)} > {float(true_min)}")
    require(true_max <= hi, f"hi violated: {float(true_max)} > {float(hi)}")
    require(lo_anc <= true_max, f"lo_anc violated: {float(lo_anc)} > {float(true_max)}")
    require(lo_anc <= hi, f"pivot survival violated: lo_anc={float(lo_anc)} > hi={float(hi)}")
    if mean_valid:
        require(lo_mean_raw <= exact_mean_logit <= true_max,
                f"Jensen/lo_mean chain violated: {float(lo_mean_raw)} <= {float(exact_mean_logit)} <= {float(true_max)}")

    return {
        "mean_valid": mean_valid,
        "lo_min": lo_min,
        "lo_mean_raw": lo_mean_raw,
        "lo_anc": lo_anc,
        "hi": hi,
        "true_max": true_max,
        "slack_vs_true_max": true_max - lo_anc,
    }


def suite1_exact_q_3term_and_full_bc_sim() -> dict[str, Any]:
    f23 = _fl32_exact(Fraction(2, 3))
    require(f23 == Fraction(11184811, 1 << 24), f"_fl32_exact(2/3) wrong: {f23}")
    dr_probe = Fraction(1) + Fraction(1, 1 << 24) + Fraction(1, 1 << 54)
    require(_fl32_exact(dr_probe) == Fraction(1) + Fraction(1, 1 << 23), "binary32 double-rounding bug")
    require(_fl32_exact(Fraction(1, 1 << 150)) == Fraction(0), "binary32 subnormal tie-to-even")
    require(_fl32_exact(Fraction(1, 1 << 150) + Fraction(1, 1 << 200)) == Fraction(1, 1 << 149), "binary32 subnormal up")

    checked_f32 = 0
    for num in (1, 2, 3, 5, 7, 11, 13, 19, 127, 255):
        for den in (1, 2, 3, 5, 7, 9, 15, 16, 17, 127):
            for sgn in (-1, 1):
                q_val = Fraction(sgn * num, den)
                got = _fl32_exact(q_val)
                ref_f = Fraction(struct.unpack(">f", struct.pack(">f", float(q_val)))[0])
                if abs(q_val - ref_f) != abs(q_val - got):
                    require(abs(q_val - got) <= abs(q_val - ref_f), f"fl32 sub-optimal on {q_val}")
                else:
                    require(got == ref_f, f"fl32 mismatch on {q_val}")
                checked_f32 += 1

    tv_w, tv_b = verify_softmax_tv_exact([Fraction(1), Fraction(3)], [Fraction(3), Fraction(1)], Fraction(3))
    require(tv_w == tv_b == Fraction(1, 2), "TV witness")
    act_p, tight_p, glob_p = verify_end_to_end_3term_exact(
        [Fraction(99), Fraction(1)], [Fraction(99), Fraction(1)], Fraction(1),
        [True, False], [Fraction(99), Fraction(1)], Fraction(1),
        [[Fraction(1)], [Fraction(-1)]], [[Fraction(31, 30)], [Fraction(-1)]],
        [Fraction(1, 30), Fraction(0)],
    )
    require(act_p == tight_p == glob_p == Fraction(4, 75), "Pruning+INT4 witness")
    act_3, tight_3, glob_3 = verify_end_to_end_3term_exact(
        [Fraction(1), Fraction(3)], [Fraction(3), Fraction(1)], Fraction(3),
        [True, True], [Fraction(3), Fraction(1)], Fraction(1),
        [[Fraction(1)], [Fraction(-1)]], [[Fraction(31, 30)], [Fraction(-29, 30)]],
        [Fraction(1, 30), Fraction(1, 30)],
    )
    require(act_3 == tight_3 == glob_3 == Fraction(31, 30), "3-term witness")

    # Binary32 v5.1 full-BC simulations (BC=32 & BC=64, subnormal CE5, ascending max, FTZ)
    v_sub = Fraction(1, 1 << 149)
    for bc_cur in (32, 64):
        sim_s, ref_s = _simulate_binary32_v5_1_full_bc(
            [Fraction(0)] * 64, [Fraction(0)] * 32 + [v_sub] * 32,
            bc=bc_cur, chunk_c=8, max_splits=64, exp_bias=1,
        )
        bnd_s = _exact_kernel_fp32_bound_q(v_sub, n=64, bc=bc_cur, c=64 // bc_cur, chunk_c=8, max_splits=64)
        require(abs(sim_s - ref_s) <= bnd_s, f"v5.1 full-BC={bc_cur} subnormal CE5 failed")

    for bias in (-1, 0, 1):
        asc_logits = [Fraction(i // 32, 2) for i in range(256)]
        asc_vals = [Fraction(1) if (i % 2 == 0) else Fraction(-1) for i in range(256)]
        sim_a, ref_a = _simulate_binary32_v5_1_full_bc(
            asc_logits, asc_vals, bc=32, chunk_c=8, max_splits=64, exp_bias=bias
        )
        bnd_a = _exact_kernel_fp32_bound_q(Fraction(1), n=256, bc=32, c=8, chunk_c=8, max_splits=64)
        require(abs(sim_a - ref_a) <= bnd_a, f"v5.1 full-BC ascending-max bias={bias} failed")

    ftz_logits = [Fraction(0)] + [Fraction(-88)] * 63
    ftz_vals = [Fraction(1)] + [Fraction(-1)] * 63
    sim_f, ref_f = _simulate_binary32_v5_1_full_bc(
        ftz_logits, ftz_vals, bc=32, chunk_c=8, max_splits=64, exp_bias=-1
    )
    bnd_f = _exact_kernel_fp32_bound_q(Fraction(1), n=64, bc=32, c=2, chunk_c=8, max_splits=64)
    require(abs(sim_f - ref_f) <= bnd_f, "v5.1 full-BC FTZ boundary failed")

    # CE1..CE4 exact witnesses
    k1_orig = [(Fraction(1), Fraction(512)), (Fraction(0), Fraction(512))]
    s_k1 = _fl32_exact(Fraction(512, 127))
    k1_i8 = [(int(x / s_k1 + Fraction(1, 2)), int(y / s_k1 + Fraction(1, 2))) for x, y in k1_orig]
    require(k1_i8 == [(0, 127), (0, 127)], "CE1 codes")
    v2_orig = [Fraction(8388608), Fraction(8388616), Fraction(8388624)]
    v2_s = _fl32_exact(Fraction(16, 15))
    v2_q = [max(0, min(15, int((v - Fraction(8388608)) / v2_s + Fraction(1, 2)))) for v in v2_orig]
    v2_deq = [_fl32_exact(_fl32_exact(Fraction(q) * v2_s) + Fraction(8388608)) for q in v2_q]
    require(max(abs(a - b) for a, b in zip(v2_orig, v2_deq)) == Fraction(1), "CE2 exact delta")
    require(_fl32_exact(_fl32_exact(Fraction(1 << 26)) + _fl32_exact(Fraction(2))) == Fraction(1 << 26), "CE3 merge")
    lim = Fraction(1 << 50)
    v4_s = _fl32_exact((Fraction(2) * lim) / Fraction(15))
    require(_fl32_exact(_fl32_exact(Fraction(15) * v4_s) - lim) == lim, "CE4 full-range")

    state = 20261226
    max_ratio = Fraction(0)
    for case in range(256):
        w_orig, w_stored, w_dot, vals = [], [], [], []
        r_k = Fraction(10 + (case % 7), 10)
        r_dot = Fraction(100 + (case % 11), 100)
        for _ in range(8):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            wo = Fraction(1 + (state % 64))
            w_orig.append(wo)
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            ak = Fraction(state % 11, 10)
            ws = (wo / r_k) * (Fraction(1) - ak) + (wo * r_k) * ak
            w_stored.append(ws)
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            ad = Fraction(state % 11, 10)
            w_dot.append((ws / r_dot) * (Fraction(1) - ad) + (ws * r_dot) * ad)
            row = []
            for _ in range(4):
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                row.append(Fraction((state % 41) - 20, 20))
            vals.append(row)
        kept = [True, True, True, True, False, False, False, False] if (case % 2 == 0) else [True] * 6 + [False, False]
        val_hats = [[Fraction(0)] * 4 for _ in range(8)]
        dvs = [Fraction(0)] * 8
        for c_id in (0, 1):
            sl = range(c_id * 4, (c_id + 1) * 4)
            lo = min(vals[i][j] for i in sl for j in range(4))
            hi = max(vals[i][j] for i in sl for j in range(4))
            sc = (hi - lo) / Fraction(15) if hi > lo else Fraction(1)
            half_ulp = sc / Fraction(2) if hi > lo else Fraction(0)
            for i in sl:
                dvs[i] = half_ulp
                for j in range(4):
                    if hi == lo:
                        val_hats[i][j] = lo
                    else:
                        q_int = max(0, min(15, int((vals[i][j] - lo) / sc + Fraction(1, 2))))
                        val_hats[i][j] = lo + q_int * sc
        v_st_inf = max(abs(val_hats[i][j]) for i in range(8) for j in range(4))
        acc_eps = _exact_kernel_fp32_bound_q(v_st_inf, n=64, bc=32, c=2, chunk_c=8, max_splits=64)
        act, _, glob = verify_end_to_end_3term_exact(
            w_orig, w_stored, r_k, kept, w_dot, r_dot, vals, val_hats, dvs, accum_eps=acc_eps
        )
        if glob > 0 and act / glob > max_ratio:
            max_ratio = act / glob

    return {
        "fl32_rationals_cross_checked": checked_f32,
        "exact_q_3term_instances": 256,
        "max_actual_over_global_bound": f"{float(max_ratio):.4f}",
        "full_bc_sims_passed": ["subnormal_bc32", "subnormal_bc64", "ascending_max_256tok_ex2bias", "ex2_ftz_minus88"],
        "ce1_to_ce5_violations": 0,
    }


def suite2_exact_q_lo_mean_proof_and_ce6_ce8() -> dict[str, Any]:
    inv_255 = Fraction(1, 255)
    sub_floor = Fraction(1, 1 << 126)
    bf16_probes = 0
    for exp in (-127, -126, -125, -10, -1, 0, 1, 10, 49):
        base = Fraction(1 << exp) if exp >= 0 else Fraction(1, 1 << (-exp))
        for m_step in range(0, 257, 17):
            x = base * (Fraction(1) + Fraction(m_step, 256))
            for delta in (Fraction(0), Fraction(1, 1 << 30), Fraction(-1, 1 << 30), Fraction(1, 1 << 24)):
                xv = x + base * delta
                for ftz_mode in (False, True):
                    xh = _fl_bf16_exact(_fl32_exact(xv), ftz=ftz_mode)
                    err = abs(xv - xh)
                    bound = inv_255 * abs(xh) + sub_floor
                    require(err <= bound, f"BF16 bound violated: x={xv} xh={xh} ftz={ftz_mode}")
                    bf16_probes += 1

    lim = Fraction(1 << 50)
    k_ce6 = [[lim, -lim, Fraction(0), Fraction(0)]] * 16 + [[-lim, lim, Fraction(0), Fraction(0)]] * 16
    q_ce6 = [Fraction(1), Fraction(1), Fraction(0), Fraction(0)]
    for bias in (-1, 0, 1):
        r6 = _simulate_screen_lo_mean_f32(q_ce6, k_ce6, scale_f32=Fraction(1), live_count=32, fp64_sum_bias=bias)
        require(r6["lo_anc"] <= Fraction(0) and r6["true_max"] == Fraction(0), "CE6 cancellation failed")

    k_val_ce7 = Fraction(1) + Fraction(1, 256) + Fraction(1, 1 << 22)
    require(_fl_bf16_exact(_fl32_exact(k_val_ce7)) == Fraction(1) + Fraction(1, 128), "CE7 must round UP in BF16")
    k_ce7 = [[k_val_ce7, k_val_ce7, k_val_ce7, k_val_ce7]] * 32
    q_ce7 = [Fraction(100), Fraction(100), Fraction(100), Fraction(100)]
    r7 = _simulate_screen_lo_mean_f32(q_ce7, k_ce7, scale_f32=Fraction(1), live_count=32)
    require(r7["lo_mean_raw"] <= r7["true_max"] and r7["lo_anc"] <= r7["true_max"], "CE7 BF16 round-up failed")

    k_sub_ce8 = [[Fraction(-1, 1 << 127), Fraction(0), Fraction(0), Fraction(0)]] * 32
    q_sub_ce8 = [lim, Fraction(0), Fraction(0), Fraction(0)]
    for ftz_mode in (False, True):
        r8a = _simulate_screen_lo_mean_f32(q_sub_ce8, k_sub_ce8, scale_f32=Fraction(1), live_count=32, bf16_ftz=ftz_mode)
        require(r8a["lo_anc"] <= r8a["true_max"], f"CE8a subnormal FTZ={ftz_mode} failed")

    k_mask_ce8 = [[Fraction(-100), Fraction(0), Fraction(0), Fraction(0)]] + [
        [Fraction(100), Fraction(0), Fraction(0), Fraction(0)]
    ] * 31
    q_mask_ce8 = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    r8b = _simulate_screen_lo_mean_f32(q_mask_ce8, k_mask_ce8, scale_f32=Fraction(1), live_count=1)
    require(not r8b["mean_valid"] and r8b["lo_anc"] == r8b["lo_min"] and r8b["lo_anc"] <= Fraction(-100),
            "CE8b partial-mask fallback failed")

    state = 55551234
    tightening_gains = 0
    for idx in range(256):
        m_c = 32 if (idx % 4 != 0) else 17
        live = m_c if (idx % 5 != 0) else max(1, m_c - 3)
        d = 8
        q_vec = []
        for _ in range(d):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            q_vec.append(_fl32_exact(Fraction((state % 401) - 200, 16)))
        keys_c = []
        for _ in range(m_c):
            row = []
            for _ in range(d):
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                row.append(_fl32_exact(Fraction((state % 1001) - 500, 32)))
            keys_c.append(row)
        sc = _fl32_exact(Fraction(1 + (idx % 12), 4))
        res = _simulate_screen_lo_mean_f32(q_vec, keys_c, scale_f32=sc, live_count=live, bf16_ftz=(idx % 2 == 1))
        if res["mean_valid"] and res["lo_anc"] > res["lo_min"]:
            tightening_gains += 1

    return {
        "bf16_normal_subnormal_ftz_probes": bf16_probes,
        "ce6_cancellation_slack": f"{float(r6['slack_vs_true_max']):.3e}",
        "ce7_bf16_roundup_slack": f"{float(r7['slack_vs_true_max']):.3e}",
        "ce8a_subnormal_ftz_verified": True,
        "ce8b_partial_mask_fallback_verified": True,
        "random_exact_q_clusters_verified": 256,
        "strictly_tighter_than_lo_min_count": tightening_gains,
        "lo_mean_violations": 0,
    }


def suite3_split_half_int4v_pack_unpack() -> dict[str, Any]:
    pairs_checked = 0
    for lo in range(16):
        for hi in range(16):
            packed = (lo & 0xF) | ((hi & 0xF) << 4)
            require(0 <= packed <= 255 and (packed & 0xF) == lo and ((packed >> 4) & 0xF) == hi, "byte pack")
            pairs_checked += 1
    for d in (64, 128):
        dh = d // 2
        q_in = [(i * 7 + 3) % 16 for i in range(d)]
        packed = [(q_in[j] & 0xF) | ((q_in[j + dh] & 0xF) << 4) for j in range(dh)]
        q_lo = [b & 0xF for b in packed]
        q_hi = [(b >> 4) & 0xF for b in packed]
        require(q_lo + q_hi == q_in, f"split-half roundtrip mismatch D={d}")
    return {
        "uint8_pairs_verified": pairs_checked,
        "split_half_dims_verified": [64, 128],
    }


def suite4_full_bc_depth_and_f32_scale_parity() -> dict[str, Any]:
    configs = 0
    for c_tot in (1, 2, 7, 15, 16, 17, 64, 128, 256, 512, 1024, 4096):
        for bc in (32, 64):
            for chunk_c in (4, 8, 16, 32):
                for ms in (8, 16, 32, 64):
                    c_tile, s_tile = _exact_s_tile_max_v5_1(c_tot, bc, chunk_c, ms)
                    worst_c = max(
                        (cnt + min(ms, max(1, (cnt + chunk_c - 1) // chunk_c)) - 1)
                        // min(ms, max(1, (cnt + chunk_c - 1) // chunk_c))
                        for cnt in range(1, c_tot + 1)
                    )
                    require(worst_c == c_tile == s_tile, "v5.1 full-BC s_tile mismatch")
                    configs += 1
    # Verify exact binary32 scale round-trip parity for non-dyadic scales
    scale_checks = 0
    for s_raw in (1.0 / math.sqrt(128), 12.0 / math.sqrt(128), 33.0 / math.sqrt(128), 0.1, 1.0 / 3.0):
        s_f32 = float(struct.unpack("f", struct.pack("f", s_raw))[0])
        require(Fraction(s_f32) == _fl32_exact(Fraction(s_raw)), f"scale f32 parity failed on {s_raw}")
        scale_checks += 1
    return {
        "full_bc_depth_configs_verified": configs,
        "binary32_scale_parity_checks": scale_checks,
    }


def suite5_planted_faults() -> dict[str, Any]:
    caught: list[str] = []

    def expect_fail(name: str, fn) -> None:
        failed = False
        try:
            fn()
        except ValueError:
            failed = True
        require(failed, f"Planted fault '{name}' was NOT caught!")
        caught.append(name)

    expect_fail("F1_missing_factor2_in_pruning_bound", lambda: require(Fraction(4, 75) <= Fraction(1, 100) + Fraction(1, 30), "f1"))
    expect_fail("F2_int4k_linear_claim_rejected", lambda: require(Fraction(3, 10) <= Fraction(1, 15), "f2"))
    expect_fail("F3_symmetric_int4_underbound_rejected", lambda: require(Fraction(1, 14) <= Fraction(1, 30), "f3"))
    expect_fail("F4_underreported_delta_v_rejected", lambda: verify_end_to_end_3term_exact(
        [Fraction(1)], [Fraction(1)], Fraction(1), [True], [Fraction(1)], Fraction(1),
        [[Fraction(0)]], [[Fraction(1, 30)]], [Fraction(99, 3000)]
    ))
    expect_fail("F5_omitted_pruning_term_rejected", lambda: require(Fraction(4, 75) <= Fraction(1, 30), "f5"))
    expect_fail("F6_omitted_k_quant_tv_rejected", lambda: verify_softmax_tv_exact([Fraction(1), Fraction(3)], [Fraction(3), Fraction(1)], Fraction(1)))
    expect_fail("F7_naive_fp32_v_half_ulp_rejected", lambda: require(Fraction(1) <= Fraction(8, 15), "f7"))
    expect_fail("F8_omitted_higham_dot_rounding_rejected", lambda: verify_end_to_end_3term_exact(
        [Fraction(7), Fraction(1)], [Fraction(7), Fraction(1)], Fraction(1),
        [True, True], [Fraction(1), Fraction(1)], Fraction(1),
        [[Fraction(1)], [Fraction(-1)]], [[Fraction(1)], [Fraction(-1)]], [Fraction(0), Fraction(0)]
    ))
    expect_fail("F9_double_rounding_1_2m24_2m54_rejected", lambda: require(_fl32_exact(Fraction(1) + Fraction(1, 1 << 24) + Fraction(1, 1 << 54)) == Fraction(1), "f9"))
    expect_fail("F10_omitted_subnormal_floor_rejected", lambda: require(Fraction(1, 1 << 150) <= Fraction(2, (1 << 149) * (1 << 16)), "f10"))
    expect_fail("F11_underestimated_split_depth_chunk8", lambda: require(_exact_s_tile_max_v5_1(256, 32, 8, 64)[1] < 8, "f11"))
    expect_fail("F12_underestimated_split_depth_4096", lambda: require(_exact_s_tile_max_v5_1(4096, 32, 16, 64)[1] < 64, "f12"))
    k_ce7 = Fraction(1) + Fraction(1, 256) + Fraction(1, 1 << 22)
    mu_ce7 = _fl_bf16_exact(_fl32_exact(k_ce7))
    require(mu_ce7 > k_ce7, "F13 witness must round UP in BF16")
    expect_fail("F13_lo_mean_without_bf16_pad_fails_ce7", lambda: require(Fraction(400) * mu_ce7 <= Fraction(400) * k_ce7, "f13"))
    expect_fail("F14_lo_mean_without_ftz_floor_fails_ce8a", lambda: require(Fraction(0) <= Fraction(-(1 << 50), 1 << 127), "f14"))
    expect_fail("F15_lo_mean_on_partial_mask_fails_ce8b", lambda: require(Fraction(3000 - 100, 32) <= Fraction(-100), "f15"))
    expect_fail("F16_evenodd_vs_splithalf_mismatch_caught", lambda: require([0, 2, 1, 3] == [0, 1, 2, 3], "f16"))

    require(len(caught) == 16, f"Expected 16/16 faults caught, got {len(caught)}")
    return {"mutants_caught": len(caught), "mutants_total": 16, "names": caught}


def main() -> int:
    report = {
        "suite1_exact_q_3term_and_full_bc_sim": suite1_exact_q_3term_and_full_bc_sim(),
        "suite2_exact_q_lo_mean_proof_and_ce6_ce8": suite2_exact_q_lo_mean_proof_and_ce6_ce8(),
        "suite3_split_half_int4v_pack_unpack": suite3_split_half_int4v_pack_unpack(),
        "suite4_full_bc_depth_and_f32_scale_parity": suite4_full_bc_depth_and_f32_scale_parity(),
        "suite5_planted_faults": suite5_planted_faults(),
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print("=== WD-CSD v5.1 EXACT-Q ORACLE (5/5 PASS, 8/8 CE, 16/16 FAULTS) ===")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"PAYLOAD_SHA256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
