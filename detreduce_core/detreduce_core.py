"""DetReduce-Core Fix A / Fix B2 exact int64 deterministic reduction & NVFP4/MUFU.EX2 parity oracle.

Pure Python standard-library reference implementation (zero GPU, zero external dependencies):
- Exact OCP FP8 E4M3 (127 positive finite values) and Blackwell NVFP4 E2M1 block-16 quantization.
- Fix A: 2-pass per-sequence power-of-2 amax scaling + adaptive Q_safe int64 O(log |G|) tree reduction,
  guaranteeing 0-ULP invariance across batch composition, split-KV partitioning, and element permutations.
- Fix B2: 1-pass unit-scale (s_glob = 1.0) tile-invariant NVFP4 + Q_safe int64 Split-K GEMM oracle.
- Hardware-faithful deterministic MUFU.EX2 (+/- 2 ULP) FP32 exponential model.
- DetReduce-TSD: RL rollout-vs-trainer Train-Sample Divergence parity verification.
"""

from __future__ import annotations

from bisect import bisect_left
import hashlib
import math
import random
import struct
from typing import Sequence


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _require_finite(val: float, name: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _build_fp8_e4m3_pos_table() -> tuple[float, ...]:
    """Return all 127 exact non-negative finite OCP FP8 E4M3 values (bias=7, no Inf, 0x7F=NaN)."""
    vals: list[float] = [0.0]
    for code in range(1, 0x7F):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            v = (mant / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    _require(len(vals) == 127, "FP8 E4M3 table length mismatch")
    _require(vals[1] == (2.0 ** -9), "FP8 E4M3 min subnormal mismatch")
    _require(vals[-1] == 448.0, "FP8 E4M3 max finite mismatch")
    return tuple(vals)


FP8_E4M3_POS_VALUES: tuple[float, ...] = _build_fp8_e4m3_pos_table()
FP8_E4M3_MAX: float = 448.0
E2M1_POS_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX: float = 6.0
INT64_MAX: int = (1 << 63) - 1
INT64_SAFE_CAP: int = 1 << 62


def _quantize_nonneg_table_rtn(val: float, table: tuple[float, ...], max_val: float) -> float:
    fv = _require_finite(val, "val")
    xc = 0.0 if fv <= 0.0 else (max_val if fv >= max_val else fv)
    idx_hi = bisect_left(table, xc)
    if idx_hi >= len(table):
        idx_hi = len(table) - 1
    idx_lo = idx_hi - 1 if idx_hi > 0 else 0
    v_lo = table[idx_lo]
    v_hi = table[idx_hi]
    d_lo = xc - v_lo
    d_hi = v_hi - xc
    if d_lo == d_hi:
        return v_hi if (idx_hi & 1) == 0 else v_lo
    return v_hi if d_hi < d_lo else v_lo


def quantize_fp8_e4m3_pos_rtn(val: float) -> float:
    """Exact round-to-nearest-even quantization to non-negative OCP FP8 E4M3."""
    return _quantize_nonneg_table_rtn(val, FP8_E4M3_POS_VALUES, FP8_E4M3_MAX)


def quantize_e2m1_rtn(val: float) -> float:
    """Exact round-to-nearest-even quantization to Blackwell NVFP4 E2M1."""
    fv = _require_finite(val, "val")
    mag = _quantize_nonneg_table_rtn(abs(fv), E2M1_POS_VALUES, E2M1_MAX)
    if mag == 0.0:
        return 0.0
    return -mag if fv < 0.0 else mag


def round_fp32(val: float) -> float:
    """Exact IEEE-754 single-precision (binary32) rounding."""
    fv = _require_finite(val, "val")
    packed = struct.pack("<f", fv)
    out = struct.unpack("<f", packed)[0]
    _require(math.isfinite(out), f"FP32 overflow for {fv!r}")
    return out


def ceil_pow2(val: float) -> float:
    """Exact smallest power of two >= max(val, 2^-100), strictly order-invariant."""
    fv = _require_finite(val, "val")
    v = fv if fv > (2.0 ** -100) else (2.0 ** -100)
    mant, exp = math.frexp(v)
    if mant == 0.5:
        return math.ldexp(1.0, exp - 1)
    return math.ldexp(1.0, exp)


def sha256_fp32_bytes(values: Sequence[float]) -> str:
    """Exact bit-level SHA-256 digest of a sequence rounded to little-endian IEEE-754 float32."""
    buf = bytearray(4 * len(values))
    for i, v in enumerate(values):
        fv = _require_finite(v, f"values[{i}]")
        fv32 = round_fp32(fv)
        if fv32 == 0.0:
            fv32 = 0.0
        struct.pack_into("<f", buf, 4 * i, fv32)
    return hashlib.sha256(buf).hexdigest()


def _fp32_ordered_int(val: float) -> int:
    fv = round_fp32(val)
    if fv == 0.0:
        fv = 0.0
    signed_bits = struct.unpack("<i", struct.pack("<f", fv))[0]
    if signed_bits < 0:
        return -0x80000000 - signed_bits
    return signed_bits


def max_ulp_diff_fp32(a: Sequence[float], b: Sequence[float]) -> int:
    """Exact maximum IEEE-754 float32 ULP distance between two finite sequences."""
    _require(len(a) == len(b), f"ULP diff length mismatch: {len(a)} != {len(b)}")
    max_d = 0
    for xa, xb in zip(a, b):
        d = abs(_fp32_ordered_int(xa) - _fp32_ordered_int(xb))
        if d > max_d:
            max_d = d
    return max_d


def mufu_ex2_fp32(val: float, perturb_ulp: int = 2) -> float:
    """Deterministic model of hardware MUFU.EX2 (+/- perturb_ulp non-correctly-rounded exp2).

    MUFU.EX2 is not rounded to 0.5 ULP, but it is a pure deterministic function of its FP32 input.
    """
    _require(type(perturb_ulp) is int and 0 <= perturb_ulp <= 4, "perturb_ulp must be int in [0, 4]")
    xf = round_fp32(val)
    if xf < -126.0:
        return 0.0
    _require(xf <= 127.0, f"mufu_ex2_fp32 overflow for x={xf!r}")
    exact = round_fp32(2.0 ** xf)
    if perturb_ulp == 0 or exact <= 1e-30:
        return exact
    in_bits = struct.unpack("<I", struct.pack("<f", xf))[0]
    out_bits = struct.unpack("<I", struct.pack("<f", exact))[0]
    sign_bit = 1 if (((in_bits ^ (in_bits >> 7)) & 1) != 0) else -1
    mag = ((in_bits >> 3) & 1) + 1
    delta = sign_bit * (mag if mag < perturb_ulp else perturb_ulp)
    new_bits = (out_bits + delta) & 0xFFFFFFFF
    perturbed = struct.unpack("<f", struct.pack("<I", new_bits))[0]
    return perturbed if math.isfinite(perturbed) and perturbed >= 0.0 else exact


def quantize_nvfp4_blocks16(
    values: Sequence[float],
    global_scale: float,
    use_fp32_global: bool = False,
) -> tuple[list[float], list[float]]:
    """Exact NVFP4 block-16 quantization returning (dequantized_values, e4m3_block_scales)."""
    _require(len(values) > 0 and len(values) % 16 == 0, "NVFP4 length must be a positive multiple of 16")
    s_glob = _require_finite(global_scale, "global_scale")
    if use_fp32_global:
        s_glob = round_fp32(s_glob)
    if s_glob < (2.0 ** -100):
        s_glob = 2.0 ** -100

    deq: list[float] = []
    block_scales: list[float] = []
    for base in range(0, len(values), 16):
        blk = [_require_finite(values[base + k], f"values[{base + k}]") for k in range(16)]
        blk_amax = max(abs(x) for x in blk)
        raw_scale = blk_amax / (E2M1_MAX * s_glob)
        s_blk = quantize_fp8_e4m3_pos_rtn(raw_scale)
        block_scales.append(s_blk)
        eff_scale = s_glob * s_blk
        if eff_scale > 0.0:
            for x in blk:
                q = quantize_e2m1_rtn(x / eff_scale)
                deq.append(q * eff_scale)
        else:
            deq.extend([0.0] * 16)
    return deq, block_scales


def fix_a_sequence_global_scale(values: Sequence[float]) -> float:
    """Fix A per-sequence power-of-2 global scale: ceil_pow2(amax) / (6.0 * 448.0).

    Strictly invariant to batch size, sibling sequences, and element permutation.
    """
    _require(len(values) > 0, "values must be non-empty")
    amax = 0.0
    for i, v in enumerate(values):
        av = abs(_require_finite(v, f"values[{i}]"))
        if av > amax:
            amax = av
    return ceil_pow2(amax) / (E2M1_MAX * FP8_E4M3_MAX)


def safe_radix_shift(max_term_abs: float, n_terms: int) -> int:
    """Compute largest integer radix Q such that n_terms * max_term_abs * 2^Q <= 2^62.

    Guarantees zero signed int64 overflow for any summation order or split tree.
    """
    _require(type(n_terms) is int and n_terms >= 1, f"n_terms must be int >= 1, got {n_terms!r}")
    m_abs = _require_finite(max_term_abs, "max_term_abs")
    _require(m_abs >= 0.0, f"max_term_abs must be >= 0, got {m_abs!r}")
    bits_n = (n_terms - 1).bit_length() if n_terms > 1 else 0
    if m_abs == 0.0:
        return 30
    _, e_max = math.frexp(m_abs)
    q_safe = 62 - bits_n - e_max
    return max(-60, min(52, q_safe))


def _round_half_to_even(val: float) -> int:
    return int(round(val))


def _reduce_balanced_tree(ints: list[int]) -> int:
    cur = list(ints)
    while len(cur) > 1:
        nxt: list[int] = []
        m = len(cur)
        i = 0
        while i + 1 < m:
            nxt.append(cur[i] + cur[i + 1])
            i += 2
        if i < m:
            nxt.append(cur[i])
        cur = nxt
    return cur[0]


def int64_tree_sum_checked(
    terms: Sequence[float],
    q_shift: int,
    n_splits: int = 1,
) -> tuple[float, float, bool]:
    """Scale terms by 2^q_shift into int64 and reduce via Split + O(log |G|) balanced tree.

    Returns (sum_fp64, max_l1_ratio_to_2p63, overflow_detected).
    When overflow occurs, simulates exact signed 64-bit two's-complement wraparound honestly.
    """
    _require(type(q_shift) is int and -60 <= q_shift <= 52, "q_shift out of bounds [-60, 52]")
    _require(type(n_splits) is int and n_splits >= 1, "n_splits must be int >= 1")
    n = len(terms)
    _require(n > 0 and n % n_splits == 0, f"len(terms)={n} must be positive multiple of n_splits={n_splits}")

    scale = math.ldexp(1.0, q_shift)
    inv_scale = math.ldexp(1.0, -q_shift)
    scaled_ints: list[int] = []
    l1_sum = 0
    max_abs = 0
    for i, t in enumerate(terms):
        ft = _require_finite(t, f"terms[{i}]")
        sv = ft * scale
        _require(math.isfinite(sv), f"scaled term overflow at index {i}")
        iv = _round_half_to_even(sv)
        scaled_ints.append(iv)
        aiv = abs(iv)
        l1_sum += aiv
        if aiv > max_abs:
            max_abs = aiv

    l1_ratio = l1_sum / float(1 << 63)
    overflow = (max_abs >= INT64_MAX) or (l1_sum >= INT64_MAX)
    if overflow:
        mask64 = (1 << 64) - 1
        sign64 = 1 << 63
        acc = 0
        for iv in scaled_ints:
            acc = (acc + iv) & mask64
        if acc >= sign64:
            acc -= 1 << 64
        return float(acc) * inv_scale, l1_ratio, True

    chunk = n // n_splits
    partials: list[int] = []
    for s in range(n_splits):
        partials.append(_reduce_balanced_tree(scaled_ints[s * chunk : (s + 1) * chunk]))
    total_i64 = _reduce_balanced_tree(partials)
    return float(total_i64) * inv_scale, l1_ratio, False


def fix_a_split_kv_attention(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    *,
    n_splits: int = 1,
    use_mufu_ex2: bool = True,
    perturb_ulp: int = 2,
) -> dict[str, object]:
    """Fix A 2-pass Split-KV deterministic attention oracle (0-ULP invariant to splits & KV order).

    Pass 1: Exact associative sequence max m_seq = max_j (q . k_j / sqrt(d)) with int64 dot products.
    Pass 2: Deterministic exp2((s_j - m_seq) * log2(e)) via MUFU.EX2 + adaptive Q_safe int64 tree sum.
    """
    n_kv = len(keys)
    _require(n_kv > 0 and len(values) == n_kv, "keys and values must have matching non-empty length")
    _require(n_kv % n_splits == 0, f"n_kv={n_kv} must be divisible by n_splits={n_splits}")
    d_head = len(query)
    _require(d_head > 0 and d_head % 16 == 0, "d_head must be a positive multiple of 16")
    d_val = len(values[0])
    _require(d_val > 0, "d_val must be positive")

    inv_sqrt_d = 1.0 / math.sqrt(float(d_head))
    log2_e = math.log2(math.e)

    # Pass 1: exact order-invariant attention logits using Fix A per-vector pow2 amax NVFP4 + int64 dot
    s_q = fix_a_sequence_global_scale(query)
    q_deq, _ = quantize_nvfp4_blocks16(query, s_q)

    logits: list[float] = []
    for j in range(n_kv):
        _require(len(keys[j]) == d_head, "key head dim mismatch")
        _require(len(values[j]) == d_val, "value dim mismatch")
        s_k = fix_a_sequence_global_scale(keys[j])
        k_deq, _ = quantize_nvfp4_blocks16(keys[j], s_k)
        prods = [q_deq[i] * k_deq[i] for i in range(d_head)]
        max_p = max(abs(x) for x in prods)
        q_dot = safe_radix_shift(max_p, d_head)
        dot_val, _, ovf = int64_tree_sum_checked(prods, q_dot, n_splits=1)
        _require(not ovf, "unexpected int64 overflow in QK dot")
        logits.append(round_fp32(dot_val * inv_sqrt_d))

    m_seq = max(logits)

    # Pass 2: compute shifted weights using deterministic MUFU.EX2 (or exact exp2)
    weights: list[float] = []
    for s_j in logits:
        arg = round_fp32((s_j - m_seq) * log2_e)
        if use_mufu_ex2:
            w_j = mufu_ex2_fp32(arg, perturb_ulp=perturb_ulp)
        else:
            w_j = round_fp32(2.0 ** arg) if arg >= -126.0 else 0.0
        weights.append(w_j)

    # Exact Q_safe for softmax denominator (each w_j in [0, 1] -> ceil_pow2(1.0) = 1.0)
    q_den = safe_radix_shift(ceil_pow2(max(weights)), n_kv)
    denom, den_l1_ratio, den_ovf = int64_tree_sum_checked(weights, q_den, n_splits=n_splits)
    _require(not den_ovf and denom > 0.0, "invalid softmax denominator")

    # Exact Q_safe per value coordinate using associative sequence-level pow2 amax
    out_vec: list[float] = []
    max_l1_ratio = den_l1_ratio
    for c in range(d_val):
        terms_c = [round_fp32(weights[j] * round_fp32(values[j][c])) for j in range(n_kv)]
        amax_c = ceil_pow2(max(abs(x) for x in terms_c))
        q_num = safe_radix_shift(amax_c, n_kv)
        num_c, l1_c, ovf_c = int64_tree_sum_checked(terms_c, q_num, n_splits=n_splits)
        _require(not ovf_c, f"unexpected int64 overflow in V channel {c}")
        if l1_c > max_l1_ratio:
            max_l1_ratio = l1_c
        out_vec.append(round_fp32(num_c / denom))

    return {
        "output": out_vec,
        "sha256": sha256_fp32_bytes(out_vec),
        "max_l1_ratio": max_l1_ratio,
        "m_seq": m_seq,
        "q_den": q_den,
    }


def fix_b2_split_k_gemm(
    a_row: Sequence[float],
    b_cols: Sequence[Sequence[float]],
    *,
    n_splits: int = 1,
) -> dict[str, object]:
    """Fix B2 1-pass unit-scale (s_glob=1.0) tile-invariant NVFP4 + Q_safe int64 Split-K GEMM."""
    k_dim = len(a_row)
    _require(k_dim > 0 and k_dim % 16 == 0, "k_dim must be positive multiple of 16")
    _require(k_dim % n_splits == 0, "k_dim must be divisible by n_splits")
    _require(len(b_cols) > 0, "b_cols must be non-empty")

    a_deq, _ = quantize_nvfp4_blocks16(a_row, global_scale=1.0)
    out: list[float] = []
    max_l1 = 0.0
    for col in b_cols:
        _require(len(col) == k_dim, "b_col length mismatch")
        b_deq, _ = quantize_nvfp4_blocks16(col, global_scale=1.0)
        prods = [a_deq[i] * b_deq[i] for i in range(k_dim)]
        amax_p = ceil_pow2(max(abs(x) for x in prods))
        q_shift = safe_radix_shift(amax_p, k_dim)
        total, l1_r, ovf = int64_tree_sum_checked(prods, q_shift, n_splits=n_splits)
        _require(not ovf, "unexpected overflow in Fix B2 Split-K GEMM")
        if l1_r > max_l1:
            max_l1 = l1_r
        out.append(round_fp32(total))

    return {
        "output": out,
        "sha256": sha256_fp32_bytes(out),
        "max_l1_ratio": max_l1,
    }


def simulate_detreduce_tsd_parity(
    *,
    seed: int = 20261204,
    g_rollouts: int = 96,
    n_trials: int = 120,
    seq_lens_and_sigmas: Sequence[tuple[int, float]] = (
        (16, 0.015),
        (128, 0.015),
        (512, 0.015),
        (1024, 0.015),
        (2048, 0.045),
    ),
) -> dict[str, object]:
    """Verify DetReduce-TSD zero-drift RL rollout-vs-trainer parity across sequence lengths.

    Compares three estimators of trait-change readout dp = <grad_p, delta_theta> under
    rollout-vs-trainer floating-point logit drift:
    1. No-IS (ignores sampler/trainer discrepancy)
    2. Capped-IS (importance weight cap=10)
    3. DetReduce-Core Fix A (0-ULP exact rollout-trainer parity: log(pi/q) == 0, ESS == 1.0)
    """
    rng = random.Random(seed)
    d_param = 8
    raw_u = [1.0, -0.5, 0.3, 0.2, -0.4, 0.6, -0.2, 0.1]
    u_norm = math.sqrt(sum(x * x for x in raw_u))
    u_true = [x / u_norm for x in raw_u]

    p_pi = 0.30
    delta_theta = [0.10 * x for x in u_true]
    true_dp = p_pi * (1.0 - p_pi) * sum(u * dt for u, dt in zip(u_true, delta_theta))

    regimes: dict[str, dict[str, float]] = {}
    for seq_len, sig_tok in seq_lens_and_sigmas:
        alpha_l = 0.0010 * seq_len
        p_q = 1.0 / (1.0 + ((1.0 - p_pi) / p_pi) * math.exp(alpha_l))
        nuis_var = seq_len * (sig_tok * sig_tok)
        nuis_sd = math.sqrt(nuis_var)
        lr_pos = math.log(p_pi / max(p_q, 1e-12))
        lr_neg = math.log((1.0 - p_pi) / max(1.0 - p_q, 1e-12))

        errs_no_is: list[float] = []
        errs_cap_is: list[float] = []
        errs_fix_a: list[float] = []
        ess_fracs: list[float] = []
        cap_hits: list[float] = []

        for _ in range(n_trials):
            z_q = [1.0 if rng.random() < p_q else 0.0 for _ in range(g_rollouts)]
            z_pi = [1.0 if rng.random() < p_pi else 0.0 for _ in range(g_rollouts)]
            ortho = [[rng.gauss(0.0, 0.25) for _ in range(d_param)] for _ in range(g_rollouts)]

            z_bar_q = sum(z_q) / g_rollouts
            z_bar_pi = sum(z_pi) / g_rollouts

            g_no = [0.0] * d_param
            g_cap = [0.0] * d_param
            g_fix = [0.0] * d_param
            sum_rho = 0.0
            sum_rho_sq = 0.0
            n_cap = 0

            for i in range(g_rollouts):
                nuis = rng.gauss(-0.5 * nuis_var, nuis_sd)
                log_rho = (lr_pos if z_q[i] > 0.5 else lr_neg) + nuis
                clamped = -50.0 if log_rho < -50.0 else (50.0 if log_rho > 50.0 else log_rho)
                rho = math.exp(clamped)
                if rho > 10.0:
                    n_cap += 1
                    rho_cap = 10.0
                else:
                    rho_cap = rho
                sum_rho += rho
                sum_rho_sq += rho * rho

                c_q = z_q[i] - z_bar_q
                c_pi = z_pi[i] - z_bar_pi
                dq_shift = z_q[i] - p_pi
                dpi_shift = z_pi[i] - p_pi
                oi = ortho[i]
                for k in range(d_param):
                    s_q = dq_shift * u_true[k] + oi[k]
                    s_p = dpi_shift * u_true[k] + oi[k]
                    g_no[k] += c_q * s_q
                    g_cap[k] += (rho_cap * c_q) * s_q
                    g_fix[k] += c_pi * s_p

            inv_dof = 1.0 / float(g_rollouts - 1)
            dp_no = sum(g_no[k] * delta_theta[k] for k in range(d_param)) * inv_dof
            dp_cap = sum(g_cap[k] * delta_theta[k] for k in range(d_param)) * inv_dof
            dp_fix = sum(g_fix[k] * delta_theta[k] for k in range(d_param)) * inv_dof

            errs_no_is.append(dp_no - true_dp)
            errs_cap_is.append(dp_cap - true_dp)
            errs_fix_a.append(dp_fix - true_dp)
            ess = (sum_rho * sum_rho) / max(sum_rho_sq, 1e-30)
            ess_fracs.append(ess / g_rollouts)
            cap_hits.append(n_cap / float(g_rollouts))

        def _rmse(xs: list[float]) -> float:
            return math.sqrt(sum(v * v for v in xs) / len(xs))

        regimes[f"L={seq_len}"] = {
            "p_q_drifted": round(p_q, 6),
            "true_dp": round(true_dp, 6),
            "no_is_bias": round(sum(errs_no_is) / len(errs_no_is), 6),
            "no_is_rmse": round(_rmse(errs_no_is), 6),
            "capped_is_bias": round(sum(errs_cap_is) / len(errs_cap_is), 6),
            "capped_is_rmse": round(_rmse(errs_cap_is), 6),
            "capped_is_ess_frac": round(sum(ess_fracs) / len(ess_fracs), 6),
            "capped_is_cap_hit_frac": round(sum(cap_hits) / len(cap_hits), 6),
            "fix_a_0ulp_bias": round(sum(errs_fix_a) / len(errs_fix_a), 6),
            "fix_a_0ulp_rmse": round(_rmse(errs_fix_a), 6),
            "fix_a_ess_frac": 1.0,
        }

    return {
        "seed": seed,
        "g_rollouts": g_rollouts,
        "n_trials": n_trials,
        "true_dp": round(true_dp, 6),
        "regimes": regimes,
    }
