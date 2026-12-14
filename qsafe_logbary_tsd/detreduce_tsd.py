"""DetReduce-TSD: zero-ULP segmented/tree int64 reductions for r_t == 1 MOPD/GRPO parity.

Pure Python standard-library reference implementation (zero external dependencies, zero bare
asserts, fail-closed validation):
- Adaptive Q_safe signed int64 radix selection guaranteeing zero wraparound across any
  summation tree, block split, or element permutation.
- Segmented ragged reduction with independent per-segment associative power-of-2 scaling
  (zero batch-composition leakage across sibling sequences).
- Order-invariant logsumexp and sequence log-probability reduction maintaining exact
  r_t = pi_train / pi_inf == 1.0 (0% MOPD/GRPO IS clipping, ESS = 1.0000).
- Exact IEEE-754 bfloat16 round-to-nearest-even model, Sterbenz subtraction verification,
  and anchor-centered convex accumulation.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Sequence

INT64_MAX: int = (1 << 63) - 1
INT64_SAFE_CAP: int = 1 << 62
_MAX_SAFE_TERMS: int = 1 << 50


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


def _require_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    return val


def round_fp32(val: float) -> float:
    """Exact IEEE-754 binary32 rounding with fail-closed overflow guard."""
    fv = _require_finite(val, "val")
    try:
        packed = struct.pack("<f", fv)
    except OverflowError as exc:
        raise ValueError(f"FP32 overflow for {fv!r}") from exc
    out = struct.unpack("<f", packed)[0]
    _require(math.isfinite(out), f"FP32 overflow for {fv!r}")
    if out == 0.0:
        return 0.0
    return out


def round_bf16_bits(val: float) -> int:
    """Exact IEEE-754 bfloat16 (1-8-7) round-to-nearest-even returning uint16 bit pattern.

    Rounds directly from binary64 (without double-rounding through binary32) so half-ULP
    ties like 1 + 1/256 or 129/128 + 1/256 obey exact IEEE-754 RNE on the 8-bit significand.
    """
    fv = _require_finite(val, "val")
    if fv == 0.0:
        return 0
    bits64 = struct.unpack("<Q", struct.pack("<d", fv))[0]
    sign = (bits64 >> 63) & 1
    exp64 = (bits64 >> 52) & 0x7FF
    frac64 = bits64 & ((1 << 52) - 1)

    # Full 53-bit significand m64 in [2^52, 2^53) with value m64 * 2^(exp_unbiased - 52)
    if exp64 == 0:
        # Subnormal binary64 is far below smallest bf16 subnormal (2^-133)
        return 0
    exp_unbiased = exp64 - 1023
    sig53 = (1 << 52) | frac64

    # Normal bf16 range: unbiased exponent in [-126, 127], 8-bit significand (1 implicit + 7 frac)
    if exp_unbiased >= -126:
        # Shift right by 45 bits (52 - 7 = 45) with exact round-to-nearest-even
        shift = 45
        q = sig53 >> shift
        rem = sig53 & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        if q == 256:
            q = 128
            exp_unbiased += 1
        _require(exp_unbiased <= 127, f"BF16 overflow for {fv!r}")
        exp_bf16 = exp_unbiased + 127
        mant_bf16 = q & 0x7F
        return (sign << 15) | (exp_bf16 << 7) | mant_bf16

    # Subnormal bf16 range: value = mant * 2^-133, mant in [0..127]
    # sig53 * 2^(exp_unbiased - 52) = (sig53 / 2^(shift)) * 2^-133
    # => shift = 52 - exp_unbiased - 133 = -81 - exp_unbiased
    shift = -81 - exp_unbiased
    if shift > 54:
        return 0
    q = sig53 >> shift
    rem = sig53 & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (q & 1) == 1):
        q += 1
    if q == 0:
        return 0
    if q >= 128:
        # Rounded up into smallest normal bf16 (exp_bf16 = 1, mant = 0)
        return (sign << 15) | (1 << 7)
    return (sign << 15) | (q & 0x7F)


def bf16_to_fp32(bits16: int) -> float:
    """Exact widening conversion from uint16 bfloat16 bits to IEEE-754 binary32 float."""
    b = _require_int(bits16, "bits16")
    _require(0 <= b <= 0xFFFF, f"bits16 out of uint16 range: {b}")
    bits32 = (b & 0xFFFF) << 16
    out = struct.unpack("<f", struct.pack("<I", bits32))[0]
    _require(math.isfinite(out), f"non-finite bf16 bits: 0x{b:04x}")
    if out == 0.0:
        return 0.0
    return out


def round_bf16_float(val: float) -> float:
    """Round finite real value to exact IEEE-754 bfloat16 and widen to Python float."""
    return bf16_to_fp32(round_bf16_bits(val))


def _cast_dtype(val: float, dtype: str) -> float:
    if dtype == "fp32":
        return round_fp32(val)
    if dtype == "bf16":
        return round_bf16_float(val)
    raise ValueError(f"unsupported dtype {dtype!r}; expected 'fp32' or 'bf16'")


def ceil_pow2(val: float) -> float:
    """Smallest power of two >= max(val, 2^-100); strictly order-invariant."""
    fv = _require_finite(val, "val")
    floor_v = math.ldexp(1.0, -100)
    v = fv if fv > floor_v else floor_v
    mant, exp = math.frexp(v)
    if mant == 0.5:
        return math.ldexp(1.0, exp - 1)
    return math.ldexp(1.0, exp)


def sha256_fp32_bytes(values: Sequence[float]) -> str:
    """Bit-level SHA-256 digest of a sequence rounded to little-endian IEEE-754 binary32."""
    buf = bytearray(4 * len(values))
    for i, v in enumerate(values):
        fv32 = round_fp32(_require_finite(v, f"values[{i}]"))
        struct.pack_into("<f", buf, 4 * i, fv32)
    return hashlib.sha256(buf).hexdigest()


def sha256_bf16_bytes(values: Sequence[float]) -> str:
    """Bit-level SHA-256 digest of a sequence rounded to little-endian bfloat16 uint16 words."""
    buf = bytearray(2 * len(values))
    for i, v in enumerate(values):
        b16 = round_bf16_bits(_require_finite(v, f"values[{i}]"))
        struct.pack_into("<H", buf, 2 * i, b16)
    return hashlib.sha256(buf).hexdigest()


def _fp32_ordered_int(val: float) -> int:
    fv = round_fp32(val)
    signed_bits = struct.unpack("<i", struct.pack("<f", fv))[0]
    if signed_bits < 0:
        return -0x80000000 - signed_bits
    return signed_bits


def _bf16_ordered_int(val: float) -> int:
    b16 = round_bf16_bits(val)
    if (b16 & 0x8000) != 0:
        return -(b16 & 0x7FFF)
    return b16 & 0x7FFF


def max_ulp_diff_fp32(a: Sequence[float], b: Sequence[float]) -> int:
    """Maximum IEEE-754 binary32 ULP distance between two finite sequences."""
    _require(len(a) == len(b), f"ULP diff length mismatch: {len(a)} != {len(b)}")
    max_d = 0
    for xa, xb in zip(a, b):
        d = abs(_fp32_ordered_int(xa) - _fp32_ordered_int(xb))
        if d > max_d:
            max_d = d
    return max_d


def max_ulp_diff_bf16(a: Sequence[float], b: Sequence[float]) -> int:
    """Maximum IEEE-754 bfloat16 ULP distance between two finite sequences."""
    _require(len(a) == len(b), f"ULP diff length mismatch: {len(a)} != {len(b)}")
    max_d = 0
    for xa, xb in zip(a, b):
        d = abs(_bf16_ordered_int(xa) - _bf16_ordered_int(xb))
        if d > max_d:
            max_d = d
    return max_d


def safe_radix_shift(max_term_abs: float, n_terms: int) -> int:
    """Largest integer radix Q in [-60, 52] ensuring n_terms * max_term_abs * 2^Q <= 2^62.

    For any n_terms < 2^50, sum(|round(x_i * 2^Q)|) <= 2^62 + 0.5 * n_terms < 2^63 - 1,
    guaranteeing zero signed int64 overflow under arbitrary summation trees or splits.
    """
    n = _require_int(n_terms, "n_terms")
    _require(1 <= n <= _MAX_SAFE_TERMS, f"n_terms must be in [1, {_MAX_SAFE_TERMS}], got {n}")
    m_abs = _require_finite(max_term_abs, "max_term_abs")
    _require(m_abs >= 0.0, f"max_term_abs must be >= 0, got {m_abs!r}")
    if m_abs == 0.0:
        return 30
    bits_n = (n - 1).bit_length() if n > 1 else 0
    _, e_max = math.frexp(m_abs)
    q_safe = 62 - bits_n - e_max
    return max(-60, min(52, q_safe))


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


def qsafe_int64_tree_sum(
    terms: Sequence[float],
    *,
    q_shift: int | None = None,
    n_splits: int = 1,
) -> tuple[float, int, float, bool]:
    """Deterministic Q_safe int64 fixed-point split + balanced-tree sum.

    Returns (sum_fp64, q_used, l1_ratio_to_2p63, overflow_detected).
    When q_shift is None, computes adaptive Q_safe from associative ceil_pow2(amax).
    If a caller forces an unsafe q_shift that overflows signed int64, reports
    overflow_detected=True and honestly simulates two's-complement wraparound.
    """
    sp = _require_int(n_splits, "n_splits")
    _require(sp >= 1, f"n_splits must be >= 1, got {sp}")
    n = len(terms)
    _require(n > 0, "terms must be non-empty")
    _require(sp <= n, f"n_splits={sp} cannot exceed len(terms)={n}")

    finite_terms = [_require_finite(t, f"terms[{i}]") for i, t in enumerate(terms)]
    if q_shift is None:
        amax = max(abs(x) for x in finite_terms)
        q_used = safe_radix_shift(ceil_pow2(amax) if amax > 0.0 else 0.0, n)
    else:
        q_used = _require_int(q_shift, "q_shift")
        _require(-60 <= q_used <= 52, f"q_shift out of bounds [-60, 52]: {q_used}")

    scale = math.ldexp(1.0, q_used)
    inv_scale = math.ldexp(1.0, -q_used)

    scaled_ints: list[int] = []
    l1_sum = 0
    max_abs = 0
    for i, ft in enumerate(finite_terms):
        sv = ft * scale
        _require(math.isfinite(sv), f"scaled term overflow at index {i}")
        iv = int(round(sv))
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
        return float(acc) * inv_scale, q_used, l1_ratio, True

    # Partition into sp contiguous splits (supporting ragged splits cleanly),
    # reduce each split via a balanced tree, then reduce split partials via a balanced tree.
    base = n // sp
    rem = n % sp
    partials: list[int] = []
    offset = 0
    for s in range(sp):
        width = base + (1 if s < rem else 0)
        partials.append(_reduce_balanced_tree(scaled_ints[offset : offset + width]))
        offset += width
    total_i64 = _reduce_balanced_tree(partials)
    return float(total_i64) * inv_scale, q_used, l1_ratio, False


def qsafe_segmented_reduce(
    values: Sequence[float],
    segment_sizes: Sequence[int],
    *,
    n_splits: int = 1,
    dtype: str = "fp32",
) -> dict[str, object]:
    """Deterministic zero-ULP segmented reduction with per-segment associative Q_safe scaling.

    Each segment selects its own Q_safe independently from ceil_pow2(amax(segment)),
    guaranteeing exact bit-for-bit invariance across segment permutations (batch composition),
    within-segment element permutations, and block-split schedules.
    """
    _require(dtype in ("fp32", "bf16"), f"unsupported dtype {dtype!r}")
    _require(len(segment_sizes) > 0, "segment_sizes must be non-empty")
    sizes = [_require_int(sz, f"segment_sizes[{i}]") for i, sz in enumerate(segment_sizes)]
    _require(all(sz > 0 for sz in sizes), "all segment sizes must be positive")
    _require(sum(sizes) == len(values), "sum(segment_sizes) must equal len(values)")

    outputs: list[float] = []
    q_shifts: list[int] = []
    max_l1 = 0.0
    offset = 0
    for sz in sizes:
        seg = [_cast_dtype(_require_finite(v, "value"), dtype) for v in values[offset : offset + sz]]
        offset += sz
        sp_eff = min(n_splits, sz)
        seg_sum, q_used, l1_r, ovf = qsafe_int64_tree_sum(seg, q_shift=None, n_splits=sp_eff)
        _require(not ovf, "unexpected Q_safe int64 overflow in segmented reduction")
        outputs.append(_cast_dtype(seg_sum, dtype))
        q_shifts.append(q_used)
        if l1_r > max_l1:
            max_l1 = l1_r

    digest = sha256_fp32_bytes(outputs) if dtype == "fp32" else sha256_bf16_bytes(outputs)
    return {
        "outputs": outputs,
        "q_shifts": q_shifts,
        "max_l1_ratio": max_l1,
        "sha256": digest,
        "dtype": dtype,
    }


def detreduce_logsumexp(
    logits: Sequence[float],
    *,
    n_splits: int = 1,
    dtype: str = "fp32",
) -> float:
    """Order- and split-invariant logsumexp via associative max + Q_safe int64 exp sum."""
    _require(dtype in ("fp32", "bf16"), f"unsupported dtype {dtype!r}")
    _require(len(logits) > 0, "logits must be non-empty")
    casted = [_cast_dtype(_require_finite(z, f"logits[{i}]"), dtype) for i, z in enumerate(logits)]
    m = max(casted)
    weights = [round_fp32(math.exp(z - m)) for z in casted]
    sp_eff = min(n_splits, len(weights))
    z_sum, _, _, ovf = qsafe_int64_tree_sum(weights, q_shift=None, n_splits=sp_eff)
    _require(not ovf and z_sum > 0.0, "invalid logsumexp denominator")
    return round_fp32(m + math.log(z_sum))


def detreduce_logprob_step(
    logits: Sequence[float],
    target_id: int,
    *,
    n_splits: int = 1,
    dtype: str = "fp32",
) -> float:
    """Deterministic per-token log-probability log pi(y_t | s_t) = z_{y_t} - lse(z)."""
    tid = _require_int(target_id, "target_id")
    _require(0 <= tid < len(logits), f"target_id={tid} out of vocab range [0, {len(logits)})")
    z_t = _cast_dtype(_require_finite(logits[tid], "logits[target_id]"), dtype)
    lse = detreduce_logsumexp(logits, n_splits=n_splits, dtype=dtype)
    return round_fp32(z_t - lse)


def detreduce_sequence_logprobs(
    logits_seq: Sequence[Sequence[float]],
    token_ids: Sequence[int],
    *,
    vocab_splits: int = 1,
    seq_splits: int = 1,
    dtype: str = "fp32",
) -> dict[str, object]:
    """Deterministic per-token and sequence-total log-probabilities for MOPD/GRPO parity."""
    _require(len(logits_seq) > 0, "logits_seq must be non-empty")
    _require(len(logits_seq) == len(token_ids), "logits_seq and token_ids length mismatch")
    token_lps: list[float] = []
    for step_logits, tid in zip(logits_seq, token_ids):
        token_lps.append(
            detreduce_logprob_step(step_logits, tid, n_splits=vocab_splits, dtype=dtype)
        )
    sp_eff = min(seq_splits, len(token_lps))
    total_lp, q_seq, l1_seq, ovf = qsafe_int64_tree_sum(token_lps, q_shift=None, n_splits=sp_eff)
    _require(not ovf, "unexpected Q_safe int64 overflow in sequence log-prob reduction")
    return {
        "token_logprobs": token_lps,
        "total_logprob": round_fp32(total_lp),
        "q_seq": q_seq,
        "l1_ratio": l1_seq,
        "sha256": sha256_fp32_bytes(token_lps),
    }


def _naive_fp_logsumexp(logits: Sequence[float], *, dtype: str) -> float:
    """Non-deterministic baseline sequential FP32/BF16 logsumexp (negative control)."""
    casted = [_cast_dtype(_require_finite(z, "logit"), dtype) for z in logits]
    m = max(casted)
    acc = 0.0
    for z in casted:
        w = _cast_dtype(math.exp(z - m), dtype)
        acc = _cast_dtype(acc + w, dtype)
    _require(acc > 0.0, "naive logsumexp underflowed")
    return _cast_dtype(m + math.log(acc), dtype)


def evaluate_mopd_grpo_tsd_regime(
    logits_seq: Sequence[Sequence[float]],
    token_ids: Sequence[int],
    *,
    trainer_vocab_perm: Sequence[int],
    trainer_vocab_splits: int = 4,
    trainer_seq_splits: int = 4,
    clip_lo: float = 0.5,
    clip_hi: float = 2.0,
    dtype: str = "fp32",
) -> dict[str, object]:
    """Compare rollout vs trainer log-prob schedules under DetReduce-TSD vs naive reduction.

    Rollout runs decode-style (natural vocab order, splits=1); trainer runs packed/tiled
    (permuted vocab order, splits>1). Under DetReduce-TSD, every token has exact
    delta_logp == 0.0, r_t == 1.0, 0% MOPD IS clipping, and ESS == 1.0000.
    """
    _require(len(logits_seq) > 0, "logits_seq must be non-empty")
    _require(0.0 < clip_lo < 1.0 < clip_hi, "clip bounds must satisfy 0 < clip_lo < 1 < clip_hi")
    vocab_size = len(logits_seq[0])
    perm = list(trainer_vocab_perm)
    _require(
        len(perm) == vocab_size and sorted(perm) == list(range(vocab_size)),
        "trainer_vocab_perm must be a permutation of range(vocab_size)",
    )
    inv_perm = [0] * vocab_size
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i

    perm_logits_seq = [[row[old_i] for old_i in perm] for row in logits_seq]
    perm_token_ids = [inv_perm[tid] for tid in token_ids]

    # DetReduce-TSD: rollout vs trainer
    inf_det = detreduce_sequence_logprobs(
        logits_seq, token_ids, vocab_splits=1, seq_splits=1, dtype=dtype
    )
    trn_det = detreduce_sequence_logprobs(
        perm_logits_seq,
        perm_token_ids,
        vocab_splits=trainer_vocab_splits,
        seq_splits=trainer_seq_splits,
        dtype=dtype,
    )
    inf_lps_det: list[float] = inf_det["token_logprobs"]  # type: ignore[assignment]
    trn_lps_det: list[float] = trn_det["token_logprobs"]  # type: ignore[assignment]
    det_ulp = max_ulp_diff_fp32(inf_lps_det, trn_lps_det)
    det_ratios = [math.exp(lt - li) for lt, li in zip(trn_lps_det, inf_lps_det)]
    det_clipped = sum(1 for r in det_ratios if r < clip_lo or r > clip_hi)
    det_sum_r = sum(det_ratios)
    det_sum_r2 = sum(r * r for r in det_ratios)
    det_ess_frac = (det_sum_r * det_sum_r) / (len(det_ratios) * det_sum_r2)

    # Naive sequential FP baseline: rollout vs permuted trainer
    inf_lps_naive: list[float] = []
    trn_lps_naive: list[float] = []
    for row, tid, prow, ptid in zip(logits_seq, token_ids, perm_logits_seq, perm_token_ids):
        z_i = _cast_dtype(row[tid], dtype)
        z_t = _cast_dtype(prow[ptid], dtype)
        inf_lps_naive.append(_cast_dtype(z_i - _naive_fp_logsumexp(row, dtype=dtype), dtype))
        trn_lps_naive.append(_cast_dtype(z_t - _naive_fp_logsumexp(prow, dtype=dtype), dtype))
    naive_ulp = (
        max_ulp_diff_fp32(inf_lps_naive, trn_lps_naive)
        if dtype == "fp32"
        else max_ulp_diff_bf16(inf_lps_naive, trn_lps_naive)
    )
    naive_max_abs_logratio = max(abs(lt - li) for lt, li in zip(trn_lps_naive, inf_lps_naive))
    naive_seq_ratio = math.exp(sum(trn_lps_naive) - sum(inf_lps_naive))
    naive_token_ratios = [math.exp(lt - li) for lt, li in zip(trn_lps_naive, inf_lps_naive)]
    naive_clipped = sum(1 for r in naive_token_ratios if r < clip_lo or r > clip_hi)

    return {
        "dtype": dtype,
        "n_tokens": len(token_ids),
        "detreduce_max_ulp_diff": det_ulp,
        "detreduce_total_lp_exact_match": inf_det["total_logprob"] == trn_det["total_logprob"],
        "detreduce_sha256_match": inf_det["sha256"] == trn_det["sha256"],
        "detreduce_max_ratio_err": max(abs(r - 1.0) for r in det_ratios),
        "detreduce_is_clipped_count": det_clipped,
        "detreduce_ess_frac": det_ess_frac,
        "naive_max_ulp_diff": naive_ulp,
        "naive_max_abs_logratio": naive_max_abs_logratio,
        "naive_seq_ratio": naive_seq_ratio,
        "naive_is_clipped_count": naive_clipped,
    }


def bf16_sterbenz_sub(x: float, y: float) -> tuple[float, bool]:
    """Subtract two bfloat16 numbers and report whether they lie in the Sterbenz exact range."""
    xb = round_bf16_float(x)
    yb = round_bf16_float(y)
    in_sterbenz = (xb > 0.0 and yb > 0.0 and (yb * 0.5 <= xb <= yb * 2.0)) or (
        xb < 0.0 and yb < 0.0 and (yb * 2.0 <= xb <= yb * 0.5)
    )
    diff_exact = xb - yb
    diff_bf16 = round_bf16_float(diff_exact)
    if in_sterbenz:
        _require(
            diff_bf16 == diff_exact,
            f"Sterbenz invariant violated for bf16 pair ({xb}, {yb})",
        )
    return diff_bf16, in_sterbenz


def bf16_anchor_weighted_sum(
    values: Sequence[float],
    weights: Sequence[float],
    *,
    anchor_index: int = 0,
    renormalize: bool = False,
) -> tuple[float, float]:
    """Compare raw BF16 weighted sum vs anchor-centered v_0 + sum w_i (v_i - v_0).

    Returns (anchored_output_fp32, raw_bf16_output_fp32). When all v_i == v_0,
    v_i - v_0 == 0 identically so anchored_output == v_0 even when sum(bf16(w_i)) != 1.
    """
    _require(len(values) > 0 and len(values) == len(weights), "values and weights mismatch")
    a_idx = _require_int(anchor_index, "anchor_index")
    _require(0 <= a_idx < len(values), "anchor_index out of range")

    v_bf16 = [round_bf16_float(v) for v in values]
    w_bf16 = [round_bf16_float(w) for w in weights]
    v0 = v_bf16[a_idx]

    raw_terms = [w * v for w, v in zip(w_bf16, v_bf16)]
    raw_sum, _, _, ovf_raw = qsafe_int64_tree_sum(raw_terms, q_shift=None, n_splits=1)
    _require(not ovf_raw, "unexpected overflow in raw bf16 weighted sum")

    delta_terms = [w * (v - v0) for w, v in zip(w_bf16, v_bf16)]
    delta_sum, _, _, ovf_d = qsafe_int64_tree_sum(delta_terms, q_shift=None, n_splits=1)
    _require(not ovf_d, "unexpected overflow in anchored bf16 weighted sum")

    if renormalize:
        w_sum, _, _, ovf_w = qsafe_int64_tree_sum(w_bf16, q_shift=None, n_splits=1)
        _require(not ovf_w and w_sum > 0.0, "invalid weight sum for renormalization")
        anchored = round_fp32(v0 + delta_sum / w_sum)
    else:
        anchored = round_fp32(v0 + delta_sum)
    return anchored, round_fp32(raw_sum)
