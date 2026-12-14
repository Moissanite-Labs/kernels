"""Q_safe int64 Log-Barycenter attention merge with 0-bpw k_bias gauge shift & RoPE guard.

Implements the exact algebraic invariants formalized in Foundation-0/math0
(packages/gauge-sterbenz-frobenius-lean/GaugeSterbenzFrobenius/KeyBiasGauge.lean):
1. Pure softmax cancels constant key bias b_k (c = exp(s * q^T b_k) > 0), whereas
   hybrid exp+linear attention DOES NOT cancel c unless log Z_exp is shifted by
   +s * (q^T b_k) before log-barycenter merge. Omitting the shift corrupts output by:
       o_true - o_shifted(gamma) =
           ((c - gamma) * Z_lin * Z_exp_tilde * (o_exp_tilde - o_lin))
           / ((Z_lin + c * Z_exp_tilde) * (Z_lin + gamma * Z_exp_tilde))
   (exact rational witness: 5376/8023 when c = 5/2, gamma = 1).
2. Associative positive-mass Q_safe int64 log-barycenter merge with dominant-branch
   anchor centering preserves 0-ULP split/order invariance and exact convex-hull /
   constant-value invariance under BF16 rounding.
3. Explicit Law-4 linear-RoPE obstruction guard: refuses to fold SO(2) RoPE into the
   positive-kernel linear branch (exact witness: -394/125 < 0 breaks positive mass).
"""

from __future__ import annotations

import math
from typing import Sequence

from .detreduce_tsd import (
    _require,
    _require_finite,
    _require_int,
    qsafe_int64_tree_sum,
    round_bf16_float,
    round_fp32,
    sha256_bf16_bytes,
    sha256_fp32_bytes,
)


class RoPELinearBranchObstructionError(ValueError):
    """Raised when SO(2) RoPE or signed/non-positive mass enters the positive linear branch.

    Linear-branch positive-kernel recurrence requires strictly nonnegative feature weights
    so log Z_lin is well-defined and the Maslov-softmax barycenter Hessian stays PSD.
    SO(2) RoPE produces signed negative inner products (exact witness: -394/125 < 0) that
    cannot be folded into a scalar k_bias log-mass shift or cured by positive decay.
    """


def guard_positive_linear_branch(
    *,
    linear_branch_uses_rope: bool = False,
    linear_mass: float | None = None,
    linear_log_mass: float | None = None,
    linear_dot_products: Sequence[float] | None = None,
) -> None:
    """Fail-closed Law-4 guard blocking RoPE or negative/signed mass in the linear branch."""
    if not isinstance(linear_branch_uses_rope, bool):
        raise TypeError("linear_branch_uses_rope must be bool")
    if linear_branch_uses_rope:
        raise RoPELinearBranchObstructionError(
            "Law-4 obstruction: SO(2) RoPE cannot be folded into a scalar k_bias log-mass "
            "shift for the positive-kernel linear branch (signed inner products can become "
            "negative, e.g. -394/125 < 0, breaking log Z_lin and barycenter positivity)."
        )
    if linear_mass is not None:
        lm = _require_finite(linear_mass, "linear_mass")
        if lm < 0.0:
            raise RoPELinearBranchObstructionError(
                f"Law-4 obstruction: linear branch mass must be >= 0, got {lm!r}"
            )
    if linear_log_mass is not None:
        if isinstance(linear_log_mass, bool) or not isinstance(linear_log_mass, (int, float)):
            raise TypeError("linear_log_mass must be a real number or -inf")
        ll = float(linear_log_mass)
        if math.isnan(ll) or ll == float("inf"):
            raise RoPELinearBranchObstructionError(
                f"Law-4 obstruction: linear_log_mass must be finite or -inf, got {ll!r}"
            )
    if linear_dot_products is not None:
        for idx, dp in enumerate(linear_dot_products):
            fdp = _require_finite(dp, f"linear_dot_products[{idx}]")
            if fdp < 0.0:
                raise RoPELinearBranchObstructionError(
                    f"Law-4 obstruction: negative linear-branch inner product {fdp!r} at "
                    f"index {idx} violates positive-kernel mass contract (cannot fold RoPE "
                    f"into scalar log-mass gauge shift)."
                )


def compute_kbias_log_mass_gauge_shift(
    query: Sequence[float],
    k_bias: Sequence[float],
    *,
    scale: float = 1.0,
    n_splits: int = 1,
) -> float:
    """Deterministic Q_safe int64 0-bpw log-mass gauge shift: scale * (query . k_bias)."""
    _require(len(query) > 0 and len(query) == len(k_bias), "query and k_bias shape mismatch")
    sc = _require_finite(scale, "scale")
    prods = [
        _require_finite(q, f"query[{i}]") * _require_finite(b, f"k_bias[{i}]")
        for i, (q, b) in enumerate(zip(query, k_bias))
    ]
    sp_eff = min(_require_int(n_splits, "n_splits"), len(prods))
    dot_val, _, _, ovf = qsafe_int64_tree_sum(prods, q_shift=None, n_splits=sp_eff)
    _require(not ovf, "unexpected Q_safe int64 overflow in k_bias gauge dot product")
    return sc * dot_val


def exact_hybrid_gauge_error_formula(
    z_lin: float,
    z_exp_tilde: float,
    o_lin: float,
    o_exp_tilde: float,
    c_bias: float,
    gamma: float,
) -> float:
    """Closed-form hybrid output corruption from wrong log-mass gauge factor gamma != c_bias."""
    zl = _require_finite(z_lin, "z_lin")
    ze = _require_finite(z_exp_tilde, "z_exp_tilde")
    ol = _require_finite(o_lin, "o_lin")
    oe = _require_finite(o_exp_tilde, "o_exp_tilde")
    cb = _require_finite(c_bias, "c_bias")
    gm = _require_finite(gamma, "gamma")
    _require(zl > 0.0 and ze > 0.0 and cb > 0.0 and gm > 0.0, "masses and gauge factors must be > 0")
    return ((cb - gm) * zl * ze * (oe - ol)) / ((zl + cb * ze) * (zl + gm * ze))


def qsafe_log_barycenter_merge_branches(
    branches: Sequence[tuple[Sequence[float], float]],
    *,
    n_splits: int = 1,
    dtype: str = "fp32",
) -> dict[str, object]:
    """Associative Q_safe int64 log-barycenter merge over (output_vec, log_mass) branches.

    Uses associative max-shifting, Q_safe int64 fixed-point balanced-tree mass reduction,
    and dominant-branch anchor centering o_dom + (sum w_b (o_b - o_dom)) / Z_shifted so:
    - Result is 0-ULP invariant to branch ordering and split-tree scheduling.
    - Identical-value branches preserve exact constant output even under BF16 storage.
    - Empty branches (log_mass == -inf) act as exact monoid identities.
    """
    _require(dtype in ("fp32", "bf16"), f"unsupported dtype {dtype!r}")
    _require(len(branches) > 0, "branches must be non-empty")
    sp = _require_int(n_splits, "n_splits")
    _require(sp >= 1, "n_splits must be >= 1")

    d_val = len(branches[0][0])
    _require(d_val > 0, "branch output dimension must be positive")

    active: list[tuple[list[float], float]] = []
    for idx, (vec, log_m) in enumerate(branches):
        _require(len(vec) == d_val, f"branch[{idx}] output dim mismatch")
        if isinstance(log_m, bool) or not isinstance(log_m, (int, float)):
            raise TypeError(f"branch[{idx}] log_mass must be real or -inf")
        lm = float(log_m)
        if math.isnan(lm) or lm == float("inf"):
            raise ValueError(f"branch[{idx}] log_mass must be finite or -inf, got {lm!r}")
        if lm == float("-inf"):
            continue
        cast_vec = [
            round_bf16_float(_require_finite(x, f"branch[{idx}][{c}]"))
            if dtype == "bf16"
            else round_fp32(_require_finite(x, f"branch[{idx}][{c}]"))
            for c, x in enumerate(vec)
        ]
        active.append((cast_vec, lm))

    if not active:
        zeros = [0.0] * d_val
        digest = sha256_fp32_bytes(zeros) if dtype == "fp32" else sha256_bf16_bytes(zeros)
        return {
            "output": zeros,
            "log_mass": float("-inf"),
            "max_l1_ratio": 0.0,
            "sha256": digest,
            "active_branches": 0,
            "dtype": dtype,
        }

    # Associative maximum log-mass
    m_log = max(lm for _, lm in active)
    weights = [math.exp(lm - m_log) for _, lm in active]
    sp_eff = min(sp, len(weights))
    z_shifted, q_mass, l1_mass, ovf_m = qsafe_int64_tree_sum(
        weights, q_shift=None, n_splits=sp_eff
    )
    _require(not ovf_m and z_shifted > 0.0, "invalid shifted log-barycenter mass")
    merged_log_mass = m_log + math.log(z_shifted)

    # Order-invariant anchor per coordinate: median/min of ties among max-log-mass branches
    # so even exact weight ties select the identical anchor across all branch permutations!
    max_weight_indices = [i for i, (_, lm) in enumerate(active) if lm == m_log]
    out_vec: list[float] = []
    max_l1 = l1_mass
    for c in range(d_val):
        anchor_c = min(active[i][0][c] for i in max_weight_indices)
        deltas_c = [weights[i] * (active[i][0][c] - anchor_c) for i in range(len(active))]
        if all(d == 0.0 for d in deltas_c):
            val_c = anchor_c
        else:
            num_c, _, l1_c, ovf_c = qsafe_int64_tree_sum(
                deltas_c, q_shift=None, n_splits=sp_eff
            )
            _require(not ovf_c, f"unexpected Q_safe int64 overflow in channel {c}")
            if l1_c > max_l1:
                max_l1 = l1_c
            val_c = anchor_c + num_c / z_shifted
        out_vec.append(round_bf16_float(val_c) if dtype == "bf16" else round_fp32(val_c))

    digest = sha256_fp32_bytes(out_vec) if dtype == "fp32" else sha256_bf16_bytes(out_vec)
    return {
        "output": out_vec,
        "log_mass": merged_log_mass,
        "q_mass": q_mass,
        "max_l1_ratio": max_l1,
        "sha256": digest,
        "active_branches": len(active),
        "dtype": dtype,
    }


def qsafe_hybrid_ark_kbias_attention(
    query: Sequence[float],
    centered_keys: Sequence[Sequence[float]],
    exp_values: Sequence[Sequence[float]],
    k_bias: Sequence[float],
    linear_output: Sequence[float],
    linear_log_mass: float,
    *,
    exp_log_decays: Sequence[float] | None = None,
    scale: float | None = None,
    n_splits: int = 1,
    apply_kbias_gauge: bool = True,
    linear_branch_uses_rope: bool = False,
    linear_dot_products: Sequence[float] | None = None,
    dtype: str = "fp32",
) -> dict[str, object]:
    """Hybrid exp+linear Ark attention with 0-bpw k_bias log-mass gauge shift & Q_safe merge.

    Computes the exponential branch on centered keys k_tilde_j = k_j - b_k using Q_safe int64
    tree reductions, shifts log Z_exp += scale * (query . k_bias) when apply_kbias_gauge=True,
    enforces the Law-4 linear-RoPE obstruction guard, and merges with the positive linear branch
    via Q_safe int64 log-barycenter merge.
    """
    guard_positive_linear_branch(
        linear_branch_uses_rope=linear_branch_uses_rope,
        linear_log_mass=linear_log_mass,
        linear_dot_products=linear_dot_products,
    )
    _require(dtype in ("fp32", "bf16"), f"unsupported dtype {dtype!r}")
    d_head = len(query)
    _require(d_head > 0 and len(k_bias) == d_head, "query and k_bias must match positive d_head")
    n_kv = len(centered_keys)
    _require(len(exp_values) == n_kv, "centered_keys and exp_values length mismatch")
    d_val = len(linear_output)
    _require(d_val > 0, "linear_output must be non-empty")
    eff_scale = (1.0 / math.sqrt(float(d_head))) if scale is None else _require_finite(scale, "scale")

    if exp_log_decays is not None:
        _require(len(exp_log_decays) == n_kv, "exp_log_decays length mismatch")
        decays = [_require_finite(g, f"exp_log_decays[{j}]") for j, g in enumerate(exp_log_decays)]
        _require(all(g <= 0.0 for g in decays), "forgetting log-decays must be <= 0")
    else:
        decays = [0.0] * n_kv

    gauge_shift = compute_kbias_log_mass_gauge_shift(
        query, k_bias, scale=eff_scale, n_splits=n_splits
    )

    if n_kv == 0:
        exp_out = [0.0] * d_val
        exp_log_tilde = float("-inf")
        exp_log_final = float("-inf")
    else:
        logits: list[float] = []
        for j in range(n_kv):
            _require(len(centered_keys[j]) == d_head, f"centered_keys[{j}] dim mismatch")
            _require(len(exp_values[j]) == d_val, f"exp_values[{j}] dim mismatch")
            prods = [
                _require_finite(query[i], "q") * _require_finite(centered_keys[j][i], "k_tilde")
                for i in range(d_head)
            ]
            sp_k = min(n_splits, d_head)
            dot_j, _, _, ovf_k = qsafe_int64_tree_sum(prods, q_shift=None, n_splits=sp_k)
            _require(not ovf_k, "unexpected overflow in centered QK dot")
            logits.append(eff_scale * dot_j + decays[j])

        m_exp = max(logits)
        w_exp = [math.exp(s - m_exp) for s in logits]
        sp_kv = min(n_splits, n_kv)
        z_exp_shifted, _, _, ovf_z = qsafe_int64_tree_sum(w_exp, q_shift=None, n_splits=sp_kv)
        _require(not ovf_z and z_exp_shifted > 0.0, "invalid exp branch denominator")
        exp_log_tilde = m_exp + math.log(z_exp_shifted)

        # Anchor-centered exponential readout (0-ULP order-invariant)
        max_j_indices = [j for j, s in enumerate(logits) if s == m_exp]
        exp_out = []
        for c in range(d_val):
            v_col = [
                round_bf16_float(_require_finite(exp_values[j][c], "v"))
                if dtype == "bf16"
                else round_fp32(_require_finite(exp_values[j][c], "v"))
                for j in range(n_kv)
            ]
            anchor_c = min(v_col[j] for j in max_j_indices)
            deltas = [w_exp[j] * (v_col[j] - anchor_c) for j in range(n_kv)]
            if all(d == 0.0 for d in deltas):
                val_c = anchor_c
            else:
                num_c, _, _, ovf_v = qsafe_int64_tree_sum(deltas, q_shift=None, n_splits=sp_kv)
                _require(not ovf_v, f"unexpected overflow in exp value channel {c}")
                val_c = anchor_c + num_c / z_exp_shifted
            exp_out.append(round_bf16_float(val_c) if dtype == "bf16" else round_fp32(val_c))

        exp_log_final = exp_log_tilde + gauge_shift if apply_kbias_gauge else exp_log_tilde

    merged = qsafe_log_barycenter_merge_branches(
        [(linear_output, linear_log_mass), (exp_out, exp_log_final)],
        n_splits=min(n_splits, 2),
        dtype=dtype,
    )
    return {
        "output": merged["output"],
        "merged_log_mass": merged["log_mass"],
        "exp_output": exp_out,
        "exp_log_mass_tilde": exp_log_tilde,
        "exp_log_mass_used": exp_log_final,
        "kbias_gauge_shift": gauge_shift,
        "apply_kbias_gauge": apply_kbias_gauge,
        "max_l1_ratio": merged["max_l1_ratio"],
        "sha256": merged["sha256"],
        "dtype": dtype,
    }
