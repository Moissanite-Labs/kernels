# `DetReduce-TSD` & `Q_safe` `int64` Log-Barycenter `k_bias` Merge

Deterministic reductions and gauge-corrected hybrid attention primitives grounded in machine-checked invariants from `Foundation-0/math0` (`packages/gauge-sterbenz-frobenius-lean/`).

## Why these two primitives sit together

Two quiet numerical failures compound in modern hybrid attention and on-policy RL loops.

First, floating-point summation order varies between decode rollouts (batch size 1, single split) and packed training passes (ragged batches, multi-split reductions). That mismatch injects rollout-versus-trainer log-probability drift, forces truncated importance-sampling clipping (such as `[0.5, 2.0]` in MOPD/GRPO), and collapses effective sample size over long sequences. **`DetReduce-TSD`** fixes this at the reduction layer: each segment selects an associative power-of-two ceiling `ceil_pow2(amax)` and an exact signed `int64` radix shift `Q_safe = clamp(62 - ceil_log2(N) - e_max, -60, 52)` guaranteeing `sum |round(x_i * 2^Q)| <= 2^62 + 0.5*N < 2^63 - 1`, so segmented and tree reductions are `0`-ULP invariant across batch composition, element permutations, and split schedules — yielding exact `r_t = pi_train / pi_inf == 1.0`, `0%` IS clipping, and `ESS = 1.0000`.

Second, constant key-bias separation `k_j = k_tilde_j + b_k` cancels identically inside pure softmax (`c = exp(s * q^T b_k)` divides out), yet **does not cancel** when an exponential softmax branch is merged with a positive-kernel linear recurrent branch (as in hybrid Ark-style attention). Omitting the scalar `0-bpw` log-mass gauge shift `log Z_exp += s * (q^T b_k)` corrupts the merged output by:

```text
o_true - o_shifted(gamma) =
    ((c - gamma) * Z_lin * Z_exp_tilde * (o_exp_tilde - o_lin))
    / ((Z_lin + c * Z_exp_tilde) * (Z_lin + gamma * Z_exp_tilde))
```

On the rational witness `c = 5/2, gamma = 1`, that omission injects an exact `5376/8023` error. **`qsafe_log_barycenter_merge_branches`** and **`qsafe_hybrid_ark_kbias_attention`** apply the exact `Q_safe` `int64` `0-bpw` gauge shift before performing an associative, dominant-anchored log-barycenter merge (preserving `bfloat16` Sterbenz exactness and eliminating the `1/512` weight-sum constant defect).

## Explicit linear-branch obstruction boundary

The scalar `k_bias` gauge shift applies strictly to the exponential softmax branch. Rotating features with `SO(2)` RoPE inside a positive-kernel linear branch can produce negative inner products (exact Pythagorean witness: `R = (1/5)[[3, -4], [4, 3]]`, `R^3(4, 1) . (1, 2) = -394/125 < 0`), breaking `log Z_lin` and Maslov-softmax barycenter positivity. Both the pure-Python and PyTorch/Triton entry points enforce `guard_positive_linear_branch(...)`, raising `RoPELinearBranchObstructionError` whenever `linear_branch_uses_rope=True` or any linear-branch inner product/mass is negative.

## Files

- `detreduce_tsd.py`: Pure-stdlib `DetReduce-TSD` (`Q_safe` `int64` segmented/tree reductions, `r_t == 1` log-prob evaluation, exact `bfloat16` RNE, Sterbenz & anchor compensation).
- `log_barycenter_kbias.py`: Pure-stdlib `Q_safe` `int64` Log-Barycenter `merge`, `0-bpw` `k_bias` gauge shift, and `RoPELinearBranchObstructionError` guard.
- `triton_kernels.py`: Portable PyTorch + Triton kernels (CPU, `sm_86`, `sm_90`, `sm_120`; no SM90-only TMA/Gluon lock).
- `verify_exact_oracle.py`: Zero-shared-code exact-`Z`/`Q` (`fractions.Fraction`) cross-oracle checking `5376/8023`, `-394/125`, `16,384/16,384` BF16 Sterbenz, `1/256` pre-rounding wipeout, `Q_safe` headroom, and `DetReduce-TSD`.
- `test_qsafe_logbary_tsd.py`: Pure-stdlib deterministic CPU stress suite (`3x` bit-exact across `-I -B`, `-I -O -B`, `-I -B -W error`).
- `test_torch_triton_parity.py`: Lightweight PyTorch CPU + optional `--cuda` Triton parity runner (`<128 MiB` RAM).

## Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B qsafe_logbary_tsd/verify_exact_oracle.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B qsafe_logbary_tsd/verify_exact_oracle.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error qsafe_logbary_tsd/verify_exact_oracle.py

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B qsafe_logbary_tsd/test_qsafe_logbary_tsd.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B qsafe_logbary_tsd/test_qsafe_logbary_tsd.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error qsafe_logbary_tsd/test_qsafe_logbary_tsd.py
```
