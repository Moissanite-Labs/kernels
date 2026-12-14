# DetReduce-Core (`Fix A` / `Fix B2`, `NVFP4`/`MUFU.EX2`, & `DetReduce-TSD`)

Pure-Python, zero-dependency reference oracle and deterministic CPU verification suite for order-invariant floating-point and block-quantized reductions.

## Components

1. **`Fix A` (2-Pass Per-Sequence Power-of-2 Amax + Adaptive `Q_safe` `int64` Tree Reduction):**
   - Computes per-sequence global scaling `ceil_pow2(amax) / (6.0 * 448.0)` so NVFP4 block-16 scales are strictly invariant to batch size, sibling sequences, and element order (`0` ULP batch invariance, eliminating dynamic batch-amax leakage).
   - Selects exact integer radix `Q_safe = clamp(62 - ceil_log2(N) - e_max, -60, 52)` proving `N * max|x| * 2^Q <= 2^62 < 2^63 - 1`, guaranteeing zero signed `int64` overflow across any split tree or permutation.
   - Reduces Split-KV attention denominators and weighted values via balanced `O(log |G|)` `int64` trees, maintaining exact `0`-ULP bit-identity across arbitrary KV splits (`1, 2, 4, 8`) and `20` random KV permutations even under a `+/- 2 ULP` deterministic `MUFU.EX2` model.
2. **`Fix B2` (1-Pass Unit-Scale Tile-Invariant Split-K GEMM):**
   - Uses `s_glob = 1.0` with exact OCP FP8 E4M3 per-16 block scales and `Q_safe` `int64` Split-K reduction for `0`-ULP split-K invariance in a single pass up to `|x| <= 2688`.
3. **`DetReduce-TSD` (RL Rollout-vs-Trainer Parity Verification):**
   - Quantifies Train-Sample Divergence (TSD) readout bias and Effective Sample Size (ESS) collapse under floating-point rollout-vs-trainer logit drift (`No-IS` and `Capped-IS cap=10`) versus `DetReduce-Core Fix A` (`0`-ULP parity, `ESS = 1.0`).

## Verification

Run across all three isolated Python execution modes (must emit bit-identical JSON):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B detreduce_core/test_detreduce_core.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B detreduce_core/test_detreduce_core.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error detreduce_core/test_detreduce_core.py
```
