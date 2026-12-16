# Blackwell `sm_120a` Batched Tensor-Core Dual-Projection (`Joint1b x 4/6`) and GPU-Resident `Hone-X 24B` Epilogue

Single-token autoregressive decode is bandwidth-bound, so SIMT `HFMA2` kernels can saturate GDDR7 on `Joint1b x 4/6` weights (`5.5625` bits per weight) and outrun `cuBLASLt BF16` at `B = 1`. Once decode serves a live batch (`B >= 2`), SIMT stalls on arithmetic throughput and collapses below `cuBLASLt BF16` by `B = 4`. This study bridges that gap on a live **NVIDIA RTX PRO 4500 Blackwell Server Edition (`sm_120a`, 82 SMs, 64 MiB L2, 32 GiB GDDR7, CUDA `13.2`, driver `595.112.13`)** by lifting the dual-projection factorisation onto `HMMA.16816` Tensor Cores across `B ∈ {1, 2, 4, 8, 16, 32, 64}`, and by fusing vocab Top-2 margin extraction and the 24-byte integer `Hone-X 24B` causal budget controller directly into the LM-head epilogue with zero host-device control synchronisation.

Two results hold cleanly on silicon, and one preregistered latency gate fails honestly:

1. **Batched Tensor-Core `Joint1b x 4/6` (`KG1`: PASS):** Beats `cuBLASLt BF16` by **`1.36x–2.40x`** in median latency and uses **`0.42x–0.74x`** as many Joules per token across `B ∈ {8, 16, 32}` on `3/4` target shapes (`4096x14336`, `14336x4096`, `151936x4096`), outrunning SIMT `HFMA2` by **`4.98x–17.74x`** with **`0` register spills (`LDL+STL = 0`)**, `272` `HMMA` instructions across `17` Tensor-Core kernels, `0` inner-loop `SHFL` butterflies in pure GEMMs, and `0` `compute-sanitizer --tool memcheck` errors. On `8192x8192`, `B = 8` (`1.97x`) and `B = 16` (`1.79x`) pass while `B = 32` lands at `1.32x` (`0.03x` short of `1.35x`, though energy still clears at `0.76x` `J/tok`).
2. **Fused LM-Head + Top-2 + GPU-Resident `Hone-X 24B` (`KG2`: FAIL on latency overhead, PASS on bit-exact parity):** Matches the ISO C11 reference oracle with **`0` mismatches across `503,808` streamed token steps** (`12,288` tokens/sequence across `B ∈ {1, 8, 32}` spanning `stationary`, `drift`, and `bursty_phase_shift` regimes, plus `NaN`/`+Inf`/`-Inf` fail-closed escalations even at saturated hard debt), `sizeof(HoneX24StateDev) == 24` bytes, and `0` host-device control syncs. However, latency overhead over matched bare kernels misses the `< 4%` gate (`+54.85%` at `B = 1` vs bare SIMT, `+18.28%` at `B = 8`, `+13.15%` at `B = 16`, `+7.61%` at `B = 32`) because fusing the persistent Top-2 reduction and controller epilogue pushes register usage from `80` to `96` registers/thread at `B = 8` (`128` threads/CTA) and from `78` to `127–128` registers/thread at `B ∈ {16, 32}` (`256` threads/CTA, capping occupancy at `2` CTAs/SM instead of `3` CTAs/SM). Even with that occupancy tax, the fused kernel still runs **`1.44x–2.03x`** faster than bare `cuBLASLt BF16`.
3. **Crossover Map, `cuBLASLt` Win Boundary, and 32-Layer 8B Decode Model (`KG3`: PASS):** Across all five shapes, Tensor-Core `Joint1b x 4/6` takes over from SIMT at **`B* = 2`**. At **`B = 64`**, `cuBLASLt BF16` wins on all five shapes (`0.65x–0.76x` for `tc_joint1b46`, `1.32x–1.53x` `J/tok`) because dual-path register-dequantised `HMMA` saturates compute before bandwidth; the single-path `tc_plain_nvfp4` control arm still beats `cuBLASLt BF16` by **`1.43x–1.71x`** at `B = 64`, isolating the ceiling directly to the second basis branch rather than memory traffic.

---

## 1. Batched Dual-Projection Identity and Kernel Architecture

Each `Joint1b x 4/6` weight row partitions its `K` columns into blocks of `16`, storing a per-row mean $\mu_i$, a `1`-bit basis selector $g_{i,b} \in \{0,1\}$ per 16-element block (raw basis vs normalised 16-point Walsh–Hadamard $H_{16}$), an `E2M1` 4-bit payload, and an 8-bit `4/6` block scale (`89` bits per `16` weights = `5.5625` bpw, exact bandwidth ratio `256/89 ≈ 2.8764x` vs BF16, and exact metadata overhead `17/72 ≈ 23.61%` over plain NVFP4).

For a batched activation matrix $X \in \mathbb{R}^{K \times B}$, linearity lifts the decode identity unchanged:

$$W X = \mu (\mathbf{1}_K^\top X) + \hat{Z}_{\mathrm{raw}} X + \hat{Z}_{\mathrm{had}} (H_{16} X).$$

A single $O(BK)$ pre-pass (`k_prepass_fwht16_and_colsum`) computes $Y = H_{16} X$ and column sums $s = \mathbf{1}_K^\top X$ once per layer before launching the $O(MBK)$ matrix multiply, removing all Hadamard butterflies from the inner loop (`SHFL = 0` in SASS for every pure Tensor-Core GEMM).

Five arms share the same L2-flushed cold-ring harness (`>= 100` timed iterations, `MIN_MS = 600` ms per cell, `10 Hz` NVML telemetry):

- **Arm 0 (`cublas_bf16`):** Official `cublasLtMatmul` BF16 baseline (FP32 compute).
- **Arm 1 (`simt_joint1b46`):** SIMT `HFMA2` Dual-Projection baseline across `B = 1..64`.
- **Arm 2 (`tc_plain_nvfp4`):** Single-path NVFP4 `HMMA.16816` (`ldmatrix.m8n8.x2/x4.b16`, `cp.async` double/triple-buffered shared memory, no mean-centering or dual basis) to isolate dual-projection overhead directly.
- **Arm 3 (`tc_joint1b46`):** Tile-coalesced 128-byte-aligned `Q_tc/S_tc/MU_tc/G_tc` Dual-Projection `HMMA.16816` (`STAGES=3` for `B <= 8`, `STAGES=2` for `B ∈ {16, 32, 64}`, `0/0` spills).
- **Arm 4 (`fused_lmhead_honex`):** Persistent `151936x4096` LM-head (`B ∈ {1, 8, 16, 32}`) fusing block-level Top-2 logit reduction, exact margin $\Delta = z_{(1)} - z_{(2)}$, and the final device-side `Hone-X 24B` integer state update (`HoneX24StateDev`, `24` bytes/sequence) with zero host-device control sync and no `W = 2048` global ring buffer.

---

## 2. Live `sm_120a` Benchmark Results (`B = 1..64`)

All latencies are median (`p50`) kernel + pre-pass times from `receipts/sm120_tc_batched_honex_summary.json`. Energy per token is `avg_power_w * (p50_us * 1e-6) / B`.

> **NVML Power Telemetry Disclaimer:** NVML telemetry reflects instantaneous GPU board-rail power sampled at `10.0 Hz` (`1,078` samples over `107.70 s`, `nvml_avg_power_w = 157.19 W`, peak `169.34 W`, max temperature `80 °C`) via `libnvidia-ml.so.1`, including idle/static leakage, GDDR7 rails, VRM/PCIe/fan losses, thermal drift, and sensor averaging latency — not wall-plug system energy or isolated Tensor-Core silicon rails. Active benchmark phases sum to `energy_wh_run = 4.389664 Wh` (`4.704133 Wh` across the full logged window including idle brackets).

### Target Shapes (`4096x14336`, `14336x4096`, `8192x8192`, `151936x4096`) and `4096x4096`

| Shape | `B` | `cuBLASLt BF16` (`us`) | `SIMT HFMA2` (`us`) | `TC Plain NVFP4` (`us`) | `TC Joint1b 4/6` (`us`) | `TC J1b / cuBLAS` | `TC J1b / SIMT` | `TC J1b` (`mJ/tok`) | `J/tok` Ratio vs `cuBLAS` | `TC J1b` (`tok/J`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096x14336` | 1 | 162.21 | **67.20** | 54.24 | 74.69 | 2.17x | 0.90x | 11.830 | 0.44x | 84.5 |
| `4096x14336` | 2 | 167.74 | 103.42 | 54.21 | **75.55** | 2.22x | 1.37x | 6.024 | 0.44x | 166.0 |
| `4096x14336` | 4 | 168.38 | 193.22 | 54.69 | **77.66** | 2.17x | 2.49x | 3.171 | 0.46x | 315.3 |
| `4096x14336` | 8 | 169.34 | 406.50 | 54.21 | **81.60** | **2.08x** | 4.98x | 1.710 | **0.49x** | 584.9 |
| `4096x14336` | 16 | 170.46 | 922.40 | 56.00 | **92.67** | **1.84x** | 9.95x | 0.971 | **0.55x** | 1030.4 |
| `4096x14336` | 32 | 169.18 | 1877.02 | 63.36 | **124.61** | **1.36x** | 15.06x | 0.646 | **0.74x** | 1547.1 |
| `4096x14336` | 64 | **172.10** | 3742.24 | 117.12 | 254.02 | 0.68x | 14.73x | 0.654 | 1.46x | 1528.3 |
| `14336x4096` | 1 | 160.16 | **64.13** | 53.18 | 72.10 | 2.22x | 0.89x | 11.748 | 0.44x | 85.1 |
| `14336x4096` | 2 | 164.42 | 98.43 | 52.22 | **72.38** | 2.27x | 1.36x | 5.973 | 0.44x | 167.4 |
| `14336x4096` | 4 | 165.98 | 185.28 | 52.90 | **74.37** | 2.23x | 2.49x | 3.106 | 0.45x | 322.0 |
| `14336x4096` | 8 | 166.30 | 402.30 | 52.26 | **76.45** | **2.18x** | 5.26x | 1.595 | **0.46x** | 627.1 |
| `14336x4096` | 16 | 168.51 | 938.98 | 55.14 | **81.31** | **2.07x** | 11.55x | 0.846 | **0.48x** | 1181.7 |
| `14336x4096` | 32 | 165.12 | 1848.06 | 60.10 | **113.02** | **1.46x** | 16.35x | 0.593 | **0.69x** | 1685.4 |
| `14336x4096` | 64 | **167.97** | 3666.91 | 104.93 | 233.22 | 0.72x | 15.72x | 0.610 | 1.41x | 1639.0 |
| `8192x8192` | 1 | 182.66 | **72.19** | 60.22 | 87.58 | 2.09x | 0.82x | 14.416 | 0.49x | 69.4 |
| `8192x8192` | 2 | 183.78 | 115.58 | 60.19 | **88.67** | 2.07x | 1.30x | 7.362 | 0.48x | 135.8 |
| `8192x8192` | 4 | 184.93 | 226.14 | 60.29 | **91.55** | 2.02x | 2.47x | 3.804 | 0.50x | 262.9 |
| `8192x8192` | 8 | 186.75 | 452.48 | 60.77 | **94.85** | **1.97x** | 4.77x | 1.970 | **0.51x** | 507.6 |
| `8192x8192` | 16 | 189.79 | 1073.15 | 62.18 | **106.11** | **1.79x** | 10.11x | 1.107 | **0.57x** | 903.5 |
| `8192x8192` | 32 | 187.46 | 2122.88 | 72.29 | **141.98** | 1.32x | 14.95x | 0.738 | **0.76x** | 1355.2 |
| `8192x8192` | 64 | **189.76** | 4232.13 | 133.09 | 291.78 | 0.65x | 14.50x | 0.754 | 1.53x | 1327.2 |
| `151936x4096` | 1 | 1618.37 | **575.78** | 493.02 | 628.90 | 2.57x | 0.92x | 103.832 | 0.39x | 9.6 |
| `151936x4096` | 2 | 1626.98 | 1034.94 | 497.98 | **639.20** | 2.55x | 1.62x | 52.743 | 0.40x | 19.0 |
| `151936x4096` | 4 | 1635.01 | 1850.18 | 510.27 | **661.73** | 2.47x | 2.80x | 27.453 | 0.41x | 36.4 |
| `151936x4096` | 8 | 1650.08 | 4102.88 | 528.03 | **687.14** | **2.40x** | 5.97x | 14.228 | **0.42x** | 70.3 |
| `151936x4096` | 16 | 1671.71 | 9672.42 | 519.39 | **789.63** | **2.12x** | 12.25x | 8.296 | **0.48x** | 120.5 |
| `151936x4096` | 32 | 1687.10 | 19318.59 | 586.82 | **1089.15** | **1.55x** | 17.74x | 5.720 | **0.66x** | 174.8 |
| `151936x4096` | 64 | **1729.79** | 38619.36 | 1009.66 | 2270.46 | 0.76x | 17.01x | 5.901 | 1.32x | 169.5 |
| `4096x4096` | 1 | 51.84 | **25.57** | 23.17 | 29.31 | 1.77x | 0.87x | 3.382 | 0.88x | 295.7 |
| `4096x4096` | 2 | 52.16 | 36.83 | 23.14 | **28.83** | 1.81x | 1.28x | 1.694 | 0.51x | 590.3 |
| `4096x4096` | 4 | 52.19 | 62.40 | 23.17 | **28.90** | 1.81x | 2.16x | 0.866 | 0.51x | 1154.4 |
| `4096x4096` | 8 | 52.16 | 123.84 | 22.56 | **28.67** | 1.82x | 4.32x | 0.450 | 0.52x | 2222.2 |
| `4096x4096` | 16 | 52.03 | 281.50 | 23.36 | **30.50** | 1.71x | 9.23x | 0.254 | 0.55x | 3939.7 |
| `4096x4096` | 32 | 52.22 | 549.57 | 25.38 | **38.72** | 1.35x | 14.19x | 0.182 | 0.72x | 5488.7 |
| `4096x4096` | 64 | **54.05** | 1061.95 | 36.83 | 78.50 | 0.69x | 13.53x | 0.206 | 1.47x | 4867.1 |

---

## 3. Arm 4: Fused LM-Head (`151936x4096`) + Top-2 + GPU-Resident `Hone-X 24B`

The device-side `HoneX24StateDev` mirrors the ISO C11 `Hone-X 24B` controller (`24` bytes per sequence: `3 x int64_t` — `tau_q32` at offset `0`, `debt_q32` at offset `8`, and `drift_q32` at offset `16`) using exact `Q32.32` integer arithmetic, with no global ring buffer and no host-device synchronisation. Any non-finite Top-2 logit or margin (`NaN`, `+Inf`, `-Inf`) bypasses the hard debt cap and escalates fail-closed.

| `B` | Matched Bare Arm (`us`) | Bare `TC J1b` (`us`) | Fused Arm 4 (`us`) | Overhead vs Matched Bare | `cuBLASLt BF16` (`us`) | Arm 4 vs `cuBLASLt` | Arm 4 (`mJ/tok`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `simt_joint1b46` (`575.78`) | 628.90 | 891.62 | **+54.85%** | 1618.37 | **1.82x** | 142.70 |
| 8 | `tc_joint1b46` (`687.14`) | 687.14 | 812.74 | **+18.28%** | 1650.08 | **2.03x** | 16.65 |
| 16 | `tc_joint1b46` (`789.63`) | 789.63 | 893.44 | **+13.15%** | 1671.71 | **1.87x** | 9.16 |
| 32 | `tc_joint1b46` (`1089.15`) | 1089.15 | 1172.03 | **+7.61%** | 1687.10 | **1.44x** | 6.03 |

- **Bit-exact streaming parity (`receipts/honex_stream_parity.json`):** `0` mismatches across **`503,808` total token steps** (`12,288` tokens/seq at `B = 1`, `B = 8`, `B = 32` across `stationary`, `drift`, and `bursty_phase_shift` regimes), `4/4` non-finite injections escalated per batch, finite escalation rate `9.68%–9.70%` tracking `p* = 10%` (`p_star_q16 = 6553`).
- **Why `KG2` fails latency overhead:** `ptxas` shows bare `tc_joint1b46` uses `80` registers/thread at `B = 8` (`128` threads/CTA, `15,072` B SMEM) and `78` registers/thread at `B ∈ {16, 32}` (`256` threads/CTA, `20,096`/`28,800` B SMEM — up to `3` CTAs/SM under the 65,536-register SM file), whereas fusing the persistent Top-2 reduction and controller epilogue raises register pressure to `96` (`B = 8`, `128` threads/CTA, `16,100` B SMEM), `128` (`B = 16`, `256` threads/CTA, `24,196` B SMEM, `2` CTAs/SM), and `127` (`B = 32`, `256` threads/CTA, `36,996` B SMEM, `2` CTAs/SM) registers/thread while maintaining `0/0` spills. A follow-up split (lightweight second-stage Top-2 + `Hone-X 24B` kernel over `O(num_ctas * B)` block maxima, or native FP4 MMA freeing accumulator registers) is the natural route to bring epilogue overhead under `4%` without spilling.

---

## 4. End-to-End 32-Layer 8B Batched Decode Model (`TubeGuard-9.74%` vs `100% BF16`)

Using measured per-shape kernel latencies (dispatching `simt_joint1b46` at `B = 1`, `tc_joint1b46` for `B >= 2`, and `fused_lmhead_honex` for the LM-head at `B ∈ {1, 8, 16, 32}`) with a `9.74%` BF16 escalation rate:

| `B` | `100% BF16` (`ms`) | `TubeGuard-9.74%` (`ms`) | Speedup vs `BF16` | `BF16` (`tok/s`) | `TubeGuard` (`tok/s`) | `BF16` (`J/tok`) | `TubeGuard` (`J/tok`) | `J/tok` Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21.21 | 10.36 | **2.05x** | 47.16 | 96.51 | 3.128 | 1.609 | **0.51x** |
| 2 | 21.69 | 11.14 | **1.95x** | 92.21 | 179.61 | 1.711 | 0.856 | **0.50x** |
| 4 | 21.82 | 11.35 | **1.92x** | 183.30 | 352.47 | 0.867 | 0.443 | **0.51x** |
| 8 | 21.89 | 11.71 | **1.87x** | 365.54 | 683.26 | 0.437 | 0.232 | **0.53x** |
| 16 | 22.07 | 12.53 | **1.76x** | 724.84 | 1276.71 | 0.222 | 0.125 | **0.56x** |
| 32 | 21.85 | 16.11 | **1.36x** | 1464.76 | 1986.38 | 0.112 | 0.082 | **0.74x** |
| 64 | **22.31** | 30.70 | 0.73x | **2868.58** | 2084.74 | **0.058** | 0.080 | 1.39x |

At `B = 64`, a production scheduler should dispatch `cuBLASLt BF16` (or move the dual-projection inner loop to native Blackwell block-scaled FP4 MMA) rather than register-dequantised `HMMA.16816`.

---

## 5. Hardware Audits and Pure-`Init` Lean `4.36.0` Certificates

- **`ptxas` & SASS (`receipts/ptxas_build.log`, `receipts/sass_dump.txt`):** `23` custom kernels, `0` bytes spill stores, `0` bytes spill loads, `0` bytes local memory; `17` Tensor-Core kernels containing `272` `HMMA` instructions, `0` `LDL`/`STL`, and `0` `SHFL` inside all `14` pure-TC GEMM kernels (`LDGSTS` async loads + `LDSM` matrix loads).
- **Memory safety (`receipts/memcheck.log`):** `compute-sanitizer --tool memcheck` passes `3/3` invocations with `0` errors.
- **FP64 reference parity (`receipts/verify_raw.json`):** `ALL PASS` across `4096x4096` and `151936x4096` for `B ∈ {1, 8, 16, 32, 64}` (`tc_plain` rel L2 `2.16e-7..1.16e-6`, `tc_j1b` `1.201e-4..1.284e-4`, `simt_j1b` `2.226e-4..2.356e-4`; Arm 4 `0` clean mismatches, `0` fail-closed mismatches, `0.0` max margin diff). The verifier bounds each of these per-arm values, not only `all_pass`. The FP64 oracle's dequantisers reuse the same device unpack, E4M3 scale-decode and warp-FWHT helpers as the production kernels; only its FP64 accumulation path is independent, so the parity bounds the accumulation rather than the shared decode.
- **Lean `4.36.0` (`lean/BatchedDualProjectionHoneX.lean`, `lean/VerifyBatchedDualProjectionHoneXAxioms.lean`):** `25` public theorems checked by `leanchecker --fresh` (`RC=0`), `0` `sorry`, `0` custom axioms, `0` `omega`, `0` `native_decide`, `7` completely axiom-free and `18` depending only on `[propext]`. Covers batched dual-projection linearity and gated partitioning (`batched_block_dual_proj`, `batched_dual_proj_gated_partition`, `batched_dual_proj_multi_block`), pre-transform amortisation (`pretransform_amortization_strict`), exact bit-widths and bandwidth bounds (`exact_block_bit_widths`, `joint1b46_vs_bf16_bw_bounds`, `joint1b46_vs_plain_overhead_lt_24pct`), arithmetic-intensity crossover monotonicity and an `sm_120a` concrete witness (`exceedsRidge_mono_B`, `tc_dominates_simt_above_ridge`, `sm120_concrete_ridge_witness`), `Hone-X 24B` box invariance and non-finite fail-closed escalation (`honex_step_preserves_box`, `honex_hard_debt_cap_blocks_finite`, `gpu_epilogue_nonfinite_fail_closed`, `gpu_epilogue_preserves_box`), multi-sequence disjoint-state commutativity (`batched_disjoint_seq_commute`, `batched_fold_preserves_all_boxes`), and Top-2 merge commutativity/associativity (`mergeTop2_ordered_and_nonneg_margin`, `mergeTop2_comm`, `mergeTop2_assoc`).

---

## 6. Reproducing Verification

### CPU-Only Artifact, Lean, Oracle, and Mutation Verification

```bash
# 1. Verify receipt integrity
(cd studies/sm120_tc_batched_honex/receipts && sha256sum -c SHA256SUMS)

# 2. Compile ISO C11 Hone-X 24B reference oracle
tmpobj="$(mktemp --suffix=.o)"
gcc -std=c11 -O3 -Wall -Wextra -Werror -c \
  studies/sm120_tc_batched_honex/cuda/honex_24b_oracle.c -o "$tmpobj"
rm -f "$tmpobj"

# 3. Run 3-mode isolated verifier and 20-mutation fail-closed suite
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  python3 -I -B studies/sm120_tc_batched_honex/verify/verify_sm120_tc_batched_honex.py
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  python3 -I -O -B studies/sm120_tc_batched_honex/verify/verify_sm120_tc_batched_honex.py
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  python3 -I -B -W error studies/sm120_tc_batched_honex/verify/verify_sm120_tc_batched_honex.py
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  python3 -I -B studies/sm120_tc_batched_honex/tests/test_sm120_tc_batched_honex_mutations.py

# 4. Build and kernel-check pure-Init Lean 4.36.0 proofs
(
  cd studies/sm120_tc_batched_honex/lean
  lake build BatchedDualProjectionHoneX VerifyBatchedDualProjectionHoneXAxioms
  lake env leanchecker --fresh BatchedDualProjectionHoneX
  lake env leanchecker --fresh VerifyBatchedDualProjectionHoneXAxioms
)
```

### Live Blackwell `sm_120a` Execution (CUDA `13.2+`)

```bash
bash studies/sm120_tc_batched_honex/cuda/run_all_sm120.sh ./out_sm120
```
