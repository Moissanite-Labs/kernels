# WD-CSD v6 on Apple M1 Max Metal (264 B/Cluster Hybrid Box and ExactPivot)

This study implements the WD-CSD v6 sparse attention decoder in Apple M1 Max Metal compute shaders and measures it from 8K to 512K context tokens. It groups every 32 past keys into a compact 264-byte per-channel box and radius record so the GPU can skip clusters whose maximum score sits far below the winning cluster.

The package provides offline exact checks, full-head mathematical certificates across 3,498,016 head-clusters, bit-identical parity on a shared cross-silicon fixture, same-machine comparisons against v5.1, and a live ablation of a zero-metadata joint ball-box Lagrangian bound.

## How WD-CSD v6 Works

Standard attention reads every past key and value token on each decode step. WD-CSD splits the past sequence into 32-token clusters and screens out clusters whose upper score bound sits at least `margin = 20.0` below a guaranteed lower bound (the anchor).

Earlier v5.1 stored a BF16 cluster mean (`256 B`) plus one ball radius (`4 B`), totaling `260 B` per cluster. When a few channels hold large outliers or one-sided spikes, a round ball around the mean inflates and stops pruning.

Version 6 replaces the mean buffer with packed `int8` per-channel `[min, max]` endpoints (`256 B`), one float box scale (`4 B`), and one midpoint ball radius (`4 B`), totaling `264 B` per cluster. During compaction, Mode B (`ExactPivot`) scores the single winning cluster's 32 real keys to tighten the anchor without adding metadata bytes.

## Part E: Soundness, Rounding, Poison Guards, and MAC Sealing

The Metal source (`src/wdcsd_v6_metal.mm`) and offline verifier (`verify_wdcsd_v6_metal.py`) enforce the following rules:

- **Exact `BScale` enclosure:** `fp32_scale_ceil_127_exact` checks `127.0 * (double)bs >= amax` in exact FP64 (`7 + 24 = 31` bits) rather than rounded FP32. For `amax = 1`, it rejects `0x3c010204` (`127 * bs = 1 - 2^-28 < 1`) and selects `0x3c010205`. Offline checks pass `256/256` exact rational probes and all `65,536` `uint16` signed `int8` unpack encodings with `0` mismatches.
- **Bit-level Apple7 DAZ/FTZ poison guards:** Even under `MTLMathModeSafe` with `#pragma clang fp contract(off)`, Apple7 GPUs flush subnormal operands to zero. Screen and compact test raw IEEE-754 `uint32` bit patterns to reject negative subnormal margins (`-2^-149`), non-positive or subnormal `scale` and `BScale`, inverted `bmin > bmax`, non-finite bounds or pivot scores, and zero kept clusters on nonempty queries. Any screen or compact fault sets `HeadCnt = 0xFFFFFFFF` and `PoisonOut = 1`, causing gather and reduce to emit `NaN`.
- **Full retained-cluster gather guards:** Gather checks `K_scale`, `V_scale`, and `V_zero` bits on every retained cluster rather than only the pivot cluster. Because `HeadCnt` is read-only inside gather, a retained-cluster fault propagates `NaN` directly to outputs without modifying `HeadCnt` or `PoisonOut`.
- **Large-logit and empty-query safety:** Gather and reduce initialize running maxima to `-INFINITY` instead of `-1e30f`, avoiding silent zero outputs on large centered logits. Empty `length = 0` queries return `0.0`.
- **Sound Apple7 output certificate:** `certify_output_bound_v6` returns `+Inf` when FP32 unnormalized accumulation can overflow (`2 * N_live * V_stored >= FLT_MAX`). It bounds cross-cluster midpoint shifts with the global span (`max||k|| + max||m||`), charges `2 * s * 2^-126 * (D * k_span_inf + q_norm1)` in `ds_dot` for Apple7 subnormal operand flushing, and uses a conservative `2^-15` (`256 * 2^-23 > 129 * 2^-23`) `exp2` step budget over `s_tile + 5` rescale steps alongside the `sm_86` (`2^-19`, `2^-149`) reference.
- **100% full-head verification and universal HMAC sealing:** FP64 output parity runs across every query head (`704/704` heads across all `24` suites in `data/wdcsd_v6_certificates.json`, `3,498,016` head-clusters, `0` UB, anchor, tail, or box enclosure violations) with NaN-safe error checks and poison-count guards. A parallel per-head Merkle-HMAC-SHA256 seal binds all `8` buffers in `int8k_int4v` (`k`, `v`, `ks`, `vs`, `vz`, `bminmax`, `bscale`, `r_mid`) and `5` in `bf16` on every size (`8K` to `512K`, tails, and the shared fixture).

Live `selftest` passes all 12 checks in both `-DHAVE_M1MAX_SENSE=0` and `=1` builds: split-half wire round-trip, `0x3c010205` FP64 scale witness, `V = 2^127` certificate overflow guard, large-logit `2^49` non-zero return, `UB` overflow `NaN` propagation, 6-buffer HMAC tamper rejection, skewed `N = 8205` tail and `length = 4077` partial masks, `length = 0`, DAZ `-2^-149` margin plus non-pivot gather `K_scale` poison checks, `144/144` shared-fixture parity, and the live subnormal-`Q` (`0x007FFFFF`, `K_scale = scale = 2^50`) FTZ bound witness.

## Matched-Work Cross-Silicon Parity

To test identical inputs across GPUs without seed drift, `src/wdcsd_v6_metal.mm` replays the deterministic fixture from Moissanite-Labs/kernels#58 (`studies/wd-csd-box-gate/shared_fixture.py`, canonical JSON SHA-256 `ff5ecfa0a403ca1c55207782d325777aaedc3056c261660dc5644cc3bb46754c`, reconstructed and verified offline in `verify_wdcsd_v6_metal.py`).

Across both `bf16` and `int8k_int4v`, both Mode A and ExactPivot Mode B, all `9` sequence lengths (`0, 31, 32, 511, 512, 513, 1024, 1025, 1037`), and all `4` heads, Metal matches `144/144` active cluster masks with `0` audit violations and `max_linf_vs_fp64 = 8.8305e-08` (`data/wdcsd_v6_shared_fixture_parity.json`).

## Part I: Live M1 Max Hardware Benchmarks

All benchmarks ran on an Apple M1 Max (`MacBookPro18,2`, 64 GiB LPDDR5 unified memory, 32-core Apple7 GPU, 48 MB SLC, macOS 27.2.1, AC power) serialized under an atomic `.bench_lock`.

### Telemetry Boundaries and Cross-Silicon Scope

`GPUPH P6 = 1` requires at least `85%` active duty and `90%` P6 (`1296 MHz`) residency while active. All `50/50` rows in `data/wdcsd_v6_cross_silicon.csv` and `8/8` rows in `data/wdcsd_v6_joint_lagrangian_ablation.csv` locked `P6 = 1` with `smc_fallback = 0`. The benchmark harness fails closed if P6 lock or fresh Tick-2 `AppleSMC` sampling fails after 5 attempts.

Measurement boundaries differ across metrics and GPUs. M1 Max `gpu_mj_per_decode` divides cumulative `IOReport` GPU energy by decode count. M1 Max `e2e_soc_mj_per_decode` estimates whole-SoC compute energy as steady-state Tick-2 `PHPC + PMVR` power times median batched GPU duration (`e2e_gpu_us`). Peer RTX rows from Moissanite-Labs/kernels#56 (`GPU_BENCH_RESULTS_V6.json`) ran on an **RTX 3080 Laptop GPU** using CUDA Graph replay timing and `NVML` device energy deltas.

In the 128K stress suites, the Metal SplitMix64 generator and peer CUDA Torch generator use different seeds and retain different surviving cluster counts (`2.28x` to `3.84x` more survivors on the RTX 3080 Laptop GPU). Single-decode host commit latency (`eager_inclusive_us`) also differs from batched GPU timestamps (`e2e_gpu_us`).

For `onesided_skewed 128K` `int8k_int4v`, M1 Max batched GPU time is `238.9 us` (`464.5 us` eager, `1,121` survivors, `57.1 ns/survivor` gather) while the RTX 3080 Laptop GPU records `235.5 us` graph (`241.0 us` eager, `2,555` survivors, `43.0 ns/survivor` gather). The table below documents each device's recorded run rather than declaring an unmatched cross-device winner.

### 1. Stress Regimes (`128K`, `B = 1`, `D = 128`, `BC = 32`, `margin = 20.0`)

All rows use `ExactPivot` Mode B unless labeled `Mode A`. Same-input M1 Max speedups (`vs Dense` and `vs v5.1`) compare identical tensors on M1 Max.

| Workload & Arm | M1 Max `v5.1` (`us` / `mJ` SoC) | M1 Max `v6` (`us` / Sum / Eager) | M1 Max `v6` vs Dense / `v5.1` | M1 Max Pruned % & Survivors (DCS `MB`) | M1 Max Energy (`mJ` GPU / SoC) | RTX 3080 Laptop Ref (`us` / vs `v5.1` / `mJ` NVML / Surv) |
|---|---:|---:|---:|---:|---:|---:|
| `onesided_skewed` BF16 | `2548.8` / `259.94` | `241.6` / `228.0` / `470.4` | `6.63x` / `10.55x` | `99.05%` / `1,241` (`6.9`) | `6.12` / `12.59` | `310.4` / `14.80x` / `26.23` / `3,254` |
| `onesided_skewed` I8K/I4V (Mode A) | `2335.3` / `184.31` | `1944.7` / `1956.5` / `2320.4` | `0.82x` / `1.20x` | `29.28%` / `92,691` (`226.1`) | `75.73` / `158.29` | `1986.2` / `1.36x` / `165.20` / `n/a` |
| `onesided_skewed` I8K/I4V | `2335.3` / `184.31` | `238.9` / `236.3` / `464.5` | `6.70x` / `9.77x` | `99.14%` / `1,121` (`1.6`) | `6.06` / `10.59` | `235.5` / `11.96x` / `19.05` / `2,555` |
| `anisotropic_outlier` BF16 | `2505.4` / `240.38` | `270.1` / `251.4` / `557.8` | `5.92x` / `9.27x` | `98.33%` / `2,190` (`26.0`) | `7.10` / `16.30` | `572.0` / `6.23x` / `49.67` / `8,404` |
| `anisotropic_outlier` I8K/I4V (Mode A) | `2605.0` / `197.18` | `1425.9` / `1469.1` / `1694.1` | `1.12x` / `1.83x` | `52.66%` / `62,043` (`212.7`) | `53.35` / `118.67` | `1371.6` / `1.98x` / `117.05` / `n/a` |
| `anisotropic_outlier` I8K/I4V | `2605.0` / `197.18` | `243.6` / `238.6` / `462.8` | `6.57x` / `10.70x` | `98.66%` / `1,750` (`2.0`) | `6.63` / `11.56` | `326.5` / `8.46x` / `27.16` / `5,824` |

On identical M1 Max stress inputs, switching from `v5.1` to `v6 ExactPivot` delivers `9.27x` to `10.70x` speedup and cuts estimated SoC energy by `14.7x` to `20.6x`. Switching from `v6 Mode A` to `v6 ExactPivot` delivers `8.14x` on `onesided_skewed` (`1944.7` to `238.9 us`) and `5.85x` on `anisotropic_outlier` (`1425.9` to `243.6 us`). Measured `Mode B - Mode A` compact stage deltas are `+0.23 us` (`33.34` vs `33.11 us`) on skewed and `-1.22 us` (`33.19` vs `34.41 us`) on anisotropic, within normal run-to-run jitter.

### 2. Isotropic Passkey and Synthetic Dory-2.0-4B Layer 5 (`8K` to `512K`)

The `dory_l5_real` suite is a synthetic clustered KV workload built from real `Dory-2.0-4B` Layer 5 weights and Kubo-Ando residual covariance (repeating prototypes with Gaussian residuals), not raw chronological token traces. All rows below show `int8k_int4v` sparse arms against `dense_bf16`.

| Workload & Context | Dense BF16 (`us` / `mJ` SoC / DCS `MB`) | M1 Max `v5.1` I8K/I4V (`us` / `mJ` SoC) | M1 Max `v6` I8K/I4V (`us` / Eager `us`) | `v6` vs Dense / vs `v5.1` | `v6` Pruned % & DCS (`MB`) | `v6` Energy (`mJ` GPU / SoC) |
|---|---:|---:|---:|---:|---:|---:|
| Isotropic `8K` | `125.1` / `8.64` / `9.3` | `65.5` / `1.88` | `71.9` / `349.3` | `1.74x` / `0.91x` | `97.81%` (`0.3`) | `0.88` / `2.16` |
| Isotropic `32K` | `517.5` / `51.22` / `138.2` | `111.1` / `5.12` | `120.5` / `350.2` | `4.29x` / `0.92x` | `98.34%` (`0.6`) | `2.12` / `5.79` |
| Isotropic `128K` | `1630.2` / `174.11` / `546.9` | `220.9` / `11.58` | `241.3` / `454.9` | `6.75x` / `0.92x` | `98.91%` (`2.1`) | `6.25` / `12.63` |
| Isotropic `256K` | `3102.2` / `321.44` / `1093.3` | `497.7` / `33.44` | `511.0` / `752.9` | `6.07x` / `0.97x` | `97.91%` (`41.2`) | `14.27` / `31.49` |
| Isotropic `512K` | `6495.0` / `672.02` / `2191.8` | `756.2` / `48.74` | `845.7` / `1089.7` | `7.68x` / `0.89x` | `98.88%` (`76.0`) | `23.36` / `51.03` |
| Synthetic Dory L5 `8K` | `95.3` / `6.97` / `7.8` | `97.6` / `3.92` | `101.9` / `379.2` | `0.94x` / `0.96x` | `65.64%` (`0.5`) | `2.47` / `4.00` |
| Synthetic Dory L5 `32K` | `467.0` / `45.40` / `137.9` | `276.9` / `17.91` | `289.8` / `599.3` | `1.61x` / `0.96x` | `62.08%` (`23.5`) | `8.73` / `18.38` |
| Synthetic Dory L5 `128K` | `1585.2` / `153.89` / `545.2` | `759.3` / `54.77` | `800.7` / `1058.4` | `1.98x` / `0.95x` | `73.97%` (`105.9`) | `24.13` / `55.40` |
| Synthetic Dory L5 `512K` | `6456.4` / `628.07` / `2180.3` | `3236.0` / `252.59` | `3330.5` / `3589.8` | `1.94x` / `0.97x` | `70.35%` (`628.9`) | `134.77` / `263.64` |

Across `8K` to `512K`, `v6` stays within `0.89x` to `1.00x` of unboxed `v5.1` while tightening pruning on every point (`98.36%` to `98.91%` at `128K` isotropic, `73.46%` to `73.97%` at `128K` Dory L5). On `128K` isotropic BF16 (`248.7` vs `248.8 us`, `14.74` vs `15.99 mJ` SoC) and `256K` isotropic I8K/I4V (`31.49` vs `33.44 mJ` SoC), `v6` lowers estimated SoC energy below `v5.1`. At `512K`, `v6` I8K/I4V cuts DRAM traffic `28.8x` on isotropic (`76.0` vs `2191.8 MB`) and `3.5x` on synthetic Dory L5 (`628.9` vs `2180.3 MB`).

### 3. Zero-Metadata Joint Ball-Box Lagrangian Ablation (`128K`, `int8k_int4v`)

We fused the single-multiplier joint ball-box bound `U_{lambda_0} = q^T m + R ||q||_2 - (||q||_2 / (2R)) * sum_i max(R |q_i| / ||q||_2 - h_i, 0)^2` (`0 B` extra metadata) directly into `v6_screen` (`v6_screen_g{3,4}_joint`) and tested it across all four `128K` regimes (`8/8` `P6 = 1`, `0` violations, `data/wdcsd_v6_joint_lagrangian_ablation.csv`).

On a low-dimensional witness (`q = (1, 1, 1)`, `h = (1, 1, 0)`, `R = 1`), `U_{lambda_0}` drops the bound from `1.732051` to `1.443376`, closing `90.82%` of the gap to `sqrt(2)`. On live `D = 128` hardware workloads, the extra screen ALU pass costs `34.5` to `39.5 us` while pruning under `2.4%` of survivors:

| `128K` I8K/I4V Regime | Baseline Survivors | Joint Survivors (Reduction) | Avg UB Slack (`base -> joint`) | Screen `us` (`base -> joint`) | E2E `us` (`base -> joint`) | GPU `mJ` (`base -> joint`) |
|---|---:|---:|---:|---:|---:|---:|
| `onesided_skewed` | `1,121` | `1,117` (`-0.36%`) | `25.6233 -> 25.6035` | `124.2 -> 163.4` | `239.2 -> 279.6` (`+16.9%`) | `5.97 -> 7.39` |
| `anisotropic_outlier` | `1,750` | `1,750` (`0.00%`) | `24.8080 -> 24.8080` | `123.8 -> 163.2` | `244.5 -> 287.4` (`+17.5%`) | `6.35 -> 7.93` |
| `isotropic_passkey` | `1,424` | `1,390` (`-2.39%`) | `14.6789 -> 14.4878` | `124.1 -> 163.6` | `240.9 -> 282.7` (`+17.4%`) | `6.11 -> 7.71` |
| `dory_l5_real` | `25,588` | `25,580` (`-0.03%`) | `0.1223 -> 0.1182` | `114.2 -> 148.6` | `800.1 -> 840.9` (`+5.1%`) | `23.89 -> 25.40` |

At `D = 128`, `R |q_i| / ||q||_2` scales like `R / sqrt(128)` on typical coordinates, so the squared hinge term fires weakly on isotropic/Dory caches and never beats the box bound on anisotropic outliers. Under a `10%` survivor-reduction threshold and `5%` isotropic latency-regression limit, the single-multiplier `lambda_0` bound is rejected for `D = 128` production screening in favor of standard `min(U_ball, U_box)`.

## Reproducing and Verifying

```bash
# 1. Offline verification (SHA-256 manifest + 3-mode isolated Python parity)
./r4.sh

# 2. Portable build + selftest without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)
#    Makefile builds mode-tagged binaries in ../bin/ and syncs by cmp -s,
#    so back-to-back SENSE_DIR switches never need make clean or sleep.
make SENSE_DIR=/nonexistent build
../bin/wdcsd_v6_metal ../bin/dory_l5_real_inputs.bin data selftest

# 3. Full build + selftest with live IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)
make build
../bin/wdcsd_v6_metal ../bin/dory_l5_real_inputs.bin data selftest

# 4. Single-command replay of all 4 data files into a separate scratch directory
#    (requires an idle GPU for fail-closed P6=1 lock, preserves archived data/)
mkdir -p ../bin/replay_data
../bin/wdcsd_v6_metal ../bin/dory_l5_real_inputs.bin ../bin/replay_data all
```

Compiled binaries are placed in `../bin/` so zero binaries reside inside this study directory.
