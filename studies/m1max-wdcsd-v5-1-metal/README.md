# WD-CSD v5.1 on Apple M1 Max Metal and Live Hybrid Ball-Box Screening

This study ports the exact WD-CSD v5.1 sparse attention algorithm to Apple M1 Max Metal compute shaders and benchmarks it from 8K to 512K context tokens. It implements the same cluster bounds, split-half 4-bit value wire format, and 3-term output error certificates tested on NVIDIA RTX 3080 in Moissanite-Labs/kernels#54.

It also tests live hybrid ball-plus-box screening on isotropic, 65x anisotropic, and real Dory-2.0-4B Layer 5 caches, plus a head-to-head race between a 100% GPU Metal pipeline and a 2-slot AMX-plus-Metal braided pipeline.

## Plain-Language Overview

Attention decoding normally reads every past key and value token from memory. WD-CSD skips tokens that cannot affect the output by grouping every 32 tokens into a cluster with a center vector and a certified distance bound.

A fast screening pass discards clusters whose worst-case attention score sits more than 20 logit units below a certified high-scoring cluster. A sparse gather pass then computes exact softmax attention over only the surviving clusters.

Version 5.1 fixes three limits of earlier sparse kernels. First, a tighter lower bound (`lo_mean`, Mode B) uses each cluster's mean score instead of its minimum score. Second, 4-bit values pack low and high coordinate halves into one byte per channel pair (`int8k_int4v`), so one 64-bit load updates both halves at once. Third, all four stages run back to back on the GPU inside one command buffer with zero CPU synchronization.

## Part E: Exact Math, Wire Format, and Rounding Parity

The Metal source (`src/wdcsd_v5_1_metal.mm`) and offline verifier (`verify_wdcsd_v5_1_metal.py`) enforce five exact mathematical rules:

- **Strict IEEE-754 screening library:** The screening and compaction shaders compile under `MTLMathModeSafe` with `#pragma clang fp contract(off)` and bit-level NaN/Inf detection on queries, centroids, radii, box scales, and scalar multipliers. Poisoned inputs set `HeadCnt = 0xFFFFFFFF` and write `NaN` with zero host sync. Empty lengths (`length = 0`) output `0.0`.
- **Exact `lo_mean` and FTZ associativity:** Mode B uses the strictly outward binary32 constant `inv_255 = 0.003921568859368563` (`>= 1/255`), evaluates `bf16_sub_floor * (q_l1 * scale)` to prevent subnormal flush-to-zero loss on Apple7 GPU pipelines, and falls back to `lo_min` on partially masked tail clusters via `((c + 1) * 32 <= length) || (length == N)`.
- **Exact split-half `int8k_int4v` wire layout:** Asymmetric 4-bit values pack `vp[j] = q4[j] | (q4[j + 64] << 4)` for `j in [0..63]` (`uint8 [Hkv, N, 64]`). Keys use symmetric per-cluster `int8` (`k_scale >= 2^-120`). The Metal gather kernel reads `vp` once per token via a single 64-bit `uint2` load and updates low and high accumulators directly.
- **Outward binary16 box scales (`fp16_ru`):** Hybrid ball-box screening stores 130 bytes per cluster (`128` `uint8` coordinate half-widths plus one `FP16` scale). Scales round upward (`fp16_ru`, clamped `>= 2^-14`) rather than round-to-nearest-even (`RNE`), avoiding the `0.126` RNE underestimation (`8256/65536 = 0.1259765625 < 0.126`, while `fp16_ru(0.126) = 8264/65536 = 0.1260986328125`).
- **Apple7 DAZ/FTZ 3-term output certificate:** `certify_output_bound_v51` computes the exact 3-term error bound under both the RTX 3080 subnormal floor (`2^-149`) and the wider Apple7 Metal DAZ/FTZ floor (`2^-126`) in `delta_s_dot` and `eta_sub_out`.

Across all 28 audited suites in `data/wdcsd_v5_1_certificates.json` (`3,889,184` head-clusters, including non-divisible tail `N = 8205` and partial mask `length = 4077`), there are `0` violations (`viol_ub = viol_lo_min = viol_lo_mean = viol_tail = viol_box = 0`). Every live GPU output satisfies `0 < linf_vs_stored_kept_fp64 <= stored_kept_bound_ftz` (`1.31e-8` to `3.94e-6`) and `linf_vs_orig_dense_fp64 <= total_bound_ftz`.

## Part I: Live M1 Max Hardware Measurements

All timings ran on an Apple M1 Max (`MacBookPro18,2`, 64 GiB LPDDR5 unified memory, 32-core Apple7 GPU, 48 MB SLC, 8P+2E cores, macOS 27.2.1, AC power). Hardware counters come from `120 Hz` `IOReport` (GPU energy, `GPUPH P6` frequency lock, `V020` DCS DRAM reads, `V018` Group 13 SLC hit rate) paired with Tick-2-synchronized `AppleSMC` `PHPC + PMVR` for steady-state whole-SoC energy (`CPU + GPU + fabric + LPDDR5 VRM`). Every single GPU-resident row (`70/70` cross-silicon + `26/26` boxed) achieved `GPUPH P6 = 1` lock.

### 1. Cross-Silicon Head-to-Head vs RTX 3080 (`sm_86`) and 256K-512K UMA Extension

All rows below use `B = 1`, `D = 128`, `BC = 32`, `margin = 20.0`, and `int8k_int4v` Mode B (`lo_mean`) unless labeled dense BF16. RTX 3080 figures are taken from `GPU_BENCH_RESULTS_V5_1.json` (CUDA Graph latency and NVML GPU-only board energy). M1 Max figures report single-command-buffer pipelined GPU latency (`e2e_gpu_us`), eager single-commit wall latency (`eager_single_cb_us`), GPU-only energy (`IOReport`), and whole-SoC energy (`PHPC + PMVR`).

| Workload & Context | RTX 3080 Dense (`us` / `mJ` GPU) | RTX 3080 v5.1 (`us` / Spd / `mJ` GPU) | M1 Max Dense (`us` / `mJ` GPU / `mJ` SoC) | M1 Max v5.1 (`us` / Eager `us` / Spd) | M1 Max v5.1 Energy (`mJ` GPU / `mJ` SoC) | M1 Max DCS DRAM (`Dense -> v5.1 MB`) |
|---|---:|---:|---:|---:|---:|---:|
| Synth Passkey `8K` | `135.1` / `9.90` | `42.8` / `3.16x` / `2.66` | `122.4` / `3.33` / `7.87` | `52.5` / `373.5` / `2.33x` | `0.63` / `1.69` | `9.5 -> 0.2` (`47.5x`) |
| Synth Passkey `32K` | `399.6` / `33.74` | `76.1` / `5.25x` / `6.07` | `449.1` / `12.16` / `41.76` | `106.0` / `356.7` / `4.24x` | `1.63` / `3.98` | `136.2 -> 0.2` (`681x`) |
| Synth Passkey `64K` | `771.6` / `66.30` | `124.5` / `6.20x` / `10.36` | `824.9` / `24.27` / `83.53` | `136.2` / `372.6` / `6.06x` | `2.52` / `5.12` | `272.2 -> 0.3` (`907x`) |
| Synth Passkey `128K` | `1517.8` / `124.73` | `178.4` / `8.51x` / `16.27` | `1559.2` / `47.62` / `161.63` | `267.5` / `519.5` / `5.83x` | `7.12` / `16.81` | `542.2 -> 21.0` (`25.8x`) |
| Synth Passkey `256K` | N/A (multi-layer > 10 GiB) | N/A | `3146.7` / `98.11` / `341.15` | `409.9` / `629.5` / `7.68x` | `9.54` / `22.99` | `1093.7 -> 30.0` (`36.5x`) |
| Synth Passkey `512K` | N/A (2x > 10 GiB) | N/A | `6159.0` / `188.72` / `637.85` | `558.0` / `813.1` / `11.04x` | `14.33` / `35.27` | `2167.9 -> 54.0` (`40.1x`) |
| Real Dory L5 `8K` | `123.8` / `10.61` | `75.8` / `1.63x` / `6.21` | `97.4` / `2.95` / `8.15` | `90.0` / `320.8` / `1.08x` | `2.39` / `5.74` | `12.3 -> 1.1` (`11.2x`) |
| Real Dory L5 `32K` | N/A | N/A | `453.7` / `11.84` / `45.13` | `272.2` / `582.0` / `1.67x` | `8.50` / `19.89` | `139.7 -> 27.1` (`5.15x`) |
| Real Dory L5 `128K` | N/A | N/A | `1629.7` / `46.57` / `166.63` | `773.4` / `988.7` / `2.11x` | `23.69` / `64.59` | `555.7 -> 112.2` (`4.95x`) |
| Real Dory L5 `512K` | N/A | N/A | `6674.9` / `183.30` / `693.70` | `3095.2` / `3417.6` / `2.16x` | `98.32` / `262.39` | `2202.3 -> 640.5` (`3.44x`) |

Three hardware behaviors stand out across `data/wdcsd_v5_1_cross_silicon.csv`:

1. **48 MB SLC phase boundary:** At `8K`, dense BF16 (`32 MiB`) fits inside the M1 Max 48 MB SLC (`65-76%` hit rate), making M1 Max dense BF16 faster than RTX 3080 (`97.4` vs `123.8 us` on Dory L5). Sparse pruning keeps `8K-64K` passkey active sets below `0.3 MB` of DRAM reads (`90-98%` SLC hits), yielding `1.69-5.12 mJ` whole-SoC energy (`1.5-2.0x` below RTX 3080 GPU-only energy).
2. **Split-half win beyond 48 MB:** Once active sets cross 48 MB at `512K`, split-half `int8k_int4v` beats `int8_kv` on both latency (`558.0` vs `571.9 us` passkey, `3095.2` vs `3180.6 us` Dory) and DRAM traffic (`54.0` vs `64.2 MB` passkey, `640.5` vs `872.0 MB` Dory).
3. **Real Dory L5 `8K` vs `32K-512K`:** At `8K`, M1 Max Dory L5 `int8_kv` reaches `82.9 us` (`1.17x`, `0.6 MB` DCS, `4.16 mJ` SoC) while `int8k_int4v` reaches `90.0 us` (`1.08x`, `65.1%` pruned matching RTX 3080's `65.07%`) because `4-bit` nibble unpacking adds ALU work inside SLC hits. Beyond SLC (`32K-512K`), `int8k_int4v` delivers `1.67x-2.16x` latency speedups and `2.27x-2.64x` whole-SoC energy cuts (`693.70 -> 262.39 mJ` at `512K`).
4. **Eager commit overhead vs single-CB chaining:** A single Metal command buffer commit-and-wait adds `215-315 us` of host-GPU round-trip latency (`eager_single_cb_us` vs `e2e_gpu_us`), so chaining all four kernels inside one command buffer is required to preserve `8K-64K` decode speedups.

### 2. Live Hybrid `min(WD-CSD Ball, DC-Box)` (`BOXED=True`, 130 B/cluster)

Each regime below runs `int8k_int4v` Mode B on live Metal silicon with `0` FP64 violations (`data/wdcsd_v5_1_boxed_hybrid.csv`). The `anisotropic65` control adds `65x` variance (`sd = 7.8` vs `0.12`) on 4 outlier key channels with low query weight (`0.02`), calibrating against anisotropic KV behavior.

| Regime & Context | Bound Mode | Pruned % | Active Clusters | Avg UB Slack | `e2e_us` | vs Ball | vs Dense | DCS DRAM (`MB`) | GPU / SoC (`mJ`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isotropic Passkey `128K` | `ball_only` | `96.08%` | `5,142` | `13.912` | `272.1` | `1.00x` | `5.73x` | `23.3` | `7.25` / `18.10` |
| Isotropic Passkey `128K` | `dc_box_only` | `86.10%` | `18,225` | `24.921` | `607.8` | `0.45x` | `2.57x` | `118.7` | `18.29` / `49.08` |
| Isotropic Passkey `128K` | `hybrid_min` | `96.08%` | `5,142` | `13.912` | `294.8` | `0.92x` | `5.29x` | `31.4` | `8.27` / `18.96` |
| Anisotropic 65x `128K` | `ball_only` | `0.00%` | `131,072` | `349.281` | `2460.5` | `1.00x` | `0.63x` | `223.5` | `96.37` / `188.32` |
| Anisotropic 65x `128K` | `dc_box_only` | `80.14%` | `26,026` | `31.501` | `766.0` | `3.21x` | `2.04x` | `148.1` | `24.15` / `63.64` |
| Anisotropic 65x `128K` | `hybrid_min` | `80.14%` | `26,026` | `31.501` | `760.9` | `3.23x` | `2.05x` | `148.3` | `24.15` / `61.16` |
| Real Dory L5 `32K` | `ball_only` | `61.72%` | `9,407` | `0.099` | `270.2` | `1.00x` | `1.68x` | `26.9` | `8.39` / `19.56` |
| Real Dory L5 `32K` | `hybrid_min` | `61.74%` | `9,403` | `0.093` | `274.3` | `0.99x` | `1.65x` | `27.4` | `8.38` / `19.04` |
| Real Dory L5 `128K` | `ball_only` | `73.44%` | `26,108` | `0.101` | `738.5` | `1.00x` | `2.21x` | `106.4` | `22.17` / `53.99` |
| Real Dory L5 `128K` | `hybrid_min` | `73.46%` | `26,094` | `0.097` | `773.6` | `0.95x` | `2.11x` | `110.3` | `22.94` / `57.30` |
| Real Dory L5 `512K` | `ball_only` | `70.11%` | `117,545` | `0.073` | `3086.2` | `1.00x` | `2.16x` | `640.1` | `98.32` / `257.01` |
| Real Dory L5 `512K` | `hybrid_min` | `70.11%` | `117,513` | `0.070` | `3218.5` | `0.96x` | `2.07x` | `653.2` | `100.61` / `275.60` |

Pure `dc_box_only` loses `3.54x` in active clusters on isotropic caches (`18,225` vs `5,142`), while pure `ball_only` collapses to `0.00%` pruning (`2460.5 us`, slower than dense BF16) on `65x` anisotropic outliers.

Taking `min(ball, box)` preserves `96.08%` pruning on isotropic caches at `8%` screening overhead (`+22.7 us`) while rescuing `65x` anisotropic caches to `80.14%` pruning (`3.23x` faster than `ball_only`, `3.08x` lower whole-SoC energy). On Kubo-Ando-whitened Dory L5, local residuals are already nearly spherical (`slack = 0.07-0.12`), so `hybrid_min` trims `3-6%` slack for `1-5%` extra screen time.

### 3. 100% GPU-Resident Metal v5.1 vs 2-Slot AMX-Braided v5.1

Evidence boundary: the 100% GPU-resident pipeline (`gpu_resident_v51`) runs all four stages sequentially on a single dependent token decode with zero host sync. The heterogeneous arm (`amx_metal_braided_v51`) overlaps CPU `8P->2P-AMX` screening of item `l` with Metal GPU gather of item `l-1` using double-buffered compaction buffers (`braid_vs_solo_diff = 0.0e+00` on all 8 rows).

That braided schedule models independent multi-request or pipeline-parallel overlap, not a single dependent causal layer where `Q_{l+1}` waits on layer `l`'s output.

| Workload & Context | Bound Mode | GPU-Resident `e2e_us` | AMX-Braided `us/L` (`AMX scr`) | GPU-Resident `mJ` (GPU / SoC) | AMX-Braided `mJ` (GPU / SoC) | Total DCS DRAM (`GPU` vs `GFX+CPU MB`) |
|---|---|---:|---:|---:|---:|---:|
| Synth Passkey `128K` | `ball_only` | `281.6` | `920.9` (`665.0`) | `7.61` / `19.34` | `4.11` / `46.02` | `24.0` vs `55.5` (`35.8+19.7`) |
| Synth Passkey `128K` | `hybrid_min` | `299.4` | `1127.0` (`900.8`) | `8.49` / `20.56` | `3.49` / `59.21` | `30.5` vs `81.5` (`38.5+43.0`) |
| Real Dory L5 `128K` | `ball_only` | `743.3` | `918.2` (`602.9`) | `22.52` / `56.01` | `19.17` / `73.36` | `108.8` vs `127.3` (`101.2+26.1`) |
| Real Dory L5 `128K` | `hybrid_min` | `776.8` | `1253.4` (`777.1`) | `23.19` / `58.65` | `14.75` / `86.75` | `112.6` vs `162.2` (`105.3+56.9`) |
| Synth Passkey `512K` | `ball_only` | `562.3` | `2825.9` (`2766.6`) | `14.59` / `35.10` | `4.84` / `131.15` | `52.8` vs `188.9` (`34.2+154.7`) |
| Synth Passkey `512K` | `hybrid_min` | `650.7` | `3904.8` (`3812.3`) | `18.58` / `44.53` | `6.02` / `181.40` | `76.2` vs `276.0` (`42.1+233.9`) |
| Real Dory L5 `512K` | `ball_only` | `3044.8` | `3159.4` (`2848.5`) | `94.50` / `254.12` | `88.12` / `306.56` | `630.4` vs `770.7` (`614.0+156.7`) |
| Real Dory L5 `512K` | `hybrid_min` | `3193.9` | `4121.4` (`3698.6`) | `98.39` / `251.40` | `82.33` / `357.78` | `648.7` vs `859.1` (`624.6+234.5`) |

For `B = 1` GQA decode (`G in {3, 4}`), 100% GPU-resident Metal `v5.1` beats 2-slot AMX braiding on all 8/8 matched pairs in both latency (`1.04x-6.00x` faster) and whole-SoC energy (`1.21x-4.07x` lower). The GPU screen shader reads packed `BF16` centroids (`256 B/cluster`) and `uint8` boxes (`130 B/cluster`) in `238-306 us` at `512K`, whereas `cblas_sgemm` on `2P-AMX` reads `4x` larger `FP32` tables (`Mu`, `|Mu|`, `Box`), burning `155-235 MB` of extra CPU DRAM traffic and `2.77-3.81 ms` of CPU time. Although AMX lowers the GPU-only rail, whole-SoC `PHPC + PMVR` power exposes the real cost.

## Reproducing and Verifying

```bash
# 1. Offline verification (checksums + 3-mode isolated Python parity)
./r4.sh

# 2. Portable build + selftest without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)
make clean && make SENSE_DIR=/nonexistent build
../bin/wdcsd_v5_1_metal ../bin/dory_l5_real_inputs.bin data selftest

# 3. Full build + selftest with live IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)
make clean && make build
../bin/wdcsd_v5_1_metal ../bin/dory_l5_real_inputs.bin data selftest
```

Compiled binaries are placed in `../bin/` so zero binaries reside inside this study directory.
