# Heterogeneous WD-CSD v5 on Apple M1 Max (8K to 512K)

This study runs exact, certified sparse attention decoding across the CPU matrix units and GPU on an Apple M1 Max with 64 GiB of unified memory. It measures real weights from `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` Layer 5 and a 30B+ grouped-query attention (GQA) shape from 8K up to 512K tokens. It is built for kernel engineers and systems researchers comparing unified memory laptops against discrete GPUs on long-context inference.

## System and Measurement Scope

All timings were collected on an Apple M1 Max (`MacBookPro18,2`, 32-core Apple7 GPU, 8 Firestorm performance cores, 2 Icestorm efficiency cores, 2 P-cluster AMX matrix units, 48 MB System Level Cache, 64 GiB LPDDR5 unified memory, macOS 27.2.1) plugged into 140 W AC power.

Hardware counters come from the unprivileged `m1max_sense.h` library (`IOReport` `V020` GFX and CPU DCS DRAM bytes, `V018` Group 13 SLC hit rate, 120 Hz `GPU Energy`, `GPUPH` clock residency, and `AppleSMC` `PHPC` / `PMVR` power rails).

We report two separate, apples-to-apples energy axes on every row without mixing rails:

- **GPU-only energy (`gpu_mj_per_decode`, `gpu_mj_per_layer`)**: 120 Hz `IOReport` `GPU Energy` (nJ), covering only the 32 GPU cores during the Metal gather window.
- **Whole-SoC compute plus DRAM energy (`e2e_soc_mj_per_decode`, `e2e_soc_mj_per_layer`)**: `AppleSMC` `PHPC + PMVR` (SoC compute CPU+GPU+fabric plus LPDDR5 memory VRM), synchronized to the second 1.000 Hz `PHPC` tick under sustained load. Waiting for tick 2 flushes prior-phase carryover and avoids the 2-second pipeline lag of `PSTR`. Serial E2E SoC energy sums live AMX screen and gather SoC energy. 64-layer braided overlap measures concurrent CPU+GPU+DRAM power directly.

Single-layer microbenchmarks loop one layer across two SMC ticks (~1.5 s). When an active KV subset fits in the 48 MB System Level Cache (SLC), such as 8K or 32K on Dory Layer 5 or 128K to 256K Mode B on the 30B+ shape, repeated reads stay warm in SLC and report hot-SLC DRAM traffic.

Multi-layer workloads exceeding 48 MB stream from LPDDR5 DRAM. Every 64-layer overlap test matches exact work counts (64 CPU screens paired 1:1 with 64 GPU gathers).

## Part E: Exact Mathematical and Numerical Verification

1. **FP64 Kubo-Ando Congruence on Real Dory-2.0-4B Layer 5 Weights** (`data/dory_l5_kubo_ando_cert.json`). Layer 5 uses `Hq=24`, `Hkv=8`, `G=3`, `D=128`, `Bc=32`, margin `m=20`, and scale factor `sigma=33.0`. Offline FP64 whitening folds the query and key projections (`fold_nope=true`) across all 8 KV heads with `max_cond_L = 2.7614` (limit `16.0`), inverse residual `4.55e-14`, Riccati residual `1.32e-10`, and inner product error `2.84e-14`.
   At 8K context, live screening matches the `Moissanite-Labs/kernels#49` CUDA reference (`35.27%` per-head / `69.82%` union in Mode A vs `35.22%` / `69.78%`, and `34.94%` / `69.48%` in Mode B vs `34.93%` / `69.58%`).
2. **100% Head-Cluster FP64 Audit and 60 Live GPU Parity Checks** (`data/wdcsd_v5_hetero_certificates.json`). Across all 10 suites (`1,650,744` head-clusters, including non-divisible tails `N=8205` and `512K` contexts), every bound check passes with `0` violations and strictly positive Mode B anchor slack (`+0.05975` on Dory Layer 5, `+1.5709` on 30B+ GQA).
   All 60 live GPU-vs-FP64 checks (`6` Metal kernels across `10` suites) fall in `1.34e-8` to `2.78e-6` (`<= 1e-4`), with zero `0.0` sentinels. Every 64-layer braided overlap run matches its solo GPU output bit for bit (`braid_vs_solo_max_diff = 0.0e+00`).

## Part I: Empirical Hardware Results

### 1. Vectorized Metal Kernels and Real Dory-2.0-4B Layer 5 (8K to 512K)

All quantized Metal kernels use wide vectorized loads over a sequential 8-dimension `INT4-V` nibble layout (`uint2` K / `uint` V in barrier-free `dense_i8k_i4v_flash_gqa`, and 8-lane sub-warps with 128-bit `uint4` K plus 64-bit `uint2` V loads, precomputed `q_dot_mp`, and factored per-block scales in `wdcsd_v5_gx1_union` and `wdcsd_v5_perhead_slc`).

Compared to scalar `int8/int4` unpack (`98.0 GB/s`, `2,056 us` at 128K), vectorized `dense_i8k_i4v_flash_gqa` reaches `217.1` to `229.5 GB/s` (`1.68x` to `1.81x` faster than dense BF16 from 32K to 512K), and vectorized `wdcsd_v5_perhead_slc` reaches `285.7` to `306.1 GB/s`. All `30/30` Dory rows lock `GPUPH P6` (`1295.9` to `1296.0 MHz`), with dense BF16 sustaining `301.7` to `368.1 GB/s`.

| Context `N` | Variant (`mode_b` / `dense`) | `p` / `eff_read` | AMX (us) | Gather (us) | Serial E2E (us) | BW (GB/s) | GFX DCS (MB) | SLC Hit | GPU (mJ) | Whole-SoC (mJ) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 91.2 | 91.2 | 368.1 | 8.2 | 76.6% | 2.66 | 6.00 |
| 8,192 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 98.9 | 98.9 | 127.4 | 0.3 | 98.1% | 2.79 | 4.29 |
| 8,192 | `wdcsd_v5_gx1_union` | 34.9% / 69.5% | 37.2 | 77.0 | 114.2 | 113.7 | 0.2 | 91.6% | 1.62 | 3.90 |
| 8,192 | `wdcsd_v5_perhead_slc` | 34.9% / 104.8% | 37.2 | 60.0 | 97.2 | 219.8 | 0.3 | 95.2% | 1.79 | 4.34 |
| 32,768 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 444.9 | 444.9 | 301.7 | 137.5 | 0.0% | 10.93 | 41.61 |
| 32,768 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 265.0 | 265.0 | 190.2 | 41.2 | 22.8% | 10.26 | 23.85 |
| 32,768 | `wdcsd_v5_gx1_union` | 38.3% / 78.6% | 86.8 | 254.2 | 341.0 | 155.8 | 21.5 | 49.0% | 6.80 | 17.78 |
| 32,768 | `wdcsd_v5_perhead_slc` | 38.3% / 115.0% | 86.8 | 202.5 | 289.3 | 285.7 | 18.8 | 68.1% | 6.46 | 19.24 |
| 131,072 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 1,626.2 | 1,626.2 | 330.1 | 550.1 | 0.0% | 43.90 | 162.81 |
| 131,072 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 928.7 | 928.7 | 217.1 | 205.9 | 0.5% | 39.46 | 97.92 |
| 131,072 | `wdcsd_v5_gx1_union` | 26.5% / 45.5% | 611.6 | 673.7 | 1,285.3 | 136.2 | 100.3 | 0.3% | 18.94 | 86.33 |
| 131,072 | `wdcsd_v5_perhead_slc` | 26.5% / 79.6% | 611.6 | 543.8 | 1,155.4 | 294.8 | 110.1 | 33.5% | 17.64 | 80.46 |
| 262,144 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 3,084.6 | 3,084.6 | 348.1 | 1,082.5 | -0.1% | 81.82 | 299.36 |
| 262,144 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 1,790.2 | 1,790.2 | 225.2 | 408.7 | 0.2% | 77.68 | 179.94 |
| 262,144 | `wdcsd_v5_gx1_union` | 41.2% / 64.6% | 1,264.3 | 1,717.6 | 2,981.9 | 151.7 | 265.5 | -0.2% | 50.56 | 174.62 |
| 262,144 | `wdcsd_v5_perhead_slc` | 41.2% / 123.5% | 1,264.3 | 1,625.0 | 2,889.3 | 305.9 | 387.2 | 16.9% | 51.89 | 190.08 |
| 524,288 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 6,350.3 | 6,350.3 | 338.2 | 2,163.0 | 0.1% | 168.74 | 623.36 |
| 524,288 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 3,514.0 | 3,514.0 | 229.5 | 815.1 | 0.0% | 156.93 | 368.43 |
| 524,288 | `wdcsd_v5_gx1_union` | 29.9% / 48.7% | 2,630.2 | 3,108.5 | 5,738.8 | 126.2 | 400.3 | 0.0% | 77.65 | 296.83 |
| 524,288 | `wdcsd_v5_perhead_slc` | 29.9% / 89.7% | 2,630.2 | 2,948.5 | 5,578.7 | 244.9 | 632.5 | 12.9% | 78.06 | 345.49 |

#### Cross-Silicon Architectural Finding: The 48 MB SLC Cliff and LPDDR5 Energy Split

On an RTX 3080 (`sm_86`, 5 MB L2), per-head gathers spill L2 even at 8K. On M1 Max, hardware counters reveal a clear latency-versus-energy frontier across the 48 MB SLC boundary:

- **Below 48 MB active set (8K to 32K).** The 48 MB SLC deduplicates cross-head reads (`68.1%` to `95.2%` SLC hit). At 32K Mode B, `perhead_slc` cuts DRAM reads to `18.8 MB` (below `gx1_union`'s `21.5 MB`) while running `25%` faster (`202.5 us` vs `254.2 us`).
- **Above 48 MB active set (128K to 512K).** SLC deduplication decays (`33.5%`, `16.9%`, `12.9%`). Vectorized `perhead_slc` stays faster on raw gather (`2,948.5 us` vs `3,108.5 us` at 512K), while `gx1_union` saves `232 MB/layer` of physical LPDDR5 reads (`400.3 MB` vs `632.5 MB`, `5.40x` below dense BF16) and drops whole-SoC energy from `345.5 mJ` to `296.8 mJ` (`2.10x` below dense BF16's `623.4 mJ`, even including `107.6 mJ` of CPU AMX screening).
- **Why GPU-only energy understates dense BF16.** At 512K dense BF16, `GPU Energy` reports `26.1 W` (`168.7 mJ`), whereas `PMVR` (LPDDR5 VRM, `34.1 W`) plus `PHPC - GPU` (memory controller and fabric, `37.9 W`) lift whole-SoC draw to `98.2 W` (`623.4 mJ`). Cutting DRAM traffic shrinks both `PMVR` (`34.1 W` to `19.4 W`) and `PHPC` (`64.0 W` to `41.4 W`).

### 2. 30B+ GQA Geometry on 64 GiB Unified Memory (128K to 512K)

For a 28-layer 30B+ model (`Hq=32`, `Hkv=8`, `G=4`, `D=128`, `sigma=12.0`) at 512K context, a BF16 KV cache requires `56.00 GiB` (overflowing 10 GB and 24 GB discrete GPUs). Stored `INT8-K / INT4-V` plus BF16 centroids and per-cluster scales takes `21.92 GiB` (`21.00 GiB` KV plus `0.92 GiB` centroids and scales), or `25.42 GiB` including the FP32 `+128 B`-padded AMX tables `MuT_pad + AbsMuT_pad` (`3.51 GiB`). All `18/18` rows lock `GPUPH P6` (`1286.5` to `1296.0 MHz`), and dense BF16 sustains `338.4` to `351.9 GB/s`.

| Context `N` | Variant (`mode_b` / `dense`) | `p` / `eff_read` | AMX (us) | Gather (us) | Serial E2E (us) | BW (GB/s) | GFX DCS (MB) | SLC Hit | GPU (mJ) | Whole-SoC (mJ) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 131,072 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 1,586.3 | 1,586.3 | 338.4 | 544.5 | 0.4% | 49.30 | 168.05 |
| 131,072 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 1,168.8 | 1,168.8 | 172.5 | 207.4 | 1.5% | 48.44 | 111.97 |
| 131,072 | `wdcsd_v5_gx1_union` | 3.4% / 13.6% | 485.5 | 216.2 | 701.7 | 127.0 | 3.0 | 75.6% | 4.34 | 25.95 |
| 131,072 | `wdcsd_v5_perhead_slc` | 3.4% / 13.8% | 485.5 | 152.1 | 637.6 | 182.5 | 2.2 | 85.9% | 3.62 | 24.95 |
| 262,144 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 3,051.5 | 3,051.5 | 351.9 | 1,086.8 | 0.2% | 94.67 | 317.40 |
| 262,144 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 2,224.0 | 2,224.0 | 181.3 | 409.6 | 0.2% | 92.10 | 210.89 |
| 262,144 | `wdcsd_v5_gx1_union` | 2.2% / 8.8% | 1,258.1 | 207.8 | 1,465.9 | 170.8 | 13.5 | 63.2% | 4.99 | 57.83 |
| 262,144 | `wdcsd_v5_perhead_slc` | 2.2% / 9.0% | 1,258.1 | 152.1 | 1,410.2 | 237.4 | 11.8 | 72.8% | 4.24 | 56.11 |
| 524,288 | `dense_bf16_flash_gqa` | 100.0% / 100.0% | 0.0 | 6,215.0 | 6,215.0 | 345.5 | 2,167.8 | 0.0% | 191.00 | 644.67 |
| 524,288 | `dense_i8k_i4v_flash_gqa` | 100.0% / 100.0% | 0.0 | 4,442.0 | 4,442.0 | 181.5 | 837.7 | 0.1% | 192.08 | 474.88 |
| 524,288 | `wdcsd_v5_gx1_union` | 2.7% / 9.7% | 2,846.9 | 683.6 | 3,530.5 | 114.5 | 77.7 | 1.4% | 12.23 | 185.81 |
| 524,288 | `wdcsd_v5_perhead_slc` | 2.7% / 11.0% | 2,846.9 | 516.2 | 3,363.1 | 171.0 | 78.7 | 11.2% | 10.41 | 180.31 |

At 128K Mode B, vectorized `perhead_slc` cuts gather latency `10.43x` (`152.1 us`), GPU-only energy `13.6x` (`3.62 mJ`), and full CPU+GPU+DRAM whole-SoC energy `6.74x` (`24.95 mJ` vs `168.05 mJ`, including `17.21 mJ` of AMX screening). At 512K Mode B, `perhead_slc` cuts gather latency `12.04x` (`516.2 us`), DRAM reads `27.5x` (`78.7 MB` vs `2,167.8 MB`), GPU-only energy `18.3x` (`10.41 mJ`), and whole-SoC energy `3.58x` (`180.31 mJ` vs `644.67 mJ`, with `147.96 mJ` spent in the 128 MiB CPU AMX screen).

### 3. True 1:1 Work-Matched 64-Layer Causal Braiding

A 2-slot double-buffered Metal command ring overlaps Layer `L+1` CPU AMX screening with Layer `L` GPU gather while waiting only on `cb[L-2]` before reusing `slot[L mod 2]`. Every overlap group matches 64 screens to 64 gathers with zero output drift (`0.0e+00`) and direct concurrent whole-SoC power measurement (`PHPC + PMVR`).

| Workload | Kernel / Mode | `N` | Solo AMX (ms) | Solo GPU (ms) | Serial 64L (ms) | Braided 64L (ms) | vs Serial | vs Dense BF16 | GPU (mJ/L) | Whole-SoC (mJ/L) | Braided `GPUPH` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dory_l5_real` | `gx1_union` / B | 128K | 31.94 | 45.32 | 170.63 | 55.61 | 3.07x | 1.87x | 17.99 | 62.82 | P6 (`1293 MHz`) |
| `dory_l5_real` | `perhead_slc` / B | 128K | 31.18 | 38.44 | 159.99 | 55.00 | 2.91x | 1.89x | 15.32 | 66.56 | `1138 MHz` |
| `dory_l5_real` | `gx1_union` / B | 256K | 81.14 | 114.36 | 223.61 | 119.82 | 1.87x | 1.65x | 51.49 | 137.77 | P6 (`1296 MHz`) |
| `dory_l5_real` | `perhead_slc` / B | 256K | 80.87 | 106.46 | 215.87 | 118.97 | 1.81x | 1.66x | 52.17 | 168.25 | P6 (`1295 MHz`) |
| `dory_l5_real` | `gx1_union` / B | 512K | 169.12 | 203.29 | 414.10 | 212.12 | 1.95x | 1.92x | 78.12 | 266.56 | P6 (`1295 MHz`) |
| `dory_l5_real` | `perhead_slc` / B | 512K | 168.95 | 190.69 | 402.27 | 209.29 | 1.92x | 1.94x | 79.44 | 303.48 | P6 (`1296 MHz`) |
| `uma30b_g4` | `gx1_union` / B | 128K | 32.56 | 16.44 | 74.23 | 46.07 | 1.61x | 2.20x | 3.08 | 33.93 | CPU-bound (`679 MHz`) |
| `uma30b_g4` | `perhead_slc` / B | 128K | 31.97 | 11.95 | 71.01 | 48.90 | 1.45x | 2.08x | 2.43 | 31.39 | CPU-bound (`425 MHz`) |
| `uma30b_g4` | `perhead_slc` / B | 256K | 82.14 | 12.67 | 144.61 | 94.35 | 1.53x | 2.06x | 3.41 | 74.66 | CPU-bound (`397 MHz`) |
| `uma30b_g4` | `gx1_union` / B | 512K | 174.33 | 48.92 | 349.15 | 189.76 | 1.84x | 2.10x | 8.54 | 158.82 | CPU-bound (`545 MHz`) |
| `uma30b_g4` | `perhead_slc` / B | 512K | 176.85 | 36.41 | 322.07 | 186.69 | 1.73x | 2.13x | 7.18 | 163.26 | CPU-bound (`424 MHz`) |

Three physical effects govern multi-layer braiding (`data/wdcsd_v5_hetero_overlap.csv`):

1. **DVFS collapse prevention under sustained serial execution.** Over sustained 2-second runs at 128K Dory Layer 5, synchronous layer-by-layer waiting (`serial_e2e_1to1`) leaves the GPU idle during every AMX screen, causing macOS to drop GPU clocks from `1296 MHz` to `480` to `522 MHz`. Zero-bubble braiding keeps the GPU at `1138` to `1293 MHz`, yielding `2.91x` to `3.07x` speedup over serial and cutting whole-SoC energy to `62.82 mJ/L` (`gx1_union` / B, `2.59x` below dense BF16's `162.81 mJ/L`).
2. **Cross-engine SLC eviction.** At 128K, `MuT_pad + AbsMuT_pad` (`32 MiB` / `33.8 MB` with `+128 B` padding) stays warm in SLC during `solo_amx_screen` (`5.1` to `7.0 MB/L` CPU DRAM). Concurrent GPU gathers evict those centroids (`19.6` to `20.7 MB/L` on Dory 128K), and on 30B+ 128K Mode B the CPU centroids evict the `27.8 MB` active KV set (`gfx_dcs` rises from `3.8` to `19.3 MB/L`).
   At 256K and 512K, `MuT_pad + AbsMuT_pad` (`64 MiB` / `67.4 MB` and `128 MiB` / `134.5 MB`) streams from DRAM even solo. Braiding hides `89.0%` to `94.8%` of the solo AMX screen on Dory Layer 5 (`266.56 mJ/L` whole-SoC on `gx1_union` / B 512K, `2.34x` below dense BF16).
3. **CPU-bound bottleneck at 512K sparse decode.** On 30B+ 512K Mode B, vectorized GPU gather takes `36.4` to `48.9 ms` across 64 layers while the CPU AMX screen takes `174.3` to `176.9 ms`. GPU clocks step down to `424` to `545 MHz`.
   That lowers GPU-only energy to `7.18 mJ/L` on `perhead_slc` / B (`26.6x` below dense BF16) and `8.54 mJ/L` on `gx1_union` / B (`22.4x` below dense BF16). Whole-SoC energy drops to `158.82 mJ/L` on `gx1_union` / B (`4.06x` below dense BF16) and `163.26 mJ/L` on `perhead_slc` / B (`3.95x` below dense BF16). Offloading 512K centroid screening to the GPU or Neural Engine is the next speedup opportunity.

## Artifact Map and Reproduction

| File | Role |
|---|---|
| `src/prepare_dory_l5_kubo_ando.py` | Reads real Dory-2.0-4B Layer 5 BF16 safetensors directly, computes FP64 Kubo-Ando congruence, exports folded binary (`--out-json`, `--out-bin`) |
| `src/wdcsd_v5_hetero.mm` | Vectorized Metal shaders (`dense_bf16`, `dense_i8k_i4v`, `gx1_union`, `perhead_slc`, `stage2`), `+128 B` 8P->2P-AMX screener, FP64 auditor, Tick-2 SMC + `IOReport` runner |
| `Makefile` | Portable optional `SENSE_DIR` build (`-DHAVE_M1MAX_SENSE=1` live counters or `-DHAVE_M1MAX_SENSE=0` standalone fallback, `-Wall -Wextra -Werror` zero warnings) |
| `verify_wdcsd_v5_hetero.py` | Pure-stdlib verifier for all JSON/CSV receipts, energy rails, 60 live GPU checks, and hygiene rules |
| `r4.sh` | Runs 3-mode isolated Python parity (`-I -B`, `-I -O -B`, `-I -B -W error`) and checks `SHA256SUMS` |
| `data/dory_l5_kubo_ando_cert.json` | Offline FP64 Kubo-Ando residuals and 8K live screening receipt |
| `data/wdcsd_v5_hetero_certificates.json` | 10-suite, `1,650,744`-head-cluster FP64 audit and 60 live GPU-vs-FP64 parity measurements |
| `data/wdcsd_v5_hetero_dory_l5.csv` | Real Dory-2.0-4B Layer 5 telemetry (30 rows, 8K to 512K) |
| `data/wdcsd_v5_hetero_uma30b.csv` | 30B+ GQA 64 GiB UMA telemetry (18 rows, 128K to 512K) |
| `data/wdcsd_v5_hetero_overlap.csv` | 64-layer 1:1 causal overlap telemetry (72 rows, 18 groups) |
| `SHA256SUMS` | SHA-256 digest manifest covering all 11 source, script, documentation, and data files |

To build standalone (no external `sense` checkout required) or with live hardware counters, prepare weights, run, and verify:

```bash
# Standalone fallback build (-DHAVE_M1MAX_SENSE=0, full FP64 audit + Metal parity + CNTVCT timings)
make SENSE_DIR=/nonexistent build
../bin/wdcsd_v5_hetero ../bin/dory_l5_real_inputs.bin data selftest

# Full live hardware telemetry build (auto-detects m1max_sense_helper or pass SENSE_DIR=...)
make SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper build
make prepare
../bin/wdcsd_v5_hetero ../bin/dory_l5_real_inputs.bin data all
./r4.sh
```
