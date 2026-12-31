# HouseholderDelta (C = 32 FP32 WY) M1 Max Parity Study

This study tests the chunked `C = 32` FP32 `HouseholderDelta` WY recurrence across Apple M1 Max P-AMX, Metal `simdgroup_float8x8`, and scalar `fmaf()`. Stage 1 (`32 x 32` decayed Gram and lower-triangular solve) runs on `+128 B`-padded P-core AMX units, and Stage 2 (state update and readout matmuls) runs on the 32-core Metal GPU. The suite measures bit parity, near-zero decay flushing, and overlapped throughput with unprivileged `V020` hardware counters for cross-silicon checking against `sm_86` FP32 kernels.

## Hardware and Method

All live measurements ran on an Apple M1 Max (`MacBookPro18,2`, 64 GB unified memory, 8P + 2E cores, 32-core Metal GPU, 2 P-cluster AMX units, macOS 27.2.1, AC power) under an exclusive host lock. Source compiles cleanly with `make -C src` (`clang++ -std=c++17 -O2 -mcpu=apple-m1 -fobjc-arc -Wall -Wextra -Werror`) on any standalone checkout using `-DHAVE_M1MAX_SENSE=0`. Pass `make -C src SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper` to enable live `V020` `IOReport` counters (`AMC Stats`, `GPU Energy`, and `GPUPH` clock lock).

Stage 1 forms cumulative log-decay `G_i = sum_{r=0..i} g_r`, computes the `32 x 32` Gram matrix `K @ K^T` on `+128 B`-padded `cblas_sgemm` (`V008`) with distinct `A != B` buffers, solves unit-lower-triangular `(I + L) T = diag(beta)` with `L_{i,j} = beta_i * exp(G_i - G_j) * (k_i^T k_j)` (`i > j`) via `fmaf()` forward substitution, and forms `W_c = T (diag(exp(G)) K)` and `U_c = T V`. Stage 2 computes `U_new = U_c - W_c S_0`, `S_next = exp(G_31) S_0 + (diag(exp(G_31 - G)) K)^T U_new`, and `O_c = (diag(exp(G)) Q) S_0 + tril((Q K^T) * Gamma) U_new` on pipelined Metal `simdgroup_float8x8` tiles with sequential `k = 0, 8, 16, ...` accumulation (`V017`).

## Cross-Engine Parity (Part E)

Six deterministic regimes cover contraction (`beta in (0, 1]`), full reflection (`beta in (0.5, 2.0]`), double-Householder Lipschitz `0.75` (`beta = 1.5, g = ln(0.75)/2`), rank-4 linearly dependent keys, and `128 x 128` general state tensors (`data/householder_wy_parity.csv`).

| Regime | Shape (`Dk x Dv`) | WY vs FP64 `S_next` / `O_c` | AMX (`A != B`) vs `fmaf` (`S_next` / `O_c`) | Pure Metal Stage 2 vs `fmaf` (`S_next` / `O_c`) | Hetero (AMX S1 + Metal S2 shared `expf`) vs `fmaf` |
|---|---|---|---|---|---|
| `dory_beta01` | `64 x 32` | `4.59e-8` / `3.24e-8` | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) |
| `householder_beta02` | `64 x 32` | `5.12e-8` / `2.33e-8` | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) |
| `double_hh_lip075` | `64 x 32` | `5.47e-7` / `3.29e-8` | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) |
| `rank_deficient_k` | `64 x 32` | `1.12e-7` / `5.54e-8` | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) |
| `gen128_beta01` | `128 x 128` | `5.81e-8` / `3.46e-8` | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) |
| `gen128_beta02` | `128 x 128` | `1.45e-7` / `2.87e-8` | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) | `0` / `0` bit diffs (`0` ULP) |

- **Bit-exact triple-engine parity on all six regimes:** CPU `fmaf()`, `+128 B`-padded P-AMX, and Metal `simdgroup_float8x8` match bit-for-bit (`0` bit diffs, `0` ULP) on `T, W_c, U_c, U_new, S_next`, and `O_c` across both `64 x 32` and `128 x 128` when Stage 1 shares its 32-element CPU `expf(G)` table with Metal.
- **Accelerate `A == B` `SSYRK` alias trap at `K > 64`:** Passing the same pointer for `A` and `B` in `cblas_sgemm(NoTrans, Trans, ...)` triggers Accelerate's internal `SSYRK` reduction path above `K = 64`, creating `423–444` diffs in `T` and `6,360–10,889` diffs in `S_next` (`amx_ssyrk_alias_trap_vs_fmaf` rows in `data/householder_wy_parity.csv`). Copying `K_pad` into a distinct `K_pad_b` buffer (`A != B`) forces the standard `SGEMM` path and restores `0 / 16,384` bit-exact parity at `128 x 128`.
- **Metal `precise::exp` transcendental drift:** Recomputing `precise::exp(G)` inside the Metal shader creates `335–1,593` bit diffs on `O_c` (`max_abs <= 2.24e-8`) relative to ARM64 libm `expf()` even far from subnormals (`g = -20` alone produces `1,869 / 2,048` diffs). Passing the 32-scalar `expf` table from Stage 1 avoids transcendental drift completely.

## Metal FP32 DAZ/FTZ Near-Zero Decay Audit (Part E)

Apple7 Metal GPU forces FP32 subnormal inputs and outputs to zero (`DAZ = ON`, `FTZ = ON`), while ARM64 CPU and P-AMX keep `FPCR.FZ = 0`. Across all `110` rows of `data/householder_daz_ftz_audit.csv`, P-AMX matches CPU `fmaf()` with `0` bit diffs down to `g = -120`. Metal `simdgroup_float8x8` diverges much earlier than `exp(-87.3365) = 2^-126` because intermediate entries in `W_c = T diag(exp(G)) K` and products inside `W_c S_0` enter the subnormal range first.

| Cumulative `G_31` | `exp(G_31)` hex | Unit state `V=0` (`S` diffs / max ULP / max rel) | Large state `1e6` (`S` diffs / zero-flushes / max rel) | Small state `1e-4` (`S` diffs / max ULP / zero-flushes) |
|---|---|---|---|---|
| `-60.0` | `0x142d70c9` | `0` / `0` / `0.00e+00` | `0` / `0` / `0.00e+00` | `0` / `0` / `0` |
| `-65.0` | `0x109595c7` | `0` / `0` / `0.00e+00` | `0` / `0` / `0.00e+00` | `54` / `160` / `0` |
| `-70.0` | `0x0d0102bf` | `7` / `4` / `3.05e-07` | `0` / `0` / `0.00e+00` | `2048` / `4,757,724` / `2` |
| `-75.0` | `0x095e884f` | `673` / `4,736` / `3.81e-04` | `555` / `0` / `4.24e-05` | `2048` / `40,556,664` / `164` |
| `-80.0` | `0x05bfecba` | `2048` / `5,460,120` / `1.00e+00` | `2046` / `0` / `4.28e-01` | `2048` / `1,938,394` / `2048` |
| `-85.0` | `0x022586e0` | `2048` / `38,610,081` / `9.97e+02` | `2048` / `0` / `1.51e+03` | `2048` / `13,059` / `2048` |
| `-87.3365` | `0x00800166` | `2048` / `9,116,820` / `2.15e+00` | `2048` / `0` / `9.95e+02` | `2047` / `1,263` / `2047` |
| `-88.0` | `0x0041edc4` | `2048` / `6,502,605` / `1.00e+00` | `2048` / `2048` / `1.00e+00` | `2044` / `653` / `2042` |
| `-103.28` | `0x00000001` | `1371` / `2` / `1.00e+00` | `2048` / `2048` / `1.00e+00` | `1076` / `0` / `0` |

- **DAZ normal-output erasure:** At `G_31 = -85.0` (`exp(-85) = 1.22e-37`, still normal FP32), `W_c` coordinates fall below `2^-126` and `DAZ = ON` erases the reflection update `K_dec^T U_new`, causing up to `1,509x` relative error on normal `~1e-31` outputs. At `G_31 = -88.0`, `exp(-88)` becomes subnormal and `DAZ = ON` flushes all `2,048 / 2,048` normal `~1e-32` outputs (`||S_0|| = 1e6`) straight to `0.0f`.
- **Safe log-decay clamp floor:** Clamping cumulative chunk log-decay to `G_31 >= -60.0` (per-token `g_t >= -1.875` at `C = 32`) guarantees `0` bit diffs across all tested state scales `[1e-4, 1e6]`. For unit-or-larger states (`||S_0|| >= 1.0`), `G_31 >= -65.0` achieves `0` bit diffs. Naive clamping at `-87.3365` fails by `995x`.

## Overlapped Heterogeneous Performance and V020 Telemetry (Part I)

Measured across `B = 12,288` chunks (`Dory-2.0-4B` `Hv = 96, 64 x 32, T = 4,096`) and `B = 4,096` chunks (`Hv = 32, 128 x 128, T = 4,096`) in `data/householder_wy_perf_v020.csv`. Scope boundary (`SimplifiedModelScope`): Stage 2 dispatches `B` independent parallel chunks per wave (measuring batched throughput rather than a 128-step sequential state recurrence chain per head). Every `Physical DRAM` figure is `RD + WR` reconciled directly from the `IOReport` DCS byte counters in the CSV.

| Config | Mode | S1 / S2 chunks | Wall (ms) | `us / chunk` | Eff. TFLOPS | Physical DRAM (GB/s) | GPU `tok / J` | `GPUPH` MHz (duty, `P6` lock) |
|---|---|---|---|---|---|---|---|---|
| `dory_64x32` | `stage1_2p_amx_solo` | `36,864` / `0` | `254.24` | `6.90` | `0.05` | `25.39` (`CPU DCS`) | n/a | idle |
| `dory_64x32` | `stage1_8p_amx_solo` | `147,456` / `0` | `308.28` | `2.09` | `0.16` | `36.41` (`CPU DCS`) | n/a | idle |
| `dory_64x32` | `stage2_metal_p6_solo` | `0` / `270,336` | `236.79` | `0.88` | `0.67` | `99.02` (`GFX DCS`) | `1,655,842` | `1295.4` (`0.99`, `lock=1`) |
| `dory_64x32` | `braided_1to1_8pamx_metal` | `147,456` / `147,456` | `383.78` | `2.60` | `0.36` | `65.48` (`TOT DCS`) | `1,984,848` | `1061.9` (`0.58`, `lock=0`) |
| `dory_64x32` | `concurrent_hw_noninterference_p6` | `36,864` / `270,336` | `237.90` | `0.88` | `0.72` | `117.91` (`TOT DCS`) | `1,701,852` | `1290.0` (`1.00`, `lock=1`) |
| `gen_128x128` | `stage1_2p_amx_solo` | `12,288` / `0` | `115.86` | `9.43` | `0.09` | `26.84` (`CPU DCS`) | n/a | idle |
| `gen_128x128` | `stage1_8p_amx_solo` | `49,152` / `0` | `147.11` | `2.99` | `0.27` | `41.85` (`CPU DCS`) | n/a | idle |
| `gen_128x128` | `stage2_metal_p6_solo` | `0` / `49,152` | `203.75` | `4.15` | `0.89` | `91.85` (`GFX DCS`) | `329,955` | `1295.4` (`0.99`, `lock=1`) |
| `gen_128x128` | `braided_1to1_8pamx_metal` | `49,152` / `49,152` | `225.59` | `4.59` | `0.97` | `112.64` (`TOT DCS`) | `320,773` | `1295.2` (`0.93`, `lock=1`) |
| `gen_128x128` | `concurrent_hw_noninterference_p6` | `12,288` / `49,152` | `205.80` | `4.19` | `0.92` | `106.00` (`TOT DCS`) | `330,250` | `1295.4` (`1.00`, `lock=1`) |

- **Exact 1:1 causal braiding roofline (`braided_1to1_8pamx_metal`):** Scaling Stage 1 from `2P` to `8P` (all eight Firestorm cores sharing two P-AMX units) speeds up Stage 1 by `3.30x` (`6.90` to `2.09 us/chk`) on `dory_64x32` and `3.15x` (`9.43` to `2.99 us/chk`) on `gen_128x128`. On `gen_128x128`, Stage 1 (`2.99 us/chk`) finishes ahead of Metal Stage 2 (`4.15 us/chk`), so a 12-wave causal ping-pong pipeline completes `49,152` matched chunks in `225.59 ms` vs `350.86 ms` serial (`1.56x` speedup, hiding `85.2%` of total Stage 1 time including the wave-0 prologue) while keeping `GPUPH` locked at `1295.2 MHz` (`duty = 0.93`, `lock = 1`) and cutting CPU DRAM writes from `2,127 MB` to `973 MB`.
- **Small-head Stage-1 bound (`dory_64x32`):** At `64 x 32`, even 8P-AMX Stage 1 (`2.09 us/chk`, dominated by scalar `expf()` and the `32 x 32` forward substitution) runs `2.39x` slower than Metal Stage 2 (`0.88 us/chk`). The 12-wave causal 1:1 pipeline completes `147,456` matched chunks in `383.78 ms` vs `437.44 ms` serial (`1.14x` speedup), leaving the GPU at `57.5%` duty (`1061.9 MHz`, `lock = 0`) while waiting on CPU Stage 1.
- **Hardware non-interference (`concurrent_hw_noninterference_p6`):** Running 3 waves of `2P-AMX` Stage 1 underneath sustained P6-locked Metal Stage 2 adds only `+1.11 ms` (`+0.47%`) on `dory_64x32` and `+2.05 ms` (`+1.0%`) on `gen_128x128` while holding `GPUPH` locked at `1290–1295 MHz` (`lock = 1`).

## Deterministic Test Vectors and Verification

`data/householder_wy_sm86_vectors.json` exports deterministic seeds, identical raw little-endian FP32 SHA-256 hashes across CPU, P-AMX, and Metal for all six regimes, and full IEEE-754 hex tensors (`Q, K, V, S_0, g, beta, T, W_c, U_c, U_new, S_next, O_c`) for `dory_beta01` and `double_hh_lip075`.

Run `./r4.sh` to execute `verify_householder_wy.py` across `-I -B`, `-I -O -B`, and `-I -B -W error` (recomputing the FP64 token-by-token vs chunk-WY identity to `< 1e-13`, checking `6/6` zero-bit-diff parity, `DAZ/FTZ` gates, `1:1` braiding overlap, DRAM reconciliation, and `SHA256SUMS`).
