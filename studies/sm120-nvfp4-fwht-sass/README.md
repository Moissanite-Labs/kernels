# Blackwell `sm_120a` NVFP4 + Mean-Centred FWHT & SASS/FMA Differential Audit

Block-16 NVFP4 (`E2M1` payloads with `UE4M3` block scales) places every coordinate inside a narrow floating-point grid whose maximum step spans `[4.0, 6.0]`, so a single DC offset or heavy-tailed channel outlier inflates the block's shared scale and drags the remaining fifteen coordinates toward zero. Wrapping each block in an orthogonal Fast Walsh–Hadamard Transform (`FWHT_16` or `FWHT_64`) can pull that scale back down, yet the transform only helps when the block mean is removed first, and on a logarithmic grid rather than uniform INT4 it can still hurt isolated 1-sparse spikes. This study measures both sides directly on live Blackwell `sm_120a` silicon using root Nsight Compute (`ncu`), `cuobjdump --dump-sass`, and 10 Hz board-level NVML telemetry, and pairs that hardware profile with a 12,000-case differential compiler audit exposing which exact `sm_120a` SASS rewrites (`FFMA`, `DFMA`, and unrefined `MUFU.RCP`) cause silent sign flips across FP32, FP64, FP16, BF16, and NVFP4.

## Hardware & Toolchain

All live GPU receipts were collected on a single `NVIDIA RTX PRO 4500 Blackwell Server Edition` (`sm_120a`, 82 SMs, 32,623 MiB GDDR7 ECC, 165.00 W board power limit, 2,415 MHz max SM clock, 12,501 MHz memory clock) under Linux kernel `6.8.0-1073-aws` with:

| Component | Version |
| :--- | :--- |
| NVIDIA Driver | `595.112.13` |
| CUDA Toolkit / `nvcc` | `13.2` (`V13.2.51`, target `sm_120a`, PTX 9.2) |
| `cuobjdump` | `13.2` (`V13.2.86`) |
| Nsight Compute (`ncu`) | `2026.1.0.0` (root hardware performance counters) |
| Host C11 Reference Compiler | `gcc 11.4.0` (`-O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror`) |

Native `sm_120a` FP4/FP8 conversion SASS (`F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C`, `F2FP.F16.E2M1.UNPACK_B`, `F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C`, `F2FP.F16.E4M3.UNPACK_B`) was verified bit-for-bit against software IEEE/E2M1 and UE4M3 encoders in `k_verify_hw_fp4_fp8_codecs` with **0 / 16 FP4 mismatches and 0 FP8 mismatches**.

---

## Study A: Block-16 NVFP4 + Mean-Centred `FWHT_16` / `FWHT_64`

### Zero-Spill Warp-Shuffle `ncu` & SASS Transform Tax

Because the first Walsh–Hadamard coordinate satisfies $(H_B x)_0 = \sqrt{B}\,\mu_B$ (so $(H_{16} x)_0 = 4\mu_{16}$ and $(H_{64} x)_0 = 8\mu_{64}$), mean-centring does not require a separate pre-pass reduction before the butterfly: running the butterfly first, reading out $\mu_B = (H_B x)_0 / \sqrt{B}$, and zeroing lane `0` before quantisation produces the exact centred Hadamard spectrum while saving three warp shuffles and one register per thread relative to pre-centring (`k_nvfp4_quant_fwht16_mc_pre`).

Timed over `8,192 x 4,096` activations (`33,554,432` FP32 elements per call, `>= 11,393` iterations per phase after a 2.0 s steady-state GPU warmup so every quantisation phase sits at the 165 W board power limit):

| Kernel (`sm_120a`) | Regs | Static SMEM | Spills (`LDL`/`STL`) | SASS Insts | `SHFL.BFLY` | `ncu` Active Warps | `ncu` DRAM SOL | `ncu` L2 SOL | Wall Time (ms) | Eff. BW (GB/s) | Steady NVML Power (W, `n`) | Board Energy ($\mu\mathrm{J}/\mathrm{tok}$) | Energy Tax vs Plain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k_nvfp4_quant_plain` | 17 | 0 B | 0 / 0 | 128 | 3 | 83.50% | 93.39% | 31.77% | `0.2047` | `747.9` | `164.97` (`25`) | `4.122` | `0.00%` |
| `k_nvfp4_quant_fwht16_uncentered` | 17 | 0 B | 0 / 0 | 151 | 9 | 84.32% | 93.02% | 31.94% | `0.2052` | `746.1` | `165.00` (`25`) | `4.133` | `+0.26%` |
| `k_nvfp4_quant_fwht16_mc_pre` | 18 | 0 B | 0 / 0 | 165 | 12 | 84.33% | 92.69% | 31.66% | `0.2193` | `736.5` | `165.01` (`25`) | `4.417` | `+7.15%` |
| `k_nvfp4_quant_fwht16_mc_fused` | 17 | 0 B | 0 / 0 | 156 | 9 | 83.98% | 93.07% | 31.48% | `0.2169` | `744.4` | `165.03` (`24`) | `4.370` | `+6.03%` |
| `k_nvfp4_quant_fwht64_mc_fused` | 18 | 0 B | 0 / 0 | 171 | 13 | 85.00% | 92.83% | 32.32% | `0.2145` | `723.4` | `165.01` (`25`) | `4.321` | `+4.83%` |

Every one of the eleven `ncu`-profiled kernels (`5` quantisers, `5` WMMA GEMM paths, and the hardware codec check) executes with **0 local-memory spill loads and 0 spill stores** (`l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum == 0`, `st.sum == 0`). At `93%` DRAM speed-of-light, the uncentred `FWHT_16` butterfly hides almost entirely behind GDDR7 bandwidth (`+0.24%` wall time, `+0.26%` board energy). The fused mean-centred paths pay only the extra global write of the FP32 block mean $\mu_B$, which is why 64-element centring (`+4.81%` wall time / `+4.83%` energy) is cheaper than 16-element centring (`+5.99%` wall time / `+6.03%` energy): it writes 4× fewer block means to DRAM.

For the accompanying standalone WMMA GEMM microbenchmarks (`2048 x 2048 x 2048`, `17.18` GFLOPs per launch; unpack-to-FP16 WMMA reference rather than `tcgen05` block-scaled MMA), all GEMM kernels also compile spill-free (`44–48` registers, `0` spills): `gemm_bf16_wmma` (`0.711 ms`, `24.15 TFLOP/s`, `129.43 W`), `gemm_fp16_wmma` (`0.715 ms`, `24.04 TFLOP/s`, `133.18 W`), `gemm_nvfp4_wmma_plain` (`1.528 ms`, `11.24 TFLOP/s`, `165.11 W`), `gemm_nvfp4_wmma_mc64` (`2.342 ms`, `7.34 TFLOP/s`, `165.07 W`), and `gemm_nvfp4_wmma_mc16` (`3.168 ms`, `5.42 TFLOP/s`, `164.98 W`). Adding the rank-1 mean correction term $B\,\mu_x \mu_w$ inside the software WMMA inner loop is therefore 1.53×–2.07× slower when left unfused per block-16 tile; keeping $\mu_B$ at block-64 granularity or folding it into a separate rank-1 epilogue avoids touching the tensor-core inner loop.

### Wilkinson Tube Contraction ($\Phi_{16}$), RMS Stratification, and the Logarithmic-Grid Obstruction

For each 16-element block $x \in \mathbb{R}^{16}$, the peak-to-RMS inflation factor $\Phi_{16}(x) = 4\|x\|_\infty / \|x\|_2 \in [1, 4]$ measures how severely one coordinate dominates the block scale. Accuracy was evaluated across `M = 4096, K = 1024, N = 128` (`262,144` NVFP4 blocks per distribution) against an FP64 reference GEMM, stratifying rows by whether the top-2 logit gap falls inside the isotropic RMS Wilkinson tube $T_{\mathrm{RMS}} = \varepsilon_{\mathrm{NVFP4}}\,\|x\|_2\,\|w_{(1)} - w_{(2)}\|_2 / \sqrt{K}$ with $\varepsilon_{\mathrm{NVFP4}} = 1/12$:

| Distribution (Kurtosis) | Method | Mean $\Phi_{16}$ (`p99`) | Recon Rel-$L_2$ | Logit Rel-$L_2$ | Argmax Flips (`/4096`) | Inside $T_{\mathrm{RMS}}$ Flip Rate | Outside $T_{\mathrm{RMS}}$ Flip Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`multi_outlier_llm_real`** (`26.89`, DC `+3.0` + 2 random `±25` outliers/64 ch) | Plain NVFP4 | `2.480` (`3.747`) | `0.0913` | `0.1323` | `717` (`17.50%`) | `45.11%` (`470/1042`) | `8.09%` (`247/3054`) |
| | `FWHT_16` uncentred | `2.854` (`3.902`) | `0.0976` | `0.1375` | `715` (`17.46%`) | `45.11%` (`470/1042`) | `8.02%` (`245/3054`) |
| | **`FWHT_16` MC fused** | **`1.802`** (`2.815`) | `0.0885` | **`0.1176`** | **`657`** (`16.04%`) | **`42.23%`** (`440/1042`) | `7.11%` (`217/3054`) |
| | **`FWHT_64` MC fused** | **`1.793`** (**`2.279`**) | **`0.0875`** | `0.1181` | `677` (`16.53%`) | `46.74%` (`487/1042`) | **`6.22%`** (`190/3054`) |
| **`attention_sink_dc_biased`** (`13.66`, DC + spike) | Plain NVFP4 | `3.621` (`3.719`) | `0.0896` | `0.1312` | `557` (`13.60%`) | `41.22%` (`434/1053`) | `4.04%` (`123/3043`) |
| | `FWHT_16` uncentred | `2.502` (`2.691`) | **`0.0749`** | `0.1230` | `541` (`13.21%`) | `42.83%` (`451/1053`) | **`2.96%`** (`90/3043`) |
| | **`FWHT_16` MC fused** | **`1.262`** (`1.442`) | `0.0925` | **`0.1184`** | **`533`** (`13.01%`) | **`38.84%`** (`409/1053`) | `4.07%` (`124/3043`) |
| **`powerlaw_pareto_signed`** (`758.90`, zero-mean) | Plain NVFP4 | `2.864` (`3.954`) | **`0.0813`** | **`0.1252`** | `824` (`20.12%`) | `47.80%` (`521/1090`) | `10.08%` (`303/3006`) |
| | `FWHT_16` MC fused | `1.962` (`2.751`) | `0.0976` | `0.1344` | `769` (`18.77%`) | `46.70%` (`509/1090`) | `8.65%` (`260/3006`) |
| | `FWHT_64` MC fused | `2.001` (`2.817`) | `0.1008` | `0.1382` | **`757`** (`18.48%`) | `46.79%` (`510/1090`) | **`8.22%`** (`247/3006`) |
| **`student_t3_heavy`** (`142.32`, zero-mean) | Plain NVFP4 | `2.528` (`3.816`) | **`0.0904`** | **`0.1311`** | `763` (`18.63%`) | `46.86%` (`508/1084`) | `8.47%` (`255/3012`) |
| | `FWHT_16` MC fused | `2.071` (`2.914`) | `0.0947` | `0.1320` | **`722`** (`17.63%`) | `45.57%` (`494/1084`) | **`7.57%`** (`228/3012`) |
| **`laplace_heavy`** (`6.04`, zero-mean) | Plain NVFP4 | `2.445` (`3.528`) | `0.0926` | `0.1327` | `752` (`18.36%`) | `47.90%` (`512/1069`) | `7.93%` (`240/3027`) |
| | `FWHT_16` MC fused | `2.098` (`2.912`) | **`0.0923`** | **`0.1304`** | **`742`** (`18.12%`) | `47.33%` (`506/1069`) | **`7.80%`** (`236/3027`) |
| **`gaussian_null`** (`3.00`, zero-mean) | Plain NVFP4 | `2.109` (`2.973`) | `0.0951` | `0.1342` | `786` (`19.19%`) | `46.17%` (`530/1148`) | `8.68%` (`256/2948`) |
| | `FWHT_16` MC fused | `2.154` (`3.033`) | **`0.0913`** | **`0.1297`** | **`763`** (`18.63%`) | `46.08%` (`529/1148`) | **`7.94%`** (`234/2948`) |
| **`attention_sink_spike`** *(obstruction: 1-sparse, zero DC, `30 e_k + N(0,1)`)* | Plain NVFP4 | `3.967` (`3.989`) | **`0.0922`** | **`0.1324`** | **`734`** (`17.92%`) | **`45.50%`** (`490/1077`) | **`8.08%`** (`244/3019`) |
| | `FWHT_16` uncentred | `1.225` (`1.399`) | `0.1176` | `0.1508` | `887` (`21.66%`) | `51.44%` (`554/1077`) | `11.03%` (`333/3019`) |
| | `FWHT_16` MC fused | `1.262` (`1.442`) | `0.1134` | `0.1456` | `861` (`21.02%`) | `50.42%` (`543/1077`) | `10.53%` (`318/3019`) |

Three empirical findings stand out:

1. **Uncentred `FWHT_16` actively fails on realistic DC-biased activations (`multi_outlier_llm_real`).** Because the DC offset piles into $(H_{16} x)_0 = 4\mu$, uncentred `FWHT_16` *inflates* $\Phi_{16}$ from `2.480` to `2.854` (`p50: 2.056 -> 3.399`) and worsens both reconstruction (`0.0913 -> 0.0976`) and logit error (`0.1323 -> 0.1375`). Removing the DC mode via fused mean-centring reverses every metric at once: $\Phi_{16}$ drops `2.480 -> 1.802` (`1.793` with `FWHT_64`, `p99: 3.747 -> 2.279`), logit relative $L_2$ drops `11.1%` (`0.1323 -> 0.1176`), and argmax flips fall `8.4%` (`717 -> 657`).
2. **The isotropic RMS Wilkinson tube concentrates flips by 5×–10× across all seven distributions.** Rows inside $T_{\mathrm{RMS}}$ flip at `38.8%–51.4%` versus `3.0%–11.0%` outside (and BF16 WMMA has `0` flips outside $T_{\mathrm{RMS}}$ across all seven distributions).
3. **Honest obstruction: $\Phi_{16}$ contraction does not imply lower MSE on a logarithmic FP4 grid for 1-sparse zero-DC spikes.** On `attention_sink_spike`, `FWHT_16` contracts $\Phi_{16}$ from `3.967` to `1.262`, yet plain NVFP4 beats every Hadamard variant on both reconstruction (`0.0922` vs `0.1134`) and argmax flips (`734` vs `861`). The mechanism is specific to floating-point E2M1 (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`): in plain NVFP4, one dominant coordinate snaps straight onto the exact top grid point `6.0 * s` with near-zero relative error while the smaller entries land on denser sub-steps (`0.5, 1.0, 1.5`), whereas Hadamard spreading flattens all 16 entries into the coarsest `[4.0, 6.0]` interval (a `33%` quantisation gap). Periodic spikes spaced every 16 channels also constructively alias under `H_64` (`p99` $\Phi_{16}$ rises from `1.442` under `FWHT_16` to `2.827` under `FWHT_64`).

---

## Study B: 12,000-Case `sm_120a` Compiler SASS/FMA Equivalence & Silent Sign-Flip Audit

A standalone C11 oracle (`oracle/cpu_exact_oracle.c`, exact `__int128` integer arithmetic plus strict `-ffp-contract=off` IEEE-754 evaluation with `volatile` barriers) was compared across 12,000 adversarial cliff cases against four `nvcc 13.2` compilations targeting `sm_120a`:

- `strict_nofma_O0`: `nvcc -O0 -fmad=false`
- `default_fma_O3`: `nvcc -O3 -fmad=true` (compiler default)
- `fastmath_O3`: `nvcc -O3 --use_fast_math`
- `lowprec_hw`: `nvcc -O3` hardware `FP16`, `BF16`, and `NVFP4` (`F2FP` E2M1) evaluations

### Cross-Architecture Parity & Per-Family Breakdown

Between the CPU strict IEEE-754 reference and GPU `strict_nofma_O0`, **0 / 12,000 cases disagree on sign** (`0` opposite-sign flips, `0` zero-collapse differences). Enabling default `-O3 -fmad=true` introduces **4,435 sign divergences** against `strict_nofma_O0` (`659` direct opposite-sign flips between GPU binaries) and drives total opposite-sign flips against the exact `__int128` oracle from **1,067 to 2,760**:

| Family (`n`) | Exact Expression / Cliff | `strict_nofma_O0` (`FMUL+FADD` / `DMUL+DADD`) | `default_fma_O3` (`FFMA` / `DFMA`) | `fastmath_O3` (`MUFU.RCP` / `.FTZ`) | Low-Precision HW (`FP16` / `BF16` / `NVFP4`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `schur_fp32` (`2,000`) | $ad - bc$ near $2^{28}$ | `0` flips, `1,686` zeros, **`0` antisym viol.** | **`766` flips**, `923` total, **`1,805` (90.25%) antisym viol.** | `766` flips, `1,805` antisym viol. | `900` / `848` / `674` flips |
| `schur_fp64` (`2,000`) | $ad - bc$ near $2^{56}$ (FP64!) | `0` flips, `1,575` zeros, **`0` antisym viol.** | **`637` flips**, `861` total, **`1,725` (86.25%) antisym viol.** | `637` flips, `1,725` antisym viol. | — |
| `kuramoto_fp32` (`1,500`) | $K^2 - (\omega_1 - \omega_2)^2 - c_0$ | `661` flips, `751` total | `570` flips, `750` total (`375` diverge vs strict) | `570` flips, `750` total | — |
| `orbital_fp32` (`1,500`) | $L^2/(2r^2) - \mu/r - E_0$ | `218` flips, `540` total (`99` insts) | `225` flips, `520` total (`98` insts) | **`244` flips**, `517` total (`33` insts, `194` diverge vs default) | — |
| `fwht16_uncentered` (`3,000`) | DC $C = 2^{23} + 16k \approx 8.39\times 10^6$ (`16C ≈ 1.34×10^8` sum) + `±1` Walsh probe | `1,400` zeros, `0` flips | `1,400` zeros, `0` flips | `1,400` zeros, `0` flips | `3,000` / `3,000` / `2,937` (`68` flips) |
| **`fwht16_mc`** (`3,000`) | Same input after block mean subtraction | **`0 / 3,000` errors** | **`0 / 3,000` errors** | **`0 / 3,000` errors** | **`0` / `0` / `0` errors across all 3** |
| `dot_margin_fp32` (`2,000`) | $\langle x, w_1\rangle - \langle x, w_2\rangle$ (`K=16`) | `188` flips (`32 FMUL + 33 FADD`) | **`562` flips + `125` zeros = `687` (`3.65×`)** (`32 FFMA + 1 FADD`) | `562` flips, `687` total | `2,000` / `1,969` / `1,188` (`1,125` flips) |

### Verbatim `sm_120a` SASS Witnesses

1. **Asymmetric FMA contraction breaks determinant antisymmetry in both FP32 and FP64.**
   In `k_schur_fp32` and `k_schur_fp64`, `strict_nofma_O0` rounds both products before subtracting:
   ```text
   /* strict_nofma_O0 :: k_schur_fp64 */
   /*0170*/  DMUL R12, R4, R6 ;       /* round(b*c) */
   /*01c0*/  DMUL R10, R2, R8 ;       /* round(a*d) */
   /*0210*/  DADD R10, R10, -R12 ;    /* round(a*d) - round(b*c): 0 flips, 0 antisym violations */

   /* default_fma_O3 :: k_schur_fp64 */
   /*0170*/  DMUL R10, R4, R6 ;       /* round(b*c) */
   /*01c0*/  DFMA R10, R2, R8, -R10 ; /* exact(a*d) - round(b*c): 637 flips, 1,725/2,000 antisym violations */
   ```
   Because `b*c` is rounded while `a*d` stays unrounded inside `DFMA` (or `FFMA`), swapping `(a,b,c,d)` with `(b,a,d,c)` rounds the *opposite* product and returns the same sign twice:
   - **FP32 witness (`case 2`):** $(a,b,c,d) = (16391, 16390, 16394, 16393)$, exact $ad - bc = +3$; `default_fma_O3` computes `ad - bc = -1.0f` (`0xbf800000`) and `bc - ad = -4.0f` (both negative).
   - **FP64 witness (`case 1`):** $(a,b,c,d) = (268435463, 268435464, 268435465, 268435466)$, exact $ad - bc = -2$; `default_fma_O3` computes `ad - bc = +6.0` (`0x4018000000000000`) and `bc - ad = +8.0` (both positive).

2. **`--use_fast_math` collapses Newton–Raphson reciprocal refinement into a single unrefined `MUFU.RCP`.**
   In `k_orbital_fp32`, `default_fma_O3` compiles to `98` SASS instructions with a guarded Newton–Raphson reciprocal refinement (`MUFU.RCP` + `FFMA` + `FADD.FTZ` + `FFMA`), whereas `fastmath_O3` collapses the kernel to `33` instructions using one unrefined `MUFU.RCP R15, R0` followed by `FMUL.FTZ` and `FFMA.FTZ`, causing `194` sign divergences against `default_fma_O3` (`156` direct opposite-sign flips of bound vs unbound orbital energy) and raising exact flips from `225` to `244`.

3. **Mean-centring restores 100% sign preservation across FP32, FP16, BF16, and NVFP4.**
   On the 3,000 DC-contaminated `FWHT_16` cliff vectors, uncentred butterflies lose the non-DC sign in `1,400/3,000` FP32 cases, `3,000/3,000` FP16/BF16 cases, and `2,937/3,000` NVFP4 cases (`68` sign flips + `2,869` zeros); subtracting the block mean first yields **0 / 3,000 errors in every precision including 4-bit NVFP4**.

---

## Board-Level NVML Power & Energy Telemetry

Over the full benchmark run (`553` samples at `10.000 Hz`, `55.20 s`, `libnvidia-ml.so.1`), the board averaged `137.07 W` (`min 19.00 W`, `peak 168.76 W`, `avg SM clock 2,016.57 MHz`, `max temp 63 C`), integrating to `7,576.77 J` (`2.10465887 Wh`). During the steady-state quantiser benchmark phases (`n = 24–25` samples each), power remained tightly regulated at `164.97–165.03 W`.

> **Energy Measurement Disclaimer:** Board-level GPU power sampled at ~10 Hz via NVML (`libnvidia-ml.so.1`) reflects total board rail draw including idle/static leakage, VRAM/GDDR7 rails, PCIe/fan/VRM losses, and sensor averaging latency. Values report board-level empirical energy telemetry, not isolated on-die logic or Landauer energy.

---

## Offline Verification (No GPU Required)

All committed receipts under `receipts/` are SHA-256 sealed (`receipts/SHA256SUMS`) and checked by a zero-dependency pure-stdlib verifier (`verify/verify_sm120_study.py`) plus a 7-mutation tamper-refusal suite (`verify/test_sm120_study_r5.py`) and the standalone C11 exact oracle (`oracle/cpu_exact_oracle.c`):

```bash
# 3-mode isolated verification (receipt SHA-256, exact Walsh-Hadamard & E2M1 algebra,
# NCU zero-spill & SASS invariant audit, energy cross-check, and 12,000-case oracle replay)
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  python3 $flags studies/sm120-nvfp4-fwht-sass/verify/verify_sm120_study.py --json
  python3 $flags studies/sm120-nvfp4-fwht-sass/verify/test_sm120_study_r5.py
done

# Optional: rebuild and execute the standalone C11 exact __int128 / strict IEEE-754 oracle
gcc -O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror \
  studies/sm120-nvfp4-fwht-sass/oracle/cpu_exact_oracle.c -o /tmp/cpu_exact_oracle
/tmp/cpu_exact_oracle /tmp/signs_exact_i128.bin /tmp/signs_cpu_ieee_nofma.bin
```

To reproduce the raw CUDA measurements on any `sm_120a` Blackwell host with CUDA `13.x`, `cuobjdump`, and root `ncu`, run `bash studies/sm120-nvfp4-fwht-sass/cuda/run_all.sh`.
