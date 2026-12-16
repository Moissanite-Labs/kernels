# Blackwell `sm_120a` Fused `Joint1b x 4/6` Dual-Projection Decode GEMV and Single-Pass `TubeGuard` LM-Head

Because the 16-point Walsh–Hadamard transform is symmetric ($H_{16}^\top = H_{16}$), a mean-centred Hadamard-quantised weight block $\hat{w} = \mu\mathbf{1} + \tilde{H}_{16}\hat{z}$ (where $\tilde{H}_{16} = \tfrac{1}{4}H_{16}$ is the orthonormal symmetric involution, $\tilde{H}_{16}^2 = I_{16}$; the integer Lean 4 certificate clears the factor $4$ on both sides and proves the exact identity over $\mathbb{Z}$ for the unnormalised $\pm 1$ matrix $H_{16}$ with $H_{16}^2 = 16 I_{16}$) never needs to be inverted inside the $O(NK)$ decode GEMV loop:

$$(\mu\mathbf{1} + \tilde{H}_{16}\hat{z})^\top x = \mu(\mathbf{1}^\top x) + \hat{z}^\top(\tilde{H}_{16}x).$$

Precomputing $(x_{\text{raw}}, x_{\text{fwht}} = \tilde{H}_{16}x, x_{\text{sum}} = \mathbf{1}^\top x)$ once per activation vector costs $O(BK)$ ($\approx 2.9\text{--}3.2\,\mu\text{s}$ across $K \in \{4096, 8192, 14336\}$) and amortises across all $N \in \{4096, \dots, 151936\}$ output rows. Inside the inner loop of `Joint1b x 4/6` ($5.5625\text{ bpw}$, $2.876\times$ weight compression over `BF16`), the per-block transform gate collapses to a single predicated pointer select (`gate ? x_fwht : x_raw`) and one scalar FMA (`+ mu * x_sum`), with zero Hadamard butterflies, zero shared memory, and zero local register spills.

Measured on an NVIDIA RTX PRO 4500 Blackwell Server Edition (`sm_120a`, 82 SMs, 32 GiB GDDR7, 165 W power limit, CUDA 13.2.51, driver 595.112.13) across five realistic LLM decode shapes and three batch sizes ($B \in \{1, 4, 8\}$), this kernel saturates GDDR7 up to `95.42%` DRAM speed-of-light (`762.85 GB/s`) at $B=1$, beating tuned `cuBLASLt BF16` by `2.42x–2.84x` in latency and cutting board-rail energy to `0.3525x–0.4868x` `J/tok`. Fusing the single-pass in-register `TubeGuard` top-2 margin epilogue directly into the `151936x4096` LM-Head adds `2.39%` over the bare `Joint1b x 4/6` LM-Head while still beating `cuBLASLt BF16` by `2.78x` (`0.3609x` `J/tok`). On the same hardware, the $B \in \{4, 8\}$ sweep cleanly locates the regime boundary where SIMT `HFMA2` decode kernels become instruction-issue-bound (`12.9%` DRAM SOL at $B=8$) and `cuBLASLt` Tensor-Core kernels overtake them.

---

## Five-Arm Design

All five arms execute on identical cold weight rings (sized to exceed the 48 MiB L2 cache) and identical `BF16` activations:

| Arm | Kernel / Library | Weight Representation | Storage (`bpw`) | Notes |
| --- | --- | --- | ---: | --- |
| **Arm 0** | `cuBLASLt` / `cuBLASGemmEx` | `BF16` (`CUBLAS_COMPUTE_32F`) | `16.0000` | Heuristic-tuned per `(shape, B)` |
| **Arm 1** | `k_gemv_plain_nvfp4` | Plain NVFP4 (`b=16`, `UE4M3`) | `4.5000` | Native `F2FP.F16.E2M1 -> HFMA2`, `0 B` SMEM |
| **Arm 2** | `k_gemv_fouroversix_nvfp4` | Adaptive 4/6 (`b=16`, `UE4M3`) | `4.5000` | Branchless 4/6 scale decode, `0 B` SMEM |
| **Arm 3** | `k_gemv_joint1b46_dualproj` | `Joint1b x 4/6` (`gate`, `mu_fp16`, `4/6`) | `5.5625` | $O(BK)$ `k_pretransform_x_dual` + `0` inner-loop FWHT, `0 B` SMEM |
| **Arm 4** | `k_lmhead_joint1b46_tubeguard` | `Joint1b x 4/6` LM-Head (`151936x4096`) | `5.5625` | Persistent single-pass in-register `(argmax_1, argmax_2, z1-z2, esc_flag)`, `68 B` SMEM (`B=1`) |

Every Arm 1–4 inner 16-element dot product keeps the `E2M1 -> FP16` unpack (`F2FP.F16.E2M1.UNPACK_B`) and `HFMA2` accumulation entirely in registers, factoring the block scale `sc` outside the 16-element sum (`fmaf(sc, df.x + df.y, acc)`) and packing activations block-major as `[K_b][B][16 half]`. Arm 3 and Arm 4 timings include the full `k_pretransform_x_dual` launch (`2.91–3.17 us`) on every iteration; Arm 1 and Arm 2 include `k_pack_x_h2`.

---

## Single-Token Decode Results ($B = 1$)

All latencies are sustained cold-ring CUDA event averages over `~2.0 s` windows; power and energy are integrated from concurrent `10 Hz` NVML (`libnvidia-ml.so.1`) board-rail samples (`981` samples across `98.00 s`, mean `154.89 W`, peak `168.47 W`, `4.2188 Wh` total run).

| Shape (`N x K`) | Arm | Latency (`ms`) | Throughput (`tok/s`) | Achieved BW (`GB/s`) | Avg Power (`W`) | Energy (`mJ/tok`) | Efficiency (`tok/J`) | Speedup vs `BF16` | `J/tok` vs `BF16` | Ratio vs Plain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096x4096` | `cuBLAS BF16` | `0.0456` | `21909.1` | `735.69` | `141.01` | `6.4363` | `155.4` | `1.0000x` | `1.0000x` | `2.8645x` |
| `4096x4096` | `Plain NVFP4` | `0.0159` | `62758.7` | `593.81` | `162.96` | `2.5966` | `385.1` | `2.8645x` | `0.4034x` | `1.0000x` |
| `4096x4096` | `Adaptive 4/6` | `0.0159` | `62798.3` | `594.18` | `163.02` | `2.5959` | `385.2` | `2.8663x` | `0.4033x` | `0.9994x` |
| `4096x4096` | `Joint1b x 4/6` | `0.0189` | `53022.2` | `620.32` | `166.12` | `3.1331` | `319.2` | `2.4201x` | `0.4868x` | `1.1836x` |
| `4096x14336` | `cuBLAS BF16` | `0.1566` | `6385.2` | `750.16` | `160.78` | `25.1808` | `39.7` | `1.0000x` | `1.0000x` | `3.0196x` |
| `4096x14336` | `Plain NVFP4` | `0.0519` | `19280.8` | `637.72` | `164.95` | `8.5554` | `116.9` | `3.0196x` | `0.3398x` | `1.0000x` |
| `4096x14336` | `Adaptive 4/6` | `0.0519` | `19260.4` | `637.04` | `164.98` | `8.5659` | `116.7` | `3.0164x` | `0.3402x` | `1.0011x` |
| `4096x14336` | `Joint1b x 4/6` | `0.0630` | `15872.0` | `649.26` | `165.02` | `10.3971` | `96.2` | `2.4858x` | `0.4129x` | `1.2148x` |
| `14336x4096` | `cuBLAS BF16` | `0.1544` | `6476.0` | `760.96` | `165.91` | `25.6191` | `39.0` | `1.0000x` | `1.0000x` | `3.3621x` |
| `14336x4096` | `Plain NVFP4` | `0.0459` | `21772.7` | `720.58` | `165.01` | `7.5789` | `131.9` | `3.3621x` | `0.2958x` | `1.0000x` |
| `14336x4096` | `Adaptive 4/6` | `0.0459` | `21767.5` | `720.41` | `165.01` | `7.5807` | `131.9` | `3.3613x` | `0.2959x` | `1.0002x` |
| `14336x4096` | `Joint1b x 4/6` | `0.0575` | `17395.4` | `711.54` | `164.97` | `9.4838` | `105.4` | `2.6861x` | `0.3702x` | `1.2516x` |
| `8192x8192` | `cuBLAS BF16` | `0.1763` | `5671.4` | `761.48` | `166.73` | `29.3988` | `34.0` | `1.0000x` | `1.0000x` | `3.2454x` |
| `8192x8192` | `Plain NVFP4` | `0.0543` | `18405.8` | `695.70` | `164.94` | `8.9614` | `111.6` | `3.2454x` | `0.3048x` | `1.0000x` |
| `8192x8192` | `Adaptive 4/6` | `0.0543` | `18401.2` | `695.53` | `164.95` | `8.9641` | `111.6` | `3.2446x` | `0.3049x` | `1.0002x` |
| `8192x8192` | `Joint1b x 4/6` | `0.0653` | `15325.4` | `716.14` | `164.97` | `10.7646` | `92.9` | `2.7022x` | `0.3662x` | `1.2010x` |
| `151936x4096` | `cuBLAS BF16` | `1.6143` | `619.5` | `771.41` | `164.75` | `265.9545` | `3.8` | `1.0000x` | `1.0000x` | `3.5079x` |
| `151936x4096` | `Plain NVFP4` | `0.4602` | `2173.0` | `762.03` | `164.99` | `75.9259` | `13.2` | `3.5079x` | `0.2855x` | `1.0000x` |
| `151936x4096` | `Adaptive 4/6` | `0.4601` | `2173.5` | `762.21` | `165.03` | `75.9245` | `13.2` | `3.5087x` | `0.2855x` | `0.9998x` |
| `151936x4096` | `Joint1b x 4/6` | `0.5681` | `1760.4` | `762.85` | `165.06` | `93.7611` | `10.7` | `2.8418x` | `0.3525x` | `1.2344x` |
| `151936x4096` | `LM-Head + TubeGuard` | `0.5816` | `1719.3` | `744.01` | `165.02` | `95.9807` | `10.4` | `2.7755x` | `0.3609x` | `1.2639x` |

The latency ratio of `Joint1b x 4/6` to `Plain NVFP4` on `151936x4096` is `1.2344x`, sitting within `0.14%` of the exact storage-bandwidth ratio `5.5625 / 4.5 = 89 / 72 = 1.2361x`. All three preregistered evaluation criteria pass:

1. **Speedup & energy vs `cuBLASLt BF16` ($B=1$):** `2.4858x–2.8418x` (`>= 2.0x`) and `0.3525x–0.4129x` `J/tok` (`<= 0.55x`) across `4096x14336`, `14336x4096`, `8192x8192`, and `151936x4096`.
2. **Zero-inner-loop-FWHT parity vs `Plain NVFP4` ($B=1$):** `1.1836x–1.2516x` (`<= 1.30x`) across all five shapes.
3. **Single-pass `TubeGuard` LM-Head epilogue ($B=1$):** `+2.389%` overhead over bare Arm 3 (`<= 3.0%`), `2.7755x` latency speedup (`>= 2.0x`) and `0.3609x` `J/tok` (`<= 0.55x`) against `cuBLASLt BF16` LM-Head.

### Effective Hybrid `TubeGuard` 32-Layer 8B Decode Cost ($B=1$)

Aggregating measured linear-projection + LM-Head latencies and energies for a 32-layer 8B transformer decode step (`128 x 4096x4096` attention Q/K/V/O + `64 x 14336x4096` MLP gate/up + `32 x 4096x14336` MLP down + `1 x 151936x4096` Arm 4 LM-Head; attention KV-cache and elementwise norms excluded from this linear-layer budget):

| Decode Regime (`32L 8B + 151936 LM-Head`, `B=1`) | Linear-Step Latency (`ms/tok`) | Linear-Step Rate (`tok/s`) | Speedup vs `BF16` | Linear-Step Energy (`J/tok`) | Efficiency (`tok/J`) | `J/tok` vs `BF16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `100% cuBLASLt BF16` | `22.3509` | `44.74` | `1.0000x` | `3.5352` | `0.2829` | `1.0000x` |
| `100% Joint1b x 4/6` (+ Arm 4 LM-Head) | `8.6909` | `115.06` | `2.5717x` | `1.4367` | `0.6960` | `0.4064x` |
| `TubeGuard-10%` (`0.90 x Joint1b + 0.10 x BF16`) | `10.0569` | `99.43` | `2.2224x` | `1.6465` | `0.6073` | `0.4658x` |
| `TubeGuard-9.74%` (`0.9026 x Joint1b + 0.0974 x BF16`) | `10.0214` | `99.79` | `2.2303x` | `1.6411` | `0.6094` | `0.4642x` |

---

## Batched Decode Sweep ($B \in \{4, 8\}$) and the SIMT / Tensor-Core Boundary

Because our custom arms accumulate per-batch outputs in registers via SIMT `HFMA2`, increasing batch size scales inner-loop instruction issue linearly in $B$ while `cuBLASLt` switches to Tensor-Core MMA (`cutlass_80_wmma_tensorop`, `92.46%` DRAM SOL at `8192x8192 B=8`). Reporting the full sweep makes the boundary concrete:

| Shape (`N x K`) | `B` | `cuBLAS BF16` (`ms`, `mJ/tok`) | `Plain NVFP4` (`ms`, `mJ/tok`) | `Adaptive 4/6` (`ms`, `mJ/tok`) | `Joint1b x 4/6` (`ms`, `mJ/tok`) | `LM-Head + TG` (`ms`, `mJ/tok`) | `Joint1b` vs `BF16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096x4096` | `4` | `0.0462` (`1.896`) | `0.0487` (`1.798`) | `0.0487` (`1.621`) | `0.0548` (`1.926`) | — | `0.842x` |
| `4096x14336` | `4` | `0.1632` (`6.733`) | `0.1636` (`6.449`) | `0.1635` (`6.173`) | `0.1988` (`8.007`) | — | `0.821x` |
| `14336x4096` | `4` | `0.1593` (`6.575`) | `0.1573` (`6.119`) | `0.1573` (`5.754`) | `0.1780` (`6.854`) | — | `0.895x` |
| `8192x8192` | `4` | `0.1788` (`7.379`) | `0.1779` (`6.967`) | `0.1778` (`6.653`) | `0.2305` (`9.256`) | — | `0.776x` |
| `151936x4096` | `4` | `1.6286` (`67.258`) | `1.6244` (`64.526`) | `1.6244` (`62.835`) | `1.8705` (`75.910`) | `1.9277` (`78.534`) | `0.871x` |
| `4096x4096` | `8` | `0.0461` (`0.910`) | `0.0933` (`1.658`) | `0.0933` (`1.400`) | `0.1167` (`1.925`) | — | `0.395x` |
| `4096x14336` | `8` | `0.1645` (`3.404`) | `0.3217` (`6.199`) | `0.3216` (`5.792`) | `0.4450` (`8.750`) | — | `0.370x` |
| `14336x4096` | `8` | `0.1601` (`3.318`) | `0.3097` (`5.781`) | `0.3097` (`5.090`) | `0.3947` (`7.484`) | — | `0.406x` |
| `8192x8192` | `8` | `0.1804` (`3.731`) | `0.3653` (`7.202`) | `0.3650` (`6.861`) | `0.4796` (`9.551`) | — | `0.376x` |
| `151936x4096` | `8` | `1.6439` (`34.158`) | `3.2223` (`60.483`) | `3.2220` (`56.156`) | `4.3229` (`85.349`) | `4.2048` (`84.700`) | `0.380x` |

At $B = 4$, `Plain NVFP4` and `Adaptive 4/6` remain at latency parity (`0.95x–1.01x`) and lower energy (`0.86x–0.96x` `J/tok`) relative to `cuBLASLt BF16`, whereas `Joint1b x 4/6` crosses below `1.0x` (`0.78x–0.90x`). At $B = 8$, all SIMT `HFMA2` kernels drop to `12.9%–13.0%` DRAM SOL (`ncu` rows `#16–#20`). The practical dispatch rule is therefore sharp: use SIMT dual-projection GEMV for latency-critical $B \le 2$ decode, and switch to a Tensor-Core tiled dual-projection kernel (`mma.sync.aligned.kind::mxf4nvf4` / `tcgen05`) for $B \ge 4$.

---

## Compiler (`ptxas`), SASS (`cuobjdump`), and Nsight Compute (`ncu`) Telemetry

All 22 compiled entry kernels target `sm_120a` with `0 bytes spill stores`, `0 bytes spill loads`, and `0/0` SASS `LDL`/`STL` instructions; all 21 benchmark, quantisation, pre-transform, and verification kernels also have `0 bytes stack frame` (the synthetic weight-generator init kernel `k_init_mixed_weights_and_bf16`, outside all timed arms, uses a `96 B` stack frame with `0/0` spills).

| Kernel (`sm_120a`) | Regs | Static SMEM | Stack / Spills | SASS Ins | `LDL` / `STL` | `SHFL` | `F2FP` (`E2M1`) | `HFMA2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k_pretransform_x_dual` | `20` | `0 B` | `0 / 0 / 0` | `127` | `0 / 0` | `9` | `4` (`0`) | `0` |
| `k_gemv_plain_nvfp4<1>` | `38` | `0 B` | `0 / 0 / 0` | `319` | `0 / 0` | `5` | `54` (`48`) | `43` |
| `k_gemv_fouroversix_nvfp4<1>` | `38` | `0 B` | `0 / 0 / 0` | `319` | `0 / 0` | `5` | `54` (`48`) | `43` |
| `k_gemv_joint1b46_dualproj<1>` | `48` | `0 B` | `0 / 0 / 0` | `445` | `0 / 0` | `5` | `54` (`48`) | `46` |
| `k_lmhead_joint1b46_tubeguard<1>` | `48` | `68 B` | `0 / 0 / 0` | `1899` | `0 / 0` | `62` | `54` (`48`) | `56` |
| `k_gemv_joint1b46_dualproj<4>` | `52` | `0 B` | `0 / 0 / 0` | `330` | `0 / 0` | `20` | `18` (`16`) | `58` |
| `k_gemv_joint1b46_dualproj<8>` | `64` | `0 B` | `0 / 0 / 0` | `518` | `0 / 0` | `40` | `18` (`16`) | `115` |

The `SHFL` count in `k_gemv_joint1b46_dualproj<B>` is bit-for-bit identical to `k_gemv_plain_nvfp4<B>` (`5` at $B=1$, `20` at $B=4$, `40` at $B=8$) — solely the final 5-step warp sum reduction (`__shfl_down_sync`), directly confirming in compiled SASS that zero FWHT butterflies remain inside the $O(NK)$ loop (all `9` `SHFL.BFLY` instructions live inside the $O(BK)$ `k_pretransform_x_dual` kernel).

Selected root `ncu` hardware counters (`receipts/ncu_summary.json`, `NCU_RC_FUSED=0`):

| Shape & `B` | Kernel | `ncu` Duration (`us`) | DRAM SOL (`%`) | DRAM Traffic (`MB`) | Achieved Occ. (`%`) | Local `ld` / `st` Sectors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `4096x14336 B=1` | `cuBLASLt BF16` | `161.41` | `92.71%` | `119.59` | `24.03%` | `0 / 0` |
| `4096x14336 B=1` | `k_gemv_plain_nvfp4<1>` | `52.10` | `79.46%` | `33.07` | `93.61%` | `0 / 0` |
| `4096x14336 B=1` | `k_gemv_joint1b46_dualproj<1>` | `69.31` | `73.87%` | `40.91` | `75.03%` | `0 / 0` |
| `8192x8192 B=1` | `cuBLASLt BF16` | `181.25` | `94.13%` | `136.33` | `24.40%` | `0 / 0` |
| `8192x8192 B=1` | `k_gemv_plain_nvfp4<1>` | `53.82` | `87.86%` | `37.77` | `93.91%` | `0 / 0` |
| `8192x8192 B=1` | `k_gemv_joint1b46_dualproj<1>` | `65.28` | `89.57%` | `46.71` | `75.17%` | `0 / 0` |
| `8192x8192 B=8` | `cuBLASLt BF16 (wmma)` | `185.57` | `92.46%` | `137.11` | `12.84%` | `0 / 0` |
| `8192x8192 B=8` | `k_gemv_joint1b46_dualproj<8>` | `454.98` | `12.91%` | `46.96` | `60.99%` | `0 / 0` |
| `151936x4096 B=1` | `cuBLASLt BF16` | `1654.69` | `94.31%` | `1247.42` | `24.77%` | `0 / 0` |
| `151936x4096 B=1` | `k_gemv_plain_nvfp4<1>` | `463.42` | `95.41%` | `353.41` | `94.63%` | `0 / 0` |
| `151936x4096 B=1` | `k_gemv_fouroversix_nvfp4<1>` | `463.30` | `95.39%` | `353.25` | `95.20%` | `0 / 0` |
| `151936x4096 B=1` | `k_gemv_joint1b46_dualproj<1>` | `572.13` | `95.42%` | `436.33` | `79.07%` | `0 / 0` |
| `151936x4096 B=1` | `k_lmhead_joint1b46_tubeguard<1>` | `584.58` | `93.23%` | `435.62` | `82.53%` | `0 / 0` |

---

## Numerical Exactness, Algebraic Witnesses, and Formal Proof

1. **Zero-Shared-Code Silicon Verification (`receipts/fused_verify.json`, $B=4$ across all 5 shapes):**
   - Independent CPU `float64` algebraic identity check (`explicit_dequant(W) @ x` vs `dual_projection(W, x)` over 512 rows per shape): `max_abs <= 7.105e-15` (IEEE-754 `float64` rounding floor).
   - GPU dual-projection GEMV vs explicit GPU `float64` `dequant(W) @ x`: `rel_l2 = 2.195e-4 .. 2.240e-4` (`max_abs <= 6.069e-3`), and vs CPU `float64`: `rel_l2 = 2.203e-4 .. 2.339e-4`. This `~2.2e-4` relative L2 error is the exact FP16-inner-16 dot precision floor (`HFMA2` inside each 16-element block before FP32 row accumulation), verified identically on Arm 1 and Arm 2.
   - Quantisation accuracy on the mixed heavy-tailed / mean-shifted block distribution (`~73.2%` `gate=1` rate): output relative RMSE vs `cuBLAS BF16` drops from `0.1086–0.1111` (Plain NVFP4) and `0.0855–0.0891` (Adaptive 4/6) to `0.0477–0.0491` (`Joint1b x 4/6`, a `~2.27x` reduction over Plain NVFP4).
   - Single-pass `TubeGuard` LM-Head (`151936x4096`) across $B \in \{1, 4, 8\}$ (including two consecutive runs checking atomic counter reset determinism): `0` mismatches on `(argmax_1, argmax_2, z1, z2, esc_flag)` with `max_margin_err = 0.0`, plus adversarial `NaN` activation injection verified fail-closed (`esc_flag == 1`, `margin == NaN`).
2. **Exact-Rational Python Oracle (`verify/verify_sm120_fused_joint1b46_gemv.py`):**
   - Runs `64` deterministic `fractions.Fraction` exact-rational witnesses over the `E2M1` grid proving $H_{16}^\top = H_{16}$, $H_{16}^2 = 16 I_{16}$, butterfly equivalence, bit-exact $(\mu\mathbf{1} + \frac{1}{4}H_{16}z)^\top x = \mu(\mathbf{1}^\top x) + z^\top(\frac{1}{4}H_{16}x)$, and exact storage ratio `89 / 72`.
3. **Pure-`Init` Lean `4.36.0` Certificate (`lean/DualProjectionHadamard.lean`):**
   - Self-contained proof (`0` Mathlib dependencies, `0 sorry`, `0 axiom`, `0 native_decide`) verifying `20` theorems: $H_{16}$ symmetry (`h16Entry_symm`), orthogonality (`h16_gram_eq_16_id`), equivalence of the 4-stage butterfly `fwht16` to explicit matrix-vector multiplication (`fwht16_eq_matVecH16`), involution (`fwht16_involution`), stage-by-stage adjointness (`fwhtStage1_adjoint..fwhtStage4_adjoint`, `fwht16_adjoint_dot`), Parseval identity (`fwht16_parseval`), block dual-projection identity (`dual_projection_block_identity`), gated block equivalence (`gated_block_dual_projection_equiv`), multi-block row equivalence (`multi_block_row_dual_projection_equiv`), and exact bitwidth/compression arithmetic (`joint1b46_bitwidth_and_compression_exact`).
   - Audited via `leanchecker --fresh DualProjectionHadamard` (`RC=0`) and `#print axioms` (`lean/dual_projection_axiom_audit.log`): `19` theorems depend only on `[propext]`, and `1` depends on `[]`.

---

## Scope and Caveats

- **Board-rail NVML power vs physical lower bounds:** `10 Hz` NVML (`libnvidia-ml.so.1`) reports total GPU board-rail power (static leakage, memory PHY, voltage regulators, and active compute), not isolated core energy and not a thermodynamic Landauer ($k_B T \ln 2$) floor. Ratios across arms on the same board and thermal regime are directly comparable; absolute `J/tok` figures are specific to this 165 W RTX PRO 4500 Blackwell board.
- **Inner-16 `HFMA2` accumulation precision:** Computing each 16-element inner dot in `FP16` (`HFMA2`) before FP32 block scaling and FP32 row reduction introduces `~2.2e-4` relative L2 drift against an exact `float64` dequantised GEMV — two orders of magnitude smaller than NVFP4 weight quantisation error (`~4.8e-2`), yet explicitly bounded and audited in `fused_verify.json`.
- **Linear-layer decode budget:** The 32-layer 8B `TubeGuard` hybrid decode calculation sums real measured linear-projection and LM-Head kernels on `sm_120a`; KV-cache attention, RoPE, RMSNorm, and host framework overhead are not included.
- **Batch crossover:** SIMT `HFMA2` dual-projection GEMV is optimal for latency-critical $B=1$ (and $B=2$) decode; $B \ge 4$ requires Tensor-Core MMA tiling.

---

## Reproducing Verification Offline and on Blackwell Silicon

### Offline CPU & Lean Verification (CI-enforced)

```bash
# 1. Receipt SHA-256 integrity
(cd studies/sm120_fused_joint1b46_gemv/receipts && sha256sum -c SHA256SUMS)

# 2. 3-mode Python parity verifier (0 bare asserts, 64 exact-rational witnesses)
PYTHONDONTWRITEBYTECODE=1 python3 -I -B studies/sm120_fused_joint1b46_gemv/verify/verify_sm120_fused_joint1b46_gemv.py
PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B studies/sm120_fused_joint1b46_gemv/verify/verify_sm120_fused_joint1b46_gemv.py
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error studies/sm120_fused_joint1b46_gemv/verify/verify_sm120_fused_joint1b46_gemv.py

# 3. 18-case fail-closed mutation suite
PYTHONDONTWRITEBYTECODE=1 python3 -I -B studies/sm120_fused_joint1b46_gemv/tests/test_sm120_fused_joint1b46_gemv_mutations.py

# 4. Pure-Init Lean 4.36.0 proof build + axiom audit
cd studies/sm120_fused_joint1b46_gemv/lean
lake build DualProjectionHadamard
lake env lean VerifyDualProjectionAxioms.lean
```

### Live Blackwell `sm_120a` Execution

```bash
cd studies/sm120_fused_joint1b46_gemv/cuda
bash run_all_sm120.sh
```
