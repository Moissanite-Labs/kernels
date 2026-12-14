# Blackwell `sm_120a` Fused Joint1b × 4/6 NVFP4 and Equivariant Dekker Two-Tier 2×2 Determinant Kernels

Two register-local numerical failure modes show up immediately when you run real kernels on Blackwell (`sm_120a`, CUDA `13.2`), and both come from the same habit: letting a heuristic or an asymmetric instruction contraction stand in for an exact invariant that fits inside the same register file.

First, adaptive `4/6` block scaling for NVFP4—introduced by [mit-han-lab/fouroversix](https://github.com/mit-han-lab/fouroversix) ([arXiv:2512.02010](https://arxiv.org/abs/2512.02010))—recovers substantial quantisation headroom by choosing per 16-element microblock between scaling to the E2M1 maximum (`6`) and scaling to `4`, while mean-centred 16-point Walsh–Hadamard transforms (`MC-FWHT_16`) remove DC offsets and spread energy across channels. Putting the two together behind a crest-factor threshold still fails on equal-multiset Walsh permutation traps, because a crest heuristic only sees sorted magnitudes and cannot distinguish a block that aligns with a Hadamard basis vector from a permutation of the exact same values that spreads cleanly. Because $H_{16}$ is orthogonal ($H_{16}^\top H_{16} = I_{16}$), Parseval's identity lets four lanes per microblock evaluate both candidates inside registers—adding the exact DC residual $h_{0,\mathrm{dc}}^2 = 16(\mu_{\mathrm{raw}} - \mu_{\mathrm{fp16}})^2$ to the Hadamard-domain error—and pick the exact winner with a single 1-bit `sign(L1 - L0)` gate, with no inverse transform during quantisation, `0 B` of shared memory, and zero register spills (`LDL = 0`, `STL = 0`).

Second, evaluating $\det \begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc$ on GPUs under default `-O3 -fmad=true` contracts one product into an FMA (`FMUL+FFMA` or `DMUL+DFMA`) and leaves the other rounded separately. That breaks row-swap antisymmetry $\det([u; v]) = -\det([v; u])$ on `67.15%` of FP32 and `62.90%` of FP64 test pairs (`95.95%` and `97.50%` on a canonical near-singular cliff) while flipping signs on hundreds of thousands of near-singular and rank-1 matrices. Disabling FMA restores antisymmetry but leaves catastrophic cancellation inside the Wilkinson tube (`396,285` FP32 and `348,680` FP64 sign flips per million). Kahan's classic 2-FMA compensated formula eliminates every sign flip, yet it still breaks row-swap value antisymmetry on `91,703 / 1,000,000` FP32 (`9.17%`) and `91,494 / 1,000,000` FP64 (`9.15%`) pairs because it splits `b * c` before folding `a * d`. An equivariant two-tier kernel—fast symmetric `__fmul_rn`/`__dmul_rn` + subtraction outside the Wilkinson tube $\lvert p_1 - p_2 \rvert > \gamma(\lvert p_1 \rvert + \lvert p_2 \rvert)$ ($\gamma_{\mathrm{fp32}} = 2^{-21}$, $\gamma_{\mathrm{fp64}} = 2^{-50}$), guarded by warp `__any_sync`, falling back only inside the tube to symmetric Dekker `TwoProdFMA` plus a dual Knuth `TwoSum` cascade—achieves **`0` sign flips and `0 / 1,000,000` row-swap antisymmetry violations** in both FP32 and FP64, at **`+0.01%` FP32 and `+0.02%` FP64 latency overhead** on natural inputs (`750.82 GB/s`, `94.22%` DRAM SOL), whereas running the compensated path unconditionally costs **`+8.52%` latency** on Blackwell's 1:64 FP64 pipe.

---

## Hardware and Toolchain Environment

All measurements, SASS disassemblies, Nsight Compute (`ncu`) profiles, and `10 Hz` NVML board-power traces were collected natively on Blackwell silicon (`receipts/hardware_toolchain.txt`, `receipts/arch_selected.txt`):

| Property | Measured Value |
| --- | --- |
| GPU | `NVIDIA RTX PRO 4500 Blackwell Server Edition` (`cc 12.0`, `sm_120a`) |
| Memory / TDP / Link | `32,623 MiB` GDDR7, `165.00 W` power cap, `2415 MHz` max SM / `12501 MHz` max mem, PCIe Gen5 x16 |
| Driver / CUDA / Compiler | Driver `595.112.13`, CUDA `13.2` (`nvcc V13.2.51`, `cuobjdump V13.2.86`, `ncu 2026.1.0.0`) |
| Host OS / GCC | Linux `6.8.0-1073-aws` (Ubuntu 22.04), `gcc 11.4.0` |
| Native Target Arch | `-gencode arch=compute_120a,code=sm_120a` (with native `F2FP.SATFINITE.E2M1` via `cuda_fp4.h`) |

---

## Kernel Family 1: Fused `Joint1b × 4/6` NVFP4 (`k_joint1b_mcfwht_46`)

### Operator Structure and Memory Layout

Four consecutive warp lanes collaborate on one 16-element NVFP4 microblock (`float4` per lane, `8` microblocks per warp):

1. **Candidate 0 (`plain 4/6`):** Compute the microblock absmax across the 4 lanes via `__shfl_xor_sync` (`SHFL.BFLY`), quantise once to E2M1 max `6` and once to E2M1 max `4` using domain-matched raw global scale $g_{\mathrm{raw},4/6} = \text{amax}_{\mathrm{raw}} / (6 \cdot 256)$, unpack with `F2FP.F16.E2M1.UNPACK_B`, and select the smaller SSE $L_0$.
2. **Candidate 1 (`MC-FWHT_16 + 4/6`):** Compute the microblock mean $\mu_{\mathrm{raw}}$, round to IEEE-754 FP16 $\mu_{\mathrm{fp16}}$ (`1.0 bpw`), subtract $\mu_{\mathrm{fp16}}$, and apply an in-register orthonormal 16-point Walsh–Hadamard transform (2 local butterfly stages + 2 `SHFL.BFLY` stages). The DC lane holds $h_{0,\mathrm{dc}} = 4(\mu_{\mathrm{raw}} - \mu_{\mathrm{fp16}})$, so zeroing $h_0$ incurs exact squared error $h_{0,\mathrm{dc}}^2$ by Parseval's identity. Quantise the remaining 15 AC coordinates under adaptive `4/6` with domain-matched Hadamard global scale $g_{\mathrm{mc},4/6} = \text{amax}_{\mathrm{mc}} / (6 \cdot 256)$ (`+4 B` per tensor, shared identically with the crest-gated baseline and the matched-rate null) to obtain $L_1 = \mathrm{SSE}_{\mathrm{mc},4/6} + h_{0,\mathrm{dc}}^2$.
3. **Exact 1-bit Gate (`sign(L1 - L0)`):** Set `bypass = (L0 <= L1)`, pack all 8 warp bypass bits into one byte with `__ballot_sync` (`0.0625 bpw`, total `5.5625 bpw` vs `4.5000 bpw` for plain/`4/6` and `5.5000 bpw` for un-gated `MC-FWHT_16`), and write `Q`, `S`, `MU_FP16`, and `BYPASS_BITS` in a single HBM pass. On dequantisation (`k_joint1b_mcfwht_46_dequant`), if all 8 blocks in a warp set `bypass = 1`, a single `__ballot_sync` skips the inverse Hadamard transform for the entire warp.

### Bit-Exact Verification and the Walsh Equal-Multiset Trap

From `receipts/joint1b_verify.json`:

- **Hardware codec parity:** `0 / 65,536` E2M1 packed-pair mismatches (`__nv_cvt_float2_to_fp4x2`), `0 / 65,536` UE4M3 mismatches, and `0 / 65,536` FP16 mismatches against the IEEE-754 host reference.
- **End-to-end kernel parity (`2,048` blocks = `32,768` floats):** `0` mismatches and `0.00000000` max dequant absolute error across all five quantisers (`k_plain_nvfp4`, `k_fouroversix_nvfp4`, `k_mcfwht16_nvfp4`, `k_adaptive_crest_mcfwht_46`, `k_joint1b_mcfwht_46`). All `32` exported GPU witness blocks replay bit-for-bit identically in pure-Python IEEE-754 float32 (`verify/verify_sm120_joint1b_dekker.py`).
- **Canonical 2-block Walsh equal-multiset trap:** Two blocks share the exact same 16-element magnitude multiset (`{5, 5, 5, 5, -5, -5, -5, -5, 1.1, 1.1, 1.1, 1.1, -1.1, -1.1, -1.1, -1.1}`), one ordered to collapse into sparse Hadamard energy and one permuted to spread poorly under `FWHT_16`. Because both blocks have identical crest factor, `k_adaptive_crest_mcfwht_46` outputs bypass pair `[0, 0]` with `total_sse = 2.40884750`. `k_joint1b_mcfwht_46` separates them cleanly as `[0, 1]` with `total_sse = 0.29111068`—an **`8.27×` lower SSE** than crest-gated `4/6` (and `1.24×` lower than `plain`/`fouroversix` at `0.35999989`).

### Accuracy Across All 9 Regimes (`65,536` Blocks = `1,048,576` Floats per Regime)

Each regime evaluates reconstruction relative $L_2$ error, downstream linear-projection relative $L_2$ error (`4,096` vectors of dim `256` projected to `16` classes in FP64 accumulation), argmax flips (`4,096` vectors), and a 3-seed matched-rate random 1-bit null constrained to the exact bypass rate of `k_joint1b_mcfwht_46`. The interaction ratio is defined as

$$\rho = \frac{e_{\mathrm{joint}} / e_{\mathrm{plain}}}{(e_{4/6} / e_{\mathrm{plain}})(e_{\mathrm{mc}} / e_{\mathrm{plain}})} = \frac{e_{\mathrm{joint}} \cdot e_{\mathrm{plain}}}{e_{4/6} \cdot e_{\mathrm{mc}}},$$

where $\rho < 1$ indicates super-multiplicative synergy beyond composing `4/6` scaling and `MC-FWHT_16` independently (`receipts/joint1b_accuracy.json`):

| Regime | Plain `4.5b` | `4/6` `4.5b` | `MC-FWHT` `5.5b` | Crest+`4/6` `5.56b` | **Joint1b+`4/6` `5.56b`** | 3-Seed Null | Gain vs `4/6` | $\rho$ | Argmax Flips (`plain -> 4/6 -> joint1b`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gaussian_zero_mean` | `0.095103` | `0.086966` | `0.091324` | `0.083144` | **`0.077121`** | `0.084790` | `1.128×` (`-11.32%`) | `0.9235` | `387 -> 333 -> 298` |
| `laplace_heavy_tail` | `0.092610` | `0.087173` | `0.092246` | `0.083794` | **`0.077213`** | `0.084997` | `1.129×` (`-11.43%`) | `0.8892` | `368 -> 347 -> 292` |
| `student_t3_outliers` | `0.091023` | `0.087292` | `0.094724` | `0.085174` | **`0.077734`** | `0.085187` | `1.123×` (`-10.95%`) | `0.8557` | `355 -> 334 -> 294` |
| `realistic_llm_dc_shifted` | `0.101602` | `0.086560` | `0.047057` | `0.041704` | **`0.040154`** | `0.048360` | **`2.156×` (`-53.61%`)** | `1.0016` | `402 -> 347 -> 147` |
| `bimodal_dc_cliff` | `0.108819` | `0.087802` | `0.013745` | `0.012533` | **`0.012533`**\* | `0.012533`\* | **`7.006×` (`-85.73%`)** | `1.1300` | `431 -> 369 -> 53` |
| `attention_sink_1sparse` | `0.070672` | `0.068978` | `0.110382` | `0.068978` | **`0.065861`** | `0.072920` | **`1.047×` (`-4.52%`)** | `0.6113` | `279 -> 288 -> 276` |
| `mixed_transformer_layer_50_50` | `0.102374` | `0.084207` | `0.051339` | `0.033136` | **`0.031730`** | `0.057456` | **`2.654×` (`-62.32%`)** | `0.7514` | `380 -> 341 -> 113` |
| `moe_router_narrow_margin` | `0.097226` | `0.087355` | `0.050770` | `0.045961` | **`0.044459`** | `0.053461` | **`1.965×` (`-49.11%`)** | `0.9746` | `403 -> 350 -> 213` |
| `walsh_equal_multiset_trap` | `0.038996` | `0.034076` | `0.089472` | `0.076751` | **`0.031946`** | `0.053264` | `1.067×` (`-6.25%`) | **`0.4086`** | `128 -> 118 -> 129` |

\*On `bimodal_dc_cliff`, `0.00%` of blocks benefit from bypassing `MC-FWHT_16`, so `k_adaptive_crest_mcfwht_46`, `k_joint1b_mcfwht_46`, and the matched-rate null (`bypass_rate = 0.0`) all select unconditional `MC-FWHT_16 + 4/6` identically (`0.01253297`). Across all other `8/9` regimes, `k_joint1b_mcfwht_46` strictly beats every arm including crest-gated `4/6` and the 3-seed matched-rate null, and achieves super-multiplicative synergy ($\rho < 1$) on `7/9` regimes. On the 65,536-block stochastic `walsh_equal_multiset_trap`, `k_joint1b_mcfwht_46` reduces relative $L_2$ error by `2.40×` (`5.77×` lower MSE) relative to crest-gated `4/6`; note that its projection argmax flips (`129`) sit slightly above `fouroversix` (`118`) on that synthetic random-projection probe even though both reconstruction error (`0.031946` vs `0.034076`) and projection relative $L_2$ error (`0.030890` vs `0.032807`) are lower.

### Sustained `8192 × 4096` Throughput, `ncu`, SASS, and `10 Hz` NVML Energy

Workload: `8192 × 4096` (`2,097,152` microblocks, `~2.2 s` sustained loops per phase; `receipts/joint1b_bench.json`, `receipts/ncu_summary.json`, `receipts/sass_summary.json`, `receipts/energy_summary.json`):

| Kernel (Workload) | Latency (ms) | vs Plain / `4/6` | Eff. BW (GB/s) | Regs | SMEM / Spills | SASS (`E2M1 / F2FP / VOTE / SHFL`) | DRAM SOL% | Occ% | Avg Power (W) | Energy (`J/GB` / `µJ/tok`) |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| `k_plain_nvfp4` (mixed) | `0.2045` | `0.00% / —` | `748.64` | `24` | `0 B / 0,0` | `2 / 4 / 0 / 2` | `93.84%` | `84.28%` | `165.00` | `0.2204 / 4.119` |
| `k_fouroversix_nvfp4` (mixed) | `0.2048` | `+0.15% / 0.00%` | `747.52` | `34` | `0 B / 0,0` | `8 / 12 / 1 / 6` | `93.74%` | `86.16%` | `165.01` | `0.2208 / 4.125` |
| `k_mcfwht16_nvfp4` (mixed) | `0.2108` | `+3.10% / +2.94%` | `746.06` | `26` | `0 B / 0,0` | `2 / 5 / 0 / 12` | `93.90%` | `86.56%` | `165.00` | `0.2211 / 4.246` |
| `k_adaptive_crest_mcfwht_46` (mixed) | `0.2145` | `+4.89% / +4.73%` | `734.55` | `33` | `0 B / 0,0` | `8 / 13 / 2 / 20` | `93.67%` | `86.42%` | `165.04` | `0.2247 / 4.321` |
| **`k_joint1b_mcfwht_46` (mixed)** | **`0.2579`** | **`+26.10% / +25.91%`** | **`610.98`** | **`40`** | **`0 B / 0,0`** | **`16 / 25 / 2 / 23`** | **`90.64%`** | **`87.28%`** | **`165.01`** | **`0.2701 / 5.195`** |
| `k_joint1b_mcfwht_46` (llm DC) | `0.2594` | `+26.86% / +26.67%` | `607.31` | `40` | `0 B / 0,0` | `16 / 25 / 2 / 23` | — | — | `162.78` | `0.2680 / 5.155` |
| `k_joint1b_mcfwht_46` (sink 1-sp) | `0.2571` | `+25.71% / +25.52%` | `612.86` | `40` | `0 B / 0,0` | `16 / 25 / 2 / 23` | — | — | `163.27` | `0.2664 / 5.124` |
| **`k_joint1b_mcfwht_46_dequant` (mixed)** | **`0.2194`** | **`+7.29% / +7.13%`** | **`718.08`** | **`21`** | **`0 B / 0,0`** | **`2 / 3 / 1 / 8`** | **`83.91%`** | **`92.67%`** | **`164.96`** | **`0.2297 / 4.418`** |

Every quantiser and dequantiser compiles with `0 B` static/dynamic shared memory and `0` local memory load/store sectors (`LDL = 0`, `STL = 0` in SASS and `0` sectors in `ncu`). Because `k_joint1b_mcfwht_46` executes both candidate `4/6` trial quantisations in registers (`16` native `E2M1` ops: `8` `F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C` + `8` `F2FP.F16.E2M1.UNPACK_B`), quantisation adds `+25.91%` latency over `k_fouroversix_nvfp4` (`610.98` vs `747.52 GB/s`, `90.64%` DRAM SOL), while the dequantiser stays close to the memory ceiling at `718.08 GB/s` (`+7.13%` vs `4/6`).

---

## Kernel Family 2: Equivariant Dekker Two-Tier `det2x2` (`k_det2x2_dekker_twotier_{f32,f64}`)

### Why Kahan's 2-FMA Formula Breaks Row-Swap Antisymmetry

For $M = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$ and row-swapped $M^{\mathrm{swp}} = \begin{pmatrix} c & d \\ a & b \end{pmatrix}$, Kahan's compensated determinant computes $w = \operatorname{fl}(bc)$, $e = \operatorname{fma}(-b, c, w)$, and returns $\operatorname{fl}(\operatorname{fma}(a, d, -w) + e)$. The sign is exact, because $ad - w$ and $e$ cancel cleanly near $ad \approx bc$. On general inputs away from cancellation, however, swapping rows maps $w = \operatorname{fl}(bc) \mapsto w' = \operatorname{fl}(da)$, so the rounding boundary of the single intermediate product shifts between the two terms. That asymmetry produces `91,703 / 1,000,000` (`9.17%`) FP32 and `91,494 / 1,000,000` (`9.15%`) FP64 pairs where $\widehat{\det}(M^{\mathrm{swp}}) \neq -\widehat{\det}(M)$ (all concentrated in the `natural_general` stratum, `18.34%` FP32 and `18.30%` FP64).

Our equivariant two-tier kernel keeps both products strictly symmetric under $(a, b, c, d) \mapsto (c, d, a, b)$:

1. **Tier 1 (Fast Equivariant Path):** Compute $p_1 = \operatorname{mul}_{\mathrm{rn}}(a, d)$, $p_2 = \operatorname{mul}_{\mathrm{rn}}(b, c)$, and $d_{\mathrm{fast}} = \operatorname{sub}_{\mathrm{rn}}(p_1, p_2)$. Test the Wilkinson-tube condition $\lvert d_{\mathrm{fast}} \rvert \le \gamma(\lvert p_1 \rvert + \lvert p_2 \rvert)$ with exact power-of-two constants $\gamma_{\mathrm{fp32}} = 8u_{\mathrm{fp32}} = 2^{-21}$ and $\gamma_{\mathrm{fp64}} = 8u_{\mathrm{fp64}} = 2^{-50}$. If `__any_sync(0xffffffffu, in_tube)` is false, the entire warp writes $d_{\mathrm{fast}}$ and exits immediately. Because $(p_1, p_2) \mapsto (p_2, p_1)$ under row swap, both $d_{\mathrm{fast}}$ and the tube predicate are strictly equivariant (odd value, invariant predicate).
2. **Tier 2 (Exact Residual Inside the Tube):** Only when at least one lane enters the Wilkinson tube, compute symmetric error-free product remainders $e_1 = \operatorname{fma}_{\mathrm{rn}}(a, d, -p_1)$ and $e_2 = \operatorname{fma}_{\mathrm{rn}}(b, c, -p_2)$ and combine $(d_{\mathrm{fast}}, e_1, -e_2)$ through two Knuth `TwoSum` stages (`TwoSum(e1, -e2) -> (s_lo, t_lo)` followed by `TwoSum(d_fast, s_lo) -> (r_hi, r_lo)`, returning `(r_hi + (r_lo + t_lo))`). Every stage is odd under $(p_1, e_1) \leftrightarrow (p_2, e_2)$ in IEEE-754 round-to-nearest-even.

### Exact Oracle Verification (`1,000,000` FP32 + `1,000,000` FP64 Pairs)

Tested against an independent host `__int128` exact oracle across four strata (`250,000` near-singular Schur complements, `100,000` exact rank-1 zeros, `150,000` $\mathrm{SL}(2,\mathbb{Z})$ unimodular matrices, and `500,000` natural general matrices), plus a `2,000`-pair canonical near-singular cliff and `64 + 64` GPU hex witnesses replayed in pure Python `int` arithmetic (`receipts/dekker_verify.json`):

| Kernel | Dtype | Sign Flips (Fwd) | Sign Flips (Either Order) | Antisym Sign Breaks | Antisym Value Breaks (`%`) | Canonical 2k Cliff (Sign / Antisym `%`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `k_det2x2_fma_default_f32` | FP32 | `298,022` | `495,891` | `495,891` | `671,483` (`67.15%`) | `923` / `1,919` (`95.95%`) |
| `k_det2x2_strict_nofma_f32` | FP32 | `396,285` | `396,285` | `0` | `0` (`0.00%`) | `1,686` / `0` (`0.00%`) |
| `k_det2x2_kahan_fma_f32` | FP32 | `0` | `0` | `0` | **`91,703` (`9.17%`)** | `0` / `0` (`0.00%`) |
| **`k_det2x2_dekker_twotier_f32`** | **FP32** | **`0`** | **`0`** | **`0`** | **`0` (`0.00%`)** | **`0` / `0` (`0.00%`)** |
| `k_det2x2_dekker_always_f32` | FP32 | `0` | `0` | `0` | `0` (`0.00%`) | `0` / `0` (`0.00%`) |
| `k_det2x2_fma_default_f64` | FP64 | `238,906` | `423,680` | `423,680` | `628,988` (`62.90%`) | `861` / `1,950` (`97.50%`) |
| `k_det2x2_strict_nofma_f64` | FP64 | `348,680` | `348,680` | `0` | `0` (`0.00%`) | `1,575` / `0` (`0.00%`) |
| `k_det2x2_kahan_fma_f64` | FP64 | `0` | `0` | `0` | **`91,494` (`9.15%`)** | `0` / `0` (`0.00%`) |
| **`k_det2x2_dekker_twotier_f64`** | **FP64** | **`0`** | **`0`** | **`0`** | **`0` (`0.00%`)** | **`0` / `0` (`0.00%`)** |
| `k_det2x2_dekker_always_f64` | FP64 | `0` | `0` | `0` | `0` (`0.00%`) | `0` / `0` (`0.00%`) |

Tube fallback rate on `natural_general`: `0.000000` (both FP32 and FP64); on `near_singular_schur` and `exact_zero_rank1`: `1.000000`; on `sl2z_unimodular`: `1.000000` (FP32) and `0.937227` (FP64).

### Sustained `8,388,608`-Pair Latency, `ncu`, SASS, and `10 Hz` NVML Energy

Workload: `8,388,608` matrices per launch (`~2.0 s` sustained loops per phase; `receipts/dekker_bench.json`, `receipts/ncu_summary.json`, `receipts/sass_summary.json`, `receipts/energy_summary.json`):

| Kernel (Workload) | Latency (`ns/det`) | Overhead vs FMA | Eff. BW (GB/s) | Regs | SMEM / Spills | SASS (`FMA / MUL / ADD / VOTE`) | DRAM SOL% | Avg Power (W) | Energy (`J/GB` / `nJ/det`) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `k_det2x2_fma_default_f32` (nat) | `0.02665` | `0.00%` | `750.53` | `16` | `0 B / 0,0` | `1 FFMA / 1 FMUL / 0 / 0` | `94.17%` | `119.01`† | `0.1586 / 3.171`† |
| `k_det2x2_strict_nofma_f32` (nat) | `0.02665` | `0.00%` | `750.55` | `16` | `0 B / 0,0` | `0 FFMA / 2 FMUL / 1 / 0` | `94.02%` | `152.17` | `0.2027 / 4.055` |
| `k_det2x2_kahan_fma_f32` (nat) | `0.02665` | `0.00%` | `750.55` | `16` | `0 B / 0,0` | `2 FFMA / 1 FMUL / 1 / 0` | `94.18%` | `152.92` | `0.2037 / 4.075` |
| **`k_det2x2_dekker_twotier_f32` (nat)** | **`0.02665`** | **`+0.01%`** | **`750.49`** | **`16`** | **`0 B / 0,0`** | **`2 FFMA / 3 FMUL / 16 / 1`** | **`94.06%`** | **`154.61`** | **`0.2060 / 4.120`** |
| `k_det2x2_dekker_always_f32` (nat) | `0.02665` | `0.00%` | `750.53` | `18` | `0 B / 0,0` | `2 FFMA / 2 FMUL / 15 / 0` | `94.38%` | `157.01` | `0.2092 / 4.184` |
| `k_det2x2_dekker_twotier_f32` (100% tube) | `0.02665` | `+0.01%` | `750.43` | `16` | `0 B / 0,0` | `2 FFMA / 3 FMUL / 16 / 1` | `94.25%` | `153.09` | `0.2040 / 4.080` |
| `k_det2x2_fma_default_f64` (nat) | `0.05327` | `0.00%` | `750.95` | `16` | `0 B / 0,0` | `1 DFMA / 1 DMUL / 0 / 0` | `94.25%` | `150.99` | `0.2011 / 8.043` |
| `k_det2x2_strict_nofma_f64` (nat) | `0.05327` | `0.00%` | `750.93` | `16` | `0 B / 0,0` | `0 DFMA / 2 DMUL / 1 / 0` | `94.17%` | `157.20` | `0.2093 / 8.374` |
| `k_det2x2_kahan_fma_f64` (nat) | `0.05327` | `+0.01%` | `750.89` | `18` | `0 B / 0,0` | `2 DFMA / 1 DMUL / 1 / 0` | `94.16%` | `158.86` | `0.2116 / 8.462` |
| **`k_det2x2_dekker_twotier_f64` (nat)** | **`0.05327`** | **`+0.02%`** | **`750.82`** | **`20`** | **`0 B / 0,0`** | **`2 DFMA / 3 DMUL / 16 / 1`** | **`94.22%`** | **`161.01`** | **`0.2144 / 8.578`** |
| `k_det2x2_dekker_always_f64` (nat) | `0.05780` | **`+8.52%`** | `692.01` | `18` | `0 B / 0,0` | `2 DFMA / 2 DMUL / 15 / 0` | `84.87%` | `165.69` | `0.2394 / 9.577` |
| `k_det2x2_dekker_twotier_f64` (100% tube) | `0.06579` | `+23.52%` | `607.96` | `20` | `0 B / 0,0` | `2 DFMA / 3 DMUL / 16 / 1` | `73.05%` | `144.28` | `0.2373 / 9.493` |

†`det_f32_nat_fma` was the first phase after the GPU returned from idle, so the initial NVML power samples captured board rail ramp-up (`119.01 W` mean, `151.83 W` peak) whereas all subsequent FP32 phases started at thermal/power steady state (`152–157 W`). Comparing steady-state FP32 phases (`nofma`, `kahan`, `dekker_twotier`, `dekker_always`), power and latency are essentially memory-bound flat at `750.5 GB/s` (`94%+` DRAM SOL).

In FP64, the hardware trade-off becomes decisive: because workstation Blackwell (`sm_120a`) has a 1:64 FP64-to-FP32 pipe, running the full Dekker-Knuth cascade unconditionally (`k_det2x2_dekker_always_f64`) saturates the FP64 arithmetic pipe, drops DRAM SOL from `94.25%` to `84.87%`, adds **`+8.52%` latency** (`0.05780` vs `0.05327 ns/det`), and burns **`+11.6%` more energy per determinant** than `k_det2x2_dekker_twotier_f64` (`9.577` vs `8.578 nJ/det`). With the Wilkinson-tube warp guard (`VOTE.ANY`), `k_det2x2_dekker_twotier_f64` stays pinned to the GDDR7 memory ceiling (`750.82 GB/s`, `94.22%` DRAM SOL, **`+0.02%` latency overhead** vs default FMA) while still paying the exact Tier-2 price (`+23.52%`) only on warps that genuinely hit the `100%` adversarial cancellation tube.

---

## Board-Level NVML Energy Telemetry and Disclaimer

Across the entire continuous benchmark run (`receipts/nvml_power_10hz.csv`, `receipts/energy_summary.json`): `508` NVML samples at `10.0 Hz` over `50.70 s`, mean board power `142.63 W`, peak `168.60 W`, max temperature `60 °C`, total measured board energy `7,239.19 J` (`2.0109 Wh`).

> **Measurement Disclaimer:** Board-level GPU power sampled at `~10 Hz` via NVML (`libnvidia-ml.so.1`) reflects total board rail draw including idle/static leakage, VRAM/GDDR7 rails, PCIe/fan/VRM losses, ambient thermal drift, and sensor averaging latency. Values report empirical board-level energy telemetry, not isolated on-die logic energy or Landauer energy.

---

## Scope and Limitations

- **Controlled regimes rather than full LLM checkpoint runs:** Kernel Family 1 establishes exact hardware parity, SASS/register/spill receipts, memory bandwidth, and accuracy across 9 synthetic/controlled activation regimes plus a linear projection probe. Measuring end-to-end perplexity or downstream task accuracy on full multi-billion-parameter weights and KV caches remains separate follow-on work.
- **Bitwidth accounting:** `k_joint1b_mcfwht_46` stores `4.0` bits/elem E2M1 + `0.5` bits/elem UE4M3 scale + `1.0` bits/elem FP16 mean + `0.0625` bits/elem bypass bit (`5.5625 bpw`) plus two tensor-level float32 global scales (`+4 B/tensor` over single-scale NVFP4), compared to `4.5000 bpw` for `k_plain_nvfp4` and `k_fouroversix_nvfp4` and `5.5000 bpw` for `k_mcfwht16_nvfp4`.
- **IEEE-754 finite-range domain for Dekker `det2x2`:** The exact sign and row-swap antisymmetry guarantees hold across finite normal IEEE-754 inputs whose products $ad, bc$ do not overflow to `Inf` or underflow into subnormals where `TwoProdFMA` error terms lose precision.

---

## Offline Verification and Reproduction

All 18 primary receipts under `receipts/` are SHA-256 locked (`receipts/SHA256SUMS`) and verified offline by a zero-dependency pure-Python oracle (`verify/verify_sm120_joint1b_dekker.py`) and a 24-mutant strict mutation suite (`tests/test_sm120_joint1b_dekker_mutations.py`, zero bare `assert`s):

```bash
cd studies/sm120_joint1b_fouroversix_dekker/receipts && sha256sum -c SHA256SUMS && cd ..

python3 -I -B verify/verify_sm120_joint1b_dekker.py --receipts-dir receipts
python3 -I -O -B verify/verify_sm120_joint1b_dekker.py --receipts-dir receipts
python3 -I -B -W error verify/verify_sm120_joint1b_dekker.py --receipts-dir receipts

python3 -I -B tests/test_sm120_joint1b_dekker_mutations.py --receipts-dir receipts
python3 -I -O -B tests/test_sm120_joint1b_dekker_mutations.py --receipts-dir receipts
python3 -I -B -W error tests/test_sm120_joint1b_dekker_mutations.py --receipts-dir receipts
```

To re-run the full native `sm_120a` build, verification, sustained benchmarks, `cuobjdump` SASS audit, `ncu` profiling, and `10 Hz` NVML logging on a Blackwell GPU (`cc 12.0`, CUDA `13.2`):

```bash
bash studies/sm120_joint1b_fouroversix_dekker/cuda/run_all_sm120.sh \
  studies/sm120_joint1b_fouroversix_dekker/cuda \
  /var/tmp/sm120_repro_receipts
```
