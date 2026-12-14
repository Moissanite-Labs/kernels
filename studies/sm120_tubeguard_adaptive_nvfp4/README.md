# Blackwell `sm_120a` Fused TubeGuard Top-2 Margin & Adaptive 1-Bit Crest-Gated NVFP4

Two problems sit at opposite ends of a quantised transformer forward pass, and both come down to whether a single streaming pass over GDDR7 can keep enough exact information inside warp registers without paying for a second DRAM read. At the output head, detecting whether quantisation noise could have flipped the greedy token requires not just the top logit $z_{(1)}$, but the exact top-2 gap $\Delta_{\mathrm{margin}} = z_{(1)} - z_{(2)}$ scaled against the quantisation uncertainty radius $\rho_{\mathrm{quant}}$; fetching $z_{(2)}$ in a separate pass doubles logit traffic across vocabularies of `32,768` to `151,936` tokens. Inside intermediate layers, block-16 `NVFP4` (`E2M1` payloads with `UE4M3` block scales) gains substantially from fused mean-centred `FWHT_16` on DC-shifted and heavy-tailed activations, yet suffers an exact logarithmic-grid obstruction on zero-DC 1-sparse attention sinks: a lone spike lands cleanly on `6.0 * s` under plain `E2M1`, whereas spreading its energy across sixteen Hadamard coordinates inflates reconstruction error.

Here we implement, verify bit-for-bit against independent CPU IEEE-754 references, disassemble with `cuobjdump --dump-sass`, profile with root Nsight Compute (`ncu`), and measure with 10 Hz board-level NVML telemetry three live `sm_120a` kernel suites:

1. **Fused single-pass Output-Head `TubeGuard` Top-2 Margin (`k_tubeguard_top2_margin` and multi-CTA `k_tubeguard_top2_splitv`)**, returning `(idx1, idx2, z1, z2, delta_margin, tube_ratio, flag_escalate)` under a strict NaN-dominant, lowest-index tie-breaking total order.
2. **Register-local Adaptive 1-Bit Crest-Gated `MC-FWHT + NVFP4` (`k_adaptive_mcfwht_nvfp4`)**, adding a division-free dyadic crest/DC predicate packed via `__ballot_sync` at `0.0625 bpw` (`1 bit` per 16-element block) with `0 B` static shared memory and `0` extra DRAM reads.
3. **Live `sm_120a` execution of the standalone 16-lane sub-warp block-16 `MC-FWHT + NVFP4` microbenchmark (`nvfp4_mcfwht_sm120`)**, including a `ptxas 13.2` inline-PTX operand-width fix (`cvt.rn.satfinite.e2m1x2.f32`) uncovered on live silicon.

## Hardware & Toolchain

All live receipts were collected on a single `NVIDIA RTX PRO 4500 Blackwell Server Edition` (`sm_120a`, 82 SMs, 32,623 MiB GDDR7 ECC, 165.00 W board power limit, 2,415 MHz max SM clock, 12,501 MHz memory clock, PCIe Gen5 x16) running Linux `6.8.0-1073-aws` (`x86_64`):

| Component | Version |
| :--- | :--- |
| NVIDIA Driver | `595.112.13` |
| CUDA Toolkit / `nvcc` | `13.2` (`V13.2.51`, `-arch=sm_120a`) |
| `cuobjdump` / `nvdisasm` | `13.2` (`V13.2.86`) |
| Nsight Compute (`ncu`) | `2026.1.0.0` (root hardware performance counters) |
| Host Reference Compiler | `gcc 11.4.0` (`Ubuntu 11.4.0-1ubuntu1~22.04.3`) |

---

## 1. Fused Blackwell Output-Head `TubeGuard` Top-2 Margin (`k_tubeguard_top2_margin`)

### Deterministic Total Order & Bit-Exact Verification

Parallel reductions over arbitrary floating-point logits silently diverge from a host reference if equal values break ties by warp scheduling order, if `-0.0` and `+0.0` are treated inconsistently, or if `NaN` is discarded by `fmaxf`. All four kernels (`k_argmax_only`, two-pass `k_unfused_pass2_top2_margin`, single-pass `k_tubeguard_top2_margin`, and multi-CTA `k_tubeguard_top2_splitv`) share the same associative total order: valid indices beat `-1`, `NaN` strictly dominates finite and infinite values (earliest index wins `NaN` ties, forcing `flag_escalate = 1`), greater values win, and equal values (including `-0.0 == +0.0`) break ties by smaller token index. Final margin arithmetic uses explicit round-to-nearest-even `__fsub_rn` and `__fdiv_rn` matching volatile IEEE-754 host operations.

Verified across `64` adversarial rows per dtype (`FP16`, `BF16`, `FP32`) spanning normal logits, near-ties $\Delta_{\mathrm{margin}} \in [10^{-7}, 10^{-1}]$, all-negative rows, subnormals, equal-value ties, signed zeros, `NaN`/`±Inf`, boundary indices, plus an unaligned odd vocabulary (`V = 32,003`):

| Dtype | Rows Checked | `fused` Mismatches | `unfused` Mismatches | `splitv` Mismatches | `argmax` Mismatches | Odd-`V` (`32,003`) Mismatches | `NaN` Rows Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` | 64 | **0** | **0** | **0** | **0** | **0** | `4 / 4` |
| `BF16` | 64 | **0** | **0** | **0** | **0** | **0** | `4 / 4` |
| `FP32` | 64 | **0** | **0** | **0** | **0** | **0** | `4 / 4` |

### Cold-DRAM Sustained Latency, `ncu` Counters & 10 Hz NVML Energy (`V = 151,936, B = 128`)

Sustained timings rotate across a 4-buffer device ring (`155.6 MB` for FP16/BF16, `311.2 MB` for FP32) after a 1.2 s steady-state warmup so every launch streams from cold GDDR7 rather than re-reading an L2-resident tensor, matching real autoregressive generation where the output projection writes fresh logits each step:

| Dtype | Kernel (`sm_120a`) | Regs (`ncu`) | Static SMEM | Spills (`LDL`/`STL`) | `ncu` DRAM SOL | Call Time ($\mu\mathrm{s}$) | Per-Token ($\mu\mathrm{s}/\mathrm{tok}$) | Overhead vs `argmax` | Speedup vs 2-Pass | Eff. BW (GB/s) | Steady NVML (W, `n`) | Board Energy ($\mu\mathrm{J}/\mathrm{tok}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` | `k_argmax_only` | 32 | 128 B | `0 / 0` | `86.70%` | `54.84` | `0.4284` | `0.00%` | — | `709.3` | `154.24` (`22`) | `66.08` |
| `FP16` | `unfused_2pass` | 32 + 36 | 128 B | `0 / 0` | `84.83%` | `78.81` | `0.6157` | `+43.7%` | `1.00x` | `493.5` | `148.16` (`22`) | `91.22` |
| `FP16` | **`k_tubeguard_top2_margin`** | **32** | **256 B** | **`0 / 0`** | **`57.13%`** | **`61.58`** | **`0.4811`** | **`+12.3%`** | **`1.28x`** | **`631.7`** | **`156.79` (`29`)** | **`75.43`** |
| `BF16` | `k_argmax_only` | 32 | 128 B | `0 / 0` | `85.06%` | `54.89` | `0.4288` | `0.00%` | — | `708.6` | `157.11` (`22`) | `67.37` |
| `BF16` | `unfused_2pass` | 32 + 36 | 128 B | `0 / 0` | — | `79.48` | `0.6209` | `+44.8%` | `1.00x` | `489.4` | `150.43` (`22`) | `93.40` |
| `BF16` | **`k_tubeguard_top2_margin`** | **32** | **256 B** | **`0 / 0`** | **`57.46%`** | **`62.39`** | **`0.4874`** | **`+13.7%`** | **`1.27x`** | **`623.5`** | **`162.94` (`27`)** | **`79.42`** |
| `FP32` | `k_argmax_only` | 22 | 128 B | `0 / 0` | `89.47%` | `103.95` | `0.8121` | `0.00%` | — | `748.4` | `154.76` (`22`) | `125.68` |
| `FP32` | `unfused_2pass` | 22 + 26 | 128 B | `0 / 0` | — | `204.11` | `1.5946` | `+96.4%` | `1.00x` | `381.1` | `156.05` (`22`) | `248.84` |
| `FP32` | **`k_tubeguard_top2_margin`** | **26** | **256 B** | **`0 / 0`** | **`86.79%`** | **`106.77`** | **`0.8341`** | **`+2.72%`** | **`1.91x`** | **`728.6`** | **`161.66` (`23`)** | **`134.84`** |

Two architectural regimes show up clearly when comparing the cold-DRAM sustained sweep against the single-buffer 36-configuration grid sweep (`receipts/tubeguard_bench.json`):

- **DRAM-bound streaming (`FP32` at `B = 128`, or cold ring):** `k_tubeguard_top2_margin` executes `2.4x` more SASS instructions than `k_argmax_only` (`39.7M` vs `16.4M` in `ncu`) because of strict NaN/tie guards on the second accumulator, yet GDDR7 transfer latency almost completely hides that work: `FP32` overhead is only **`+2.72%`** (`0.834` vs `0.812` $\mu\mathrm{s}/\mathrm{tok}$), **`1.91x` faster** and **`-45.8%` lower board energy** than unfused two-pass (`134.84` vs `248.84` $\mu\mathrm{J}/\mathrm{tok}$). On `FP16`/`BF16`, cold-DRAM overhead sits at `+12.3%` / `+13.7%` (`1.28x` / `1.27x` faster and `-17.3%` / `-15.0%` lower energy than two-pass).
- **L2-resident single-buffer & low-batch decode (`B = 1, 8`):** When `B = 128, V = 151,936` `FP16` (`38.9 MB`) stays hot in L2 cache, `k_argmax_only` reaches `1.75 TB/s` (`22.17` $\mu\mathrm{s}$), making the extra top-2 comparisons visible (`45.66` $\mu\mathrm{s}$). For real autoregressive decode (`B = 1, 8`), launching 1 CTA per row leaves most of the 82 SMs idle; splitting `V` across `64` (`B = 1`) or `16` (`B = 8`) CTAs in `k_tubeguard_top2_splitv` cuts `V = 151,936` latency sharply below single-CTA `argmax`:

| Vocab $V$ | Batch $B$ | Dtype | `k_argmax_only` ($\mu\mathrm{s}$) | `unfused_2pass` ($\mu\mathrm{s}$) | `k_tubeguard_top2_margin` ($\mu\mathrm{s}$) | **`k_tubeguard_top2_splitv`** ($\mu\mathrm{s}$) | `splitv` Speedup vs `argmax` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `32,768` | `1` | `FP16` | `7.15` | `14.56` | `13.62` | **`7.12`** | `1.00x` |
| `128,256` | `1` | `FP16` | `17.40` | `35.42` | `30.18` | **`7.26`** | **`2.40x`** |
| `151,936` | `1` | `FP16` | `19.74` | `40.24` | `33.55` | **`7.55`** | **`2.61x`** |
| `151,936` | `1` | `BF16` | `20.07` | `40.81` | `33.69` | **`7.56`** | **`2.65x`** |
| `151,936` | `1` | `FP32` | `24.09` | `48.75` | `37.38` | **`7.83`** | **`3.08x`** |
| `151,936` | `8` | `FP16` | `19.76` | `40.25` | `33.55` | **`12.11`** | **`1.63x`** |
| `151,936` | `8` | `FP32` | `24.07` | `48.82` | `37.67` | **`11.66`** | **`2.06x`** |

---

## 2. Adaptive 1-Bit Crest-Gated `MC-FWHT + NVFP4` (`k_adaptive_mcfwht_nvfp4`)

### Register-Local Dyadic Gate & Zero-Shared-Memory Architecture

In a 16-element block $x \in \mathbb{R}^{16}$ with mean $\mu = \frac{1}{16}\sum_i x_i$, centred energy $S_c = \|x - \mu\|_2^2$, and centred peak $M_c = \|x - \mu\|_\infty$, plain `E2M1` outperforms mean-centred `FWHT_16` precisely when one coordinate carries most of the centred energy and the DC component does not dominate the block scale. Expressing both conditions in division-free dyadic form gives the exact register-local predicate:

$$C^2 = \frac{16\,M_c^2}{S_c} > 8 \;\Longleftrightarrow\; 2\,M_c^2 > S_c, \qquad \frac{16\,\mu^2}{16\,\mu^2 + S_c} < \frac{1}{4} \;\Longleftrightarrow\; 48\,\mu^2 < S_c.$$

Four threads cooperate on one 16-element block via vectorised `float4` loads (so one 32-thread warp owns exactly `8` blocks). Each sub-warp computes $(\mu, S_c, M_c)$ with two `__shfl_xor_sync` butterflies, emits `bypass = 1` when both inequalities hold, and packs all `8` block bypass bits per warp into **1 single byte** (`0.0625 bpw` metadata) using `__ballot_sync` (`VOTE` in SASS) with `0 B` static shared memory and `0` atomic operations. Quantisation and dequantisation emit native `sm_120a` hardware instructions (`F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C` and `F2FP.F16.E2M1.UNPACK_B`), verified with **0 / 65,536** FP4 codec mismatches, **0 / 65,536** FP8 codec mismatches, **0 / 2,048** adaptive block mismatches, and `0.00000000` maximum dequantisation discrepancy against the independent CPU reference.

### Accuracy Across All 5 Activation Regimes (`M = 4,096, K = 1,024, N = 128`)

Evaluated against an FP64-accumulated reference linear projection (`262,144` NVFP4 blocks per regime), including a matched-rate 3-seed `random_1bit_gate_null` control that flips `bypass = 1` at the exact empirical rate of the adaptive gate without inspecting block geometry:

| Activation Regime | Arm | Bypass Rate | Recon Rel-$L_2$ | Proj Rel-$L_2$ | Argmax Flips (`/4,096`) | Mean Abs Logit Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `realistic_llm_dc_shifted` | `plain_nvfp4` | `100.0%` | `0.097201` | `0.096596` | `568` | `0.4278` |
| `realistic_llm_dc_shifted` | `uncentred_fwht16_nvfp4` | `0.0%` | `0.102295` | `0.101737` | `587` | `0.4506` |
| `realistic_llm_dc_shifted` | `mcfwht16_nvfp4` | `0.0%` | `0.091369` | `0.090965` | `539` | `0.4028` |
| `realistic_llm_dc_shifted` | **`adaptive_crest_mcfwht16_nvfp4`** | **`10.03%`** | **`0.091274`** | **`0.090719`** | **`533`** | **`0.4015`** |
| `realistic_llm_dc_shifted` | `random_1bit_gate_null` (3-seed) | `9.99%` | `0.091964` | `0.091488` | `528` | `0.4051` |
| `heavy_tail_outliers` | `plain_nvfp4` | `100.0%` | `0.090946` | `0.090905` | `505` | `0.1242` |
| `heavy_tail_outliers` | `uncentred_fwht16_nvfp4` | `0.0%` | `0.098863` | `0.098846` | `560` | `0.1341` |
| `heavy_tail_outliers` | `mcfwht16_nvfp4` | `0.0%` | `0.095159` | `0.095172` | `552` | `0.1291` |
| `heavy_tail_outliers` | **`adaptive_crest_mcfwht16_nvfp4`** | **`22.71%`** | **`0.090010`** | **`0.090003`** | **`531`** | **`0.1230`** |
| `heavy_tail_outliers` | `random_1bit_gate_null` (3-seed) | `22.68%` | `0.094194` | `0.094269` | `534` | `0.1281` |
| `attention_sink_1sparse` | `plain_nvfp4` | `100.0%` | `0.093726` | `0.093851` | `529` | `0.5660` |
| `attention_sink_1sparse` | `uncentred_fwht16_nvfp4` | `0.0%` | `0.118794` | `0.118713` | `702` | `0.7162` |
| `attention_sink_1sparse` | `mcfwht16_nvfp4` | `0.0%` | `0.114591` | `0.114675` | `683` | `0.6916` |
| `attention_sink_1sparse` | **`adaptive_crest_mcfwht16_nvfp4`** | **`100.0%`** | **`0.093726`** | **`0.093851`** | **`529`** | **`0.5660`** |
| `bimodal_dc_cliff` | `plain_nvfp4` | `100.0%` | `0.027345` | `0.028475` | `1,019` | `0.2569` |
| `bimodal_dc_cliff` | `uncentred_fwht16_nvfp4` | `0.0%` | `0.020822` | `0.021735` | `709` | `0.1992` |
| `bimodal_dc_cliff` | `mcfwht16_nvfp4` | `0.0%` | `0.001901` | `0.001991` | `81` | `0.0182` |
| `bimodal_dc_cliff` | **`adaptive_crest_mcfwht16_nvfp4`** | **`0.0%`** | **`0.001901`** | **`0.001991`** | **`81`** | **`0.0182`** |
| `mixed_transformer_layer_50_50` | `plain_nvfp4` | `100.0%` | `0.093161` | `0.093976` | `524` | `0.4636` |
| `mixed_transformer_layer_50_50` | `uncentred_fwht16_nvfp4` | `0.0%` | `0.112796` | `0.113795` | `711` | `0.5618` |
| `mixed_transformer_layer_50_50` | `mcfwht16_nvfp4` | `0.0%` | `0.106051` | `0.107129` | `670` | `0.5288` |
| `mixed_transformer_layer_50_50` | **`adaptive_crest_mcfwht16_nvfp4`** | **`56.30%`** | **`0.088390`** | **`0.089161`** | **`520`** | **`0.4401`** |
| `mixed_transformer_layer_50_50` | `random_1bit_gate_null` (3-seed) | `56.27%` | `0.099026` | `0.099876` | `578` | `0.4928` |

The adaptive gate achieves the lowest (or tied-lowest) reconstruction and linear-projection relative $L_2$ error across all five regimes without per-regime tuning: it bypasses `100.0%` of 1-sparse attention-sink blocks (`-18.2%` L2 error and `-22.5%` argmax flips vs `mcfwht16_nvfp4`), bypasses `0.0%` of bimodal DC-cliff blocks (retaining the full `14.4x` L2 and `12.6x` flip-rate rescue over plain `NVFP4`), and on the `50/50` mixed transformer layer cuts reconstruction error by **`-16.7%` vs `mcfwht16_nvfp4`**, **`-10.7%` vs the matched-rate random null** (`-10.0%` fewer argmax flips), and **`-5.1%` vs `plain_nvfp4`**.

### Sustained Bandwidth, `ncu` Counters & 10 Hz Steady-State NVML Energy (`8,192 x 4,096`)

All eight sustained phases ran `>= 9,761` iterations (`~2.2 s` per phase) following a `2.0 s` warmup so every kernel sat squarely on the `165 W` board power rail (`n = 22–23` samples per phase):

| Kernel (`sm_120a`, `8192 x 4096`) | Regs (`ncu`) | Static SMEM / Shared Ops | Spills (`LDL`/`STL`) | `ncu` Active Warps | `ncu` DRAM SOL | Wall Time (ms) | Tax vs Plain | Eff. BW (GB/s) | Steady NVML (W, `n`) | Board Energy (J/GB) | Board Energy ($\mu\mathrm{J}/\mathrm{tok}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k_nvfp4_plain_v4` | 19 | `0 B` / `0` | `0 / 0` | `86.56%` | `93.88%` | `0.2044` | `0.00%` | `748.8` | `165.14` (`22`) | `0.22049` | `4.1206` |
| `k_nvfp4_fwht16_unc_v4` | 22 | `0 B` / `0` | `0 / 0` | `85.98%` | `94.02%` | `0.2047` | `+0.12%` | `747.9` | `165.00` (`22`) | `0.22062` | `4.1230` |
| `k_nvfp4_mcfwht16_v4` | 24 | `0 B` / `0` | `0 / 0` | `85.80%` | `93.97%` | `0.2161` | `+5.70%` | `747.2` | `165.00` (`22`) | `0.22081` | `4.3526` |
| **`k_adaptive_mcfwht_nvfp4` (mixed 50/50)** | **29** | **`0 B` / `0`** | **`0 / 0`** | **`86.69%`** | **`93.75%`** | **`0.2168`** | **`+6.05%`** | **`746.0`** | **`164.97` (`22`)** | **`0.22113`** | **`4.3660`** |
| `k_adaptive_mcfwht_nvfp4` (DC-shifted) | 29 | `0 B` / `0` | `0 / 0` | — | — | `0.2168` | `+6.05%` | `746.0` | `166.22` (`22`) | `0.22280` | `4.3990` |
| `k_adaptive_mcfwht_nvfp4` (sink 100%) | 29 | `0 B` / `0` | `0 / 0` | — | — | `0.2166` | `+5.93%` | `746.8` | `165.51` (`23`) | `0.22164` | `4.3760` |
| `k_random_gate_null_nvfp4` | 24 | `0 B` / `0` | `0 / 0` | `90.42%` | `93.95%` | `0.2167` | `+5.98%` | `746.5` | `164.98` (`23`) | `0.22104` | `4.3642` |
| `k_adaptive_mcfwht_dequant` | 22 | `0 B` / `0` | `0 / 0` | `92.21%` | `84.13%` | `0.2253` | `+10.19%` | `718.0` | `164.67` (`22`) | `0.22938` | `4.5289` |

Adding the 1-bit crest gate on top of `k_nvfp4_mcfwht16_v4` costs **`+0.32%` wall time** (`0.2168` vs `0.2161` ms) and **`+0.14%` J/GB** (`0.22113` vs `0.22081` J/GB) at `93.75%` DRAM speed-of-light, with `0` local spills and `0` shared-memory instructions.

---

## 3. Standalone 16-Lane Block-16 `MC-FWHT + NVFP4` Microbenchmark (`nvfp4_mcfwht_sm120`)

Compiling the standalone 16-lane sub-warp microbenchmark on `CUDA 13.2` (`sm_120a`) immediately surfaced an inline-PTX bug: `asm("cvt.rn.satfinite.e2m1x2.f32 %0, %1, %2;" : "=h"(packed16) ...)` fails `ptxas` assembly with `Arguments mismatch for instruction 'cvt'` because `cvt.rn.satfinite.e2m1x2.f32` writes to a `.b8` destination register rather than `.b16`. Switching `pack_e2m1x2_hw` to the official `<cuda_fp4.h>` intrinsic `__nv_cvt_float2_to_fp4x2(..., __NV_E2M1, cudaRoundNearest)` compiles cleanly to native `F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C` with `19` registers and `0` spills across all three template modes (`<0>`, `<1>`, `<2>`):

- **Exact W5 DC-rescue witness:** CPU reference (`golden_cpu_ref.json`) and live `sm_120a` silicon (`sm120_bench_receipt.json`) agree to full precision: `naive = 0.23437500`, `fwht_unc = 0.04687500`, `mc_fwht = 0.00012207`, giving **`384.000x` lower block $L_2^2$ error** for mean-centred vs uncentred `FWHT_16`.
- **Live `16,384 x 4,096` throughput & root `ncu` Gate G4:** `naive = 0.4926 ms` (`621.57 GB/s`, `75.78%` DRAM SOL), `fwht_unc = 0.5447 ms` (`562.06 GB/s`, `68.96%` DRAM SOL), `mc_fwht = 0.6387 ms` (`492.51 GB/s`, `60.42%` DRAM SOL), with **`0` shared-memory loads, `0` shared-memory stores, `0 B` static SMEM, and `0` local spills** across all three kernels. Comparing against Section 2 (`746.0 GB/s`, `93.75%` DRAM SOL) directly quantifies the value of the `float4` 4-lane-per-block vectorised layout: `1.51x` higher GDDR7 throughput on the same silicon.

---

## Board-Level NVML Telemetry Disclaimer & Scope Boundaries

All wattage and energy figures (`W`, `J/GB`, $\mu\mathrm{J}/\mathrm{tok}$) are sampled at ~10 Hz through `libnvidia-ml.so.1` and reflect **total GPU board rail draw**—including idle/static leakage, GDDR7 memory rails, PCIe/VRM/cooling losses, and board-sensor averaging latency—rather than isolated on-die logic or Landauer energy. Accuracy numbers in Section 2 evaluate synthetic controlled distributions constructed to isolate DC shift, heavy tails, 1-sparse attention sinks, bimodal DC cliffs, and 50/50 mixed layers; end-to-end perplexity and downstream task behaviour on trained weights are outside the scope of this kernel study.

---

## Offline Verification & Reproducibility

Every committed receipt under `receipts/` is covered by `receipts/SHA256SUMS` (`22` files). The offline pure-stdlib verifier and 16-mutant tamper-refusal suite require no GPU and run identically across `-I -B`, `-I -O -B`, and `-I -B -W error`:

```bash
cd studies/sm120_tubeguard_adaptive_nvfp4/receipts && sha256sum -c SHA256SUMS
cd -
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  python3 $flags studies/sm120_tubeguard_adaptive_nvfp4/verify/verify_sm120_tubeguard.py --json
  python3 $flags studies/sm120_tubeguard_adaptive_nvfp4/tests/test_sm120_tubeguard_mutations.py
done
```

To reproduce all raw receipts from scratch on a Blackwell `sm_120a` host with CUDA `13.2`, `cuobjdump`, `nvdisasm`, and root `ncu`:

```bash
bash studies/sm120_tubeguard_adaptive_nvfp4/cuda/run_all_sm120.sh
```
