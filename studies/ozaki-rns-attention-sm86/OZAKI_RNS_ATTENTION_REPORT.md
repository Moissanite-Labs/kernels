# Ozaki FP16-Tensor-Core Split and RNS-CRT Exact Attention on Consumer Ampere (`SM_86`)

## 1. Executive Summary and Kill-Gate Verdicts

This report evaluates whether braiding **Ozaki FP16-Tensor-Core split matrix multiplication** (`k = 3, 4, 5, 6` mantissa slices) and **INT8-Tensor-Core Residue Number System / Chinese Remainder Theorem (`rns62`) exact accumulation of quantized integers** eliminates catastrophic outlier cancellation in long-context attention (`Q K^T` and `P V`).

The braid pairs these kernels with a max-shifted binary64 softmax with a conditional error calculation using the observed CUDA 13.3 ULP table. The archived run records torch 2.15.0+cu132; actual CUDA runtime version is unknown, and the observed maximum is not a proven bound.

The target hardware is a real **NVIDIA GeForce RTX 3080 Laptop GPU (`SM_86`, 8 GiB VRAM)**, whose FP64 pipeline runs at `1/64` rate, and the question includes whether the braided kernels outperform it.

Across 96 multi-seed main benchmark configurations (`seq_len` in `{512, 1024, 2048, 4096}`, `d_head` in `{64, 128}`, target condition numbers `kappa` in `{10, 10^4, 10^7, 10^{10}}`, out-of-sample seeds `{101, 202, 303}`), 60 fine-grid condition-number crossover points, 4 exact rational (`fractions.Fraction`) CPU oracle witnesses, and 6 planted fault-injection negative controls, the real-silicon verdicts are:

| Kill Gate | Criterion | Verdict | Measured Silicon Evidence (`RTX 3080 SM_86`, 3 seeds) |
|---|---|---|---|
| **G1: Accuracy Recovery** | At `cond = 10^7`, where BF16/FP16 collapse (`rel_err > 1e-1` or `NaN` / flips `> 20%`) and FP32 loses digits, achieve `<= 1e-9` rel. err and `0%` top-5 rank flips vs FP64. | **PASS** | BF16 (`min rel_err = 0.220`, `99.1%` top-5 flips), FP16 (`min 0.220`, up to `23.0` / `99.8%` flips), TF32 (`17.9`, `99.5%` flips), FP32-strict (`0.148`, `96.5%` flips) all collapse. **`ozaki_k6` (`max 1.255e-10`), `hybrid_rns62` (`max 1.215e-10`), and `rns62_full` (`max 1.215e-10`) all clear `<= 1e-9` with `0.00%` top-1 and `0.00%` top-5 rank flips across every tested shape and seed**, against FP64. See Section 4 for limited, seed-101 reference comparisons. |
| **G2: Consumer Ampere Speedup vs FP64** | On `seq_len = 2048..4096`, Ozaki FP16-TC (`k = 4..6`) achieves `>= 5x` wall-clock speedup over FP64. | **FALSIFIED** | Only `ozaki_k3` (6 TC GEMMs) clears `5x` on `Q K^T` (`5.94x` mean at `N=4096, d=128`; `6.27x` peak at `N=2048, d=128`). For `k = 4, 5, 6` at `N=4096, d=128`, `Q K^T` reaches **`4.31x`, `3.26x`, and `2.61x`** (`2.47x`, `2.00x`, and `1.64x` end-to-end). Across the full N=2048/4096 window, mean QK speedups are 3.07x / 2.12x / 1.50x, minima 1.86x / 0.98x / 0.43x; end-to-end minima 1.35x / 0.97x / 0.59x. The original roofline ceiling was rejected by the audit; replacement estimates are conditional predictions. |
| **G3: Honest Crossover `kappa*` and Null Overhead** | Report sampled error-threshold crossings and matched well-conditioned null overhead. | **MEASUREMENT ONLY** | Sampled first `1e-3` error crossings (`N=2048, d=128`): BF16 `10^1`, FP16/TF32 `10^2`, FP32-strict `10^5`, `ozaki_k3` `10^6`, `ozaki_k4` `10^9`, and `ozaki_k5`/`ozaki_k6`/`hybrid_rns62` never cross up to `10^{10}`. On the well-conditioned null (`N=4096, d=128`), `ozaki_k6` costs `15.83x` FP16 (`16.33x` TF32, `14.43x` FP32) whilst saving `1.64x` over FP64; `hybrid_rns62` auto-detects `0` outlier channels and runs at `13.17x` FP16 (`1.97x` faster than FP64). |

## 2. Braided Kernel Architecture

### 2.1 Zero-FP64-Loop Integer-Diagonal Ozaki FP16-Tensor-Core Split GEMM (`ozaki_k3..k6`)

Standard multi-slice Ozaki implementations accumulate `k(k+1)/2` FP16 Tensor-Core outputs into FP64 global memory or perform Double-Double additions per slice pair. On consumer Ampere (`SM_86`), where FP64 throughput is `1/64` of FP32 (`~260 GFLOP/s` measured) and memory traffic dominates shallow attention shapes (`d_head = 64, 128`), both designs bottleneck severely.

Our fused Triton implementation (`ozaki_rns_attention_sm86.py`) eliminates **all** FP64 arithmetic from the inner slice-pair and reduction loops:

1. **1-Pass Fixed-Shift Splitting (`_ozaki_split_smallk_kernel` / `_ozaki_split_largek_kernel`):** For each row `i` with `m0_i = ceil(log2(max_r |A_{i,r}|))`, we extract `k` exact FP16 integer slices `q_s in [-2^b, 2^b]` via exact power-of-two scaling, IEEE-754 round-to-nearest-even (`cvt.rni.f64.f64`), and Sterbenz-exact FP64 subtraction (`sub.rn.f64`). Each slice captures `S = b + 1` mantissa bits:

   - `Q K^T` (`K = 64, 128`): `b = 9` (`|q| <= 512 <= 2048`, `S = 10` bits/slice, **`60` bits at `k = 6`**, exceeding FP64's 53-bit significand), chunk size `K_chunk = 64` so `64 * 512^2 = 2^24` is bit-exact in Tensor-Core FP32 accumulation.

   - `P V` (`K = 512..4096`): `b = 8` (`|q| <= 256`, `S = 9` bits/slice, **`54` bits at `k = 6`**), chunk size `K_chunk = 256` so `256 * 256^2 = 2^24` is bit-exact in FP32 accumulation.

2. **Exact Diagonal Grouping in Full-Rate `int32` (`_ozaki_fp16_tc_gemm_kernel`):** Under fixed-shift splitting, every pair `(s, t)` on the same diagonal `d = s + t` shares the identical scale `2^(m_{A,i} + m_{B,j} - 2b - d*S)`.

   Each `K_chunk` Tensor-Core FP32 dot (`<= 2^24`) casts bit-identically to full-rate `int32` and sums across all `d + 1` diagonal pairs with non-overflow headroom for the tested dimensions only (`21.3x` at `K=64`, `10.7x` at `K=128`, `1.33x` at `K=4096, k=6`).

3. **Zero-Cancellation Two-Limb `int64` Collapse:** The `k <= 6` diagonals pack into two exact `int64` limbs (`H = D_0 2^{2S} + D_1 2^S + D_2`, `L = D_3 2^{2S} + D_4 2^S + D_5`, both `< 2^{50} < 2^{53}`).

   Signed carry propagation (`carry = L >> 3S`, `L_rem = L - (carry << 3S)`, `H_corr = H + carry`) resolves arbitrary catastrophic cancellation up to `79` bits strictly in `int64`, emitting the final FP64 output using FP64 collapse operations followed by the FP64 row-scale and alpha multiplications; no claim of only three FP64 instructions per output.

The archived run reports that across all four `64 x 64` witnesses (`cond = 10, 10^4, 10^7, 10^{10}`), the GPU kernel output matched both our CPU integer reference (two exported 8×8 corners were independently checked against Fraction) with **exact `0.0` discrepancy (bit-for-bit identical)**.

### 2.2 Hybrid Outlier-Split + `rns62` INT8-TC Exact CRT (`hybrid_rns62` & `rns62_full`)

- **`rns62_full`:** Encodes every row of `Q` and `K` onto 62-bit power-of-two integer grids across 18 pairwise-coprime moduli `<= 256` (141-bit modulus product, providing `2*62 = 124` product bits + `9` redundant Cauchy-Schwarz tamper-detection bits).

  It executes pointer-tiled Ampere INT8 Tensor-Core GEMMs (`64x64x64`, Barrett unsigned reduction via `tl.umulhi`) and reconstructs normalised Double-Double `(hi, lo)` outputs in 4 base-`2^{38}` limbs via non-contracted PTX FP64 arithmetic.

- **`hybrid_rns62`:** Computes per-channel peak product `c_r = max_i |Q_{i,r}| * max_j |K_{j,r}|` (zero oracle knowledge) and routes any spiked channel (`c_r > 64 * median(c)`) to exact `rns62` INT8-TC CRT whilst keeping well-conditioned semantic channels on fused `ozaki_k5` FP16-TC.

  On Regime 1, the router automatically isolates all `4/4` planted outlier channels; on the Regime 2 null, it detects `0` outlier channels and bypasses `rns62` completely.

### 2.3 `glibc244.pdf` Table 3 Softmax ULP Gate

Anchored to the canonical 192-cell `glibc244.pdf` Table 3 (binary64, SHA-256 `b9a1437e0f53d3569c42f12da6f95aad6891f03420db52484ce9464d78fb9f9f`):

- **Reported CUDA 13.3 binary64 exp observed maximum:** 0.928 ULP. Treating it as an assumed bound for normal values, not a proven worst-case bound, By Muller's inequality (`ulp(y) <= 2 u |y|`, `u = 2^{-53}`), relative error is bounded by `delta_exp = 1.856 u < 3.1 u` (Zimmermann margin `1.244 u`). Companion audited bounds: `expm1 = 1.18`, `log = 0.564`, `log1p = 1.50`, `tanh = 1.48`, `hypot = 1.89`, `sqrt = 0.500`, `rsqrt = 0.510` ULP.

- **Max-Shifted Binary64 Softmax Relative Error Bound:** Shifting `x_j = s_j - max_k s_k <= 0` maps all exponentials into `(0, 1]` with `Z = sum exp(x_j) in [1, N]`, avoiding exponential overflow; sufficiently negative shifted inputs can still underflow.

  Conditional on the assumed exp error bound and normal-range arithmetic with exact shifted inputs, the calculated relative-error bound is `((1 + delta_exp)/(1 - delta_exp)) * ((1 + u)/(1 - gamma_{N-1})) - 1`: **`2.278e-13`** at `N = 2048` and **`4.552e-13`** at `N = 4096`.

  Measured row-sum conservation error across all FP64/Ozaki/RNS runs was `<= 4.44e-16` (`4 u`).

- **KL Lipschitz Bound:** By Taylor's theorem and Popoviciu's variance inequality, score perturbation `|delta s_j| <= Delta_s` induces `KL(P || P_hat) <= 0.5 * Delta_s^2` (`5.0e-19` at `Delta_s = 10^{-9}`).

## 3. Hardware Environment and NVML Telemetry (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

All GPU measurements were collected in a **single consolidated 1-pass run** under a hardware resource guard (300 s settle wait, idle-GPU requirement, 12 GiB minimum free memory, 360 s timeout) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `HF_HUB_OFFLINE=1`:

- **Device:** NVIDIA GeForce RTX 3080 Laptop GPU (`SM_86`, 8,192 MiB GDDR6, driver `615.78.08`, PyTorch `2.15.0+cu132`, Triton `3.9.0`, Python `3.12.16`).

- **Power / Energy Methodology:** Explicitly tagged **`UNCONTROLLED_LAPTOP_NOT_CLAIMED`** (mobile chassis power envelope, dynamic boost 210 to 1,710 MHz SM / 405 to 6,001 MHz mem, 57 C to 70 C).

- **Run Telemetry:** `nvml_avg_power_w = 55.185 W` (13 samples: idle `13.447 W`, active `64.4` to `78.3 W`, post-teardown `41.582 W`), `wall_seconds = 104.367 s`, `energy_j_run = 5,759.56 J` (`energy_wh_run = 1.59988 Wh`), estimated by multiplying the mean of 13 point samples by elapsed wall time, not integrated power.

- **Run-average power × latency estimates per token / op (not pipeline measurements) (`N = 4096, d = 128`, `UNCONTROLLED_LAPTOP_NOT_CLAIMED`):** FP16 `19.8 uJ/tok` (`9.45 pJ/op`), FP64 `513.4 uJ/tok` (`244.8 pJ/op`), `ozaki_k4` `208.7 uJ/tok` (`99.5 pJ/op`), `ozaki_k5` `256.1 uJ/tok` (`122.1 pJ/op`), `ozaki_k6` `313.6 uJ/tok` (`149.6 pJ/op`), `hybrid_rns62` (null) `260.9 uJ/tok` (`124.4 pJ/op`).

- **VRAM Hygiene:** `peak_vram_mib = 1,444.16 MiB` (`1,514,315,264 B` alloc / `1,642,070,016 B` reserved, strictly `< 4 GiB`); post-teardown `teardown_vram_allocated_bytes = 0`, `teardown_vram_reserved_bytes = 0`, and post-exit `nvidia-smi` confirmed **`2 MiB`** resident (`< 50 MiB`).

## 4. Archived reference comparisons

Seed 101 only: N=64 Fraction is independent; rns84 is from the same GPU kernel family and not an independent oracle. The table reports archived full matrices, not CPU-replayed results. At cond=10^7, FP64-error / pipeline-error ratios in the four rns84 cells (N=512/1024; d=64/128) are k6 3.87–6.23x, hybrid 11,733–12,276x, rns62_full 92,650–129,348x; the corresponding N=64 Fraction witness ratios are 6.35x, 12,065x, 129,189x. At cond=10^10 the four rns84 ranges are 3.95–6.61x, 11.73–12.24 million x, and 2.96–4.25 million x respectively. The Fraction ratios are 6.77x, 11.75 million x, and 4.12 million x. At cond=10, hybrid is ~35x less accurate than FP64, so gains are not uniform.

Because hardware FP64 itself loses `~log10(kappa)` digits under catastrophic cancellation, comparing only against FP64 masks true accuracy at `kappa >= 10^7`. Below are archived Frobenius relative errors against the `fractions.Fraction` CPU oracle (`N = 64, d = 64`, seed `101`) and against the related `rns84` GPU reference (`N = 1024, d = 128`, seed `101`):

| Target `kappa` | Oracle | `fp64` (HW) | `ozaki_k4` | `ozaki_k5` | `ozaki_k6` | `rns62_full` | `hybrid_rns62` | Best Gain over HW FP64 |
|---|---|---|---|---|---|---|---|---|
| `10` (`N=64, d=64`) | Exact `Fraction` | `2.64e-16` | `8.28e-12` | `9.18e-15` | **`2.95e-17`** | **`1.94e-18`** | `9.18e-15` | **`136x`** (`rns62_full`) |
| `10^4` (`N=64, d=64`) | Exact `Fraction` | `1.05e-13` | `1.62e-08` | `1.85e-11` | **`1.97e-14`** | **`3.71e-17`** | **`8.73e-15`** | **`2,822x`** (`rns62_full`) |
| `10^7` (`N=64, d=64`) | Exact `Fraction` | `1.05e-10` | `1.13e-05` | `1.48e-08` | **`1.66e-11`** | **`8.15e-16`** | **`8.73e-15`** | **`129,189x`** (`rns62_full`) |
| `10^{10}` (`N=64, d=64`) | Exact `Fraction` | `1.03e-07` | `1.01e-02` | `1.33e-05` | **`1.52e-08`** | **`2.49e-14`** | **`8.73e-15`** | **`11,750,245x`** (`hybrid_rns62`) |
| `10^7` (`N=1024, d=128`) | 168-bit `rns84` | `1.22e-10` | n/a | `2.70e-08` | **`3.14e-11`** | **`1.30e-15`** | **`9.91e-15`** | **`93,520x`** (`rns62_full`) |
| `10^{10}` (`N=1024, d=128`) | 168-bit `rns84` | `1.21e-07` | n/a | `2.60e-05` | **`3.08e-08`** | **`4.06e-14`** | **`9.91e-15`** | **`12,240,178x`** (`hybrid_rns62`) |

**Key numerical finding:** At `cond = 10^{10}`, **`hybrid_rns62` beats even full-width `rns62_full` by `2.85x` to `4.09x`** (`8.73e-15` vs `2.49e-14` on `d=64`; `9.91e-15` vs `4.06e-14` on `d=128`) and beats hardware FP64 by **`1.22e7x`**.

In `rns62_full`, the shared row exponent (`row_exp = 44`) set by `10^5` outliers quantises the `O(1)` semantic channels at step `2^{-44} = 5.68e-14` (whilst encoding the `10^5` outliers with zero quantisation error since their FP64 LSB is `2^{-35} > 2^{-44}`).

By routing semantic channels to their own `O(1)` Ozaki `k=5` scale, `hybrid_rns62` reduces it in the archived examples; no uniform dominance is established.

## 5. Long-Context Accuracy, Rank Preservation, and Overhead (Regimes 1, 2, 3)

### 5.1 Regime 1 & Regime 3: `N = 4096, d = 128, cond = 10^7` (3-Seed Mean `[101, 202, 303]`)

Measured median dot-product condition number: `1.01e7` (`4` spiked channels, amplitude `alpha = 3,641.19`).

| Pipeline | `Q K^T` ms | `Q K^T` vs FP64 | Softmax ms | `P V` ms | Total ms | Total GFLOP/s | Total vs FP64 | Total vs FP16 | `Q K^T` Rel. Err (vs FP64) | `O = P V` Rel. Err | Mean KL | Top-1 Flip | Top-5 Flip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bf16` | `0.34` | `48.88x` | `0.95` | `0.13` | `1.42` | `6,064.1` | `26.90x` | `0.96x` | `2.24e-01` | `2.53e-01` | `2.52e-02` | `38.09%` | `99.07%` |
| `fp16` | `0.34` | `48.81x` | `0.95` | `0.18` | `1.47` | `5,831.8` | `25.87x` | `1.00x` | `2.30e+01` | `2.48e+01` | `5.14e+02` | `84.59%` | `99.78%` |
| `tf32` | `0.79` | `20.92x` | `0.38` | `0.25` | `1.42` | `6,036.0` | `26.78x` | `0.97x` | `1.79e+01` | `2.17e+01` | `3.96e+02` | `73.38%` | `99.50%` |
| `fp32_strict` | `0.81` | `20.54x` | `0.38` | `0.42` | `1.60` | `5,355.4` | `23.76x` | `1.09x` | `1.48e-01` | `1.80e-01` | `1.10e-02` | `26.86%` | `96.53%` |
| `fp64` (ref) | `16.54` | `1.00x` | `4.27` | `17.30` | `38.10` | `225.4` | `1.00x` | `25.87x` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00%` | `0.00%` |
| `ozaki_k3` | `2.79` | **`5.94x`** | `4.49` | `5.34` | `12.62` | `680.8` | `3.02x` | `8.57x` | `7.64e-03` | `9.08e-03` | `2.95e-05` | `1.56%` | `18.97%` |
| `ozaki_k4` | `3.84` | `4.31x` | `4.36` | `7.21` | `15.42` | `557.2` | `2.47x` | `10.46x` | `2.00e-05` | `2.35e-05` | `2.02e-10` | `0.00%` | `0.06%` |
| `ozaki_k5` | `5.08` | `3.26x` | `4.37` | `9.62` | `19.07` | `450.6` | `2.00x` | `12.94x` | `2.66e-08` | `3.13e-08` | `3.59e-16` | **`0.00%`** | **`0.00%`** |
| **`ozaki_k6`** | `6.34` | `2.61x` | `4.37` | `12.52` | `23.24` | `369.6` | `1.64x` | `15.78x` | **`1.25e-10`** | **`1.45e-10`** | **`5.25e-17`** | **`0.00%`** | **`0.00%`** |
| `hybrid_rns62` | `34.59` | `0.48x` | `4.27` | `9.68` | `48.55` | `176.9` | `0.78x` | `32.96x` | **`1.21e-10`** | **`1.41e-10`** | **`5.26e-17`** | **`0.00%`** | **`0.00%`** |
| `rns62_full` | `28.94` | `0.57x` | `4.32` | `9.72` | `42.98` | `199.8` | `0.89x` | `29.18x` | **`1.21e-10`** | **`1.41e-10`** | **`5.14e-17`** | **`0.00%`** | **`0.00%`** |

At `cond = 10^{10}`, `fp16` overflows completely to `NaN/Inf` and `fp32_strict` blows up to `65.5` rel. err with `99.98%` top-1 flips, whereas `ozaki_k6`, `hybrid_rns62`, and `rns62_full` maintain **`0.00%` top-1 and `0.00%` top-5 flips**, differing from FP64 by `1.21e-7` solely because hardware FP64 itself has `1.21e-7` rounding error.

### 5.2 Regime 2: Matched Well-Conditioned Null (`N = 4096, d = 128, kappa ~ 10`, 3-Seed Mean)

No cherry-picking: exact honest overhead when no outliers exist.

| Pipeline | Total ms | Speedup vs FP64 | Slowdown vs FP16 | Slowdown vs TF32 | Slowdown vs FP32-strict | `Q K^T` Rel. Err | Top-5 Flip |
|---|---|---|---|---|---|---|---|
| `bf16` | `1.42` | `26.88x` | `0.96x` | `0.99x` | `0.88x` | `3.32e-03` | `23.87%` |
| `fp16` | `1.47` | `25.91x` | `1.00x` | `1.03x` | `0.91x` | `4.15e-04` | `3.43%` |
| `tf32` | `1.43` | `26.74x` | `0.97x` | `1.00x` | `0.88x` | `2.94e-04` | `0.85%` |
| `fp32_strict` | `1.61` | `23.62x` | `1.10x` | `1.13x` | `1.00x` | `2.09e-07` | `0.00%` |
| `fp64` | `38.11` | `1.00x` | `25.91x` | `26.74x` | `23.62x` | `0.00e+00` | `0.00%` |
| `ozaki_k3` | `12.70` | `3.00x` | `8.64x` | `8.91x` | `7.87x` | `7.82e-09` | `0.00%` |
| `ozaki_k4` | `15.49` | `2.46x` | `10.53x` | `10.87x` | `9.60x` | `9.11e-12` | `0.00%` |
| `ozaki_k5` | `19.01` | `2.00x` | `12.93x` | `13.34x` | `11.78x` | `1.01e-14` | `0.00%` |
| `ozaki_k6` | `23.28` | `1.64x` | `15.83x` | `16.33x` | `14.43x` | `3.87e-16` | `0.00%` |
| `hybrid_rns62` (0 outliers) | `19.37` | `1.97x` | `13.17x` | `13.59x` | `12.00x` | `1.01e-14` | `0.00%` |
| `rns62_full` | `42.91` | `0.89x` | `29.18x` | `30.11x` | `26.59x` | `3.86e-16` | `0.00%` |

### 5.3 Exact Condition-Number Crossover `kappa*` (`N = 2048, d = 128`, 3-Seed Mean)

| Pipeline | `kappa*` (`rel_err > 1e-3`) | `kappa*` (`rel_err > 1e-1` collapse) | `kappa*` (`top-5 flips > 1%`) |
|---|---|---|---|
| `bf16` | `10^1` (`3.32e-3`, `21.2%` flips even on null!) | `10^3` (`0.54`, `100%` flips) | `10^1` |
| `fp16` | `10^2` (`9.27e-3`, `21.2%` flips) | `10^4` (`0.64`, `100%` flips; `NaN` at `10^9`) | `10^1` (`3.0%` flips) |
| `tf32` | `10^2` (`9.27e-3`, `20.8%` flips) | `10^4` (`0.64`, `100%` flips) | `10^2` (`20.8%` flips) |
| `fp32_strict` | `10^5` (`1.28e-3`, `3.5%` flips) | `10^7` (`0.15`, `95.2%` flips) | `10^5` (`3.5%` flips) |
| `ozaki_k3` (6 GEMMs) | `10^6` (`1.53e-3`, `4.1%` flips) | `10^9` (`0.34`, `99.8%` flips) | `10^6` (`4.1%` flips) |
| `ozaki_k4` (10 GEMMs) | `10^9` (`1.37e-3`, `3.7%` flips) | `> 10^{10}` (`1.86e-2` at `10^{10}`) | `10^9` (`3.7%` flips) |
| `ozaki_k5` (15 GEMMs) | `> 10^{10}` (`2.56e-5` at `10^{10}`) | `> 10^{10}` | `> 10^{10}` (`0.1%` at `10^{10}`) |
| `ozaki_k6` / `hybrid_rns62` | **`> 10^{10}`** (`<= 1.25e-7` vs FP64; `<= 9.9e-15` exact) | **`> 10^{10}`** | **`> 10^{10}` (`0.0%` flips)** |

**Operational routing policy:** Use standard FP16/BF16 for `kappa <= 10`, strict FP32 (`1.60 ms`, `1.09x` FP16) for `10 < kappa <= 10^4`, `ozaki_k4` (`4.31x` faster than FP64 on `Q K^T`) for `10^4 < kappa <= 10^6`, `ozaki_k5`/`ozaki_k6` (`2.61x` to `3.26x` faster than FP64 on `Q K^T`) for `10^6 < kappa <= 10^8`, and `hybrid_rns62` when exact recovery beyond FP64 precision is needed at `kappa >= 10^9`.

## 6. Forensics Diagnosis: Why Kill Gate G2 (`>= 5x` for `k = 4..6`) Was Falsified on `SM_86`

Rather than hiding or tuning away the G2 falsification, the archive suggests candidate bottlenecks (not independently profiled) on the RTX 3080 Laptop (`SM_86`):

1. **Shallow-K ratio:** The archived single cuBLAS FP16/FP64 ratio is 48.8x at N=4096,d=128. Dividing it by 21 assumes each fused slice pair pays standalone output traffic; the separate audit rejects this as a physical ceiling. Alternative sustained-rate estimates are predictions, not measurements. No silicon impossibility or demonstrated speedup beyond this prototype follows.

2. **Amdahl Floor from Unfused Binary64 Softmax (`4.37 ms`):** On `N = 4096`, `P` occupies `128 MiB` in FP64. The multi-pass binary64 `safe_softmax_fp64` moves `~1 GiB` across GDDR6 (`4.37 ms`), alone consuming `11.5%` of FP64 total runtime and capping any end-to-end attention speedup.

3. **L2 Cache Thrashing on `P V` (`192 MiB` FP16 Slices vs `4 MiB` L2):** Slicing the `4096 x 4096` matrix `P` produces `k * 32 MiB` (`192 MiB` at `k = 6`), which spills completely out of GA104's `4 MiB` L2 cache across 21 triangular slice passes (`12.52 ms` vs `17.30 ms` FP64 = `1.38x`).

   Fusing softmax directly into an online FlashAttention-style Ozaki tile loop would eliminate the `128 MiB` `S`/`P` HBM materialisation and `192 MiB` slice buffer.

4. **Triton Unrolling Register-Spill Cliff at `d = 64` (`SINGLE_K = True`):** Surprisingly, `ozaki_k6` at `N = 4096, d = 64` (`2.15 GFLOP`) took `20.23 ms` (`0.45x` FP64), **`3.2x` slower than `d = 128` (`6.34 ms`, twice the FLOPs!)**.

   When `SINGLE_K = True`, Triton fully unrolled all 21 straight-line `tl.load`/`tl.dot` blocks without a scoping `for k0` loop, hoisting loads and overflowing the 255-register/thread `SM_86` budget into local memory. Keeping a runtime `k0` loop (`d = 128`) eliminated spilling completely.

5. **`O(N^2)` CRT Amortisation Deficit for `rns62` on Shallow Attention:** In prior square-GEMM (`1024^3`) tests, `rns62` beat FP64 by `2.57x` because `O(N^2)` CRT reconstruction was amortised over `K = 1024`.

   On `N = 4096, d = 128`, `K` is `8x` shallower while `N^2` is `16x` larger, so 18-modulus CRT (`~72` FP64 FMAs/element + `288 MiB` residue traffic) takes `28.9 ms` (`0.57x` FP64).

   This arithmetic operation count is not a universal timing bound; the archived timings are shape dependent.

## 7. Adversarial Negative Controls and Independent R4 Verification

### 7.1 Six GPU Fault-Injection Negative Controls (`6/6 = 100%` Caught)

| ID | Planted Bug / Null | Measured Trigger | Caught |
|---|---|---|---|
| `NC1_UNSPLIT_FP16_OVERFLOW` | `1e5` outlier (`max = 1.86e5 > 65504`) fed to unsplit FP16 | `fp16_has_inf_or_nan = true`, `ozaki_k6_all_finite = true` | **YES** |
| `NC2_INSUFFICIENT_OZAKI_SLICES_K1_VS_K5_K6` | `k = 1` vs `k = 5, 6` on `cond = 10^7` | `k1 rel_err = 1.000` (`100%` top-5 flips); `k5 = 1.53e-8`, `k6 = 1.08e-10` (`0%` flips) | **YES** |
| `NC3_CRT_MODULUS_OVERFLOW_AND_TAMPER` | Forced `row_exp` overflow + undersized `plan_bits=48` + byte tamper `(0,3,5,+17)` | Both pre-flight guards fired; bypassed wrap `rel_err = 1.000`; tamper `fault_word = 2` | **YES** |
| `NC4_UNSHIFTED_SOFTMAX_OVERFLOW` | Unshifted FP32 `exp(100)` & FP64 `exp(1000)` | Both `Inf/NaN`; safe softmax finite (`row_sum_err = 1.11e-16`) | **YES** |
| `NC5_SCRAMBLED_INPUT_MATCHED_NULL` | Random row permutation of `K` fed to `ozaki_k6` (`N = 1024`) | `top1_flip = 100.0%`, `top5_flip = 100.0%` (matches `1 - 1/N = 99.90%`) | **YES** |
| `NC6_OZAKI_FP32_ACCUM_BUDGET_OVERFLOW_B11` | Planted `b = 11` (`64 * 2048^2 = 2^{28} > 2^{24}` FP32 limit) | `b11 max_abs_err = 104.0`; safe `b = 9` `max_abs_err = 0.0` (bit-exact) | **YES** |

### 7.2 Zero-Shared-Code Independent CPU Verifier (`verify_ozaki_rns_attention.py`)

Written in pure Python standard library (`int`, `fractions.Fraction`, `hashlib`, `json`, `math`; zero bare `assert`s; zero benchmark imports; `CUDA_VISIBLE_DEVICES=""`), passing `-I -B`, `-I -O -B`, and `-I -B -W error` with **byte-identical stdout** (SHA-256 `c55c09334c339a8435e1ad473951e10fb6959b6b1db1e3a27f63fe36d22fb6cb`):

- **Pillar 1:** Proves exact FP16/FP32/INT32/INT64 Ozaki non-overflow bounds (`K = 64, 128, 4096`), 80/80 signed 2-limb carry identities, and monotone error convergence on synthetic `cond = 10^7` matrices.

- **Pillar 2:** Regenerates `rns62` (18 moduli, 141 bits) and `rns84` (23 moduli, 178 bits), checks 126/126 Barrett boundary sums, and recovers a 120-bit cancelling `cond = 10^{10}` integer dot product exactly.

- **Pillar 3:** Checks the embedded copy of the 192-cell `glibc244.pdf` Table 3 SHA-256 (`b9a1437e0f53d3569c42f12da6f95aad6891f03420db52484ce9464d78fb9f9f`), CUDA 13.3 `exp = 116/125 = 0.928 ULP`, and conditional rational softmax bounds (`<= 4.55e-13` at `N = 4096`).

- **Pillar 4:** Exercises six synthetic CPU fault controls; not GPU fault replay.

- **Pillar 5:** CPU rechecks two supplied 8×8 output corners of N=64 seed-101 witnesses against Fraction, checks selected receipt flags, tags and VRAM fields, and echoes archived G1/G2 verdicts and G3 measurement data. It does not recompute benchmark tables, gate verdicts, crossover sweeps or timing/power, and does not validate GPU fault injection. All GPU measurements remain historical.
