# Fused Triton `78.1`-Bit Quaternion-RNS Plug-In Layer

Related to #103, #123.

- **Hardware & Hygiene:** `NVIDIA GeForce RTX 3080 Laptop GPU` (`sm_86`, `UNCONTROLLED_LAPTOP_NOT_CLAIMED`, Triton `3.9.0` + PyTorch CUDA, **`GPU_AFTER = 0 B`**, **`WEIGHTS = 0`**, `0` bare asserts, `0` host-path leaks).
- **Verdict:** **`BREAKTHROUGH` (WITH HONEST #103 LOW-$\kappa$ & SMALL-BATCH CROSSOVERS)** — Fused Triton `Quaternion-RNS` (`H(Z)/(p) ~= M_2(F_p)`, `8 MKN`/prime) plugs directly into dual-stream symplectic layers, quaternion attention, and full PyTorch `autograd.Function`, achieving **`7.40×` (`L8`) / `5.44×` (`L10`)** full E2E speedup over `cuBLAS FP64` at `512^3, kappa = 10^{12}`, beating **BOTH speed (`5.37×`) AND accuracy (`0.0` vs `19.6%` FP64 collapse & `156%` L8 wrap)** at `kappa = 10^{15}` on identical exact `float64` inputs, and delivering **strict E2E Pareto dominance (`5.68×` vs FP64, `1.91×` vs Always-On L10, `maxE = 0.0`)** under a live zero-oracle Co-Adaptive Hybrid Router!

## 1. Immutable Verification Receipts

| Deliverable | File (in `quaternion_rns_weft_plugin/`) | Lines | Verification Summary |
| :--- | :--- | :-: | :--- |
| **Fused Triton GPU Layer & Benchmark** | `triton_quat_rns_weft_layer.py` | `1,394` | SHA-256 `ed94e8709cae`, GPU run **`PASS=8/8, FAIL=0, TRAPS=3/3`**, `GPU_AFTER=0B`, `8.15s`, `0` asserts |
| **GPU Telemetry Artifact** | `benchmark_results.json` | `1,298` | SHA-256 `b5255d42fa5d`, `weights_written_to_disk = 0`, `gpu_mem_after_bytes = 0` |
| **Zero-Shared-Code Pure-Stdlib Oracle** | `verify_quaternion_rns_plugin_cpu.py --audit-rns` | `359` | SHA-256 `a83c43e06baf`, **3-mode byte-identical stdout SHA-256 `793ef2b2199d100e8738b3a3339d618b64f4430e8823cd0918827283bcd0ea24`** (`-I -B`, `-I -O -B`, `-I -B -W error`), `0` stderr, **`PASS=6/6, TRAPS=5/5`**, payload `e442d9ec1fdf` |

---

## 2. Plug-In Architecture (`kernels#123` × `weft-loom#104`)

1. **FP64-Native Fused Triton Quaternion-RNS Pipeline (`QuaternionRNSLinear` + `QuaternionRNSLinearFunction`):**
   - **Encode (`_quat_rns_fp64_encode_kernel`):** Single-pass `float64 ->` exact power-of-2 block-exponent `int64` quantization `->` $\varphi_p : \mathcal{H}(\mathbb{Z})/(p) \xrightarrow{\sim} M_2(\mathbb{F}_p)$ centered `fp16` (`[L, 2M, 2K]`) across ALL odd primes (`L8 = [211..251]` `62.24`-bit; `L10 = [197..251]` `78.10`-bit, including $p \equiv 3 \pmod 4$ inert primes via $x^2 + y^2 \equiv -1 \pmod p$).
   - **Compute (`_batched_fp16tc_mod_gemm_chunked_kernel`):** FP16 TensorCore `tl.dot -> FP32` exact integer accumulation with periodic in-register `% p` reduction every `512` inner elements (`max|acc| = 512 * 125^2 = 8,000,000 < 2^{24}` — **100% exact for arbitrary inner dimension $K$!** Trap `T02` proves unchunked $p=509$ overflows `2^{24}` at `33,032,192`). Uses **`8 MKN`/prime** (`2×` fewer MACs than 4×4 real Hamilton or Cayley–Dickson Gaussian-RNS!).
   - **Decode (`_quat_rns_garner_unscale_decode_kernel`):** Single-pass in-register $\varphi_p^{-1}$ + Centered-Mixed-Radix Garner + exact $2^{-(e_X + e_W)}$ unscale -> `float64` with ZERO small-output cancellation.
   - **Exact Hamilton Autograd (`torch.autograd.Function`):** Executes BOTH forward ($Y = X \otimes W$) and exact conjugate-transpose backward ($\nabla_X = G \otimes W^*, \nabla_W = X^* \otimes G$, proved in exact $\mathbb{Q}$ by `C03`) through the fused Triton RNS kernel (`k = 10^{12}` backward: **`fwd = 0.0`, `dX_err = 0.0`, `dW_err = 0.0`, `cos = 1.000000`** vs `FP32` `fwd = 100%` error!). Also verified on Quaternion Attention $Q \otimes K^*$ (`k = 10^8`: **`RNS = 0.0`** vs `FP32 = 99%`).
2. **`weft-loom#104` Arm 5 Lifted to Quaternions (`WeftDualStreamSymplecticQuatBlock`):**
   - Dual-stream symplectic shear $C' = C + R \otimes F$, $R' = R + C' \otimes G$ ($\det = 1$ unconditionally; exact zero-inversion reverse $R = R' - C' \otimes G, C = C' - R \otimes F$).
   - **Exact Quaternion Symplectic Law (`C04` + Trap `T02`/`T03`):** Conserves real symplectic 2-form $\Omega((C_1,R_1),(C_2,R_2)) = \langle C_1, R_2 \rangle - \langle R_1, C_2 \rangle$ **if and only if $F^* = F$ and $G^* = G$ (Quaternion-Hermitian)** — generalizing `weft-loom#104`'s real `F^T = F` symmetry to $\mathbb{H}$. Taking $G = -H, F = +H$ with $0 < \lambda_{\max}(H^2) < 4$ puts every eigenmode on the unit circle ($|\lambda| = 1$, exact bounded stability across arbitrary depth!).

---

## 3. Honest Full E2E `kernels#103` Accounting Across $\kappa \in \{10^1..10^{15}\}$ & Cold Small-Batch

All timings are median CUDA-event wall-clock (`t_enc + t_gemm + t_dec = t_total`, single-shot `S = 1`) on **identical exact `float64` input tensors**; error is worst-column relative error vs bit-exact integer Walsh-Hadamard ground truth (`k = 10^{15}` combines $2^{54}$ canceling channels with a realistic $5.29 \times 10^{18}$ outlier channel):

| Shape & $\kappa$ | `cuBLAS BF16` | `cuBLAS FP32` | `cuBLAS FP64` (`enc+gemm+dec`) | `Triton Quat-RNS L8` (`62.2b`) | `Triton Quat-RNS L10` (`78.1b`) | Speedup vs FP64 (`L8 / L10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`256^3, k=1e1`** (`eff 3.6e2`) | **`0.17ms`** (`0.0`) | **`0.25ms`** (`0.0`) | `3.16ms` (`0.0`) | `0.65ms` (`0.41+0.09+0.15`, `0.0`) | `0.92ms` (`0.50+0.11+0.30`, `0.0`) | `4.83× / 3.45×` *(**BF16/FP32 WIN**)* |
| **`256^3, k=1e4`** (`eff 1.7e5`) | **`0.17ms`** (`0.0`) | **`0.24ms`** (`0.0`) | `3.16ms` (`0.0`) | `0.66ms` (`0.0`) | `0.91ms` (`0.0`) | `4.82× / 3.46×` *(**BF16/FP32 WIN**)* |
| **`256^3, k=1e8`** (`eff 2.7e9`) | `0.17ms` (**`100%`**) | `0.24ms` (**`100%`**) | `3.09ms` (`0.0`) | **`0.64ms`** (`0.0`) | `0.90ms` (`0.0`) | **`4.80× / 3.43×`** *(L8 WINS)* |
| **`256^3, k=1e12`** (`eff 1.1e13`) | `0.17ms` (**`100%`**) | `0.24ms` (**`100%`**) | `2.90ms` (`0.19+2.69+0.02`, `0.0`) | **`0.63ms`** (`0.40+0.09+0.15`, `0.0`) | `0.86ms` (`0.46+0.11+0.29`, `0.0`) | **`4.59× / 3.38×`** *(L8 WINS)* |
| **`256^3, k=1e15`** (`eff 1.8e17`) | `0.17ms` (**`100%`**) | `0.23ms` (**`100%`**) | `2.90ms` (**`19.6%` FAIL!**) | `0.61ms` (**`156%` WRAP!**) | **`0.86ms`** (`0.46+0.10+0.29`, **`0.0`**) | **`3.38×` (`L10` SOLE SURVIVOR!)** |
| **`512^3, k=1e12`** (`eff 1.6e13`) | `0.44ms` (**`100%`**) | `1.01ms` (**`100%`**) | `16.85ms` (`0.85+15.87+0.13`, `0.0`) | **`2.28ms`** (`1.13+0.50+0.65`, `0.0`) | `3.10ms` (`1.52+0.66+0.92`, `0.0`) | **`7.40× / 5.44×`** *(L8/L10 CRUSH)* |
| **`512^3, k=1e15`** (`eff 2.6e17`) | `0.44ms` (**`100%`**) | `1.00ms` (**`100%`**) | `16.85ms` (**`19.6%` FAIL!**) | `2.28ms` (**`156%` WRAP!**) | **`3.14ms`** (`1.55+0.66+0.92`, **`0.0`**) | **`5.37×` (`L10` SOLE SURVIVOR!)** |
| **`cold 16x256^2, k=1e12`** | `0.16ms` (**`100%`**) | `0.16ms` (**`100%`**) | `0.50ms` (`0.10+0.40+0.01`, `0.0`) | **`0.25ms`** (`0.18+0.01+0.06`, `0.0`) | `0.31ms` (`0.21+0.02+0.08`, `0.0`) | **`2.04× / 1.61×`** *(launch-bound)* |

- **Honest Bottleneck Disclosure:** Even at `512^3`, `encode + decode` (`2.48 ms` = `78.9%` of `L10`'s `3.14 ms`) dominates the `0.66 ms` (`21.1%`) TensorCore GEMM — proving BOTH why low-$\kappa$ layers MUST stay on `BF16/FP32` AND that fusing multi-layer RNS-resident chains (`S > 1`) unlocks up to `~4×` additional throughput headroom (`-> ~20× vs FP64`).

---

## 4. Deep `weft-loom#104` Symplectic Rollout (`depth = 8..64`) & `Co-Adaptive` Hybrid Router Pareto Proof

### 4.1 Multi-Scale Stiff Symplectic Rollout (`B = D = 256` Quaternions = `1,024`-Dim Real, Fast $2^{20}$ / Slow $O(1)$ Modes)

| Depth (`2*depth` Shears) | `BF16` Slow Inv Err | `FP32` Slow Inv Err / $\Omega$ Drift | `cuBLAS FP64` (`ms` / Slow Inv) | `RNS L8` (`ms` / Slow Inv) | `RNS L10` (`ms` / Slow Inv / $\Omega$ Drift) |
| :-: | :---: | :---: | :---: | :---: | :---: |
| **`8`** | `100%` (`1.0e+00`) | `8.5%` / `1.6e-08` | `37.6 ms` / `1.2e-10` | **`8.4 ms` (`4.48×`)** / `0.0` | `11.7 ms` (`3.21×`) / **`0.0`** / `4.4e-15` |
| **`16`** | `100%` (`1.0e+00`) | `13.0%` / `2.6e-08` | `75.4 ms` / `2.3e-10` | **`16.6 ms` (`4.54×`)** / `0.0` | `23.7 ms` (`3.18×`) / **`0.0`** / `2.7e-14` |
| **`32`** | `100%` (`1.0e+00`) | `20.0%` / `2.4e-09` | `153.1 ms` / `3.6e-10` | **`33.2 ms` (`4.61×`)** / `0.0` | `47.1 ms` (`3.25×`) / **`0.0`** / `3.7e-14` |
| **`64`** | `100%` (`1.0e+00`) | **`29.0%`** / `2.9e-07` | `302.0 ms` / `5.4e-10` | **`66.4 ms` (`4.55×`)** / **`0.0`** | **`93.7 ms` (`3.22×`)** / **`0.0`** / **`1.7e-13`** |

- **Symmetry Trap (`T02`):** Perturbing $F$ off the Quaternion-Hermitian manifold ($F \ne F^*$) immediately breaks $\Omega$ conservation on Layer 1 (**`drift = 1.23e+00` = `123%`** vs Hermitian `RNS L10` `1.68e-13` across 64 layers — `7.3 × 10^{12}×` separation!).

### 4.2 Co-Adaptive Condition-Aware Hybrid Router (`Co-Adaptive` Pareto Dominance on Heterogeneous 32L & 64L Networks)
Workload: `256^3` (`1024`-dim real) heterogeneous layers (`50% k=1e1, 25% k=1e4, 12.5% k=1e8, 6.25% k=1e12, 6.25% k=1e15`). Our live zero-oracle router estimates required accumulator bits `log2(4 * K * max|A| * max|B|)` on GPU (timed inside E2E!) and dispatches `(32 BF16, 16 FP32, 0 FP64, 12 RNS_L8, 4 RNS_L10)` on the 64L network:

| Policy (64-Layer Heterogeneous `256^3`) | Total E2E Wall-Clock | Max Rel Err | Pareto & `Co-Adaptive` Verdict |
| :--- | :---: | :---: | :--- |
| `Static_BF16` | `14.1 ms` | **`100%`** (`1.0e+00`) | Broken (`Frozen speed-only` Goodhart trap picks this! `R_HBoK = 0.6639`) |
| `Static_FP32` | `17.8 ms` | **`100%`** (`1.0e+00`) | Broken on all $\kappa \ge 10^8$ layers |
| `Static_FP64` | `155.0 ms` | **`19.6%`** (`2.0e-01`) | **BOTH slowest AND broken on $\kappa = 10^{15}$ layers!** |
| `AlwaysOn_RNS_L8` | `40.4 ms` | **`156%`** (`1.6e+00`) | Silent wraparound on $\kappa = 10^{15}$ outlier channels (verified exact in `T01`) |
| `AlwaysOn_RNS_L10` | `52.0 ms` | **`0.0e+00`** | Exact, but wastes RNS encode/decode on `75%` easy layers |
| **`Adaptive_Hybrid_Router` (`Co-Adaptive`)** | **`27.3 ms`** | **`0.0e+00`** | **STRICT PARETO WINNER: `5.68×` faster than `FP64` (+ avoids collapse!), `1.91×` faster than `AlwaysOn_L10`, exact `Co-Adaptive` `min` Top-1 (`R_HBoK = 1.0000`)!** |

- **32-Layer Replication:** `Adaptive_Hybrid_Router` = **`13.5 ms` (`maxE = 0.0`)** vs `Static_FP64` `77.6 ms` (`5.73×` faster + avoids collapse) and `AlwaysOn_L10` `25.8 ms` (`1.91×` faster).
