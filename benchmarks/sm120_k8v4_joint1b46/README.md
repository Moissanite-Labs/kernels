# Blackwell `sm_120a` Asymmetric `K8V4-FWHT` Decode Attention & Braided `Joint1b × 4/6` Layer

Softmax sits between keys and values as an asymmetric nonlinear boundary. Quantising keys enters an exponential whose Jacobian amplifies logit margin error into argmax flips, whereas quantising values enters a 1-Lipschitz convex combination whose output perturbation stays bounded linearly by the value error. At an identical KV-cache memory footprint (`200 B` per token per KV head for `D = 128` with `FP32` per-token scales: `2.56×` smaller than `BF16` at `512 B` and `1.32×` smaller than `K8V8` at `264 B`), putting eight bits on keys and four bits on values (`K8V4`, `INT8` keys + native `sm_120a` `FP4 E2M1` values) ought to outperform its exact iso-bandwidth mirror (`K4V8`, `FP4` keys + `INT8` values) and `K4V4` (`136 B`).

Measuring that prediction directly on live Blackwell `sm_120a` silicon (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `188` SMs, `1,597.57 GB/s` peak DRAM bandwidth, `97,887 MiB`, CUDA `12.8.93`, driver `620.73.04`, compiled without `--use_fast_math`) confirms the direction sharply and exposes three more specific boundaries:

1. **Unrotated `K8V4` fixes KL, not worst-case outlier flips.** Across `9` distribution × sequence-length regimes (`1,152` heads total, evaluated in `FP64`), unrotated `K8V4` reduces attention KL by **`43.03×`** (`12.14×–83.51×` across all `9` cells, exact pooled $p_{\mathrm{Holm}} = 8.30 \times 10^{-291}$), yet stops at **`5.05×`** top-1 argmax flip reduction (`283 -> 56` flips, `4.86%`). Persistent `22×–25×` outlier key channels still crush per-token `INT8` dynamic range, while unrotated values suffer **`58.14%`** `FP4 E2M1` subnormal underflow (`|v| < 0.5`).
2. **In-register `128`-point Walsh–Hadamard rotation (`K8V4-FWHT`) cures both failures simultaneously.** Rotating `Q`, `K`, and `V` via a zero-shared-memory warp-shuffle `FWHT` drops attention KL **`1,511.93×`** against `K4V4`/`K4V8` (`0.1547 -> 0.0001023`, `1,151/1,152` head wins, exact $p < 10^{-300}$), cuts top-1 flips **`23.58×`** (`283 -> 12`, `1.04%`, $p_{\mathrm{Holm}} = 2.92 \times 10^{-77}$), cuts `E2M1` value underflow **`9.72×`** (`58.14% -> 5.98%`), and cuts output MSE **`2.53×`** compared with rotating `Q`/`K` alone (`0.0566 -> 0.0223`). On the heavy-tailed outlier regime, `FWHT` buys **`43.96×–62.93×`** lower KL over unrotated `K8V4`, while adding **`0.19%–2.32%`** runtime overhead (`0.19%–0.92%` in the DRAM-saturated long-context cells).
3. **Negative control: `FWHT` hurts `FP8 E4M3` keys.** Applying the identical orthogonal rotation to `FP8 E4M3` keys *worsens* KL in every single cell (`0.068×–0.899×`, `0.104×` on heavy-tailed `L = 32768`; macro KL degrades from `0.002036` to `0.005402`). An exponential format already absorbs sparse channel spikes, so delocalising a spike across `128` coordinates trades away `E4M3`'s 3-bit mantissa precision. Uniform `INT8` gains from delocalisation and beats both unrotated `FP8` (`19.9×` lower KL) and rotated `FP8` (`52.8×` lower KL).

---

## Preregistered Gate Verdicts (Honest Accounting)

| Gate | Status | Verified Result & Boundary |
| :--- | :--- | :--- |
| **Gate 1 — Softmax-Key Cliff & `FWHT` Cure** | **`PARTIAL`** | `K8V4-FWHT` clears every sub-threshold (`1,511.93×` KL drop, `23.58×` top-1 flip drop, `43.96×–62.93×` heavy-tailed gain over unrotated `K8V4`, $p_{\mathrm{Holm}} \le 2.92 \times 10^{-77}$). Unrotated `K8V4` clears KL (`43.03×`, `>= 10×` in `9/9` cells) but stops at `5.05×` flip reduction (`< 10×`) because unrotated persistent key outliers remain unmitigated; the composite gate stays `false` to preserve that distinction. |
| **Gate 2 — `sm_120a` Decode Throughput & Braided Layer** | **`PARTIAL`** | Zero spills (`34/34` kernels), `3/3` sanitizers clean, all `9` full braided-layer cells clear every latency and `J/tok` threshold (`2.35×–2.41×` at `B=1`, `2.17×–2.28×` at `B=8`, `2.04×–2.24×` at `B=16`; `J/tok` ratio `0.430–0.636` at `B=1` and `0.453–0.475` at `B=8`), and all `4` DRAM-saturated long-context attention cells (`B ∈ {8, 16}, L ∈ {8192, 32768}`) hit **`2.20×–2.31×`** vs `BF16` and **`1.20×–1.22×`** vs `K8V8`. Single-batch `B=1, L=8192` hits the Amdahl launch/combine floor on `188` SMs (`12.5 MiB` KV cache = `~8 µs` ideal DRAM transfer vs `~10–15 µs` launch+combine floor: `1.200×` vs `BF16`, `0.996×` vs `K8V8`), so the composite gate remains `false`. |
| **Gate 3 — Pure-`Init` Lean `4.36.0` Formal Proofs** | **`PASS`** | **`27/27`** theorems in [`lean/K8V4SoftmaxTubeLaw.lean`](lean/K8V4SoftmaxTubeLaw.lean) verified with zero Mathlib, zero `sorry`, zero custom axioms, zero `Classical.choice` (`25 [propext]`, `2 []`), and `leanchecker --fresh` exit `0`. |

---

## Silicon Quality Suite (`FP64` Reference, `9` Cells × `128` Heads = `1,152` Heads)

Evaluated in `FP64` across three synthetic key/value stress regimes (`spiky_sink`, `needle_in_haystack`, `heavy_tailed_outlier`) at `L ∈ {2048, 8192, 32768}` (`D = 128`, `128` heads per cell; raw telemetry in [`receipts/quality_raw.json`](receipts/quality_raw.json), aggregated in [`receipts/sm120_k8v4_joint1b46_summary.json`](receipts/sm120_k8v4_joint1b46_summary.json)):

| Arm | KV Bytes / tok / head | Macro Attention KL | KL Ratio vs `K4V8` | Top-1 Flips (`/ 1,152`) | Flip Reduction vs `K4V8` | Macro Output MSE | `V` `E2M1` Underflow |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `512 B` | `8.14e-05` | `1,901.2×` | `10` (`0.87%`) | `28.30×` | `0.000137` | `0.00%` |
| `k8v8_fp8` (`FP8 E4M3` K/V) | `264 B` | `2.04e-03` | `75.99×` | `40` (`3.47%`) | `7.08×` | `0.002689` | `0.00%` |
| `k4v4` (`FP4` K + `FP4` V) | `136 B` | `1.55e-01` | `1.00×` | `283` (`24.57%`) | `1.00×` | `0.180605` | `58.14%` |
| `k4v8_swapped` (`FP4` K + `INT8` V) | `200 B` | `1.55e-01` | `1.00×` | `283` (`24.57%`) | `1.00×` | `0.126155` | `0.00%` |
| `k8v4` (`INT8` K + `FP4` V) | `200 B` | `3.60e-03` | **`43.03×`** | `56` (`4.86%`) | `5.05×` | `0.061622` | `58.14%` |
| `k8v4_fp8` (`FP8` K + `FP4` V) | `200 B` | `2.04e-03` | `75.99×` | `40` (`3.47%`) | `7.08×` | `0.059060` | `58.14%` |
| `k8v4_fwht_qk` (rot `Q/K` only) | `200 B` | **`1.02e-04`** | **`1,511.9×`** | **`12`** (`1.04%`) | **`23.58×`** | `0.056623` | `58.14%` |
| **`k8v4_fwht`** (rot `Q/K/V`) | **`200 B`** | **`1.02e-04`** | **`1,511.9×`** | **`12`** (`1.04%`) | **`23.58×`** | **`0.022348`** | **`5.98%`** |
| `k8v4_fwht_fp8` (rot `FP8` K + `FP4` V) | `200 B` | `5.40e-03` | `28.64×` | `58` (`5.03%`) | `4.88×` | `0.027784` | `5.98%` |

Exact per-cell ratios (`K8V4-FWHT` vs `K4V8` and vs unrotated `K8V4`, plus the `FP8` rotation ablation):

| Regime | `L` | `K8V4 / K4V8` KL | `FWHT / K4V8` KL | `FWHT / K8V4` KL | `FP8 FWHT / Unrot` KL | `FWHT` Flips | `V` Rot MSE Cure |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spiky_sink` | `2048` | `73.69×` | `1,487.86×` | `20.19×` | `0.899×` | `0.78%` (`25.0×`) | `4.13×` |
| `spiky_sink` | `8192` | `83.09×` | `1,966.05×` | `23.66×` | `0.696×` | `1.56%` (`21.5×`) | `3.90×` |
| `spiky_sink` | `32768` | `83.51×` | `2,028.84×` | `24.30×` | `0.740×` | `1.56%` (`24.5×`) | `4.10×` |
| `needle_in_haystack` | `2048` | `64.44×` | `1,883.49×` | `29.23×` | `0.305×` | `0.00%` (`∞`) | `4.31×` |
| `needle_in_haystack` | `8192` | `47.73×` | `1,831.08×` | `38.37×` | `0.353×` | `2.34%` (`13.0×`) | `3.58×` |
| `needle_in_haystack` | `32768` | `51.05×` | `1,740.62×` | `34.10×` | `0.440×` | `2.34%` (`17.3×`) | `3.81×` |
| `heavy_tailed_outlier` | `2048` | `19.52×` | `858.33×` | `43.96×` | `0.110×` | `0.00%` (`∞`) | `1.77×` |
| `heavy_tailed_outlier` | `8192` | `14.39×` | `722.81×` | `50.23×` | `0.068×` | `0.78%` (`7.0×`) | `1.54×` |
| `heavy_tailed_outlier` | `32768` | `12.14×` | `763.74×` | `62.93×` | `0.104×` | `0.00%` (`∞`) | `2.09×` |

---

## Standalone `sm_120a` Decode Attention (`H_q = 32, H_kv = 8, D = 128`)

Every kernel runs over a cold L2-evicting ring buffer (`>= 200 MiB` per arm) for `~400 ms` steady-state windows. Inside `k_flashdecode_split`, keys unpack `4` tokens at a time via zero-`I2F` `PRMT` byte extraction with a fused `-1152 · sum(q)` bias in exact `FP32` (testing `HALF2` `K·Q` locally yielded `rel_l2 = 1.45e-3..1.89e-3 > 1e-3`, confirming softmax-key sensitivity at the hardware accumulator level too), while `FP4 E2M1` values decode via native Blackwell `F2FP` (`42` `F2FP` instructions in `k_flashdecode_split<INT8,FP4,true>`) into `HALF2` tile accumulators, merged by a `16`-way parallel `k_flashdecode_combine`. Floor-aligned `choose_split_kv` (`S = 14` at `B = 8`, `S = 7` at `B = 16`, launching `896` CTAs across `188` SMs) removes a `24`-CTA second-wave tail that otherwise caps bandwidth on `B = 8/16`.

| `B` | `L` | `S` | `BF16` (`ms`) | `K8V8` (`ms`) | `K4V4` (`ms`) | `K8V4` (`ms`) | `K8V4-FWHT` (`ms`) | `FWHT` vs `BF16` | `FWHT` vs `K8V8` | `FWHT` Ovhd | `FWHT` Eff. BW (`% SOL`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `2048` | `23` | `0.01534` | `0.01568` | `0.01485` | `0.01575` | `0.01611` | `0.952×` | `0.973×` | `2.29%` | `203.4 GB/s` (`12.7%`) |
| `1` | `8192` | `47` | `0.03128` | `0.02597` | `0.02469` | `0.02548` | `0.02607` | `1.200×` | `0.996×` | `2.32%` | `502.8 GB/s` (`31.5%`) |
| `1` | `32768` | `94` | `0.10098` | `0.05886` | `0.04705` | `0.05178` | `0.05253` | `1.923×` | `1.121×` | `1.44%` | `998.1 GB/s` (`62.5%`) |
| `8` | `2048` | `14` | `0.05055` | `0.03045` | `0.02358` | `0.02618` | `0.02674` | `1.890×` | `1.139×` | `2.14%` | `980.3 GB/s` (`61.4%`) |
| `8` | `8192` | `14` | `0.18605` | `0.10228` | `0.07543` | `0.08365` | `0.08442` | **`2.204×`** | **`1.212×`** | `0.92%` | `1,242.1 GB/s` (`77.8%`) |
| `8` | `32768` | `14` | `0.71931` | `0.38115` | `0.27798` | `0.31698` | `0.31760` | **`2.265×`** | **`1.200×`** | `0.19%` | `1,320.6 GB/s` (`82.7%`) |
| `16` | `2048` | `7` | `0.09593` | `0.05380` | `0.03974` | `0.04531` | `0.04587` | `2.092×` | `1.173×` | `1.23%` | `1,143.1 GB/s` (`71.6%`) |
| `16` | `8192` | `7` | `0.36089` | `0.19564` | `0.13823` | `0.16008` | `0.16086` | **`2.244×`** | **`1.216×`** | `0.49%` | `1,303.7 GB/s` (`81.6%`) |
| `16` | `32768` | `7` | `1.41985` | `0.74904` | `0.52578` | `0.61365` | `0.61489` | **`2.309×`** | **`1.218×`** | `0.20%` | **`1,364.2 GB/s` (`85.4%`)** |

---

## Full Braided Decode Layer (`Joint1b × 4/6` + `K8V4-FWHT` vs `BF16`, `10 Hz` NVML)

Each step executes one complete Llama-3-8B-geometry Transformer decode layer (`d_model = 4096`, `H_q = 32`, `H_kv = 8`, `D = 128`, `d_ff = 14336`: `RMSNorm`, `QKV` projection, `K8V4-FWHT` Split-KV decode attention, `O` projection, `RMSNorm`, `Gate+Up` projection, `SwiGLU`, `Down` projection) over cold `>= 150 MiB` weight and KV rings for `~1.2 s` per phase. Projections dispatch to the `Joint1b × 4/6` SIMT kernel at `B = 1` (`18` `F2FP` instructions) and Tensor Core `HMMA` kernels at `B ∈ {8, 16}` (`24` `HMMA` instructions across the two tile instantiations), compared against `cuBLASLt` `BF16` projections + `BF16` FlashDecoding.

| `B` | `L` | Path | `BF16` (`ms/step`) | Braided (`ms/step`) | Speedup | `BF16` `W` | Braided `W` | `BF16` `mJ/tok` | Braided `mJ/tok` | `J/tok` Ratio | Braided `tok/J` (`Gain`) |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `2048` | `simt` | `0.3235` | `0.1343` | **`2.409×`** | `251.6` | `385.5` | `81.38` | `51.76` | `0.636` | `19.32` (`1.57×`) |
| `1` | `8192` | `simt` | `0.3400` | `0.1445` | **`2.353×`** | `386.3` | `390.5` | `131.33` | `56.42` | `0.430` | `17.72` (`2.33×`) |
| `1` | `32768` | `simt` | `0.4110` | `0.1710` | **`2.403×`** | `386.3` | `401.1` | `158.78` | `68.60` | `0.432` | `14.58` (`2.31×`) |
| `8` | `2048` | `hmma` | `0.3661` | `0.1685` | **`2.173×`** | `389.8` | `402.1` | `17.84` | `8.47` | `0.475` | `118.09` (`2.11×`) |
| `8` | `8192` | `hmma` | `0.4999` | `0.2279` | **`2.193×`** | `393.1` | `405.9` | `24.56` | `11.56` | `0.471` | `86.47` (`2.12×`) |
| `8` | `32768` | `hmma` | `1.0324` | `0.4537` | **`2.275×`** | `398.5` | `410.5` | `51.43` | `23.28` | `0.453` | `42.95` (`2.21×`) |
| `16` | `2048` | `hmma` | `0.4192` | `0.2055` | **`2.040×`** | `410.6` | `407.4` | `10.76` | `5.23` | `0.486` | `191.11` (`2.06×`) |
| `16` | `8192` | `hmma` | `0.6818` | `0.3258` | **`2.093×`** | `385.3` | `395.2` | `16.42` | `8.05` | `0.490` | `124.28` (`2.04×`) |
| `16` | `32768` | `hmma` | `1.7412` | `0.7775` | **`2.239×`** | `382.6` | `395.9` | `41.64` | `19.24` | `0.462` | `51.97` (`2.16×`) |

**NVML run summary & energy disclaimer:** Across the full `51.6 s` benchmark session (`517` samples at `10.0 Hz` via `libnvidia-ml.so.1`, [`receipts/nvml_power_10hz.csv`](receipts/nvml_power_10hz.csv)), mean board power was `342.05 W`, peak board power was `491.62 W` (`600.0 W` board limit), and total run energy was `4.9050 Wh`. These readings measure total GPU board-rail draw (including static leakage, GDDR7 rails, VRM/PCIe/fan losses, thermal drift, and sensor averaging latency), not isolated on-die logic or Landauer energy.

---

## Compilation, SASS, Parity & Sanitizer Hygiene

- **Zero register spills (`34/34` `sm_120a` kernels):** `0 B` stack frame, `0 B` spill stores, `0 B` spill loads, `0` SASS `STL`, `0` SASS `LDL`, max `95` registers (`ptxas` + `cuobjdump` SASS in [`receipts/ptxas_build.log`](receipts/ptxas_build.log), [`receipts/sass_summary.json`](receipts/sass_summary.json), [`receipts/sass_witnesses.txt`](receipts/sass_witnesses.txt)).
- **Native Blackwell instructions emitted:** `511` `F2FP` instructions (`42` in `k_flashdecode_split<INT8,FP4,true>`, `18` in the `B = 1` `Joint1b` SIMT kernel) and `24` `HMMA` instructions across the two `Joint1b` Tensor Core tile instantiations.
- **FP64 numerical parity ([`receipts/verify_raw.json`](receipts/verify_raw.json)):** `0` FP4 codec mismatches; `FWHT_128` involution `max_abs = 2.84e-7`, inner-product `max_abs = 0`; `12/12` attention parity cells pass (`max rel_l2 = 1.69e-4 <= 1e-3`, `0` nonfinite); `3/3` `Joint1b` parity shapes (`B ∈ {1, 8, 16}`) pass (`max rel_l2 = 3.85e-4 <= 5e-3`, `0` nonfinite).
- **Dynamic sanitizers (`3/3` clean):** `compute-sanitizer --tool memcheck` (`0` errors), `--tool racecheck` (`0` hazards, `0` errors, `0` warnings), and `--tool initcheck` (`0` errors) in [`receipts/sanitizer_memcheck.log`](receipts/sanitizer_memcheck.log), [`receipts/sanitizer_racecheck.log`](receipts/sanitizer_racecheck.log), and [`receipts/sanitizer_initcheck.log`](receipts/sanitizer_initcheck.log).

---

## Formal Lean `4.36.0` Certificates (`27/27`, Pure `Init`)

[`lean/K8V4SoftmaxTubeLaw.lean`](lean/K8V4SoftmaxTubeLaw.lean) compiles with zero external dependencies (pure Lean `4.36.0` `Init`, zero Mathlib, zero `sorry`, zero custom axioms, zero `Classical.choice`, checked via [`lean/VerifyK8V4SoftmaxTubeLawAxioms.lean`](lean/VerifyK8V4SoftmaxTubeLawAxioms.lean) and `leanchecker --fresh`):

- **Value 1-Lipschitz convexity (`Theorems 1–6`):** Weighted-sum linearity, exact upper/lower perturbation bounds, constant preservation, and weight-scaling laws showing value quantisation error stays bounded linearly inside any convex attention average.
- **Softmax-key Wilkinson tube & split-KV merge (`Theorems 7–11`):** Shift invariance of logit margins, exact iff characterisation of top-1 key margin flips, margin preservation inside a bounded perturbation tube, a concrete `K4` flip vs `K8` preservation + value linearity witness, and exactness of Split-KV online merge.
- **Exact `128`-point integer Sylvester Hadamard (`Theorems 12–22`):** Entry squares, symmetry, recursive Gram orthogonality up to `H_128`, exact involution `H_128^2 = 128 · I`, inner-product preservation `⟨H x, H y⟩ = 128 ⟨x, y⟩`, and uniform impulse delocalisation (`|H e_k|_i = 1` for every coordinate).
- **Exact nibble bijection, `E2M1` symmetry & byte budgets (`Theorems 23–27`):** `256`-state packed-byte bijection for `4`-bit nibbles, `E2M1` sign symmetry and non-zero magnitude injectivity, and exact KV byte-budget identities (`BF16 = 512 B`, `K8V8 = 264 B`, `K8V4 = K4V8 = 200 B`, `K4V4 = 136 B`, `512/200 = 64/25 = 2.56×`, `264/200 = 33/25 = 1.32×`).

---

## Scope & Honest Limitations

- **Synthetic benchmarks, not trained-checkpoint perplexity:** The quality suite measures exact `FP64` attention KL, top-1 flips, output MSE, and `E2M1` underflow on deterministic synthetic stress distributions (`spiky_sink`, `needle_in_haystack`, `heavy_tailed_outlier`), and the braided layer uses synthetic Llama-3-8B-shaped weights. No end-to-end language-model perplexity or downstream task accuracy is claimed from these receipts.
- **Small-working-set launch floor:** At `B = 1, L <= 8192`, the total `K8V4` KV cache is `<= 12.5 MiB`, where Blackwell's `188` SMs finish DRAM reads faster than kernel launch and split-combine overhead; the bandwidth advantage materialises once total KV traffic saturates DRAM (`B = 1, L = 32768` or `B >= 8`).
- **Thermal/power scope:** NVML power readings are whole-board `10 Hz` telemetry on one server GPU under steady-state `1.2 s` phase windows, not controlled die-level calorimetry.

---

## Reproduction

### Offline CPU & Formal Proof Verification (No GPU Required)

```bash
# 1. Verify receipt integrity (14/14 SHA-256 digests)
(cd benchmarks/sm120_k8v4_joint1b46/receipts && sha256sum -c SHA256SUMS)

# 2. Run offline verifier in all 3 isolated Python modes (must produce byte-identical stdout)
python3 -I -B benchmarks/sm120_k8v4_joint1b46/verify/verify_sm120_k8v4_joint1b46.py
python3 -I -O -B benchmarks/sm120_k8v4_joint1b46/verify/verify_sm120_k8v4_joint1b46.py
python3 -I -B -W error benchmarks/sm120_k8v4_joint1b46/verify/verify_sm120_k8v4_joint1b46.py

# 3. Run 20-mutation fail-closed adversarial suite in all 3 modes
python3 -I -B benchmarks/sm120_k8v4_joint1b46/tests/test_sm120_k8v4_joint1b46_mutations.py
python3 -I -O -B benchmarks/sm120_k8v4_joint1b46/tests/test_sm120_k8v4_joint1b46_mutations.py
python3 -I -B -W error benchmarks/sm120_k8v4_joint1b46/tests/test_sm120_k8v4_joint1b46_mutations.py

# 4. Rebuild and kernel-check all 27 Lean 4.36.0 theorems
(cd benchmarks/sm120_k8v4_joint1b46/lean && lake build -j 1 && lake env lean VerifyK8V4SoftmaxTubeLawAxioms.lean && lake env leanchecker --fresh K8V4SoftmaxTubeLaw)
```

### Live Blackwell `sm_120a` Silicon Run

```bash
bash benchmarks/sm120_k8v4_joint1b46/cuda/run_all_sm120.sh /tmp/sm120_k8v4_out
```
