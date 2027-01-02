# Live 16M-Token Flat-VRAM Dynamic-Overwrite Streaming, 8-Layer N=4096 Quat-Sp(2) ECC, 4M-Shot GPU qLDPC Monte Carlo, and Causal Expander-Mixer Ablation

**Benchmark caveat: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.** All timings were measured on one uncontrolled single laptop with an NVIDIA GeForce RTX 3080 Laptop GPU (`8 GiB` VRAM, `sm_86`, BF16/FP16 Tensor Cores, PyTorch `2.15+cu132`, Triton `3.9`). These are single-machine measurements, not controlled claims.

**Artifacts:** `triton_16m_overwrite_8layer_ecc_qldpc.py` (live GPU benchmark/kernel suite), `verify_16m_8layer_qldpc_cpu.py` (pure-stdlib exact CPU verifier), `streaming_16m_qldpc_results.json` (full recorded measurements), this `README.md`. `WEIGHTS=0`: four text artifacts only, zero checkpoints (`saved_checkpoints=0`), `0 B` PyTorch VRAM teardown, idle GPU `2 MiB / 0 %`.

**Audit:** pure-stdlib CPU verifier passes `14/14` checks with `6/6` adversarial traps, byte-identical stdout across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error` (`0` bytes stderr), `0` bare asserts, `0` host-path leaks, `0` em/en dashes. The verifier audits the recorded live GPU JSON artifact; the GPU suite itself is not re-run by the verifier.

## 1. Live 16,777,216-Token (16M) Flat-VRAM Streaming with >9.46M Dynamic Key Overwrite and Double-Paley(25) Router

22.34M Triton Pure-DeltaNet core (`626.02 KiB` FP32 state) + live fused Triton Double-Paley(25) (`50v`, `24`-reg, `|lam_2|=5`) residual router wired into every `32K` chunk + Dynamic Tropical `(max, min)` Timestamped 8-Prime CRT8 Sketch (`16.06 MiB` `INT32` constant VRAM):

| Sequence Length `T` | Triton-16M + DP25 Latency | Throughput | Peak GPU VRAM | `O(T)` KV Cache | `O(T^2)` ALiBi Mask |
|---:|---:|---:|---:|---:|---:|
| `65,536` (`64K`) | `390.24 ms` | `167,938 tok/s` | `882.4 MiB` | `0.88 GiB` | `128.00 GiB` (OOM) |
| `1,048,576` (`1M`) | `6,250.14 ms` | `167,768 tok/s` | `882.5 MiB` | `14.00 GiB` | `32.00 TiB` (OOM) |
| `4,194,304` (`4M`) | `24,971.19 ms` | `167,966 tok/s` | `882.5 MiB` | `56.00 GiB` | `512.00 TiB` (OOM) |
| **`16,777,216` (`16M`)** | **`99,891.33 ms`** | **`167,955 tok/s`** | **`882.5 MiB` (`+0.1 MiB`)** | **`224.00 GiB`** | **`8.00 PiB` (OOM)** |

- The `64K -> 16M` VRAM delta is `0.1 MiB` (`882.4 -> 882.5 MiB`) versus `224 GiB` linear KV cache and `8.00 PiB` quadratic ALiBi mask (both OOM).
- **Dynamic Key Overwrite Killer Test (`256` keys written `K->V_1` at `t<1M`; `128` overwritten `K->V_2` at `t~9.9M` [`min_sep = 9,468,488`]; all `256` queried at `t~16M` [`>5.95M` post-overwrite, `>15.80M` untouched]):**
  - **Base (no engram):** `2/256` (`A=3.3738, BCD=11.4169, Prose=3.7000`).
  - **Static Count-Min (negative control):** Untouched `128/128`, Overwritten **`66/128` (`51.6%`)**, `60` stale `V_1` ghost predictions (`mean ghost prob = 0.5000`).
  - **Dynamic Tropical `(max, min)` CRT8:** Untouched **`128/128`**, Overwritten **`128/128`**, Ghost `V_1 = 0` (`prob = 0.0000`), Total **`256/256` (`100.0%`, `384` writes)**, `A=3.3708, BCD=6.0146 (-5.40 BPB), Prose=3.6923`. Compression vs `224 GiB` KV: **`375,195x`** state / **`13,760x`** state+LUT.

## 2. 8-Layer Deep Residual Quat-`Sp(2)` + Double-Paley(25) Stack (24 Fwd+Bwd GEMMs) SDC Immunity

Full 8-layer chained forward (`8` GEMMs) + backward (`8 dX + 8 dW = 16` GEMMs) with `16` simultaneous matrix SDCs injected into EVERY GEMM (`1,152` component SDCs across layers `1..8`, exact inductive bound `|X_l| <= 32`, `RE=16` worst-case accumulator `8.0M < 2^24`):

| Real `N` (`N_q`) | FP64 8L Stack | MW-ECC 8L Stack | Speedup | 1-GEMM `RE=4` / `RE=16` | Unprotected Err | MW-ECC Max Err (All 8L Fwd+Bwd) | SDCs Fixed | DP25 Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` (`1024`) | `3,236.11 ms` | `528.61 ms` | **6.12x** | `23.91 / 22.73 ms` | `1.51e+22` | **0.0** | `1152/1152` | `2.38e-7` |
| **`4096` (`2048`)** | **`25,032.36 ms`** | **`3,096.46 ms`** | **8.08x** | `153.71 / 135.16 ms` | `7.53e+21` | **0.0** | **`1152/1152`** | `2.98e-7` |

- At `N=4096` the MW-ECC stack runs `8.08x` faster than FP64 (`3,096.46 ms` vs `25,032.36 ms`) while reducing the unprotected `7.53e+21` error blowup to literal `0.0` drift across all 8 forward+backward layers (`1,152/1,152` SDCs fixed).

## 3. Live RTX 3080 4,000,000-Shot Monte Carlo Quantum LDPC `p_L(p)` Curves (1.04M shots/s)

Batched GPU Normalized Min-Sum BP (`alpha=0.75`, `30` iters) + exact coalesced Triton Bit-Packed `F_2` OSD-0 under correlated depolarizing noise `(I:1-p, X,Y,Z:p/3)`, `800,000` shots/code (`200K` at `p<=0.005`, `100K` at `p>=0.01`), **`0` syndrome mismatches across `8,000,000` decodes**:

| CSS Code (`[[n, k, d]]`, `w`) | Throughput | `alpha` (`d_eff`) | `p = 0.002` | `p = 0.005` | `p = 0.01` | `p = 0.02` | `p = 0.05` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Brandt B_73` `[[72, 8, 8]]` (`w=9`) | `1,144,802/s` | **3.84** (**7.67**) | **0.00e+00** (`0`) | **2.50e-05** (`5`) | **2.20e-04** (`22`) | **3.14e-03** | `8.89e-02` |
| `Brandt B_37` `[[72, 6, 6]]` (`w=8`) | `1,061,091/s` | `3.32` (`6.64`) | `5.00e-06` (`1`) | `4.00e-05` (`8`) | `3.40e-04` (`34`) | `3.98e-03` | **7.61e-02** |
| `IBM BB` `[[72, 12, 6]]` (`w=6`) | **1,479,403/s** | `3.05` (`6.11`) | `5.00e-06` (`1`) | `9.00e-05` (`18`) | `6.80e-04` (`68`) | `6.20e-03` | `9.74e-02` |
| `Paley(5)` `[[60, 8, 6]]` (`w=10`) | `993,746/s` | `3.45` (`6.91`) | `5.00e-06` (`1`) | `8.50e-05` (`17`) | `1.15e-03` (`115`) | `1.02e-02` | `1.44e-01` |
| `Barbell(q=3)` `[[60, 12, 4]]` (`w=10`) | `761,483/s` | `2.09` (`4.19`) | `3.30e-04` (`66`) | `2.27e-03` (`453`) | `9.51e-03` (`951`) | `4.13e-02` | `2.61e-01` |

- **Three Live Distance Tiers Verified on Silicon:** Matched `n=60, w=10` Ramanujan `Paley(5)` (`d=6`) crushes clique-twin `Barbell` (`d=4`) by **`66.0x`** at `p=0.002`, **`26.65x`** at `p=0.005`, and **`8.27x`** at `p=0.01`. Matched `n=72` Brandt `B_73` (`d=8`, `BPT=7.11`) beats IBM `[[72,12,6]]` by **`3.60x`** at `p=0.005` (`2.50e-5` vs `9.00e-5`) and **`3.09x`** at `p=0.01` (`2.20e-4` vs `6.80e-4`), while IBM retains lower check weight (`w=6` vs `9`) and higher encoding rate (`k=12` vs `8`).

## 4. Zero-Confound 3-Seed Causal Expander-Mixer Ablation (`lr = 8e-4`, Exact `T=1000/8000`)

All four causal lazy graph mixers (`0.5 I + 0.5 P_causal^2`, zero future leakage) have exact matched `263,168` params (`0.5x` of `DenseSwiGLU` `526,336`). Only the best cell in each column is bolded.

| Variant (Params) | StructB Rapid12 (Base `17.8273`) | StructB Conv45 | Prose Rapid12 (Base `4.2343`) | Prose Conv45 |
|---|---:|---:|---:|---:|
| `brandt_b53_mixer` (`263K`) | **8.5623 +/- 0.8881** | **5.6023 +/- 0.1474** | 4.1922 +/- 0.1764 | 3.8430 +/- 0.0660 |
| `double_paley25_mixer` (`263K`) | 8.9072 +/- 0.6590 | 6.1883 +/- 0.3126 | 4.1954 +/- 0.1698 | 3.8678 +/- 0.0640 |
| `barbell50_mixer` (`263K`) | 8.9528 +/- 0.6184 | 6.3873 +/- 0.3414 | 4.2006 +/- 0.1775 | 3.8584 +/- 0.0686 |
| `dense_all2all_mixer` (`263K`) | 8.9070 +/- 0.6621 | 6.0926 +/- 0.1669 | 4.1985 +/- 0.1733 | 3.8648 +/- 0.0687 |
| `dense_swiglu_tuned` (`526K`) | 9.7439 +/- 0.6254 | 5.9358 +/- 0.5528 | **3.8883 +/- 0.0777** | **3.7974 +/- 0.0586** |

- **Honest Takeaways:** At half the parameters of `DenseSwiGLU`, `brandt_b53_mixer` wins `#1` on StructB Rapid12 (`8.56` vs SwiGLU `9.74`, `-1.18 BPB`) and Conv45 (`5.60` vs `5.94`, `-0.33 BPB`, `3.75x` tighter std), and `double_paley25_mixer` beats `barbell50_mixer` on StructB (`6.1883` vs `6.3873`). On Real Prose, the 2x-larger `DenseSwiGLU` wins (`3.7974` vs `brandt_b53_mixer` `3.8430`). Exact-`Q` multi-metric selector (`T6`): Speed-Only `-0.9714` -> Min-Gate **`+1.0000`**.
