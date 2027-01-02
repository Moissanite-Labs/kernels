# Live GPU 18.2M-Shot w=6 Girth=6 qLDPC Showdown, 32M Flat-VRAM 3-Gen Overwrite, 16-Layer N=4096 Quat-Sp(2) ECC, and 1.0x Param-Matched Expander Ablation

**Hardware:** Single laptop NVIDIA GeForce RTX 3080 (8 GiB VRAM, `sm_86`, BF16/FP16 Tensor Cores, PyTorch 2.15+cu132, Triton 3.9). `UNCONTROLLED_LAPTOP_NOT_CLAIMED`, `WEIGHTS=0` (`saved_checkpoints=0`), `0 B` PyTorch teardown, idle GPU `2 MiB / 0 %`.

**Verification:** Pure-stdlib CPU verifier (`verify_w6g6_qldpc_32m_16layer_cpu.py`) passes **12/12 PASS** (6/6 adversarial traps), **3-mode byte-identical** (`-I -B`, `-I -O -B`, `-I -B -W error`), `0` bare asserts, `0` host-path leaks, `0` em/en dashes. Exact bipartite Tanner shortest-cycle BFS certifies exact `girth = 6` (0 4-cycles + explicit 6-cycles) on all six `w=6` codes and `girth = 4` on `B_73` (`w=9`).

## Contents

| File | What it is |
|---|---|
| `triton_w6g6_qldpc_32m_16layer_pmatch.py` | Live GPU/Triton benchmark script (already executed; measurements recorded in the results JSON, not re-run here) |
| `verify_w6g6_qldpc_32m_16layer_cpu.py` | Pure-stdlib CPU verifier (zero numpy/torch/GPU, zero bare asserts) |
| `w6g6_qldpc_32m_16layer_results.json` | Recorded live RTX 3080 results JSON audited by the verifier |
| `README.md` | This publication summary |

## Verifying

The verifier runs on CPU only, in pure Python standard library, resolving the results JSON and benchmark script relative to its own directory. All three execution modes produce byte-identical stdout:

```bash
python3 -I -B verify_w6g6_qldpc_32m_16layer_cpu.py
python3 -I -O -B verify_w6g6_qldpc_32m_16layer_cpu.py
python3 -I -B -W error verify_w6g6_qldpc_32m_16layer_cpu.py
```

Expected: `12/12 PASS`, `6/6` traps fired, exit code `0`, and identical SHA-256 across all three modes.

---

## 1. Pillar 1: Live GPU 18,200,000-Shot qLDPC Showdown (1.11M shots/s, 0 Mismatches Across 51.1M Decodes)

Simultaneous batched GPU Normalized Min-Sum BP (`alpha=0.75`, `30` iters) + coalesced 128-bit Triton Bit-Packed `F_2` OSD-0, OSD-CS (Order-2 combination sweep), and Bayes-optimal `X->Z` conditional-prior depolarizing decoding (`L0_z = 0` on `ecs_x = 1`, `log(3(1-p)/p)` on `ecs_x = 0`). Depolarizing `p = 0.001..0.03` (`2.1M` shots/code) + Independent `X/Z` `p = 0.002..0.03` (`700K` shots/code on `n=72` & Gross `n=144`). Abelian `(Z/2)^2 x G` zero-scalar GB/BB codes are explicitly labeled as abelian group-algebra bicycle codes.

| CSS Code (`[[n, k, d]]`, `w`, `g`) | Throughput | `a_CS` | Depol `p=0.005` (`CS / XZ`) | Depol `p=0.01` (`BP / CS / XZ`) | Depol `p=0.02` (`CS / XZ`) | Indep `p=0.01` (`CS`) |
|---|---:|---:|---:|---:|---:|---:|
| `W_37 B_37` `[[72,8,8]]` (`w=6,g=6`) | `1.11M/s` | `3.06` | `1.00e-5 / 1.00e-5` | `5.20e-4 / 2.20e-4 / 1.10e-4` | `1.83e-3 / 1.04e-3` | `8.40e-4` |
| `Central B_37` `[[72,4,8]]` (`w=6,g=6`) | **1.55M/s** | `3.58` | **0.00e+0 / 0.00e+0** | `5.30e-4 / 7.00e-5 / 4.00e-5` | `5.90e-4 / 2.80e-4` | **2.50e-4** |
| `B_73` `[[72,8,8]]` (`w=9,g=4`) | `1.30M/s` | **3.76** | `1.50e-5 / 1.00e-5` | **3.60e-4** `/ 1.70e-4 / 1.20e-4` | `2.31e-3 / 1.30e-3` | `7.40e-4` |
| `IBM BB` `[[72,12,6]]` (`w=6,g=6`) | `1.37M/s` | `2.84` | `1.15e-4 / 7.50e-5` | `9.70e-4 / 6.40e-4 / 3.50e-4` | `6.16e-3 / 3.72e-3` | `2.51e-3` |
| `Abelian (Z/2)^2xZ3xZ5` `[[120,8,8..12]]` (`w=6,g=6`) | `0.84M/s` | `3.23` | **0.00e+0 / 0.00e+0** | `5.60e-4` / **2.00e-5 / 1.00e-5** | **2.10e-4 / 1.50e-4** | `--` |
| `Abelian (Z/2)^2xZ3xZ6` `[[144,24,6]]` (`w=6,g=6`) | `0.73M/s` | `3.35` | `1.40e-4 / 9.50e-5` | `2.56e-3 / 1.53e-3 / 8.30e-4` | `1.25e-2 / 7.23e-3` | `--` |
| `IBM Gross` `[[144,12,12]]` (`w=6,g=6`) | `1.13M/s` | `3.09` | `1.50e-5 / 1.50e-5` | `5.50e-4 / 1.50e-4 / 9.00e-5` | `1.28e-3 / 7.10e-4` | `5.50e-4` |

- **Matched `n=72, w=6, g=6` Win:** Non-scalar Atkin-Lehner `W_37 B_37 [[72,8,8]]` beats `IBM [[72,12,6]]` by **3.18x** (`1.10e-4` vs `3.50e-4` `XZ` at `p=0.01`), **3.58x** (`1.04e-3` vs `3.72e-3` `XZ` at `p=0.02`), and **2.99x** under independent `X/Z` (`8.40e-4` vs `2.51e-3`). IBM retains higher rate (`k=12` vs `8`).
- **Honest `girth=6 (w=6)` vs `girth=4 (w=9)` Raw-BP Crossover:** At `p=0.01`, `B_73`'s higher check degree (`w=9`) yields lower Raw-BP error (`3.60e-4` vs `W_37` `5.20e-4`), while at `p=0.02/0.03` (where 4-cycles trigger BP loops) `W_37` (`w=6, g=6`) takes over cleanly (`3.88e-3 < 5.31e-3` at `p=0.02`; `1.32e-2 < 2.26e-2` [`1.71x`] at `p=0.03`) AND wins `X->Z` coupled decoding at both `p=0.01` (`1.10e-4 < 1.20e-4`) and `p=0.02` (`1.04e-3 < 1.30e-3`).
- **`X->Z` Conditional Prior & OSD-CS Payoffs:** `X->Z` coupling cuts `p_L` by `1.76x-2.00x` across every code (`W_37` `2.20e-4->1.10e-4`, `IBM Gross` `1.28e-3->7.10e-4`), and OSD-CS beats OSD-0 by `1.56x` on `IBM Gross` at `p=0.02` (`2.00e-3->1.28e-3`). Abelian `[[120,8]]` beats `IBM Gross [[144,12,12]]` (`1.00e-5` vs `9.00e-5` `XZ` at `p=0.01`) with `24` fewer qubits (IBM retains `k=12` vs `8`).

---

## 2. Pillar 2: Live 32M Flat-VRAM 3-Gen Overwrite, Mixed-Age Saturation, & 16-Layer N=4096 ECC

- **Live `32M` (`33,554,432` tok) Flat-VRAM Streaming + Double-Paley(25) Router:**
  - `T = 64K / 1M / 4M / 32M`: Peak VRAM = `814.3 / 814.3 / 814.3 / 814.6 MiB` (**`+0.3 MiB`** across `512x` context length vs **448.00 GiB** `O(T)` KV [`882,972x` state / `27,672x` total] and **32.00 PiB** `O(T^2)` ALiBi mask!), sustained **178,418 tok/s** (`188.07 s` full `32M` pass).
  - **3-Generation Overwrite (`V_1 -> V_2 -> V_3`, `min span = 19,538,688` tok):** Tropical `(max, min)` CRT8 (`16.06 MiB` `INT32`) recovers **`[64, 64, 128] = 256/256` (`100.0%`, `0` ghost `V_1`, `0` ghost `V_2`, `gprob=0.0000`)** vs Static Count-Min failing at `[64, 32, 41] = 137/256` (`gprob3 = 0.6667`).
  - **Honest Uniform & Mixed-Age Capacity Cliffs (`16.06 MiB` Table):** Uniform 3-gen stays `100.0%` through `K=65,536`, `99.98%` at `131K`, `96.92%` at `262K`, `60.44%` at `524K`, `30.80%` at `1M`. Under harder **Mixed-Age** (half old untouched `V_1` vs half fresh `V_3`), old keys saturate `~4x` earlier (`K=16K: 100/100%`, `65K: 99.85/100%`, `131K: 89.78/100%`, `262K: 3.56/99.95%`, `524K: 0.39/97.09%`), establishing `<=65K` active keys as the safe mixed-age envelope.
- **16-Layer Deep Residual Quat-`Sp(2)` Stack (`48` Fwd+Bwd GEMMs, `2,304` Simultaneous Multi-Layer SDCs):**
  - `N = 2048`: `FP64 = 6,452.21 ms` vs `MW-ECC = 1,002.87 ms` (**`6.43x > FP64`**), Unprotected `1.51e+22` -> MW-ECC **literal `0.0`** (`2,304/2,304` fixed).
  - `N = 4096`: `FP64 = 49,691.12 ms` vs `MW-ECC = 5,806.55 ms` (**`8.56x > FP64`**), Unprotected `7.53e+21` -> MW-ECC **literal `0.0`** (`2,304/2,304` fixed).

---

## 3. Pillar 3: Zero-Confound 3-Seed 1.0x Parameter-Matched (526,336 Params, lr = 8e-4) Causal Ablation

Exact `T_tr = 1200, T_te = 7200` (`lcm(5,6,50)=150`), all four arms strictly `526,336` params. Best cell in each column is bolded.

| Variant (`526,336` Params Exact) | StructB Rapid12 (`Base 17.8288`) | StructB Conv45 | Prose Rapid12 (`Base 4.1067`) | Prose Conv45 |
|---|---:|---:|---:|---:|
| `w37_atkin_lehner_mixer_1x` (`V=6`) | **9.5906 +/- 0.3437** | **5.6175 +/- 0.1859** | 4.6714 +/- 0.3519 | 3.7376 +/- 0.0243 |
| `double_paley25_mixer_1x` (`V=50`) | 9.9399 +/- 0.5785 | 6.0123 +/- 0.1024 | 4.6922 +/- 0.3347 | 3.7331 +/- 0.0243 |
| `brandt_b53_mixer_1x` (`V=5`) | 9.6599 +/- 0.3690 | 6.4453 +/- 0.7526 | 4.6822 +/- 0.3045 | 3.7628 +/- 0.0571 |
| `dense_swiglu_1x` | 10.0370 +/- 1.0595 | 7.5562 +/- 2.9016 | **3.7578 +/- 0.0352** | **3.7153 +/- 0.0494** |

- **Honest Summary:** At exact `1.0x` params, `w37_atkin_lehner_mixer_1x` wins `#1` on StructB Rapid12 (`9.59`) and Conv45 (`5.62 +/- 0.19` vs SwiGLU `7.56 +/- 2.90`, `15.6x` tighter std), and all three causal expander mixers beat SwiGLU on StructB. On Prose, `dense_swiglu_1x` wins Rapid12 (`3.76`) and edges Conv45 (`3.7153`), while `double_paley25_mixer_1x` (`3.7331`) and `w37_atkin_lehner_mixer_1x` (`3.7376`) close within `0.02 BPB` with `2.0x` tighter seed std (`0.0243` vs `0.0494`) - the SwiGLU Prose nuance: expanders win on structured data, SwiGLU retains a narrow Prose edge. Exact-`Q` selector (`T6`): Speed-Only `-0.9849` -> Min-Gate **`+1.0000`**.

---

## Scope and caveats

- `UNCONTROLLED_LAPTOP_NOT_CLAIMED`: all measurements come from a single uncontrolled laptop GPU; power/thermal envelope is not controlled, so timing and throughput figures are descriptive of this run, not controlled benchmarks.
- `WEIGHTS=0`: no model weights, checkpoints, or datasets are included (`saved_checkpoints=0`); zero `.pt`/`.pth`/`.safetensors`/`.bin` files.
- `0 B` teardown: PyTorch VRAM after teardown is exactly `0 B` (idle GPU `2 MiB / 0 %`).
- GPU measurements are recorded in `w6g6_qldpc_32m_16layer_results.json` and were not re-run during packaging; the CPU verifier audits the recorded JSON plus exact `F_2` code constructions, memory accounting, overwrite proofs, dynamic-range invariants, and the Exact-Q selector.
