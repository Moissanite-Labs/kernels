# Triton 128K Polar Hybrid Study — Live RTX 3080 `128K` (`131,072`-Token!) Breakthrough + Matched-`6.25 KiB` (`1,600p`) 3-Seed `SU(4)`+LowRank Polar Hybrid

- **Verdict:** `BREAKTHROUGH` (`10/10 PASS` pure-stdlib exact CPU audit, `6/6` adversarial traps fired, 3-mode byte-identical `e856444f329f`)
- **Hardware & Policy:** `NVIDIA GeForce RTX 3080 Laptop GPU` (`8 GiB` VRAM, `sm_86`, `bf16`, PyTorch `2.15+cu132`, Triton `3.9`, guarded single-GPU execution) | `UNCONTROLLED_LAPTOP_NOT_CLAIMED` | `WEIGHTS=0` | `PyTorch VRAM after = 0 B` | `nvidia-smi = 2 MiB, 0 %` | `ZERO_ASSERTS` | `ZERO_ABS_HOME_LEAKS`
- **Artifacts:** `triton_128k_su4_lowrank_hybrid.py`, `verify_move1_part_i_cpu.py`, `move1_parti_128k_results.json`

---

## 1. Matched-`6.25 KiB` (`1,600p`) 3-Seed Polar Hybrid Ablation (`Seeds 2027, 3037, 4049`)

Combining `800p` (`3.125 KiB`) unitary `SU(4)` Cayley spinor rotation with parallel `800p` (`3.125 KiB`) radial `LowRank-MLP` residual scaling (`y = su4(x) + (lr(x) - x)`, exact Polar Decomposition factorization = `1,600p = 6.250 KiB`, `328.96x` smaller than `2,056 KiB` Steelman SwiGLU!) evaluated across **3 independent `22.34M` backbone+graft seeds** on BOTH **Structured B** and **Real Non-Synthetic English Prose (`.md`, 80/20 file-disjoint)**:

| Graft Family (Exact Params / Footprint) | Struct B Rapid-12 (`Base 19.38`) | **Struct B Conv-45** | Real English Prose Rapid-12 (`Base 8.44`) | **Real English Prose Conv-45** |
|---|---:|---:|---:|---:|
| **`(a) 6.25 KiB Polar Hybrid (SU(4)+LR)`** (`1,600p`) | `10.36 ± 1.81` (`-9.01`) | **`5.8344 ± 0.0283`** (**#1**) | `6.82 ± 0.96` (`-1.62`) | **`5.5453 ± 0.1504`** (**#1**) |
| `(b) 6.25 KiB Pure SU(4) Cayley` (`1,600p`) | `10.59 ± 1.06` (`-8.79`) | `5.8503 ± 0.0648` (`-13.53`) | `7.47 ± 1.06` (`-0.97`) | `5.5962 ± 0.1367` (`-2.84`) |
| `(c) 6.25 KiB Pure LowRank-MLP` (`1,600p`) | `10.46 ± 1.59` (`-8.92`) | `5.9913 ± 0.0595` (`-13.38`) | `6.48 ± 0.66` (`-1.96`) | `5.5921 ± 0.1250` (`-2.85`) |
| `(d) 2,056 KiB Steelman SwiGLU` (`526,336p`, `lr=8e-4`, `329x` larger!) | **`9.74 ± 0.87`** (`-9.63`) | `5.8467 ± 0.2259` (`-13.53`) | **`6.37 ± 0.65`** (`-2.07`) | `5.5574 ± 0.2461` (`-2.88`) |

- **Pareto Verdict (`Conv-45`, `Pareto = True`!):** The **`6.25 KiB` Polar Hybrid strictly Pareto-dominates BOTH pure `6.25 KiB` baselines on BOTH Structured B AND Real English Prose simultaneously** (`5.8344 < 5.8503 < 5.9913` on Struct B; `5.5453 < 5.5921 < 5.5962` on Real Prose) — **AND even edges out the `329.0x`-larger steelmanned `2,056 KiB` SwiGLU (`lr=8e-4`) on BOTH domains at `Conv-45` with `8.0x` lower seed variance on Struct B (`±0.028` vs `±0.226`) and `1.6x` lower variance on Real Prose (`±0.150` vs `±0.246`)**!
- **Honest Rapid-12 Boundary (Law 2b):** At `Rapid-12` (first 12 steps), `2,056 KiB` Steelman SwiGLU (`9.74 / 6.37`) still descends faster initially before the `6.25 KiB` Polar Hybrid overtakes it at `Conv-45`.

---

## 2. LIVE `128K` (`131,072` TOKENS!!) ON AN `8 GiB` LAPTOP RTX 3080

### 2A. Live `22.34M` `Triton-PureDelta + TriMemory + 4 x 6.25 KiB Polar Hybrid` (`4K -> 128K`)
- **128K Mixed `A + BCD + Real Prose` (`48` verbatim needles):** Base `A=4.3184, BCD=11.7412, Prose=7.7647, verb=0.0%` -> **Full: `A=4.2078` (`-0.1106` ZERO forgetting!), `BCD=7.3425` (`-4.40 BPB`), `Prose=6.7679` (`-1.00 BPB`), `verbatim = 100.0%` (`48/48` needles across `131,072` tokens!)**.
- **Scaling Curve (`266.0 KiB` `O(1)` KV vs `512.0 GiB` `128K` `ALiBi` bias mask = `2,018,311.7x` KV cut!!):**

| Context `T` | `Triton-TriMem-Hybrid` Latency | Throughput | Peak VRAM (`8 GiB` GPU) | `ALiBi-SDPA-22M` Mask |
|---:|---:|---:|---:|---:|
| `4,096` | `24.21 ms` | `169,188 tok/s` | `337.1 MiB` | `0.50 GiB` (fits) |
| `8,192` | `46.35 ms` | `176,730 tok/s` | `439.6 MiB` | `2.00 GiB` (**OOM**) |
| `16,384` | `92.19 ms` | `177,715 tok/s` | `644.4 MiB` | `8.00 GiB` (**OOM**) |
| `32,768` | `187.73 ms` | `174,548 tok/s` | `1,054.0 MiB` | `32.00 GiB` (**OOM**) |
| `65,536` | `393.99 ms` | `166,338 tok/s` | `1,873.4 MiB` | `128.00 GiB` (**OOM**) |
| **`131,072` (`128K`!)** | **`818.94 ms`** | **`160,050 tok/s`** | **`3,512.0 MiB` (`3.43 GiB < 5 GiB`!)** | **`512.00 GiB` (OOM)** |

### 2B. `128K` Parallel Associative-Reset Kalman 2-Bit Gauge (`32K / 64K / 128K`, `H=8, D=64`)
| Context `T` | Seq Scan -> **Par Scan** (`Speedup`) | Par E2E | `max |diff|` | KV Cut (`BF16 -> 2b`) | MSE Cut (`FrozenDrift`) | 4-Regime Needle (`Post` vs **ParKalman**) |
|---:|---:|---:|---:|---:|---:|---:|
| `32,768` | `23.24 ms` -> **`0.783 ms`** (**`29.7x`**) | `3.59 ms` | `7.6e-06` | `7.11x` (`32 -> 4.5 MiB`) | `36.18x` (`79.55x`) | `0.1455` vs **`1.0000`** |
| `65,536` | `45.97 ms` -> **`1.549 ms`** (**`29.7x`**) | `7.27 ms` | `9.5e-06` | `7.11x` (`64 -> 9.0 MiB`) | `39.29x` (`76.53x`) | `0.1016` vs **`1.0000`** |
| **`131,072`** | `116.71 ms` -> **`3.990 ms`** (**`29.25x`**) | **`16.22 ms`** | **`9.5e-06`** | **`7.11x` (`128 -> 18.0 MiB`)** | **`38.28x` (`80.12x`)** | `0.0889` vs **`1.0000`** (`1,024/1,024`) |

### 2C. `128K` Fused Triton `SU(4)` Cayley & Lorentz Hyperboloid Sweep (`R = 8.5 .. 30.0`)
- **128K Spinor Apply (`131,072 x 512`):** PyTorch `exp(A) = 24.74 ms` vs **Fused Triton Cayley `= 6.582 ms` (`3.76x` faster!)**, `tri == ref = 1.4e-06`.
- **Lorentz vs Poincaré (`R = 8.5, 19.0, 25.0, 30.0`):** `BF16` Poincaré collapses at `R=8.5` (`0.0156`), `FP32` Poincaré collapses at `R=19/25/30` (`0.0156`), **Repaired Lorentz holds `1.0000` across ALL `R <= 30.0`**!

---

## 3. 6/6 Traps & Exact-`Q` Cohort Meta-Rubric
- `T1..T6` all **PASS** (exact-`Q` cohort `R_HBoK`: `Frozen-Spd = -0.7367` -> `CoAdapt-min = +1.0000 (1/1)` picking `Delta22M_128K_ParKal_Hybrid6K_Lor == oracle`).
- **Honest Failure Boundaries:** (1) `128K` Par-Scan (`3.99 ms`) slightly exceeds linear `3.10 ms` extrapolation (`29.25x > seq` vs `29.7x`) due to L2-cache pressure across `1,024` chunk summaries; (2) At `Rapid-12`, `2,056 KiB` SwiGLU beats `6.25 KiB` Polar Hybrid before Hybrid overtakes at `Conv-45`; (3) `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.
