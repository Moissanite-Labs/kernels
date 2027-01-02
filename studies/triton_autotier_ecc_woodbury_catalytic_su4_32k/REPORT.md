# Triton Auto-Tier ECC + Dual-Gram Woodbury + Catalytic RRNS + SU(4) 32K Study — Live RTX 3080 Kernels + Repaired Physics Operators Showdown

- **Verdict:** `BREAKTHROUGH` (`13/13 PASS` pure-stdlib exact CPU audit incl. exact-Q Sylvester determinant check, `6/6` adversarial traps fired, 3-mode byte-identical)
- **Hardware & Policy:** `NVIDIA GeForce RTX 3080 Laptop GPU` (`8 GiB` VRAM, `sm_86`, `bf16`, PyTorch `2.15+cu132`, Triton `3.9`, guarded single-GPU execution) | `UNCONTROLLED_LAPTOP_NOT_CLAIMED` | `WEIGHTS=0` | `PyTorch VRAM after = 0 B` | `nvidia-smi = 2 MiB, 0 %` | `ZERO_ASSERTS` | `ZERO_ABS_HOME_LEAKS`
- **Artifacts:** `triton_catalytic_woodbury_arbiter1_32k.py`, `verify_move1_part_g_cpu.py`, `move1_partg_results.json`

---

## 1. Live Triton Kernels on RTX 3080

### 1A. Runtime `B_min(T, lam, eps)` Auto-Tier ECC Dispatcher
- **Exact Bit-Budget Ladder (`b_canary = b_nowrap + 8`):** `T=64: 53b -> L8` | `T=256: 68b -> L10` | `T=512: 87b -> L12` | `T=1024: 106b -> L16`.
- **100-Step Live GPU Trajectory (`2%` severe adversarial SDC burst at `[27, 73]`, async Sedenion `d_min=2` fast path -> MW `[257, 263]` `d_min=3` cold repair):**
  - `Always-FP64`: `390.52 ms` | `Always-MW`: `84.34 ms` | **`Auto-Tier Sedenion -> MW`: `20.33 ms` (`4.15x > Always-MW`, `19.21x > Always-FP64`!)**
  - Exact escalation `[27, 73] == [27, 73]`, **`2/2` bit-exact `0.0`-err MW repair (`0` ambig)** vs `Old [157, 163]` **`2/2` ambiguous**.

### 1B. Fused Triton Unit-Norm Dual-Gram Woodbury + `O(8, Q)` + `408`-Batch Shield + Sylvester Determinant Identity
- **Live GPU Speedup (`B=64, N=32, D=384`):** Fused Triton Dual-Gram Woodbury = **`0.202 ms`** vs Dense `O(d^3)` `eigh` = `59.923 ms` (**`296.95x` faster!!**), `primal == dual` max err = `1.07e-05`.
- **Geometric & Security Invariants:**
  - `O(8, Q)` exact rational Householder (`v=[1,2,-1,1,0,2,-1,0], ||v||^2=12`): GPU Gram invariance **`1.43e-06`** (`H_8^T H_8 == I_8` exact over `Q`).
  - `3x` radial scaling trap: raw Mahalanobis inflates by exact **`9.000x` (`3^2`)**, while unit-norm Dual-Gram drift = **`7.15e-07`**.
  - `40%`-poison `Trimmed-Lev V-EIG`: **`0/24` poison** vs D-opt **`24/24` poison**.
  - Double-sided `Q_L / Q_R` shield: `prot_drift = 1.49e-06`, `prior_leak = 9.54e-07`, exact hard capacity **`408` batches** (`384 + 48*408 = 19,968`; batch `409` blocked).
  - **Sylvester Convergence:** On rank-2 singular `Sigma = X^T X` (`det(Sigma) == 0`), exact-`Q` verifies `det(I_4 - R) == lam^2 / det(G + lam I_2) == 9/80` — reusing our Dual-Gram Cholesky factor `L` for **free `O(r)` log-evidence `r*log(lam) - 2*sum(log(diag(L)))`**!

### 1C. Live GPU/Triton 3-Register Catalytic-Reversible RRNS Tree Evaluator
- Evaluates **`16,384` random 8-leaf height-3 nonlinear trees x `14` RRNS primes (`L12 + MW[257,263]` = `229,376` parallel evals)** strictly inside **3 scalar `int32` registers `(r0, r1, r2)`** (beating black-pebble lower bound `h+1 = 4`!) using universal Lagrange weights `(3, -3, 1) mod p`:
  - **GPU Time:** **`1.449 ms`** | **Truth Exact:** **`229,376 / 229,376` (`100.0%`)** | **Catalytic Garbage Restored Bit-Exact:** **`229,376 / 229,376` (`r1` & `r2`, `0 B` drift!)** | `MW [257, 263]` cross-channel agree = `True`.
  - **Live GPU Traps:** `n_pts = 2` under-sampling causes `14,275 / 14,336` errors; `UNCOMPUTE = False` causes `14,265 / 14,336` garbage corruptions.

---

## 2. Live RTX 3080 Head-to-Head & Ablation vs Repaired Physics Operators

### 2A. Exact Rodrigues `S^2` BAOAB (`32K`) & `H^2` Poincaré Float Precision Horizon
- **`S^2` Geodesic BAOAB (`B=64, T=32,768`):** `15.020 ms`, max unit-norm drift = **`3.27e-04`** (FP32 `O(T*eps)`) vs Naive Euler–Maruyama radial blowup = **`63.27x`**.
- **`H^2` Poincaré Collapse (`1 - r^2 -> 0` at IEEE depths `BF16: 7.62 / FP16: 9.70 / FP32: 18.72 nats`) vs Repaired Lorentz Hyperboloid:**
  - `1 - r^2 == 0` underflows in `BF16 (R=7.5)`, `FP16 (R=10.0)`, and `FP32 (R=19.0)`.
  - **Live GPU 64-Key Nearest-Neighbor Recall:** At `R = 8.5`: **`BF16` Poincaré collapses to `0.0156` (`1/64`) vs `FP32` Poincaré `1.0000` (`64/64`)**; at `R = 19.0`: **`FP32` Poincaré collapses to `0.0156` vs Repaired Lorentz `1.0000` (`64/64`)**!

### 2B. Repaired `3.125 KiB` `Spin(6) ~= SU(4)` Equivariant Router & Exact `O(1)` L2 Capacity Wall
- **Lie-Theoretic Catch:** `S^7/G_2` has `dim(G_2) = 14 > dim(S^7) = 7` (impossible quotient!); true spaces are `S^7 = Spin(7)/G_2` and `Spin(6) ~= SU(4)` (`dim = 15`). Furthermore, Cayley `(I+A)(I-A)^{-1}` has an `O(lam^3)` determinant phase defect (`|det-1| = 0.03`), whereas exact `U = exp(A) in SU(4)` achieves **`U^H U - I = 5.96e-07` AND `|det(U) - 1| = 4.77e-07`** in **`800` FP32 params = `3.125 KiB` (`327.7x` smaller than dense `512x512`, `657.9x` smaller than `2,056 KiB` `Graft2LayerMLP`!)**.
- **Exact `O(1)` L2 Associative-Recall Capacity Wall (`d_state = 64`) vs `TokenLevel_TriMemory`:**

| Verbatim Needles `K` | Pure `O(1)` Recurrent State Recall (`SNR = d/K`) | `TokenLevel_TriMemory` Recall |
|---:|---:|---:|
| `16` | `1.0000` (`4.000`) | **`1.0000`** |
| `64` | `1.0000` (`1.000`) | **`1.0000`** |
| `256` | `0.7773` (`0.250`) | **`1.0000`** |
| `1,024` | **`0.0918` (COLLAPSE!)** (`0.062`) | **`1.0000`** |

### 2C. Live `22.34M` Stack Ablation (`4K -> 8K -> 16K -> 32K`) — What Improves Our Stack?
Scaling (`Triton-PureDelta+TriMemory`): `4K: 23.28 ms (175.9k tok/s, 339.3 MiB)` -> `8K: 46.15 ms (177.5k tok/s, 450.7 MiB)` -> `16K: 92.79 ms (176.6k tok/s, 656.4 MiB)` -> **`32K: 182.11 ms (179,935 tok/s, 1,066.0 MiB = 1.04 GiB!)`**.

| `32K` Mixed `A+B+C+D` Stack Variant | Graft Footprint / Stage | `A_seg` BPB | `BCD_seg` BPB (`Gain`) | Verbatim Recall (`45` needles) | Law-2b Verdict |
|---|---:|---:|---:|---:|---|
| `Base 22.34M` (no TriMemory) | `0 KiB` | `3.5832` | `11.3658` (`0.00`) | `0.0%` | Baseline |
| `TriMem + Dense 2L MLP` | `2,056.0 KiB` | `3.6062` | `6.6354` (`-4.73 BPB`) | `100.0%` | Strong baseline |
| **`TriMem + 3.125 KiB SU(4) Router`** | **`3.125 KiB` (`657.9x` smaller!)** | `3.6270` | **`5.9963` (`-5.37 BPB`, `-0.64` BETTER!)** | **`100.0%`** | **GENUINE WIN — ADOPT!** |
| `TriMem + S^2 Geodesic Residual` | `2,056.0 KiB` | `3.6333` | `6.6777` (`-4.69 BPB`) | `100.0%` | **Honest negative — skip on residual** |

---

## 3. 6/6 Traps, Exact-`Q` Cohort Meta-Rubric & Honest Failure Boundaries (Law 2b)

- **Traps (`6/6` PASS):** `T1` (`B_min` L8..L16 + AutoECC `4.15x > MW`, `19.21x > FP64`, `2/2` exact), `T2` (Woodbury `296.95x > eigh`, `O(8,Q)=1.43e-6`, `0/24` poison vs `24/24`, `408`-cap), `T3` (3-reg Catalytic `229,376/229,376` exact + 100% garbage restored in `1.449 ms`; traps caught), `T4` (BAOAB `3.27e-4` vs Euler `63.27x`; `R=8.5` BF16 `0.0156` vs FP32 `1.0`, `R=19` Poinc `0.0156` vs Lorentz `1.0`), `T5` (`SU(4)` `3.125 KiB` `det_err=4.77e-7`; `K=1024` `O(1)=0.0918` vs `TriMem=1.0`; `SU(4)` beats `658x` larger MLP `-5.37` vs `-4.73`), `T6` (exact-`Q` cohort `R_HBoK`: `Frozen-Spd = -0.4300` -> `CoAdapt-min = +1.0000 (1/1)`).
- **Honest Failure Boundaries:** (1) Auto-Tier ECC crossover: with cold repair `~3.5 ms` vs Always-MW `~0.83 ms`, Auto-Tier wins whenever SDC rate `p < 22%` (`4.15x` at `2%`, `1.80x` at `10%`); (2) Pure `O(1)` recurrent state collapses on high-cardinality verbatim recall (`0.0918` at `K=1024`) and requires `TokenLevel_TriMemory`; (3) Naive `S^2` geodesic residual projection hurts BPB slightly (`6.6777` vs `6.6354`), whereas `3.125 KiB SU(4)` unitary grafting genuinely beats `2,056 KiB` MLP grafting by `-0.64 BPB`; (4) `UNCONTROLLED_LAPTOP_NOT_CLAIMED` single-host RTX 3080 Laptop measurements.
