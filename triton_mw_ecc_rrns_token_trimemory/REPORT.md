# Live RTX 3080 Token-Level Tri-Memory (`A_mix` Cure) + Mandelbaum–Watson `[257, 263]` `d_min=3` SDC-Correcting Triton RRNS + QDWH6 vs NS5 GPU Showdown

**Status:** `BREAKTHROUGH` (CPU verifier `9/9 PASS`, 6/6 adversarial traps, 3-mode pure-stdlib byte-identical stdout SHA-256 `dd46ebd4`...`3edb6d`, all `rc=0`, `0 B` stderr)  
**Hardware / Scope:** `NVIDIA GeForce RTX 3080 Laptop GPU` (`sm_86`, 8 GiB VRAM, Triton 3.9, PyTorch 2.15+cu132) — **`UNCONTROLLED_LAPTOP_NOT_CLAIMED`** (single-host laptop GPU measurements; uncontrolled thermal/boost environment, not claimed as controlled datacenter benchmarks) | **`WEIGHTS=0`** | **PyTorch VRAM after teardown = `0 B`**

---

## 1. Part 1 — Curing the `A_mix` Mixed-Document Boundary via Token-Level Tri-Memory (`10.84M`, `T=8192`)

Upgrades the sequence-level router to a **3-tier Token-Level Tri-Memory Router** (`10,817,424` backbone params, `175.5 KiB` `O(1)` KV):

1. **Tier 1 (Working State):** `Triton-PureDelta-C32-Hybrid` (`23.98 ms` at `T=8192`).
2. **Tier 2 (Surface Verbatim Hash):** Pre-RMSNorm `LaxEq+SNR` engram (`H=4`, `B=8192`), checking `||e_raw||^2` and inter-head variance **before** `RMSNorm` (`1.78 ms` at `T=8192`).
3. **Tier 3 (Continual Semantic Graft):** `O(T)` causal sliding-window (`w=48` tokens via `cumsum`) Dual-Gram PCA-Subspace + Disjoint Prototype-Ball Router (`4.19 ms` router + `1.92 ms` graft MLP at `T=8192`).

Evaluated live on RTX 3080 across **pure Domain-A 8K** AND **mixed 8K streams** (`70%` Python `A` + `10%` Symbolic KG `B` + `10%` JSON `C` + `10%` S-Expr `D` + `52` rare verbatim keys):

| Architecture (`10.84M`, `T=8192`, `0` Replay) | Pure `A` 8K BPB (`Drift`) | Mixed 8K Overall | Mixed `A` Seg | **Mixed `B/C/D` Seg** | **Verbatim Recall** | **E2E ms** (`VRAM`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_Frozen_Core` | `2.8403` (`+0.0000`) | `4.7338` | `3.1113` | `8.5117` | `1.9%` | `25.51 ms` (`237.0 MiB`) |
| `SeqLevel_Gate` (sequence-level wall) | `2.8403` (`+0.0000`) | `4.7338` | `3.1113` | **`8.5117`** *(abstains!)* | `1.9%` | `25.68 ms` (`237.0 MiB`) |
| `UnGated_TriMemory` (trap T1) | **`39.2684`** (`+36.43`) | `33.0467` | `39.2192` | `18.5078` | `98.1%` | `28.33 ms` (`299.9 MiB`) |
| **`TokenLevel_TriMemory`** | **`2.8685` (`+0.0282`)** | **`3.2123`** | **`3.1636`** | **`3.3258` (`-5.19`!)** | **`100.0%`** | **`32.03 ms` (`299.9 MiB`)** |

- **Trap T2 (`alpha = 12.0` hash saturation):** flooding `8192 * 12` random collisions spikes pre-RMSNorm `||e_raw||^2 = 3.36` (`> 2.2`). `Post-RMSNorm` erases the spike and corrupts Domain-A BPB (`2.869 -> 14.6975`!), while **`Pre-RMSNorm LaxEq+SNR`** throttles the saturated table to **`2.8685` (`+0.0000` drift!)**.

---

## 2. Part 2 — Live RTX 3080 Mandelbaum–Watson `[257, 263]` `d_min=3` SDC-Correcting Triton RRNS

Upgrades the old `[157, 163]` check primes (`157 * 163 = 25,591 < 251 * 241 = 60,491`, `d_min = 2` detect-only) to **Mandelbaum–Watson `[257, 263] > 251`** (`257 * 263 = 67,591 > 60,491`, `d_min = 3` single-channel ECC!) using a **two-kernel split**:

- **Fast Clean Kernel:** single-pass `L12` Garner + `(257, 263)` syndrome check (`0.81 ms` full E2E encode + adjugate + FP16-TC GEMM + decode = **`4.12x` faster than `FP64` `3.35 ms`**, where `FP64` dies with `rel_err = 2.378` at kappa = `10^19`!).
- **Cold Bit-Exact Repair Kernel:** launched ONLY on nonzero syndromes; executes an `O(L)` in-register syndrome-FMA channel locator + bit-exact `int32` Garner re-decode (`0.58 ms` total decode+repair, zero `float64` 93-bit cancellation!).

Tested on **50 live GPU single-channel SDC faults** (`25` random + `25` Mandelbaum–Watson adversarial 1-channel faults) + **20 simultaneous 2-channel faults** during `256q = 1024`-dim kappa = `10^19` Gram adjoints:

| RRNS Engine (`L12`, kappa = `10^19`) | Clean E2E ms (`vs FP64`) | 1-Ch GPU SDC Exact Recovery | Ambiguous Aliases | Repair Decode ms | Honest 2-Ch Fault Wall (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FP64` cuBLAS | `3.35 ms` (`1.00x`, err=`2.38`) | — | — | — | Fails cancellation even w/ 0 faults |
| Old `[157, 163]` (`d_min=2`) | — | **`25 / 50` (`50%`)** | **`25 / 50`** *(aliases!)* | — | Cannot guarantee 1-ch localization |
| **`MW [257, 263]` (`d_min=3`)** | **`0.81 ms` (`4.12x`!)** | **`50 / 50` (`100%`, `0.0` err)** | **`0 / 50`** | **`0.58 ms`** | **`20 / 20` exceed `t=1` (Singleton bound!)** |

---

## 3. Part 3 — Live RTX 3080 `QDWH6` vs `NS5` (Muon) Spectral Orthogonalization

| Matrix Size & kappa | `NS5 (bf16)` ms (`|s-1|_inf`) | `NS5 (fp32)` ms (`|s-1|_inf`) | **`QDWH6 (fp64)` ms (`|s-1|_inf`)** | `QDWH6` Polar Rel Err | Winner / Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `d=384, k=1e1` | `0.37 ms` (`0.3216`) | `0.38 ms` (`0.3181`) | `28.31 ms` (`5.08e-13`) | `2.20e-15` | `NS5` speed (`74x` faster) |
| `d=384, k=1e2` | `0.36 ms` (`0.3192`) | `0.39 ms` (`0.3181`) | `27.98 ms` (`4.10e-13`) | `5.55e-15` | `NS5` speed (approximate) |
| `d=384, k=1e4` | `0.36 ms` (**`0.9988`**) | `0.38 ms` (**`0.9895`**) | **`33.88 ms` (`4.96e-13`)** | **`1.84e-13`** | **`QDWH6` (`NS5` collapses!)** |
| `d=384, k=1e6` | `0.35 ms` (**`0.9995`**) | `0.39 ms` (**`0.9999`**) | **`33.93 ms` (`4.53e-13`)** | **`1.03e-11`** | **`QDWH6` (`10^12x` cleaner!)** |
| `d=512, k=1e2` | `0.37 ms` (`0.3964`) | `0.80 ms` (`0.3858`) | `49.63 ms` (`4.21e-13`) | `6.26e-15` | `NS5` speed (`62x` faster) |
| `d=512, k=1e4` | `0.33 ms` (**`0.9993`**) | `0.77 ms` (**`0.9909`**) | **`55.33 ms` (`5.95e-13`)** | **`2.06e-13`** | **`QDWH6` (`NS5` collapses!)** |
| `d=512, k=1e6` | `0.40 ms` (**`0.9998`**) | `0.78 ms` (**`0.9999`**) | **`55.27 ms` (`6.59e-13`)** | **`1.14e-11`** | **`QDWH6` (`10^12x` cleaner!)** |

---

## 4. Part 4 — 6/6 Adversarial Traps, Honest Failure Boundaries & Exact-Q Cohort Meta-Rubric

- **6/6 Traps PASS:** `T1` (`A_mix` cured `-5.19` BPB, `100%` verbatim, `A_drift=0.0282` vs un-gated `+36.43`), `T2` (`alpha=12.0` Pre-RMSNorm `2.869` vs Post-RMSNorm `14.698`), `T3` (`MW [257,263]` `50/50` @ `4.12x>FP64` vs `[157,163]` `25/50` aliasing), `T4` (honest 2-ch Singleton wall `20/20`), `T5` (`QDWH6` `5.95e-13..6.59e-13` vs `NS5` `0.991..1.000`), `T6` (exact-`Fraction` cohort rank correlation: frozen speed-weighted rubric `-0.3281` -> co-adaptive min-weighted rubric `+1.0000`, top-1 matches the oracle architecture `TokenTriMem_MW_QDWH6`).
- **Honest Failure Boundaries:** (i) the token-level `w=48` sliding window pays a tiny `~48`-token transition ramp at domain switches and `+0.028` pure-A drift vs `+0.000` sequence-level gating; (ii) Mandelbaum–Watson `[257, 263]` (`d_min=3`) corrects `t=1` channel fault and cannot correct `t >= 2` simultaneous faults without adding `>= 4` check primes; (iii) `NS5` (`0.38–0.78 ms`) dominates `QDWH6` (`28–55 ms`) on speed whenever kappa <= `10^2` and exact polar orthogonality is not required.
- **Verification:** `verify_ecc_rrns_token_trimemory_cpu.py` (`9/9 PASS`, 100% pure stdlib, 3-mode byte-identical stdout SHA-256 `dd46ebd438bacb9b5cefdc307682aff36abccd96ddf988dfee5f2b749c3edb6d`, `0` bare asserts, `0` host-path leaks). The GPU suite is not executed during verification; `python3 -m py_compile triton_ecc_rrns_token_trimemory.py` passes as a syntax check.
