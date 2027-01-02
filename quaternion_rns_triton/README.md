# Triton Quaternion-RNS (`H(Z)/(p) ~= M_2(F_p)`) Engine & Co-Adaptive Meta-Rubric

Related to `kernels#103` (full end-to-end encode+compute+decode cost) and `kernels#123` (RNS / HoloSphere).
`WEIGHTS=0` (pure arithmetic / number-theoretic kernels; zero learned model weights).

## Summary

For every odd prime `p` (both split `p = 1 mod 4` and inert `p = 3 mod 4`), the explicit isomorphism `H(Z)/(p) ~= M_2(F_p)` packs each quaternion prime channel into **one** real `(2M, 2K) x (2K, 2N)` GEMM (`8 MKN` FMAs/prime vs `16 MKN` for Hamilton or Cayley-Dickson Gaussian-RNS).

- **Zero-overflow FP16 Tensor Core law:** centered residues `|r| <= (p-1)/2 <= 125` for `p <= 251` satisfy `2K * 125^2 <= 1024 * 125^2 = 16,000,000 < 2^24 = 16,777,216` up to `K = 512`, so Ampere `FP16 -> FP32` `HMMA` accumulation is provably bit-exact.
- **Fused Triton Garner decode:** centered mixed-radix CRT reconstruction executes entirely in GPU registers, eliminating the `89.9%–93.7%` encode/decode bottleneck of eager RNS (`13.66x` full-E2E speedup over eager `QuatRNS_Eager_FP32_L8`).
- **Gaussian-RNS comparison:** the `8 MKN` vs `16 MKN` algebraic reduction yields a measured `2.04x` GEMM speedup (`1.47 ms` vs `3.01 ms` at `512^3, L=8`) and unlocks inert primes `p = 3 mod 4`.

## Hardware & Claim Scope

All measurements were recorded on an **NVIDIA GeForce RTX 3080 Laptop GPU** (`sm_86`, PyTorch `2.15.0+cu132`, Triton `3.9.0`).
**Status: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`** — thermals and clocks on an uncontrolled laptop GPU are not controlled, and FP64 comparisons rely on consumer Ampere's **`1:64` FP64 throttle**. On datacenter `1:2` FP64 GPUs (A100/H100), `cuBLAS_FP64` closes most of the gap at `kappa <= 10^12`; Quaternion-RNS's durable advantage there is exact `>53`-bit / `kappa >= 10^14` arithmetic.

## Full End-to-End Crossover (`kernels#103`: Encode + GEMM + Decode)

Medians of 5 steady-state CUDA-event runs, single-shot `S=1` unless noted (`512^3`, `kappa = 10^12` vs well-conditioned `kappa = 10^1`):

| Kernel | `512^3 k=10^1` E2E (ms) | `512^3 k=10^12` E2E (ms) | `512^3 k=10^12` Rel. Err | `256^3 k~1.6e15` E2E (ms) | `256^3` Rel. Err |
|---|---:|---:|---|---:|---:|
| `cuBLAS_FP16_Hamilton` | **0.505** (3.19x faster) | 0.431 | 1.00e+06 (FAIL) | 0.172 | 1.00e+06 (FAIL) |
| `cuBLAS_FP32_Hamilton` | **1.091** (1.48x faster) | 1.012 | 1.20e+05 (FAIL) | 0.232 | 1.63e+08 (FAIL) |
| `cuBLAS_FP64_Hamilton` | 16.948 | 16.943 | 2.11e-04 (12 digits lost) | 2.854 | 2.30e-01 (23% FAIL) |
| `GaussRNS_CD_FP32_L8` (eager) | 29.661 | 29.704 | 0.00e+00 | 6.636 | wrap |
| `QuatRNS_Eager_FP32_L8` (eager) | 23.214 | 23.238 (93.7% enc/dec) | 0.00e+00 | 5.152 | wrap |
| `QuatRNS_Triton_FP32_L8` (fused) | 2.677 | 2.661 | 0.00e+00 | 0.466 | wrap |
| **`QuatRNS_Triton_FP16TC_L8`** (`62.8b`) | 1.611 | **1.701 (`9.96x` over FP64)** | **0.00e+00** | 0.321 | wrap |
| **`QuatRNS_Triton_FP16TC_L10`** (`78.1b`) | 2.213 | **2.225 (`7.61x` over FP64)** | **0.00e+00** | **0.474 (`6.02x` over FP64)** | **4.20e-17** |

- **Well-conditioned `512^3 k=10^1` honest result:** `cuBLAS` FP16 (`0.505 ms`) and FP32 (`1.091 ms`) win; RNS still spends `68.6%` of single-shot E2E in encode/decode.
- **Ill-conditioned `512^3 k=10^12`:** `L8` / `L10` beat throttled FP64 by `9.96x` / `7.61x` at exact `err=0.0`; amortized chained `S=4` gives **`20.38x` / `15.94x`** (`3.30 ms` / `4.22 ms` vs `67.28 ms`).
- **Catastrophic cancellation `256^3 k~1.6e15` (`max|C| ~ 2e19`):** both FP64 (`23.0%` error) and `L8` wrap fail; `78.1`-bit `L10` holds `err = 4.20e-17` and is **`6.02x`** faster than FP64.
- **Break-engine audits:** `passed=true, violations=[]` (`9.96x` ratio `0.1004`, headroom `32.16b`; `L10` ratio `0.1654`, headroom `14.72b`). Trap `T02` proves naive `p <= 541` overflow (`rel_err=447.2` at coherent `K=512` despite `0.0` at `K=128`).

## Co-Adaptive Meta-Rubric Telemetry (`LPI-524`)

Scored over measured telemetry with zero-leakage `OOD_INJECT -> OOD_HOLDOUT` split:
- Frozen rubric `Psi_0` collapses to Goodhart (`R_HBoK = -0.3185`, picks `cuBLAS_FP16`, holdout reward `0.010`).
- Co-Adaptive additive rubric reaches **`R_HBoK = +0.6740`** (`+0.9925` lift), discovering and selecting **`QuatRNS_Triton_FP16TC_L10`** (unseen holdout reward `0.967`). Discrepancy + conjunctive `min` variant reaches `+0.5520`.
- Blind (`Wall A`) and signature-veto (`Wall B`) collapse modes are both empirically confirmed (`-0.2491` / `+0.1766`, holdout `0.009`).

## Contents & Reproduction

- `rns_quaternion_metarubric_lab.py` — self-contained Triton + PyTorch benchmark/audit script (`13/13` oracle gates, `3/3` traps fired in original receipt run; `GPU_AFTER = 0 B`). Requires CUDA GPU + PyTorch + Triton; GPU execution was not re-run during PR packaging (existing verified receipts packaged as-is).
- `OPTION_C_TRACK_C2_QUATERNION_RNS_LAB_REPORT.md` — full lab report and all 15-kernel breakdowns.
- `rns_quaternion_results.json` — raw measured results JSON.
- `rns_audit_L8_512_k12.json`, `rns_audit_L10_256_k16.json` — independent break-engine audit receipts.

Syntax check (no GPU required):
`python3 -I -B -m py_compile rns_quaternion_metarubric_lab.py`
