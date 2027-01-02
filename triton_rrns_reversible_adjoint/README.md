# Fused Triton RRNS [157, 163] Auto-Promoting Reversible Adjoint

Exact quaternion reverse-mode adjoint engine on Ampere `sm_86` FP16 Tensor Cores, built on the
Quaternion-RNS Weft plugin layer (PR `#140`). Four fused Triton kernels cover the full
end-to-end path — `int64 -> M_2(F_p)` encode, in-RNS `2x2` adjugate-transpose (Hamilton
conjugate), K-chunked FP16-TC mod-p GEMM, and single-pass Garner decode with redundant
RRNS `[157, 163]` wrap-guard — across four dynamic-range tiers (`L8` 62.8b, `L10` 78.1b,
`L12` 93.3b, `L16` 123.1b) with live Step-0 auto-promotion `L8 -> L10 -> L12 -> L16` and
zero silent corruption.

**Hardware / scope:** NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB VRAM) —
**`UNCONTROLLED_LAPTOP_NOT_CLAIMED`** (uncontrolled laptop hardware; figures are
indicative, not datacenter claims) | **`WEIGHTS=0`** (no model weights) |
**`PyTorch VRAM after = 0 B`**.

## Contents

| File | Role |
| :--- | :--- |
| `triton_rrns_adjoint_gpu.py` | Fused Triton kernels + engine + full benchmark suite (`--audit-grad` for the 6/6 GPU audit) |
| `verify_rrns_adjoint_cpu.py` | Pure-stdlib exact CPU verifier (`int`/`Fraction` oracle, zero bare asserts) |
| `benchmark_results.json` | Recorded GPU benchmark artifact audited by the CPU verifier |
| `REPORT.md` | Full report: architecture, benchmarks, traps, honest limits |

## Benchmark 1 — Full E2E stiff bilinear adjoint (issue `#103` cost accounting)

`M=K=N=256` quaternions (1024 real dims). Timings include **100% of E2E work**:
`int64 -> M_2(F_p)` encode + in-RNS `2x2` adjugate-transpose + `2x` FP16-TC mod-p GEMMs
(`dX = G W*`, `dW = X* G`) + Garner decode + RRNS `[157, 163]` check + atomic wrap flag.

| kappa | BF16 err | FP32 err | FP64 err | Fused Triton-RRNS (tier) | Speedup vs FP64 | Auto-promotion |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `1e4` | 6e-4 | 0.0 | 0.0 | 0.93 ms (`L8`) | 9.59x | — |
| `1e12` | 0.66 | 156.4 | 0.0 | 0.93 ms (`L8`) | 7.15x | — |
| `1e15` | 0.66 | 1.4e6 | 0.0 | 1.13 ms (`L10`) | 5.88x | `L8(CANARY)->L10` |
| `1e19` | 0.66 | 1.8e9 | 2.40 | 1.57 ms (`L12`) | 4.25x | `L8(WRAP)->L10(CANARY)->L12` |
| `4e24` | 0.66 | 9.7e14 | 6.0e5 | 2.17 ms (`L16`, 123.1b) | 3.07x | `L8(WRAP)->L10(WRAP)->L12(CANARY)->L16` |

At full 123-bit exact `L16` + `[157, 163]` guard (`kappa = 4e24`), the fused engine runs
**3.07x faster end-to-end than cuBLAS FP64** while recovering exact `0.0` slow gradients
where FP64 suffers ~600,000x catastrophic cancellation.

## Benchmark 2 — Closed-loop stiff training (80 steps, `B=256`, `d=256q`, `T=1024`, kappa=1e19)

261,120 real trainable params, Heavy-Ball optimizer, live `T=1024` bijective integer
symplectic kick-drift reversibility (`max|S_0_rec - S_0| = 0`, O(1) memory):

| Method | Wall (80 steps) | Speedup vs FP64 | Peak act VRAM | Final param rel err |
| :--- | :---: | :---: | :---: | :---: |
| `BF16` | 116.89 ms | 4.65x | 14.50 MiB | 0.678 (stalled) |
| `FP32` | 11.77 ms | — | 14.88 MiB | 79.8 (exploded step 1) |
| `FP64_Adjoint` | 543.93 ms | 1.00x | 15.62 MiB | 2.77 (diverged) |
| `FP64_Checkpointed` | ~625 ms | 0.87x | 2048.00 MiB | 2.77 (diverged) |
| **`Triton_RRNS_AutoRev`** | **92.00 ms** | **5.91x** | **39.00 MiB (52.5x less)** | **0.00005 (55,366x cleaner than FP64)** |

Step-0 auto-promotion `L8->L10->L12` fired live with 0 silent wraps; final loss `2.15e-06`.

## Verification

- `python3 -I -B verify_rrns_adjoint_cpu.py --audit-rrns` — **20/20 PASS**, byte-identical
  stdout across `-I -B`, `-I -O -B`, and `-I -B -W error` (all `rc=0`, zero stderr).
  Covers: exact `H(Z)/(p) ~= M_2(F_p)` ring homomorphism + `2x2` adjugate identity across
  all 18 primes, Garner + RRNS wrap-guard and Step-0 promotion ladder, exact `T=512`
  symplectic O(1)-memory reversibility, 5 adversarial traps, and an independent exact
  `Fraction` recomputation of the cohort-calibrated rubric from the JSON artifact.
- `python3 -I -B triton_rrns_adjoint_gpu.py --audit-grad` — **6/6 PASS** on GPU
  (requires CUDA + Triton; not run in CPU-only CI).
- Both `.py` files contain **0 bare `assert` statements** (safe under `python3 -O`).

## Honest limits

- **Where BF16/FP32 win:** for well-conditioned dense workloads (`kappa <= 1e4`) where
  FP32 error is negligible, BF16/FP32 match or slightly beat `L8` on small single-shot
  shapes (0.90 ms vs 0.93 ms) without fixed-point quantization setup. This engine pays off
  only when cancellation actually kills float pipelines (`kappa >= 1e8`).
- **Reversibility needs bits:** zero-bit O(1)-memory inversion holds strictly for bijective
  / symplectic / isometric steps; dissipative contractive maps require `O(log(1/|det J|))`
  bit-tape or `sqrt(T)` checkpointing (trap `T3`).
- **Laptop GPU:** all timings are from an uncontrolled laptop RTX 3080
  (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`); treat absolute ms as indicative.
- RRNS `[157, 163]` false-negative rate is `1/25,591 = 3.91e-5` per unguarded wrap; the
  free top-digit canary gives deterministic boundary detection.

Related: `#103`, `#123`. Builds on `#140`.
