# Triton 128K Polar Hybrid Pareto Study

Verified GPU/Triton hardware study captured on an NVIDIA GeForce RTX 3080 Laptop GPU
(8 GiB VRAM, `sm_86`, bf16). Environment declaration: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`
(single-host laptop timings; not a controlled benchmark claim). `WEIGHTS=0` — no model
weights or binaries are included.

## Contents

| File | Description |
|---|---|
| `REPORT.md` | Full study report: benchmark tables, exact-algebra results, adversarial traps, honest failure boundaries |
| `triton_128k_su4_lowrank_hybrid.py` | The GPU/Triton experiment script that produced the results (requires CUDA + Triton and sibling experiment modules from the original workspace; not runnable standalone from this directory) |
| `move1_parti_128k_results.json` | Captured GPU results (all numbers referenced by the report and verifier) |
| `verify_move1_part_i_cpu.py` | Pure-stdlib exact CPU verifier — audits the captured JSON plus exact-fraction (`Fraction`) algebraic proofs; zero numpy/torch/GPU, zero bare `assert` statements |

## Headline results

- **Matched-`6.25 KiB` (`1,600p` exact) 3-seed (`2027/3037/4049`) Polar Hybrid ablation**
  across 4 graft families vs a steelmanned `526,336p = 2,056 KiB` dense SwiGLU
  (`lr=8e-4`, `329x` larger): at converged `Conv-45` the `6.25 KiB` SU(4)+LowRank
  Polar Hybrid Pareto-dominates BOTH pure `6.25 KiB` baselines on BOTH domains —
  StructB `5.8344 +/- 0.028` (vs Pure-SU(4) `5.8503`, Pure-LowRank `5.9913`) and real
  English prose `5.5453 +/- 0.150` (vs `5.5962` / `5.5921`) — and even edges out the
  `329x`-larger SwiGLU on both (`5.8467` / `5.5574`) with `8.0x` / `1.6x` lower seed
  variance. Honest caveat: at `Rapid-12` the SwiGLU still descends faster (`9.74` /
  `6.37`) before the Polar Hybrid overtakes at `Conv-45`.

| Conv-45 BPB (3-seed mean) | Struct B | Real Prose |
|---|---:|---:|
| `6.25 KiB` Polar Hybrid (`1,600p`) | **`5.8344`** | **`5.5453`** |
| `6.25 KiB` Pure SU(4) (`1,600p`) | `5.8503` | `5.5962` |
| `6.25 KiB` Pure LowRank-MLP (`1,600p`) | `5.9913` | `5.5921` |
| `2,056 KiB` SwiGLU (`526,336p`, `329x` larger) | `5.8467` | `5.5574` |

- **Live `128K` (`131,072`-token) context push on 8 GiB**: `160,050 tok/s` in
  `3,512.0 MiB` (`3.43 GiB` vs `512 GiB` ALiBi mask = `2,018,311.7x` KV cut),
  `100.0%` verbatim recall (`48/48` needles); `128K` parallel Kalman scan
  `116.71 -> 3.990 ms` (`29.25x`, `7.11x` KV `128 -> 18 MiB`), 4-regime `128K` needle
  `1.0000` vs Post-RoPE `0.0889`.
- **Fused Triton `SU(4)` Cayley at `128K`** (`131,072 x 512`): `6.582 ms` vs PyTorch
  `exp(A)` `24.74 ms` (`3.76x` faster), `tri == ref err = 1.4e-6`.
- **Lorentz vs Poincaré** (`R = 8.5..30.0`): BF16 Poincaré collapses at `R=8.5`
  (`0.0156`), FP32 Poincaré collapses at `R=19/25/30` (`0.0156`), Lorentz holds
  `1.0000` across all `R <= 30`.

## Verifying

CPU-only, pure standard library (no GPU, no third-party packages):

```bash
python3 -I -B verify_move1_part_i_cpu.py          # mode 1
python3 -I -O -B verify_move1_part_i_cpu.py        # mode 2 (optimized)
python3 -I -B -W error verify_move1_part_i_cpu.py  # mode 3 (warnings as errors)
```

All three modes must produce byte-identical stdout ending in
`SUMMARY: PASS=10, FAIL=0, TRAPS=6/6` (10/10 checks pass, 6/6 adversarial traps fired).
