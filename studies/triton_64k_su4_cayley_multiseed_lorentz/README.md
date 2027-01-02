# Triton 64K SU(4) Cayley Multi-Seed Study (Lorentz)

Verified GPU/Triton hardware study captured on an NVIDIA GeForce RTX 3080 Laptop GPU
(8 GiB VRAM, `sm_86`, bf16). Environment declaration: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`
(single-host laptop timings; not a controlled benchmark claim). `WEIGHTS=0` — no model
weights or binaries are included.

## Contents

| File | Description |
|---|---|
| `REPORT.md` | Full study report: benchmark tables, exact-algebra results, adversarial traps, honest failure boundaries |
| `triton_64k_su4_cayley_multiseed.py` | The GPU/Triton experiment script that produced the results (requires CUDA + Triton and sibling experiment modules from the original workspace; not runnable standalone from this directory) |
| `move1_parth_64k_results.json` | Captured GPU results (all numbers referenced by the report and verifier) |
| `verify_move1_part_h_cpu.py` | Pure-stdlib exact CPU verifier — audits the captured JSON plus exact-fraction (`Fraction`) algebraic proofs; zero numpy/torch/GPU, zero bare `assert` statements |

## Headline results

- Honest 3-seed (`2027/3037/4049`) matched-param ablation across 4 compact `800p =
  3.125 KiB` graft families vs a steelmanned `526,336p = 2,056 KiB` dense SwiGLU
  (`lr=8e-4`): the prior raw `-0.64 BPB` win was a hot-LR (`3e-3`) artifact — at
  `lr=8e-4` SwiGLU wins raw BPB (`5.552` vs `5.602` real prose; `5.784` vs `6.289`
  StructB), while the `3.125 KiB` `SU(4)` Cayley still captures `98.2%` of the
  `657.9x`-larger SwiGLU gain on real disjoint English prose (`-2.84` vs `-2.89 BPB`,
  `5.602 +/- 0.218`), edges `SO(8)` (`5.606`) and `LowRank-MLP` (`5.622`) on prose,
  and beats `SO(8)` by `-0.125 BPB` on StructB (honest negative: `LowRank-MLP` wins
  converged StructB `6.010`).
- Fused Triton `SU(4)` Cayley apply at `64K` (`65,536 x 512`): `3.426 ms` vs PyTorch
  `exp(A)` `12.681 ms` (`3.70x` faster), `tri == ref err = 1.4e-6`, matching `exp(A)`
  within `0.004 BPB`, with exact `Q(i)` determinant-phase proof `det = 24/25 + 7/25 i`.
- Live `64K` (`65,536`-token) context push on 8 GiB RTX 3080: `170,902 tok/s` in
  `2,225.8 MiB` (`2.17 GiB` vs `128 GiB` ALiBi mask = `504,578x` KV cut), `100.0%`
  verbatim recall (`38/38`); `64K` parallel Kalman scan `45.98 -> 1.549 ms` (`29.68x`,
  `7.11x` KV `64 -> 9 MiB`), 4-regime `64K` needle `1.0000` vs Post-RoPE `0.0898`.
- Lorentz hyperboloid vs Poincaré recall sweep (`R = 8.5..25.0`): BF16 Poincaré
  collapses at `R=8.5` (`0.0156`), FP32 Poincaré collapses at `R=19/22/25` (`0.0156`),
  while the repaired Lorentz index holds `1.0000` across all `R <= 25`.

## Verifying

CPU-only, pure standard library (no GPU, no third-party packages):

```bash
python3 -I -B verify_move1_part_h_cpu.py          # mode 1
python3 -I -O -B verify_move1_part_h_cpu.py        # mode 2 (optimized)
python3 -I -B -W error verify_move1_part_h_cpu.py  # mode 3 (warnings as errors)
```

All three modes must produce byte-identical stdout ending in
`SUMMARY: PASS=11, FAIL=0, TRAPS=6/6` (11/11 checks pass, 6/6 adversarial traps fired).
