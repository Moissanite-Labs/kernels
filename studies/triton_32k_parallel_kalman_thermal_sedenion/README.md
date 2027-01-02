# Triton 32K Parallel Kalman + ThermalGauge + 16D Sedenion Study

Verified GPU/Triton hardware study captured on an NVIDIA GeForce RTX 3080 Laptop GPU
(8 GiB VRAM, `sm_86`, bf16). Environment declaration: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`
(single-host laptop timings; not a controlled benchmark claim). `WEIGHTS=0` — no model
weights or binaries are included.

## Contents

| File | Description |
|---|---|
| `REPORT.md` | Full study report: benchmark tables, exact-algebra results, adversarial traps, honest failure boundaries |
| `triton_32k_parallel_kalman_thermal_sedenion.py` | The GPU/Triton experiment script that produced the results (requires CUDA + Triton and sibling experiment modules from the original workspace; not runnable standalone from this directory) |
| `move1_partf_32k_results.json` | Captured GPU results (all numbers referenced by the report and verifier) |
| `verify_move1_part_f_cpu.py` | Pure-stdlib exact CPU verifier — audits the captured JSON plus exact-fraction (`Fraction`) algebraic proofs; zero numpy/torch/GPU, zero bare `assert` statements |

## Headline results

- Chunked parallel associative-reset prefix-scan Triton kernel: up to `29.38x` scan
  speedup at `T = 32,768` with `max |diff| = 7.63e-06` vs the sequential scan and
  `1.0000` needle accuracy (vs `0.1484` post-hoc), `7.11x` BF16-to-2-bit KV cut.
- 22.34M-parameter Triton model at 32K context: `182.29 ms`, `179,760 tok/s`,
  `1,176.1 MiB` peak VRAM, while ALiBi-SDPA OOMs (its 32K bias mask alone is 32.0 GiB).
- Sqrt-free dimensionally-bounded `ThermalGauge`: exact signed-affine invariance
  (`err = 2.62e-06`), universal `max_rms <= 1.0` SOS bound, and honest `+0.125 BPB`
  deficit vs RMSNorm on symmetric residual streams.
- 16D Sedenion `4+8+4` Moreno code: `d_min = 2` weight-2 aliasing wall (fast detector)
  vs MW `[257, 263]` RRNS ECC `d_min = 3` with 20/20 bit-exact correction.

## Verifying

CPU-only, pure standard library (no GPU, no third-party packages):

```bash
python3 -I -B verify_move1_part_f_cpu.py        # isolated, no bytecode
python3 -I -O -B verify_move1_part_f_cpu.py     # optimized
python3 -I -B -W error verify_move1_part_f_cpu.py
```

All three modes produce byte-identical stdout (SHA-256
`dbac30dd3d2da9463c34a8f2c5a99b2b1c334647bc75ff69b6cb4e26089173c9`) ending in:

```
SUMMARY: PASS=11, FAIL=0, TRAPS=6/6
```

See `REPORT.md` for the complete benchmark tables, theorems, hardware disclaimers,
and failure-boundary discussion.
