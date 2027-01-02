# Triton Auto-Tier ECC + Dual-Gram Woodbury + Catalytic RRNS + SU(4) 32K Study

Verified GPU/Triton hardware study captured on an NVIDIA GeForce RTX 3080 Laptop GPU
(8 GiB VRAM, `sm_86`, bf16). Environment declaration: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`
(single-host laptop timings; not a controlled benchmark claim). `WEIGHTS=0` — no model
weights or binaries are included.

## Contents

| File | Description |
|---|---|
| `REPORT.md` | Full study report: benchmark tables, exact-algebra results, adversarial traps, honest failure boundaries |
| `triton_catalytic_woodbury_arbiter1_32k.py` | The GPU/Triton experiment script that produced the results (requires CUDA + Triton and sibling experiment modules from the original workspace; not runnable standalone from this directory) |
| `move1_partg_results.json` | Captured GPU results (all numbers referenced by the report and verifier) |
| `verify_move1_part_g_cpu.py` | Pure-stdlib exact CPU verifier — audits the captured JSON plus exact-fraction (`Fraction`) algebraic proofs; zero numpy/torch/GPU, zero bare `assert` statements |

## Headline results

- Runtime `B_min(T, lam, eps)` Auto-Tier ECC dispatcher (16D Sedenion `d_min=2` fast path
  -> MW `[257, 263]` `d_min=3` cold repair): `20.33 ms` vs Always-MW `84.34 ms` (`4.15x`)
  and Always-FP64 `390.52 ms` (`19.21x`) over a 100-step live GPU trajectory with a 2%
  adversarial SDC burst; wins for fault rate `p < 22%`.
- Fused Triton unit-norm Dual-Gram Woodbury + Sylvester determinant identity
  `det(I - R) = lam^r / det(G + lam I_r)` (exact-`Q` `9/80`, free `O(r)` Cholesky
  log-evidence): `0.202 ms` vs dense `eigh` `59.923 ms` (`296.95x` faster);
  `Trimmed-Lev` `0/24` poison vs D-opt `24/24`; `O(8, Q)` `408`-batch hard cap.
- Live GPU 3-register catalytic-reversible RRNS tree evaluator (beating the `h+1 = 4`
  black-pebble bound): `229,376/229,376` exact outputs plus `100%` bit-exact garbage
  restoration across 14 primes in `1.449 ms`.
- Live GPU hyperbolic precision collapse: BF16 Poincaré at `R = 8.5` recall `0.0156` vs
  FP32 `1.0`; FP32 Poincaré at `R = 19` recall `0.0156` vs repaired Lorentz `1.0`;
  pure `O(1)` recurrent state at `K = 1024` recall `0.0918` vs TriMemory `1.0000`.
- Repaired `3.125 KiB` `Spin(6) ~= SU(4)` `exp(A)` graft (`657.9x` smaller than the
  `2,056 KiB` dense MLP) beats the dense MLP by `-0.64 BPB` (`5.996` vs `6.635`, `100%`
  verbatim recall) on the `22.34M` 32K stack (`180k tok/s`, `1.04 GiB`); honest negative
  on the raw `S^2` residual (`6.678` BPB).

## Verifying

CPU-only, pure standard library (no GPU, no third-party packages):

```bash
python3 -I -B verify_move1_part_g_cpu.py        # isolated, no bytecode
python3 -I -O -B verify_move1_part_g_cpu.py     # optimized
python3 -I -B -W error verify_move1_part_g_cpu.py
```

All three modes produce byte-identical stdout (SHA-256
`7b5e8ad37564ddda1b71639ff30d8ab5d98d73f017adb281644fb67649486741`) ending in:

```
SUMMARY: PASS=13, FAIL=0, TRAPS=6/6
```

See `REPORT.md` for the complete benchmark tables, theorems, hardware disclaimers,
and failure-boundary discussion.
