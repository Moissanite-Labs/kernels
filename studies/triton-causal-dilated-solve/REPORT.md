# Study report: fused causal dilated triangular solve

## Provenance

This study was preregistered before any GPU run. The sealed preregistration SHA-256 is `973a49793203341ffda38835990cb7f6fdaf7a774ed5de4a0dad3e86af4c270e`. The preregistration fixed the numerical grid, the training configuration, the promotion gates, and the paired-operator comparisons. No gate was changed after seeing data.

## The kernel

The recurrence on each lane is `x[t] = (y[t] + c*b[t]*x[t-d]) / (1 + c*a[t])` with `c = 0.325`. This solves `(I + cL) x = y` where `L` is strictly lower triangular with `L[t][t-d] = -b[t]`. The map on each link is affine: `u -> w*u + v` with `w = c*b[t]/(1+c*a[t])` and `v = y[t]/(1+c*a[t])`. Composing affine maps is associative, so a parallel scan applies.

The Triton kernel assigns one warp to each (lane, residue mod d) pair. Each warp scans tiles of up to 128 links using `tl.associative_scan`, carrying the last value in a register across tiles. Grounded boundaries zero the first multiplier. The reverse scan reads `b[t+d]` and solves `(I + cL^T) z = g`. The VJP stores are `grad_y[t] = z[t]`, `grad_a[t] = -c*z[t]*x[t]`, `grad_b[t] = c*z[t]*x[t-d]`.

One forward launch and one backward launch handle contiguous FP32 inputs. Work is linear in sequence length. No intermediate scan touches HBM.

## Numerical correctness (E1, PASS)

24 configurations: lengths T = 64, 128, 256, 512 and dilations d = 1, 2, 4, 8, 16, 32, each with 4 lanes. Inputs are seeded FP32 tensors. The dense FP64 reference builds the explicit triangular matrix and solves with `solve_triangular`. The VJP reference uses `torch.autograd.grad` on the dense solve.

| Quantity | Worst relative inf error | Tolerance |
|---|---:|---:|
| Forward x | 1.7981e-7 | 1e-5 |
| VJP grad_y | 1.9254e-7 | 1e-4 |
| VJP grad_a | 3.4872e-7 | 1e-4 |
| VJP grad_b | 2.7714e-7 | 1e-4 |

All 48 compiled directions (24 configs x 2 directions) reported zero register spills and zero shared-memory bytes. Register counts were 18 (forward) and 30 (backward).

The standalone verifier independently re-derives every stored FP64 reference from the seeded inputs using a pure-Python FP64 recurrence. It confirms the recurrence matches an independent dense solve.

It verifies the adjoint and all three VJP gradients in exact rational arithmetic (`Fraction`). The exact residual `M x - y` is zero in rational arithmetic. The VJP identities `<g, dx/db> = grad_b`, `<g, dx/da> = grad_a`, and `<g, dx/dy> = grad_y` hold exactly.

## Matched training (E1, speed gate FALSIFIED)

48 independent runs: 4 lengths x 3 seeds (18013, 18041, 18077) x 4 arms. Each run trained a 464,384-parameter model for 128 updates on 2,048 WikiText-2 bytes per update. Within each seed and length, all four arms shared initial tensor hashes and data batches.

| Gate | Result | Verdict |
|---|---|---|
| Speed >= 2x in every cell | 10/12 | FALSIFIED |
| Energy >= 1.8x tok/J in every cell | 12/12 | PASS |
| NLL match < 0.005 in every cell | 12/12 (max 4.27e-7) | PASS |
| Multi-scale beats attention on all four measures | NLL 12/12, time 0/12, energy 0/12, decode 0/12 | FALSIFIED |

The two speed misses were T=64/seed=18013 (1.821x) and T=128/seed=18077 (1.886x). Mean speedups conceal these misses. Causal attention was faster, more energy-efficient, and faster at decode in all 12 cells. Multi-scale Triton lowered test NLL versus attention by 0.026 to 0.069 nats depending on length, but this did not translate to speed or energy wins.

## Paired operator study (E2)

18 runs: 3 seeds x 6 arms. Every seed trained six arms for 512 steps on 16 Wiki windows and 16 mod-32 oscillators at length 64 per update. The architecture has 471,584 parameters.

| Comparison | Ticks | Time | Energy | Max NLL drift | Verdict |
|---|---|---|---|---|---|
| Strict vs Base | 0.51x | 0.80-0.84x | 1.14-1.26x | 0.006-0.074 | FALSIFIED (drift > .005) |
| Direct vs Base | 0 | 0.43-0.50x | 1.99-2.11x | 0.014-0.226 | speed PASS, quality FALSIFIED |
| Coupled adaptive vs coupled base | 1.14-1.15x | 1.06-1.12x | 0.88-0.90x | 0.014-0.232 | FALSIFIED |

Strict adaptive tolerance (1e-6 vs 1e-4) cut tick counts roughly in half. Only one seed (18041) passed both the 0.80 time ratio and the 1.20 energy ratio. Strict's largest drift was on oscillator length 256. Direct inversion of the same frozen trained states changed reported mean NLL by at most 0.000089, confirming the larger discrepancies arose along different training trajectories rather than from evaluation noise.

The direct analytic inverse for the 2x2 block skew system `K = aI + bJ` (where `J^2 = -I`) uses `(aI - bJ)/(a^2 + b^2)` with the opposite sign in the adjoint. The strict adaptive preconditioner is `I + gamma* J` with `gamma* = -b*u/(a + sqrt(a^2 + b^2*u))` and `u = 1 + 1/(c^2*(a^2+b^2))`.

## Power ledger

180 metered intervals, 78,526 NVML readings, 11.64514 GPU Wh total. Endpoints were synchronized and background samples integrated by trapezoids in monotonic nanoseconds and milliwatts. Correctness probes, warmups, and evaluation are excluded from metered totals.

| Metered work | Intervals | Readings | Wall s | Mean W | GPU Wh |
|---|---:|---:|---:|---:|---:|
| E1 training | 48 | 24,435 | 205.333 | 49.70 | 2.83449 |
| E1 decode | 48 | 2,462 | 19.875 | 53.44 | 0.29501 |
| E2 training | 18 | 21,819 | 179.628 | 62.90 | 3.13834 |
| E3 (separate study) | 66 | 29,810 | 243.527 | 75.23 | 5.37280 |

## Offline verification

`verify_study.py` runs on CPU with zero GPU, torch, or triton dependency. It checks:

| # | Check |
|---|---|
| 1 | All 24 NUM.json references re-derived from seeded inputs via an independent FP64 recurrence and an independent dense solve |
| 2 | Exact rational residuals and VJP identities using `Fraction` arithmetic |
| 3 | All 24 error entries within tolerance, all 48 compile records spill-free |
| 4 | All E1 speedups, energy ratios, NLL gaps, and attention comparisons recomputed from E1.csv |
| 5 | All E2 tick ratios, time ratios, energy ratios, and per-task NLL deltas recomputed from E2.csv and cross-checked against VERDICTS.json |
| 6 | POWER.csv totals: 180 intervals, 78,526 readings, 11.64514 GPU Wh |
| 7 | Every VERDICTS.json verdict consistent with recomputed metrics |

It also runs 142 adversarial mutations covering corrupted tolerances, spill counts, speedups, NLL deltas, energy ratios, CSV totals, recurrence signs, direct-inverse signs, and verdict flips. All 142 are killed with zero survivors.

Three isolated Python modes (`-I -B`, `-I -O -B`, `-I -B -W error`) produce byte-identical output.

## Scope and limitations

Single RTX 3080 Laptop GPU. Single training run per cell on a shared host. CPU load and timing varied, particularly at lengths 128 and 256.

The speed and energy baselines are freshly paired, not previously published. The 24-step outer equilibrium loop, layout copies, and all model work are included in reported times. The single-launch claim applies to each triangular solve individually.

WikiText-2 only; no other corpora. Fixed ticks and length-specific training differ from prior work, so speed ratios use the new paired baseline. No model weights are distributed. WEIGHTS=0.
