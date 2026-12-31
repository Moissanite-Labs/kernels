# Triton causal dilated triangular solve

A fused Triton kernel solves the causal dilated recurrence `x[t] = (y[t] + c*b[t]*x[t-d]) / (1 + c*a[t])` in one launch per direction. One warp owns one lane and one residue class modulo the dilation `d`. The scan and the carry across tiles stay in registers. Only inputs and outputs touch HBM.

A reverse-scan kernel computes the adjoint VJP with the same launch pattern.

The kernel is numerically verified against a dense FP64 triangular solve on 24 configurations (4 lengths x 6 dilations). Worst forward relative error is 1.80e-7. Worst VJP error is 3.49e-7. All 48 compiled directions report zero register spills and zero shared-memory bytes.

In matched 464,384-parameter training runs the fused kernel was faster than the equivalent PyTorch reference in 10 of 12 cells. The preregistered gate required 12 of 12 at 2x, so the speed gate is FALSIFIED.

The kernel was more energy-efficient in 12 of 12 cells (gate: 1.8x tok/J, PASS). Test NLL matched the PyTorch reference to within 4.27e-7 in all 12 cells.

Causal attention still won on training time, energy, and decode speed in all 12 cells.

A paired operator study compared iterative and direct solvers for a 2x2 block skew system. The direct analytic inverse took zero iterative ticks and beat strict adaptive tolerance on speed and energy in 3 of 3 seeds. Independently trained direct models still drifted beyond the 0.005 NLL parity bound.

Strict adaptive tolerance cut tick counts roughly in half but did not restore parity. Coupled skew adaptive preconditioning increased ticks and reduced efficiency.

## Files

| File | What it is |
|---|---|
| `triton_dilated_solve.py` | The fused Triton 3.9.0 kernel (forward + adjoint VJP) |
| `reference.py` | Pure-stdlib CPU reference: seeded inputs, FP64 recurrence, exact rational checker |
| `verify_study.py` | Standalone CPU verifier. No torch, no triton, no GPU. |
| `NUM.json` | 24 numerical correctness entries with FP32 kernel outputs, FP64 references, errors, compile stats |
| `E1.csv` | 48 matched training runs: 4 lengths x 3 seeds x 4 arms |
| `E2.csv` | 18 paired-operator runs: 3 seeds x 6 arms |
| `POWER.csv` | 180 power-meter intervals with per-interval joules and wattage |
| `VERDICTS.json` | Preregistered verdicts with per-cell metrics |
| `REPORT.md` | Full study report with methods, tables, and scope |
| `SHA256SUMS` | SHA-256 manifest for every file in this directory |

## Verification

Run `python3 -I -B verify_study.py` from this directory. The verifier uses only the Python standard library.

It re-derives every NUM.json reference from the seeded inputs and checks the recurrence against an independent dense solve. It verifies the adjoint and all three VJP gradients in exact rational arithmetic.

It recomputes every E1 and E2 metric from the CSV files, checks the power ledger totals, and confirms every preregistered verdict. It runs 142 adversarial mutations (all killed).

Three isolated modes must produce byte-identical output:

```sh
python3 -I -B verify_study.py
python3 -I -O -B verify_study.py
python3 -I -B -W error verify_study.py
```

Check file integrity with `sha256sum -c SHA256SUMS`.

## Scope

All measurements ran on a single RTX 3080 Laptop GPU with PyTorch 2.15.0+cu132 and Triton 3.9.0, TF32 disabled, FP32 throughout. Training used fused AdamW at 0.002 with weight decay 0.01 and global clip 1.0.

Each cell is a single training run on a shared host. Timing varied, particularly at lengths 128 and 256. The speed and energy comparisons use a freshly paired PyTorch baseline.

The 24-step outer equilibrium loop and layout copies are included in all reported times. The single-launch claim applies to each triangular solve individually, not to the full model step.
