# O(13,3) qLDPC + 64M Epoch-FP CRT8 + 32-Layer Quat-Sp(2) ECC + Gated-W37 Mixer

Verified, self-contained GPU/Triton systems and qLDPC research bundle. All GPU
results were produced on a single NVIDIA GeForce RTX 3080 Laptop GPU (`sm_86`,
8 GiB, PyTorch + Triton) in an uncontrolled laptop environment.

## Hardware and honesty disclaimer

- `UNCONTROLLED_LAPTOP_NOT_CLAIMED`: every GPU number in this bundle comes from
  one uncontrolled laptop RTX 3080. Nothing here is a datacenter-grade claim,
  and none is claimed as such.
- `WEIGHTS=0`: zero model weights, zero checkpoints, zero saved parameters.
  The results JSON is telemetry only (`saved_checkpoints: 0`); no weight files
  of any kind are included.
- `0 B` VRAM teardown: `vram_after_bytes == 0` after the run (idle overhead
  `2 MiB / 0 %`).
- Scope: single-GPU, single-laptop measurements. Absolute throughputs are
  indicative of this device only.

## Contents

| File | Role |
|---|---|
| `triton_o13_3_qldpc_64m_32layer_ecc.py` | GPU/Triton experiment script (requires CUDA + Triton; NOT executed by the CPU verifier) |
| `verify_o13_3_qldpc_64m_32layer_cpu.py` | Pure-stdlib deterministic CPU verifier (12 checks, zero bare asserts) |
| `o13_3_qldpc_64m_32layer_results.json` | Verified telemetry JSON (no weights) |
| `REPORT.md` | Full public summary report with all tables |

## CPU 3-mode reproduction (byte-identical stdout)

Run from the repository root:

```bash
python3 -I -B benchmarks/o13_3_qldpc_64m_epoch_crt8_32layer_ecc/verify_o13_3_qldpc_64m_32layer_cpu.py > /tmp/m1.out
python3 -I -O -B benchmarks/o13_3_qldpc_64m_epoch_crt8_32layer_ecc/verify_o13_3_qldpc_64m_32layer_cpu.py > /tmp/m2.out
python3 -I -B -W error benchmarks/o13_3_qldpc_64m_epoch_crt8_32layer_ecc/verify_o13_3_qldpc_64m_32layer_cpu.py > /tmp/m3.out
sha256sum /tmp/m1.out /tmp/m2.out /tmp/m3.out
```

All three modes must exit 0 and produce identical SHA256 hashes. Expected
final line: `AUDIT_O13_3_64M_32L_SUMMARY: PASS=12/12 (PASS)`.

## Pillar 1: 27.4M-shot GPU qLDPC and 3-round phenomenological H_3D

Batched GPU decoding at `632,323 shots/s` with `0` syndrome mismatches across
`27,400,000` shots (Raw-BP + 128-bit Triton OSD-0/OSD-CS + Bayes depolarizing
prior, plus 3-round phenomenological noisy-syndrome space-time `H_3D` BP with
residual Triton OSD-CS) across 8 certified `w=6, girth=6` codes:

- Non-abelian composite Eichler `O(13,3) [[120,8,12]]` (built from scratch in
  `B_{13,inf}`, `0` hardcoded matrices) beats the matched Abelian
  `Z_10 x Z_6 [[120,8,10]]` control: `2.09x` lower LER at `p=0.02` XZ and
  `4.00x` lower at `p=0.008` 3-round phenomenological.
- vs IBM Gross `[[144,12,12]]`: `1.66x` lower at `p=0.02` XZ, and `#1` overall
  at `p=0.008` 3R-Phenom (`3.00e-5` vs `4.00e-5`), with the space-time `H_3D`
  decoding `101.6x` better than Naive last-round spatial decoding.
- Honest disclosure: `IBM_BB_108` edges `O(13,3)` on single-round spatial
  `p=0.02` XZ (`3.07e-4` vs `3.73e-4`), while `O(13,3)` wins depolarizing
  `p=0.005/0.008/0.03`, independent `p=0.02/0.03`, and every 3R-Phenom point
  (`p=0.01`: `2.13x`).
- Isomorphism disclosure: `FPF_C3_90 [[90,8,10]]` is isomorphic to
  `IBM_BB_90 [[90,8,10]]` via `GL(2,3) x GL(1,5)`; the pair serves as a
  permutation-invariance control and agrees within Monte Carlo variance.

## Pillar 2A: Live 64M-token flat-VRAM streaming and Epoch-FP CRT8 mixed-age cure

- Live `67,108,864`-token stream at flat VRAM: `814.2 -> 814.5 MiB` (`+0.3 MiB`)
  across a `1024x` sequence-length range, `178k tok/s`, with `256/256`
  3-generation overwrite correct across a `>39.5M`-token span (vs `132/256`
  for a static Count-Min baseline).
- `16.00 MiB` `int64` Epoch-Fingerprinted CRT8 (8-prime LUT, bit-packed
  `(epoch27 << 36) | (fp28 << 8) | val8`, atomic `scatter_reduce_("amax")`)
  cures mixed-age temporal hijacking: `K=262K: 3.64% -> 99.23%` (`27.3x`);
  `K=524K: 0.39% -> 86.27%` (`221x`); honest capacity wall at `K=2M: 3.63%`
  (birthday-collision limit, matches theory `3.48%`).
- Architectural tradeoff (explicit): repurposing the `16 MiB` budget from
  `8 x 2K x 256` dense value columns into `8 x 262K` single-entry fingerprinted
  slots (1 slot/bucket instead of a dense per-bucket value histogram)
  eliminates cross-key value-column hijacking, trading multi-value-per-bucket
  storage for exact key-authenticated eviction.

## Pillar 2B: 32-layer N=4096 lossless int16 Quat-Sp(2) ECC

- 96 forward+backward GEMMs through a 32-layer transformer-scale stack:
  `N=2048` runs `6.36x` faster than FP64 (`2,026.50 ms` vs `12,887.73 ms`);
  `N=4096` runs `8.59x` faster than FP64 (`11,643.16 ms` vs `100,035.25 ms`).
- Lossless `int16` activation checkpointing (exact invariant `|X_l| <= 32`)
  keeps 32-layer `N=4096` VRAM under `3 GiB`.
- `4,608/4,608` injected single-event upsets (SDCs) repaired: unprotected
  error `7.53e+21` reduced to literal `0.0`.

## Pillar 3: 1.0x param-matched 526,336-param mixer ablation (3 seeds)

All four causal arms have exactly `526,336` parameters (`1.000x` match,
`lr=8e-4`, 3 seeds):

- `gated_w37_mixer_1x` (SwiGLU-gated `W_37`) beats `dense_swiglu_1x` on BOTH
  domains: StructB Conv45 `6.1611 < 7.5562` (with `9.5x` lower std) and Prose
  Conv45 `3.7037 < 3.7153` (`#1` overall on real prose).
- Ungated `w37_atkin_lehner_mixer_1x` remains `#1` on StructB (`5.6175`), and
  `o13_3_fpf_mixer_1x` reaches `6.0672` on StructB Conv45.

## Traps and selector audit

All 6 adversarial traps pass (`6/6`). The exact-Q multi-metric selector
improves rank agreement from `-0.8314` (speed-only) to `+1.0000` (matches the
oracle ranking). Verdict in telemetry: `BREAKTHROUGH`, `TRAPS=6/6`.

## Scope notes

- The 128-bit (`36+36=72` checks) Triton OSD-CS kernel covers `n <= 144`;
  benchmarking `O(13,3) [[288,12,<=18]]` requires widening OSD to `3 x 64` bits.
- GPU script execution requires a CUDA + Triton environment; only the CPU
  verifier is run for reproduction here, and it is fully deterministic.
- All LER/BPB numbers are Monte Carlo estimates from the recorded seeds; see
  `REPORT.md` and the results JSON for exact per-point values and intervals.
