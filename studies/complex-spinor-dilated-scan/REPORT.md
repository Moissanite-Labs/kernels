# Complex spinor dilated scan: study report

The complex spinor arm won WikiText-2 test NLL on all 15 seed and length comparisons against Flash SDPA attention. Attention trained faster in 13 of 15 comparisons and decoded faster in 4 of 6. No challenger achieved a sustained speed or energy crossover by T = 1024, so the preregistered dominance claim failed. The complex kernel passed all four numerical and compiler gates after an FP32 compensation fix.

At T = 512 on the mod-32 oscillator task, the real and complex models completed 765/768 and 764/768 greedy sequences exactly. Attention completed 0/768. Every real or complex rollout correct through T = 64 stayed correct through T = 512, but the preregistered claim of an exact, uniquely complex solution failed.

Preregistration SHA-256: `80ccbf26c60c2e0b433269c211fe47194e90e69896a0132d07c5f62208498804` (see `PREREGISTRATION.json`). The original sealed preregistration hash was `14c686c898735a6bb237c601509031aae78b0710a1fa8edd18e2ecec23a51a85`; the current file is a scrubbed portable version with host-path and external-reference keys removed, preserving all design parameters, seeds, architectures, and kill gates.

All 72 training runs are retained. No training cell was repeated or selected by score.

| Arm | Mixer | Parameters, Wiki / joint |
|:---|:---|---:|
| A, CausalAttn-SDPA | Four full causal Flash SDPA layers with RoPE | 595,968 / 604,192 |
| R, RealDilated-1Step | Four independent real recurrence banks | 595,968 / 604,192 |
| C, ComplexSpinor-1Step | Four rotary recurrence banks | 595,968 / 604,192 |
| H, Hybrid-Spinor+LocalAttn | Three rotary banks then one full causal SDPA layer | 595,968 / 604,192 |

## Registered decisions

Unrounded decisions and paired margins are in `VERDICTS.json`; positive margins mean improvements.

| Gate | Rule | Result | Decision |
|:---|---:|---:|---:|
| A.forward | Relative error < 1e-5 | 3.5252033e-07 | PASS |
| A.vjp | Each relative error < 1e-4 | 4.36128518e-07 | PASS |
| A.ring | Absolute error < 1e-5 | 3.33786011e-06 | PASS |
| A.resources | One warp per direction, no spills or shared bytes | 297 clean variants | PASS |
| B.match | Matched fit, inputs, telemetry, cleanup | 60 Wiki + 12 joint fits | PASS |
| B.osc_exact | 256/256 for every seed and length | A, R, C, H all miss | FAIL for all |
| B.osc_unique | C exact, R and A miss at 512 on each seed | C missed, R exact on one seed | FAIL |
| C.audit | Three matching modes, at least 150 kills, zero survivors | all killed | PASS |

B.race requires strict wins against A on every seed at every measured length for each metric. Dominance requires all five metrics plus the A and B.match gates. The table gives wins and the gate verdict; a dash means no qualifying length. T-star is the earliest measured length from which every paired observation wins through the end of the grid.

| Metric | R vs A | C vs A | H vs A |
|:---|---:|---:|---:|
| Wiki test NLL | 15/15 PASS, T-star 64 | 15/15 PASS, T-star 64 | 15/15 PASS, T-star 64 |
| Train ms/step | 5/15 FAIL | 2/15 FAIL | 2/15 FAIL |
| Train tok/J | 6/15 FAIL | 3/15 FAIL | 2/15 FAIL |
| Decode ms/byte | 1/6 FAIL | 2/6 FAIL | 2/6 FAIL |
| Decode tok/J | 1/6 FAIL | 2/6 FAIL | 3/6 FAIL |
| Overall dominance | FAIL | FAIL | FAIL |

## A. Scan and incremental equivalence

Files: `triton_complex_dilated_scan.py` (kernel), `numerical.py` (dense oracle), `NUM.json` (numerical records), `scan_arrays.npz` (raw tensors), `CPU_REPLAY.json` (sequential replay).

The measured primitive solves `z[t] = w[t] z[t-d] + v[t]` for normalized FP32 inputs. Zero initial history grounds every residue chain. A single warp handles one pair and residue, scanning affine maps in time order, and a tile carries its last complex value in registers. One forward and one VJP launch apply per bank, so a four-bank training step uses four scan launches in each direction.

On 30 homogeneous cases (five lengths by six delays), dense CPU complex128 triangular solves with autograd and a separate sequential CPU implementation give these worst relative errors per real component:

| Reference | z real | z imag | dv real | dv imag | dw real | dw imag |
|:---|---:|---:|---:|---:|---:|---:|
| Dense + autograd | 3.525203284e-07 | 3.425263171e-07 | 3.709095623e-07 | 4.004096254e-07 | 3.23358604e-07 | 4.361285176e-07 |
| CPU recurrence | 3.525203296e-07 | 3.425263179e-07 | 3.709095605e-07 | 4.004096242e-07 | 3.23358604e-07 | 4.361285176e-07 |

The maximum full-rollout absolute deviation from the scan was 3.337860107421875e-06 for the device ring and 1.3777800997871736e-06 for the CPU ring. A further 35 mixed-bank and real-channel fixtures passed sequential replay.

The first attempt used a single FP32 word per coefficient component. It failed ring parity at (512,1), (512,2) and (1024,1), peaking at 2.0503997802734375e-05, and nine real step variants used 512 shared bytes. The corrected implementation carries product residuals in extra FP32 registers using TwoSum and explicit fused multiply-adds. All fixtures were rerun unchanged before training.

| Kernel | Variants | Registers/thread | Max spills | Max shared bytes |
|:---|---:|---:|---:|---:|
| forward | 129 | 10 to 59 | 0 | 0 |
| vjp | 105 | 16 to 70 | 0 | 0 |
| step | 63 | 16 to 20 | 0 | 0 |

Counts use unique compiler hashes across the corrected numerical, Wiki and joint workers: 297 compiled variants in total, with zero spills and zero shared bytes.

## B. WikiText-2 byte language modeling

Files: `E_WIKI.csv`, `experiment.py`.

Four pre-norm blocks use width 128, four 32-wide query heads in attention, an untied byte head and 256-wide SiLU MLPs. R sets each coefficient to `.999 sigmoid(1+K)`. C uses this radius on even entries and angle `pi tanh(K)` on adjacent odd entries. Equal channel halves use dilation banks (1,2), (4,8), (16,32), (1,1) by layer; H uses only the first three. R and C have no attention layers.

Each Wiki fit used 128 updates of 2,048 bytes (262,144 predictions) with fresh models at each T. The official WikiText-2 raw train, validation and test splits were newline-joined after removing blank rows, then UTF-8 encoded.

Evaluation used 32 validation and 64 test windows per cell with no checkpoint selection. Seeds were 21017, 21043 and 21089; initial parameters, embedding hashes and resident batches matched across arms.

All fits used fused AdamW (learning rate .002, decay .01, global clipping 1), no dropout, FP32 parameters and losses, BF16 linear autocast, and BF16 SDPA for attention only, with TF32 off. Lower is better for the NLL and ms columns; higher is better for tok/J.

| T | Arm | Val nats/byte | Test nats/byte | ms/step | Train tok/J |
|:---|---|---:|---:|---:|---:|
| 64 | A | 2.122127 | 2.145579 | 8.6434 | 8,474.18 |
| 64 | R | 2.054903 | 2.075228 | 7.4399 | 8,070.96 |
| 64 | C | 2.020098 | 2.043598 | 10.8702 | 5,837.58 |
| 64 | H | 2.042797 | 2.062141 | 10.1360 | 6,397.67 |
| 128 | A | 2.214004 | 2.184195 | 4.8132 | 7,990.53 |
| 128 | R | 2.095325 | 2.076693 | 5.0651 | 8,730.34 |
| 128 | C | 2.074676 | 2.046787 | 5.8330 | 7,879.62 |
| 128 | H | 2.083545 | 2.065278 | 5.5217 | 7,320.84 |
| 256 | A | 2.240597 | 2.222467 | 5.9421 | 8,510.21 |
| 256 | R | 2.117781 | 2.089504 | 6.9862 | 7,181.43 |
| 256 | C | 2.089588 | 2.060580 | 5.8493 | 8,156.26 |
| 256 | H | 2.102266 | 2.076534 | 7.9786 | 6,577.36 |
| 512 | A | 2.270252 | 2.261239 | 6.8057 | 9,818.41 |
| 512 | R | 2.087293 | 2.087362 | 6.8177 | 9,435.29 |
| 512 | C | 2.059781 | 2.060582 | 10.0297 | 6,103.94 |
| 512 | H | 2.083708 | 2.081025 | 11.0363 | 6,696.04 |
| 1024 | A | 2.333216 | 2.366639 | 7.8082 | 7,593.99 |
| 1024 | R | 2.102375 | 2.141403 | 9.5971 | 7,581.30 |
| 1024 | C | 2.075071 | 2.114000 | 8.1190 | 7,638.37 |
| 1024 | H | 2.097087 | 2.138322 | 6.5801 | 9,080.73 |

C had the lowest test NLL in every paired cell. Its mean differences from A in increasing T order were -0.101981, -0.137408, -0.161888, -0.200657 and -0.252638 nats/byte.

A won mean training latency at 128 and 512 and pooled training tok/J at 64, 256 and 512. R led latency at 64 and efficiency at 128. C led mean latency at 256.

H led both training aggregates at 1024, at 6.58 vs 7.81 ms/step and 9,081 vs 7,594 tok/J against A. Each training run contains a single timing window, so these timings cannot isolate one cause of the gaps.

### Incremental greedy decode

File: `DECODE.csv`. Batch one, first test row, first T-1 input bytes primed outside timing. Each measured block follows greedy output for 32 predictions at context lengths T through T+31. A warm block precedes 7 to 22 measured blocks totaling at least 0.65 active seconds.

| T | Arm | ms/byte | Decode tok/J | Cache bytes |
|:---|---|---:|---:|---:|
| 512 | A | 1.349328 | 21.6848 | 1,112,064 |
| 512 | R | 1.442894 | 20.6311 | 22,016 |
| 512 | C | 2.256123 | 14.3394 | 22,016 |
| 512 | H | 1.993081 | 18.8731 | 299,520 |
| 1024 | A | 1.661930 | 16.9168 | 2,160,640 |
| 1024 | R | 1.972806 | 17.2315 | 22,016 |
| 1024 | C | 1.546953 | 17.3619 | 22,016 |
| 1024 | H | 1.321888 | 17.1276 | 561,664 |

At T = 512, A won both aggregate decode metrics and beat C on both for every seed. At T = 1024, H had the lowest mean latency and C the highest pooled tok/J. C beat A on both measures at T = 1024 (1.547 vs 1.662 ms/byte, 17.36 vs 16.92 tok/J) for seeds 21017 and 21089 but lost both on 21043. This aggregate reversal fails the preregistered crossover criterion.

The pure rings allocate 128 x (2+8+32+1) FP32 elements, 22,016 bytes at either context, against 2,160,640 bytes for A at T = 1024, which is 98.1x smaller. Storage and step work per recurrent layer are independent of prefix length. The first incremental argmax matched the full batch calculation in all 24 trials.

### Joint Wiki and mod-32 extrapolation

Files: `E_OSC.csv`. Each of 12 fits trained for 512 updates at length 64, and each update summed mean cross-entropies for 16 Wiki rows and 16 oscillator rows. Initial phase was uniform on 0 to 31 and speed uniform on odd 1 to 15. Evaluation enumerated all 256 phase and speed pairs, testing sequences up to 8x the training length.

| T | Arm | Wiki test | Oscillator NLL | Teacher errors | Greedy exact / 768 |
|:---|---|---:|---:|---:|---:|
| 64 | A | 1.977634 | 0.043528 | 5 | 763 |
| 64 | R | 1.901339 | 0.040418 | 2 | 765 |
| 64 | C | 1.934698 | 0.041751 | 4 | 764 |
| 64 | H | 1.934696 | 0.039299 | 9 | 760 |
| 128 | A | 2.094872 | 0.051858 | 883 | 211 |
| 128 | R | 1.887017 | 0.020777 | 2 | 765 |
| 128 | C | 1.923175 | 0.021699 | 4 | 764 |
| 128 | H | 1.933519 | 0.020201 | 9 | 760 |
| 256 | A | 2.368168 | 0.530065 | 30,819 | 0 |
| 256 | R | 1.887263 | 0.011293 | 2 | 765 |
| 256 | C | 1.925849 | 0.011784 | 4 | 764 |
| 256 | H | 1.964076 | 0.011432 | 62 | 729 |
| 512 | A | 2.627188 | 1.231651 | 135,803 | 0 |
| 512 | R | 1.869298 | 0.007717 | 2 | 765 |
| 512 | C | 1.907002 | 0.006924 | 4 | 764 |
| 512 | H | 1.980464 | 0.007102 | 152 | 697 |

R had the lowest joint Wiki NLL at every length. At T = 512, C had the lowest oscillator NLL while R completed one more sequence exactly: 765/768 for R, 764/768 for C, 0/768 for A with Flash SDPA and RoPE. Neither recurrent arm was exact across all seeds, so the exactness and uniqueness gates failed. A fell from 763 exact at T = 64 to 211 at 128 and zero at 256 and 512. H retained 697 exact at 512.

All seven failed R and C rollouts first diverged at symbol index 2 or 3. Every R and C rollout correct through 64 remained correct through 512. Two consecutive inputs determine the speed, so high scores alone cannot establish that a model stores long-lived phase internally.

## Board energy and timing

Power samples are board milliwatts, monotonic nanoseconds and device memory bytes. For consecutive points, energy in joules is the sum of delta-ns times (mW1 + mW2) / 2e12. Synchronized endpoints enclose each interval. There is no idle subtraction or CPU energy estimate.

| Worker | Polls | Seconds | Avg W | J | Wh | Final bytes | Post MiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| NUM initial | 3639 | 20.697592473 | 20.02483138759213 | 414.465799400921 | 0.11512938872247806 | 0 | 2 |
| NUM corrected | 8076 | 45.392676129 | 20.757520623990505 | 942.239410925839 | 0.26173316970162197 | 0 | 2 |
| WIKI | 19149 | 109.13974593900001 | 35.31666467178202 | 3854.451809691147 | 1.0706810582475408 | 0 | 2 |
| JOINT | 13469 | 73.06111480300001 | 38.848344095202194 | 2838.303327846015 | 0.7884175910683374 | 0 | 2 |

The nominal 5 ms polling interval is much shorter than the board's power refresh interval. The Wiki trace changed reported power 218 times in 109.14 seconds, and individual Wiki training windows contained 2 to 5 distinct power values.

Small efficiency differences are uncertain, especially at 1024. All reported energy figures are integrals of the actual returned samples; printed digits preserve the calculation and do not imply comparable physical accuracy.

## C. Independent audit

Files: `verify_audit.py`, `mutations.py`, `SHA256SUMS`.

The offline verifier imports no training or reduction code and reads only files in this directory. It regenerates the numerical reference from seeded inputs using independent 2x2 real matrix and FIFO ring-buffer implementations.

It checks all 65 numerical cases against `scan_arrays.npz`, `NUM.json`, and `CPU_REPLAY.json`, recomputes all paired margins and unrounded decisions from the three CSV tables against `VERDICTS.json`, and verifies SHA256SUMS coverage.

Both programs were run under `-I -B`, `-I -O -B` and `-I -B -W error`, and each returned identical bytes across modes.

All negative controls were rejected with zero survivors across seven families: imaginary sign changes, omitted conjugations, extra-slot rings, CSV perturbations, verdict flips, registration edits, and kernel source edits. Mutants ran in memory on CPU.

To repeat the CPU audit, run `python3 -I -B verify_audit.py` and `python3 -I -B mutations.py` from this directory. numpy is required; no GPU, network, or host paths are used.
