# SmolLM2-135M Hadamard-Rotated E8-LDLQ — Evaluation Report

**The lowest rotated E8 PPL is 179.5660** on `e15zero_r128G`, at 1.921875000 linear bits per weight, 25,505,280 linear bytes and 138,892,032 total bytes. This is 3.78× lower than the original unrotated E15-weight baseline and 50.40× lower than local Q2_K. It remains **4.74× FP32**. The best E12 is `e12zero_r128G` at 1,335.0694. The lowest rotated native A8 PPL is 181.1198 on `e15zero_r128G`. These are observed minima on a shared 32-context test set. They do not establish general deployment quality or a transferable optimum.

The winning model uses a signed right H128 rotation with H64 tails, no overrides, one right-to-left pass of 8-column LDLQ with absolute ridge 10⁻⁴, and two FP16 scales per output row optimized together on calibration inputs. Its OOD MSE is 0.18247115. The [full table](results/all.csv) includes 106 models, each with 210 projections.

Against E15-weight it wins 32/32 windows. The paired PPL ratio is 0.264 with a descriptive 95% interval of 0.215–0.314. On right H128 E15, nearest codes with two calibration scales give 3,034.77 PPL. Adding feedback gives 179.57. Keeping feedback but reverting to one fixed scale gives 270.49. These changes have the same byte count.

**Waiting for the slowest worker hurt the original decoder.** In the unrotated E15-cost baseline replay, 850 of 12,600 parallel regions exceeded 100 μs and consumed 84.55% of measured region wall time. Reusing one team still left 210 waits per token. The new persistent workers share 120 activation conversions and let the leader repeat unfinished tiles. Under load, the median of seven paired static/adaptive 8T linear time ratios for H64 E15 D was 11.50×. The original historical timings lack per-worker traces. [Profiling evidence and limits](PROFILE.md).

**Timing depends on the payload and host load.** Under concurrent study workloads, right H64 E15 D has PPL 603.62 and native A8 PPL 649.84. Its 1T → 8T linear rate went from 57.90 to 222.76 tok/s and its full rate from 21.72 to 70.20. The 8T IQR widths were 98.31 and 23.13 tok/s. Full 8T INT2 WS and Q2_K were 62.68 and 64.46 tok/s in that run. Shared-host variance limits the ranking. E12 D peaked end to end at 4T. With study jobs paused, E15 L peaked end to end at 4T. The best score and the throughput measurements must be read separately.

In a separate [two-scale H64 run](GROUPED_ENGINE.md) on the `e15zero_r64G` stream, PPL was 213.57 with FP32 activations and 219.91 with A8. Linear 1T → 8T was 36.84 → 154.55 tok/s. Full 1T → 8T was 19.98 → 67.94 tok/s. The 8T full IQR width was 4.44 tok/s. Use that run's interleaved controls for comparisons. Two-sided rotations have no batch-one timings.

The [two-scale H128 run](WIDE_ENGINE.md) timed `e15zero_r128G` in another interleaved trial series. The 1T → 8T medians were **41.62 → 127.32 linear** and **24.00 → 59.47 full tok/s**. At 8T the full-model IQR width was 22.06 tok/s. The same run measured 92.80 full tok/s for INT2 WS and 72.65 for Q2_K.

[All 1T / 2T / 4T / 8T measurements, IQRs and parity](ENGINE.md) · [Baseline OpenMP replay and attribution](PROFILE.md) · [Experimental design](README.md) · [All rows with hashes and unrounded values](results/all.csv)

![Fixed codes, different scales and thread counts](results/comparison.svg)

## Controlled changes

| Comparison | Before PPL | After PPL | Before / after | After wins out of 32 |
|---|---:|---:|---:|---:|
| Rotation only, fixed scale rule · `e15zero_i64D` → `e15zero_r64D` | 1,335,691.589 | 603.623 | 2212.8 | 32 |
| Add output rotation · `e15zero_r64D` → `e15zero_d64D` | 603.623 | 428.978 | 1.4071 | 26 |
| Wider input tiles · `e15zero_r64D` → `e15zero_r128D` | 603.623 | 270.491 | 2.2316 | 32 |
| Feedback only · `e15zero_r64N` → `e15zero_r64D` | 315,718.334 | 603.623 | 523.04 | 32 |
| Feedback only · `e15zero_d128N` → `e15zero_d128D` | 195,087.119 | 348.412 | 559.93 | 32 |
| Frobenius scale · `e15zero_r64D` → `e15zero_r64L` | 603.623 | 21,742.919 | 0.027762 | 0 |
| Two Gram scales · `e15zero_r64D` → `e15zero_r64G` | 603.623 | 213.571 | 2.8263 | 32 |
| Two Gram scales · `e15zero_d128D` → `e15zero_d128G` | 348.412 | 264.943 | 1.315 | 32 |
| Two Gram scales · `e15zero_r128D` → `e15zero_r128G` | 270.491 | 179.566 | 1.5064 | 32 |
| Feedback at two scales · `e15zero_r128P` → `e15zero_r128G` | 3,034.772 | 179.566 | 16.901 | 32 |
| Zero ridge · `e15zero_d64D` → `e15zero_d64Z` | 428.978 | 511.976 | 0.83789 | 9 |
| Matched scalar to E12 · `mix12_r64D` → `e12zero_r64D` | 30,591.512 | 721,940.305 | 0.042374 | 0 |
| Matched scalar to E15 · `mix15_r64D` → `e15zero_r64D` | 358.386 | 603.623 | 0.59373 | 0 |
| Matched scalar to E15 · `mix15_d64D` → `e15zero_d64D` | 347.712 | 428.978 | 0.81056 | 5 |
| Matched scalar to E15 · `mix15_r128D` → `e15zero_r128D` | 283.733 | 270.491 | 1.049 | 20 |
| Matched scalar to E15 · `mix15_d128D` → `e15zero_d128D` | 347.180 | 348.412 | 0.99646 | 17 |
| Two-scale scalar to E12 · `mix12_r64G` → `e12zero_r64G` | 10,445.631 | 2,053.634 | 5.0864 | 22 |
| Two-scale scalar to E12 · `mix12_r128G` → `e12zero_r128G` | 76,640.839 | 1,335.069 | 57.406 | 26 |
| Two-scale scalar to E15 · `mix15_r64G` → `e15zero_r64G` | 307.158 | 213.571 | 1.4382 | 29 |
| Two-scale scalar to E15 · `mix15_r128G` → `e15zero_r128G` | 390.256 | 179.566 | 2.1733 | 32 |

**The E8 advantage is conditional.** With right H64 and fixed scales, Mix15 scores 358.39 and E15 scores 603.62. With two fitted scales on the same H64 codes the ranking reverses, at 307.16 and 213.57 respectively. At H128 with two fitted scales the corresponding PPLs are 390.26 and 179.57. Strong scalar feedback changes the comparison with the prior unrotated weak scalar reference.

Each comparison uses identical byte counts and all 210 projections. Rotating the output changes row RMS values. Scalar and lattice fits share the feedback rule and scale objective, with format-specific initial multipliers. These comparisons apply only to the tested codecs. [Paired NLL ratios](results/paired.json) use 20,000 resamples of the 32 contexts. The intervals do not correct for selection or multiple comparisons.

## R1 · Absolute ridge and centering

For E15-weight the lowest FP32-activation PPL is **391.29257** at 10⁻⁵, against 679.41411 at 0.15. For cost it is **2,319.89504** at 0.01. The uncentered local OOD MSE minimum occurs at **0.01 for all four arms**. F-MSE decreases monotonically in each arm. Centering worsens PPL in all 12 pairs without a compensating inference bias. The [ridge identity](RIDGE.md) separates fitted loss, off-block coupling, the ridge penalty, Hessian shift and mean restoration. Across 5,040 matrix observations the maximum absolute SSE residual was 2.55e-11. Across 20 adjacent-ridge comparisons the maximum residual was 3.25e-16 in MSE units.

The reference and reused unrotated baseline anchors follow. The FP32 stream has no A8 variant. The exact reference is 37.896822158. All Δ values use that reference.

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 424673280 | 538060032 | 32.000000000 | 37.89682 | +0.00000 | 0.000000000 | 0.00000000 | — |
| `int2ws` | 27164160 | 140550912 | 2.046875000 | 328,481,627.23804 | +328,481,589.34121 | 0.004895019 | 29.07554901 | 331,934,169.13408 |
| `q2k` | 43545600 | 156932352 | 3.281250000 | 9,050.77761 | +9,012.88079 | 0.002897264 | 1.79861645 | 9,397.33433 |
| `e12c` | 20545440 | 133932192 | 1.548140914 | 12,854.11628 | +12,816.21946 | 0.006743597 | 0.46301856 | 22,125.27426 |
| `e15c` | 25525920 | 138912672 | 1.923430266 | 3,972.72767 | +3,934.83085 | 0.004189353 | 0.36024851 | 4,621.58755 |
| `e15w` | 26234880 | 139621632 | 1.976851852 | 679.41411 | +641.51729 | 0.004070909 | 0.30790223 | 701.52940 |

In the sweep, `c` uses the cost budget and `w` uses the larger weight budget. Suffixes 1e5, 1e4 and 1e3 mean 10⁻⁵, 10⁻⁴ and 10⁻³. The remaining suffixes are hundredths. Unsuffixed WS fits use 0.15. Both uncentered 0.15 rows appear in the anchor table above. [Full local diagnostics](results/ridge.json) include both centered and uncentered losses.

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e15c_1e5` | 25525920 | 138912672 | 1.923430266 | 2,554.26566 | +2,516.36884 | 0.004777741 | 0.35745099 | 3,001.12924 |
| `e15w_1e5` | 26234880 | 139621632 | 1.976851852 | 391.29257 | +353.39574 | 0.004645135 | 0.30652119 | 401.08946 |
| `e15c_1e4` | 25525920 | 138912672 | 1.923430266 | 3,001.91249 | +2,964.01567 | 0.004756021 | 0.35742446 | 3,598.19488 |
| `e15w_1e4` | 26234880 | 139621632 | 1.976851852 | 402.83863 | +364.94181 | 0.004623826 | 0.30648439 | 410.04292 |
| `e15c_1e3` | 25525920 | 138912672 | 1.923430266 | 2,599.08036 | +2,561.18354 | 0.004686760 | 0.35729070 | 3,195.63702 |
| `e15w_1e3` | 26234880 | 139621632 | 1.976851852 | 410.79503 | +372.89821 | 0.004556315 | 0.30630106 | 418.89804 |
| `e15c_01` | 25525920 | 138912672 | 1.923430266 | 2,319.89504 | +2,281.99822 | 0.004472039 | 0.35664297 | 2,640.50848 |
| `e15w_01` | 26234880 | 139621632 | 1.976851852 | 405.52502 | +367.62820 | 0.004346692 | 0.30579784 | 425.80396 |
| `e15c_05` | 25525920 | 138912672 | 1.923430266 | 3,088.36288 | +3,050.46606 | 0.004278685 | 0.35726670 | 3,424.33744 |
| `e15w_05` | 26234880 | 139621632 | 1.976851852 | 528.61191 | +490.71508 | 0.004157984 | 0.30615052 | 617.56410 |
| `e15c_cent1e5` | 25525920 | 138912672 | 1.923430266 | 6,636.75420 | +6,598.85738 | 0.004586707 | 0.39100049 | 6,772.51322 |
| `e15w_cent1e5` | 26234880 | 139621632 | 1.976851852 | 756.90018 | +719.00336 | 0.004458231 | 0.32454382 | 801.67188 |
| `e15c_cent1e4` | 25525920 | 138912672 | 1.923430266 | 6,430.57962 | +6,392.68280 | 0.004566272 | 0.39098627 | 7,142.65435 |
| `e15w_cent1e4` | 26234880 | 139621632 | 1.976851852 | 751.97830 | +714.08148 | 0.004438089 | 0.32454940 | 801.74327 |
| `e15c_cent1e3` | 25525920 | 138912672 | 1.923430266 | 5,648.02922 | +5,610.13239 | 0.004510730 | 0.39086252 | 6,235.37679 |
| `e15w_cent1e3` | 26234880 | 139621632 | 1.976851852 | 738.99610 | +701.09928 | 0.004384190 | 0.32448610 | 779.59563 |
| `e15c_cent01` | 25525920 | 138912672 | 1.923430266 | 10,872.54621 | +10,834.64939 | 0.004354044 | 0.39035157 | 12,000.47417 |
| `e15w_cent01` | 26234880 | 139621632 | 1.976851852 | 876.36939 | +838.47257 | 0.004231946 | 0.32438391 | 898.96712 |
| `e15c_cent05` | 25525920 | 138912672 | 1.923430266 | 11,092.71478 | +11,054.81796 | 0.004218964 | 0.39145286 | 12,648.98054 |
| `e15w_cent05` | 26234880 | 139621632 | 1.976851852 | 966.40012 | +928.50329 | 0.004100472 | 0.32628306 | 1,053.47658 |
| `e15c_cent15` | 25525920 | 138912672 | 1.923430266 | 16,620.82130 | +16,582.92447 | 0.004156530 | 0.39519015 | 18,044.33203 |
| `e15w_cent15` | 26234880 | 139621632 | 1.976851852 | 2,311.32641 | +2,273.42958 | 0.004039620 | 0.33011384 | 2,437.76992 |

## R2 · Orthogonal transforms, block feedback and scales

The prior unrotated zero-escape WS controls gave E12 11,675.18 and E15 2,785.62 PPL at the same bytes as the new E12 and E15 streams. Both beat their cost-cap fits, while the bigger E15-weight budget still beat both. The new fixed-scale, no-rotation controls isolate the RHT change within the same quantizer.

All new E8 streams use zero overrides. A leading i means identity, r means right rotation and d means two-sided rotation. The number gives block length with a 64-point tail when necessary. N and S use nearest codes. D and L add one full-width block LDLQ pass. N and D keep the initial scales. S and L replace each with a row least-squares estimate using FP32 products and FP64 sums. P and G use the same N and D codes with **two FP16 group scales** optimized jointly on the damped calibration Gram before rounding. X and Z repeat L and D at zero ridge. Other feedback and Gram-scale fits use 10⁻⁴.

**Why the scale objective matters.** With identical right H64 E15 codes in layer 11 down, replacing D by L lowered squared weight error from 23,243 to 13,786, yet raised local held-out SSE from 107,929 to 1,983,165. The two-scale G fit recorded 290.8. For ΔE = Enew − Eold the change in output loss is 2⟨ΔE Htest, Eold⟩ + ⟨ΔE Htest, ΔE⟩. The [two outlier-layer decompositions](results/mechanism.json) show how rescaling can disturb feedback cancellation. As in R1, local projection error alone cannot predict PPL.

The group-scale and fixed-scale controls were added after seeing the reversal. The raw pre-quantization [orthogonality tests](results/orthogonal.json) covered 840 matrix/transform pairs and three probes each. The maximum absolute FP32 error was 1.431×10⁻⁶. All score rows count the same 4,064 targets.

### Identity and zero-ridge checks

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e12zero_i64D` | 20528640 | 133915392 | 1.546875000 | 1,854,811.01577 | +1,854,773.11895 | 0.014471715 | 11.90809557 | 2,070,762.67866 |
| `e12zero_i64L` | 20528640 | 133915392 | 1.546875000 | 3,428,039.40877 | +3,428,001.51195 | 0.011482580 | 29.99273484 | 2,389,373.64171 |
| `e12zero_i64S` | 20528640 | 133915392 | 1.546875000 | 1,749,522.67111 | +1,749,484.77429 | 0.007121658 | 13.86029250 | 1,621,097.17128 |
| `e15zero_d64X` | 25505280 | 138892032 | 1.921875000 | 22,699.55557 | +22,661.65875 | 0.008232652 | 8.64541128 | 21,598.53028 |
| `e15zero_d64Z` | 25505280 | 138892032 | 1.921875000 | 511.97551 | +474.07869 | 0.009683242 | 0.25566088 | 531.44548 |
| `e15zero_i64D` | 25505280 | 138892032 | 1.921875000 | 1,335,691.58858 | +1,335,653.69176 | 0.009068949 | 13.97246120 | 1,389,630.21481 |
| `e15zero_i64L` | 25505280 | 138892032 | 1.921875000 | 1,460,547.68186 | +1,460,509.78504 | 0.007674560 | 28.59171976 | 2,348,604.65828 |
| `e15zero_i64S` | 25505280 | 138892032 | 1.921875000 | 759,952.86030 | +759,914.96348 | 0.004445519 | 15.57439820 | 725,684.86121 |
| `e15zero_r64X` | 25505280 | 138892032 | 1.921875000 | 260,158.69914 | +260,120.80232 | 0.008212177 | 22.66745003 | 281,667.07540 |
| `e15zero_r64Z` | 25505280 | 138892032 | 1.921875000 | 874.30413 | +836.40731 | 0.009603733 | 5.57736256 | 943.17481 |

### Right H64

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e12zero_r64D` | 20528640 | 133915392 | 1.546875000 | 721,940.30454 | +721,902.40772 | 0.012853614 | 9.50410692 | 686,669.91297 |
| `e12zero_r64G` | 20528640 | 133915392 | 1.546875000 | 2,053.63395 | +2,015.73713 | 0.012130666 | 0.33955133 | 1,975.12117 |
| `e12zero_r64L` | 20528640 | 133915392 | 1.546875000 | 12,124,571.39821 | +12,124,533.50138 | 0.010766691 | 29.18669401 | 13,795,817.00228 |
| `e12zero_r64N` | 20528640 | 133915392 | 1.546875000 | 2,043,815.66241 | +2,043,777.76558 | 0.007790429 | 13.87834225 | 2,139,395.70405 |
| `e12zero_r64P` | 20528640 | 133915392 | 1.546875000 | 64,584.60755 | +64,546.71073 | 0.008357901 | 0.72867628 | 64,623.38017 |
| `e12zero_r64S` | 20528640 | 133915392 | 1.546875000 | 1,813,357.38794 | +1,813,319.49112 | 0.007139378 | 14.56956415 | 1,771,318.71396 |
| `e15zero_r64D` | 25505280 | 138892032 | 1.921875000 | 603.62343 | +565.72661 | 0.007955831 | 5.73187354 | 649.84500 |
| `e15zero_r64G` | 25505280 | 138892032 | 1.921875000 | 213.57069 | +175.67387 | 0.007606370 | 0.19639048 | 219.90671 |
| `e15zero_r64L` | 25505280 | 138892032 | 1.921875000 | 21,742.91933 | +21,705.02251 | 0.007004900 | 22.89210677 | 26,217.18405 |
| `e15zero_r64N` | 25505280 | 138892032 | 1.921875000 | 315,718.33429 | +315,680.43747 | 0.004656866 | 8.38226302 | 316,194.52294 |
| `e15zero_r64P` | 25505280 | 138892032 | 1.921875000 | 4,696.31205 | +4,658.41522 | 0.005237723 | 0.48725351 | 4,705.16995 |
| `e15zero_r64S` | 25505280 | 138892032 | 1.921875000 | 376,894.57162 | +376,856.67480 | 0.004401867 | 8.53931130 | 371,534.59480 |

### Double H64

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e12zero_d64D` | 20528640 | 133915392 | 1.546875000 | 18,798.05156 | +18,760.15474 | 0.012931743 | 0.48928489 | 17,875.17229 |
| `e12zero_d64G` | 20528640 | 133915392 | 1.546875000 | 4,239.77006 | +4,201.87324 | 0.012296839 | 0.34325132 | 4,140.82368 |
| `e12zero_d64L` | 20528640 | 133915392 | 1.546875000 | 430,067.63493 | +430,029.73811 | 0.010774917 | 12.08567958 | 401,505.73827 |
| `e12zero_d64N` | 20528640 | 133915392 | 1.546875000 | 4,605,612.71755 | +4,605,574.82073 | 0.007764096 | 4.46811114 | 4,779,942.49170 |
| `e12zero_d64P` | 20528640 | 133915392 | 1.546875000 | 1,089,299.68748 | +1,089,261.79065 | 0.008327528 | 0.91484703 | 1,071,143.72052 |
| `e12zero_d64S` | 20528640 | 133915392 | 1.546875000 | 6,807,418.00977 | +6,807,380.11294 | 0.007107498 | 4.71048101 | 6,611,505.42874 |
| `e15zero_d64D` | 25505280 | 138892032 | 1.921875000 | 428.97794 | +391.08111 | 0.008025410 | 0.25106599 | 456.80474 |
| `e15zero_d64G` | 25505280 | 138892032 | 1.921875000 | 280.31873 | +242.42191 | 0.007731173 | 0.20405260 | 282.61081 |
| `e15zero_d64L` | 25505280 | 138892032 | 1.921875000 | 9,350.93276 | +9,313.03594 | 0.007021627 | 7.80915170 | 9,244.72488 |
| `e15zero_d64N` | 25505280 | 138892032 | 1.921875000 | 826,794.38718 | +826,756.49036 | 0.004637952 | 2.59580978 | 828,284.46559 |
| `e15zero_d64P` | 25505280 | 138892032 | 1.921875000 | 13,256.91307 | +13,219.01625 | 0.005198093 | 0.59607914 | 13,381.90142 |
| `e15zero_d64S` | 25505280 | 138892032 | 1.921875000 | 748,293.12151 | +748,255.22468 | 0.004378951 | 2.71282197 | 744,215.37601 |

### Right H128

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e12zero_r128D` | 20528640 | 133915392 | 1.546875000 | 36,335.92102 | +36,298.02420 | 0.012752256 | 5.92635408 | 35,828.97714 |
| `e12zero_r128G` | 20528640 | 133915392 | 1.546875000 | 1,335.06939 | +1,297.17257 | 0.012014643 | 0.30686404 | 1,258.45035 |
| `e12zero_r128L` | 20528640 | 133915392 | 1.546875000 | 4,566,011.28119 | +4,565,973.38437 | 0.010710921 | 26.91478211 | 4,580,571.38394 |
| `e12zero_r128N` | 20528640 | 133915392 | 1.546875000 | 5,192,599.19512 | +5,192,561.29830 | 0.007766974 | 10.03668721 | 5,020,084.82091 |
| `e12zero_r128P` | 20528640 | 133915392 | 1.546875000 | 432,926.77154 | +432,888.87472 | 0.008319408 | 0.72443257 | 404,448.14802 |
| `e12zero_r128S` | 20528640 | 133915392 | 1.546875000 | 5,508,212.21651 | +5,508,174.31968 | 0.007110923 | 10.61689748 | 5,694,533.29787 |
| `e15zero_r128D` | 25505280 | 138892032 | 1.921875000 | 270.49077 | +232.59395 | 0.007868840 | 3.12471716 | 270.38966 |
| `e15zero_r128G` | 25505280 | 138892032 | 1.921875000 | 179.56604 | +141.66921 | 0.007539658 | 0.18247115 | 181.11980 |
| `e15zero_r128L` | 25505280 | 138892032 | 1.921875000 | 1,589.25193 | +1,551.35511 | 0.006947344 | 18.87396804 | 1,545.43247 |
| `e15zero_r128N` | 25505280 | 138892032 | 1.921875000 | 327,376.62361 | +327,338.72679 | 0.004640725 | 5.56870714 | 339,792.09841 |
| `e15zero_r128P` | 25505280 | 138892032 | 1.921875000 | 3,034.77183 | +2,996.87501 | 0.005227472 | 0.47649259 | 3,009.23154 |
| `e15zero_r128S` | 25505280 | 138892032 | 1.921875000 | 403,228.95110 | +403,191.05428 | 0.004382288 | 5.29660266 | 411,662.15737 |

### Double H128

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e12zero_d128D` | 20528640 | 133915392 | 1.546875000 | 12,508.84637 | +12,470.94955 | 0.012809206 | 0.35976928 | 12,179.28228 |
| `e12zero_d128G` | 20528640 | 133915392 | 1.546875000 | 2,567.94512 | +2,530.04830 | 0.012182943 | 0.31393002 | 2,610.81138 |
| `e12zero_d128L` | 20528640 | 133915392 | 1.546875000 | 646,887.51626 | +646,849.61944 | 0.010729020 | 8.23042115 | 633,688.32808 |
| `e12zero_d128N` | 20528640 | 133915392 | 1.546875000 | 4,898,185.03719 | +4,898,147.14037 | 0.007753769 | 4.40049420 | 4,664,854.28955 |
| `e12zero_d128P` | 20528640 | 133915392 | 1.546875000 | 194,217.06975 | +194,179.17293 | 0.008262072 | 0.92244031 | 193,637.92989 |
| `e12zero_d128S` | 20528640 | 133915392 | 1.546875000 | 3,314,353.54399 | +3,314,315.64717 | 0.007093854 | 4.57500340 | 3,313,850.53040 |
| `e15zero_d128D` | 25505280 | 138892032 | 1.921875000 | 348.41169 | +310.51486 | 0.007920552 | 0.20310171 | 363.47900 |
| `e15zero_d128G` | 25505280 | 138892032 | 1.921875000 | 264.94271 | +227.04589 | 0.007639960 | 0.18710168 | 274.87278 |
| `e15zero_d128L` | 25505280 | 138892032 | 1.921875000 | 5,830.48977 | +5,792.59294 | 0.006965972 | 5.65069942 | 5,894.84623 |
| `e15zero_d128N` | 25505280 | 138892032 | 1.921875000 | 195,087.11892 | +195,049.22210 | 0.004630194 | 2.55718217 | 193,047.73251 |
| `e15zero_d128P` | 25505280 | 138892032 | 1.921875000 | 9,687.75106 | +9,649.85424 | 0.005168073 | 0.59754850 | 9,833.81010 |
| `e15zero_d128S` | 25505280 | 138892032 | 1.921875000 | 165,843.68006 | +165,805.78324 | 0.004369535 | 2.65835241 | 165,621.69822 |

### Rotated scalar controls

| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `int2_r64L` | 27164160 | 140550912 | 2.046875000 | 6,229.48348 | +6,191.58666 | 0.007156177 | 20.63757871 | 8,196.10123 |
| `int2_r64S` | 27164160 | 140550912 | 2.046875000 | 341,851.20451 | +341,813.30769 | 0.004413435 | 6.18242918 | 339,784.58632 |
| `mix12_d128D` | 20528640 | 133915392 | 1.546875000 | 3,316.98568 | +3,279.08886 | 0.012430950 | 0.55084941 | 3,406.61276 |
| `mix12_d64D` | 20528640 | 133915392 | 1.546875000 | 25,444.28897 | +25,406.39214 | 0.012569384 | 0.93722956 | 24,330.75535 |
| `mix12_r128D` | 20528640 | 133915392 | 1.546875000 | 5,464.61822 | +5,426.72140 | 0.012439644 | 3.89323115 | 5,837.59620 |
| `mix12_r128G` | 20528640 | 133915392 | 1.546875000 | 76,640.83910 | +76,602.94228 | 0.012700704 | 0.39746563 | 79,713.03579 |
| `mix12_r64D` | 20528640 | 133915392 | 1.546875000 | 30,591.51215 | +30,553.61532 | 0.012587079 | 6.60556472 | 31,187.42505 |
| `mix12_r64G` | 20528640 | 133915392 | 1.546875000 | 10,445.63058 | +10,407.73376 | 0.012846297 | 0.42641705 | 10,302.60089 |
| `mix12_r64L` | 20528640 | 133915392 | 1.546875000 | 276,281.24813 | +276,243.35131 | 0.012191421 | 21.75463723 | 273,370.28182 |
| `mix12_r64S` | 20528640 | 133915392 | 1.546875000 | 8,583,646.90330 | +8,583,609.00648 | 0.008198264 | 10.01519206 | 8,631,657.15594 |
| `mix15_d128D` | 25505280 | 138892032 | 1.921875000 | 347.18003 | +309.28321 | 0.008479666 | 0.26161734 | 350.56197 |
| `mix15_d64D` | 25505280 | 138892032 | 1.921875000 | 347.71199 | +309.81517 | 0.008625240 | 0.36418148 | 363.36051 |
| `mix15_r128D` | 25505280 | 138892032 | 1.921875000 | 283.73294 | +245.83612 | 0.008491163 | 2.23432320 | 286.97845 |
| `mix15_r128G` | 25505280 | 138892032 | 1.921875000 | 390.25559 | +352.35877 | 0.008546738 | 0.23266381 | 392.23268 |
| `mix15_r64D` | 25505280 | 138892032 | 1.921875000 | 358.38644 | +320.48962 | 0.008670982 | 4.40998537 | 375.23677 |
| `mix15_r64G` | 25505280 | 138892032 | 1.921875000 | 307.15787 | +269.26105 | 0.008691801 | 0.26038746 | 316.72061 |
| `mix15_r64L` | 25505280 | 138892032 | 1.921875000 | 7,930.25784 | +7,892.36102 | 0.008332426 | 20.82382489 | 10,327.24056 |
| `mix15_r64S` | 25505280 | 138892032 | 1.921875000 | 863,341.93349 | +863,304.03667 | 0.005254558 | 6.41789815 | 871,410.55798 |
| `trit_r64L` | 21980160 | 135366912 | 1.656250000 | 106,307.23736 | +106,269.34054 | 0.010841904 | 21.58920221 | 127,762.92508 |
| `trit_r64S` | 21980160 | 135366912 | 1.656250000 | 10,533,142.51437 | +10,533,104.61755 | 0.007054040 | 9.77743167 | 10,649,234.91715 |

## Scope and evidence

The local input revision and all SHA-256 values are in [inputs.json](results/inputs.json). [R1](results/ridge_layers.csv), [R2](results/ood.csv), [64](results/grouped.csv) and [128](results/widegroups.csv) group scales, and [additional controls](results/fixed.csv) retain per-projection sums. The [two-scale mixed controls](results/matched.csv) apply the identical Gram scale solve to the fixed-scale scalar codes. The original code and cache stayed read-only. A pre-score inventory check found a duplicated zero-ridge right-side stream in the double-side slot. The double-sided stream was refit separately before measurement. The audit now rejects mixed basis batches and duplicate fitted digests.

The highest recorded process RSS was **371,120 KiB (362.42 MiB)** in `capture.json`. The measurement is per process, with concurrent jobs. CPU only. [Isolated checks](results/checks.txt) and [verification details](results/check.log) cover 19 killed source mutants, including seven compiled quantizer edits and eight compiled decoder edits. The optimized and ASan+UBSan C decoders matched the independent NumPy oracle for the stated three-token traces at 1T and 8T. Zero observed bit mismatches, maximum 0 ULP. This is finite test evidence. No proof over all inputs or schedules is claimed.
