# Measurements on SM 86

## Decisions

The first hybrid sweep failed. Both equalized variants lost KL to v4. The larger calibration fit improved the matched variant on a new slice. Its full 65-matrix counterpart missed v4 by six first choices, so it also failed the joint gate. On the dense diagnostic, equalization won KL but trailed NF4 by one first choice.

None of the live state policies met the threshold. Passing third-pass writes into fourth-pass state improved fixed-prefix agreement by one token. It left live agreement unchanged.

**Gate 3 PASS for fused batches of 2,048. FAIL at batch one and 512.** With zero flips across 6,144 paired predictions, adaptive inference delivered 1.313× to 1.319× speed and 1.313× to 1.322× tokens per joule over fixed four. Every easy example used two passes and every hard example used four. The single-query speedups were 1.210× to 1.215×.

On the synthetic test, all three adaptive models solved 1,024/1,024 hard cases at overall PPL near 1.0001. The shallow controls solved 52, 53 and 47 at PPL near 4.02. The larger batch was an engineering follow-up after earlier timing misses. This finding concerns aggregate throughput on independent programs. It does not establish a single-stream generation speedup of 1.25×.

## Reading the quantization tables

The hybrid model has 4,116,202,816 parameters. The dense model has 8,489,553,920. NF means group-64 NF4. The prefix `all` includes the 65-matrix inventory. The `alleq0` row uses the expanded layout with exponent zero. The unprefixed arms share the release pins. KL is forward divergence from the unscaled teacher in nats. Top 5 measures mean overlap. Set 5 requires all five choices. The lowest token index breaks ties.

T minimizes validation loss. FitPPL uses that fixed temperature. Each quality table shares one test slice. The four validation entries follow exponents 0, 0.25, 0.50 and 0.75. Strict wins count better 256-target windows. Joint compares each pair. It requires lower KL, higher Top 1, at least 99% of the named reference speed and no increase over the common baseline bit count.

BPW counts the full tensor payload, including the host embedding, uncompressed parameters, scales, per-matrix tables and half diagonals. It excludes container metadata, cache and activations.

The original hybrid file is 2,949,579,424 bytes. Its loader generates byte signs. Matching half diagonals makes the two kernels identical but adds one byte per diagonal entry relative to that loader. File size and runtime payload differ.

The original packed hybrid uses 40 of the listed matrices in its quantized path. The expanded layout packs 257 projections, including all 65. Its higher compression also changes which weights receive protection. This comparison does not isolate the effect of one gate. All rates are medians of five interleaved 64-token greedy decodes at batch one.

## Quantization on the hybrid backbone


| Arm | BPW | PPL | T | FitPPL | KL | Top1% | Top5% | Set5% | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16.000000 | 31.81714 | 1.107356 | 29.92382 | 0.0000000 | 100.0000 | 100.0000 | 100.0000 | 2.9130 | 0.068330 |
| nf | 5.732408 | 32.29337 | 1.116775 | 30.33537 | 0.0602114 | 88.0859 | 86.7383 | 43.9453 | 24.8831 | 0.368342 |
| v4 | 5.735572 | 31.72524 | 1.103376 | 29.97633 | 0.0461727 | 89.1113 | 88.2715 | 49.4629 | 19.6886 | 0.267567 |
| v5 | 5.735572 | 32.30952 | 1.105149 | 30.76489 | 0.0922708 | 86.5234 | 85.4199 | 43.9941 | 19.6268 | 0.268788 |
| allnf | 5.045440 | 34.19457 | 1.129283 | 31.78958 | 0.1244116 | 81.0547 | 81.2988 | 29.9316 | 24.6365 | 0.354603 |
| alleq0 | 5.049102 | 33.64576 | 1.099957 | 31.75827 | 0.0883782 | 83.6914 | 83.8086 | 35.6934 | 19.0875 | 0.259637 |
| allv5 | 5.049102 | 32.42466 | 1.100794 | 31.02903 | 0.1112648 | 85.7422 | 82.8516 | 36.1328 | 18.9829 | 0.258293 |

v5 validation KL 0.0348284, 0.0276189, 0.2863963, 2.7416106. Selected α = 0.25.

allv5 validation KL 0.0742513, 0.0379558, 0.3072229, 3.0087506. Selected α = 0.25.


| Arm | Reference | Windows | PPLwins | KLwins | Top1wins | Speed | Joint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v5 | nf | 8 | 6/8 (75.0%) | 0/8 (0.0%) | 2/8 (25.0%) | 0.78876 | FAIL |
| v5 | v4 | 8 | 1/8 (12.5%) | 0/8 (0.0%) | 1/8 (12.5%) | 0.99686 | FAIL |
| allv5 | allnf | 8 | 7/8 (87.5%) | 6/8 (75.0%) | 8/8 (100.0%) | 0.77052 | FAIL |
| allv5 | alleq0 | 8 | 7/8 (87.5%) | 0/8 (0.0%) | 6/8 (75.0%) | 0.99452 | FAIL |
| allv5 | v4 | 8 | 1/8 (12.5%) | 0/8 (0.0%) | 1/8 (12.5%) | 0.96416 | FAIL |
| allv5 | nf | 8 | 3/8 (37.5%) | 0/8 (0.0%) | 2/8 (25.0%) | 0.76288 | FAIL |

Original byte signs gave 19.5771 tok/s and 0.266986 tok/J. Matched and expanded v5 achieved 1.00254× and 0.96965× that speed.

### Decode telemetry

| Run | Min/s | Max/s | Median-W | Median-J/tok | Total-Wh | Samples | Min-Hz | Gap-ms | Peak-MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nf | 24.8752 | 24.9514 | 67.550 | 2.714871 | 0.241055 | 1286 | 100.00 | 10.12 | 3473.19 |
| v4 | 19.6802 | 19.7719 | 73.552 | 3.737383 | 0.328490 | 1624 | 100.00 | 11.74 | 3475.19 |
| v5 | 19.5709 | 19.6602 | 72.961 | 3.720405 | 0.331031 | 1631 | 100.00 | 10.63 | 3471.19 |
| allnf | 24.5886 | 24.6805 | 69.486 | 2.820054 | 0.251913 | 1300 | 100.00 | 10.62 | 3137.19 |
| alleq0 | 19.0760 | 19.1106 | 73.559 | 3.851530 | 0.341744 | 1676 | 100.00 | 11.74 | 3139.19 |
| allv5 | 18.9449 | 19.0277 | 73.488 | 3.871574 | 0.342975 | 1686 | 99.96 | 12.02 | 3139.19 |
| robust | 19.4978 | 19.5705 | 73.189 | 3.750338 | 0.333062 | 1639 | 100.00 | 10.61 | 3471.19 |
| expanded | 18.8812 | 18.9939 | 73.351 | 3.872058 | 0.344896 | 1690 | 100.00 | 10.16 | 3139.19 |
| native | 19.5259 | 19.6135 | 73.226 | 3.745516 | 0.330438 | 1637 | 100.00 | 10.13 | 3471.19 |
| bf16 | 2.8995 | 2.9283 | 42.680 | 14.634925 | 1.301116 | 10981 | 100.00 | 12.03 | 4555.19 |

## Quantization on the dense backbone


| Arm | BPW | PPL | T | FitPPL | KL | Top1% | Top5% | Set5% | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16.000000 | 21.41295 | 0.920029 | 21.73824 | 0.0000000 | 100.0000 | 100.0000 | 100.0000 | 0.7627 | 0.022843 |
| nf | 5.736515 | 22.14779 | 0.923045 | 22.44388 | 0.0384646 | 90.5273 | 88.6914 | 50.6836 | 32.0795 | 0.506990 |
| v3 | 5.739008 | 22.27132 | 0.917034 | 22.63038 | 0.0404223 | 89.5508 | 88.7109 | 49.7070 | 22.2819 | 0.311075 |
| v5 | 5.739008 | 22.22042 | 0.917850 | 22.49936 | 0.0324281 | 90.4297 | 88.9258 | 50.9766 | 22.0391 | 0.312894 |

v5 validation KL 0.0404266, 0.0296086, 0.0296417, 0.0280715. Selected α = 0.75.


| Arm | Reference | Windows | PPLwins | KLwins | Top1wins | Speed | Joint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v5 | nf | 4 | 3/4 (75.0%) | 4/4 (100.0%) | 2/4 (50.0%) | 0.68702 | FAIL |
| v5 | v3 | 4 | 2/4 (50.0%) | 4/4 (100.0%) | 2/4 (50.0%) | 0.98910 | FAIL |

### Decode telemetry

| Run | Min/s | Max/s | Median-W | Median-J/tok | Total-Wh | Samples | Min-Hz | Gap-ms | Peak-MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nf | 31.5555 | 32.2213 | 63.072 | 1.972425 | 0.175558 | 1001 | 100.00 | 10.34 | 5389.19 |
| v3 | 22.1748 | 22.2909 | 71.652 | 3.214655 | 0.283918 | 1437 | 100.00 | 11.18 | 5391.19 |
| v5 | 21.9297 | 22.0855 | 70.560 | 3.195973 | 0.285120 | 1453 | 100.00 | 11.36 | 5391.19 |
| bf16 | 0.7457 | 0.7848 | 33.578 | 43.777605 | 3.904686 | 41887 | 100.00 | 15.46 | 5007.19 |

## Hybrid follow-up


| Arm | BPW | PPL | T | FitPPL | KL | Top1% | Top5% | Set5% | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16.000000 | 13.86414 | 1.091038 | 13.49625 | 0.0000000 | 100.0000 | 100.0000 | 100.0000 | 2.9130 | 0.068330 |
| nf | 5.732408 | 14.54979 | 1.095653 | 14.06052 | 0.0972091 | 85.2539 | 83.8184 | 37.8418 | 24.8831 | 0.368342 |
| v4 | 5.735572 | 14.17150 | 1.092005 | 13.80257 | 0.0816346 | 86.3770 | 85.1074 | 41.6992 | 19.6886 | 0.267567 |
| v5 | 5.735572 | 14.17678 | 1.098166 | 13.74790 | 0.0627794 | 88.1348 | 86.8457 | 46.8750 | 19.4998 | 0.266643 |
| allnf | 5.045440 | 15.28947 | 1.106918 | 14.73104 | 0.1555905 | 81.0059 | 79.5215 | 27.7832 | 24.6365 | 0.354603 |
| alleq0 | 5.049102 | 15.06072 | 1.085669 | 14.69228 | 0.1336132 | 81.8359 | 81.1719 | 32.1777 | 19.0875 | 0.259637 |
| allv5 | 5.049102 | 14.35990 | 1.091901 | 13.98348 | 0.0780597 | 86.0840 | 84.9805 | 41.6016 | 18.9390 | 0.258261 |

v5 validation KL 0.0491703, 0.0320970, 0.0369168, 0.0375457. Selected α = 0.25.

allv5 validation KL 0.0904748, 0.0475365, 0.0502250, 0.0558601. Selected α = 0.25.


| Arm | Reference | Windows | PPLwins | KLwins | Top1wins | Speed | Joint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v5 | nf | 8 | 6/8 (75.0%) | 8/8 (100.0%) | 7/8 (87.5%) | 0.78365 | FAIL |
| v5 | v4 | 8 | 5/8 (62.5%) | 8/8 (100.0%) | 6/8 (75.0%) | 0.99041 | PASS |
| allv5 | allnf | 8 | 6/8 (75.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 0.76874 | FAIL |
| allv5 | alleq0 | 8 | 6/8 (75.0%) | 8/8 (100.0%) | 7/8 (87.5%) | 0.99222 | PASS |
| allv5 | v4 | 8 | 3/8 (37.5%) | 4/8 (50.0%) | 3/8 (37.5%) | 0.96193 | FAIL |
| allv5 | nf | 8 | 5/8 (62.5%) | 8/8 (100.0%) | 4/8 (50.0%) | 0.76112 | FAIL |

Original byte signs gave 19.5771 tok/s and 0.266986 tok/J. Matched and expanded v5 achieved 0.99605× and 0.96741× that speed.

### Follow-up weights on the original slice

| Arm | PPL | T | FitPPL | KL | Top1% | Top5% | Set5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v5 | 31.98723 | 1.098166 | 30.03989 | 0.0346586 | 89.6973 | 89.4727 | 53.9062 |
| allv5 | 31.91396 | 1.091901 | 30.17630 | 0.0487554 | 87.5000 | 87.5586 | 46.9727 |

The matched follow-up ran at 0.9904× the common v4 speed, 0.9961× the original loader speed and 0.7837× the NF4 speed. The fresh test and the original slice differ in difficulty. Only compare rows on the same slice. The return to the first slice is exploratory. The fitted exponent and temperature stayed locked.

## State continuity


| Policy | Prompts | Live | Exits | Replay | ExitErrors | Text | PPL | KL | tok/s | tok/J | Speed | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 128/128/128 | 384 | 0 | 384 | 0 | 512 | 16.37112 | 0.0000000 | 19.4170 | 0.24349 | 1.0000 | ref |
| skip | 17/25/128 | 170 | 219 | 379 | 0 | 488 | 16.35122 | 0.0245915 | 20.3051 | 0.25456 | 1.0457 | FAIL |
| keep | 10/26/31 | 67 | 166 | 368 | 8 | 483 | 16.43431 | 0.0245900 | 17.5409 | 0.21988 | 0.9034 | FAIL |
| transfer | 17/25/128 | 170 | 205 | 380 | 0 | 496 | 16.56044 | 0.0198745 | 20.1599 | 0.25265 | 1.0383 | FAIL |


| Intervention | ExitFlips | ExitKL | NextFlips | NextKL |
| --- | --- | --- | --- | --- |
| repair | 0 | 0.0000000 | 0 | 0.0000000 |
| copy-kv | 2 | 0.0005478 | 1 | 0.0036091 |
| freeze-ring | 2 | 0.0027115 | 6 | 0.0676535 |
| freeze-delta | 1 | 0.0012112 | 3 | 0.0244483 |
| freeze-ring-delta | 0 | 0.0037865 | 10 | 0.1052220 |
| short-ring | 2 | 0.0013766 | 6 | 0.0218816 |
| short-delta | 2 | 0.0008781 | 5 | 0.0126985 |
| short-kv | 2 | 0.0007385 | 5 | 0.0096243 |
| short-all | 2 | 0.0024605 | 10 | 0.0663944 |
| short-read | 16 | 0.2208222 | 1 | 0.0111095 |
| transfer-ring | 3 | 0.0010050 | 2 | 0.0124175 |
| transfer-delta | 3 | 0.0009656 | 5 | 0.0136142 |
| transfer-all | 2 | 0.0015125 | 7 | 0.0324401 |

The three live counts each have denominator 128. Live, exits and fixed-prefix replay cover 384 positions. ExitErrors counts replay mistakes on tokens that exited. Text compares 512 forced positions with independent state histories. The live gate requires at least 345 matches and a speed ratio above one. Each speed and efficiency is the median of three prompt runs.

The gate uses a pass-three margin above 2.8125. The short bridge matched 356 of 512 isolated text predictions. The original bridge matched 348. Live execution paid for a speculative readout and a second tail pass on the short path. Eight of its 16 replay mistakes occurred on exits. All four transfer errors occurred on full steps. Small changes can alter every following generated input.

Each intervention replaces just the named fourth-pass state after a repaired update. Freeze retains old values. Short uses the feedforward-free update. Transfer uses third-pass writes. The read intervention changes only the emitted bridge. Both the exit and following full-step columns cover 64 positions. These comparisons include history and interaction effects. They do not add linearly.

## State tracking

Each network has 18,935,808 parameters. Each accuracy column counts correct answers out of 1,024.


| Seed | Arm | Depth | Easy | Hard | PPL | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | S | 2 | 1024 | 52 | 4.020667 | 3469.98 | 43.4169 |
| 11 | A | 2 | 1024 | 63 | 4.200839 | · | · |
| 11 | A | 4 | 1024 | 1024 | 1.000065 | 1790.94 | 22.4384 |
| 11 | A | 8 | 1024 | 1024 | 1.000604 | · | · |
| 11 | B | 2 | 1024 | 67 | 28.829099 | · | · |
| 11 | B | 4 | 1024 | 1024 | 1.000090 | 1792.26 | 22.4331 |
| 11 | B | exit4 | 1024 | 1024 | 1.000090 | 2168.00 | 27.1623 |
| 11 | B | 8 | 1024 | 1024 | 1.000058 | · | · |
| 11 | B | exit8 | 1024 | 1024 | 1.000058 | · | · |
| 22 | S | 2 | 1024 | 53 | 4.021979 | 3474.47 | 44.3761 |
| 22 | A | 2 | 1024 | 72 | 4.173772 | · | · |
| 22 | A | 4 | 1024 | 1024 | 1.000076 | 1789.91 | 22.4241 |
| 22 | A | 8 | 1024 | 1024 | 1.000428 | · | · |
| 22 | B | 2 | 1024 | 66 | 29.578833 | · | · |
| 22 | B | 4 | 1024 | 1024 | 1.000081 | 1794.04 | 22.4699 |
| 22 | B | exit4 | 1024 | 1024 | 1.000081 | 2177.28 | 27.2734 |
| 22 | B | 8 | 1024 | 1024 | 1.000053 | · | · |
| 22 | B | exit8 | 1024 | 1024 | 1.000053 | · | · |
| 33 | S | 2 | 1024 | 47 | 4.021070 | 3473.25 | 43.8159 |
| 33 | A | 2 | 1024 | 70 | 4.111717 | · | · |
| 33 | A | 4 | 1024 | 1024 | 1.000064 | 1789.51 | 22.4470 |
| 33 | A | 8 | 1024 | 1024 | 1.000351 | · | · |
| 33 | B | 2 | 1024 | 57 | 34.072432 | · | · |
| 33 | B | 4 | 1024 | 1024 | 1.000098 | 1784.81 | 22.3780 |
| 33 | B | exit4 | 1024 | 1024 | 1.000098 | 2167.90 | 27.1798 |
| 33 | B | 8 | 1024 | 1024 | 1.000060 | · | · |
| 33 | B | exit8 | 1024 | 1024 | 1.000060 | · | · |


| Seed | A8/4 | B8/4 | Exit8/4 | Flips | Match | EasyK | HardK | Speed | Efficiency | Quality | Depth | Timing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 1.00054 | 0.99997 | 0.99997 | 0 | 2048 | 2.0000 | 4.0000 | 1.20964 | 1.21081 | PASS | PASS | FAIL |
| 22 | 1.00035 | 0.99997 | 0.99997 | 0 | 2048 | 2.0000 | 4.0000 | 1.21362 | 1.21377 | PASS | PASS | FAIL |
| 33 | 1.00029 | 0.99996 | 0.99996 | 0 | 2048 | 2.0000 | 4.0000 | 1.21464 | 1.21458 | PASS | PASS | FAIL |

### Two independent queries in flight

| Seed | Fixed/s | Fixed/J | Adaptive/s | Adaptive/J | Match | Speed | Efficiency | Timing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 1790.573 | 22.43489 | 2176.918 | 27.34084 | 2048 | 1.21577 | 1.21867 | FAIL |
| 22 | 1780.924 | 22.32588 | 2164.668 | 27.12598 | 2048 | 1.21548 | 1.21500 | FAIL |
| 33 | 1777.111 | 22.27103 | 2160.008 | 27.06563 | 2048 | 1.21546 | 1.21528 | FAIL |

### Mixed batches of 512

| Seed | Fixed/s | Fixed/J | Adaptive/s | Adaptive/J | Match | HardMatch | EasyK | HardK | Speed | Efficiency | Timing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 45430.91 | 571.2285 | 54850.46 | 687.4524 | 2048 | 1024 | 2.000 | 4.000 | 1.20734 | 1.20346 | FAIL |
| 22 | 45379.14 | 569.3472 | 54654.05 | 685.9855 | 2048 | 1024 | 2.000 | 4.000 | 1.20439 | 1.20486 | FAIL |
| 33 | 45331.66 | 568.7566 | 54447.62 | 682.5890 | 2048 | 1024 | 2.000 | 4.000 | 1.20109 | 1.20014 | FAIL |

### Mixed batches of 2048

| Seed | Fixed/s | Fixed/J | Adaptive/s | Adaptive/J | Match | HardMatch | EasyK | HardK | Speed | Efficiency | Timing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 45693.17 | 573.0615 | 60077.77 | 757.5467 | 2048 | 1024 | 2.000 | 4.000 | 1.31481 | 1.32193 | PASS |
| 22 | 45195.90 | 566.1859 | 59593.66 | 746.2495 | 2048 | 1024 | 2.000 | 4.000 | 1.31856 | 1.31803 | PASS |
| 33 | 44933.29 | 562.7190 | 58982.52 | 738.9012 | 2048 | 1024 | 2.000 | 4.000 | 1.31267 | 1.31309 | PASS |

Batch tables report throughput on independent queries. HardMatch counts agreement with the four-pass predictions on 1,024 hard cases. The largest batch also fuses the gate reduction. All timing comparisons keep batch size fixed.

Each seed uses the same 40,960 training programs and 163,840 state targets per arm. S trains at two passes. A and B train at four. Both B policies use identical weights. Depth 2 for A and B is a diagnostic. The hard results there show that subsequent computation matters. Accuracy concerns the final symbol only. These are synthetic conditional predictions, with no claim about natural text generation.

Depth passes when both B ratios stay within 1.05 and the A ratio exceeds one. A loses less than 0.06% in PPL and retains perfect accuracy. That directional difference gives little evidence of a practical depth advantage. Speed and efficiency divide adaptive medians by fixed B medians. Timing requires both ratios to reach 1.25 with at most 0.5% changes and fewer passes on easy examples.

## Board telemetry

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

| Stage | Units | Samples | Hz | Gap-ms | Peak-MiB | W | J/unit | Units/J | Wh | Live-B | Exit-MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quality-hybrid | 22016 | 13292 | 100.09 | 575.5 | 3191.19 | 55.9305 | 0.337676 | 2.961417 | 2.065077 | 0 | 2 |
| decode-hybrid | 3200 | 37561 | 100.05 | 534.8 | 4555.19 | 54.8212 | 6.434811 | 0.155405 | 5.719832 | 0 | 2 |
| quality-dense | 8192 | 11402 | 100.21 | 666.6 | 2439.19 | 28.3529 | 0.394629 | 2.534025 | 0.898000 | 0 | 2 |
| decode-dense | 1280 | 56118 | 100.04 | 558.6 | 5391.19 | 36.0985 | 15.826368 | 0.063186 | 5.627153 | 0 | 2 |
| quality-robust | 32768 | 16586 | 100.13 | 682.7 | 3191.19 | 56.1707 | 0.284316 | 3.517212 | 2.587908 | 0 | 2 |
| cross-hybrid | 4096 | 2224 | 100.82 | 471.8 | 1727.19 | 42.9030 | 0.232951 | 4.292757 | 0.265046 | 0 | 2 |
| bridge-hybrid | 8960 | 35982 | 100.04 | 512.6 | 4213.19 | 75.4511 | 3.030001 | 0.330033 | 7.541337 | 0 | 2 |
| bridge-isolate | 4736 | 12491 | 100.17 | 550.1 | 4217.19 | 67.9373 | 1.791817 | 0.558093 | 2.357235 | 0 | 2 |
| loops-11 | 538624 | 3593 | 100.27 | 94.4 | 1021.19 | 75.8088 | 0.005057 | 197.746164 | 0.756615 | 0 | 2 |
| loops-22 | 538624 | 3604 | 100.33 | 89.5 | 999.19 | 75.7322 | 0.005067 | 197.342020 | 0.758165 | 0 | 2 |
| loops-33 | 538624 | 3587 | 100.26 | 87.7 | 999.19 | 76.1965 | 0.005074 | 197.069029 | 0.759215 | 0 | 2 |
| pipeline-branch | 559104 | 5126 | 100.50 | 100.9 | 1173.19 | 76.2971 | 0.006995 | 142.957113 | 1.086386 | 0 | 2 |
| compact-batch | 1480704 | 3987 | 100.65 | 97.3 | 995.19 | 75.0718 | 0.002021 | 494.702738 | 0.831422 | 0 | 2 |
| compact-fused | 1480704 | 3957 | 100.63 | 106.5 | 1015.19 | 74.5853 | 0.001993 | 501.704740 | 0.819818 | 0 | 2 |
| attempt | 165888 | 869 | 100.02 | 263.6 | 1037.19 | 52.6842 | 0.002756 | 362.846721 | 0.126996 | unknown | 2 |

Stage totals include setup and cleanup. Units count scored or generated positions plus supervised training targets where applicable. They exclude warmups. These energy averages combine unlike work. Use timed intervals for throughput and efficiency claims. Gap gives the longest spacing between samples in milliseconds. The sampler targets 100 Hz. Board readings can repeat and setup pauses can interrupt sampling.

The first bridge stage includes an exploratory intervention pass that advanced unselected state twice. Its intervention rows were discarded. The isolate stage snapshots every slot and supplies the reported interventions. Live, fixed-prefix and text measurements preceded that code.

An experimental conditional graph crashed during driver instantiation before any timed prediction. The attempt row covers the 869 recorded samples recovered from the process dump. Its units cover completed training and evaluation. The allocator check never ran. The board returned to 2 MiB. This attempt contributes no performance result.
