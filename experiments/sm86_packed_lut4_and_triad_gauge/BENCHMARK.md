# Measured results on an RTX 3080 Laptop GPU

With repeated inputs at batch one, full LUT-4 ran 1.56 to 2.18 times as fast as the faster FP16 call. W80 reached 1.59 to 2.25 times. The scalar subset reached 2.72 to 3.57 times. Each format used less board energy than either FP16 call on all five shapes at batch one.

The 1.8 times target failed on some full LUT-4 and W80 shapes. At batch four, full LUT-4 won on time and energy on one hot shape, W80 on four and the scalar subset on five. Neither format with a signed transform sustained a speed lead at batch eight.

The pointwise error gate failed on 80 of 150 main comparisons, including both cache modes. All passed the relative infinity and per vector L2 checks. Repeating a real tile tests the kernel at full dimensions. It limits the variety of distinct dot products.

The 39 standard tiles reproduced 0.090441 for v3, 0.079396 for LUT-4 and 0.079198 for Mixed-4. With the high kurtosis tile included, the averages change slightly. On full projections Mixed-4 gave the lowest mean output error. Its vocabulary agreement was three decisions below v3 on one 128 token passage.

Raw transfer passed the obstruction test. At K of 32 and 64 the final answer rates were 2.23% and 1.52%, within five percentage points of uniform chance. Both the 32 anchor fit and the fixed frame passed the 95% joint and 90% cross composition gates. Eight and sixteen anchors failed both gates.

At K of 64 the full fit requires 32 informative table probes plus 32 paired calibration probes. It exceeds a combined budget of 32. Only the shared frame achieved perfect transfer within that combined budget. The experiment imposes an orthogonal interface in 32 dimensions and a structured table family.

ClockGate passed the pooled stop test with zero flips and 60.50% fewer active updates. The norm bound preserved all answers but fell short of half the updates saved. Learned HALT also preserved all answers in the full rank and canonical arms. It changed answers on misaligned transfers.

The GPU runtime was PyTorch 2.15.0 with CUDA 13.2. The compiler was nvcc 13.4. Each row in `results/fast.csv` gives the median and percentile event times, energy interval, errors and both API ratios. The first baseline window averaged only 35.06 W during power ramp. Small energy differences warrant a repeat.

The initial measurements of the original kernels are archived under `results/initial`. The fixture table uses a second run after widening index arithmetic in the copied headers. The board table includes both runs. A fresh reproduction runs the widened version once.

## Laptop GPU board readings

Board energy excludes host CPU and RAM. The throughput unit changes by stage as described in the README.

| Stage | s | W | Wh | J per unit | Units per J | Peak MiB | Exit MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial/original | 23.395 | 41.1956 | 0.267714 | 9.00998e-05 | 11098.8 | 171 | 2 |
| original | 23.2571 | 42.109 | 0.272038 | 9.20461e-05 | 10864.1 | 171 | 2 |
| fast | 573.662 | 79.6595 | 12.6938 | 0.00477873 | 209.261 | 659 | 2 |
| fidelity | 23.6846 | 28.6791 | 0.188682 | 0.0717118 | 13.9447 | 2217 | 2 |
| triad | 24.3811 | 28.5296 | 0.193217 | 0.009704 | 103.05 | 637 | 2 |
| parity | 0.788355 | 13.8608 | 0.00303534 | 0.0234994 | 42.5543 | 279 | 2 |
| boundary | 40.6033 | 77.3525 | 0.872435 | 0.00649133 | 154.052 | 655 | 2 |

## Original fixtures

Projection vectors count once per batch element. Attention vectors count once per query. For attention the FP32 column uses the rounded double reference.

| Case | µs | GB/s | W | mJ per vector | FP32 max | FP64 max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LUT-3 M=256 K=768 batch=1 | 22.71987 | 3.695971 | 18.22073 | 0.441246 | 0 | 4.827738e-06 |
| LUT-3 M=256 K=768 batch=8 | 22.768 | 29.50527 | 42.49025 | 0.1211847 | 0 | 5.448826e-06 |
| LUT-3 M=257 K=704 batch=1 | 23.076 | 3.351967 | 50.90531 | 1.176033 | 0 | 3.523877e-06 |
| LUT-3 M=257 K=704 batch=8 | 23.152 | 26.72771 | 45.78099 | 0.1326196 | 0 | 7.049011e-06 |
| LUT-4 M=256 K=768 batch=1 | 28.52325 | 3.805597 | 52.63016 | 1.502315 | 0 | 4.869565e-06 |
| LUT-4 M=256 K=768 batch=8 | 29.08 | 29.8619 | 42.63649 | 0.1551341 | 0 | 9.17595e-06 |
| LUT-4 M=257 K=704 batch=1 | 32.53938 | 3.072155 | 47.71099 | 1.554124 | 0 | 9.293758e-06 |
| LUT-4 M=257 K=704 batch=8 | 32.876 | 24.32559 | 42.93323 | 0.1765741 | 0 | 9.293758e-06 |
| W80-3 M=256 K=768 batch=1 | 109.044 | 0.6386046 | 47.56945 | 5.188744 | 0 | 4.257608e-06 |
| W80-3 M=256 K=768 batch=8 | 109.5559 | 5.084967 | 38.58135 | 0.5285854 | 0 | 6.362696e-06 |
| W80-3 M=257 K=704 batch=1 | 88.592 | 0.724185 | 40.76002 | 3.614306 | 0 | 4.387767e-06 |
| W80-3 M=257 K=704 batch=8 | 88.71525 | 5.785454 | 38.85326 | 0.4311019 | 0 | 4.621298e-06 |
| W80-4 M=256 K=768 batch=1 | 116.952 | 0.718004 | 41.66697 | 4.874764 | 0 | 3.165416e-06 |
| W80-4 M=256 K=768 batch=8 | 117.168 | 5.733442 | 38.31595 | 0.5613512 | 0 | 5.819079e-06 |
| W80-4 M=257 K=704 batch=1 | 116.448 | 0.664245 | 40.96085 | 4.77126 | 0 | 3.494444e-06 |
| W80-4 M=257 K=704 batch=8 | 116.7 | 5.302485 | 38.37259 | 0.5598487 | 0 | 6.238173e-06 |
| gated | 21.14738 | 4.933 | 45.47624 | 0.0100277 | 1.192093e-07 | 1.17258e-07 |
| dense | 42.58 | 2.32372 | 49.05351 | 0.0217686 | 1.043081e-07 | 9.847183e-08 |

## Speed and energy by batch

Each entry gives the speed ratio and integrated energy ratio against the better FP16 result for that metric. Both must exceed one for a joint win. The last column gives the first tested batch where an FP16 call was faster. A tie earns no win.

### Repeated inputs

| Format | Rows × columns | 1 | 2 | 4 | 8 | 16 | First loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar-4 | 4096 × 4096 | 2.722 / 1.179 | 2.693 / 2.225 | 1.729 / 1.541 | 0.798 / 0.821 | 0.542 / 0.563 | 8 |
| Scalar-4 | 4096 × 11008 | 2.874 / 2.616 | 1.859 / 1.820 | 1.508 / 1.455 | 0.589 / 0.597 | 0.326 / 0.325 | 8 |
| Scalar-4 | 11008 × 4096 | 3.539 / 2.835 | 3.094 / 2.155 | 1.703 / 1.461 | 0.818 / 0.821 | 0.475 / 0.485 | 8 |
| Scalar-4 | 4096 × 14336 | 2.757 / 2.602 | 1.771 / 1.753 | 1.402 / 1.398 | 0.565 / 0.572 | 0.312 / 0.317 | 8 |
| Scalar-4 | 14336 × 4096 | 3.574 / 2.746 | 2.441 / 2.127 | 1.395 / 1.429 | 0.809 / 0.806 | 0.475 / 0.475 | 8 |
| W80 | 4096 × 4096 | 1.885 / 1.724 | 1.672 / 1.583 | 1.427 / 1.188 | 0.592 / 0.630 | 0.461 / 0.491 | 8 |
| W80 | 4096 × 11008 | 1.832 / 1.682 | 1.288 / 1.312 | 1.018 / 1.036 | 0.439 / 0.438 | 0.306 / 0.309 | 8 |
| W80 | 11008 × 4096 | 2.250 / 1.875 | 1.642 / 1.541 | 1.142 / 1.152 | 0.623 / 0.634 | 0.420 / 0.423 | 8 |
| W80 | 4096 × 14336 | 1.585 / 1.669 | 1.236 / 1.254 | 0.997 / 0.998 | 0.413 / 0.411 | 0.297 / 0.295 | 4 |
| W80 | 14336 × 4096 | 1.799 / 1.820 | 1.498 / 1.502 | 1.061 / 1.116 | 0.612 / 0.617 | 0.407 / 0.411 | 8 |
| LUT-4 | 4096 × 4096 | 1.655 / 1.737 | 1.619 / 1.534 | 1.189 / 1.012 | 0.557 / 0.582 | 0.373 / 0.389 | 8 |
| LUT-4 | 4096 × 11008 | 1.645 / 1.692 | 1.539 / 1.308 | 0.855 / 0.866 | 0.449 / 0.451 | 0.253 / 0.252 | 4 |
| LUT-4 | 11008 × 4096 | 2.179 / 1.935 | 1.737 / 1.507 | 0.949 / 0.991 | 0.570 / 0.571 | 0.358 / 0.362 | 4 |
| LUT-4 | 4096 × 14336 | 1.561 / 1.615 | 1.279 / 1.233 | 0.826 / 0.832 | 0.436 / 0.438 | 0.247 / 0.249 | 4 |
| LUT-4 | 14336 × 4096 | 2.036 / 1.878 | 1.569 / 1.480 | 0.943 / 0.958 | 0.557 / 0.562 | 0.357 / 0.360 | 4 |

### L2 flush control

| Format | Rows × columns | 1 | 2 | 4 | 8 | 16 | First loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar-4 | 4096 × 4096 | 2.550 / 1.274 | 2.571 / 1.306 | 1.964 / 1.217 | 0.917 / 0.961 | 0.606 / 0.786 | 8 |
| Scalar-4 | 4096 × 11008 | 2.798 / 1.626 | 1.867 / 1.415 | 1.570 / 1.264 | 0.610 / 0.716 | 0.330 / 0.453 | 8 |
| Scalar-4 | 11008 × 4096 | 3.316 / 1.727 | 2.870 / 1.632 | 1.828 / 1.358 | 0.869 / 0.920 | 0.508 / 0.626 | 8 |
| Scalar-4 | 4096 × 14336 | 2.829 / 1.726 | 1.814 / 1.422 | 1.437 / 1.257 | 0.572 / 0.671 | 0.314 / 0.407 | 8 |
| Scalar-4 | 14336 × 4096 | 3.294 / 1.834 | 2.699 / 1.695 | 1.624 / 1.362 | 0.835 / 0.896 | 0.485 / 0.588 | 8 |
| W80 | 4096 × 4096 | 1.836 / 1.231 | 1.864 / 1.208 | 1.415 / 1.125 | 0.688 / 0.846 | 0.523 / 0.725 | 8 |
| W80 | 4096 × 11008 | 1.906 / 1.424 | 1.368 / 1.201 | 1.081 / 1.047 | 0.446 / 0.570 | 0.311 / 0.421 | 8 |
| W80 | 11008 × 4096 | 2.258 / 1.503 | 1.802 / 1.360 | 1.318 / 1.163 | 0.668 / 0.765 | 0.428 / 0.559 | 8 |
| W80 | 4096 × 14336 | 1.824 / 1.432 | 1.300 / 1.180 | 1.036 / 1.025 | 0.415 / 0.524 | 0.296 / 0.391 | 8 |
| W80 | 14336 × 4096 | 2.100 / 1.525 | 1.673 / 1.375 | 1.255 / 1.150 | 0.643 / 0.729 | 0.423 / 0.524 | 8 |
| LUT-4 | 4096 × 4096 | 2.060 / 1.229 | 1.862 / 1.202 | 1.198 / 1.058 | 0.647 / 0.823 | 0.407 / 0.626 | 8 |
| LUT-4 | 4096 × 11008 | 1.992 / 1.424 | 1.564 / 1.261 | 0.891 / 0.936 | 0.459 / 0.580 | 0.254 / 0.356 | 4 |
| LUT-4 | 11008 × 4096 | 2.336 / 1.526 | 1.822 / 1.362 | 1.091 / 1.061 | 0.590 / 0.708 | 0.372 / 0.495 | 8 |
| LUT-4 | 4096 × 14336 | 1.780 / 1.412 | 1.409 / 1.225 | 0.853 / 0.898 | 0.439 / 0.542 | 0.246 / 0.329 | 4 |
| LUT-4 | 14336 × 4096 | 2.168 / 1.557 | 1.720 / 1.378 | 1.038 / 1.037 | 0.570 / 0.678 | 0.359 / 0.466 | 8 |

### Gates

Parity here means maximum pointwise relative error below 0.0001 against dense PyTorch FP32. The all column requires speed, integrated energy and parity together.

| Cache | Format | Cells | Speed | Energy | Both | Parity | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hot | Scalar-4 | 25 | 15 | 15 | 15 | 14 | 13 |
| hot | W80 | 25 | 14 | 14 | 14 | 10 | 10 |
| hot | LUT-4 | 25 | 11 | 11 | 11 | 11 | 9 |
| flush | Scalar-4 | 25 | 15 | 15 | 15 | 14 | 13 |
| flush | W80 | 25 | 15 | 15 | 15 | 10 | 10 |
| flush | LUT-4 | 25 | 13 | 13 | 13 | 11 | 9 |

### Integer batch crossover

B* is the first strictly faster FP16 median against either API. The intermediate batches use a separate timing run. Only the full stage energy is available for these extra timings. No profiler identified the internal cuBLAS instruction path.

| Cache | Format | Shape | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | B* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hot | Scalar-4 | 4096 × 4096 | 2.722 | 2.693 | 2.075 | 1.729 | 1.546 | 1.221 | 0.990 | 0.798 | 7 |
| hot | Scalar-4 | 4096 × 11008 | 2.874 | 1.859 | 1.596 | 1.508 | 1.070 | 0.899 | 0.799 | 0.589 | 6 |
| hot | Scalar-4 | 11008 × 4096 | 3.539 | 3.094 | 2.031 | 1.703 | 1.345 | 1.105 | 0.992 | 0.818 | 7 |
| hot | Scalar-4 | 4096 × 14336 | 2.757 | 1.771 | 1.520 | 1.402 | 1.072 | 0.846 | 0.760 | 0.565 | 6 |
| hot | Scalar-4 | 14336 × 4096 | 3.574 | 2.441 | 2.089 | 1.395 | 1.212 | 1.068 | 0.917 | 0.809 | 7 |
| hot | W80 | 4096 × 4096 | 1.885 | 1.672 | 1.500 | 1.427 | 1.301 | 0.823 | 0.824 | 0.592 | 6 |
| hot | W80 | 4096 × 11008 | 1.832 | 1.288 | 1.406 | 1.018 | 0.959 | 0.693 | 0.700 | 0.439 | 5 |
| hot | W80 | 11008 × 4096 | 2.250 | 1.642 | 1.282 | 1.142 | 0.996 | 0.872 | 0.823 | 0.623 | 5 |
| hot | W80 | 4096 × 14336 | 1.585 | 1.236 | 1.297 | 0.997 | 0.919 | 0.665 | 0.673 | 0.413 | 4 |
| hot | W80 | 14336 × 4096 | 1.799 | 1.498 | 1.235 | 1.061 | 0.976 | 0.825 | 0.775 | 0.612 | 5 |
| hot | LUT-4 | 4096 × 4096 | 1.655 | 1.619 | 1.621 | 1.189 | 0.944 | 0.806 | 0.656 | 0.557 | 5 |
| hot | LUT-4 | 4096 × 11008 | 1.645 | 1.539 | 1.127 | 0.855 | 0.875 | 0.700 | 0.606 | 0.449 | 4 |
| hot | LUT-4 | 11008 × 4096 | 2.179 | 1.737 | 1.179 | 0.949 | 0.727 | 0.701 | 0.623 | 0.570 | 4 |
| hot | LUT-4 | 4096 × 14336 | 1.561 | 1.279 | 1.086 | 0.826 | 0.843 | 0.698 | 0.600 | 0.436 | 4 |
| hot | LUT-4 | 14336 × 4096 | 2.036 | 1.569 | 1.136 | 0.943 | 0.730 | 0.673 | 0.610 | 0.557 | 4 |
| flush | Scalar-4 | 4096 × 4096 | 2.550 | 2.571 | 2.348 | 1.964 | 1.459 | 1.213 | 1.172 | 0.917 | 8 |
| flush | Scalar-4 | 4096 × 11008 | 2.798 | 1.867 | 1.699 | 1.570 | 1.158 | 0.939 | 0.820 | 0.610 | 6 |
| flush | Scalar-4 | 11008 × 4096 | 3.316 | 2.870 | 2.220 | 1.828 | 1.443 | 1.169 | 1.082 | 0.869 | 8 |
| flush | Scalar-4 | 4096 × 14336 | 2.829 | 1.814 | 1.560 | 1.437 | 1.107 | 0.877 | 0.764 | 0.572 | 6 |
| flush | Scalar-4 | 14336 × 4096 | 3.294 | 2.699 | 2.067 | 1.624 | 1.359 | 1.172 | 1.003 | 0.835 | 8 |
| flush | W80 | 4096 × 4096 | 1.836 | 1.864 | 1.688 | 1.415 | 1.227 | 0.957 | 0.956 | 0.688 | 6 |
| flush | W80 | 4096 × 11008 | 1.906 | 1.368 | 1.446 | 1.081 | 1.004 | 0.709 | 0.734 | 0.446 | 6 |
| flush | W80 | 11008 × 4096 | 2.258 | 1.802 | 1.552 | 1.318 | 1.095 | 0.940 | 0.858 | 0.668 | 6 |
| flush | W80 | 4096 × 14336 | 1.824 | 1.300 | 1.390 | 1.036 | 0.958 | 0.667 | 0.692 | 0.415 | 5 |
| flush | W80 | 14336 × 4096 | 2.100 | 1.673 | 1.417 | 1.255 | 1.074 | 0.925 | 0.823 | 0.643 | 6 |
| flush | LUT-4 | 4096 × 4096 | 2.060 | 1.862 | 1.479 | 1.198 | 1.048 | 0.867 | 0.759 | 0.647 | 6 |
| flush | LUT-4 | 4096 × 11008 | 1.992 | 1.564 | 1.207 | 0.891 | 0.918 | 0.748 | 0.662 | 0.459 | 4 |
| flush | LUT-4 | 11008 × 4096 | 2.336 | 1.822 | 1.406 | 1.091 | 0.911 | 0.788 | 0.718 | 0.590 | 5 |
| flush | LUT-4 | 4096 × 14336 | 1.780 | 1.409 | 1.118 | 0.853 | 0.871 | 0.709 | 0.648 | 0.439 | 4 |
| flush | LUT-4 | 14336 × 4096 | 2.168 | 1.720 | 1.304 | 1.038 | 0.844 | 0.710 | 0.663 | 0.570 | 5 |

* Maximum `relative_inf` was 1.2093351e-06.
* Maximum `max_vector_l2` was 1.04227036e-06.
* Maximum `max_pointwise` was 0.00308241392.

The ordered CPU check had 0 bit differences over 75 cases. Its maximum pointwise relative error was 0.

## Real weight error and vocabulary decisions

The first error column averages 40 tiles. The remaining columns cover twelve full Qwen2.5 0.5B attention projections. Hits count agreements with the unmodified model across all interventions.

| Format | Tile error | Weight error | Output error | Cosine | Channel hits | Logit hits | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 0.090445 | 0.090408 | 0.070623 | 0.996988 | 1437 | 1517 | 1536 |
| NF4 | 0.094555 | 0.094897 | 0.071524 | 0.996978 | 1418 | 1515 | 1536 |
| RTN-INT4 | 0.115813 | 0.117902 | 0.090745 | 0.994995 | 1413 | 1510 | 1536 |
| W80 | 0.119975 | 0.119825 | 0.095013 | 0.994729 | 1417 | 1506 | 1536 |
| LUT-4 | 0.079413 | 0.079489 | 0.061075 | 0.997746 | 1443 | 1516 | 1536 |
| Mixed-4 | 0.079145 | 0.079077 | 0.060714 | 0.997754 | 1420 | 1514 | 1536 |

## Five seed cartridge exchange

Counts pool both record counts and both depths. Joint requires all hops. Cross counts joint success on programs that switch tables. Trace is the mean key inner product with the receiving frame.

| Arm | Answers | Joint | Total | Cross | Cross total | Trace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| self | 10240 | 10240 | 10240 | 5120 | 5120 | 1.00000 |
| raw | 192 | 0 | 10240 | 0 | 5120 | -0.00441 |
| fit8 | 310 | 0 | 10240 | 0 | 5120 | 0.25779 |
| fit16 | 429 | 46 | 10240 | 22 | 5120 | 0.49998 |
| fit32 | 10240 | 10240 | 10240 | 5120 | 5120 | 1.00000 |
| shared | 10240 | 10240 | 10240 | 5120 | 5120 | 1.00000 |
| shuffle | 251 | 0 | 10240 | 0 | 5120 | -0.01757 |

Each fitted transport includes anchor reads, one FP64 SVD and both memory planes. The first CUDA library call can affect the mean. Write probes are separate.

| Anchors | Encoder calls | Median µs | Mean µs | Worst residual |
| --- | ---: | ---: | ---: | ---: |
| 8 | 16 | 1603.316 | 2842.370 | 2.96e-15 |
| 16 | 32 | 1332.315 | 1374.827 | 4.76e-15 |
| 32 | 64 | 950.903 | 981.188 | 7.16e-15 |

### Early exit

Flips compare final answers against the full eight updates per hop within each arm. A preserved answer can be wrong.

| Arm | Policy | Queries | Flips | Active | Budget | Saved % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | clock | 71680 | 0 | 1359183 | 3440640 | 60.496 |
| all | l2 | 71680 | 0 | 2720205 | 3440640 | 20.939 |
| all | halt | 71680 | 11472 | 1716158 | 3440640 | 50.121 |
| all | residual | 71680 | 65992 | 771505 | 3440640 | 77.577 |
| self | clock | 10240 | 0 | 143718 | 491520 | 70.760 |
| self | l2 | 10240 | 0 | 302582 | 491520 | 38.440 |
| self | halt | 10240 | 0 | 199938 | 491520 | 59.323 |
| self | residual | 10240 | 8682 | 111732 | 491520 | 77.268 |
| raw | clock | 10240 | 0 | 243653 | 491520 | 50.429 |
| raw | l2 | 10240 | 0 | 470633 | 491520 | 4.249 |
| raw | halt | 10240 | 3545 | 283853 | 491520 | 42.250 |
| raw | residual | 10240 | 9912 | 107276 | 491520 | 78.175 |
| fit8 | clock | 10240 | 0 | 228801 | 491520 | 53.450 |
| fit8 | l2 | 10240 | 0 | 451514 | 491520 | 8.139 |
| fit8 | halt | 10240 | 2694 | 275452 | 491520 | 43.959 |
| fit8 | residual | 10240 | 9882 | 109611 | 491520 | 77.700 |
| fit16 | clock | 10240 | 0 | 205894 | 491520 | 58.111 |
| fit16 | l2 | 10240 | 0 | 415848 | 491520 | 15.396 |
| fit16 | halt | 10240 | 1926 | 256837 | 491520 | 47.746 |
| fit16 | residual | 10240 | 9844 | 108651 | 491520 | 77.895 |
| fit32 | clock | 10240 | 0 | 145414 | 491520 | 70.415 |
| fit32 | l2 | 10240 | 0 | 303318 | 491520 | 38.290 |
| fit32 | halt | 10240 | 0 | 203308 | 491520 | 58.637 |
| fit32 | residual | 10240 | 8822 | 110387 | 491520 | 77.542 |
| shared | clock | 10240 | 0 | 149731 | 491520 | 69.537 |
| shared | l2 | 10240 | 0 | 304121 | 491520 | 38.126 |
| shared | halt | 10240 | 0 | 210048 | 491520 | 57.266 |
| shared | residual | 10240 | 8946 | 116011 | 491520 | 76.398 |
| shuffle | clock | 10240 | 0 | 241972 | 491520 | 50.771 |
| shuffle | l2 | 10240 | 0 | 472189 | 491520 | 3.933 |
| shuffle | halt | 10240 | 3307 | 286722 | 491520 | 41.666 |
| shuffle | residual | 10240 | 9904 | 107837 | 491520 | 78.061 |

