# Archive of packed projections and cached decoding measurements

**Evidence status:** archived measurements, with offline numerical replay only. Checkpoint identities/revisions, exact host and toolchain details, build instructions, and the original device runner and meter were not retained in this package. These gaps prevent a fresh device replay; no independent GPU reproduction is claimed.

## Projection grid

Design B won on the geometric mean of the ratios to the faster dense API across the 50 primary cells. A scored 1.02188 and B scored 1.02640. Each method ran on all integer batches from 1 through 16. The selection and win counts use batches 1, 2, 4, 8 and 16.

The difference between A and B is under half a percent on this aggregate. The winner changes with shape. One sweep cannot resolve a stable advantage of that size. The decoder tables retain the first design alongside the selected design.

| Path | Cache | B1 µs | B1 GB/s | B1 W | B1 mJ/vector | B1 × | B4 × | First loss | Wins / 25 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | hot | 40.960–163.840 | 155.162–290.743 | 77.654–79.904 | 3.180–12.906 | 1.632–3.192 | 0.936–1.581 | 6/4/6/4/6 | 13 |
| A | flush | 43.008–160.768 | 163.843–293.538 | 78.948–79.942 | 17.928–27.076 | 1.804–3.231 | 1.042–1.485 | 6/6/6/6/6 | 15 |
| B | hot | 47.104–191.488 | 163.144–244.198 | 55.469–79.979 | 3.093–15.220 | 1.695–2.854 | 0.962–1.226 | 5/4/6/4/5 | 13 |
| B | flush | 41.984–137.280 | 212.878–254.400 | 78.966–80.048 | 17.988–26.974 | 2.463–2.814 | 1.000–1.241 | 6/5/6/4/5 | 14 |
| v1 | hot | 58.368–236.544 | 132.069–200.368 | 79.523–80.042 | 4.508–15.873 | 1.372–2.342 | 0.812–1.022 | 6/4/4/4/4 | 11 |
| v1 | flush | 50.176–198.656 | 157.258–215.073 | 79.562–79.925 | 18.454–29.570 | 1.706–2.505 | 0.861–1.134 | 6/4/5/4/5 | 13 |
| scalar | hot | 36.864–110.592 | 242.444–314.722 | 35.126–79.960 | 2.966–7.791 | 2.722–3.456 | 1.399–1.769 | 7/6/6/5/7 | 15 |
| scalar | flush | 40.960–132.096 | 218.200–285.890 | 79.178–79.820 | 17.784–23.976 | 2.525–3.329 | 1.475–1.989 | 8/6/8/6/8 | 15 |
| gemm | hot | 100.352–368.640 | 318.678–360.767 | 19.681–63.684 | 3.069–21.660 | 0.931–1.000 | 0.937–0.975 |  | 0 |
| gemm | flush | 107.520–347.136 | 312.229–346.598 | 79.425–79.942 | 22.831–42.097 | 0.962–1.000 | 0.993–1.000 |  | 0 |
| linear | hot | 103.424–343.232 | 277.024–361.905 | 79.207–79.863 | 7.939–27.548 | 0.862–1.000 | 1.000–1.000 |  | 0 |
| linear | flush | 103.424–344.064 | 322.687–346.598 | 79.219–79.867 | 22.865–41.817 | 0.996–1.000 | 0.978–1.000 |  | 0 |

For design B at B1, 2/5 hot shapes and 4/5 flush shapes reached 220 GB/s and 0/5 reached 280. Hot speed reached 2.2× on 2/5 and 3× on 0/5. At B4, 2/5 reached 1.15×.

Each range spans five shapes. First loss means the smallest measured batch at which the method tied or lost to the faster dense API. A later win can occur. The shape order is 4096 × 4096, 4096 × 11008, 11008 × 4096, 4096 × 14336 and 14336 × 4096, in output by input order.

A warp processes one output row. Each lane loads 32 codes in a 128 bit transaction. A uses a 1,024 byte table of half precision pairs for scalar bytes and a second table for polar pairs. B shuffles the scalar levels from lanes 0 through 15. Incomplete warps supply zero contributions for unused lanes while keeping all sources available. Both designs accumulate in single precision.

The earlier lookup path uses a shared scalar table and global polar pairs. All three lookup paths use the same rounded panel entries. The scalar timing path fits the unrotated scalar levels alone. The dense paths use half precision weights reconstructed from the adaptive packet. The direct matrix API uses single precision accumulation. The other path invokes the framework linear operator.

The fixture repeats 64 rows and tiles a seeded 512 column Gaussian block across the input width. Activations use independent half precision normal draws. A separate CPU loop follows the lane order and reduction tree.

For the four timed packed projection paths (scalar, v1, A and B), each compared output bit matched the lane-ordered CPU reference in the recorded grid. This is not a bitwise comparison to FP16 GEMM/linear and does not establish bitwise parity for the NF4 decoder modes. Maximum per-vector relative errors against double precision reconstruction and accumulation were 5.19476912e-07 in L2 and 8.77204141e-07 in the infinity norm. The precision gate applies to packed outputs before the half precision cast.

Times are medians of 96 device event pairs after 20 warmups. The input transform is timed. A 32 MiB read and write pass precedes each flushed observation on a device with 4 MiB of last level cache. Event time excludes eviction. Energy includes eviction. Effective bandwidth counts the payload, group headers, input and output once. Internal reads, workspace and cache traffic can differ.

The final build used 42 and 40 registers per thread at B1 for A and B, then 94 and 64 at B16. Neither spilled. Performance counter access failed with code 35 at B1 and B4. Timings do not distinguish instruction latency, shared memory conflicts or memory stalls. The first sweep stalled on a partial warp. Its data were discarded and the corrected grid ran in five separate processes.

## Decoder quality

| Arm | PPL | KL | Top 1 % | Top 5 % | Hit % | Weights B | Aux B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 8.2069911 | 0.0000000 | 100.00000 | 100.00000 | 100.00000 | 3087428608 | 0 |
| LUT v2 | 8.7214247 | 0.0664485 | 89.20898 | 86.58203 | 99.46289 | 1163078656 | 44096 |
| NF4 | 8.6431492 | 0.0735265 | 87.64648 | 85.32715 | 99.41406 | 1163078656 | 42048 |
| Uniform | 9.1983554 | 0.1284851 | 82.91016 | 80.41504 | 98.68164 | 1163078656 | 42048 |
| LUT A | 8.7214247 | 0.0664485 | 89.20898 | 86.58203 | 99.46289 | 1163078656 | 44096 |
| NF4 A | 8.6431492 | 0.0735265 | 87.64648 | 85.32715 | 99.41406 | 1163078656 | 42048 |

Eight disjoint 512 input token blocks predict 4,096 next tokens with a fresh context per block. The text covers river measurements, approximation, streaming statistics and interval search. It was written separately from the fitting fixtures. Training set membership is unknown. No chat template, padding or added special tokens enter the score.

The decoder uses 28 blocks, a width of 1,536, 12 query heads, two key and value heads and a tied vocabulary matrix. Both the input embedding and vocabulary projection stay in FP16. Packed runs replace all 196 query, key, value, output, gate, up and down matrices. Biases and normalisation weights stay in FP16.

The weights column counts the tied matrix once. Aux counts the shared tables and signs in bytes.

Each group has 64 weights and a 16 bit header for a total of 4.25 bits per weight. Adaptive fitting chooses scalar or polar coding with or without a signed Walsh transform. Three gain updates precede final assignment.

NF4 uses the standard 16 levels and an absolute maximum scale. Its scalar lookup retains full single precision levels. Uniform uses signed integers from −7 to 7 and a maximum divided by seven. Scales in these two baselines use half precision.

Perplexity exponentiates mean negative log likelihood. KL averages the full vocabulary divergence from the dense teacher in nats. Log probabilities are computed in double precision. Top 1 compares argmax tokens. Top 5 divides the total intersection count by 20,480. Hit measures teacher winners inside the candidate top five.

## Greedy generation

Design B beat the dense graph at batch one by 33% to 36% and lost about 4% at batch four. Eager B lost all four cases. Design A gave higher graph throughput on all four prompts and the same greedy tokens as B. For this decoder, A is the stronger graph choice despite B winning the projection aggregate. NF4 and uniform are both faster and more energy-efficient than LUT B in all four graph-replay cells; the quality comparison is not a speed win over those baselines.

At batch one and prompt length 128, B spent 10.03 ms of an instrumented eager step on transformer projections and 4.12 ms on attention and cache operations. The complete replayed step took about 8.59 ms. Eager event intervals include time waiting for work. They cannot be interpreted as pure kernel durations.

| Arm | Mode | B | Prompt | Wall t/s | Event t/s | mJ/t | t/J | Speed × | t/J × | Proj % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | eager | 1 | 128 | 78.34 | 78.34 | 948.96 | 1.054 | 1.000 | 1.000 | 61.2 |
| FP16 | graph | 1 | 128 | 85.58 | 85.58 | 893.53 | 1.119 | 1.000 | 1.000 |  |
| FP16 | eager | 1 | 512 | 73.84 | 73.85 | 1055.45 | 0.947 | 1.000 | 1.000 | 55.6 |
| FP16 | graph | 1 | 512 | 80.08 | 80.09 | 993.55 | 1.006 | 1.000 | 1.000 |  |
| FP16 | eager | 4 | 128 | 286.67 | 286.69 | 273.18 | 3.661 | 1.000 | 1.000 | 64.1 |
| FP16 | graph | 4 | 128 | 311.01 | 311.03 | 254.11 | 3.935 | 1.000 | 1.000 |  |
| FP16 | eager | 4 | 512 | 269.37 | 269.39 | 289.34 | 3.456 | 1.000 | 1.000 | 61.3 |
| FP16 | graph | 4 | 512 | 290.84 | 290.85 | 273.86 | 3.652 | 1.000 | 1.000 |  |
| LUT v2 | eager | 1 | 128 | 63.27 | 63.27 | 1135.05 | 0.881 | 0.808 | 0.836 | 52.5 |
| LUT v2 | graph | 1 | 128 | 116.45 | 116.46 | 575.02 | 1.739 | 1.361 | 1.554 |  |
| LUT v2 | eager | 1 | 512 | 59.36 | 59.36 | 1253.01 | 0.798 | 0.804 | 0.842 | 48.2 |
| LUT v2 | graph | 1 | 512 | 106.51 | 106.52 | 658.47 | 1.519 | 1.330 | 1.509 |  |
| LUT v2 | eager | 4 | 128 | 252.51 | 252.52 | 307.04 | 3.257 | 0.881 | 0.890 | 58.1 |
| LUT v2 | graph | 4 | 128 | 298.53 | 298.55 | 260.09 | 3.845 | 0.960 | 0.977 |  |
| LUT v2 | eager | 4 | 512 | 249.17 | 249.18 | 315.12 | 3.173 | 0.925 | 0.918 | 55.3 |
| LUT v2 | graph | 4 | 512 | 278.61 | 278.62 | 285.91 | 3.498 | 0.958 | 0.958 |  |
| NF4 | eager | 1 | 128 | 56.85 | 56.86 | 1172.24 | 0.853 | 0.726 | 0.810 | 49.7 |
| NF4 | graph | 1 | 128 | 137.58 | 137.59 | 445.52 | 2.245 | 1.608 | 2.006 |  |
| NF4 | eager | 1 | 512 | 58.74 | 58.74 | 1203.30 | 0.831 | 0.795 | 0.877 | 46.7 |
| NF4 | graph | 1 | 512 | 124.74 | 124.75 | 500.09 | 2.000 | 1.558 | 1.987 |  |
| NF4 | eager | 4 | 128 | 227.25 | 227.26 | 331.54 | 3.016 | 0.793 | 0.824 | 56.7 |
| NF4 | graph | 4 | 128 | 364.09 | 364.11 | 207.65 | 4.816 | 1.171 | 1.224 |  |
| NF4 | eager | 4 | 512 | 234.05 | 234.06 | 324.95 | 3.077 | 0.869 | 0.890 | 52.0 |
| NF4 | graph | 4 | 512 | 336.40 | 336.42 | 228.62 | 4.374 | 1.157 | 1.198 |  |
| Uniform | eager | 1 | 128 | 62.05 | 62.06 | 1098.12 | 0.911 | 0.792 | 0.864 | 50.6 |
| Uniform | graph | 1 | 128 | 137.58 | 137.59 | 439.95 | 2.273 | 1.608 | 2.031 |  |
| Uniform | eager | 1 | 512 | 61.55 | 61.55 | 1130.17 | 0.885 | 0.834 | 0.934 | 46.8 |
| Uniform | graph | 1 | 512 | 124.33 | 124.34 | 493.06 | 2.028 | 1.553 | 2.015 |  |
| Uniform | eager | 4 | 128 | 224.06 | 224.06 | 328.43 | 3.045 | 0.782 | 0.832 | 56.1 |
| Uniform | graph | 4 | 128 | 379.42 | 379.44 | 193.40 | 5.171 | 1.220 | 1.314 |  |
| Uniform | eager | 4 | 512 | 233.58 | 233.59 | 315.66 | 3.168 | 0.867 | 0.917 | 52.4 |
| Uniform | graph | 4 | 512 | 348.91 | 348.93 | 216.35 | 4.622 | 1.200 | 1.266 |  |
| LUT A | eager | 1 | 128 | 50.63 | 50.63 | 1258.63 | 0.795 | 0.646 | 0.754 | 50.5 |
| LUT A | graph | 1 | 128 | 132.93 | 132.94 | 435.90 | 2.294 | 1.553 | 2.050 |  |
| LUT A | eager | 1 | 512 | 57.48 | 57.48 | 1227.43 | 0.815 | 0.778 | 0.860 | 48.0 |
| LUT A | graph | 1 | 512 | 121.03 | 121.04 | 525.88 | 1.902 | 1.511 | 1.889 |  |
| LUT A | eager | 4 | 128 | 222.94 | 222.95 | 343.95 | 2.907 | 0.778 | 0.794 | 57.8 |
| LUT A | graph | 4 | 128 | 330.66 | 330.68 | 231.50 | 4.320 | 1.063 | 1.098 |  |
| LUT A | eager | 4 | 512 | 210.71 | 210.72 | 361.88 | 2.763 | 0.782 | 0.800 | 54.7 |
| LUT A | graph | 4 | 512 | 305.55 | 305.56 | 251.74 | 3.972 | 1.051 | 1.088 |  |
| NF4 A | eager | 1 | 128 | 63.55 | 63.55 | 1099.35 | 0.910 | 0.811 | 0.863 | 51.6 |
| NF4 A | graph | 1 | 128 | 133.27 | 133.28 | 470.88 | 2.124 | 1.557 | 1.898 |  |
| NF4 A | eager | 1 | 512 | 61.17 | 61.17 | 1190.61 | 0.840 | 0.828 | 0.886 | 47.8 |
| NF4 A | graph | 1 | 512 | 120.81 | 120.82 | 535.32 | 1.868 | 1.509 | 1.856 |  |
| NF4 A | eager | 4 | 128 | 251.54 | 251.55 | 306.16 | 3.266 | 0.877 | 0.892 | 56.3 |
| NF4 A | graph | 4 | 128 | 365.10 | 365.11 | 209.29 | 4.778 | 1.174 | 1.214 |  |
| NF4 A | eager | 4 | 512 | 250.92 | 250.93 | 310.37 | 3.222 | 0.931 | 0.932 | 52.5 |
| NF4 A | graph | 4 | 512 | 335.92 | 335.93 | 228.26 | 4.381 | 1.155 | 1.200 |  |

Each run produces 64 new tokens per sequence with a real key and value cache. The prefix through the penultimate prompt token is outside the window. The last prompt token starts the timed loop. The loop records every output on the device and synchronises at the end. Rates count tokens across all sequences. Both speed and efficiency ratios use the same batch, prompt length and execution mode in FP16.

The cache reserves 28 × 2 × B × 2 × (prompt + 64) × 128 half values. It uses 5.25, 15.75, 21 and 63 MiB for the four cases in table order. The decode file includes exact byte counts, event milliseconds per token, wall time, power and energy, board memory and sequence digests. Eager and graph runs produced identical token sequences within each arm.

Projection shares come from four extra eager steps with device events around the seven projections in each block. Attention includes rotary encoding and cache updates. Other time includes normalisation, activation functions, residuals, token selection and launch gaps. The vocabulary head is separate.

Host submission overlaps device execution. The graph comparison measures the combined cost of replay and reduced dispatch, without assigning that difference entirely to the interpreter.

## Streaming fidelity

| Family | Count | Adaptive W | Adaptive Y | Cosine | v3 Y | NF4 Y | Uniform Y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adapter | 18 | 0.079630 | 0.080015 | 0.994772 | 0.089898 | 0.099257 | 0.127020 |
| full_attention | 12 | 0.079525 | 0.074174 | 0.997087 | 0.084063 | 0.091011 | 0.114414 |
| head | 1 | 0.079411 | 0.074146 | 0.997082 | 0.084079 | 0.088974 | 0.108275 |
| linear_attention | 21 | 0.079307 | 0.062402 | 0.997699 | 0.071240 | 0.074100 | 0.090227 |
| loop | 7 | 0.080152 | 0.082085 | 0.994067 | 0.092811 | 0.111805 | 0.150768 |
| mlp | 6 | 0.079236 | 0.079339 | 0.996841 | 0.090881 | 0.092181 | 0.111671 |
| all | 65 | 0.079523 | 0.073316 | 0.996296 | 0.083108 | 0.090147 | 0.113658 |

The larger checkpoint has 52 blocks with full attention, linear attention and feedforward layers. A 24 block recurrent region sits between 14 input and 14 output blocks. The sample takes the first, middle and last occurrence of each projection family, including adapters, and adds global loop matrices and the vocabulary head. Matrices stream in 128 row slices.

W and Y give relative Frobenius error in weights and outputs. Cosine averages over 128 input vectors, then over matrices. Each matrix has equal weight.

The input bank comes from normalised token embeddings of this checkpoint. Orthogonal row mixing preserves the uncentred second moment. Narrow inputs crop columns. Wide inputs concatenate shifted copies. These inputs approximate activation statistics. They cannot establish fidelity under recurrent decoding.

Adaptive coding had the lowest output error on 64 of 65 matrices. For the last adapter gate, NF4 reached 0.085495 against 0.087539 for adaptive coding. The blueprint records this exception and keeps embeddings, the head and small nonprojection parameters at source precision. The v3 reference uses rotated scalar groups with a half precision gain.

## Exit tests

| Rule | Fit flips / 512 | Test flips / 512 | Blocks skipped | Saved % |
| --- | --- | --- | --- | --- |
| oracle | 0 | 0 | 0 | 0.000000 |
| calibrated | 0 | 0 | 0 | 0.000000 |
| residual | 0 | 5 | 15 | 0.104632 |
| entropy | 0 | 8 | 504 | 3.515625 |

The first four prompts supply calibration and the last four supply evaluation. Each has 128 positions. The vocabulary head follows final normalisation at each block. The oracle requires the current top two margin to exceed twice the maximum absolute change to the final logits. This certificate uses the complete forward pass. Zero flips with zero blocks skipped provides no acceleration.

The calibrated rule multiplies relative residual norm by the largest observed ratio of logit drift to residual norm at that layer on calibration prompts. The residual and entropy rules require values strictly below the smallest calibration error value at that layer. All three are empirical. Every rule falls back to the final block. Savings divide skipped blocks by 14,336 possible blocks on the test split.

## Retrieval under a change of basis

| Alignment | Probes | Top 1 of 640 | Top 5 of 640 |
| --- | --- | --- | --- |
| self | 0 | 640 | 640 |
| raw | 0 | 4 | 19 |
| shared | 0 | 640 | 640 |
| shuffle | 0 | 6 | 31 |
| fit | 16 | 37 | 130 |
| fit | 32 | 61 | 176 |
| fit | 64 | 86 | 226 |
| fit | 128 | 158 | 311 |
| fit | 256 | 398 | 580 |
| fit | 512 | 627 | 640 |
| fit | 1024 | 640 | 640 |
| fit | 1536 | 640 | 640 |

The final block supplied 4,096 residual vectors of width 1,536. The uncentred spectrum gives a participation ratio of 2.776 and needs 894 directions for 99% of squared singular value mass. After centring the values are 20.216 and 1,120. Both complete spectra are in the results.

Each of five random orthogonal transforms acts on the same 128 keys. Keys come from distinct token identities in positions 2048 through 4095. Cosine retrieval returns their associated indices. Queries use the same states after transformation. The test isolates alignment and does not assess paraphrase retrieval.

The paired probes occupy the first N positions. With noiseless orthogonal data, sign corrected complete QR bases give a zero residual Procrustes solution. Each probe count has a fresh completion. The unconstrained complement makes the small sample solution nonunique.

The shared frame assumes both peers know corresponding axes, including transport through the transform. Its zero probe count assumes prior coordination.

The first tested count with perfect top one retrieval was 1,024. At 512, all keys reached the top five but 13 missed the first position. The dominant direction alone says little about exact retrieval. The experiment leaves the interval between 512 and 1,024 unresolved.

## Measurement limits

Stage records include setup, fitting and cleanup. Each decoder stage also builds its dense teacher. The decode windows isolate generation. Board power excludes the processor and system memory.

Time weighted midpoint integration uses the board sensor at a requested 10 ms polling interval. Sensor averaging and warmup can bias short windows, especially the first method. Primary projection energy windows last at least 620 ms, with 120 ms for intermediate batches. Each decode cell has one timed sequence.

The power traces support independent integration. Stage units count measured vectors for projections, generated tokens for decoding, matrix and codec input vectors for fidelity, and input positions for hidden state analysis. Only generation windows measure decode efficiency. Board peaks are sampled, while the allocator reports its own high water mark in bytes.

| Stage | s | W | Wh | Peak MiB | Exit B | Exit MiB |
| --- | --- | --- | --- | --- | --- | --- |
| adaptive | 28.441 | 70.659 | 0.558215 | 3237 | 0 | 2 |
| adaptive_B | 27.452 | 71.551 | 0.545613 | 3237 | 0 | 2 |
| audit | 8.645 | 57.358 | 0.137743 | 419 | 0 | 2 |
| fp16 | 12.066 | 61.440 | 0.205925 | 3577 | 0 | 2 |
| grid0 | 61.104 | 78.680 | 1.335461 | 327 | 0 | 2 |
| grid1 | 67.346 | 78.201 | 1.462921 | 395 | 0 | 2 |
| grid2 | 65.225 | 78.786 | 1.427449 | 395 | 0 | 2 |
| grid3 | 70.050 | 78.659 | 1.530571 | 435 | 0 | 2 |
| grid4 | 67.605 | 78.870 | 1.481116 | 437 | 0 | 2 |
| nf4 | 22.125 | 67.958 | 0.417667 | 3237 | 0 | 2 |
| nf4_B | 23.319 | 68.788 | 0.445577 | 3237 | 0 | 2 |
| states | 17.800 | 38.354 | 0.189643 | 3291 | 0 | 2 |
| uniform | 23.479 | 67.433 | 0.439799 | 3237 | 0 | 2 |

The unmarked adaptive and NF4 stages use A. The suffix B identifies the selected path. Numbered stages follow the shape order above, starting at zero. The two exit columns report live allocator bytes before process exit and board memory after exit. The interrupted trial left 2 MiB on the board. Its allocator reading and full power trace are unavailable.
