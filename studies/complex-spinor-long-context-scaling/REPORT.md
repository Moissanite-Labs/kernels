# Complex spinor long-context scaling on an RTX 3080 Laptop GPU

**No all-metric crossover through T = 8,192 bytes. Gates G1 and G4 pass; G2, G3, G5 and G6 fail.**

At T = 8,192 the complex spinor arm C trained at **19.994 vs 32.898 ms/step** against Flash SDPA arm A (1.65x faster) and delivered **6,111 vs 3,449 training tok/J** (1.77x) on board-level NVML energy.

Its WikiText-2 test NLL was **1.94695 vs 2.34370 nats/byte**, a mean paired gap of -0.39675 with 12/12 seed wins across T = 1024 to 8192. Its **44,032 B** cache was **765x smaller** than A's **33,681,408 B**.

The real diagonal arm R led raw training speed and energy at **16.656 ms/step** and **7,951 tok/J**.

A kept the lead on peak training allocation (**339.50 vs 546.99 MiB**) and eager B=1 pooled decode latency (**1.358 vs 1.622 ms/byte**).

At T = 4,096 (32x mod-32 phase extrapolation) the complex phase separated cleanly from real decay: exact cached counts out of 768 were H 700, C 652, R 128 and A 0.

All dense cores collapsed on distance-4,000 verbatim key-value retrieval (A 8, C 9, R 7, H 26 out of 384), which motivates CUDA-Graphed batched decode, activation checkpointing and a separate deterministic external memory layer.

[Explore the curves by seed](SCALING.html) · [Preregistration](PREREGISTRATION.json) · [All decisions and paired differences](VERDICTS.json)

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 | PASS | All four complex outputs below 1e-5 in relative infinity norm, no spills. |
| G2 | FAIL | C and H both cross on time and board efficiency at 2,048. Neither beats A on peak allocation. |
| G3 | FAIL | C and H have smaller caches throughout. A wins every latency pair against both at 8,192. |
| G4 | PASS | C, R and H each win all 9 primary test NLL pairs vs A and all 3 at 8,192. |
| G5 | FAIL | H misses both 95% thresholds. At distance 4,000 it retrieved 26 of 384 answers. |
| G6 | FAIL | C beats R in 9/9 primary phase comparisons and 7/9 primary Wiki pairs. The gate requires both sweeps. |

## What crossed

Each entry is the **smallest measured T** with strict paired wins on **all three seeds there and at every larger T**. CH requires both C and H. Train 3 combines step time, memory and training efficiency. Decode 3 combines latency, cache capacity and decode efficiency.

A tie loses the gate. The grid gives no continuous crossing estimate. "None" means no qualifying suffix of the grid exists. The last column combines all six systems metrics and test NLL.

Requiring strict wins on phase and all three retrieval distances also has no qualifying H suffix on the primary grid.

| vs A | Time | MiB | Train tok/J | Train 3 | Decode time | Bytes | Decode tok/J | Decode 3 | NLL | All 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C | 2048 | none | 2048 | none | none | 1024 | none | none | 1024 | none |
| R | 1024 | none | 1024 | none | none | 1024 | none | none | 1024 | none |
| H | 2048 | none | 2048 | none | none | 1024 | none | none | 1024 | none |
| CH | 2048 | none | 2048 | none | none | 1024 | none | none | 1024 | none |

### Measured scaling

| T | Arm | B | Train ms/step | Peak MiB | Train tok/J | Decode ms/tok | Cache B | Decode tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | A | 8 | 17.893 | 334.25 | 7,200 | 1.334 | 4,321,280 | 11.23 |
| 1024 | C | 8 | 19.829 | 541.75 | 6,218 | 1.569 | 44,032 | 9.52 |
| 1024 | R | 8 | 16.616 | 477.75 | 7,725 | 1.394 | 44,032 | 10.67 |
| 1024 | H | 8 | 19.263 | 491.88 | 6,431 | 1.678 | 502,528 | 8.96 |
| 2048 | A | 4 | 20.215 | 335.00 | 6,029 | 1.257 | 8,515,584 | 11.50 |
| 2048 | C | 4 | 19.907 | 542.49 | 6,254 | 1.544 | 44,032 | 11.65 |
| 2048 | R | 4 | 16.767 | 478.49 | 7,832 | 1.237 | 44,032 | 12.86 |
| 2048 | H | 4 | 19.516 | 492.62 | 6,312 | 1.521 | 764,672 | 9.83 |
| 4096 | A | 2 | 24.619 | 336.50 | 4,827 | 1.260 | 16,904,192 | 11.40 |
| 4096 | C | 2 | 20.001 | 543.99 | 6,141 | 1.437 | 44,032 | 10.64 |
| 4096 | R | 2 | 16.742 | 479.99 | 7,856 | 1.344 | 44,032 | 11.76 |
| 4096 | H | 2 | 20.085 | 494.12 | 6,292 | 1.504 | 1,288,960 | 11.28 |
| 8192 | A | 1 | 32.898 | 339.50 | 3,449 | 1.358 | 33,681,408 | 10.40 |
| 8192 | C | 1 | 19.994 | 546.99 | 6,111 | 1.622 | 44,032 | 9.65 |
| 8192 | R | 1 | 16.656 | 482.99 | 7,951 | 1.415 | 44,032 | 11.22 |
| 8192 | H | 1 | 20.659 | 497.12 | 6,004 | 1.784 | 2,337,536 | 9.92 |

Time per step or token is total seconds divided by total work, converted to milliseconds. Efficiency is total tokens divided by total joules. Peak MiB is the seed mean of per-run peak live CUDA allocations.

These aggregates aid comparison. Decisions use the underlying seed pairs, without rounding. [Training](TRAIN_SCALING.csv) and [decode](DECODE_SCALING.csv) include duration, tokens, samples, joules, average W, J/token, tok/J and Wh per timed run.

- **R was the fastest training arm at every T on the three-seed mean.** The complex mixer incurs extra FP32 operations and saved tensors. No operator timing breakdown was collected.

- **No OOM at any tested length.** Allocated training memory stayed nearly flat under fixed tokens per update. All arms also hold resident evaluation windows whose size grows with T. Peak allocation excludes CUDA context and allocator reserve.

- **Decode is batch one with host dispatch.** A reads an increasingly large KV prefix, yet wins at 8,192 against C and H on all latency pairs. This applies to these eager implementations and does not establish a hardware limit.

- Cached and full first-token argmax agreed in 48/48 cases. Maximum absolute first-logit difference was 0.03125. The final timed repetition matched the warm-up byte stream in every cell. No claim of bitwise identity between parallel and incremental execution is made.

## WikiText-2 final next-byte test loss

| T | A | C | R | H | C-A | R-A | H-A | C-R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 2.11062 | 1.83628 | 1.84175 | 1.84243 | -0.27434 | -0.26887 | -0.26819 | -0.00548 |
| 2048 | 2.18994 | 1.87673 | 1.87403 | 1.87595 | -0.31321 | -0.31591 | -0.31399 | +0.00270 |
| 4096 | 2.25444 | 1.90969 | 1.92013 | 1.91839 | -0.34475 | -0.33430 | -0.33605 | -0.01044 |
| 8192 | 2.34370 | 1.94695 | 1.95639 | 1.95630 | -0.39675 | -0.38731 | -0.38741 | -0.00944 |

C's average gap versus A widened across this grid from -0.27434 to -0.39675 nats/byte. Each point fits a fresh model on a new random window sample with fixed training tokens.

The curve mixes changes in T, batch size, sampled text and optimization. It cannot isolate the benefit of extending a fixed checkpoint's context. These are 64 sampled windows per seed, with possible overlap. The test set was never used to select a checkpoint.

### Paired NLL differences

Differences are first arm minus second arm. Lower is favorable. Seeds, in the displayed order, are the units of comparison. Each p is the descriptive exact one-sided sign-test tail after dropping ties. Even 3/3 wins give p = 0.125. Lengths share seeds and synthetic prefixes, so pooling them into an independent-sample significance test would be misleading. No multiplicity-adjusted discovery is claimed.

| T | Pair | 24017 | 24043 | 24089 | Wins | p (lower) |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | C-A | -0.25483 | -0.32157 | -0.24663 | 3 | 0.125 |
| 1024 | H-A | -0.24669 | -0.32016 | -0.23772 | 3 | 0.125 |
| 1024 | R-A | -0.25391 | -0.31932 | -0.23338 | 3 | 0.125 |
| 1024 | C-R | -0.00092 | -0.00226 | -0.01325 | 3 | 0.125 |
| 2048 | C-A | -0.27755 | -0.34398 | -0.31810 | 3 | 0.125 |
| 2048 | H-A | -0.28887 | -0.34272 | -0.31039 | 3 | 0.125 |
| 2048 | R-A | -0.27914 | -0.34145 | -0.32714 | 3 | 0.125 |
| 2048 | C-R | +0.00159 | -0.00253 | +0.00905 | 1 | 0.875 |
| 4096 | C-A | -0.34007 | -0.34130 | -0.35287 | 3 | 0.125 |
| 4096 | H-A | -0.33454 | -0.32676 | -0.34685 | 3 | 0.125 |
| 4096 | R-A | -0.33056 | -0.32335 | -0.34900 | 3 | 0.125 |
| 4096 | C-R | -0.00952 | -0.01794 | -0.00387 | 3 | 0.125 |
| 8192 | C-A | -0.40137 | -0.43019 | -0.35870 | 3 | 0.125 |
| 8192 | H-A | -0.39964 | -0.41848 | -0.34410 | 3 | 0.125 |
| 8192 | R-A | -0.39168 | -0.41703 | -0.35323 | 3 | 0.125 |
| 8192 | C-R | -0.00969 | -0.01316 | -0.00546 | 3 | 0.125 |

C wins 10/12 Wiki pairs vs R, including 7/9 at the primary lengths. At 2,048 the sign changes. G6 is a failure to establish uniform superiority. It does not prove equivalence or absence of a phase effect. [Validation and test means](WIKITEXT_NLL.csv) use nats per byte.

## Phase composition and associative retrieval

These two tasks **share one set of trained weights** per arm and seed. WikiText uses a separate fit. No arm was jointly trained on all three tasks. Every synthetic update used 32 phase rows and 32 associative rows of length 128. The objective sums two mean cross-entropies, one on all phase successors and one on eight query answers per associative row. There were 512 updates per arm and seed.

### Eight odd mod-32 increments

We enumerate every initial phase 0 through 31 with each odd increment 1 through 15. The model sees the first two symbols, then predicts x2 through xT by feeding back its own argmax. One error loses the trajectory. The parallel diagnostic supplies the true preceding tokens and counts sequences without a wrong prediction after the ambiguous first target. Parallel 8,192 is an extension only.

| T | Arm | Cached by seed | Cached exact | Parallel exact | Teacher NLL |
| --- | --- | --- | --- | --- | --- |
| 1024 | A | 0 / 0 / 0 | 0/768 | 0/768 | 0.74139 |
| 1024 | C | 183 / 213 / 256 | 652/768 | 652/768 | 0.02058 |
| 1024 | R | 96 / 128 / 170 | 394/768 | 394/768 | 0.03123 |
| 1024 | H | 246 / 218 / 250 | 714/768 | 715/768 | 0.00165 |
| 2048 | A | 0 / 0 / 0 | 0/768 | 0/768 | 1.22669 |
| 2048 | C | 183 / 213 / 256 | 652/768 | 652/768 | 0.02240 |
| 2048 | R | 64 / 0 / 160 | 224/768 | 224/768 | 0.08187 |
| 2048 | H | 245 / 218 / 241 | 704/768 | 704/768 | 0.00199 |
| 4096 | A | 0 / 0 / 0 | 0/768 | 0/768 | 1.80763 |
| 4096 | C | 183 / 213 / 256 | 652/768 | 652/768 | 0.02342 |
| 4096 | R | 0 / 0 / 128 | 128/768 | 128/768 | 0.16202 |
| 4096 | H | 243 / 218 / 239 | 700/768 | 701/768 | 0.00214 |
| 8192 | A | none | none | 0/768 | 2.42292 |
| 8192 | C | none | none | 652/768 | 0.02494 |
| 8192 | R | none | none | 96/768 | 0.24937 |
| 8192 | H | none | none | 697/768 | 0.00224 |

C beat R on exact cached trajectories in **9/9** primary pairs. At 4,096 the three per-seed gains were 183, 213 and 128 sequences out of 256. R fell from 394 to 128 pooled exact sequences across the primary grid. H led the pooled phase scores but had lower counts than C on seed 24089. A failed every complete continuation, even though many individual teacher-forced predictions were correct.

The gate needs at least 244/256 at **every** primary endpoint and seed. [Exact and teacher-forced counts](EXTRAPOLATION.csv) include per-seed errors. The grid tests longer sequences of familiar periods, with no held-out frequency.

| T | Pair | 24017 | 24043 | 24089 | Wins | Ties | p (higher) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | C-A | 183 | 213 | 256 | 3 | 0 | 0.125 |
| 1024 | R-A | 96 | 128 | 170 | 3 | 0 | 0.125 |
| 1024 | H-A | 246 | 218 | 250 | 3 | 0 | 0.125 |
| 1024 | C-R | 87 | 85 | 86 | 3 | 0 | 0.125 |
| 2048 | C-A | 183 | 213 | 256 | 3 | 0 | 0.125 |
| 2048 | R-A | 64 | 0 | 160 | 2 | 1 | 0.250 |
| 2048 | H-A | 245 | 218 | 241 | 3 | 0 | 0.125 |
| 2048 | C-R | 119 | 213 | 96 | 3 | 0 | 0.125 |
| 4096 | C-A | 183 | 213 | 256 | 3 | 0 | 0.125 |
| 4096 | R-A | 0 | 0 | 128 | 1 | 2 | 0.500 |
| 4096 | H-A | 243 | 218 | 239 | 3 | 0 | 0.125 |
| 4096 | C-R | 183 | 213 | 128 | 3 | 0 | 0.125 |

### One-byte associative needle, seven distractors

| T | Arm | 64 | T/2 | T-96 | Far accuracy | Both right | Changed guess |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | A | 64 | 39 | 30 | 7.81% | 0 | 43 |
| 1024 | C | 9 | 5 | 10 | 2.60% | 0 | 0 |
| 1024 | R | 8 | 6 | 7 | 1.82% | 0 | 1 |
| 1024 | H | 79 | 23 | 18 | 4.69% | 2 | 19 |
| 2048 | A | 96 | 58 | 44 | 11.46% | 3 | 42 |
| 2048 | C | 7 | 8 | 10 | 2.60% | 0 | 0 |
| 2048 | R | 3 | 9 | 8 | 2.08% | 0 | 0 |
| 2048 | H | 76 | 10 | 27 | 7.03% | 1 | 29 |
| 4096 | A | 128 | 19 | 8 | 2.08% | 0 | 11 |
| 4096 | C | 6 | 6 | 9 | 2.34% | 0 | 0 |
| 4096 | R | 5 | 6 | 7 | 1.82% | 0 | 0 |
| 4096 | H | 97 | 36 | 26 | 6.77% | 1 | 25 |
| 8192 | A | 119 | 6 | 4 | 1.04% | 0 | 21 |
| 8192 | C | 8 | 5 | 2 | 0.52% | 0 | 0 |
| 8192 | R | 7 | 2 | 2 | 0.52% | 0 | 0 |
| 8192 | H | 75 | 29 | 15 | 3.91% | 0 | 15 |

Each distance column gives **correct out of 384**. Far distances are 928, 1,952, 4,000 and 8,096 respectively. At each distance and seed, 64 base prompts have a paired variant changing just the queried value. The last two columns count pairs out of **192** at the far distance for which both variants were right or the prediction changed. A model ignoring the changed byte cannot get both variants right.

At distance 4,000, H beat C on all three seeds with **9 vs 6, 8 vs 1, and 9 vs 2** correct out of 128. Yet H solved both variants just **once in 192 pairs**. C never changed its predicted byte in any of the 768 far pairs across the four lengths. No arm reached the 122/128 per-seed gate even at distance 64.

Training uses independent uniform filler bytes 128-255, eight distinct keys from 32-47 and independent values from 64-127 in random disjoint slots. The last eight positions contain all query keys in shuffled order.

The distance d counts from the stored value to the final query key. Scoring takes the exact argmax over all 256 output bytes. Guessing uniformly over the value alphabet gives 1/64, or six expected successes in 384 trials.

The task tests a single verbatim value byte with a structured alphabet. It combines a changed query layout with length extrapolation far beyond the 128-byte training context. Any low score can reflect inadequate learning of the lookup rule, the changed layout, length, or a bottleneck in the mixer. This cannot by itself prove an intrinsic fixed-state ceiling. See [every distance and seed](NEEDLE_RECALL.csv).

## Kernel replay and numerical limits

| T | Delays | Forward | dV | dW | Ring | Max abs scan-ring |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 1,2 | 4.235e-07 | 6.310e-07 | 6.239e-07 | 1.037e-06 | 7.093e-06 |
| 4096 | 4,8 | 3.167e-07 | 2.205e-07 | 3.038e-07 | 5.507e-07 | 3.219e-06 |
| 4096 | 16,32 | 2.039e-07 | 2.043e-07 | 2.287e-07 | 5.004e-07 | 1.431e-06 |
| 4096 | 1,1 | 3.996e-07 | 5.975e-07 | 8.706e-07 | 7.599e-07 | 5.245e-06 |
| 8192 | 1,2 | 6.004e-07 | 4.932e-07 | 7.733e-07 | 9.308e-07 | 8.583e-06 |
| 8192 | 4,8 | 4.745e-07 | 5.304e-07 | 4.388e-07 | 5.300e-07 | 5.722e-06 |
| 8192 | 16,32 | 3.068e-07 | 2.086e-07 | 2.776e-07 | 4.082e-07 | 2.861e-06 |
| 8192 | 1,1 | 6.127e-07 | 3.509e-07 | 8.321e-07 | 9.134e-07 | 1.192e-05 |

Each relative error is the largest over channels of max absolute error over time divided by that channel's max absolute FP64 reference over time, denominator floor 1e-30. This is the preregistered relative infinity norm. The final column gives an absolute GPU-to-GPU difference, which can exceed 1e-5. The threshold applies to the four FP64-relative columns. The maximum across these is 1.03739e-06.

The audit regenerates input, coefficients and cotangents without GPU dependencies. It solves the CPU recurrence sequentially using FP64 two-by-two real matrices, reverse propagation by the transpose of the next coefficient, and analytic coefficient derivatives.

An independent FIFO checks the ring. Four complex pairs cover both delay banks, including one near-unit rotating chain. [CPU replay](CPU_REPLAY.json) includes lane errors for all 16 cases including real controls.

The 100 distinct observed complex kernel specializations used at most 70 registers, 0 shared bytes and 0 spills per compiled metadata. G1 includes the model specializations. One launch per bank and direction excludes projections, coefficient construction, gating, layout transforms, cache handling and the MLP.

## Study design and limits

**2,240,256 parameters per arm**, including biases. The width is 256, with four pre-layer-normalized residual blocks, 256 to 768 QKV, 256 to 256 output, 256 to 512 to 256 SiLU MLP, final layer norm and untied 256-byte embedding and output. Seeds are 24017, 24043 and 24089. Order rotates by seed and length. T is measured in byte tokens.

| Arm | Mixer and cache |
| --- | --- |
| A | Four causal Flash SDPA blocks, four heads of width 64 each, base-10,000 RoPE, full BF16 KV. |
| C | Complex pairs with magnitude 0.999 sigmoid(1 + k_even), angle pi tanh(k_odd) and SiLU(q) gating. Delay pairs (1,2), (4,8), (16,32), (1,1) by block. FP32 circular states. |
| R | Same delays and gating, independent real coefficients 0.999 sigmoid(1 + k). |
| H | C with block two replaced by one Flash SDPA layer. Three RoPE heads attend causally within aligned 256-byte blocks. One unrotated content head attends globally and causally. |

For C and R the packed state capacity is 4 x 256 x (2 + 8 + 32 + 1) bytes at batch one. A reserves 4 x 2 x 2 x 256 x (T + 31) bytes. H reserves 35,840 recurrent bytes plus 196,608 local KV bytes and 256 x (T + 31) global bytes. Counts exclude the static model, RoPE tables and benchmark reset snapshots.

Torch 2.15.0 and Triton 3.9.0 ran eagerly on one NVIDIA GeForce RTX 3080 Laptop GPU, 8 GiB, compute capability 8.6. BF16 autocast projections and Flash-only SDPA, FP32 parameters, scan, rotation arithmetic, loss and optimizer. TF32 disabled. Fused AdamW used learning rate 0.002, betas 0.9 and 0.999, epsilon 1e-8, decay 0.01 and global gradient norm clip 1. Six disposable warm-up updates preceded fresh initialization.

WikiText-2 raw v1 used pinned local parquet splits with offline mode. Nonblank original rows were joined by a newline and UTF-8 encoded. Python Random(1000 x seed + T) sampled T+1 byte windows with replacement from the corresponding split.

The earlier study's loader convention and 128 updates are retained. The 8,192 tokens per update give 1,048,576 training targets per fit. Validation used 32 windows.

Unlike the earlier study, the width, training tokens, seeds and hybrid topology changed. Cross-study differences cannot be attributed solely to longer context.

**Training** includes dispatch, forward, backward, clipping and optimizer. **Decode** primes T-1 bytes of the first test row outside timing. It then inputs the last prompt byte and feeds argmax back over 32 steps at contexts T through T+31. One warm-up block precedes synchronized repetitions totaling at least one active second.

## Board power, cleanup and run history

| Worker | Status | s | Polls | Distinct mW | Max gap ms | Mean W | Wh | Live B | Post MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NUM | ok | 15.43 | 2794 | 30 | 96.8 | 20.04 | 0.0859 | 0 | 2 |
| W1024 | failed | 55.35 | 9816 | 111 | 169.0 | 57.14 | 0.8786 | 0 | 2 |
| W1024 | ok | 49.49 | 8802 | 99 | 159.2 | 61.49 | 0.8453 | 0 | 2 |
| W2048 | ok | 55.34 | 9894 | 112 | 137.1 | 59.65 | 0.9170 | 0 | 2 |
| W4096 | ok | 59.16 | 10630 | 119 | 158.9 | 61.55 | 1.0115 | 0 | 2 |
| W8192 | ok | 69.30 | 12388 | 136 | 209.9 | 63.00 | 1.2127 | 0 | 2 |
| J24017 | ok | 94.64 | 17712 | 181 | 139.1 | 68.20 | 1.7929 | 0 | 2 |
| J24043 | ok | 87.16 | 16457 | 157 | 146.7 | 70.92 | 1.7171 | 0 | 2 |
| J24089 | ok | 91.56 | 17122 | 168 | 185.4 | 70.00 | 1.7802 | 0 | 2 |

Real pynvml samples measured whole-board power on GPU 0. Integration uses trapezoids over monotonic nanoseconds and milliwatts with synchronized endpoints. The worker totals cover the trace including evaluation, compilation and gaps. Their sum is 10.2413 Wh including the failed attempt. The performance CSVs use only the measured intervals.

**No idle baseline was subtracted.** The `nvml_avg_power_w` column and every tok/J figure are **board-level NVML values, not GPU-only**: they include background board draw and exclude CPU, display-system and wall-supply costs outside the GPU board.

The roughly 5 ms poll cadence produced many repeated values. The few distinct readings and occasional sampling gaps make short decode estimates sensitive to sensor averaging and preceding work.

Small energy differences deserve caution. Each seed provides one timed training interval and one set of repeated decode blocks, without independent timing replications.

The plan and its checksum predate the first admitted GPU worker. The plan SHA-256 recorded at registration was **02bf9bafddb985951817c54a9e5a24d8629b726337ac8c8486ef86fb38042ddf**. Every worker checked it.

One initial guard refusal launched no GPU work. A 1,024 worker then failed at final corpus hashing after measurements; all 12 cells of that worker were rerun together and the incomplete pass contributes no benchmark rows.

Some attention test losses varied on rerun despite paired initialization. Results are observations from the complete runs and do not imply bitwise reproducible GPU training.

[Worker summaries](NVML.json) record start and end times, power sample counts and post-exit memory. Workers ran serially, all CUDA cleanup readings were zero and all post-exit readings were 2 MiB. Raw worker logs and power traces are not part of this public bundle.

## Reproduction and audit

The portable verifier needs Python and NumPy. It re-derives every gate, paired sign test and crossover length from the five shipped CSVs, recomputes the CPU reference recurrence with its independent FIFO ring check for all 16 numerical cases, and checks the meter arithmetic, cache formulas, corpus windows, environment record and preregistration pin. It does not retrain weights or remeasure board power.

```bash
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS
python3 -I -B verify_audit.py
python3 -I -B run_r4.py
python3 -I -B mutations.py
python3 -I -B crosscheck.py
python3 -I -B reduce_results.py
python3 -I -B visualize.py
python3 -I -B write_report.py
```

The three isolated audits used -I -B, -I -O -B and -I -B -W error. Each returned the identical 885-byte stdout with SHA-256 `6f1dc70d61f3ce581cab101da22ef5db2aa284a050860111e908285ac7508631`.

**699 mutations killed, 0 survivors.** [Negative controls](MUTATIONS.json) cover numerical sign, missing conjugation, ring indexing, telemetry, every CSV row, verdicts, registration and source syntax.

[R4 receipts](R4.json) and raw stdout are included. crosscheck.py recomputes G2-G6 and all reported crossover lengths from the five CSVs alone.

## Public release notes

The shipped PREREGISTRATION.json is a scrubbed copy of the registered plan. Two internal campaign identifiers were replaced with public names. No metric, seed, length, gate, threshold or design value changed.

The original file hashed to **02bf9bafddb985951817c54a9e5a24d8629b726337ac8c8486ef86fb38042ddf**; the shipped file pins to **8c996c3895fc0d4956347c180f97d9a80ea746eece4d2c3a0818deb5505734cd**. ENVIRONMENT.json and VERDICTS.json record the original hash, and verify_audit.py checks both pins.

This bundle ships the five primary CSVs and the sealed JSON summaries, not the raw worker logs, power traces or device scan arrays. Device-side residuals in CPU_REPLAY.json are checked for structure and internal consistency and cannot be recomputed without the excluded scan arrays.

The original closed-bundle mutation suite killed 560 of 560 controls; the public self-contained suite above kills 699 of 699. SHA256SUMS seals every file in this directory.
