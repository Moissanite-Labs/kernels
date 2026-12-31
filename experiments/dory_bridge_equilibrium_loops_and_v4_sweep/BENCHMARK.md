# Early exits and four bit weights on an RTX 3080 Laptop GPU

A linear correction recovered much of Dory's final prediction. Rank 256 raised third pass agreement from 5.27% to 67.77%. Simple rotation and scaling reached 21.88%. A threshold fitted on separate validation text skipped an estimated 4.83% of recurrent work with no changed choices on this test window. The same rule with five validation flips allowed saved 10.40% with one test flip.

The standard model already took smaller steps on average. Enforcing a tenfold decrease made the fourth and eighth pass losses nearly equal. Arm B saved 30.81% of the recurrent steps with a bound on prediction changes. Its measured decoder took longer. Each early check also needs the vocabulary head and a host decision. The experiment changes several things together and uses one seed.

The spherical model also lost speed when it checked after two passes. An exploratory check after three passes raised median throughput by 3.66% and tokens per joule by 2.65% over its paired fixed run. The later check avoided the last pass on 844 of 1,024 generated tokens. Four pass perplexity was 153.45 against 146.67 for the standard arm.

Qwen missed the joint target. The protected format beat NF4 on divergence, agreement and tokens per second. It lost on perplexity and tokens per joule. The pure format reduced squared weight error by 15.47% compared with the first scale start and still lost to NF4 on perplexity.

Gemma showed the same split between fidelity to the teacher and likelihood of the text. V4 gave the lowest divergence among packed runs. NF4 had the lowest perplexity, even below BF16 on these windows. This comparison covers a small sample of raw text with an instruction model.

## Frozen Dory 2.0 4B

Top 1, KL and PPL each list passes one, two and three in order. The final model scores 11.178 PPL. Gate cells show flips out of 512, mean passes and percent of recurrent steps saved. The zero budget applies on validation. Oracle savings use the final answer.

| Dory map | Top 1 % at passes 1 / 2 / 3 | KL | PPL | Margin 0 | Clock 0 | Oracle % |
| --- | --- | --- | --- | --- | --- | --- |
| identity | 0.000 / 1.562 / 5.273 | 7.935 / 7.541 / 6.346 | 35257.288 / 26074.323 / 8094.334 | 3 / 3.9902 / 0.244 | 0 / 4.0000 / 0.000 | 1.758 |
| orthogonal | 12.695 / 8.398 / 21.875 | 5.382 / 7.121 / 3.836 | 2986.963 / 19781.070 / 595.390 | 0 / 4.0000 / 0.000 | 0 / 3.9961 / 0.098 | 13.818 |
| ridge64 | 52.344 / 55.859 / 64.648 | 1.185 / 1.013 / 0.620 | 34.313 / 29.995 / 20.033 | 0 / 3.9414 / 1.465 | 0 / 4.0000 / 0.000 | 43.604 |
| ridge256 | 59.961 / 62.695 / 67.773 | 0.827 / 0.701 / 0.425 | 23.976 / 21.653 / 16.349 | 0 / 3.8066 / 4.834 | 1 / 3.9766 / 0.586 | 48.730 |

## Training with a shared block

| Arm | Train s | Val 4 / test 4 / test 8 PPL | Mean ratios 2 / 3 / 4 | Certified | Fixed tok/s / tok/J | Adaptive tok/s / tok/J |
| --- | --- | --- | --- | --- | --- | --- |
| A | 182.4 | 93.616 / 146.669 / 499.919 | 0.6397 / 0.7503 / 0.7918 | 0 / 4.0000 / 0.000 | n/a | n/a |
| B | 343.7 | 103.770 / 151.516 / 151.511 | 0.1000 / 0.1000 / 0.1000 | 0 / 2.7676 / 30.811 | 2392.56 / 40.0473 | 2294.74 / 39.8813 |
| C | 373.9 | 96.374 / 153.453 / 153.454 | 0.0997 / 0.1000 / 0.1000 | 0 / 2.9062 / 27.344 | 2138.79 / 37.1994 | 2078.96 / 36.3246 |

A uses final pass loss alone. B enforces settling. C also constrains states to a unit sphere. Certified cells use the same units as the gate table. The decode columns measure a single decision after pass two.

| Arm | Top 1 % by pass | KL by pass | Test PPL at passes 1 to 4 |
| --- | --- | --- | --- |
| A | 36.719 / 49.609 / 72.070 / 100.000 | 2.422297 / 0.9952584 / 0.2275539 / 0 | 578.610 / 214.272 / 148.238 / 146.669 |
| B | 87.305 / 98.047 / 99.805 / 100.000 | 0.02877757 / 0.0002850729 / 2.359586e-06 / 0 | 160.118 / 152.059 / 151.563 / 151.516 |
| C | 86.133 / 98.438 / 99.609 / 100.000 | 0.02682474 / 0.0002602529 / 2.148933e-06 / 0 | 154.319 / 153.335 / 153.440 / 153.453 |

## Gates fitted on validation

Each cell gives test flips out of 512, mean passes and percent of recurrent steps saved. The column number limits validation flips. Five and ten correspond to the largest whole counts below 1% and 2%. The test count can exceed that limit.

| Model | Margin 0 | Margin 5 | Margin 10 | Clock 0 | Clock 5 | Clock 10 |
| --- | --- | --- | --- | --- | --- | --- |
| identity | 3 / 3.9902 / 0.244 | 9 / 3.9668 / 0.830 | 14 / 3.9473 / 1.318 | 0 / 4.0000 / 0.000 | 0 / 4.0000 / 0.000 | 1 / 3.9961 / 0.098 |
| orthogonal | 0 / 4.0000 / 0.000 | 1 / 3.9883 / 0.293 | 2 / 3.9727 / 0.684 | 0 / 3.9961 / 0.098 | 2 / 3.9844 / 0.391 | 8 / 3.9570 / 1.074 |
| ridge64 | 0 / 3.9414 / 1.465 | 2 / 3.7441 / 6.396 | 4 / 3.6406 / 8.984 | 0 / 4.0000 / 0.000 | 6 / 3.9023 / 2.441 | 9 / 3.8438 / 3.906 |
| ridge256 | 0 / 3.8066 / 4.834 | 1 / 3.5840 / 10.400 | 3 / 3.4160 / 14.600 | 1 / 3.9766 / 0.586 | 5 / 3.8320 / 4.199 | 8 / 3.7070 / 7.324 |
| A | 0 / 3.9297 / 1.758 | 8 / 3.7773 / 5.566 | 10 / 3.7559 / 6.104 | 0 / 3.9238 / 1.904 | 9 / 3.7383 / 6.543 | 14 / 3.6250 / 9.375 |
| B | 1 / 2.2324 / 44.189 | 11 / 1.7363 / 56.592 | 16 / 1.4902 / 62.744 | 4 / 1.9688 / 50.781 | 11 / 1.4062 / 64.844 | 19 / 1.2598 / 68.506 |
| C | 1 / 2.4590 / 38.525 | 4 / 2.0508 / 48.730 | 9 / 1.8398 / 54.004 | 3 / 2.0312 / 49.219 | 7 / 1.5723 / 60.693 | 9 / 1.3984 / 65.039 |

## Quantisation

Qwen2.5 1.5B Instruct uses 4,096 predictions. The adaptive row is the older lookup table. Gemma 4 E2B it uses 16,384 predictions. Each dense model supplies its own reference. Gemma decode was unmeasured.

| Model | Arm | Bits | PPL | KL | Top 1 % | Top 5 % | Graph tok/s / tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | fp16 | 16.0000 | 8.206991 | 0.0000000 | 100.0000 | 100.0000 | 85.41 / 1.0711 |
| Qwen | adaptive | 4.2500 | 8.721425 | 0.0664485 | 89.2090 | 86.5820 | 131.47 / 1.7386 |
| Qwen | nf4 | 4.2500 | 8.643149 | 0.0735265 | 87.6465 | 85.3271 | 131.39 / 1.7348 |
| Qwen | v4 | 4.2500 | 8.819802 | 0.0757479 | 86.8652 | 85.5225 | 133.80 / 1.7349 |
| Qwen | protected | 4.3364 | 8.728708 | 0.0675683 | 87.9395 | 86.1035 | 133.22 / 1.7213 |
| Gemma | bf16 | 16.0000 | 185.371271 | 0.0000000 | 100.0000 | 100.0000 | n/a |
| Gemma | nf4 | 4.2500 | 172.391048 | 0.3145299 | 78.5889 | 77.7087 | n/a |
| Gemma | v3 | 4.2500 | 175.935474 | 0.3565081 | 76.7273 | 76.3965 | n/a |
| Gemma | v4 | 4.2500 | 175.357036 | 0.3030865 | 78.7292 | 78.1348 | n/a |

The protected Qwen arm uses 23 eight bit projections. With signs and tables included the projection cost is 4.34789 bits per weight. The table above gives payload cost.

Across 784 comparisons on real Qwen activations, the largest relative error against the double precision reference was 5.28e-07. On Gemma the mean relative weight errors across 205 matrices were 0.09399 for NF4, 0.09052 for Gaussian and 0.08288 for v4.

Window comparisons use mean loss in nats per token relative to NF4. A lower pooled PPL can hide a worse window. The two maximum values can occur on different windows.

| Model | Arm | PPL wins vs NF4 | Best loss change | Worst loss change | Max PPL | NF4 max PPL |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen | v4 | 2 / 8 | -0.02403 | +0.09727 | 25.566 | 23.196 |
| Qwen | protected | 2 / 8 | -0.03580 | +0.07525 | 25.009 | 23.196 |
| Gemma | v4 | 13 / 32 | -0.22869 | +0.38680 | 573.209 | 517.799 |

## CUDA Graph decode

| Path | Runs | tok/s | W | J/tok | tok/J | Wh/run | Range in tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B fixed | 3 | 2392.561 | 59.743 | 0.024970 | 40.04726 | 0.007103 | 2261.35 to 2395.08 |
| B adaptive | 3 | 2294.740 | 57.504 | 0.025074 | 39.88134 | 0.007132 | 2293.34 to 2295.21 |
| C fixed | 3 | 2138.788 | 57.604 | 0.026882 | 37.19937 | 0.007646 | 2136.59 to 2142.84 |
| C adaptive | 3 | 2078.960 | 57.233 | 0.027530 | 36.32455 | 0.007831 | 2077.24 to 2080.76 |
| C pass 3 fixed | 3 | 2137.416 | 56.166 | 0.026261 | 38.07967 | 0.007470 | 2137.31 to 2138.77 |
| C pass 3 adaptive | 3 | 2215.634 | 56.594 | 0.025584 | 39.08750 | 0.007277 | 2210.85 to 2217.90 |
| Qwen fp16 | 5 | 85.413 | 79.861 | 0.933603 | 1.07112 | 0.016597 | 85.38 to 85.90 |
| Qwen adaptive | 5 | 131.475 | 75.660 | 0.575176 | 1.73860 | 0.010225 | 131.20 to 131.98 |
| Qwen nf4 | 5 | 131.387 | 75.739 | 0.576425 | 1.73483 | 0.010248 | 130.66 to 131.88 |
| Qwen v4 | 5 | 133.799 | 77.121 | 0.576390 | 1.73494 | 0.010247 | 133.44 to 134.00 |
| Qwen protected | 5 | 133.225 | 77.458 | 0.580970 | 1.72126 | 0.010328 | 133.10 to 134.47 |

Of 1,024 generated tokens, 386 in B and 371 in C exited after two passes. Every generated token matched its fixed depth reference. An additional C run checked only after pass three. It exited early on 844 tokens. Fixed and adaptive medians in tok/s and tok/J were 2137.42 / 38.0797 and 2215.63 / 39.0875.

## Device records

| Stage | s | Hz | W | Wh | J/tok / tok/J | Torch / board MiB | Live B | Exit MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bridge-dory | 60.86 | 100.37 | 32.82 | 0.55491 | 0.650288 / 1.53778 | 2940.2 / 3479.2 | 0 | 2 |
| gemma-text | 65.66 | 100.16 | 58.46 | 1.06624 | 0.0585704 / 17.0735 | 1018.3 / 1619.2 | 0 | 2 |
| loops-A | 191.69 | 100.08 | 75.23 | 4.00562 | 0.000451238 / 2216.12 | 271.3 / 819.2 | 0 | 2 |
| loops-B | 356.15 | 100.09 | 77.94 | 7.71072 | 0.000868456 / 1151.47 | 432.7 / 1001.2 | 0 | 2 |
| loops-C | 388.99 | 100.06 | 77.97 | 8.42490 | 0.000948712 / 1054.06 | 450.7 / 1021.2 | 0 | 2 |
| parity-qwen | 16.68 | 101.27 | 37.27 | 0.17268 | 0.607079 / 1.64723 | 1582.2 / 2189.2 | 0 | 2 |
| qwen-all | 119.75 | 100.15 | 70.50 | 2.34514 | 0.38236 / 2.61534 | 3402.1 / 4045.2 | 0 | 2 |

Stage energy includes setup and teardown inside the instrumented worker. Counts include train and evaluation targets plus timed decode tokens. Dory counts each of the 3,072 input positions once. These totals include fitting and other overhead. Parity counts two 512 position forwards. Only the decode table measures generation efficiency.

The longest interval between board samples in any complete stage was 0.832 seconds. In the timed decode windows the longest interval was 10.13 ms. Treat the stage integrals as estimates.

## How the measurements work

Perplexity (PPL) is the exponential of average next token loss. Lower values mean the model assigned more probability to the text. KL measures the average divergence from the reference distribution in nats per token. Top 1 counts matching choices. Top 5 gives the mean fraction of the reference set recovered. Tokenisers and evaluation texts differ across model families.

### Frozen Dory

The packed Dory 2.0 4B model keeps its four pass conditioning throughout. Each window starts with token 1. I recorded the seam after each recurrent pass, applied the map, then ran layers 38 through 51, the final norm and the vocabulary head. Replaying the fourth seam had to recover the original final hidden state bit for bit.

The test seam hashes and all 2,048 identity choices matched the earlier run. Head batches here use 32 positions instead of 64. Mean KL changed by less than 0.00007 nats per pass. A single position differed by as much as 0.03235 nats.

Four windows from WikiText 2 raw validation supplied 2,048 state pairs per fit. The next 512 validation positions set the thresholds. The first 512 test positions supplied the scores. The earlier evaluation used this test window too. It was held out of these fits, though it is a familiar sample.

The orthogonal fit centres both matrices and uses the full singular value decomposition of their cross product. One scale and a translation complete the fit. With 2,048 rows in 3,072 dimensions, the data cannot determine the rotation on the whole space. The solver supplies one completion.

The residual fit regresses the centred difference on the earlier state. Ridge regularisation adds 1% of the mean squared singular value to each squared singular value. The leading 64 or 256 output directions of the regularised fit give a rank constraint. All fits use double precision on the CPU. The output stack receives BF16 states.

Each exit trace uses its own causal prefix. Combining scores from different traces estimates a possible reduction in recurrent steps. A live mixed exit implementation would have to account for prefix states and repeated output layers. The oracle looks ahead to the earliest matching choice. No Dory timing uses this oracle.

### Small looped models

Each model has 8,110,848 parameters, a width of 384 and six attention heads. An 8,192 symbol byte pair vocabulary was learned from train lines only. Each batch contains eight spans of 128 inputs. Seed 79231 fixes initialisation and the 31,200 batches. Arm A set the budget by running past 182 seconds. Reproduction uses the resulting step count.

The recurrent Transformer shares its weights across passes. Each query attends to the same causal keys and values derived from the input embeddings. This lets the decoder skip updates without changing another token's memory. It also limits the analogy to Dory. The standard arm uses RMS normalisation and only fourth pass cross entropy.

Arm B clips every step after the first to 0.1 times the preceding step length. Arm C projects the proposed change onto the tangent plane of a unit sphere, clips it and normalises the new point. Both add 0.1 times each earlier cross entropy and twice a settling penalty. The penalty averages squared changes after the first step and charges extra for squared ratios above 0.0064.

Training uses AdamW, a 150 step warmup to 0.0006, gradient norm clipping at one and BF16 mixed precision. Training times differ because the extra losses require more work. Only the initial budget used time as its stopping rule.

The 4,096 validation and 4,096 test targets come from separate splits. The first 512 positions of each supply exit traces. Mean ratios average per-token step lengths divided by the preceding lengths. Eight passes reuse the four pass model with no further training.

### When can a token exit?

Let d be the most recent step length and L the largest row norm of the linear head, including the scale for the sphere. After pass k, the remaining movement is bounded by d times the sum of 0.1 raised to powers 1 through (4 minus k). The triangle inequality gives this bound. Returning to the sphere after a tangent step cannot increase its chord length beyond the tangent step length.

A logit can move by at most L times that distance. If the margin exceeds twice this amount, no rival can overtake the leader. The implementation adds 0.001 to the distance and checks the resulting bound against the full logit drift on both traces. The argument is exact in real arithmetic. The padding is an empirical floating point safeguard.

Arm A has no enforced step bound, so the certified policy always finishes. Its RMS normalisation gives a radius of at most the square root of the width. The resulting diameter bound is too large to accept any exit. A declining average step size alone cannot certify an exit. This test bounds successive steps on a trajectory. It does not establish a global contraction between trajectories.

The empirical ClockGate divides the margin by estimated remaining movement. It projects the last ratio forward, starting with a ratio of one. The margin rule uses the gap directly. Each rule searches validation cutoffs to maximise skipped steps under a flip budget, then favours fewer flips and a higher cutoff. The fixed fourth pass is the fallback.

### Weight formats and timing

Qwen uses eight independent 512 token contexts from the supplied river recorder text and predicts the next token at each position. All 196 projections change. The tied embedding and head stay in FP16. The older adaptive format chooses between scalar and polar tables with or without a signed Walsh transform. NF4 uses group maxima and a fixed table.

For v4 each group of 64 weights receives fixed random signs and a normalised Hadamard transform. Each matrix gets 16 levels fitted to a histogram of its normalised weights. The scale search starts at the root mean square and tries every other multiple of 1/16 from 10/16 through 26/16. Each start gets three scale updates. The least squared error after FP16 rounding wins.

A separate pass checked both new Qwen paths on real activations from the first 512 inputs. It expanded the nibbles, scales and signed Walsh basis independently and compared double precision products to the native outputs before bias and final casting. The two batch sizes were one and sixteen.

The packed projections use four bits per index plus a 16 bit scale per group. Reported bits per weight exclude tables and signs. The protection budget also allows for those arrays. Each candidate replaces one matrix with eight bit weights on 128 WikiText validation inputs. Positive KL reductions rank by gain per extra byte. The chosen matrices are then tested together.

Gemma runs the text tower with its per-layer embeddings, shared attention state, tied head and final logit cap. The first 32 WikiText test windows each start with a beginning token and score 512 targets. Each layer moves to the device in turn. The 205 active attention and feedforward projections change. The Gaussian comparison uses a fixed table and one scale start. No multimodal inputs were evaluated.

Qwen uses Design A, which looks up pairs of weight codes in shared memory. Each timed CUDA Graph replay series decodes 64 greedy tokens after a 128 token prompt. All five runs must match eager decoding. The small models use 16 prompts of 64 tokens per run and generate 64 tokens each. Their timer includes prompt setup and the host decision after pass two.

The fixed graph runs four passes. The adaptive graph runs two and only launches the last two when the bound fails. This schedule uses fewer exit points than the per-position analysis. The small model timings interleave fixed and adaptive runs. Qwen formats ran in sequence. The tables show separate medians for each metric.

NVML samples the uncontrolled laptop GPU board at a target of 100 Hz. Trapezoidal integration uses measured timestamps. The readings exclude CPU and RAM. Thermal state, fan speed and dynamic power limits can change the results. A poll can repeat a sensor reading. Setup can interrupt sampling. The JSON records the largest gap in each interval.
