# Generation, adaptive depth and four-bit weights

The single-stream dispatcher cleared the speed and energy thresholds on the program task. The 4B verifier recovered every measured output and final cache state but took longer than fixed decoding. Both four-bit fits improved teacher agreement on held-out text.

## Greedy decoding

**Gate 1 FAIL.** The repaired verifier matched all 384 greedy tokens at every draft depth and block width, including each of three repeats. The bytes of the final convolution buffers, recurrent matrices and attention caches matched in all 72 prompt runs.

The fastest setting drafted three tokens at depth two. It generated 17.412 tok/s at 0.22058 tok/J against 19.454 tok/s at 0.24478 tok/J for fixed four. It reached 0.8950 times the speed and 0.9011 times the efficiency. The required ratios were 1.12 and 1.10.

The fastest cycle spent 123.08 ms drafting and 54.65 ms verifying. Saving the prefix, restoring the missing passes and committing the answer together took 1.88 ms. The decoder committed 3.124 tokens per cycle. It needed about 3.91 at that cost to reach the speed target, before the short remainder.

At depth three even full acceptance would give at most 20.15 tok/s at the measured cycle costs. The speed target was 21.79 tok/s. Depth two saved enough work to raise that estimate above the target. Its acceptance fell from 70.80% at three proposals to 48.52% at eight.

The validation screen accepted 100 of 104 proposals on a continuation with only six distinct tokens. That screen qualified depth two for testing. It substantially overstated acceptance on the three live prompts.

### Why output agreement did not settle the state question

The first implementation also matched all 384 tokens. Its final cache differed on every speculative run. On the first prompt with three proposals at depth three, the first three commits matched. The fourth differed. By the end 4,219,970 values in 39 tensors differed, with a largest absolute error of 0.125.

The repair keeps the packed weight operations batched. It restores single-position reductions and recurrent arithmetic and clears unused attention entries. In a paired diagnostic with the same attention cleanup, the original arithmetic matched 3 of 39 commits and the repair matched all 39.

Several arithmetic operations changed together. The comparison isolates the effect of that group and leaves the first individual rounding difference unresolved. The checks establish agreement on the measured histories. They cannot guarantee every future prompt or kernel version.

### Scope of the shared weight reads

Each packed matrix uses one kernel across the whole block. Its threads reuse the same weight pair at every position. This statement concerns the operations in the kernel. The measurements do not count physical memory transactions.

The uncompressed adapters and state update retain single-token calls. With random inputs to the 77 actual maps, ordinary batched multiplication changed 1,611,108 of 51,814,400 outputs. All 38 down projections and the state update differed at every tested width. These differences are a separate check of the proposed optimisation.

One missing pass has 782,708,736 bytes of packed projections and 94,371,840 bytes of these serial matrices. The output layers add 948,658,176 and 44,040,192 bytes respectively. The implementation therefore falls short of reading every matrix only once. The inventory reports tensor bytes in the checkpoint, separate from access counts.

## Single-stream depth control

**Gate 2A PASS on the five-round medians.** At batch one, direct output reached 1.25588 to 1.25946 times the fixed speed and 1.25537 to 1.26091 times the tokens per joule. All 6,144 answers matched. Each model solved 1,024 of 1,024 hard programs. The shallow controls solved 51, 53 and 47 at this batch size.

The first C++ dispatcher reached 1.242 to 1.245 times the speed. The follow-up reuses the four-byte flag as the depth record, reads the chosen graph's output directly and polls the stream. These changes were tested together. Each timing comparison uses that implementation's own static four-pass baseline.

Energy varied across repeats. In the first pair for seed 11, the fixed run averaged 66.19 W and the adaptive run averaged 79.98 W. Pooling joules over all five rounds gives 1.21414 times the efficiency on that seed. The median comparison and pooled comparison answer different questions.

**Batch 64 FAIL. Batch 2,048 PASS.** The original dispatcher delivered about 1.20 times the speed at 64 and 1.317 to 1.319 times at 2,048. Each size had zero flips across 6,144 predictions. Every easy program exited at two passes and every hard program used four.

**Warmed replication PASS.** Each of the 15 paired rounds cleared both thresholds. Median speed ratios were 1.25619, 1.26060 and 1.25930. Median efficiency ratios were 1.25609, 1.26199 and 1.25839. Pooled efficiency ratios were 1.25687, 1.26120 and 1.25979. All outputs and selected depths matched the initial dispatcher.

The replication followed the low first-round power reading. Both measurements remain in the tables. The board readings exclude the CPU cost of polling. The small margin above 1.25 applies to this machine and test.

## Transfer to language

**Language gate FAIL across three seeds.** The equilibrium model exited at two passes on 1,934, 1,943 and 1,799 of 4,096 examples. Adaptive PPL was 363.96, 354.99 and 379.97. The separately trained shallow model reached 355.59, 344.16 and 365.88 on the same inputs.

Adaptive speed was 0.932 to 0.952 times that of fixed four. Efficiency was 0.937 to 0.959 times as high. Depth stability favoured the equilibrium model only for seed 33. The ratios stayed close to one. This eight-token context test gives little evidence that the program result transfers to language.

## Four-bit quality

**Dense causal comparison PASS for KL and Top-1.** On 2,048 held-out targets v5 matched 1,804 first choices against 1,803 for v3 and 1,781 for NF4. It reduced KL in every window against both. One additional first choice over v3 gives weak evidence of an advantage on that measure.

The dense v5 run reached 22.023 tok/s and 0.30758 tok/J. NF4 reached 31.716 tok/s and 0.49101 tok/J. The higher teacher agreement came at a cost in throughput and energy efficiency relative to NF4.

**Hybrid matched-kernel comparison PASS.** At offset 98,304 v5 beat both baselines in KL and Top-1 in all eight windows. Its KL was 0.029401 and it matched 1,854 of 2,048 teacher choices. V4 matched 1,810 and NF4 matched 1,786.

The hybrid v5 run retained 99.666% of v4 speed and 99.528% of v4 efficiency. The efficiency result is only 0.028 percentage points above the floor. The fit adds no multiplication to the projection kernel. The measurement cannot resolve a small performance difference reliably.

Closer agreement with the teacher did not improve prediction of the actual words against v4. Raw PPL rose from 28.4251 to 28.8245. Fitted PPL rose from 27.4504 to 27.5743. The teacher's raw and fitted PPL on both backbones agreed with an independent double-precision check within 0.000011.

**Hybrid original loader timing PASS.** Against the original v4 loader, v5 retained 99.698% of speed and 100.596% of efficiency in a separate six-round comparison. Both timing tests apply the 99.5% floor to both ratios.

The original v4 loader and the matched v4 implementation agreed on 21 of 64 generated positions. The second v5 measurement reproduced 64 of 64. The loader table compares each stream to its own version in the matched test. Both loaders use the same prompt and number of steps. The v4 generation histories differ.

The two v4 paths use different sign storage and prefill tiling. The test does not isolate the first change in arithmetic. The separate speculative decoding experiment uses the original packed loader throughout.

## Native decisions

**FAIL for a joint improvement in choices and probabilities.** No numerical cutoff was specified for this probe. The comparison asks whether v5 both agrees with more teacher decisions and lowers KL against each control.

V5 matched 122 of 128 decisions. V3 and NF4 each matched 123. The teacher solved 122 pairs. V5 solved 118 against 119 for both controls. These one-question gaps do not establish a reliable difference in choice accuracy.

V5 had the lowest mean squared error, mean absolute error and KL. It also had the highest rank and linear correlations with the teacher. Its KL was 0.023902 against 0.026568 for NF4 and 0.035674 for v3.

All 34 layers used bidirectional attention. Two prompts shared their initial token. Changing the subsequent input changed the first hidden vector in every model. This check uses the actual decision template and mask. Its 128 synthetic arithmetic choices cover four rules, a narrow sample of decision tasks.

## Reading the tables

One live run has three prompts with 128 new tokens each. Rates divide 384 by the sum of the three wall times or board energies. The table reports the median of three runs. Matches count distinct positions once. States counts final cache hashes equal to the fixed graph across nine prompt runs.

In the policy names, p gives draft depth and g gives the number of proposals. Accepted counts the matching prefix per cycle. Rate divides accepted tokens by all proposals, including those after the first mismatch. Committed includes the correction or bonus. Flush counts final tokens generated by the fixed graph.

Phase times are mean milliseconds per cycle across all repeats. Draft includes the extra input and the intermediate snapshots. Restore resets the missing passes and output layers. Commit includes the comparison, state selection and output copy. Flush and other time are milliseconds per 384 outputs. Other time covers loop bookkeeping and timer boundaries.

FullAccept/s divides the largest possible block by the mean cycle time. This estimate holds the measured costs fixed and ignores the short remainder. It measures how much acceptance alone could help this implementation.

For the program task, each timed answer is one token. The five rounds cover the same 2,048 held-out programs. Hard accuracy counts correct final symbols out of 1,024. Flips count changes from fixed four on the same batch. Depth columns show means. S is the separately trained shallow control.

The quality table uses batches of 64. At that size the shallow controls solve 52, 53 and 47 hard programs. Batch-one readout yields 51, 53 and 47 on the same weights. Small differences between execution shapes can change the shallow predictions. The gate uses the decisions collected in each timed configuration.

The language experiment reports perplexity (PPL) on 4,096 supplied histories. Lower values mean more probability on the observed next tokens. A is the standard update and B is the equilibrium update. Bexit routes between two and four. The timed graphs return all vocabulary scores for this experiment.

Stability requires A to worsen at eight passes and B to have a smaller ratio of eight-pass to four-pass PPL with at most a 5% increase. Joint requires lower PPL than S and higher speed and efficiency than B at four passes. These rules describe this small model and tokenizer.

In the causal tables, BPW counts tensor bits per parameter. T is the fitted temperature. FitPPL uses that temperature. KL measures divergence from the full-precision teacher in nats. Hits count equal first choices. Top5 measures average set overlap and Set5 requires all five choices to match. The lower token ID wins ties.

Each window win requires a strict improvement over the named reference. The causal comparison checks lower KL and more first-choice matches. Decode numbers use separate medians for tokens per second and tokens per joule. A dot indicates an unmeasured quantity.

For the native probe, Correct uses the arithmetic rule in the question. Agreement compares the choice with the teacher. Both counts have denominator 128. Mean squared error, mean absolute error and both correlations use the probability of Red. Spearman uses average ranks for ties. KL covers the full pair.

## Power and memory

Board sampling targets 100 Hz. The replay integrates linearly between timestamped readings and clips the integral to each measured interval. Polls can repeat a sensor reading. Gap gives the longest interval in the stage, including setup. Stage power includes setup and cleanup. Measurement windows exclude loading and warmup.

Units count predictions, scored positions or supervised training targets. The decision stage counts input tokens across reads. Stage totals mix different work. Use the timed intervals to compare methods. Live bytes count remaining tensor allocations after cleanup. Exit memory comes from a separate board query after the process ended.

The single-setup attempt ended at the first backward call because gradient tracking was off. It completed no training step or timed prediction. Its energy per token is undefined. The corrected run enabled gradients during training. All attempts retain their power samples and teardown readings.

The warmed replication adds 4,096 fixed and 4,096 adaptive queries per seed before timing. Their samples contribute to stage energy. The gate uses five later rounds. The paired table gives the range of within-round ratios, the number clearing both floors and the ratio from total energy over equal token counts.

For the linear map test, one unit is an input row processed by one projection. The inventory separates packed projections, maps driven by the loop condition, serial matrices and other tensors. The first change in the decision table measures the maximum absolute change in the first hidden vector when later input tokens change.

## Chunk verification with scalar reductions

The first prompt at width three also has a check after every committed block.

| Reduction | Checks | Same | ChangedTensors | ChangedValues | MaxAbs |
| --- | --- | --- | --- | --- | --- |
| vector | 39 | 3 | 39 | 4219970 | 0.125 |
| scalar | 39 | 39 | 0 | 0 | 0 |

The validation continuation contains 6 distinct token IDs.
Pass two accepted 100/104 proposed tokens (96.154%) on validation. The entry threshold was 70%.

| Policy | Prompts | Matches | States | Cycles | Accepted | Rate% | Committed | Flush | tok/s | tok/J | Speed | Efficiency | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 128/128/128 | 384 | 9 | . | . | . | . | . | 19.453783 | 0.2447772 | 1.000000 | 1.000000 | ref |
| p3g3 | 128/128/128 | 384 | 9 | 114 | 2.34211 | 78.0702 | 3.34211 | 3 | 16.846790 | 0.2123648 | 0.865990 | 0.867584 | FAIL |
| p3g4 | 128/128/128 | 384 | 9 | 99 | 2.77778 | 69.4444 | 3.77778 | 10 | 15.234377 | 0.1920109 | 0.783106 | 0.784431 | FAIL |
| p3g6 | 128/128/128 | 384 | 9 | 82 | 3.59756 | 59.9593 | 4.59756 | 7 | 13.279214 | 0.1670977 | 0.682603 | 0.682652 | FAIL |
| p3g8 | 128/128/128 | 384 | 9 | 69 | 4.39130 | 54.8913 | 5.39130 | 12 | 12.102709 | 0.1524134 | 0.622126 | 0.622662 | FAIL |
| p2g3 | 128/128/128 | 384 | 9 | 121 | 2.12397 | 70.7989 | 3.12397 | 6 | 17.411621 | 0.2205786 | 0.895025 | 0.901140 | FAIL |
| p2g4 | 128/128/128 | 384 | 9 | 105 | 2.59048 | 64.7619 | 3.59048 | 7 | 16.042129 | 0.2024787 | 0.824628 | 0.827196 | FAIL |
| p2g6 | 128/128/128 | 384 | 9 | 88 | 3.29545 | 54.9242 | 4.29545 | 6 | 13.915296 | 0.1754756 | 0.715300 | 0.716879 | FAIL |
| p2g8 | 128/128/128 | 384 | 9 | 76 | 3.88158 | 48.5197 | 4.88158 | 13 | 12.289833 | 0.1552810 | 0.631745 | 0.634377 | FAIL |


| Policy | Snapshot | Draft | Restore | Verify | Commit | Cycle | FullAccept/s | Flush/run | Other/run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3g3 | 0.47822 | 163.65566 | 0.17596 | 33.30689 | 0.95085 | 198.56758 | 20.14427 | 155.7573 | 1.00088 |
| p3g4 | 0.47842 | 205.37946 | 0.19139 | 42.31132 | 0.99241 | 249.35301 | 20.05189 | 517.6650 | 1.24386 |
| p3g6 | 0.48003 | 290.30338 | 0.21436 | 56.25730 | 1.04995 | 348.30502 | 20.09733 | 361.9371 | 1.39847 |
| p3g8 | 0.47425 | 374.53391 | 0.20984 | 74.68931 | 1.02473 | 450.93205 | 19.95866 | 618.2552 | 1.33520 |
| p2g3 | 0.49224 | 123.07560 | 0.30120 | 54.64730 | 1.08389 | 179.60023 | 22.27169 | 313.1719 | 1.81364 |
| p2g4 | 0.47883 | 154.25981 | 0.29168 | 68.45175 | 1.00243 | 224.48449 | 22.27325 | 364.1572 | 1.23439 |
| p2g6 | 0.47377 | 217.92171 | 0.28651 | 90.43002 | 0.96364 | 310.07565 | 22.57514 | 310.6453 | 0.98176 |
| p2g8 | 0.47600 | 281.26366 | 0.31467 | 119.16832 | 1.04868 | 402.27133 | 22.37296 | 671.8136 | 1.30146 |

## Chunk verification with batched reductions

The validation continuation contains 6 distinct token IDs.
Pass two accepted 100/104 proposed tokens (96.154%) on validation. The entry threshold was 70%.

| Policy | Prompts | Matches | States | Cycles | Accepted | Rate% | Committed | Flush | tok/s | tok/J | Speed | Efficiency | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 128/128/128 | 384 | 9 | . | . | . | . | . | 19.527156 | 0.2459251 | 1.000000 | 1.000000 | ref |
| p3g3 | 128/128/128 | 384 | 0 | 113 | 2.37168 | 79.0560 | 3.37168 | 3 | 17.164369 | 0.2164656 | 0.879000 | 0.880210 | FAIL |
| p3g4 | 128/128/128 | 384 | 0 | 98 | 2.81633 | 70.4082 | 3.81633 | 10 | 15.585122 | 0.1966070 | 0.798126 | 0.799459 | FAIL |
| p3g6 | 128/128/128 | 384 | 0 | 81 | 3.65432 | 60.9053 | 4.65432 | 7 | 13.660986 | 0.1719772 | 0.699589 | 0.699307 | FAIL |
| p3g8 | 128/128/128 | 384 | 0 | 68 | 4.47059 | 55.8824 | 5.47059 | 12 | 12.508594 | 0.1573342 | 0.640574 | 0.639765 | FAIL |
| p2g3 | 128/128/128 | 384 | 0 | 122 | 2.09836 | 69.9454 | 3.09836 | 6 | 17.754628 | 0.2238316 | 0.909228 | 0.910162 | FAIL |
| p2g4 | 128/128/128 | 384 | 0 | 104 | 2.62500 | 65.6250 | 3.62500 | 7 | 16.672306 | 0.2103097 | 0.853801 | 0.855178 | FAIL |
| p2g6 | 128/128/128 | 384 | 0 | 88 | 3.29545 | 54.9242 | 4.29545 | 6 | 14.314462 | 0.1806305 | 0.733054 | 0.734494 | FAIL |
| p2g8 | 128/128/128 | 384 | 0 | 75 | 3.94667 | 49.3333 | 4.94667 | 13 | 12.835137 | 0.1617894 | 0.657297 | 0.657881 | FAIL |


| Policy | Snapshot | Draft | Restore | Verify | Commit | Cycle | FullAccept/s | Flush/run | Other/run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3g3 | 0.48738 | 164.90441 | 0.17617 | 30.13575 | 0.90148 | 196.60519 | 20.34534 | 156.9592 | 1.46445 |
| p3g4 | 0.48629 | 206.25655 | 0.17462 | 38.28025 | 0.89647 | 246.09418 | 20.31742 | 520.1051 | 1.35811 |
| p3g6 | 0.48134 | 290.55990 | 0.16809 | 50.48273 | 0.86072 | 342.55278 | 20.43481 | 362.8832 | 0.99038 |
| p3g8 | 0.47274 | 374.33124 | 0.16775 | 66.59882 | 0.87448 | 442.44502 | 20.34151 | 619.5040 | 2.29012 |
| p2g3 | 0.48766 | 123.56014 | 0.24420 | 49.56646 | 0.84108 | 174.69953 | 22.89646 | 314.1905 | 1.05410 |
| p2g4 | 0.47782 | 154.47537 | 0.24609 | 61.92431 | 0.81617 | 217.93975 | 22.94212 | 364.2640 | 0.90049 |
| p2g6 | 0.47815 | 218.45195 | 0.25444 | 81.02365 | 0.85102 | 301.05920 | 23.25124 | 311.8826 | 0.88956 |
| p2g8 | 0.47303 | 281.20075 | 0.25247 | 107.37437 | 0.84371 | 390.14432 | 23.06839 | 670.7157 | 0.81397 |

## Rounding of the remaining linear maps

| Positions | Values | Changed | Maps | MaxAbs |
| --- | --- | --- | --- | --- |
| 4 | 8290304 | 257221 | 39 | 0.03125 |
| 5 | 10362880 | 322086 | 39 | 0.03125 |
| 7 | 14508032 | 452053 | 39 | 0.03125 |
| 9 | 18653184 | 579748 | 39 | 0.03125 |


| Section | Packed | Condition | Serial | Other |
| --- | --- | --- | --- | --- |
| pass | 782708736 | 122683392 | 94371840 | 1708160 |
| tail | 948658176 | 67895296 | 44040192 | 931072 |

## Static graph dispatch

| Seed | Batch | S-hard | Fixed-hard | Exit-hard | Flips | EasyK | HardK | S/s | S/J | Fixed/s | Fixed/J | Exit/s | Exit/J | Speed | Efficiency | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 1 | 51 | 1024 | 1024 | 0 | 2 | 4 | 3474.6994 | 43.5844 | 1790.6970 | 22.4585 | 2229.2363 | 27.9000 | 1.244899 | 1.242293 | FAIL |
| 11 | 64 | 52 | 1024 | 1024 | 0 | 2 | 4 | 82614.2176 | 1035.2781 | 41538.9502 | 519.8688 | 49844.1844 | 625.6776 | 1.199938 | 1.203530 | FAIL |
| 11 | 2048 | 50 | 1024 | 1024 | 0 | 2 | 4 | 90466.5927 | 1134.4096 | 45406.9678 | 569.6837 | 59858.0045 | 750.4892 | 1.318256 | 1.317379 | PASS |
| 22 | 1 | 53 | 1024 | 1024 | 0 | 2 | 4 | 3475.4028 | 43.6145 | 1790.9348 | 22.4497 | 2227.9845 | 27.9083 | 1.244034 | 1.243146 | FAIL |
| 22 | 64 | 53 | 1024 | 1024 | 0 | 2 | 4 | 82404.1452 | 1034.0967 | 41562.9048 | 521.6235 | 49900.8700 | 626.0007 | 1.200611 | 1.200101 | FAIL |
| 22 | 2048 | 53 | 1024 | 1024 | 0 | 2 | 4 | 90677.8494 | 1136.6492 | 45309.4314 | 569.3714 | 59778.7868 | 749.8484 | 1.319345 | 1.316976 | PASS |
| 33 | 1 | 47 | 1024 | 1024 | 0 | 2 | 4 | 3472.7126 | 43.4818 | 1789.2416 | 22.4241 | 2221.5521 | 27.8568 | 1.241617 | 1.242268 | FAIL |
| 33 | 64 | 47 | 1024 | 1024 | 0 | 2 | 4 | 82259.2222 | 1031.0968 | 41451.3895 | 520.1926 | 49813.8430 | 624.2114 | 1.201741 | 1.199962 | FAIL |
| 33 | 2048 | 49 | 1024 | 1024 | 0 | 2 | 4 | 90653.1709 | 1135.5976 | 45366.1121 | 568.9602 | 59726.5818 | 749.8015 | 1.316546 | 1.317845 | PASS |


| Seed | Arm | Depth | Easy | Hard | PPL |
| --- | --- | --- | --- | --- | --- |
| 11 | S | 2 | 1024 | 52 | 4.0206670 |
| 11 | A | 2 | 1024 | 63 | 4.2008389 |
| 11 | A | 4 | 1024 | 1024 | 1.0000652 |
| 11 | A | 8 | 1024 | 1024 | 1.0006038 |
| 11 | B | 2 | 1024 | 67 | 28.8290987 |
| 11 | B | 4 | 1024 | 1024 | 1.0000902 |
| 11 | B | exit4 | 1024 | 1024 | 1.0000902 |
| 11 | B | 8 | 1024 | 1024 | 1.0000576 |
| 11 | B | exit8 | 1024 | 1024 | 1.0000576 |
| 22 | S | 2 | 1024 | 53 | 4.0219793 |
| 22 | A | 2 | 1024 | 72 | 4.1737722 |
| 22 | A | 4 | 1024 | 1024 | 1.0000758 |
| 22 | A | 8 | 1024 | 1024 | 1.0004277 |
| 22 | B | 2 | 1024 | 66 | 29.5788332 |
| 22 | B | 4 | 1024 | 1024 | 1.0000809 |
| 22 | B | exit4 | 1024 | 1024 | 1.0000809 |
| 22 | B | 8 | 1024 | 1024 | 1.0000533 |
| 22 | B | exit8 | 1024 | 1024 | 1.0000533 |
| 33 | S | 2 | 1024 | 47 | 4.0210698 |
| 33 | A | 2 | 1024 | 70 | 4.1117170 |
| 33 | A | 4 | 1024 | 1024 | 1.0000641 |
| 33 | A | 8 | 1024 | 1024 | 1.0003511 |
| 33 | B | 2 | 1024 | 57 | 34.0724315 |
| 33 | B | 4 | 1024 | 1024 | 1.0000978 |
| 33 | B | exit4 | 1024 | 1024 | 1.0000978 |
| 33 | B | 8 | 1024 | 1024 | 1.0000596 |
| 33 | B | exit8 | 1024 | 1024 | 1.0000596 |

## Direct output at batch one

| Seed | S-hard | Fixed-hard | Exit-hard | Flips | S/s | S/J | Fixed/s | Fixed/J | Exit/s | Exit/J | Speed | Efficiency | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 51 | 1024 | 1024 | 0 | 3478.49030 | 43.58474 | 1793.10446 | 22.47962 | 2251.91884 | 28.22028 | 1.255877 | 1.255372 | PASS |
| 22 | 53 | 1024 | 1024 | 0 | 3449.32322 | 43.18511 | 1780.40139 | 22.31652 | 2242.33562 | 28.13904 | 1.259455 | 1.260906 | PASS |
| 33 | 47 | 1024 | 1024 | 0 | 3467.31079 | 43.60528 | 1784.66159 | 22.33903 | 2246.64558 | 28.10326 | 1.258864 | 1.258034 | PASS |


| Seed | Paired-speed | Paired-efficiency | Both-of-5 | Pooled-efficiency |
| --- | --- | --- | --- | --- |
| 11 | 1.254140 to 1.258977 | 1.037883 to 1.260099 | 4 | 1.214138 |
| 22 | 1.258155 to 1.261368 | 1.249989 to 1.265368 | 4 | 1.259812 |
| 33 | 1.256757 to 1.259436 | 1.256345 to 1.260125 | 5 | 1.258520 |

## Separate replication after warmup

| Seed | S-hard | Fixed-hard | Exit-hard | Flips | S/s | S/J | Fixed/s | Fixed/J | Exit/s | Exit/J | Speed | Efficiency | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 51 | 1024 | 1024 | 0 | 3479.09669 | 43.63949 | 1793.90853 | 22.47530 | 2253.48832 | 28.23108 | 1.256189 | 1.256093 | PASS |
| 22 | 53 | 1024 | 1024 | 0 | 3467.51286 | 43.56575 | 1786.52635 | 22.36606 | 2252.08943 | 28.22570 | 1.260597 | 1.261988 | PASS |
| 33 | 47 | 1024 | 1024 | 0 | 3468.89264 | 43.57166 | 1785.46492 | 22.35697 | 2248.43709 | 28.13368 | 1.259301 | 1.258385 | PASS |


| Seed | Paired-speed | Paired-efficiency | Both-of-5 | Pooled-efficiency |
| --- | --- | --- | --- | --- |
| 11 | 1.255146 to 1.256747 | 1.254889 to 1.259223 | 5 | 1.256865 |
| 22 | 1.258964 to 1.261927 | 1.258067 to 1.263713 | 5 | 1.261195 |
| 33 | 1.257208 to 1.260603 | 1.256752 to 1.263155 | 5 | 1.259785 |

## Next subword on held-out text

| Seed | Arm | PPL | Correct | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- |
| 11 | S2 | 355.586136 | 501 | 13077.264 | 194.513925 |
| 11 | A4 | 358.528026 | 499 | 8043.157 | 120.750027 |
| 11 | A8 | 357.801530 | 498 | 4588.989 | 68.611765 |
| 11 | B2 | 379.375996 | 486 | 12855.013 | 189.619341 |
| 11 | B4 | 361.056821 | 506 | 8095.901 | 118.582662 |
| 11 | B8 | 362.384540 | 505 | 4602.279 | 67.650771 |
| 11 | Bexit | 363.958123 | 500 | 7705.167 | 113.693254 |
| 22 | S2 | 344.161741 | 496 | 13046.396 | 193.637892 |
| 22 | A4 | 347.874552 | 494 | 8034.568 | 121.456995 |
| 22 | A8 | 348.140850 | 499 | 4584.410 | 68.709401 |
| 22 | B2 | 368.195132 | 474 | 12827.826 | 189.785796 |
| 22 | B4 | 353.268977 | 497 | 8078.974 | 118.985902 |
| 22 | B8 | 354.254467 | 494 | 4596.193 | 67.582245 |
| 22 | Bexit | 354.985220 | 488 | 7673.708 | 112.756599 |
| 33 | S2 | 365.879362 | 507 | 13044.170 | 193.566752 |
| 33 | A4 | 372.385465 | 498 | 8029.326 | 120.070459 |
| 33 | A8 | 372.711682 | 500 | 4585.409 | 68.033997 |
| 33 | B2 | 384.985115 | 499 | 12805.610 | 187.422683 |
| 33 | B4 | 378.046917 | 493 | 8083.687 | 117.916792 |
| 33 | B8 | 377.983915 | 495 | 4599.553 | 67.299345 |
| 33 | Bexit | 379.970412 | 494 | 7536.103 | 110.512561 |


| Seed | Exits | Flips | A8/4 | B8/4 | Speed | Efficiency | Stability | Joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 1934 | 166 | 0.997974 | 1.003677 | 0.951737 | 0.958768 | FAIL | FAIL |
| 22 | 1943 | 154 | 1.000765 | 1.002790 | 0.949837 | 0.947647 | FAIL | FAIL |
| 33 | 1799 | 126 | 1.000876 | 0.999833 | 0.932261 | 0.937208 | PASS | FAIL |

## Dense causal slice at 65536

Validation KL at α = 0, 0.25, 0.50 and 0.75 was 0.05225114, 0.03421161, 0.03510217, 0.03358556. The fit selected α = 0.75.

| Arm | BPW | PPL | T | FitPPL | KL | Hits | Top1% | Top5% | Set5% | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16.000000 | 9.427267 | 0.944644 | 9.404394 | 0.00000000 | 2048 | 100.0000 | 100.0000 | 100.0000 | . | . |
| nf | 5.736515 | 10.039565 | 0.955434 | 10.019385 | 0.08312179 | 1781 | 86.9629 | 85.1465 | 42.2363 | 31.716062 | 0.491005 |
| v3 | 5.739008 | 9.812016 | 0.945842 | 9.780353 | 0.08385495 | 1803 | 88.0371 | 84.0137 | 38.4766 | 22.093812 | 0.310551 |
| v5 | 5.739008 | 9.812781 | 0.946735 | 9.792508 | 0.06512224 | 1804 | 88.0859 | 85.6641 | 43.0664 | 22.023105 | 0.307579 |


| v5-vs | PPL | FitPPL | KL | Top1 | Top5 | Set5 | Speed | Efficiency | KL+Top1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 | 3/8 | 3/8 | 8/8 | 5/8 | 7/8 | 6/8 | 0.996800 | 0.990428 | PASS |
| nf | 7/8 | 7/8 | 8/8 | 5/8 | 5/8 | 5/8 | 0.694383 | 0.626427 | PASS |

## Bidirectional choices

| Arm | BidirectionalLayers | FirstChange |
| --- | --- | --- |
| bf16 | 34 | 4.000000 |
| v3 | 34 | 4.031250 |
| nf | 34 | 3.723145 |
| v5 | 34 | 4.406250 |


| Arm | Correct | Agreement | MSE | MAE | Spearman | Pearson | KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 122 | 128 | 0.000000000 | 0.000000000 | 1.0000000 | 1.0000000 | 0.000000000 |
| v3 | 119 | 123 | 0.012697413 | 0.037583766 | 0.9849172 | 0.9725828 | 0.035674022 |
| nf | 119 | 123 | 0.008639075 | 0.033384698 | 0.9884566 | 0.9806353 | 0.026568047 |
| v5 | 118 | 122 | 0.008114730 | 0.031836851 | 0.9889395 | 0.9817572 | 0.023901638 |

## Hybrid causal slice at 98304

Validation KL at α = 0, 0.25, 0.50 and 0.75 was 0.04917033, 0.03209703, 0.03691677, 0.03754574. The fit selected α = 0.25.

| Arm | BPW | PPL | T | FitPPL | KL | Hits | Top1% | Top5% | Set5% | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16.000000 | 28.304618 | 1.091038 | 27.274077 | 0.00000000 | 2048 | 100.0000 | 100.0000 | 100.0000 | . | . |
| nf | 5.732408 | 28.971424 | 1.095653 | 27.911237 | 0.05785239 | 1786 | 87.2070 | 86.3379 | 43.5547 | 24.641232 | 0.349726 |
| v4 | 5.735572 | 28.425148 | 1.092005 | 27.450393 | 0.04483249 | 1810 | 88.3789 | 87.5879 | 47.4121 | 19.546081 | 0.266140 |
| v5 | 5.735572 | 28.824463 | 1.098166 | 27.574265 | 0.02940090 | 1854 | 90.5273 | 90.1660 | 56.4453 | 19.480711 | 0.264884 |


| v5-vs | PPL | FitPPL | KL | Top1 | Top5 | Set5 | Speed | Efficiency | KL+Top1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4 | 2/8 | 3/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0.996656 | 0.995283 | PASS |
| nf | 5/8 | 5/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0.790574 | 0.757405 | PASS |

Fusion gate **PASS**. Both ratios must reach 0.995 against v4.

## Release loader check

| Arm | Matches | tok/s | tok/J | Speed | Efficiency |
| --- | --- | --- | --- | --- | --- |
| native | 21 | 19.593862 | 0.2653174 | 1.000000 | 1.000000 |
| v5 | 64 | 19.534716 | 0.2668997 | 0.996981 | 1.005964 |

Byte-sign comparison **PASS** at the same 0.995 floor.

## Board telemetry

Uncontrolled laptop. Board power excludes CPU and RAM. Temperature, fan speed and dynamic power limits can change between intervals.

| Stage | Units | Samples | Hz | Gap-ms | Peak-MiB | W | J/unit | Units/J | Wh | Live-B | Exit-MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ssclv-scalar | 13056 | 80474 | 100.02 | 505.2 | 4399.19 | 76.9595 | 4.743599 | 0.210810 | 17.203451 | 0 | 2 |
| ssclv-live | 12544 | 74751 | 100.03 | 615.9 | 4325.19 | 77.1863 | 4.599610 | 0.217410 | 16.027085 | 0 | 2 |
| columns-hybrid | 61600 | 121 | 123.84 | 54.8 | 555.19 | 14.9905 | 0.000294 | 3395.896100 | 0.005039 | 0 | 2 |
| equilibrium-11 | 1511424 | 5061 | 100.24 | 144.4 | 1991.19 | 74.4390 | 0.002493 | 401.189369 | 1.046488 | 0 | 2 |
| equilibrium-22 | 1511424 | 5026 | 100.40 | 101.4 | 1991.19 | 74.8787 | 0.002490 | 401.610351 | 1.045391 | 0 | 2 |
| equilibrium-33 | 1511424 | 5051 | 100.39 | 108.5 | 1991.19 | 74.6212 | 0.002494 | 401.002044 | 1.046977 | 0 | 2 |
| single-setup | 0 | 234 | 110.65 | 103.8 | 631.19 | 19.4537 | . | . | 0.012645 | 0 | 2 |
| single-direct | 1087488 | 7191 | 100.30 | 104.2 | 1185.19 | 76.3231 | 0.005047 | 198.143095 | 1.524555 | 0 | 2 |
| single-warm | 1112064 | 8418 | 100.15 | 118.0 | 1185.19 | 76.7554 | 0.005810 | 172.112029 | 1.794800 | 0 | 2 |
| language-11 | 876544 | 3207 | 100.77 | 152.7 | 1023.19 | 55.5617 | 0.002033 | 491.924448 | 0.494963 | 0 | 2 |
| language-22 | 876544 | 3278 | 100.45 | 173.4 | 1023.19 | 54.8639 | 0.002052 | 487.391276 | 0.499567 | 0 | 2 |
| language-33 | 876544 | 3208 | 100.58 | 169.5 | 1023.19 | 56.3000 | 0.002060 | 485.322216 | 0.501696 | 0 | 2 |
| quality-dense | 19456 | 12816 | 100.20 | 698.3 | 3333.19 | 35.4098 | 0.233250 | 4.287238 | 1.260589 | 0 | 2 |
| decode-dense | 1152 | 9322 | 100.26 | 442.7 | 5391.19 | 57.0942 | 4.620078 | 0.216447 | 1.478425 | 0 | 2 |
| native-dense | 76668 | 53311 | 100.04 | 1135.5 | 1713.19 | 44.3581 | 0.308444 | 3.242083 | 6.568821 | 0 | 2 |
| quality-hybrid | 19456 | 9484 | 100.25 | 506.0 | 3191.19 | 52.2531 | 0.254714 | 3.925974 | 1.376587 | 0 | 2 |
| decode-hybrid | 1152 | 8904 | 100.29 | 452.6 | 3531.19 | 63.7635 | 4.928505 | 0.202901 | 1.577122 | 0 | 2 |
| fusion-hybrid | 768 | 6626 | 100.13 | 182.2 | 3531.19 | 62.2430 | 5.370505 | 0.186202 | 1.145708 | 0 | 2 |
