# Which work could the model skip?

**Exact decoding passed parity and failed the speed and energy targets.** Every round matched 384 of 384 tokens on each prompt set. Final cache hashes agreed on 108 of 108 paired prompt runs. The fixed control also matched the earlier standard tokens and cache hashes in 54 of 54 runs.

The highest speed ratio was 0.51608× at depth 2 and width 4 on the fresh set. Speed and efficiency each had to reach 1.15× on both sets. Even the best setting fell to 0.41657× on its weakest comparison.

**Keep v4.** SphereMap v5.1 improved KL and Top-1 against both controls. Raw perplexity fell against NF4 but rose against v4. Fitted perplexity rose against both. Speed reached 99.48660% of v4 and tokens per board joule reached 99.34481%. Each had to reach 99.5%.

**Two passes won on all three seeds.** Adaptive depth beat four passes on perplexity and delivered over 1.54× the speed and board efficiency. The dedicated two-pass model gave lower perplexity, higher throughput and more tokens per joule than every adaptive setting.

## Exact speculative decoding

The decoder (SSCLV) reused the first d passes and skipped the output layers while drafting. Clearing 5,474,304 later cache elements at depth two and 2,737,152 at depth three left the early states and histories unchanged. Maximum absolute differences were 0.0 and 0.0. This test held the next input fixed. A changed prediction could still alter that input.

Each head occupied 14,723,072 bytes. Each setting ran three paired rounds per set. The token column gives the lowest match count in any round. The cache column counts matches across all nine paired hashes per set. The absolute columns give median rates. Ratios are medians of paired ratios throughout.

| d | W | Set | Tokens /384 | Caches /9 | Fixed tok/s | Fixed tok/J | SSCLV tok/s | SSCLV tok/J | Speed × | Efficiency × |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 4 | standard | 384 | 9 | 19.40968 | 0.24513 | 8.11690 | 0.10231 | 0.41801 | 0.41657 |
| 2 | 4 | fresh | 384 | 9 | 19.40088 | 0.24528 | 10.01244 | 0.12619 | 0.51608 | 0.51446 |
| 2 | 6 | standard | 384 | 9 | 19.45887 | 0.24500 | 5.71778 | 0.07182 | 0.29384 | 0.29314 |
| 2 | 6 | fresh | 384 | 9 | 19.46355 | 0.24511 | 7.16303 | 0.08999 | 0.36806 | 0.36738 |
| 2 | 8 | standard | 384 | 9 | 19.45935 | 0.24531 | 4.45690 | 0.05591 | 0.22889 | 0.22794 |
| 2 | 8 | fresh | 384 | 9 | 19.46474 | 0.24523 | 5.56023 | 0.06977 | 0.28555 | 0.28450 |
| 3 | 4 | standard | 384 | 9 | 19.47507 | 0.24543 | 7.32978 | 0.09219 | 0.37707 | 0.37564 |
| 3 | 4 | fresh | 384 | 9 | 19.46241 | 0.24522 | 10.02609 | 0.12606 | 0.51513 | 0.51362 |
| 3 | 6 | standard | 384 | 9 | 19.46578 | 0.24560 | 5.09682 | 0.06400 | 0.26213 | 0.26119 |
| 3 | 6 | fresh | 384 | 9 | 19.45215 | 0.24507 | 7.05108 | 0.08860 | 0.36248 | 0.36150 |
| 3 | 8 | standard | 384 | 9 | 19.49834 | 0.24569 | 3.94249 | 0.04951 | 0.20229 | 0.20146 |
| 3 | 8 | fresh | 384 | 9 | 19.48230 | 0.24513 | 5.47788 | 0.06874 | 0.28112 | 0.28030 |

### What a rejected draft costs

At depth two and width four on fresh prompts, the decoder spent 102.48 ms drafting and 52.22 ms verifying a block. It committed 1.543 tokens on average. At that block time it needed 3.476 to reach the speed target.

A block accepts consecutive correct proposals up to the first error. Each block makes W minus one proposals and commits one correction or bonus token as well as the accepted proposals. The last two timing estimates show the tokens needed per block for 1.15× speed and the rate if all W positions commit.

| d | W | Set | Blocks | Accepted | % | Commit | Draft ms | Verify ms | Other ms | Need | Full tok/s | MiB/token | Kernels/token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 4 | standard | 903 | 225 | 8.306 | 1.2492 | 102.275 | 52.010 | 1.301 | 3.473 | 25.709 | 9800.975 | 16803.956 |
| 2 | 4 | fresh | 729 | 396 | 18.107 | 1.5432 | 102.483 | 52.216 | 1.104 | 3.476 | 25.673 | 7947.289 | 13606.477 |
| 2 | 6 | standard | 885 | 222 | 5.017 | 1.2508 | 152.050 | 71.896 | 1.009 | 5.034 | 26.672 | 13337.255 | 24182.383 |
| 2 | 6 | fresh | 705 | 405 | 11.489 | 1.5745 | 152.069 | 71.913 | 1.005 | 5.036 | 26.668 | 10652.734 | 19296.607 |
| 2 | 8 | standard | 867 | 222 | 3.658 | 1.2561 | 201.502 | 91.813 | 1.026 | 6.587 | 27.179 | 16712.013 | 31235.753 |
| 2 | 8 | fresh | 693 | 396 | 8.163 | 1.5714 | 201.439 | 91.833 | 1.032 | 6.588 | 27.183 | 13415.875 | 25034.133 |
| 3 | 4 | standard | 891 | 237 | 8.866 | 1.2660 | 141.713 | 31.680 | 1.247 | 3.911 | 22.904 | 11884.488 | 17736.310 |
| 3 | 4 | fresh | 651 | 474 | 24.270 | 1.7281 | 141.730 | 31.698 | 1.063 | 3.905 | 22.924 | 8726.570 | 13009.117 |
| 3 | 6 | standard | 870 | 237 | 5.448 | 1.2724 | 211.174 | 44.745 | 1.011 | 5.752 | 23.353 | 16714.952 | 25666.094 |
| 3 | 6 | fresh | 627 | 483 | 15.407 | 1.7703 | 211.377 | 44.735 | 1.033 | 5.752 | 23.333 | 12090.061 | 18548.107 |
| 3 | 8 | standard | 852 | 237 | 3.974 | 1.2782 | 280.280 | 57.635 | 1.173 | 7.603 | 23.593 | 21363.949 | 33298.547 |
| 3 | 8 | fresh | 612 | 477 | 11.134 | 1.7794 | 279.875 | 57.479 | 1.040 | 7.582 | 23.641 | 15427.106 | 24012.922 |

Times are mean synchronised wall intervals per block. Other includes setup, rewind, the host decision and commit. The fixed remainder contributes to overall rates, weight bytes and graph kernel counts per token. The full-acceptance estimate excludes the remainder. It is conditional on the measured times.

### Graph and weight counts

The fixed graph contains 6,118 kernel nodes and uses 5,525,097,568 logical weight bytes per token. A proposal graph runs W minus one times. The last input skips the draft head. Verification and commit run once each. Snapshot and rewind have no kernel nodes.

| d | W | Propose | Last | Verify | Commit | Kernels | Propose B | Last B | Verify B | Block B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 4 | 3026 | 3019 | 9032 | 146 | 21275 | 2479666272 | 2464975968 | 3060121600 | 12964096384 |
| 2 | 6 | 3026 | 3019 | 12872 | 146 | 31167 | 2479666272 | 2464975968 | 3060121600 | 17923428928 |
| 2 | 8 | 3026 | 3019 | 16712 | 146 | 41059 | 2479666272 | 2464975968 | 3060121600 | 22882761472 |
| 3 | 4 | 4283 | 4276 | 5496 | 146 | 22767 | 3479430240 | 3464739936 | 2060357632 | 15963388288 |
| 3 | 6 | 4283 | 4276 | 7832 | 146 | 33669 | 3479430240 | 3464739936 | 2060357632 | 22922248768 |
| 3 | 8 | 4283 | 4276 | 10168 | 146 | 44571 | 3479430240 | 3464739936 | 2060357632 | 29881109248 |

The first five count columns give graph kernel nodes. B denotes bytes. Hooks counted matrix payloads, scales, the embedding row and draft head parameters at capture. Repeated uses count separately. The tally excludes small auxiliary arrays, activation traffic and cache copies. These counts cannot establish physical memory traffic.

### BF16 projection timing

The first BF16 kernel matched its own scalar calls but differed from the library on 5,645 outputs. Matching each shape's reduction order cut this to 0 of 37,306,368 across 77 projections and three widths. The maximum difference was 0 units in the last place (ULP). The new kernel also matched its own width-one calls.

| W | Serial ms | Chunk ms | Speed × |
| --- | --- | --- | --- |
| 4 | 2.017784 | 0.842495 | 2.395009 |
| 6 | 2.976106 | 1.326385 | 2.244677 |
| 8 | 3.965837 | 1.369170 | 2.891785 |

Each time covers all 77 projections for W inputs. Serial runs the original single-token library calls. Chunk reuses each row for all W inputs. Each graph ran 16 warmups, then 256 replays per timed round. The table gives medians over five paired rounds. These times isolate the projections from the rest of the verifier.

## SphereMap four-bit weights

The earlier 4B fit used α = 0.25 and a 10% floor. Repeating the earlier test gave raw perplexity (PPL) of 28.425148 for v4 and 28.824463 for v5. Mean loss rose by 0.01395019 nats per token.

The hardest 21 positions under v4 contributed -0.00232533 nats per token. The other 2,027 contributed +0.01627552. Ranking by v5 instead gives +0.00373276 and +0.01021743. Both rankings put most of the increase outside the hardest 1%.

Restoring one layer at a time to v4 gave these changes in mean raw loss relative to v5. Negative changes favour the restored layer.

| Group | Restorations lowering loss | Mean absolute change | Largest decrease | Largest increase |
| --- | --- | --- | --- | --- |
| Input (14) | 4 | 0.0023487 | -0.0069470 at 0 | +0.0047915 at 1 |
| Shared (24) | 16 | 0.0017906 | -0.0071702 at 35 | +0.0039151 at 33 |
| Output (14) | 8 | 0.0022235 | -0.0068005 at 51 | +0.0024775 at 40 |

### Fresh test

Validation selected uniform weights, a 1% floor, α = 0.75 for layers 0 through 37 and α = 0.375 for the output layers. Raw and fitted validation PPL fell from 18.91051 and 18.46114 to 18.52445 and 18.07130. The gain disappeared on the fresh test.

| Fit | KL | Top-1 % | Raw PPL | Fitted PPL | Temperature | tok/s | tok/J | Speed × | Efficiency × |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v4 | 0.051950 | 87.988281 | 21.016333 | 20.269975 | 1.092005 | 19.601765 | 0.268010 | 1.000000 | 1.000000 |
| NF4 | 0.060461 | 85.595703 | 21.205797 | 20.341835 | 1.095653 | 24.722631 | 0.354999 | 1.260549 | 1.320701 |
| v5.1 | 0.048625 | 88.671875 | 21.100988 | 20.366473 | 1.094024 | 19.507708 | 0.267478 | 0.994866 | 0.993448 |

Each fresh window contained 256 tokens. The aggregate scores decide the test. Counting wins by window shows how often the direction changed across the text.

| Windows won by v5.1 | KL | Top-1 | Raw PPL | Fitted PPL |
| --- | --- | --- | --- | --- |
| Against v4 | 7/8 | 5/8 | 4/8 | 3/8 |
| Against NF4 | 8/8 | 7/8 | 5/8 | 5/8 |

Six paired rounds timed 64 generated tokens each from the first fresh window. The main comparison uses the same decoder for both fits. Against the original v4 loader the paired ratios were 0.996911× for speed and 0.994244× for tokens per joule. The small margins around the threshold leave the size of any hardware penalty uncertain.

## Causal language modelling

Each arm had 16,914,432 parameters and trained on 3,156,096 targets. Full WikiText-2 test perplexity covers 376,576 predictions. The rolling columns cover the 2,048 timed queries per round. A uses two passes and B uses four. C labels the target exit percentage. All three validation runs chose C80.

| Seed | Policy | Test PPL | Rolling PPL | Test exit % | Live exit % | tok/s | tok/J | Speed × | Efficiency × |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | A | 71.7517 | 58.5569 | 100.0000 | 100.0000 | 2367.1549 | 29.6946 | 1.90182 | 1.89742 |
| 11 | B | 85.2313 | 79.3867 | 0.0000 | 0.0000 | 1244.4298 | 15.6500 | 1.00000 | 1.00000 |
| 11 | C25 | 73.3872 | 61.9473 | 24.8064 | 28.9551 | 1331.6700 | 16.7084 | 1.06974 | 1.06864 |
| 11 | C50 | 73.8345 | 62.0944 | 50.0783 | 55.6641 | 1563.2909 | 19.5990 | 1.25521 | 1.25537 |
| 11 | C65 | 74.1378 | 62.1689 | 65.9219 | 70.1172 | 1724.5615 | 21.6145 | 1.38528 | 1.38014 |
| 11 | C80 | 74.4286 | 62.2842 | 81.8090 | 84.8633 | 1929.1512 | 24.1732 | 1.55023 | 1.54461 |
| 22 | A | 71.8259 | 58.3655 | 100.0000 | 100.0000 | 2363.2214 | 29.6352 | 1.89871 | 1.90540 |
| 22 | B | 87.9943 | 82.6787 | 0.0000 | 0.0000 | 1242.2489 | 15.5610 | 1.00000 | 1.00000 |
| 22 | C25 | 73.9454 | 60.6266 | 25.2602 | 29.5898 | 1335.7282 | 16.7825 | 1.07511 | 1.07423 |
| 22 | C50 | 74.3930 | 61.1867 | 50.3208 | 55.4688 | 1558.4279 | 19.5645 | 1.25384 | 1.25503 |
| 22 | C65 | 74.6894 | 61.5395 | 66.0501 | 70.2637 | 1724.0116 | 21.6165 | 1.38754 | 1.38664 |
| 22 | C80 | 74.9852 | 61.4205 | 81.8018 | 84.4727 | 1918.4144 | 24.0541 | 1.54431 | 1.54476 |
| 33 | A | 72.1549 | 57.0680 | 100.0000 | 100.0000 | 2362.2706 | 29.5710 | 1.90354 | 1.89991 |
| 33 | B | 86.0111 | 75.9718 | 0.0000 | 0.0000 | 1241.4415 | 15.5740 | 1.00000 | 1.00000 |
| 33 | C25 | 74.0260 | 60.0722 | 25.4432 | 30.3711 | 1341.3456 | 16.8169 | 1.07782 | 1.07875 |
| 33 | C50 | 74.5238 | 60.4895 | 49.9410 | 54.1992 | 1544.1188 | 19.3994 | 1.24333 | 1.24485 |
| 33 | C65 | 74.8266 | 60.5835 | 65.5429 | 70.1172 | 1718.5794 | 21.5518 | 1.38417 | 1.38383 |
| 33 | C80 | 75.1453 | 60.8192 | 81.5025 | 84.3262 | 1913.7434 | 24.0372 | 1.54135 | 1.54342 |

![Test perplexity against tokens per second and tokens per board joule for each policy and seed](results/pareto.svg)

More early exits raised throughput and efficiency while increasing perplexity within C. The adaptive policy had to beat A on perplexity, stay within 1.5% of B and reach 1.20× both rates against B. A dominated the entire curve on these three axes after one training epoch.

### Which predictions changed?

| Seed | Choice | Early | Switches | vs A | vs B | Flips | Compared | PPL vs A % | PPL vs B % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | C80 | 1738 | 540 | 539 | 696 | 134 | 1145 | 3.73089 | -12.67448 |
| 22 | C80 | 1730 | 527 | 468 | 723 | 161 | 1124 | 4.39848 | -14.78406 |
| 33 | C80 | 1727 | 535 | 480 | 740 | 135 | 1105 | 4.14443 | -12.63297 |

The first two counts give early exits in 2,048 rolling queries and depth switches between successive queries. The next two count disagreements with A and B. To isolate depth, we compared queries where C80 exited at two passes and C25 continued to four. A flip means the first choice changed on the same input.

Where every policy exited early, we have no four-pass prediction from C. The dispatcher matched direct execution on 16 checks per policy and seed. Repeating the same queries across five timed rounds gave identical recorded predictions, losses and decisions.

## Board observations

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

The 19 stages recorded 476,869 NVML readings within stage boundaries and 96.2326 Wh. Peak sampled memory was 4291.1875 MiB. The longest gap was 608.66 ms across stages and 18.87 ms inside timed windows. Every stage ended at zero allocated bytes and 2 MiB or less after exit.

Stage rates use the work count and energy across the entire stage. Training targets, projection inputs and generated tokens are different units. Use the timed comparisons above for inference. Zero in the timed gap column means the stage supplied no timed comparisons. Live B gives the final tensor allocation in bytes.

| Stage | Samples | Hz | Gap ms | Timed gap ms | Peak MiB | W | J/unit | Units/J | Wh | Live B | After MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| columns-aligned | 1152 | 99.999 | 50.966 | 0.000 | 555.188 | 20.800 | 0.003600 | 277.812020 | 0.066520 | 0 | 2 |
| columns-bf16 | 1247 | 100.000 | 59.208 | 0.000 | 555.188 | 20.102 | 0.003767 | 265.466738 | 0.069613 | 0 | 2 |
| columns-timing | 2528 | 100.000 | 61.265 | 12.032 | 729.188 | 56.607 | 0.031047 | 32.208903 | 0.397406 | 0 | 2 |
| decode-hybrid | 12021 | 100.000 | 70.063 | 11.693 | 3531.188 | 64.400 | 5.039833 | 0.198419 | 2.150329 | 0 | 2 |
| distill-heads | 5946 | 100.000 | 70.560 | 0.000 | 3479.188 | 70.958 | 0.005143 | 194.429846 | 1.171837 | 0 | 2 |
| independence-live | 926 | 102.629 | 386.401 | 0.000 | 3523.188 | 25.009 | 1.702843 | 0.587253 | 0.064330 | 0 | 2 |
| language-11 | 21289 | 100.000 | 66.615 | 10.159 | 1611.188 | 74.154 | 0.001394 | 717.244676 | 4.385127 | 0 | 2 |
| language-22 | 21151 | 100.000 | 54.025 | 10.161 | 1611.188 | 74.482 | 0.001391 | 718.737095 | 4.376021 | 0 | 2 |
| language-33 | 21306 | 100.000 | 52.900 | 16.998 | 1611.188 | 74.194 | 0.001396 | 716.292805 | 4.390954 | 0 | 2 |
| order-scalar | 52 | 99.999 | 73.516 | 0.000 | 593.188 | 13.438 | 0.024033 | 41.608677 | 0.001916 | 0 | 2 |
| quality-dev | 28027 | 100.000 | 54.799 | 0.000 | 3167.188 | 58.561 | 0.445216 | 2.246099 | 4.559015 | 0 | 2 |
| quality-diagnostic | 41357 | 100.057 | 608.656 | 0.000 | 3193.188 | 54.677 | 0.190367 | 5.253004 | 6.281274 | 0 | 2 |
| quality-final | 6630 | 100.000 | 70.935 | 0.000 | 3187.188 | 47.049 | 0.253845 | 3.939406 | 0.866459 | 0 | 2 |
| ssclv-24 | 41913 | 100.000 | 65.847 | 18.874 | 4055.250 | 74.803 | 6.803886 | 0.146975 | 8.708974 | 0 | 2 |
| ssclv-26 | 50404 | 100.000 | 67.585 | 15.843 | 4173.188 | 78.097 | 8.542497 | 0.117062 | 10.934396 | 0 | 2 |
| ssclv-28 | 61076 | 100.000 | 70.354 | 11.553 | 4291.188 | 78.082 | 10.349205 | 0.096626 | 13.246983 | 0 | 2 |
| ssclv-34 | 41845 | 100.000 | 69.439 | 12.025 | 4045.188 | 77.038 | 6.995694 | 0.142945 | 8.954488 | 0 | 2 |
| ssclv-36 | 53435 | 100.000 | 72.689 | 11.573 | 4153.188 | 77.792 | 9.020685 | 0.110856 | 11.546477 | 0 | 2 |
| ssclv-38 | 64564 | 100.000 | 68.425 | 17.666 | 4257.188 | 78.399 | 10.984737 | 0.091035 | 14.060463 | 0 | 2 |

The first two stages used a polling thread. Their longest gaps occurred outside timed comparisons. Later stages used a separate polling process under the same guard. The compressed traces retain the timestamps.

## Single-layer restorations

| Input | Change | Shared | Change | Shared | Change | Output | Change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | -0.00694700 | 14 | +0.00077013 | 26 | -0.00000878 | 38 | +0.00164672 |
| 1 | +0.00479150 | 15 | +0.00161489 | 27 | +0.00060198 | 39 | -0.00090479 |
| 2 | +0.00299959 | 16 | -0.00011403 | 28 | -0.00111100 | 40 | +0.00247747 |
| 3 | -0.00017977 | 17 | -0.00364127 | 29 | +0.00007258 | 41 | +0.00081421 |
| 4 | +0.00145118 | 18 | -0.00044483 | 30 | +0.00217845 | 42 | -0.00133385 |
| 5 | +0.00199398 | 19 | -0.00305701 | 31 | -0.00010968 | 43 | -0.00208669 |
| 6 | +0.00339094 | 20 | +0.00300732 | 32 | -0.00360328 | 44 | +0.00134366 |
| 7 | +0.00424109 | 21 | -0.00106023 | 33 | +0.00391514 | 45 | +0.00025939 |
| 8 | +0.00123365 | 22 | +0.00102394 | 34 | -0.00021148 | 46 | +0.00059942 |
| 9 | -0.00221446 | 23 | -0.00414555 | 35 | -0.00717023 | 47 | -0.00555411 |
| 10 | +0.00035861 | 24 | -0.00102229 | 36 | -0.00114833 | 48 | -0.00162159 |
| 11 | -0.00032442 | 25 | -0.00081819 | 37 | -0.00212438 | 49 | -0.00266649 |
| 12 | +0.00003209 |  |  |  |  | 50 | -0.00301970 |
| 13 | +0.00272358 |  |  |  |  | 51 | -0.00680048 |

## Validation sweep

The first 16 rows for each weighting cover the full grid. Its last row halves the output exponent of that weighting's best grid point.

| Weight | α | Floor | Tail α | KL | Top-1 % | Raw PPL | Fitted PPL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform | 0.15 | 0.01 | 0.15 | 0.037996 | 91.210938 | 19.604775 | 19.051400 |
| Uniform | 0.15 | 0.03 | 0.15 | 0.038911 | 91.308594 | 19.725574 | 19.168803 |
| Uniform | 0.15 | 0.05 | 0.15 | 0.040404 | 91.113281 | 19.720833 | 19.161965 |
| Uniform | 0.15 | 0.1 | 0.15 | 0.035748 | 91.015625 | 19.476046 | 18.956292 |
| Uniform | 0.3 | 0.01 | 0.3 | 0.033989 | 90.917969 | 19.142561 | 18.649618 |
| Uniform | 0.3 | 0.03 | 0.3 | 0.032916 | 91.992188 | 19.019952 | 18.537385 |
| Uniform | 0.3 | 0.05 | 0.3 | 0.034667 | 91.210938 | 19.188744 | 18.699227 |
| Uniform | 0.3 | 0.1 | 0.3 | 0.032333 | 91.308594 | 18.914246 | 18.449072 |
| Uniform | 0.5 | 0.01 | 0.5 | 0.046334 | 90.136719 | 19.567967 | 19.011272 |
| Uniform | 0.5 | 0.03 | 0.5 | 0.042404 | 90.136719 | 19.467191 | 18.923673 |
| Uniform | 0.5 | 0.05 | 0.5 | 0.040973 | 90.234375 | 19.415075 | 18.874732 |
| Uniform | 0.5 | 0.1 | 0.5 | 0.036917 | 90.625000 | 19.414211 | 18.874892 |
| Uniform | 0.75 | 0.01 | 0.75 | 0.040104 | 92.285156 | 18.891634 | 18.395015 |
| Uniform | 0.75 | 0.03 | 0.75 | 0.039092 | 92.285156 | 18.994085 | 18.483498 |
| Uniform | 0.75 | 0.05 | 0.75 | 0.037531 | 91.601562 | 18.961605 | 18.455214 |
| Uniform | 0.75 | 0.1 | 0.75 | 0.037546 | 91.601562 | 18.990004 | 18.487591 |
| Uniform | 0.75 | 0.01 | 0.375 | 0.036633 | 92.089844 | 18.524452 | 18.071296 |
| Weighted | 0.15 | 0.01 | 0.15 | 0.037747 | 90.136719 | 19.475457 | 18.949945 |
| Weighted | 0.15 | 0.03 | 0.15 | 0.036969 | 90.820312 | 19.400046 | 18.893300 |
| Weighted | 0.15 | 0.05 | 0.15 | 0.037821 | 90.722656 | 19.508951 | 18.984685 |
| Weighted | 0.15 | 0.1 | 0.15 | 0.039957 | 90.527344 | 19.478058 | 18.955260 |
| Weighted | 0.3 | 0.01 | 0.3 | 0.030792 | 91.308594 | 18.924880 | 18.465332 |
| Weighted | 0.3 | 0.03 | 0.3 | 0.030369 | 91.796875 | 18.882684 | 18.423118 |
| Weighted | 0.3 | 0.05 | 0.3 | 0.031302 | 91.699219 | 18.890522 | 18.431550 |
| Weighted | 0.3 | 0.1 | 0.3 | 0.030946 | 91.699219 | 18.914760 | 18.450134 |
| Weighted | 0.5 | 0.01 | 0.5 | 0.038822 | 90.820312 | 18.982073 | 18.556007 |
| Weighted | 0.5 | 0.03 | 0.5 | 0.041421 | 91.015625 | 19.136182 | 18.696018 |
| Weighted | 0.5 | 0.05 | 0.5 | 0.039109 | 90.332031 | 19.098673 | 18.649882 |
| Weighted | 0.5 | 0.1 | 0.5 | 0.039442 | 90.917969 | 19.199141 | 18.722656 |
| Weighted | 0.75 | 0.01 | 0.75 | 0.061219 | 90.039062 | 19.460790 | 19.039510 |
| Weighted | 0.75 | 0.03 | 0.75 | 0.057265 | 90.429688 | 19.469365 | 19.038212 |
| Weighted | 0.75 | 0.05 | 0.75 | 0.054119 | 89.843750 | 19.447287 | 19.013439 |
| Weighted | 0.75 | 0.1 | 0.75 | 0.058518 | 90.039062 | 19.386450 | 18.966402 |
| Weighted | 0.3 | 0.03 | 0.15 | 0.030636 | 91.894531 | 19.051382 | 18.609947 |
