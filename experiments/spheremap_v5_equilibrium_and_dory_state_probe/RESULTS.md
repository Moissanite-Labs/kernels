# Measured results

## Why raw perplexity and teacher agreement differ

On Qwen, grouped v5 scored 8.478 PPL and 132.60 tokens per second. It beat NF4 on all five checks. The five speeds ranged from 131.96 to 133.72. Both formats kept dense embeddings. Version 5 used 4.263 bits per projection weight. The sign vector already in the input transform carries the inverse activation scale, so the change adds no kernel launch or vector read.

Qwen used the same 4,096 test targets as the earlier benchmark. Scoring the head in batches of 32 and resolving tied tokens can affect the last digits. Version 5 won seven of eight windows against NF4. On Gemma, grouped v5 won 26 of 32 windows covering 16,384 targets. These are small samples from different texts.

Let p be the teacher distribution, y the observed next token as a one-hot vector and Δz the change in logits after quantisation. Subtracting the two log probabilities gives an identity for each prediction.

```text
change in text loss = KL(teacher || quantised) + (p - y) · Δz
```

The residual column gives the last term in nats. For Qwen, NF4 cost 0.00708 more KL than adaptive. The residual fell by 0.01612, giving a net gain of 0.00904 in text loss. For Gemma against v4, the corresponding numbers were +0.01144 and −0.02850. Against BF16, NF4 paid 0.31453 KL and gained 0.38713 through the residual. That explains its 0.07260 lower mean loss.

### Tests of the mechanism

* Qwen NF4 reduced the average logit spread from 2.939 to 2.904. Adaptive reached 2.906. Matching the teacher’s spread at every position left NF4 ahead of adaptive by 0.071 PPL. The ratio column averages the teacher spread divided by the candidate spread across positions.

* Gemma NF4 increased the spread from 2.817 to 2.917 while raising entropy from 1.025 to 1.134. A single shrinkage factor cannot account for both observations. Validation temperature fitting put BF16 ahead of NF4 by 1.768 PPL and v4 ahead by 0.267. Grouped v5 reached 55.775, ahead of all three.

* Replacing group scales with row scales raised Qwen NF4 PPL from 8.643 to 9.276. On Gemma it lowered PPL from 172.391 to 169.565 while doubling KL. NF4 and v4 already used groups of 64 in the original comparison. Group size alone cannot explain their ordering.

* Restoring high activation columns switched the Qwen ranking between NF4 and adaptive. The same intervention left Gemma NF4 ahead of v4 on raw PPL. These columns matter, but the experiment does not identify a single cause across models.

We also summed squared column errors weighted by mean squared validation input. This estimate ignores correlations between channels. On Qwen, the top 1% accounted for 60.59% of v4’s weighted error and 7.87% of v5’s. On Gemma those shares were 37.39% and 16.83%. The repair rows use extra precision and are excluded from the joint gate.

### Qwen


| Format | Bits | α | PPL | KL | Top1% | Top5% | σ | Entropy | T* | Calibrated | Matched | Ratio | Residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16 | 16.0000 | · | 8.2070 | 0.00000 | 100.0000 | 100.0000 | 2.9394 | 2.0290 | 1.0271 | 8.2013 | 8.2070 | 1.0000 | 0.00000 |
| nf4 | 4.2503 | 0.0000 | 8.6429 | 0.07353 | 87.6465 | 85.3223 | 2.9042 | 2.1198 | 1.0051 | 8.6418 | 8.6460 | 1.0116 | -0.02177 |
| adaptive | 4.2503 | 0.0000 | 8.7214 | 0.06645 | 89.2334 | 86.5869 | 2.9061 | 2.1156 | 1.0085 | 8.7189 | 8.7174 | 1.0114 | -0.00566 |
| v4 | 4.2625 | 0.0000 | 8.8198 | 0.07575 | 86.8652 | 85.5225 | 2.9185 | 2.0807 | 1.0264 | 8.8094 | 8.8134 | 1.0071 | -0.00374 |
| nf4_row | 4.0079 | 0.0000 | 9.2759 | 0.16089 | 81.6650 | 78.7598 | 2.9709 | 2.1520 | 1.0328 | 9.2727 | 9.2610 | 0.9887 | -0.03846 |
| v4_row | 4.0204 | 0.0000 | 8.9698 | 0.09549 | 85.7910 | 83.2910 | 2.8951 | 2.1467 | 1.0059 | 8.9680 | 8.9783 | 1.0153 | -0.00661 |
| v5 | 4.2625 | 0.5000 | 8.4782 | 0.03393 | 91.3330 | 89.1748 | 2.9309 | 2.0780 | 1.0242 | 8.4753 | 8.4855 | 1.0030 | -0.00143 |
| v5_row | 4.0204 | 0.2500 | 8.7150 | 0.05958 | 87.9883 | 86.0742 | 2.9109 | 2.0790 | 1.0345 | 8.7089 | 8.7199 | 1.0098 | 0.00047 |
| nf4 repair | · | · | 8.4788 | 0.04082 | 90.8447 | 87.9932 | 2.9302 | 2.0744 | 1.0133 | 8.4746 | 8.4884 | 1.0029 | -0.00824 |
| adaptive repair | · | · | 8.4322 | 0.02854 | 91.4795 | 89.6875 | 2.9141 | 2.0598 | 1.0254 | 8.4271 | 8.4436 | 1.0087 | -0.00147 |
| v4 repair | · | · | 8.4180 | 0.03231 | 91.5527 | 89.1455 | 2.9281 | 2.0361 | 1.0312 | 8.4088 | 8.4179 | 1.0041 | -0.00692 |
| v5 repair | · | · | 8.4789 | 0.03147 | 91.8457 | 89.4141 | 2.9347 | 2.0668 | 1.0281 | 8.4747 | 8.4862 | 1.0017 | 0.00112 |


| Format | tok/s | tok/J |
| --- | --- | --- |
| fp16 | 84.81 | 1.2272 |
| nf4 | 130.67 | 1.8758 |
| adaptive | 131.02 | 1.8974 |
| v4 | 132.96 | 1.9707 |
| v5 | 132.6 | 1.9253 |
| v5_row | 134.25 | 1.9892 |

### Gemma


| Format | Bits | α | PPL | KL | Top1% | Top5% | σ | Entropy | T* | Calibrated | Matched | Ratio | Residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16.0000 | 0.0000 | 185.3713 | 0.00000 | 100.0000 | 100.0000 | 2.8171 | 1.0248 | 1.6862 | 59.0672 | 185.3713 | 1.0000 | 0.00000 |
| nf4 | 4.2500 | 0.0000 | 172.3910 | 0.31453 | 78.5889 | 77.7087 | 2.9166 | 1.1345 | 1.6487 | 60.8352 | 159.8277 | 0.9738 | -0.38713 |
| nf4_row | 4.0077 | 0.0000 | 169.5645 | 0.63643 | 70.0928 | 68.8110 | 2.9395 | 1.2391 | 1.5507 | 65.2641 | 159.5949 | 0.9667 | -0.72556 |
| v4 | 4.2611 | 0.0000 | 175.3570 | 0.30309 | 78.7292 | 78.1348 | 2.8554 | 1.0946 | 1.6461 | 60.5682 | 173.9227 | 0.9898 | -0.35862 |
| v4_row | 4.0187 | 0.0000 | 202.5454 | 0.43088 | 74.7864 | 74.2236 | 3.0160 | 1.1221 | 1.6928 | 66.5648 | 161.9824 | 0.9358 | -0.34228 |
| v5 | 4.2611 | 0.2500 | 153.7399 | 0.20184 | 83.0322 | 81.8823 | 2.8054 | 1.0837 | 1.6468 | 55.7746 | 161.8790 | 1.0063 | -0.38894 |
| v5_row | 4.0187 | 0.2500 | 189.0406 | 0.28633 | 79.3762 | 78.7671 | 2.9187 | 1.0395 | 1.6602 | 59.3159 | 166.3486 | 0.9682 | -0.26673 |
| nf4 repair | · | 0.0000 | 165.4057 | 0.22932 | 81.9031 | 80.7532 | 2.8587 | 1.1082 | 1.6199 | 58.4977 | 162.8958 | 0.9907 | -0.34328 |
| v4 repair | · | 0.0000 | 168.3098 | 0.17740 | 83.9050 | 82.6318 | 2.8854 | 1.0829 | 1.6571 | 58.5312 | 156.8047 | 0.9781 | -0.27395 |

## Recurrent models

Each model has 15,273,984 parameters and saw 3,145,728 training tokens. The same seed produced the same batch sequence in all three arms. Each speed and efficiency ratio compares a rule against the same model at four passes. The tables give means and sample standard deviations across three seeds.

The standard arm rose from 82.53 PPL at four passes to 147.96 at eight. Arm B stayed at 83.05 and C stayed at 83.23. Their depth stability came with a small increase in mean four pass PPL relative to A.

Arm B passed both rules on every seed with no test flips and all 3,072 generated tokens intact. The strict rule checked pass three on seeds 11 and 22 and pass two on seed 33. That difference accounts for much of the variation in speed. The 0.5% rule checked pass two throughout and reached 1.863 times the speed.

Arm C passed the 0.5% rule on all three seeds. It kept 3,068 of 3,072 live choices at 1.883 times the speed and 1.878 times the tokens per joule. All four differences occurred at the end of one completion on seed 22. Its strict rule kept all 3,072 positions but fell short at 1.140 times the speed.

The small models often repeated tokens. Each seed generated 16 short completions. These numbers measure agreement with the fixed decoder on those prompts. They do not measure how useful the text was. The strong step cap also leaves little room for later passes to improve the model. A separately trained two pass baseline would answer a different question about training efficiency.

The gate checks the hidden state once at the selected pass. The table reports validation and test flips out of 4,096 each and live matches out of 1,024. A rule can be exact on validation and still change a generated sequence. Each timing includes the host decision and one vocabulary projection per token.


| Arm | Rule | PPL4 | PPL8 | Ratio | tok/s | tok/J | Speed | Efficiency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | fixed | 82.53 ± 1.37 | 147.96 ± 6.94 | 1.7921 ± 0.0564 | 734.9 ± 1.4 | 11.27 ± 0.06 | 1 | 1 |
| A | strict | · | · | · | 718.6 ± 0.5 | 11.02 ± 0.03 | 0.978 ± 0.002 | 0.978 ± 0.003 |
| A | budget | · | · | · | 722.2 ± 5.0 | 11.08 ± 0.11 | 0.983 ± 0.005 | 0.983 ± 0.006 |
| B | fixed | 83.05 ± 0.16 | 83.05 ± 0.16 | 1.0000 ± 0.0000 | 714.3 ± 0.8 | 11.04 ± 0.04 | 1 | 1 |
| B | strict | · | · | · | 1054.9 ± 239.0 | 16.21 ± 3.74 | 1.477 ± 0.336 | 1.469 ± 0.338 |
| B | budget | · | · | · | 1330.9 ± 7.1 | 20.54 ± 0.04 | 1.863 ± 0.011 | 1.861 ± 0.007 |
| C | fixed | 83.23 ± 0.13 | 83.23 ± 0.13 | 1.0000 ± 0.0000 | 690.1 ± 0.8 | 10.80 ± 0.02 | 1 | 1 |
| C | strict | · | · | · | 786.5 ± 103.5 | 12.30 ± 1.58 | 1.140 ± 0.149 | 1.139 ± 0.148 |
| C | budget | · | · | · | 1299.5 ± 0.2 | 20.29 ± 0.09 | 1.883 ± 0.002 | 1.878 ± 0.007 |


| Run | Rule | Pass | Threshold | ValFlips | TestFlips | LivePass | Match/1024 | Speed | Efficiency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A11 | strict | 2 | 8.6223936 | 0 | 1 | 4.000 | 1024 | 0.980 | 0.980 |
| A11 | budget | 3 | 5.931159 | 20 | 18 | 3.997 | 1024 | 0.977 | 0.977 |
| A22 | strict | 3 | 3.9952845 | 0 | 0 | 4.000 | 1024 | 0.977 | 0.978 |
| A22 | budget | 3 | 5.8162883 | 20 | 21 | 3.957 | 933 | 0.987 | 0.990 |
| A33 | strict | 3 | 4.8269157 | 0 | 1 | 4.000 | 1024 | 0.976 | 0.975 |
| A33 | budget | 3 | 5.9399162 | 20 | 27 | 3.963 | 882 | 0.985 | 0.982 |
| B11 | strict | 3 | 0.0042659975 | 0 | 0 | 3.000 | 1024 | 1.289 | 1.285 |
| B11 | budget | 2 | 0.35549996 | 1 | 0 | 2.000 | 1024 | 1.875 | 1.867 |
| B22 | strict | 3 | 0.0042788999 | 0 | 0 | 3.000 | 1024 | 1.277 | 1.263 |
| B22 | budget | 2 | 0.35657705 | 1 | 0 | 2.000 | 1024 | 1.852 | 1.853 |
| B33 | strict | 2 | 0.35827476 | 0 | 0 | 2.000 | 1024 | 1.865 | 1.859 |
| B33 | budget | 2 | 0.35827476 | 0 | 0 | 2.000 | 1024 | 1.864 | 1.863 |
| C11 | strict | 2 | 0.01265318 | 0 | 0 | 3.463 | 1024 | 1.131 | 1.132 |
| C11 | budget | 2 | 0.015794608 | 1 | 0 | 2.000 | 1024 | 1.884 | 1.886 |
| C22 | strict | 2 | 0.011076264 | 0 | 0 | 3.965 | 1024 | 0.995 | 0.996 |
| C22 | budget | 2 | 0.015977747 | 1 | 0 | 2.000 | 1020 | 1.885 | 1.875 |
| C33 | strict | 3 | 0.00019014919 | 0 | 0 | 3.000 | 1024 | 1.292 | 1.291 |
| C33 | budget | 2 | 0.015845785 | 2 | 1 | 2.000 | 1024 | 1.880 | 1.874 |

The spectral norm includes the readout scaling for C. Each ratio is the largest observed step length relative to the preceding one on the test set. The last columns count how many of 4,096 margins exceeded the bound at each pass. None of those positions flipped.


| Run | Norm | Max2/1 | Max3/2 | Max4/3 | Certified1 | Certified2 | Certified3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A11 | 18.965 | 1.299490 | 1.294425 | 1.203106 | 0 | 0 | 0 |
| A22 | 18.930 | 1.113105 | 1.299568 | 0.992674 | 0 | 0 | 0 |
| A33 | 19.057 | 1.292073 | 1.353721 | 1.191418 | 0 | 0 | 0 |
| B11 | 19.137 | 0.012000 | 0.012000 | 0.012032 | 73 | 3680 | 4096 |
| B22 | 19.109 | 0.012000 | 0.012000 | 0.012031 | 67 | 3693 | 4091 |
| B33 | 19.268 | 0.012000 | 0.012000 | 0.012030 | 68 | 3714 | 4095 |
| C11 | 432.109 | 0.012000 | 0.012000 | 0.012061 | 68 | 3716 | 4092 |
| C22 | 431.717 | 0.012000 | 0.012000 | 0.012056 | 60 | 3696 | 4090 |
| C33 | 435.036 | 0.012000 | 0.012000 | 0.012065 | 54 | 3708 | 4090 |

## Why a better third pass still changes the continuation

Rank 128 had the best isolated agreement. Rank 256 gave the lowest text loss and KL. Both fit a correction to the third state. The small network used 128 hidden units and a GELU activation. All timings use rank 256.

The fixed graph produced 19.42 tokens per second. The margin rule reached 20.42. The stress rule reached 20.85 but kept just 36 of 384 generated positions. No rule cleared 20.5 with high agreement.

To measure feedback, each policy ran again with the fixed graph's outputs as inputs. The margin rule missed five tokens on those prefixes. With its own prefixes it missed 214. For cosine the counts were four and 118. The first cosine disagreement came at position nine of prompt one. Both other prompts matched throughout.

All nine mismatches for the two conservative rules on fixed prefixes occurred on tokens that ran all four passes. A correct early token can still leave a wrong state for the next step. On this trace the distinction matters more than the immediate accuracy of the bridge.

The alternating exit control holds the input and bridge schedule fixed. Copying third pass attention keys and values alone flipped one of the next 64 full predictions. Freezing the fourth pass convolution and recurrent state alone flipped ten.

The model has three fourth pass attention cache pairs and 22 other recurrent tensors. The control isolates those two groups on one 128 token sequence. It does not assign every live error to one group.

The probe and cached quality rows cover different test positions. The probe starts from a fresh beginning token. The cached rows cover four blocks of 128 targets after a prefix. Timed generation uses three other prompts. Peak memory in the timing table covers decode only.

The reference scored 11.178 PPL on the isolated probe.


| Map | Match/512 | PPL | KL |
| --- | --- | --- | --- |
| identity | 27 | 8094.334 | 6.34617 |
| 128 | 355 | 17.084 | 0.48034 |
| 256 | 348 | 16.363 | 0.42484 |
| mlp | 288 | 27.252 | 0.90731 |


| Rule | Live/384 | Replay/384 | Exit% | tok/s | tok/J | PeakMiB | PPL | KL | Forced/512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 384 | 384 | 0 | 19.41861 | 0.24352 | 3861.1875 | 16.37112 | 0.0 | 512 |
| cosine | 266 | 380 | 2.08333 | 19.57288 | 0.24558 | 3861.1875 | 16.38053 | 0.00316 | 504 |
| margin | 170 | 379 | 57.03125 | 20.41601 | 0.25595 | 3861.1875 | 16.35122 | 0.02459 | 488 |
| stress | 36 | 368 | 35.41667 | 20.85435 | 0.26132 | 3861.1875 | 17.59472 | 0.12838 | 433 |


| Changed | Flips/64 | KL |
| --- | --- | --- |
| repair | 0 | 0.0 |
| kv | 1 | 0.003609 |
| dynamic | 10 | 0.105222 |
| both | 10 | 0.113454 |

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
