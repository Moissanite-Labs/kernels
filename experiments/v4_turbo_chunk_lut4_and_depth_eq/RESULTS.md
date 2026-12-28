# Four-bit decoding and adaptive depth

The measurements use one 8 GiB SM 86 GPU. Rates are medians across rounds. Each relative rate is the median of ratios within paired rounds.

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

| Test | Decision |
| --- | --- |
| Six comparisons against both NF4 controls | PASS |
| Prompt lookup across both suites | PASS |
| Adaptive depth across three seeds | PASS |

![Paired speed and energy efficiency ratios](results/paired.svg)

## Variation across rounds

| Comparison | Rounds | Min speed | Max speed | Min efficiency | Max efficiency |
| --- | --- | --- | --- | --- | --- |
| Turbo / Reference | 6 | 1.8688 | 1.9351 | 1.9226 | 2.0578 |
| Turbo / Matched NF4 | 6 | 1.4885 | 1.4938 | 1.5006 | 1.5750 |
| Turbo / Library NF4 | 6 | 1.1770 | 1.1818 | 1.0899 | 1.1770 |
| Turbo / Library NF4 cached | 6 | 1.0749 | 1.0811 | 1.0404 | 1.0713 |
| Lookup A / Turbo | 3 | 1.6432 | 1.6447 | 1.6247 | 1.7974 |
| Lookup B / Turbo | 3 | 0.9998 | 0.9999 | 0.9954 | 1.0071 |
| C / B, seed 11 | 5 | 1.3005 | 1.3036 | 1.2787 | 1.3045 |
| C / B, seed 22 | 5 | 1.2658 | 1.2931 | 1.2579 | 1.3003 |
| C / B, seed 33 | 5 | 1.2851 | 1.3030 | 1.2627 | 1.3049 |

The ranges describe the observed rounds. Power readings can lag a change in load, especially on short runs. Repeating a fixed set of prompts measures timing variation on those inputs.

## Where the time went

The first two columns give milliseconds per token with a host check after each replay and with queued replays. The remaining columns give device times from a separate four-step trace. Dense includes adapters and conditioning. Attention counts the attention kernel. Mean and reciprocal square root cover part of normalisation. Other includes the remaining elementwise work.

| Path | Host check | Queued | Four-bit | Eight-bit | Dense | Attention | Mean and rsqrt | Other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | 50.201 | 50.377 | 34.903 | 2.415 | 4.475 | 0.217 | 0.932 | 7.107 |
| Matched NF4 | 40.314 | 40.434 | 24.909 | 2.417 | 4.493 | 0.220 | 0.944 | 7.203 |
| Library NF4 | 31.720 | 31.688 | 15.926 | 2.439 | 4.756 | 0.234 | 0.998 | 7.551 |

## Quality and decode

Eight windows contribute 2,048 predictions. The two v4 paths use identical prefill. The separate single-token comparison covers six prompts of 64 steps each.

| Path | KL | Top-1 % | Raw PPL | Fitted PPL | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | 0.0519495 | 87.9883 | 21.01633 | 20.26997 | 19.5738 | 0.266549 |
| Matched NF4 | 0.0604614 | 85.5957 | 21.20580 | 20.34183 | 24.7101 | 0.349526 |
| Library NF4 | 0.0600312 | 85.9863 | 21.23420 | 20.36548 | 31.2331 | 0.463778 |
| Turbo | 0.0519495 | 87.9883 | 21.01633 | 20.26997 | 36.8849 | 0.540099 |
| Library NF4 cached | 0.0600312 | 85.9863 | 21.23420 | 20.36548 | 34.1554 | 0.513074 |

Turbo changed 0 of 384 greedy choices. The largest absolute logit difference was 0. Full logit hashes matched in 6 of 6 rounds.

| Turbo divided by | Speed | Efficiency | Strict wins out of six |
| --- | --- | --- | --- |
| Reference | 1.8804 | 2.0256 | 2 |
| Matched NF4 | 1.4891 | 1.5357 | 6 |
| Library NF4 | 1.1797 | 1.1670 | 6 |
| Library NF4 cached | 1.0789 | 1.0541 | 6 |

The first kernel used a 16-entry table and recomputed conditioning. It reached 30.915 tok/s, or 0.9895 times the library speed and 0.9405 times its efficiency. The final variant uses a table of pairs and caches conditioning. The extra cached library row tests the same optimisation on the control.

## Verification

The serial path processes one vector at a time. A chunk processes the full width. Rates count vectors per second through the projection inventory. The mismatch count compares both paths with the scalar reference. The value count includes each output once.

| Projection | Width | Values | Mismatches | Serial | Chunk | Speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| LUT4 | 4 | 3018880 | 0 | 151.43 | 369.70 | 2.4829 |
| LUT4 | 6 | 4528320 | 0 | 150.59 | 429.99 | 2.8553 |
| LUT4 | 8 | 6037760 | 0 | 148.03 | 423.05 | 2.8578 |
| BF16 | 4 | 518144 | 0 | 2000.81 | 4736.58 | 2.3665 |
| BF16 | 6 | 777216 | 0 | 2027.85 | 4502.86 | 2.2205 |
| BF16 | 8 | 1036288 | 0 | 2042.59 | 5817.04 | 2.8480 |

| Suite | Path | tok/s | tok/J | Speed vs Turbo | Efficiency vs Turbo |
| --- | --- | --- | --- | --- | --- |
| A | Turbo | 36.1720 | 0.472305 | 1.0000 | 1.0000 |
| A | Lookup | 59.4579 | 0.782268 | 1.6438 | 1.6530 |
| A | Reference | 19.3712 | 0.245722 | 0.5347 | 0.5203 |
| B | Turbo | 36.1375 | 0.457081 | 1.0000 | 1.0000 |
| B | Lookup | 36.1317 | 0.459550 | 0.9999 | 1.0054 |

| Prompt | Blocks | Accepted | Scalar steps | Speed vs Turbo | Efficiency vs Turbo |
| --- | --- | --- | --- | --- | --- |
| Code edit | 45 | 312 | 27 | 1.9262 | 1.8419 |
| CSV | 24 | 147 | 213 | 1.2573 | 1.2955 |
| Quotation | 45 | 315 | 24 | 1.9580 | 2.0193 |
| Potluck | 0 | 0 | 384 | 1.0000 | 1.0106 |
| City | 0 | 0 | 384 | 0.9993 | 0.9996 |
| Essay | 0 | 0 | 384 | 1.0002 | 1.0010 |

Block, acceptance and scalar counts cover all three rounds per prompt. The suite decision uses the pooled time and joules for all three prompts in each round.

Suite A (PASS). All 384 tokens and all three final caches matched in each of three rounds. It accepted 774 of 798 proposed tokens. A suffix search averaged 7.85 microseconds over 345 calls.

Suite B (PASS). All 384 tokens and all three final caches matched in each of three rounds. No suffix qualified for verification. A suffix search averaged 5.27 microseconds over 1089 calls.

On A, lookup reached 3.0730 times the reference speed and 3.1815 times the reference efficiency. The host draft uses no device memory. The width-8 verifier reserves 410.48 MiB for state snapshots, in addition to graph storage.

On the prose prompts the host always fell back to the scalar graph. These prompts measure the cost of a missed lookup. They give no estimate of the penalty from a misleading match.

## Adaptive depth

Each token scored here is one answer after a fresh 128-position history. Loss is mean negative log probability in nats. Accuracy on hard queries covers chains of three and four hops.

| Seed | Arm | Accuracy % | Hard % | Loss | tok/s | tok/J |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | A | 66.5039 | 2.9703 | 1.2367736 | 5424.25 | 70.7362 |
| 11 | B | 100.0000 | 100.0000 | 0.0638951 | 2882.68 | 37.5131 |
| 11 | C | 100.0000 | 100.0000 | 0.0620105 | 3753.90 | 48.9372 |
| 22 | A | 64.8926 | 2.4423 | 1.2866647 | 5436.26 | 70.8456 |
| 22 | B | 100.0000 | 100.0000 | 0.0623335 | 2887.79 | 37.6856 |
| 22 | C | 100.0000 | 100.0000 | 0.0618672 | 3731.65 | 48.5465 |
| 33 | A | 66.8945 | 4.2373 | 1.2384543 | 5447.02 | 71.3784 |
| 33 | B | 100.0000 | 100.0000 | 0.0618897 | 2890.43 | 37.8590 |
| 33 | C | 100.0000 | 100.0000 | 0.0616986 | 3760.19 | 49.1271 |

| Seed | Margin | Early % | C/B speed | C/B efficiency | Identical repeats | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 0.25 | 65.48 | 1.3021 | 1.3011 | PASS | PASS |
| 22 | 0.25 | 64.01 | 1.2921 | 1.2881 | PASS | PASS |
| 33 | 0.25 | 65.43 | 1.3016 | 1.2904 | PASS | PASS |

## Board measurements

Stage totals include loading, compilation and cleanup. The rate comparisons above use synchronised measurement windows alone. Peak and post-exit memory are in MiB.

| Stage | Hz | Mean W | Wh | Peak | Post |
| --- | --- | --- | --- | --- | --- |
| profile_run-base | 100.00 | 32.915 | 0.27531 | 3679.19 | 2 |
| quality-final | 100.00 | 50.616 | 0.80758 | 3311.19 | 2 |
| micro-tiles | 100.00 | 52.519 | 0.33485 | 4771.19 | 2 |
| decode-paired | 100.00 | 55.858 | 1.94596 | 3719.19 | 2 |
| micro-pairs | 100.00 | 50.277 | 0.32497 | 4771.19 | 2 |
| decode-final | 100.00 | 57.722 | 2.26733 | 3715.19 | 2 |
| depth-11 | 100.00 | 69.512 | 0.47868 | 1163.19 | 2 |
| depth-22 | 100.00 | 69.722 | 0.48134 | 1163.19 | 2 |
| depth-33 | 100.00 | 68.119 | 0.48253 | 1163.19 | 2 |
| spec-lookup | 100.00 | 72.816 | 4.28521 | 4219.19 | 2 |

Each stage ended with zero live tensor bytes. The [summary](results/summary.json) includes the paired rates and the largest sampling gap for each stage.
