# Measurements on held-out predictions

None of the three proposals met all its conditions. The projection fit reduced local error but assigned less probability to the observed text. Pilot corrections missed the target on unseen rows. Under pointer leakage, the stopping rule failed to improve on the margin policy across all seeds.

Each timing column divides the primary by the named arm within each round, then takes the median. Lower latency and higher speed and work per joule favour the primary. Work counts generated tokens or answered queries. Values are rounded for display. [Full precision and paired vectors](results/summary.json) include all controls. A plus marks a passed condition and a minus marks a failure.

## Text quality rules

Each primary must beat every control on KL and both perplexities, lose at most 0.10 percentage point of teacher agreement against raw and win at least 62.5% of windows separately on KL and both losses. Relative to raw, median latency must be at most 1.02 and tokens per joule at least 0.98. Each test has 2,048 targets. Every condition is required.

## Rank eight (FAIL)

The rank-eight fit lowered validation mean squared error (MSE) and teacher divergence. Raw and fitted perplexity both rose relative to the uncorrected projection. Folding a gain into each row also raised raw perplexity. The local error alone did not predict better text scores.

| Arm | KL | PPL | Fitted | Top1(%) | MSE | Latency | Speed | Work/J |
|---|---|---|---|---|---|---|---|---|
| raw | 0.0524651 | 20.5424635 | 19.9803067 | 87.5976562 | 0.2622688 | 1.0003781 | 0.9996220 | 0.9999665 |
| gain | 0.0522795 | 20.5881750 | 20.0138078 | 87.7929688 | 0.2452051 | 1.0001736 | 0.9998265 | 0.9967844 |
| rank8 | 0.0520406 | 20.6078450 | 20.0252170 | 87.5488281 | 0.1610434 | 1.0000000 | 1.0000000 | 1.0000000 |
| orth | 0.0523727 | 20.5851516 | 20.0113341 | 87.7441406 | 0.2491047 | 0.9993443 | 1.0006561 | 1.0038054 |
| scramble | 0.0523660 | 20.6064453 | 20.0172418 | 87.8417969 | 0.2055392 | 1.0002327 | 0.9997674 | 0.9996569 |
| dark | 0.0523628 | 20.6096017 | 20.0194063 | 87.8417969 | 0.2036684 | 1.0004850 | 0.9995153 | 1.0059417 |
| shuffle | 0.0534900 | 20.5576181 | 19.9660862 | 87.3046875 | 0.3244457 | 1.0003142 | 0.9996859 | 1.0008858 |

KL fell by 0.809256%. Raw NLL rose by 0.003177696 nats per token. The primary won 8 windows on KL, 1 on raw NLL and 1 on fitted NLL. Counts of changed greedy positions against raw in round order were [55, 0, 10, 0, 0, 0, 0].

![Projection loss changes on all eight windows](results/windows.svg)

The minimum reductions were 0.5% in KL and 0.0001 nats in raw NLL. Local MSE had to beat raw, the signed permutation (orth), the shuffled fit (scramble) and the fixed offset (dark). Shuffle is the signed offset null.

−consistency, −dark_joint, +energy, −gain_joint, +hardware, +kl_effect, +latency, +local, −orth_joint, −raw_effect, −raw_joint, +sampling, −scramble_joint, −shuffle_joint, +top1

### Why the scores diverged

At temperature one, the change in observed loss equals the change in teacher KL plus a signed term that depends on the observed label. The table gives rank eight minus raw in nats, with each sum divided by all 2,048 targets. The positive label term outweighed the KL reduction. The 2,027 targets outside the tail accounted for most of the loss increase.

| Subset | Count | ΔKL | ΔLabel | ΔNLL |
|---|---|---|---|---|
| tail | 21 | -4.7758981630803816e-05 | 0.00028078054641246964 | 0.0002330215647816658 |
| bulk | 2027 | -0.0003768182904436032 | 0.00332149297801414 | 0.0029446746875705365 |
| total | 2048 | -0.000424577272074407 | 0.0036022735244266094 | 0.0031776962523522023 |

The tail consists of the 21 labels with highest reference loss. A separate reference pass recovered these losses on the same test tokens because the original score file omitted them. This descriptive split was made after scoring and had no role in selection or timing.

## Prefix pilots (FAIL)

The pilot increased error over the static mean on both heads. A single pooled gain had a lower error ratio than separate gains. The online correction also raised teacher divergence and both perplexities relative to raw rounding. These observations apply to this prefix corruption and pilot spacing.

| Arm | KL | PPL | Fitted | Top1(%) | Latency | Speed | Work/J |
|---|---|---|---|---|---|---|---|
| raw | 0.0004997 | 15.9214146 | 15.9251924 | 98.5351562 | 0.9885490 | 1.0117081 | 1.0180084 |
| dark | 0.0005048 | 15.9327147 | 15.9362800 | 98.9257812 | 0.9886331 | 1.0114979 | 1.0115235 |
| neutral | 0.0007971 | 15.9045730 | 15.9055829 | 97.9980469 | 1.0409058 | 0.9617294 | 0.9575223 |
| shuffle | 0.0004947 | 15.9291687 | 15.9328744 | 98.6328125 | 1.0040905 | 0.9959798 | 0.9993743 |
| pilot | 0.0005126 | 15.9307917 | 15.9344140 | 98.3886719 | 1.0000000 | 1.0000000 | 1.0000000 |
| orth | 0.0005085 | 15.9409111 | 15.9446490 | 98.3886719 | 1.0411611 | 0.9604779 | 0.9609049 |
| scramble | 0.0005018 | 15.9407141 | 15.9442355 | 98.7304688 | 0.9937795 | 1.0063005 | 1.0173377 |
| iso | 0.0004904 | 15.9370055 | 15.9405868 | 98.4375000 | 1.0185064 | 0.9818349 | 0.9933594 |

KL rose by 2.568989%. Raw NLL rose by 0.000588790 nats per token. The primary won 12 windows on KL, 14 on raw NLL and 14 on fitted NLL. Counts of changed greedy positions against raw in round order were [0, 0, 0, 0, 0, 29, 0, 0].

Dark uses the fixed mean, neutral uses repeated spaces and shuffle permutes the mean. Orth permutes gains, scramble shuffles fitting targets and iso pools the gain. The minimum reductions were 2% in KL and 0.00001 nats in raw NLL.

| Gain | Overall | Head1 | Head2 |
|---|---|---|---|
| pilot | 1.0035719871520996 | 1.0056264400482178 | 1.001598596572876 |
| orth | 1.0122077465057373 | 1.0085594654083252 | 1.015712022781372 |
| scramble | 1.0050206184387207 | 1.0047807693481445 | 1.0052512884140015 |
| iso | 0.9997444748878479 | 0.9992121458053589 | 1.0002559423446655 |

These are sums of squared errors on the other 160 rows per record, divided by the corresponding sums for the static mean. The pilot needs an overall ratio at most 0.95, strictly below each gain control, and a ratio below one on each head.

−both_heads, −consistency, −dark_joint, +energy, +hardware, −iso_joint, −kl_effect, +latency, −neutral_joint, −orth_joint, −raw_effect, −raw_joint, +sampling, −scramble_joint, −shuffle_joint, −top1, −transfer

## Conditional stopping (FAIL)

The extra passes helped on two-hop queries. The dedicated four-pass predictor missed the required hard-query gain. On seed 22, innovation stopped on every hard query. Its speed advantage over margin came with higher loss. Validation used batches of 64 and dispatch used single histories. The saved records cannot isolate a numerical threshold effect from a change in the sample.

A and B use two and four dedicated passes. C uses all four shared passes. Margin uses the lead over the next answer. Small uses the negative squared update. Iso replaces the covariance by equal variances, perm reorders it, and scramble breaks the pairing with later changes. Innovation is the primary. Accuracy, hard accuracy and early exit rate are fractions.

B must exceed A by at least 10 percentage points overall and 25 on hard queries. Innovation must beat A on accuracy and NLL. Against both B and C it must stay within one percentage point of accuracy and 2% of NLL while reaching 1.25 times their speed and queries per joule.

Against margin it must lose nothing in accuracy, NLL, speed or efficiency and lower NLL by at least 0.5% or raise speed by at least 2%. Against each other adaptive control it needs strictly lower NLL, no accuracy loss, latency at most 1.02 and efficiency at least 0.98. Every seed must pass.

### Seed 11 (FAIL)

| Arm | Accuracy | Hard | NLL | Early | Latency | Speed | Work/J |
|---|---|---|---|---|---|---|---|
| A | 0.3886719 | 0.0323034 | 2.5325861 | 1.0000000 | 2.0557188 | 0.4864478 | 0.4864809 |
| B | 0.6635742 | 0.0323034 | 1.9412256 | 0.0000000 | 1.0898314 | 0.9175732 | 0.9188243 |
| C | 0.6635742 | 0.0323034 | 1.8730469 | 0.0000000 | 1.0820347 | 0.9241848 | 0.9291969 |
| margin | 0.6635742 | 0.0323034 | 1.8731247 | 0.0820312 | 1.0307307 | 0.9701855 | 0.9755586 |
| small | 0.6635742 | 0.0323034 | 1.8731085 | 0.0649414 | 1.0021373 | 0.9978672 | 1.0007603 |
| iso | 0.6635742 | 0.0323034 | 2.1673176 | 0.6679688 | 1.2998905 | 0.7692956 | 0.7686340 |
| perm | 0.6635742 | 0.0323034 | 1.8734071 | 0.3085938 | 1.0664980 | 0.9376483 | 0.9343487 |
| scramble | 0.6635742 | 0.0323034 | 1.8730469 | 0 | 0.9232181 | 1.0831677 | 1.0808653 |
| innovation | 0.6635742 | 0.0323034 | 1.8732037 | 0.1728516 | 1.0000000 | 1.0000000 | 1.0000000 |

The clean hard fraction with zero update was 1.000000. Validation chose a margin threshold of 6.05159664 and an innovation threshold of -0.0313465074. Their validation exit fractions were 0.087891 and 0.164551. Innovation exited early on 0 of 712 hard test queries.

−budget, +deep, +hardware, −iso, −margin, −need, −perm, +sampling, −scramble, +shallow, −small

### Seed 22 (FAIL)

| Arm | Accuracy | Hard | NLL | Early | Latency | Speed | Work/J |
|---|---|---|---|---|---|---|---|
| A | 0.3447266 | 0.0352941 | 2.8150109 | 1.0000000 | 1.5900837 | 0.6288977 | 0.6272396 |
| B | 0.6396484 | 0.0352941 | 2.0039045 | 0.0000000 | 0.8441585 | 1.1846117 | 1.1872966 |
| C | 0.6396484 | 0.0352941 | 1.7895869 | 0.0000000 | 0.8370581 | 1.1946602 | 1.2031757 |
| margin | 0.6396484 | 0.0352941 | 1.7901486 | 0.2792969 | 0.8823800 | 1.1332985 | 1.1409870 |
| small | 0.6396484 | 0.0352941 | 1.7898904 | 0.1479492 | 0.8068290 | 1.2394201 | 1.2457578 |
| iso | 0.6396484 | 0.0352941 | 1.7900839 | 0.2436523 | 0.7958667 | 1.2564917 | 1.2590519 |
| perm | 0.6396484 | 0.0352941 | 1.7902368 | 0.3100586 | 0.8233059 | 1.2146153 | 1.2112434 |
| scramble | 0.6396484 | 0.0352941 | 1.7962094 | 0.0087891 | 0.7140895 | 1.4003847 | 1.3989082 |
| innovation | 0.6396484 | 0.0352941 | 2.2985224 | 0.6582031 | 1.0000000 | 1.0000000 | 1.0000000 |

The clean hard fraction with zero update was 1.000000. Validation chose a margin threshold of 5.93793917 and an innovation threshold of -2.57337403. Their validation exit fractions were 0.284668 and 0.281738. Innovation exited early on 765 of 765 hard test queries.

−budget, −deep, +hardware, −iso, −margin, −need, −perm, +sampling, −scramble, +shallow, −small

### Seed 33 (FAIL)

| Arm | Accuracy | Hard | NLL | Early | Latency | Speed | Work/J |
|---|---|---|---|---|---|---|---|
| A | 0.3422852 | 0.0266480 | 2.7037617 | 1.0000000 | 2.0154567 | 0.4961655 | 0.4963289 |
| B | 0.6611328 | 0.0266480 | 1.7410784 | 0.0000000 | 1.0719257 | 0.9329005 | 0.9368672 |
| C | 0.6611328 | 0.0266480 | 1.6265126 | 0.0000000 | 1.0612571 | 0.9422787 | 0.9493068 |
| margin | 0.6611328 | 0.0266480 | 1.6268744 | 0.2485352 | 1.0981120 | 0.9106539 | 0.9176808 |
| small | 0.6611328 | 0.0266480 | 1.6266251 | 0.0805664 | 0.9899943 | 1.0101068 | 1.0147333 |
| iso | 0.6611328 | 0.0266480 | 1.6268448 | 0.2177734 | 0.9969983 | 1.0030107 | 1.0058251 |
| perm | 0.6611328 | 0.0266480 | 2.1634364 | 0.6630859 | 1.2704836 | 0.7871018 | 0.7863252 |
| scramble | 0.6611328 | 0.0266480 | 1.6265126 | 0 | 0.9032774 | 1.1070796 | 1.1032877 |
| innovation | 0.6611328 | 0.0266480 | 1.6268448 | 0.2177734 | 1.0000000 | 1.0000000 | 1.0000000 |

The clean hard fraction with zero update was 1.000000. Validation chose a margin threshold of 6.02404261 and an innovation threshold of -0.0420695879. Their validation exit fractions were 0.283203 and 0.248535. Innovation exited early on 0 of 713 hard test queries.

−budget, +deep, +hardware, −iso, −margin, −need, −perm, +sampling, −scramble, +shallow, −small

### What changed with path length

The first four columns after each arm give correct answers over queries at each hop count. The last two give the number of distinct predictions on three and four hops. A single predicted class can match some labels by chance.

| Seed | Arm | Hop1 | Hop2 | Hop3 | Hop4 | Choices3 | Choices4 |
|---|---|---|---|---|---|---|---|
| 11 | A | 656/656 | 117/680 | 9/366 | 14/346 | 1 | 1 |
| 11 | B | 656/656 | 680/680 | 9/366 | 14/346 | 1 | 1 |
| 11 | C | 656/656 | 680/680 | 9/366 | 14/346 | 1 | 1 |
| 11 | margin | 656/656 | 680/680 | 9/366 | 14/346 | 1 | 1 |
| 11 | innovation | 656/656 | 680/680 | 9/366 | 14/346 | 1 | 1 |
| 22 | A | 653/653 | 26/630 | 8/380 | 19/385 | 1 | 1 |
| 22 | B | 653/653 | 630/630 | 8/380 | 19/385 | 1 | 1 |
| 22 | C | 653/653 | 630/630 | 8/380 | 19/385 | 1 | 1 |
| 22 | margin | 653/653 | 630/630 | 8/380 | 19/385 | 1 | 1 |
| 22 | innovation | 653/653 | 630/630 | 8/380 | 19/385 | 1 | 1 |
| 33 | A | 645/645 | 37/690 | 10/374 | 9/339 | 1 | 1 |
| 33 | B | 645/645 | 690/690 | 10/374 | 9/339 | 1 | 1 |
| 33 | C | 645/645 | 690/690 | 10/374 | 9/339 | 1 | 1 |
| 33 | margin | 645/645 | 690/690 | 10/374 | 9/339 | 1 | 1 |
| 33 | innovation | 645/645 | 690/690 | 10/374 | 9/339 | 1 | 1 |

## Measurement checks

Uncontrolled laptop. GPU board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

| Stage | MinHz | MaxHz | Gap(ms) | Timed | WarmMinHz | WarmMaxHz | WarmGap(ms) | Warmup |
|---|---|---|---|---|---|---|---|---|
| lens | 99.9267 | 100.0029 | 12.4081 | PASS | n/a | n/a | n/a | n/a |
| pilot | 99.9876 | 100.0166 | 10.8995 | PASS | n/a | n/a | n/a | n/a |
| 11 | 99.9583 | 100.0174 | 11.3214 | PASS | 99.9733 | 100.0490 | 10.0916 | PASS |
| 22 | 99.9832 | 100.0162 | 11.4909 | PASS | 99.9862 | 100.0335 | 10.0698 | PASS |
| 33 | 99.9779 | 100.0162 | 11.9277 | PASS | 99.9746 | 100.1219 | 10.0818 | PASS |

All 356 timed deployment windows and 27 timed warmups passed. Each of the 6 whole-stage traces had one gap above 50 ms in the first second, outside the paired intervals. Whole-stage energy therefore fails the sampling check. All original samples are retained.

| Stage | Timed | Warmup | Samples | MinHz | MaxHz | Gap(ms) | Peak(MiB) | Live(B) | Post(MiB) | Util(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| lens | 49 | 0 | 31090 | 99.9267 | 100.0029 | 60.5367 | 3535.1875 | 0 | 2 | 0 |
| pilot | 64 | 0 | 8429 | 99.9876 | 100.0166 | 53.4830 | 1613.1875 | 0 | 2 | 0 |
| 11 | 81 | 9 | 7591 | 99.9583 | 100.0490 | 60.8146 | 1187.1875 | 0 | 2 | 0 |
| 22 | 81 | 9 | 7446 | 99.9832 | 100.0335 | 70.0785 | 1187.1875 | 0 | 2 | 0 |
| 33 | 81 | 9 | 7519 | 99.9746 | 100.1219 | 58.9564 | 1185.1875 | 0 | 2 | 0 |
| reference | 0 | 0 | 1126 | 100.0001 | 100.0001 | 54.6303 | 3187.1875 | 0 | 2 | 0 |

The second table includes setup through teardown as well as measured requests and timed warmups. The sample count includes brackets. The separate reference pass supplies only teacher losses. Whole-stage energy includes fitting and setup. Decision ratios use only paired deployment intervals. These fixed slices give no estimate of population significance.
