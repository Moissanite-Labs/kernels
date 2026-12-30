# ComplexSpinor span-confidence eviction through 256K

**The frozen 32-slot reader and unlimited NL5 got the same prompts right and wrong across all 5,184 long tests.** SPANCONF-32 scored **1,099/1,152 at 64K, 1,101/1,152 at 128K and 541/576 at 256K**.
Priority preserved the facts even when the table filled.
The best policy for suppressing prose used the same score with an admission threshold.

At 256K this cut 53,152 prose writes to 98, with 541 answers correct.
It did lose one answer at 64K.
The trained gate scored 537/576 at 256K and admitted 502 prose writes.

**The trained gate failed zero archive regression.** Both gate sizes lost 19 answers on the 2K-4K grid and 21 on 4K-8K. The lost sets include ten shared 4K examples. All 30 distinct losses were missing required writes. The untrained span policies preserved every archived answer. Neither method reliably rejects negated statements.

**The forecast of a FIFO-128 cliff was falsified on the registered sample.** At 256K the observed range was 67-113 distinct native keys per prompt. All 576 streams exceeded 32 keys, none exceeded 128. FIFO-128 stayed at the unlimited ceiling. The 95% aspiration was missed even by the native unlimited reader at 256K. Four-hop and passive performance remain important limits.

![Exact retrieval, confidence distributions and serving](SPAN_CONFIDENCE_256K.svg)

## Decisions

| Bounded arm | G2 recovery | G4 archive | G6 paired | G6 pooled | Long diffs | Graph diffs |
| --- | --- | --- | --- | --- | --- | --- |
| FIFO-32 | Fail | Pass | 15/15 | 5/5 | 0 | 0 |
| FIFO-128 | outside 32 slots | Pass | 15/15 | 5/5 | 0 | 0 |
| SPANCONF-32 | Pass | Pass | 15/15 | 5/5 | 0 | 0 |
| TAU-SPANCONF-32 | Pass | Pass | 15/15 | 5/5 | 0 | 0 |
| SPANCONF-128 | outside 32 slots | Pass | 15/15 | 5/5 | 0 | 0 |
| CONTGATE-32 | Pass | Fail | 15/15 | 5/5 | 0 | 0 |
| CONTGATE-128 | outside 32 slots | Fail | 15/15 | 5/5 | 0 | 0 |

G1 **Pass**.
Every seed has at least 100 distinct scores at every length for both new methods.
G2 uses the registered six-suite aggregate separately at 64K, 128K and 256K.
Both primary 32-slot arms also clear 90% on the strict multi-hop subset.
G4 requires zero lost archive answers as well as the old accuracy, control and suffix tests.

G6 counts only simultaneous strict wins in rate, board efficiency and live memory.
G7 **Pass** for discrete parity.
The resource and mutation checks are documented below.
G3 and G5 are quantitative diagnostics with no invented success cutoff.

[Decisions](DECISIONS.json) · [Preregistration](PREREGISTRATION.json) · [Validation lock](LOCK.json) · [Test opening](TEST_OPEN.json) · [Reproduction](REPRODUCE.md)

## What changed

The original NL5 action head sees five hard role counts and four terminator flags.
A legal period-ended write fixes every count except the relation identity.
That leaves three possible action margins per seed.
Earlier in the reader, `pointer` emits **one six-way FP32 logit vector per pooled alphabetic word**.
The backbone has a byte clock.

The pointer pools up to seven detrended byte states with triple weight on the first.
Each tagged byte shares its word's margin.
There is no independently measured within-word variance.
Top-two differences use the logits before hard classification, including when paired entity roles are reassigned.
No future bytes or annotation fields enter scoring.

**Score arm.** S1 uses the minimum winner-runner-up gap, S2 the byte-weighted mean, S3 the equal-weight mean of the three role margins, and S4 the byte mean minus the population standard deviation.
Validation selected **S5**.

Write $m$ for S1, $L$ for the byte extent from the first retained word through the terminator, $l_i$ for tagged lengths, $g_i$ for the two ordered gaps and $[x]_+ = \max(x,0)$.
Then

$$S5 = m - 0.5[L-48]_+ - 3\sum_i[4-l_i]_+ - 0.5\sum_i[g_i-24]_+.$$

This score encodes the benchmark's short-clause and name-length regularities.
Its success cannot be attributed to logit margins alone.
Geometry-free S1 admits far more prose at the same validation recall.
There is no language-model surprise term.
On a hit, the latest destination, priority and recency replace the old ones, even at lower confidence.

On a miss with no free slot, the incoming score must equal or exceed the lowest resident score.
Ties evict the oldest last-write rank.
TAU applies the locked cutoff before this transition.
FIFO uses the prior insertion order.

**Gate arm.** The shipped 9 → 32 → 3 event layer has **419 parameters**, including 96 second-layer weights omitted from the brief's 323 count.
The replacement has **1,923 FP32 parameters** in a 26 → 64 → 3 SiLU network.
The frozen 2,240,256-parameter ComplexSpinor and 19,270-parameter NL5 prefix comprise 99.915% of the new model.
The score arm retains the entire 19,689-parameter NL5.

FP32 master tensors are verified before and after fitting.
Frozen backbone linear operands are pre-cast to BF16.
The gate alone receives gradients.
Its per-seed checkpoint contains 7,692 bytes.
The 19,270 frozen reader parameters are 6,144 in W_mem, 4,840 in local, 8,040 in refine and 246 in pointer.

The 26 inputs are the original nine features, three role margins, three role lengths, tagged minimum, mean and standard deviation, visible extent, unassigned fraction, two gaps, word count, untagged leading and trailing lengths and the fraction of tagged bytes with margin below 1.

A valid write has one word per role, so its role-wise minimum and mean coincide and role-wise standard deviation is zero.
The gate handles all structurally eligible candidates.
It compares write minus the larger of no-event and read logits to the fixed threshold.
Reads require a winning read logit and valid operands.
Gate priorities use that same continuous margin.

See [CUDA](nl5_spanconf.cu), [bulk PyTorch](bulk.py), [scalar CPU](reference.py) and [table replay](replay.py).

### Data boundaries and timing

The registration was written at 2026-12-30 15:35:58 UTC, the lock at 2026-12-30 15:38:57 UTC, and the test-open receipt at 2026-12-30 15:38:57 UTC.
Metadata and code came from the pinned prior studies.
Development transport was checked before fitting.
Full verification of the two parent manifests followed test opening, covering 282 entries of the prior 64K study and 177 of the prior 128K study.

The identical generator, test prose, 64 held-out long names, grammar 1, six suites, seed offset 580000, and paired destination edits were retained.
Each stream has 16 facts and a final query.
The first fact ends at byte index 191.
Each length uses its own seeded streams.
At 256K only the first 16 pairs per seed and suite were registered, compared with 32 elsewhere.
There are 288 pairs at 256K.

Two variants of a pair are dependent.

Each seed uses 4,096 training and 1,536 validation prompts, **all 4,096 bytes**.
Each contains four facts, one query and normalized prose.
The RNG offsets are 1420000 and 2420000.
Training uses the 48 TRAIN names, the first nine active and reverse grammar-0 templates and first four query templates.
Validation uses 96 reserved development names per seed and the remaining grammar-0 templates.

Train and validation prose pools are disjoint.
Name, template and full prompt hashes have zero train/validation/test intersections at their respective split boundaries.
The audit checks all 16,704 long and archive prompts against the development prompts.
See [split evidence](SPLITS.csv), [set digests](DISJOINT.csv) and [generator](devdata.py).

**Duplicate-source caveat.** Separate WikiText files contain four normalized sentences shared between the training and test pools and one between validation and test.
There were 12 training occurrences and zero validation occurrences.
Two eligible negative examples from one repeated sentence reached training, one each for seeds 24017 and 24043.

No test stream or label was used to fit or choose the models.
A stronger claim of zero shared sentence text would be false.
A post-lock sensitivity check excluded every long prompt containing any of those five strings, with no refit or threshold changes.
At 256K this leaves **275/292 for SPANCONF and 271/292 for CONTGATE**.
The main results retain every registered prompt.

### Validation and lock

Single-threaded deterministic CPU PyTorch used seed + 42000, full-batch inverse-frequency weighted cross-entropy, AdamW at 0.01 with weight decay 0.01, and at most 240 epochs.
Eligible fact and query offsets supplied the class labels.
Checks every five epochs selected the earliest minimum balanced validation loss, with patience eight checks.
All three selected epoch 25.

[Fit curves](FIT.csv) and [frozen tensor hashes](FREEZE.csv) document the fit.
The [scalar gate audit](VALIDATION_GATE.csv) independently recomputed all 32,782 held-out margins from the three FP32 checkpoints.
No threshold decision changed, with a maximum absolute error of 5.7220459e-06.
No checkpoint from a prior study was edited.

An exact write matches the offset, source, relation and destination.
Negatives are prose writes away from annotations.
Wrong operands at annotated offsets are counted separately.
For each seed and score, the inclusive threshold is the minimum exact validation score minus 0.0001 in FP32.
Every candidate kept 100% of detected exact validation writes.

S5 admitted 8 of 5,559 native prose writes, while the new gate admitted 10 of 5,576 eligible prose candidates.
Both kept 17,987 exact writes.
S5 minimized total remaining prose, with mean AUROC and index as tie-breaks.
Both the single winning functional and per-seed cutoffs were locked before test.
The score arm scores native writes.

The gate arm scores all structurally valid write candidates, including those it later suppresses.

| Seed | Score | Exact / prose | Unique¹ | AUROC | AP | Min fact | Max prose | Cross | Kept prose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24017 | S1 | 6091 / 1478 | 7563 | 0.993643875 | 0.998569921 | 0.009091 | 8.017017 | yes | 1472 |
| 24017 | S2 | 6091 / 1478 | 7559 | 0.998881533 | 0.999726663 | 6.859822 | 10.082708 | yes | 196 |
| 24017 | S3 | 6091 / 1478 | 7561 | 0.998284032 | 0.999559583 | 6.517384 | 11.323830 | yes | 212 |
| 24017 | S4 | 6091 / 1478 | 7563 | 0.997849264 | 0.999484577 | 0.395304 | 7.939359 | yes | 1125 |
| 24017 | S5 | 6091 / 1478 | 7562 | 0.999969786 | 0.999992633 | 0.009091 | 3.094961 | yes | 4 |
| 24017 | CONTGATE | 6091 / 1488 | 7571 | 1.000000000 | 1.000000000 | 0.121636 | -1.131733 | no | 0 |
| 24043 | S1 | 5938 / 2059 | 7977 | 0.978356323 | 0.993101239 | 0.016798 | 6.771056 | yes | 2025 |
| 24043 | S2 | 5938 / 2059 | 7982 | 0.996654928 | 0.998802363 | 4.811917 | 9.992720 | yes | 563 |
| 24043 | S3 | 5938 / 2059 | 7982 | 0.995016416 | 0.998179874 | 4.660625 | 10.596299 | yes | 688 |
| 24043 | S4 | 5938 / 2059 | 7984 | 0.993037165 | 0.997652414 | -0.211987 | 7.178205 | yes | 1843 |
| 24043 | S5 | 5938 / 2059 | 7978 | 0.999982579 | 0.999993936 | -0.788636 | 0.730985 | yes | 4 |
| 24043 | CONTGATE | 5938 / 2059 | 7984 | 0.999999918 | 0.999999972 | -3.452353 | -3.452045 | yes | 1 |
| 24089 | S1 | 5958 / 2022 | 7947 | 0.979049190 | 0.993650686 | 0.007640 | 6.394986 | yes | 2014 |
| 24089 | S2 | 5958 / 2022 | 7958 | 0.993486137 | 0.997449628 | 4.350691 | 11.159161 | yes | 756 |
| 24089 | S3 | 5958 / 2022 | 7960 | 0.993883744 | 0.997551030 | 4.188844 | 11.551842 | yes | 792 |
| 24089 | S4 | 5958 / 2022 | 7963 | 0.991257962 | 0.997152077 | 0.343945 | 7.333188 | yes | 1626 |
| 24089 | S5 | 5958 / 2022 | 7946 | 1.000000000 | 1.000000000 | -1.390207 | -16.850863 | no | 0 |
| 24089 | CONTGATE | 5958 / 2029 | 7969 | 0.999999256 | 0.999999747 | -2.701554 | -2.447963 | yes | 9 |

¹ Unique scores in the two evaluated classes.
AUROC counts ties as one half, AP groups ties before accumulating precision times recall increments.
Cross means the maximum negative strictly exceeds the minimum positive.
The threshold need not reject every negative when AUROC is close to one.
The tables preserve full-precision scores and integer double concordance counts.

[Validation](VALIDATION.csv) · [Precision-recall operating points](PR_SUMMARY.csv) · [Raw omission provenance](RAW_OMISSIONS_PROVENANCE.json)

| Seed | S5 threshold | Gate threshold | Locked FP32 gate SHA-256 |
| --- | --- | --- | --- |
| 24017 | 0.008991377428174019 | 0.12153638899326324 | `9e58dcc80ef0c4db75b6884239929bb58caf4d91d49208c7b13aeee143804736` |
| 24043 | -0.7887362241744995 | -3.4524528980255127 | `39003dfa2aeba5425cf05dd26249b48c62ba742270d597b54f66188e13d7abd5` |
| 24089 | -1.390306830406189 | -2.7016539573669434 | `004495af36e30adaf3a69bd12576173b12c8798f2a720be3a83908167cd47228` |

## Long streams

The fused 256-thread reader and ComplexSpinor carry state across 4,096-byte slabs.
Each bounded arm generates seven greedy bytes.
A hit requires the complete target name at the start of that output.
The two unlimited rows use final lookup in independent, unbounded latest-write replay of the corresponding detector.
They measure the ceiling conditional on the emitted operands.

The two FIFO readers reproduced all earlier prompt hashes, action/copy traces, final tables and seven-byte answers through 128K.
[Continuity](CONTINUITY.csv)

| Reader | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- |
| FIFO-32 | 1,098/1,152 (95.31%) | 1,072/1,152 (93.06%) | 193/1,152 (16.75%) | 82/1,152 (7.12%) | 34/576 (5.90%) |
| FIFO-128 | 1,098/1,152 (95.31%) | 1,098/1,152 (95.31%) | 1,099/1,152 (95.40%) | 1,101/1,152 (95.57%) | 541/576 (93.92%) |
| SPANCONF-32 | 1,098/1,152 (95.31%) | 1,098/1,152 (95.31%) | 1,099/1,152 (95.40%) | 1,101/1,152 (95.57%) | 541/576 (93.92%) |
| TAU-SPANCONF-32 | 1,098/1,152 (95.31%) | 1,098/1,152 (95.31%) | 1,098/1,152 (95.31%) | 1,101/1,152 (95.57%) | 541/576 (93.92%) |
| SPANCONF-128 | 1,098/1,152 (95.31%) | 1,098/1,152 (95.31%) | 1,099/1,152 (95.40%) | 1,101/1,152 (95.57%) | 541/576 (93.92%) |
| CONTGATE-32 | 1,089/1,152 (94.53%) | 1,093/1,152 (94.88%) | 1,084/1,152 (94.10%) | 1,086/1,152 (94.27%) | 537/576 (93.23%) |
| CONTGATE-128 | 1,089/1,152 (94.53%) | 1,093/1,152 (94.88%) | 1,084/1,152 (94.10%) | 1,086/1,152 (94.27%) | 537/576 (93.23%) |
| Unlimited NL5 | 1,098/1,152 (95.31%) | 1,098/1,152 (95.31%) | 1,099/1,152 (95.40%) | 1,101/1,152 (95.57%) | 541/576 (93.92%) |
| Unlimited CONTGATE | 1,089/1,152 (94.53%) | 1,093/1,152 (94.88%) | 1,084/1,152 (94.10%) | 1,086/1,152 (94.27%) | 537/576 (93.23%) |

**Strict multi-hop subset.** This counts only queries requiring at least two hops, including the two-hop passive variants. The registered gate is pooled. It does not promise 90% in every task or seed.

| Reader | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- |
| FIFO-32 | 627/672 (93.30%) | 614/672 (91.37%) | 89/672 (13.24%) | 0/672 (0.00%) | 0/336 (0.00%) |
| FIFO-128 | 627/672 (93.30%) | 628/672 (93.45%) | 629/672 (93.60%) | 632/672 (94.05%) | 310/336 (92.26%) |
| SPANCONF-32 | 627/672 (93.30%) | 628/672 (93.45%) | 629/672 (93.60%) | 632/672 (94.05%) | 310/336 (92.26%) |
| TAU-SPANCONF-32 | 627/672 (93.30%) | 628/672 (93.45%) | 629/672 (93.60%) | 632/672 (94.05%) | 310/336 (92.26%) |
| CONTGATE-32 | 619/672 (92.11%) | 623/672 (92.71%) | 616/672 (91.67%) | 621/672 (92.41%) | 310/336 (92.26%) |

| 256K suite | FIFO-32 | Unlimited NL5 | SPANCONF-32 | TAU-SPANCONF-32 | CONTGATE-32 |
| --- | --- | --- | --- | --- | --- |
| one | 0/96 (0.00%) | 94/96 (97.92%) | 94/96 (97.92%) | 94/96 (97.92%) | 93/96 (96.88%) |
| two | 0/96 (0.00%) | 93/96 (96.88%) | 93/96 (96.88%) | 93/96 (96.88%) | 93/96 (96.88%) |
| three | 0/96 (0.00%) | 95/96 (98.96%) | 95/96 (98.96%) | 95/96 (98.96%) | 95/96 (98.96%) |
| four | 0/96 (0.00%) | 83/96 (86.46%) | 83/96 (86.46%) | 83/96 (86.46%) | 83/96 (86.46%) |
| overwrite | 34/96 (35.42%) | 94/96 (97.92%) | 94/96 (97.92%) | 94/96 (97.92%) | 92/96 (95.83%) |
| passive | 0/96 (0.00%) | 82/96 (85.42%) | 82/96 (85.42%) | 82/96 (85.42%) | 81/96 (84.38%) |

| 256K seed | FIFO-32 | FIFO-128 | SPANCONF-32 | TAU-SPANCONF-32 | CONTGATE-32 | Span pairs both correct |
| --- | --- | --- | --- | --- | --- | --- |
| 24017 | 12/192 (6.25%) | 183/192 (95.31%) | 183/192 (95.31%) | 183/192 (95.31%) | 179/192 (93.23%) | 89/96 (92.71%) |
| 24043 | 10/192 (5.21%) | 179/192 (93.23%) | 179/192 (93.23%) | 179/192 (93.23%) | 179/192 (93.23%) | 88/96 (91.67%) |
| 24089 | 12/192 (6.25%) | 179/192 (93.23%) | 179/192 (93.23%) | 179/192 (93.23%) | 179/192 (93.23%) | 89/96 (92.71%) |

At a matched count of 16 pairs per seed and suite, the 128K SPANCONF result is 549/576 (95.31%).
The 256K set has different sampled facts and distractors.
The difference between lengths therefore mixes stream and sample variation.
The 256K limit is upstream.
Of 35 native unlimited misses, 35 are missing required writes.

For CONTGATE-32, the first failed link gives 20 missing, 15 wrong actions or operands and 4 suppressed exact writes.
Neither a larger gate table nor unlimited gate replay recovered those answers.
[All tasks](LONG.csv) · [Seed and pair counts](LONG_SEEDS.csv) · [First failure by prompt](DECOMPOSITION.csv)

### G1 · Scores and extreme tails

| 256K seed | Score | Unique all / period | AUROC | AP | Min exact | Max prose | Crossing prompts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 24017 | MINMARG | 3 / 3 | 0.465414188 | 0.145652474 | 8.923639 | 9.414824 | 192 / 192 |
| 24017 | SPANCONF | 9811 / 9811 | 0.999999514 | 0.999997335 | -0.666895 | 0.556883 | 0 / 192 |
| 24017 | CONTGATE | 9825 / 9825 | 0.999995184 | 0.999973740 | -3.396241 | 0.255986 | 0 / 192 |
| 24043 | MINMARG | 4 / 3 | 0.529124768 | 0.156487701 | 8.837673 | 9.266810 | 192 / 192 |
| 24043 | SPANCONF | 10859 / 10754 | 0.999896487 | 0.999351842 | 0.093969 | 2.570332 | 20 / 192 |
| 24043 | CONTGATE | 10898 / 10770 | 0.999956178 | 0.999744606 | -2.924956 | -1.498015 | 10 / 192 |
| 24089 | MINMARG | 3 / 3 | 0.330192108 | 0.112728831 | 8.687483 | 9.221200 | 192 / 192 |
| 24089 | SPANCONF | 10636 / 10636 | 1.000000000 | 1.000000000 | -1.611060 | -4.664628 | 0 / 192 |
| 24089 | CONTGATE | 10661 / 10644 | 1.000000000 | 1.000000000 | -1.261699 | -1.337360 | 0 / 192 |

The period support count verifies the prior three-spike result.
Other punctuation adds a fourth native score for seed 24043.
The two continuous methods have global tail overlap at 256K.
Within individual prompts, the highest prose score exceeded the weakest fact in 20/576 for S5 and 10/576 for the gate.
All those crossings occurred on seed 24043.

A single crossing need not remove a required link when only 16 facts compete for 32 slots.
Pooled AUROC is descriptive because calibration is seed-specific.
[All lengths and exact AUROC numerators](SCORES.csv) · [Histograms](HISTOGRAM.csv)

### G2 and G3 · What filled the table

| Length | Native key range | Mean keys | Over 32 | Over 128 | Max TAU keys | Max gate keys |
| --- | --- | --- | --- | --- | --- | --- |
| 16K | 14-28 | 20.60 | 0 | 0 | 17 | 18 |
| 32K | 18-38 | 26.38 | 28 | 0 | 17 | 18 |
| 64K | 24-53 | 37.14 | 982 | 0 | 17 | 19 |
| 128K | 37-76 | 57.34 | 1152 | 0 | 18 | 19 |
| 256K | 67-113 | 90.95 | 576 | 0 | 18 | 20 |

Counts below are off-position prose writes. **Emitted** means the detector and optional threshold passed. **Admitted** means a slot was inserted, replaced or updated, even if subsequently evicted. Fold reduction divides native emissions for the same prompts by that arm's admissions.

| Length | Reader | Native | Emitted | Admitted | Reduction | Exact writes kept at admission |
| --- | --- | --- | --- | --- | --- | --- |
| 64K | FIFO-32 | 26462 | 26462 | 26462 | 1.00× | 17990 |
| 64K | FIFO-128 | 26462 | 26462 | 26462 | 1.00× | 17990 |
| 64K | SPANCONF-32 | 26462 | 26462 | 25665 | 1.03× | 17990 |
| 64K | TAU-SPANCONF-32 | 26462 | 48 | 48 | 551.29× | 17989 |
| 64K | SPANCONF-128 | 26462 | 26462 | 26462 | 1.00× | 17990 |
| 64K | CONTGATE-32 | 26462 | 256 | 256 | 103.37× | 17894 |
| 64K | CONTGATE-128 | 26462 | 256 | 256 | 103.37× | 17894 |
| 128K | FIFO-32 | 53678 | 53678 | 53678 | 1.00× | 18047 |
| 128K | FIFO-128 | 53678 | 53678 | 53678 | 1.00× | 18047 |
| 128K | SPANCONF-32 | 53678 | 53678 | 43891 | 1.22× | 18047 |
| 128K | TAU-SPANCONF-32 | 53678 | 102 | 102 | 526.25× | 18045 |
| 128K | SPANCONF-128 | 53678 | 53678 | 53678 | 1.00× | 18047 |
| 128K | CONTGATE-32 | 53678 | 506 | 506 | 106.08× | 17972 |
| 128K | CONTGATE-128 | 53678 | 506 | 506 | 106.08× | 17972 |
| 256K | FIFO-32 | 53152 | 53152 | 53152 | 1.00× | 9007 |
| 256K | FIFO-128 | 53152 | 53152 | 53152 | 1.00× | 9007 |
| 256K | SPANCONF-32 | 53152 | 53152 | 33358 | 1.59× | 9007 |
| 256K | TAU-SPANCONF-32 | 53152 | 98 | 98 | 542.37× | 9003 |
| 256K | SPANCONF-128 | 53152 | 53152 | 53152 | 1.00× | 9007 |
| 256K | CONTGATE-32 | 53152 | 502 | 502 | 105.88× | 8965 |
| 256K | CONTGATE-128 | 53152 | 502 | 502 | 105.88× | 8965 |

The 256K cohort is half the size of the 128K cohort.
Native prose writes per prompt rose from **46.60 to 92.28**.
Repeated keys and the smaller sample explain why total writes alone cannot predict the maximum distinct count.
At 256K, FIFO-32 evicted 6,216 exact entries.
SPANCONF-32 evicted **zero** exact entries in 19,318 replacements and rejected 19,794 arriving prose writes.

This is a priority result.
It still emitted every native prose write.
The threshold cut admissions by 542.37× and the gate by 105.88×.
Their validation recall did not transfer perfectly.
At 256K, TAU removed four of 9,007 exact native writes and the gate emitted 8,965 exact writes.

[Occupancy](OCCUPANCY.csv) · [Exact counts and suppression factors](SUPPRESSION.csv)

## G4 · Archive and suffix causality

Both grids have ten pooled cells of 768.
The overlapping 4K prompts were run once, giving 11,520 unique examples.
Original dense and ablated predictions were bound by prompt SHA-256.
Every bounded reader was rerun with its own first-write and shuffle replays.

For each suffix test, bytes after a cut changed and the entire dense and augmented FP32 logit prefixes through the cut were compared by hash and maximum absolute difference.

| Arm | Grid | Correct / 7,680 | Lost | Gained | Span changes | Old G2 / 10 | Old G5 / 22 | Exact cuts / 240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FIFO-32 | 2-4K | 7581 | 0 | 0 | 0 | 10 | 22 | 240 |
| FIFO-32 | 4-8K | 7573 | 0 | 0 | 0 | 10 | 22 | 240 |
| FIFO-128 | 2-4K | 7581 | 0 | 0 | 0 | 10 | 22 | 240 |
| FIFO-128 | 4-8K | 7573 | 0 | 0 | 0 | 10 | 22 | 240 |
| SPANCONF-32 | 2-4K | 7581 | 0 | 0 | 0 | 10 | 22 | 240 |
| SPANCONF-32 | 4-8K | 7573 | 0 | 0 | 0 | 10 | 22 | 240 |
| TAU-SPANCONF-32 | 2-4K | 7581 | 0 | 0 | 0 | 10 | 22 | 240 |
| TAU-SPANCONF-32 | 4-8K | 7573 | 0 | 0 | 0 | 10 | 22 | 240 |
| SPANCONF-128 | 2-4K | 7581 | 0 | 0 | 0 | 10 | 22 | 240 |
| SPANCONF-128 | 4-8K | 7573 | 0 | 0 | 0 | 10 | 22 | 240 |
| CONTGATE-32 | 2-4K | 7562 | 19 | 0 | 19 | 10 | 22 | 240 |
| CONTGATE-32 | 4-8K | 7552 | 21 | 0 | 21 | 10 | 22 | 240 |
| CONTGATE-128 | 2-4K | 7562 | 19 | 0 | 19 | 10 | 22 | 240 |
| CONTGATE-128 | 4-8K | 7552 | 21 | 0 | 21 | 10 | 22 | 240 |

**Arms failing the strict archive gate**: CONTGATE-32, CONTGATE-128. A loss relative to the archived NL5 hit is a regression even if the aggregate controls pass. For CONTGATE-32, the lost answers split as follows. A missing query is checked first. A lost write means a required native edge was emitted at its original annotated position but is absent from the gate stream.

| Grid | Missing query | Lost write | Other |
| --- | --- | --- | --- |
| 2048 | 0 | 19 | 0 |
| 4096 | 0 | 21 | 0 |

The old G2 requires at least 692 correct per cell, both dense controls at zero, at least 576 gain over each, at most 76 shuffled hits and all exact cuts. The 22 G5 checks cover bare, isolated, NL4, radius-one matched, combined and window comparisons, plus first-write staleness. [Cell counts and ablations](ARCHIVE.csv) · [G5 checks](G5.csv) · [Prefix digests](CUTS.csv) · [Grid totals](GRIDS.csv)

## G5 · Overwrites, true capacity and deceptive prose

In the forced lower-score experiment the replacement changed slot 0 from score 10 to 1 and wrote the new value.
With every other resident at 5, the next incoming score of 3 evicted that update.
Retaining the historical maximum preserved it, a different policy.
With equal scores the refreshed slot 0 survived while slot 1 was evicted.
A challenger at 2 was rejected against minimum 5.

These interventions isolate the table update after admission.

| Arm | Both writes / 192 | Lower second | Lower updated | Query hit / 192 | Lower hit |
| --- | --- | --- | --- | --- | --- |
| FIFO-32 | 167 | 167 | 167 | 190 | 167 |
| FIFO-128 | 167 | 167 | 167 | 190 | 167 |
| SPANCONF-32 | 167 | 68 | 68 | 190 | 68 |
| TAU-SPANCONF-32 | 167 | 68 | 68 | 190 | 68 |
| SPANCONF-128 | 167 | 68 | 68 | 190 | 68 |
| CONTGATE-32 | 160 | 126 | 126 | 184 | 126 |
| CONTGATE-128 | 160 | 126 | 126 | 184 | 126 |

The text overwrite probe uses an exclamation point on the second sentence. A missing overwrite can therefore be an extraction or threshold failure. The long ladder separately includes ordinary period-ended updates. At 256K, 53 lower-score exact-on-exact updates were observed for SPANCONF-32.

| Arm | Genuine keys per stream | Injected kept | Text extracted | Text retained | Possible across seeds |
| --- | --- | --- | --- | --- | --- |
| FIFO-32 | 40 | 96 | 115 | 96 | 120 |
| FIFO-32 | 48 | 96 | 144 | 96 | 144 |
| FIFO-128 | 40 | 120 | 115 | 115 | 120 |
| FIFO-128 | 48 | 144 | 144 | 144 | 144 |
| SPANCONF-32 | 40 | 96 | 115 | 96 | 120 |
| SPANCONF-32 | 48 | 96 | 144 | 96 | 144 |
| TAU-SPANCONF-32 | 40 | 96 | 115 | 96 | 120 |
| TAU-SPANCONF-32 | 48 | 96 | 144 | 96 | 144 |
| CONTGATE-32 | 40 | 96 | 113 | 96 | 120 |
| CONTGATE-32 | 48 | 96 | 144 | 96 | 144 |
| CONTGATE-128 | 40 | 120 | 113 | 113 | 120 |
| CONTGATE-128 | 48 | 144 | 144 | 144 | 144 |

Forty and 48 real keys exceed the 32-slot budget even with flawless extraction. The injected ceiling is 80% and 66.67%. A confidence policy cannot recover all such keys. [Forced probes](PROBES.csv) · [Real overwrites](OVERWRITE.csv) · [All overflow arms](OVERFLOW.csv)

### Near-fact prose

Each 256-byte prompt places a real fact, a negated, hypothetical or explicitly fictional replacement and a query for the same source and relation.
The correct answer is the original destination.
The quoted example embeds a complete fact template inside a longer clause.
Decoy admission counts any write at the distractor terminator.

The overwrite count requires both the original and the matching false replacement to be detected.
Hits refer to lookup of the original name.

| Arm | Distractor | Initial correct | False admitted | Overwritten | Original returned | Decoy returned | N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FIFO-32 | negated | 166 | 173 | 147 | 19 | 173 | 198 |
| FIFO-32 | hypothetical | 172 | 16 | 9 | 163 | 11 | 189 |
| FIFO-32 | quoted | 166 | 41 | 37 | 129 | 41 | 189 |
| SPANCONF-32 | negated | 166 | 173 | 147 | 19 | 173 | 198 |
| SPANCONF-32 | hypothetical | 172 | 16 | 9 | 163 | 11 | 189 |
| SPANCONF-32 | quoted | 166 | 41 | 37 | 129 | 41 | 189 |
| TAU-SPANCONF-32 | negated | 166 | 173 | 147 | 19 | 173 | 198 |
| TAU-SPANCONF-32 | hypothetical | 172 | 8 | 5 | 167 | 6 | 189 |
| TAU-SPANCONF-32 | quoted | 166 | 3 | 2 | 164 | 3 | 189 |
| CONTGATE-32 | negated | 165 | 171 | 144 | 21 | 171 | 198 |
| CONTGATE-32 | hypothetical | 169 | 15 | 9 | 160 | 11 | 189 |
| CONTGATE-32 | quoted | 164 | 36 | 33 | 131 | 36 | 189 |

**Negation was the largest failure.** SPANCONF-32 and TAU both returned the denied destination on 173/198 negated examples.
CONTGATE-32 did so on 171/198.
Across all 576 adversarial prompts it returned the decoy 218 times, versus 225 for SPANCONF and 182 for TAU.
TAU helped most on quotation, reducing 41 decoy answers to 3.

These results rule out a general semantic filter interpretation of the ordinary-prose gains.

The table never approaches capacity here. Priority alone cannot protect a key against an admitted false update. A valid-looking span can occur under negation or quotation. The test exposes how poorly ordinary-prose separation measures assertion status. [All adversarial counts](DISTRACTORS.csv) · [Exact generator](challenges.py)

## Memory and long prefill

One 256-thread block owns each sequence.
Keys and packed destinations use 16 bytes per slot.
The exact 0-127 last-write rank occupies the otherwise free high byte of a destination.
A priority is one additional FP32 value.
**The 32-slot table is 640 bytes per sequence**, versus 512 for FIFO.
At 128 slots those sizes are 2,560 and 2,048 bytes.

The reader also needs 31 × 256 FP32 history values and 77 int64 metadata fields.
The full 32-slot priority reader state is 33,000 bytes per sequence, excluding the backbone, weights and workspaces.
The added continuous summaries persist for zero bytes between tokens.
The replacement event weights add 6,016 bytes per model.

The compiler log, not distributed with this study, reports 52 registers/thread for cached decode and 96 for scan, 12,148 and 12,144 bytes of static shared memory respectively, 112-byte stack frames and zero reported spill loads or stores.

Against a same-flags rebuild of the prior 128K study kernel, the changes are +1 register per decode thread, zero extra scan registers, +232 shared bytes per block and +16 stack bytes per thread.
The current FIFO control also runs in the new dispatch kernel.

**B = 1, median milliseconds / peak live MiB** for prompt plus seven steps. Each cell used a warm call and three synchronized trials per seed, then median of seed medians and maximum allocated peak. The fixed-size inference measurements exclude long audit tapes, diagnostic traces and CPU prompt storage.

| Arm | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- |
| A-precast | 36.76 / 209.096 | 104.49 / 405.471 | 365.51 / 798.221 | 1397.04 / 1583.721 | skipped |
| C-precast | 23.27 / 64.766 | 35.44 / 64.766 | 61.32 / 64.766 | 115.61 / 64.766 | 221.86 / 64.766 |
| FIFO-32 | 41.08 / 64.952 | 76.95 / 64.952 | 149.20 / 64.952 | 295.15 / 64.952 | 588.54 / 64.952 |
| FIFO-128 | 42.36 / 64.953 | 78.77 / 64.953 | 148.91 / 64.953 | 294.62 / 64.953 | 589.84 / 64.953 |
| SPANCONF-32 | 41.98 / 64.952 | 77.48 / 64.952 | 149.40 / 64.952 | 294.26 / 64.952 | 587.29 / 64.952 |
| TAU-SPANCONF-32 | 41.56 / 64.952 | 78.21 / 64.952 | 149.28 / 64.952 | 293.89 / 64.952 | 585.73 / 64.952 |
| SPANCONF-128 | 41.64 / 64.954 | 77.63 / 64.954 | 149.84 / 64.954 | 295.25 / 64.954 | 587.72 / 64.954 |
| CONTGATE-32 | 42.00 / 64.958 | 77.52 / 64.958 | 151.60 / 64.958 | 294.15 / 64.958 | 588.45 / 64.958 |
| CONTGATE-128 | 42.03 / 64.959 | 77.85 / 64.959 | 149.58 / 64.959 | 298.17 / 64.959 | 588.15 / 64.959 |

The A-precast workspace screen is 32,768 × (T + 7) + 256 MiB at B = 1, compared with the smaller of 5.5 GiB and the allocator budget.
At 256K it estimates 8,858,599,424 bytes.
**No attention run at 256K** was attempted.
The exact analytical KV size is 4,096 × B × (T + 7) = 1,073,770,496 bytes at B = 1.
That is **1,024.02734375 MiB** or 1,073.770496 decimal MB.

[Individual timing trials](TIMING.csv) · [Medians](TIMING.csv) · [Pooled prefill](PREFILL.csv)

## G6 · CUDA graph serving and energy

All seven bounded readers achieved 15/15 paired and 5/5 pooled wins. At batch 128, SPANCONF-32 delivered **348,969 tok/s and 5,945 tok/J at 43.744 MiB**. CONTGATE-32 delivered 339,905 tok/s and 5,791 tok/J at 43.750 MiB. The respective changes from FIFO-32 were −3.29 and +6.49 microseconds per step. The small negative difference is insufficient evidence for an intrinsic speedup over FIFO.

The benchmark uses 8,191 prefilled bytes from interleaved 8K archive prompts, followed by 32 greedy cached steps starting at the question mark.
Prefill, snapshots and resets are outside the clock.
Each seed and batch rotates the arms.
Each cell has at least 1.1 s warm-up and 1 s total synchronized active time.
FlashAttention is forced for A.

Rates use total tokens over total active seconds or board joules and maximum measured allocated peak across seeds.
Step latency is per batched decode step.
The change is relative to FIFO-32.
CUPTI device operation counts are medians for a separate single cached terminal step.
They include one fused NL5 kernel per reader.
Timing deltas include run variance.

| Reader | Wins / 15 | Pooled / 5 | B128 tok/s vs A | B128 tok/J vs A | B128 Δ µs | Active J all B |
| --- | --- | --- | --- | --- | --- | --- |
| FIFO-32 | 15 | 5 | 57.85× | 78.54× | +0.00 | 721.589 |
| FIFO-128 | 15 | 5 | 58.44× | 79.63× | -3.77 | 720.692 |
| SPANCONF-32 | 15 | 5 | 58.36× | 79.42× | -3.29 | 720.126 |
| TAU-SPANCONF-32 | 15 | 5 | 58.60× | 79.38× | -4.79 | 716.795 |
| SPANCONF-128 | 15 | 5 | 57.22× | 77.53× | +4.03 | 718.184 |
| CONTGATE-32 | 15 | 5 | 56.85× | 77.36× | +6.49 | 713.496 |
| CONTGATE-128 | 15 | 5 | 57.00× | 78.61× | +5.48 | 711.298 |

| Batch | Arm | tok/s | tok/J | MiB | µs/step | Δ µs | Ops | Active J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A-precast | 3,085.9 | 47.49 | 47.899 | 324.06 | +113.79 | 77 | 195.407 |
| 1 | FIFO-32 | 4,755.7 | 113.58 | 16.109 | 210.27 | +0.00 | 110 | 125.937 |
| 1 | SPANCONF-32 | 4,529.1 | 108.88 | 16.110 | 220.79 | +10.52 | 110 | 125.201 |
| 1 | TAU-SPANCONF-32 | 4,543.9 | 108.85 | 16.110 | 220.07 | +9.80 | 110 | 125.824 |
| 1 | CONTGATE-32 | 4,447.7 | 107.46 | 16.116 | 224.84 | +14.56 | 110 | 124.772 |
| 8 | A-precast | 7,559.1 | 96.68 | 273.235 | 1,058.33 | +751.28 | 77 | 238.309 |
| 8 | FIFO-32 | 26,054.4 | 631.47 | 17.628 | 307.05 | +0.00 | 114 | 124.460 |
| 8 | SPANCONF-32 | 26,022.6 | 636.48 | 17.630 | 307.43 | +0.37 | 114 | 123.077 |
| 8 | TAU-SPANCONF-32 | 26,321.1 | 639.28 | 17.630 | 303.94 | -3.11 | 114 | 123.740 |
| 8 | CONTGATE-32 | 26,619.0 | 652.63 | 17.636 | 300.54 | -6.51 | 114 | 122.777 |
| 32 | A-precast | 5,560.0 | 70.31 | 1,045.817 | 5,755.36 | +5450.32 | 73 | 262.161 |
| 32 | FIFO-32 | 104,904.0 | 2,312.32 | 22.836 | 305.04 | +0.00 | 114 | 136.839 |
| 32 | SPANCONF-32 | 110,110.5 | 2,413.19 | 22.844 | 290.62 | -14.42 | 114 | 137.485 |
| 32 | TAU-SPANCONF-32 | 106,215.2 | 2,340.30 | 22.844 | 301.28 | -3.77 | 114 | 136.516 |
| 32 | CONTGATE-32 | 104,301.4 | 2,316.87 | 22.850 | 306.80 | +1.76 | 114 | 135.687 |
| 64 | A-precast | 5,670.2 | 71.07 | 2,075.927 | 11,287.10 | +10981.76 | 73 | 259.347 |
| 64 | FIFO-32 | 209,602.3 | 4,025.79 | 29.779 | 305.34 | +0.00 | 114 | 156.686 |
| 64 | SPANCONF-32 | 209,211.4 | 3,993.03 | 29.795 | 305.91 | +0.57 | 114 | 157.971 |
| 64 | TAU-SPANCONF-32 | 199,320.2 | 3,938.95 | 29.795 | 321.09 | +15.75 | 114 | 152.861 |
| 64 | CONTGATE-32 | 195,409.9 | 3,848.77 | 29.801 | 327.52 | +22.18 | 114 | 152.718 |
| 128 | A-precast | 5,979.1 | 74.85 | 4,136.161 | 21,407.88 | +21037.79 | 85 | 328.340 |
| 128 | FIFO-32 | 345,863.7 | 5,878.84 | 43.712 | 370.09 | +0.00 | 126 | 177.668 |
| 128 | SPANCONF-32 | 348,968.7 | 5,944.57 | 43.744 | 366.80 | -3.29 | 126 | 176.392 |
| 128 | TAU-SPANCONF-32 | 350,395.2 | 5,941.73 | 43.744 | 365.30 | -4.79 | 126 | 177.855 |
| 128 | CONTGATE-32 | 339,905.1 | 5,790.70 | 43.750 | 376.58 | +6.49 | 126 | 177.543 |

**Scope of the energy result.** NVML was polled at a nominal 5 ms interval with explicit boundary samples.
For each interval, trapezoidal integration of timestamped board milliwatts gives joules.
Timestamp granularity, sensor averaging, clocks and board background activity affect the estimates.
This is gross board energy during the specified calls.

It excludes host energy and makes no claim about wall power or hardware-independent efficiency.
Timed active windows across all 135 cells used **7,019.861348 J**.
Full worker traces including warm-up, compilation activity inside the meter, CPU work during polling, prefill and diagnostics measured **84,630.388590 J** (23.50844 Wh).
The active windows are a subset of that total.

Neither value is an end-to-end 256K serving measurement.

[All seed cells](SERVING.csv) · [All pooled arms](POOLED.csv) · [Device operation summary](DEVICE_OPS_SUMMARY.csv) · [Board integrals](WORKER_ENERGY.csv)

## G7 · Independent checks and release

* **Long replay.** For each of seven readers the verifier regenerates 434,110,464 prompt positions, reconstructs action and copy tapes, verifies both dense hashes and sparse tapes, and checks every slot choice and complete end table including scores and recency.

The detector is independently recomputed by PyTorch on the first prompt of every seed, suite and length, totaling 90 prompts and 9,142,272 positions.
The maximum absolute score discrepancy on these independent bulk comparisons was 1.33514404e-05.
Discrete differences across long checks totaled **0**.
The remaining prompts use captured neural events as inputs to the independent table replay.

* **Scalar reference.** A supplemental trace added stores of pre-argmax logits on the same 90 prompt identities, in a separate diagnostic launch.
The stdlib reference reconstructs word spans, role reassignment, the 26 features, all five scores on writes, and both MLP decisions.
It checks 7,212 structural candidates, including 4,626 writes.

Feature-vector differences totaled 0, five-score vector differences 0, and operand or native/gate action differences 0.
Maximum gate-margin error was 1.90734863e-06.
FP32 reduction and exponential evaluation need not be bit-identical.

* **Graph replay.** Eager, warm and timed graph bytes were compared with a separate PyTorch bulk pass plus Python online replay. Each bounded reader covers 22,368 generated positions, 67,104 greedy/copy/action bytes. Across all readers, greedy differences totaled 0, copied-byte differences 0 and action differences 0. CUDA graph latency is measured outside the profiler.

* **Resource discipline.** Each serial worker ran through a local host resource guard script with expandable segments, a 0.73 allocator fraction and disabled TF32 and reduced-precision BF16 reductions.
The elapsed time from registration through the last worker's post-exit check was 24.87 minutes.

The table reports sampled board peak, live bytes after synchronization and cache release, and fresh post-exit device usage.
The allocator's per-worker peak can refer to the last reset interval.
The per-cell measurements are in the timing and serving tables.

| Worker | Board peak MiB | Clean bytes | Post MiB | Trace samples | Board J |
| --- | --- | --- | --- | --- | --- |
| validate_all | 3025.19 | 0 | 2 | 12825 | 5,029.568286 |
| ladder_all | 3897.19 | 0 | 2 | 97855 | 38,003.414984 |
| timing_all | 2225.19 | 0 | 2 | 26202 | 8,576.269293 |
| serving_24017 | 5017.19 | 0 | 2 | 29805 | 8,459.284383 |
| serving_24043 | 5015.19 | 0 | 2 | 28995 | 8,319.436424 |
| serving_24089 | 5015.19 | 0 | 2 | 29281 | 8,370.996786 |
| archive_all | 3873.19 | 0 | 2 | 21069 | 6,660.322984 |
| stress_all | 1167.19 | 0 | 2 | 1785 | 320.315376 |
| probes_all | 845.19 | 0 | 2 | 2514 | 890.780075 |

[Long parity](ONLINE.csv) · [CPU feature checks](CPU_REFERENCE.csv) · [Serving parity](PARITY.csv) · [Worker receipts](WORKERS.csv)

The two shipped offline entry points, [verify_study.py](verify_study.py) and [mutate_study.py](mutate_study.py), use only the Python standard library.
The verifier recomputes every claimed metric from the compact CSV and JSON artifacts shipped in this directory, checks the sealed manifest and the preregistration and lock seals, and inspects the Python sources by AST for bare assertions.

The mutation harness killed **178/178** in-memory faults across 178 families with 0 survivors; the original 855-case campaign ran against raw evidence that is not distributed.
Both shipped programs were run with CUDA hidden under `-I -B`, `-I -O -B` and `-I -B -W error`.
All six runs exited 0 with empty stderr and byte-identical stdout within each program, sealed in [R4.json](R4.json).

These receipts verify consistency against the shipped evidence.
They are unsigned and do not constitute remote attestation.

The multi-megabyte raw tables (per-operation CUPTI traces and per-score precision-recall points) are omitted; their exact row counts and SHA-256 hashes are recorded in [RAW_OMISSIONS_PROVENANCE.json](RAW_OMISSIONS_PROVENANCE.json) alongside the compact summaries that replace them.

| Receipt | SHA-256 |
| --- | --- |
| [PREREGISTRATION.json](PREREGISTRATION.json) | ``88ed8cc6a75bc80580c1a826e9448dba342477c50ee94916f8a5b1203b541309`` |
| [LOCK.json](LOCK.json) | ``33814ec5dccfcf916b526abf063b6447966ec0d03ea0b2c6ac0a7431b877438a`` |
| [TEST_OPEN.json](TEST_OPEN.json) | ``ac85f28222fb63298940fcab623df5fbc2d0be1c9792125691796206e859fd54`` |
| [nl5_spanconf.cu](nl5_spanconf.cu) | ``7ad7f0f41de2a1402bfbb74f0994a089573b138dcf571502ea94611bd095c896`` |
| [DECISIONS.json](DECISIONS.json) | ``678cc171bdf8a56d2f16558e8aeb34586a08044995ec67afdb3d3cd836ece6af`` |
| [MUTATIONS.json](MUTATIONS.json) | ``c17ee13e89fdd9a75e80b055ba3c17e060f77f7b981cc5a9bec55222a3576cf5`` |
| [R4.json](R4.json) | ``259bff8d5876113322603717767a7da43cc83e871e76512cb92db1852d176b84`` |
| [SPAN_CONFIDENCE_256K.svg](SPAN_CONFIDENCE_256K.svg) | ``9d894713a5eaa3dba7f849ed925b6275560a795ff053fe93e07766aaffa1bdd3`` |

[Closed release manifest](SHA256SUMS) · [Verifier](verify_study.py) · [Negative controls](mutate_study.py)

## Architectural lesson

**Use SPANCONF-32 for the hard 32-slot retrieval objective.** It clears the recovery, archive, serving and parity gates.
A pre-argmax signal combined with short-span structure is enough to protect the full native answer path on this benchmark.

If prose traffic dominates the objective, TAU-SPANCONF-32 offers the strongest observed suppression, at the cost of imperfect transfer of the validation cutoff.
It clears the recovery, archive, serving and parity gates.
CONTGATE-32 does not clear every recovery, archive, serving and parity requirement.
Its high AUROC does not by itself establish better memory behavior.

The 256K results concern a fixed number of true facts buried in increasingly long, resampled prose.
They do not establish capacity for a growing knowledge base, reliable interpretation of denial or quotation, or a universal context length.
The next bottlenecks are extraction of the required links and recognizing whether a plausible relation is actually asserted.

More slots cannot repair a missing write.
