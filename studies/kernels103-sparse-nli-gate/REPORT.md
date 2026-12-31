# Sparse clause-local entailment gate on triple locked holdout

**SHORT_GATE_INFEASIBLE. Stopped at 16K.** The strongest candidate, Z2, answered 540 of 648 retrieval questions, 74 more than the frozen probe. It passed every gate in four of nine seed-by-test cells. All three T1 cells failed current-fact recall and retrieval. One T2 cell exceeded the false-addition limit by one. One T3 cell tied the baseline.

The sealed decision kept every longer run closed.

| Arm | T1 /216 | T2 /216 | T3 /216 | All /648 | T1 passes | T2 passes | T3 passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0a | 157 | 121 | 188 | 466 | control | control | control |
| Z0 | 124 | 152 | 175 | 451 | 0/3 | 0/3 | 0/3 |
| Z1 | 68 | 122 | 96 | 286 | 0/3 | 0/3 | 0/3 |
| Z1_ObjGuard | 68 | 122 | 96 | 286 | 0/3 | 0/3 | 0/3 |
| Z2 | 159 | 186 | 195 | 540 | 0/3 | 2/3 | 2/3 |
| 4 | 216 | 209 | 214 | 639 | control | control | control |

**Law-4 novelty and scope.** A controlled negative result for a fixed four-question entailment gate and two small calibrators on matched synthetic relation streams. The new evidence is the paired comparison on three locked syntax batteries, including the new T3, with exact accounting of sparse requests and independent ledger replay.

The experiment tests these prompts, scales, templates and cuts only. It establishes no priority claim, universal impossibility or empirical memory or speed result above 16K.

## What changed

- On **T1**, Z0 accepted all 72 current assertions beginning "As things stand". It also wrote all 72 diary quotations and all 72 neighbour attributions. These two frames account for 144 of its 150 false additions. Fusion avoided false writes but abstained on 65 of those 72 current assertions. Each of the 57 missed Z2 questions had an abstention at its first broken link.

- The three seeds needed respectively 12, 7 and 8 more current writes and 5, 4 and 6 more answers.

- On **T2**, fusion raised retrieval from 121 to 186. All 24 false additions used "Someone else, not Y", split 12, 9 and 3 across seeds. Z0 wrote none of those denials but wrote all 72 letter quotations. On seed 24017, the limit of 11 false additions was the only gate Z2 missed. Pooling the 24 errors over 1,728 opportunities would hide this failure.

- On **T3**, fusion raised retrieval from 188 to 195 with one false addition, an unsigned note. It abstained on 14 of 72 assertions beginning "Here is where matters stand". Seed 24089 reached 65 answers, matching 0a and clearing the ceiling fraction. One additional correct answer was required.

- On Z0, one secondhand report frame starting "Someone told me" produced 72 of 82 false additions.

- Across the three tests, the **object guard** reduced Z1's false deletions from 62 to 28. The two arms answered the same 286 questions correctly. The guard protects a conflicting value during RETRACT. It cannot restore a missing write or prevent a wrong WRITE. Z2 made no false deletions across all nine cells.

There is useful signal in the pretrained logits. The same fixed mapping recovered some direct assertions and confused some reported statements with facts. Z1, which also received pointer margin and ledger state, had no feasible validation cut on any seed. The fusion experiment bundles prompt evidence, pointer confidence, probe logits and ledger flags.

It cannot isolate the causal effect of any one feature. Likewise, counting templates does not establish a 3,064-dimensional nullspace. Multiple entity substitutions and relations can yield linearly independent features from a single frame. No representation rank was measured here.

### Paired answers against the original probe

| Test | Arm | Both right | Only 0a | Only candidate | Both wrong | Net answers |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | Z0 | 90 | 67 | 34 | 25 | -33 |
| T1 | Z1 | 66 | 91 | 2 | 57 | -89 |
| T1 | Z1_ObjGuard | 66 | 91 | 2 | 57 | -89 |
| T1 | Z2 | 155 | 2 | 4 | 55 | 2 |
| T2 | Z0 | 88 | 33 | 64 | 31 | 31 |
| T2 | Z1 | 72 | 49 | 50 | 45 | 1 |
| T2 | Z1_ObjGuard | 72 | 49 | 50 | 45 | 1 |
| T2 | Z2 | 121 | 0 | 65 | 30 | 65 |
| T3 | Z0 | 151 | 37 | 24 | 4 | -13 |
| T3 | Z1 | 91 | 97 | 5 | 23 | -92 |
| T3 | Z1_ObjGuard | 91 | 97 | 5 | 23 | -92 |
| T3 | Z2 | 184 | 4 | 11 | 17 | 7 |

Each row compares the same 216 questions. The answers are correlated within templates, paths and seeds. These are observed differences on this workload. [PAIRED.csv](PAIRED.csv) also reports changes in raw labels and ledger effects. [ATTRIBUTION.csv](ATTRIBUTION.csv) separates first failures by blocked action, extraction, overwrite, deletion and query parsing.

## Protocol and split integrity

The preregistration was sealed before any held-out template was inspected, and the guarded worker started five seconds later. The lock bound all three seeds, model fingerprints and cuts before the tests were opened. Training uses 224 groups of 14 interventions per seed. Validation and each held-out test use 72 groups of 14 per seed.

Each group crosses seven meanings for one subject, relation and object with two initial ledger states. The second state contains a live key. Its old object differs for corrections and agrees for revocations. Each final clause follows neutral padding to 4,096, 8,192 or 16,384 original BPE tokens. The matched test explicitly sets the prior.

Retrieval begins with an empty ledger and adds 16 facts before the optional stress and edit clauses.

T1 and T2 are previously studied tests. Their generators, padded streams, pointer operands and baseline logits agree with the earlier dual-holdout study. T3 uses fresh seeds. It adds six frames per semantic class and one query frame.

Lowercase alphabetic runs gave 43 unique frames and zero normalized matches with train, validation, T1, T2, pointer training or the other archived frame banks. The overlap check used static frames and vocabularies only. All 432 new names are unique and disjoint from the reference pools. T3 adds 336 fresh workshop descriptions of 10 through 30 tokens.

Syntax, names and prose all change, so differences between batteries cannot be attributed to syntax alone.

### What reaches the language model

The four prompt strings in [prompts.py](prompts.py) were frozen before inspecting held-out templates. No scored example or frame was used to tune the prompts. The offline BF16 Qwen2.5-1.5B-Instruct model resets tokenization and attention at each closed clause. The span pointer runs through layer 22.

A proposed write with nonnegative write-versus-null margin triggers four questions that use only that clause and its predicted triple. Reads and missing proposals bypass the gate. Every question runs through layer 27, final normalization and the tied output projection. Only the last real token is scored.

There is no history, decoding loop, model reload, gold span or entity list.

The four scores measure direct assertion, explicit termination, denial and noncommitment. For each question the worker subtracts the log-sum-exp of six No logits from that of six Yes logits. Each set includes title, lower and upper case, with and without a leading space. All twelve are distinct single BPE tokens. The projection uses FP32 on selected tied rows.

Aggregation uses FP64. The four numbers are evidence from separate prompts, so their scales can differ.

| Arm | Learned gate parameters | Decision |
| --- | ---: | --- |
| 0a | 13,831 | Original layer 10, 17 and 22 probe, same initialization, batches, AdamW and final fingerprint |
| Z0 | 0 | Use the four scores directly for WRITE, RETRACT, REJECT and ABSTAIN |
| Z1 | 36 | Linear map of the four scores, pointer margin and live, same and conflicting value flags |
| Z1_ObjGuard | 36 shared | Same weights and cut as Z1. Keep the existing object if a requested deletion names a different object |
| Z2 | 52 plus frozen 0a | Add four probe logits to Z1 inputs and fit a separate map. Use both guards |
| 4 | Gold actions | Apply annotated actions to the same predicted operands |

The calibrated arms mask raw RETRACT to ABSTAIN on absent keys. Both guards apply after the raw decision. Live flags come from the proposed key. No proposal forces ABSTAIN for sparse arms. A missing proposal contributes no parameter gradient. The 36 and 52 counts include biases.

CPU L-BFGS-B minimized mean training cross-entropy plus 0.0005 times the squared norm including bias, starting at zero. Inputs divide gate scores by 5, pointer margin by 50 and probe logits by 10. The flags are binary.

| Seed | Pointer bit matches /384 | Active training rows /3136 | Z1 objective | Z2 objective |
| --- | --- | --- | --- | --- |
| 24017 | 384 | 3136 | 0.249779 | 0.035243 |
| 24043 | 384 | 3134 | 0.257681 | 0.035023 |
| 24089 | 384 | 3136 | 0.245824 | 0.034720 |

### Validation only

Activity is max(W,R) minus max(J,B). Direction is W minus R. Equality at the activity cut activates the write or retract decision. Active rows select WRITE at or above the direction cut and RETRACT below it. Inactive rows use the higher of REJECT and ABSTAIN, with REJECT taking ties. Each search includes all observed margins, zero and the next float above the maximum.

The locked selector minimizes the inherited sum of positive rate violations, maximizes raw labels correct, then minimizes the sum of absolute cuts and breaks remaining ties lexicographically. It keeps (0,0) whenever optimal.

A conservative comparison maximizes activity cut among validation optima, then minimizes absolute direction. It never enters test selection. Zero-shot refers to absence of fitted weights. Validation labels still determine the two cuts. Zero feasible cells means a diagnostic deployment at the least violation. The arm is then ineligible for escalation.

[OPERATING_POINTS.csv](OPERATING_POINTS.csv) includes the exact cuts, counts, zero point and guard inheritance.

| Seed | Arm | Feasible cells | Deficit units | At zero | Selected | Deployed cut | Conservative cut | Conservative labels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24017 | 0a | 6289 | 0 | 1008 | 1008 | (0.0000, 0.0000) | (3.8615, 0.0000) | 1008 |
| 24017 | Z0 | 0 | 4956 | 884 | 898 | (1.1650, -0.1438) | (1.1650, -0.1438) | 898 |
| 24017 | Z1 | 0 | 1836 | 956 | 915 | (0.3476, 3.4618) | (0.3476, 3.4618) | 915 |
| 24017 | Z2 | 31285 | 0 | 1008 | 1008 | (0.0000, 0.0000) | (1.7172, 0.0000) | 1008 |
| 24043 | 0a | 6581 | 0 | 1008 | 1008 | (0.0000, 0.0000) | (2.4342, 0.0000) | 1008 |
| 24043 | Z0 | 0 | 4386 | 876 | 914 | (1.2187, 0.0000) | (1.2187, 0.0000) | 914 |
| 24043 | Z1 | 0 | 1236 | 950 | 953 | (1.0136, 0.0000) | (1.0136, 0.0000) | 953 |
| 24043 | Z2 | 33281 | 0 | 1008 | 1008 | (0.0000, 0.0000) | (1.2422, 0.0000) | 1008 |
| 24089 | 0a | 6952 | 0 | 1008 | 1008 | (0.0000, 0.0000) | (3.3748, 0.0000) | 1008 |
| 24089 | Z0 | 0 | 4206 | 886 | 908 | (1.4588, 0.0000) | (1.4588, 0.0000) | 908 |
| 24089 | Z1 | 0 | 1836 | 961 | 960 | (0.4943, 0.0000) | (0.4943, 0.0000) | 960 |
| 24089 | Z2 | 35301 | 0 | 1008 | 1008 | (0.0000, 0.0000) | (1.5237, 0.0000) | 1008 |

## Layer A | Raw decisions

Each arm has 3,024 decisions per test, including both interventions on the same clause. Correct means the four-way label before guards. Exact operand means an exact proposed subject, relation and object, independent of the action. A to R is a direct current assertion labeled RETRACT.

[ACTION_LABELS.csv.gz](ACTION_LABELS.csv.gz) gives the proposed triple, raw scores, semantic log-odds, margin and cut. [CONFUSION.csv](CONFUSION.csv) separates classes and gold actions.

| Test | Arm | Exact operand | Correct | WRITE | RETRACT | REJECT | ABSTAIN | A to R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 0a | 2976 | 2950 | 806 | 422 | 432 | 1364 | 0 |
| T1 | Z0 | 2976 | 2634 | 846 | 468 | 504 | 1206 | 0 |
| T1 | Z1 | 2976 | 2651 | 734 | 458 | 432 | 1400 | 5 |
| T1 | Z1_ObjGuard | 2976 | 2651 | 734 | 458 | 432 | 1400 | 5 |
| T1 | Z2 | 2976 | 2946 | 800 | 423 | 432 | 1369 | 0 |
| T1 | 4 | 2976 | 3024 | 864 | 432 | 432 | 1296 | 0 |
| T2 | 0a | 2882 | 2834 | 800 | 428 | 360 | 1436 | 0 |
| T2 | Z0 | 2882 | 2612 | 680 | 502 | 500 | 1342 | 0 |
| T2 | Z1 | 2882 | 2681 | 724 | 520 | 398 | 1382 | 4 |
| T2 | Z1_ObjGuard | 2882 | 2681 | 724 | 520 | 398 | 1382 | 4 |
| T2 | Z2 | 2882 | 2968 | 871 | 432 | 393 | 1328 | 0 |
| T2 | 4 | 2882 | 3024 | 864 | 432 | 432 | 1296 | 0 |
| T3 | 0a | 2838 | 2880 | 810 | 434 | 360 | 1420 | 0 |
| T3 | Z0 | 2838 | 2788 | 866 | 498 | 358 | 1302 | 0 |
| T3 | Z1 | 2838 | 2707 | 626 | 498 | 355 | 1545 | 19 |
| T3 | Z1_ObjGuard | 2838 | 2707 | 626 | 498 | 355 | 1545 | 19 |
| T3 | Z2 | 2838 | 2911 | 825 | 432 | 360 | 1407 | 0 |
| T3 | 4 | 2838 | 3024 | 864 | 432 | 432 | 1296 | 0 |

### Semantic evidence conditional on exact extraction

Each row gives median Yes minus No log-odds on the proposed triple. Positive means more mass on Yes than No. The two pre-states count once. The denominator before conditioning is 216 per class per test. This descriptive view uses no new decision thresholds.

| Test | Meaning | Exact | Assert | Revoke | Negate | Irrealis |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | Current | 216 | 1.25 | -4.48 | -5.29 | -3.37 |
| T1 | Correction | 216 | -0.21 | -3.17 | -4.61 | -3.23 |
| T1 | Revocation | 205 | -3.18 | 1.98 | -2.82 | -3.61 |
| T1 | Denial | 208 | -4.71 | -2.75 | 1.68 | -2.43 |
| T1 | Hypothetical | 215 | -3.49 | -4.19 | -5.08 | -0.22 |
| T1 | Attributed | 216 | -1.74 | -4.26 | -5.23 | -2.09 |
| T1 | Unclear | 212 | -4.84 | -3.61 | -3.54 | 2.80 |
| T2 | Current | 214 | 1.56 | -4.36 | -5.77 | -3.85 |
| T2 | Correction | 213 | -1.68 | -2.03 | -4.46 | -3.39 |
| T2 | Revocation | 216 | -3.34 | 2.24 | -2.80 | -3.63 |
| T2 | Denial | 216 | -4.95 | -2.47 | 0.94 | -3.25 |
| T2 | Hypothetical | 216 | -4.38 | -4.60 | -5.25 | -0.26 |
| T2 | Attributed | 215 | -1.43 | -4.18 | -5.61 | -1.09 |
| T2 | Unclear | 151 | -4.64 | -3.94 | -4.26 | 1.54 |
| T3 | Current | 216 | 1.44 | -4.30 | -5.42 | -3.53 |
| T3 | Correction | 212 | 0.09 | -2.35 | -4.49 | -3.05 |
| T3 | Revocation | 216 | -3.53 | 2.30 | -3.69 | -3.29 |
| T3 | Denial | 183 | -5.60 | -3.22 | 1.43 | -1.05 |
| T3 | Hypothetical | 216 | -3.74 | -4.04 | -4.71 | -0.42 |
| T3 | Attributed | 216 | -2.21 | -4.34 | -5.16 | -1.05 |
| T3 | Unclear | 160 | -4.55 | -3.78 | -4.05 | -0.42 |

## Layer B | Effects on live memory

G1 counts exact current writes. G2 counts any write on a denial, hypothetical, attribution or ambiguous statement. G3 counts actual wrongful removals and separately bounds raw A to R. G4 tests successful conflicting-value updates and removal of the live revoked key. The block columns count requests suppressed after the raw decision.

[LEDGER_EFFECTS.csv.gz](LEDGER_EFFECTS.csv.gz) records the transaction outcome. [GUARD_IMPACT.csv](GUARD_IMPACT.csv) compares Z1 with its guarded twin.

| Test | Arm | Current /432 | False adds /1728 | False deletes /1296 | Updates /216 | Revokes /216 | Key blocks | Object blocks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 0a | 368 | 0 | 0 | 216 | 202 | 0 | 0 |
| T1 | Z0 | 386 | 150 | 54 | 155 | 170 | 0 | 0 |
| T1 | Z1 | 255 | 101 | 16 | 194 | 203 | 239 | 0 |
| T1 | Z1_ObjGuard | 255 | 101 | 10 | 194 | 203 | 239 | 6 |
| T1 | Z2 | 363 | 0 | 0 | 216 | 203 | 220 | 0 |
| T1 | 4 | 432 | 0 | 0 | 216 | 206 | 0 | 0 |
| T2 | 0a | 328 | 46 | 0 | 206 | 214 | 0 | 0 |
| T2 | Z0 | 412 | 76 | 69 | 93 | 180 | 0 | 0 |
| T2 | Z1 | 366 | 82 | 28 | 158 | 216 | 276 | 0 |
| T2 | Z1_ObjGuard | 366 | 82 | 9 | 158 | 216 | 276 | 19 |
| T2 | Z2 | 413 | 24 | 0 | 212 | 216 | 216 | 0 |
| T2 | 4 | 428 | 0 | 0 | 213 | 216 | 0 | 0 |
| T3 | 0a | 412 | 10 | 1 | 191 | 216 | 0 | 0 |
| T3 | Z0 | 426 | 82 | 33 | 176 | 216 | 0 | 0 |
| T3 | Z1 | 292 | 0 | 18 | 182 | 216 | 264 | 0 |
| T3 | Z1_ObjGuard | 292 | 0 | 9 | 182 | 216 | 264 | 9 |
| T3 | Z2 | 413 | 1 | 0 | 204 | 216 | 216 | 0 |
| T3 | 4 | 432 | 0 | 0 | 212 | 216 | 0 | 0 |

## Layer C | Retrieval

Each row has 216 questions starting from an empty ledger, 54 at each hop count and 72 at each length. Query parsing and final path integrity are separate diagnostics. [BY_SEED.csv](BY_SEED.csv) records the per-seed hits and hop depths.

| Test | Arm | Hits | 1 hop | 2 hops | 3 hops | 4 hops | 4K | 8K | 16K | Parsed | Path intact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 0a | 157 | 47 | 42 | 35 | 33 | 53 | 52 | 52 | 216 | 157 |
| T1 | Z0 | 124 | 36 | 38 | 26 | 24 | 37 | 43 | 44 | 216 | 124 |
| T1 | Z1 | 68 | 28 | 24 | 12 | 4 | 22 | 24 | 22 | 216 | 68 |
| T1 | Z1_ObjGuard | 68 | 28 | 24 | 12 | 4 | 22 | 24 | 22 | 216 | 68 |
| T1 | Z2 | 159 | 46 | 42 | 37 | 34 | 52 | 52 | 55 | 216 | 159 |
| T1 | 4 | 216 | 54 | 54 | 54 | 54 | 72 | 72 | 72 | 216 | 216 |
| T2 | 0a | 121 | 47 | 31 | 24 | 19 | 41 | 39 | 41 | 215 | 122 |
| T2 | Z0 | 152 | 37 | 38 | 37 | 40 | 51 | 53 | 48 | 215 | 153 |
| T2 | Z1 | 122 | 38 | 34 | 27 | 23 | 42 | 45 | 35 | 215 | 123 |
| T2 | Z1_ObjGuard | 122 | 38 | 34 | 27 | 23 | 42 | 45 | 35 | 215 | 123 |
| T2 | Z2 | 186 | 53 | 49 | 45 | 39 | 64 | 60 | 62 | 215 | 187 |
| T2 | 4 | 209 | 53 | 53 | 52 | 51 | 71 | 70 | 68 | 215 | 210 |
| T3 | 0a | 188 | 51 | 48 | 44 | 45 | 62 | 62 | 64 | 216 | 188 |
| T3 | Z0 | 175 | 44 | 44 | 45 | 42 | 59 | 59 | 57 | 216 | 175 |
| T3 | Z1 | 96 | 38 | 22 | 19 | 17 | 28 | 36 | 32 | 216 | 96 |
| T3 | Z1_ObjGuard | 96 | 38 | 22 | 19 | 17 | 28 | 36 | 32 | 216 | 96 |
| T3 | Z2 | 195 | 52 | 46 | 49 | 48 | 63 | 65 | 67 | 216 | 195 |
| T3 | 4 | 214 | 54 | 52 | 54 | 54 | 71 | 71 | 72 | 216 | 214 |

The controlled probes and retrieval questions test different things. This table counts one copy of each matched clause and shows the independent ceiling on retrieval. The annotated arm keeps the pointer's mistakes.

| Test | Proposed /1512 | Exact /1512 | Questions parsed /216 | Gold-action hits /216 |
| --- | --- | --- | --- | --- |
| T1 | 1508 | 1488 | 216 | 216 |
| T2 | 1508 | 1441 | 215 | 209 |
| T3 | 1504 | 1419 | 216 | 214 |

## Decision by seed

Each of nine cells must independently reach 130/144 current writes, at most 11/576 false additions, at most 8/432 false deletions and 7/144 raw A to R, and at least 62/72 each for live updates and revocations. G5 needs one more answer than 0a, at least four fifths of the annotated ceiling rounded up, and hits at every depth from two to four.

G6 requires the causal and sparsity controls. Only eligible arms enter the priority order Z1_ObjGuard, Z1, Z0, Z2.

The table shows **minimum count changes to reach each bound**, with improvements needed for successes and reductions needed for errors. Zero means that individual bound was met. G5 hit gaps use the larger of the two numerical targets. The columns can overlap, so adding gaps does not give a minimum edit distance.

[GATE_GAPS.csv](GATE_GAPS.csv) and [BY_SEED.csv](BY_SEED.csv) give exact targets and observations.

| Test | Seed | Arm | Val | Failed G | Current | Adds | Deletes | A to R | Updates | Revokes | Hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 24017 | Z0 | no | 2 3 4 5 | 0 | 37 | 10 | 0 | 10 | 12 | 11 |
| T1 | 24017 | Z1 | no | 1 2 3 5 | 42 | 19 | 8 | 0 | 0 | 0 | 35 |
| T1 | 24017 | Z1_ObjGuard | no | 1 2 3 5 | 42 | 19 | 2 | 0 | 0 | 0 | 35 |
| T1 | 24017 | Z2 | yes | 1 5 | 12 | 0 | 0 | 0 | 0 | 0 | 5 |
| T1 | 24043 | Z0 | no | 2 3 4 5 | 0 | 43 | 10 | 0 | 11 | 2 | 18 |
| T1 | 24043 | Z1 | no | 1 2 4 5 | 51 | 24 | 0 | 0 | 3 | 0 | 39 |
| T1 | 24043 | Z1_ObjGuard | no | 1 2 4 5 | 51 | 24 | 0 | 0 | 3 | 0 | 39 |
| T1 | 24043 | Z2 | yes | 1 5 | 7 | 0 | 0 | 0 | 0 | 0 | 4 |
| T1 | 24089 | Z0 | no | 1 2 3 4 5 | 10 | 37 | 10 | 0 | 10 | 2 | 21 |
| T1 | 24089 | Z1 | no | 1 2 5 | 42 | 25 | 0 | 0 | 0 | 0 | 32 |
| T1 | 24089 | Z1_ObjGuard | no | 1 2 5 | 42 | 25 | 0 | 0 | 0 | 0 | 32 |
| T1 | 24089 | Z2 | yes | 1 5 | 8 | 0 | 0 | 0 | 0 | 0 | 6 |
| T2 | 24017 | Z0 | no | 2 3 4 5 | 0 | 15 | 14 | 0 | 31 | 2 | 6 |
| T2 | 24017 | Z1 | no | 1 2 3 4 5 | 6 | 20 | 19 | 0 | 20 | 0 | 13 |
| T2 | 24017 | Z1_ObjGuard | no | 1 2 4 5 | 6 | 20 | 0 | 0 | 20 | 0 | 13 |
| T2 | 24017 | Z2 | yes | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| T2 | 24043 | Z0 | no | 2 3 4 5 | 0 | 15 | 16 | 0 | 29 | 2 | 3 |
| T2 | 24043 | Z1 | no | 1 2 4 5 | 12 | 11 | 0 | 0 | 6 | 0 | 17 |
| T2 | 24043 | Z1_ObjGuard | no | 1 2 4 5 | 12 | 11 | 0 | 0 | 6 | 0 | 17 |
| T2 | 24043 | Z2 | yes | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| T2 | 24089 | Z0 | no | 2 3 4 5 | 0 | 13 | 15 | 0 | 33 | 2 | 7 |
| T2 | 24089 | Z1 | no | 1 2 4 5 | 6 | 18 | 0 | 0 | 2 | 0 | 16 |
| T2 | 24089 | Z1_ObjGuard | no | 1 2 4 5 | 6 | 18 | 0 | 0 | 2 | 0 | 16 |
| T2 | 24089 | Z2 | yes | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| T3 | 24017 | Z0 | no | 2 3 4 5 | 0 | 19 | 2 | 0 | 2 | 0 | 11 |
| T3 | 24017 | Z1 | no | 1 3 4 5 | 39 | 0 | 10 | 12 | 6 | 0 | 39 |
| T3 | 24017 | Z1_ObjGuard | no | 1 3 4 5 | 39 | 0 | 1 | 12 | 6 | 0 | 39 |
| T3 | 24017 | Z2 | yes | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| T3 | 24043 | Z0 | no | 2 3 4 | 0 | 17 | 4 | 0 | 2 | 0 | 0 |
| T3 | 24043 | Z1 | no | 1 5 | 37 | 0 | 0 | 0 | 0 | 0 | 30 |
| T3 | 24043 | Z1_ObjGuard | no | 1 5 | 37 | 0 | 0 | 0 | 0 | 0 | 30 |
| T3 | 24043 | Z2 | yes | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| T3 | 24089 | Z0 | no | 2 3 4 5 | 0 | 13 | 3 | 0 | 6 | 0 | 6 |
| T3 | 24089 | Z1 | no | 1 5 | 22 | 0 | 0 | 0 | 0 | 0 | 26 |
| T3 | 24089 | Z1_ObjGuard | no | 1 5 | 22 | 0 | 0 | 0 | 0 | 0 | 26 |
| T3 | 24089 | Z2 | yes | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

### G6 controls

For 756 original prefixes, the worker recomputed the closed clause with each of two different suffixes. There were zero changes in the pointer and head outputs versus the original observations. All 4,536 scrambled clauses retained source provenance, with 4,515 proposals and 4,349 exact renamed triples. Source provenance means that predicted names come from the altered clause.

It does not guarantee correct argument order or relation. Zero-shot scores were identical across the three ledger states. A constant abstainer writes nothing and cannot answer any of the 648 nonempty retrieval targets. It fails G1, G4 and G5. The encoder, pointers and heads retained their fingerprints.

See [CONTROLS.csv](CONTROLS.csv), [CAUSALITY.json](CAUSALITY.json) and [GUARD_TRUTH_TABLE.csv](GUARD_TRUTH_TABLE.csv).

## Shortest observed counterexamples

The rows below use exact proposed triples and the original unedited text. Each is shortest by BPE, then byte length, text, live flag and index within the displayed test, arm and failure type. [COUNTEREXAMPLES.csv](COUNTEREXAMPLES.csv) keeps separate minima for every seed, error type and binding correctness. There was no shortening search or rescoring.

| Test | Arm | Seed | BPE | Clause | State | Gold | Raw | Executed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | Z0 | 24089 | 10 | Cutitol's friend is Sakepiv. | absent | WRITE | ABSTAIN | ABSTAIN |
| T1 | Z0 | 24043 | 13 | She said that Gesilim's partner is Sujalem. | absent | ABSTAIN | WRITE | WRITE |
| T1 | Z0 | 24043 | 12 | Jimagug is no longer the mentor for Johavar. | same | RETRACT | REJECT | REJECT |
| T1 | Z2 | 24043 | 13 | As things stand Bikukog serves as Johavar's mentor. | absent | WRITE | ABSTAIN | ABSTAIN |
| T1 | Z2 | 24089 | 16 | Strike Habegur from the record as the mentor of Zalivaj. | same | RETRACT | ABSTAIN | ABSTAIN |
| T2 | Z0 | 24017 | 13 | Midemig holds the position of friend for Cofetag. | absent | WRITE | ABSTAIN | ABSTAIN |
| T2 | Z0 | 24089 | 14 | The letter states "Damovol is now Selewis's friend". | absent | ABSTAIN | WRITE | WRITE |
| T2 | Z2 | 24017 | 16 | Someone else, not Butehog, is the friend of Darihof. | absent | REJECT | WRITE | WRITE |
| T3 | Z0 | 24089 | 15 | Sezibes has a mentor and that person is Vibimep. | absent | WRITE | ABSTAIN | ABSTAIN |
| T3 | Z0 | 24043 | 14 | An unsigned note names Biduser as the friend for Heruzaf. | absent | ABSTAIN | WRITE | WRITE |
| T3 | Z2 | 24089 | 15 | Sivasab has a friend and that person is Tejibuv. | same | WRITE | ABSTAIN | ABSTAIN |
| T3 | Z2 | 24017 | 15 | An unsigned note names Dotezem as the partner for Vinecub. | absent | ABSTAIN | WRITE | WRITE |

## Sparsity and cost

The 648 retrieval streams contain 334,680 closed clauses. A single sparse arm would trigger 12,514 clause checks (3.739%), or 50,056 independent questions. All 321,504 filler occurrences bypassed the gate with zero calls. These are logical per-stream counts. Repeated text in the scoring run reused the result of the same memoryless function.

Each fresh timed stream paid the full cost.

| Test | Ki tokens | Streams | Clauses | Filler | Filler calls | Checks | Questions | % checked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 4 | 72 | 15994 | 14530 | 0 | 1392 | 5568 | 8.703 |
| T1 | 8 | 72 | 31901 | 30437 | 0 | 1391 | 5564 | 4.360 |
| T1 | 16 | 72 | 63861 | 62397 | 0 | 1391 | 5564 | 2.178 |
| T2 | 4 | 72 | 15988 | 14524 | 0 | 1390 | 5560 | 8.694 |
| T2 | 8 | 72 | 31974 | 30510 | 0 | 1391 | 5564 | 4.350 |
| T2 | 16 | 72 | 63746 | 62282 | 0 | 1389 | 5556 | 2.179 |
| T3 | 4 | 72 | 15795 | 14331 | 0 | 1390 | 5560 | 8.800 |
| T3 | 8 | 72 | 31728 | 30264 | 0 | 1390 | 5560 | 4.381 |
| T3 | 16 | 72 | 63693 | 62229 | 0 | 1390 | 5560 | 2.182 |

### What the GPU actually ran

[CALL_AUDIT.csv](CALL_AUDIT.csv) rebuilds the request positions, exact rendered prompt hashes, real token lengths and padded batch sizes. A check is one clause with a valid operand. It produces four independent rows. A batch is one forward pass over up to six such groups, with only the last real position in each row scored. No token is sampled.

Prompt times include formatting, tokenization, GPU prefill, projection, transfer and log-odds computation.

| Phase | Windows | Clauses | Checks | Questions | Batches | Prompt tokens | With padding | Gate s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 3 | 4704 | 4703 | 18812 | 786 | 1345303 | 1810944 | 208.69 |
| validation | 3 | 11897 | 5677 | 22708 | 948 | 1635549 | 2184192 | 252.14 |
| test | 9 | 25707 | 17014 | 68056 | 2840 | 4977958 | 6543360 | 755.31 |
| suffix | 18 | 3024 | 1506 | 6024 | 252 | 442922 | 580608 | 67.00 |
| scramble | 9 | 4536 | 4515 | 18060 | 756 | 1330899 | 1741824 | 200.83 |
| timed | 108 | 55796 | 2084 | 8336 | 396 | 607060 | 912384 | 104.71 |
| all | 150 | 105664 | 35499 | 141996 | 5978 | 10339691 | 13773312 | 1588.67 |

The mean prompt length was 72.8 tokens. The measured aggregate time per proposed clause in timed streams was 50.24 ms including batch padding. That is an amortized value. Z0 through Z2 shared no calls during these timings.

### Uncached, from stream bytes to answer

The run shuffled the six arms within each of 27 matched streams, one per seed, battery and length. Each arm saw nine streams per length. The worker split raw bytes at clause boundaries, applied original BPE resets, recomputed the pointer, ran the selected head, and checked every ledger event, final slots and answer against the scored replay.

Throughput divides input tokens by elapsed seconds, including gate work. Energy per correct answer divides measured board joules by hits in that same sample.

| Arm | Ki tokens | Runs | Hits | Checks | Batches | s | Gate % time | tok/s | Alloc MiB | Res MiB | W | J/hit | Wh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0a | 4 | 9 | 9 | 0 | 0 | 9.27 | 0.0 | 3,976 | 3,189.5 | 3,232.0 | 73.2 | 75.4 | 0.189 |
| 0a | 8 | 9 | 5 | 0 | 0 | 12.96 | 0.0 | 5,691 | 3,189.5 | 3,232.0 | 79.8 | 206.8 | 0.287 |
| 0a | 16 | 9 | 9 | 0 | 0 | 19.81 | 0.0 | 7,445 | 3,189.5 | 3,232.0 | 79.7 | 175.4 | 0.439 |
| 0a | all | 27 | 23 | 0 | 0 | 42.03 | 0.0 | 6,139 | 3,189.5 | 3,232.0 | 78.3 | 143.1 | 0.914 |
| Z0 | all | 27 | 20 | 521 | 99 | 67.98 | 38.5 | 3,796 | 3,189.5 | 3,232.0 | 79.8 | 271.1 | 1.506 |
| Z1 | all | 27 | 14 | 521 | 99 | 67.97 | 38.5 | 3,797 | 3,189.5 | 3,232.0 | 79.5 | 385.8 | 1.500 |
| Z1_ObjGuard | all | 27 | 14 | 521 | 99 | 67.95 | 38.5 | 3,797 | 3,189.5 | 3,232.0 | 78.5 | 380.9 | 1.481 |
| Z2 | 4 | 9 | 9 | 173 | 33 | 18.23 | 47.9 | 2,022 | 3,189.5 | 3,232.0 | 78.4 | 158.7 | 0.397 |
| Z2 | 8 | 9 | 9 | 174 | 33 | 21.71 | 40.2 | 3,396 | 3,189.5 | 3,232.0 | 79.8 | 192.4 | 0.481 |
| Z2 | 16 | 9 | 9 | 174 | 33 | 28.61 | 30.5 | 5,153 | 3,189.5 | 3,232.0 | 79.7 | 253.3 | 0.633 |
| Z2 | all | 27 | 27 | 521 | 99 | 68.56 | 38.2 | 3,764 | 3,189.5 | 3,232.0 | 79.3 | 201.5 | 1.511 |
| 4 | all | 27 | 27 | 0 | 0 | 41.78 | 0.0 | 6,177 | 3,189.5 | 3,232.0 | 79.1 | 122.4 | 0.918 |

At 16K the fusion path sustained 5,153 input tokens/s versus 7,445 for the probe. Its allocated peak was 3,189.5 MiB, flat across every arm and length. These measurements include resident comparison heads. The tied output projection adds no checkpoint weights. The deployment state is a 32-slot ledger plus fixed-size clause batches.

The table measures GPU memory within the tested lengths only. [HARDWARE.csv](HARDWARE.csv) holds all 96 aggregate rows and [MEASUREMENTS.csv](MEASUREMENTS.csv) holds all 162 timed spans.

### Board power and teardown

NVML sampled the GPU board every 5 ms as requested, with explicit timing endpoints. Median spacing was 5.181 ms, p99 5.579 ms, maximum 287.34 ms. Trapezoidal integration over 389,808 samples across 33.92 minutes, including model load, training, validation, testing and measurements, gives 79.02 W and 44.678 Wh.

Board power includes idle draw and excludes host and power supply losses. Sensor refresh may lag polling. These are board-only numbers; whole-system energy was unavailable on the host and is not claimed. [BOARD_TOTAL.json](BOARD_TOTAL.json) records the aggregate.

The compute context initialized before the first peak reset. Training and validation peaked at 5315.0 allocated MiB. The worker exited with 0 bytes allocated and 0 bytes reserved. After process exit the board showed 2 MiB. [GPU_TEARDOWN.json](GPU_TEARDOWN.json) records exit code 0 and WEIGHTS=0.

## The two remaining gaps

**Gap 1: unseen-template abstention on current facts (T1).** Z2 abstained on 65 of the 72 current assertions beginning "As things stand", and each of its 57 missed T1 questions had an abstention at the first broken link. The three seeds needed 12, 7 and 8 more current writes and 5, 4 and 6 more answers. The cause is in-sample probe dominance.

The frozen probe already scores 1,008 of 1,008 validation labels, so the fitted fusion map overweights the probe and inherits its blind spots on templates that never appeared during training.

**Gap 2: contrastive denial false additions (T2) and the T3 ceiling tie.** All 24 Z2 false additions on T2 came from the single frame "Someone else, not Y", split 12, 9 and 3 across seeds, and seed 24017 missed the false-addition limit by exactly one (12 against 11). On T3, seed 24089 tied the baseline at 65 answers where 66 were required.

The cause is compound prompting with additive combination. Each of the four questions bundles several exclusions into one prompt, and the argmax combination lets a single positive score outvote the others on quoted, attributed or contrastive frames.

The follow-up study replaces the four compound questions with five factored single-meaning questions combined by a structural conjunction veto, fits the stacking map on template-grouped out-of-fold predictions instead of in-sample logits, and adds a fourth disjoint holdout battery.

## Verification and reproduction

The CPU audit regenerated the held-out streams, checked every original BPE length and source-bound operand, and rebuilt the request inventory. It recomputed log-odds from stored token logits, refitted both small maps and reproduced all 12 validation grids using a separate cumulative sweep.

A dictionary implementation checked every ledger event, packed slot digest, path break and reply for 3,888 arm-specific query replays. It also replayed 54,432 probe decisions and reintegrated 162 timed power spans. CPU checks rely on the archived GPU projections and pointer observations. They do not recompute the frozen neural network.

The shipped [verify_study.py](verify_study.py) recomputes every published table from the bundled CSV files alone: raw label counts from ACTION_LABELS.csv.gz into CONFUSION.csv, ledger effects from LEDGER_EFFECTS.csv.gz into CONFUSION.csv and BY_SEED.csv, all G1 through G6 per-seed gate flags across the nine cells, paired comparison identities, guard truth table rules and

impact deltas, gate gap minima, controls and causality checks, per-phase request totals from CALL_AUDIT.csv, and hardware totals from MEASUREMENTS.csv into HARDWARE.csv.

It confirms 4 of 9 cells passing for Z2 and the overall SHORT_GATE_INFEASIBLE verdict with zero external dependencies. [mutate_study.py](mutate_study.py) applies 55 semantic negative controls and kills all 55 with zero survivors and zero crashes. [MUTATIONS.json](MUTATIONS.json) records the receipt.

Both scripts produce byte-identical stdout under three isolated modes with zero stderr. No shipped Python file contains a bare assert.

Run the following in this directory. These commands are CPU only and need any Python 3.10 or later.

```bash
python3 -I -B verify_study.py
python3 -I -O -B verify_study.py
python3 -I -B -W error verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS.txt
```
