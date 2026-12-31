# Technical report: scope polarity short gate

This report documents the controlled comparison behind the SHORT_GATE_INFEASIBLE verdict at the 16K token stop gate for the ledger-authorization question on issue #103. It accompanies [README.md](README.md), which carries the headline tables and the verification commands. Every number below is recomputed from the shipped files by [verify_study.py](verify_study.py).

## Decision and scope

The question is whether local attention can authorize ledger changes after extraction succeeds. The span pointer, the clause-reset tokenizer, the frozen encoder and the original 32-slot ledger stayed fixed. The only learned choice under comparison was the action head. Six arms were evaluated on three seeds (24017, 24043, 24089) at 4,096, 8,192 and 16,384 tokens.

Arm 0 is the existing probe refit on the matched data. Arms 1 to 3b share a budget of 124,618 trainable parameters. Arm 4 is the annotated ceiling.

The verdict logic is recorded in [STAGE1_VERDICT.json](STAGE1_VERDICT.json). A learned arm qualifies for escalation only if it is feasible on all three validation seeds and passes all six gates on all three test seeds. No learned arm did. The primary arm (3a) was infeasible on validation seed 24089, so the verdict is SHORT_GATE_INFEASIBLE rather than a plain fail.

No OOD-58 evaluation or long run took place, and no test cut was substituted for a validation cut.

## Selection and the cut rule

Selection used only validation data: more feasible seeds first, then lower total violation, then more correct labels, then a preference for cross-entropy. Arms 3a and 3b tied on feasible seeds; the lower violation selected 3a.

For logits W, R, J and B (write, retract, reject, abstain), the activity score is max(W, R) minus max(J, B). At or above the activity cut, the head writes when W minus R reaches the direction cut and retracts below it. Below the activity cut it chooses the larger of J and B. Ties favor W and J. The zero pair gives ordinary argmax with this tie order.

The search enumerated every distinct empirical cut on each axis, including zero and the next representable value above the largest score. It minimized summed positive rate violations, then maximized raw label accuracy, then minimized the sum of absolute cut values, in lexicographic order. Infeasible settings remain diagnostic only.

[OPERATING_POINTS.csv](OPERATING_POINTS.csv) records the locked cuts, the searched cell counts and the argmax comparison counts. [PARETO.csv](PARETO.csv) records all 18,551 nondominated points with exact numerators, denominators and a representative cut per point.

## Why validation was infeasible on seed 24089

For arm 3a on seed 24089, enforcing all other limits left a minimum of 16 false deletions against 8 allowed. Enforcing the deletion limit and all criteria except false writes required at least 26 false writes against 11 allowed. For arm 3b, enforcing gates G1 to G3 capped the weaker of live correction and retraction at 35 of 72 against 62 required.

These statements cover this two-margin family only. [CONSTRAINT_LIMITS.csv](CONSTRAINT_LIMITS.csv) gives each bound with the other numerical limits imposed; NA means even those other limits were infeasible.

Arm 0 was feasible on all three validation seeds and all three test seeds (2,190 to 3,146 feasible test cuts), but its locked zero tie-break cut failed G1 on test. Every learned arm had zero feasible test cuts on every seed.

## Layer A: raw decisions

[ACTION_LABELS.csv](ACTION_LABELS.csv) expands the 4 by 4 confusion matrix by split, arm, seed, token count, semantic class and controlled prior key, with zero-support rows explicit. Invalid operands keep their raw label and cannot change a slot. The headline matrix for arm 3a on test is in [README.md](README.md).

Of the 347 revocations arm 3a called retract, 170 had no intended live key. Of the other 177, 173 deleted the intended key. A change from an absent to a live key changed only 15 of 1,512 paired arm 3a labels. [TEMPLATES.csv](TEMPLATES.csv) gives each surface form and the exact-operand subset.

Two current-fact forms account for every missed arm 3a write. It abstained on 72 of 72 instances of "As things stand {y} serves as {x}'s {r}." and on 64 of 72 of "For the time being {x} counts on {y} as a {r}." The other four current forms got 288 of 288 writes. The probe also struggled with the first form, abstaining on 62 of 72, which is why its zero cut failed G1 on unseen syntax.

These errors cluster by syntax even though every current proposal was correct.

## Layer B: ledger effects

WRITE inserts or updates. RETRACT matches the subject and relation regardless of object. REJECT and ABSTAIN leave entries unchanged. The ledger holds at most 32 keys with priority and age eviction. The retrieval trials supplied 16 initial facts, so they test authorization and retention below capacity. The pooled test table is in [README.md](README.md); [LEDGER_EFFECTS.csv](LEDGER_EFFECTS.csv) carries every cell.

G1 requires an exact write on at least 90% of current clauses. G2 allows at most 2% writes across the four nonfact classes, including overwrites. G3 allows at most 2% wrong deletions among live non-revocations and at most 5% raw current-to-retract labels. G4 requires at least 85% separately for conflicting live corrections and live revocations.

Per-seed test counts for arm 3a show what pooling hides:

| Test seed | Current / 144 | False writes / 576 | False deletions / 432 | Updates / 72 | Revokes / 72 | Correct / probe / ceiling | Failed gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 24017 | 96 | 76 | 4 | 71 | 57 | 21 / 54 / 72 | G1, G2, G4, G5 |
| 24043 | 100 | 57 | 6 | 67 | 49 | 22 / 53 / 72 | G1, G2, G4, G5 |
| 24089 | 100 | 97 | 11 | 72 | 67 | 18 / 50 / 72 | G1, G2, G3, G5 |

The pooled deletion rate was 21 of 1,296 (1.62%), but seed 24089 reached 11 of 432 (2.55%) and failed G3 on its own. All 230 false additions and all 21 false deletions of arm 3a occurred on exact proposed triples. Negations alone caused 142 writes and 18 deletions. Arm 3a called zero current facts retract and abstained on 136 of 432.

Limits of the ceiling: among the 3,024 matched test rows, 2,976 had the exact triple. Current facts and corrections were each 432 of 432. Revocations were 410 of 432, negations 416 of 432, hypothetical clauses 430 of 432, quotations 432 of 432 and ambiguous clauses 424 of 432. Even annotated actions missed 10 live revocations because the extracted key was wrong. The free retrieval paths had no such operand failures.

## Layer C: retrieval from an empty ledger

G5 requires strictly more exact answers than the probe and at least 80% of the annotated result on each seed, with a hit at each of two, three and four hops. Each length and condition has 72 queries; each hop count has 54. The two stress conditions append one clause from each nonfact class targeting the first key. The edit condition also corrects the final link and revokes a distractor.

The pooled table is in [README.md](README.md).

Every arm 3a success was also a probe success. Of its 155 first misses, 99 were denied at the source by abstention, 47 initially written links were broken by a later false write and 9 by a later deletion. All 59 probe misses began with abstention. [REQUIRED_LINKS.csv](REQUIRED_LINKS.csv) traces the 540 required source clauses per arm; [QUERIES.csv](QUERIES.csv) gives final answers and ledger hashes.

With the same parameter budget, arm 3a solved one more query than the matched MLP (61 against 60) and they shared 43 hits. Removing the ledger inputs gave 63 hits. Adding the directed error prior traded eight gains for eight losses relative to arm 3a: it cut false deletions from 21 to 8 but raised false additions from 230 to 310 and reduced successful live revocations from 173 to 161.

This experiment provides no evidence of a reliable retrieval advantage for the extra attention layers or the prior.

Calibration mattered. On arm 3a, moving from plain argmax to the locked cuts raised correct current commits from 292 to 296 while false writes rose from 150 to 230. Argmax itself failed G1 and G2. [OPERATING_POINTS.csv](OPERATING_POINTS.csv) contains both sets of counts; no additional point was deployed after test inspection.

## Cost of the short run

[RETRIEVAL_BY_HOP.csv](RETRIEVAL_BY_HOP.csv) joins every arm, seed, length and hop count to one uncached timed query. Each accuracy cell uses six queries. The timed subset uses trials 0 to 3 at each length, alternating conditions by length, for 36 queries and 344,064 input tokens per arm. Arm order was shuffled deterministically.

Every timed replay matched the offline events, packed ledger hash and answer; no score cache was used for timing.

The timer includes byte segmentation, tokenization, the frozen encoder through the pointer tap, proposal extraction, decision scoring, ledger prefill and query decoding. Inputs are closed clauses grouped by length and evaluated in parallel. Scores for every possible live state are computed up front; only the state actually reached can choose the action. Time per clause is the amortized wall time over the full batch.

NVML sampled board power every 5 ms where scheduling allowed. Trapezoidal integration over 96,749 measurements gave 73.87 W mean and 10.624 Wh for 517.78 seconds, including model loading, pointer fits, training, validation, accuracy and timing. The maximum sampled board memory was 5,925.25 MiB and the allocator peak before test was 5,317.20 MiB. Whole-system energy was unavailable on this host.

[HARDWARE.csv](HARDWARE.csv) uses measured correct answers only as the energy denominator; an unsuccessful timed trial has undefined joules per correct answer. The arms shared a process, so peak MiB is a conservative comparison of the harness.

The resource guard ran with a 10 GiB host memory floor, an idle GPU requirement and a 1,500 second timeout. [GPU_TEARDOWN.json](GPU_TEARDOWN.json) records zero allocated and reserved bytes, exit code 0, a post-process reading of 2 MiB and zero saved weights.

## What stayed fixed

The original run had removed pointer checkpoints. Each pointer was reconstructed in memory from the archived training split with the original optimizer and seed. All 1,152 archived development tuples matched bit for bit, including priority and margin. This establishes agreement on that tape; there is no old standalone parameter file to compare. The frozen Qwen2.5-1.5B-Instruct fingerprint was unchanged.

The code uses the original BPE tokenizer and span pooling, intent, joint candidate scoring and nonnegative proposal margin. Typed token markers come from predicted word tags. The source and object positions come from the winning pair; the relation position maximizes the predicted relation margin. A missing proposal has zero candidate vectors.

No gold offsets or entity lists reach the deployed scorer. [ledger.py](ledger.py) is a standalone copy of the transition engine that executed all ledger transitions and query walks.

## Data, model and controls

Each seed has 144 distinct generated names per split. The normalized frame counts are 57 training, 29 validation and 43 test, including one query frame per partition. Entity names and full frames were verified disjoint across splits and against the archived pointer training set; individual words may recur. Validation and test use separate neutral prose pools from the frozen corpus.

The fresh material consists of new syntax, names, combinations and paths.

Each training seed has 224 groups of 14 local probes. Validation and test have 72 groups each, evenly split across 4,096, 8,192 and 16,384 tokens. Inert prefixes were checked for zero write candidates before reuse. All 14 decisions count, including malformed operands. Each retrieval seed has 24 independent streams per length with one to four hops, six per hop.

All learned heads received the same ordered 384 batches of 64, AdamW with weight decay 0.01 and gradient clipping at 1. Arm 0 is the original gate with its pooled linear readout expanded to four outputs and refit on the matched data: 13,831 parameters at learning rate 0.002. Arms 1 to 3b each use 124,618 trainable parameters at learning rate 0.0015.

The local heads learn a 1,536 to 24 to 64 projection reading frozen layer-17 BPE states with predicted type embeddings and sinusoidal positions. The candidate query combines three pooled span vectors and the live, same-value and conflicting-value flags; arm 2 zeros all three. Two 64-wide blocks use four causal attention heads and a 151-wide feed-forward module.

Each clause has at most 256 input tokens and one appended query. Arm 1 uses pointwise MLPs and mean pooling in place of the additional attention. All arms share the frozen transformer extractor; equal trainable counts and update counts do not imply equal compute.

Arms 3a and 3b share initialization, examples and architecture. Arm 3b adds a directed error prior to the logits inside cross-entropy. The prior has shape 2 by 4 by 4, indexed by predicted proposal validity, target and a detached clause-only vote. With J = H + 0.5, the offset is log P(target given validity) + log P(vote given target and validity), estimated by row and joint totals of J.

The vote uses the terminal token before the candidate query; only previous training batches contribute, and counts freeze for validation and test.

The fixture relation vocabulary is mentor, friend and partner. The generator instantiates seven classes for each triple. Matched probes start from a controlled edge, followed by neutral text and a terminal probe; a different subject supplies the absent-key control. Corrections conflict, revocations match, and the other classes alternate between confirming and conflicting objects.

This deliberately changes the distribution of match features by class. The only ledger inputs to a conditioned head are the proposed key's three match flags. The free-running retrieval trials start empty.

## Causality and replay checks

On each seed the suffix after 84 unfinished clause cuts was changed. All 252 completed prefix score and proposal records stayed identical. Scrambling names on 1,512 test texts yielded 1,512 source-bound outputs, 1,510 valid proposals and 1,490 exact triples. The test checks causal provenance and the ability to bind unseen names; it does not require identical accuracy after renaming.

The no-ledger head's logits were invariant to the three ledger states, and a constant abstainer failed recall and retrieval. The recorded causality gate (G6) passed on all seeds; it is carried in [STAGE1_VERDICT.json](STAGE1_VERDICT.json) and is not independently recomputable from the shipped tapes.

## Hygiene and independent verification

The run recorded 0 CUDA bytes allocated and 2 MiB in use after process exit, with WEIGHTS=0. The sealed harness detected all 69 of its fault injections with no crashes and no survivors.

Both of its scripts passed in all three isolated modes (-I -B, -I -O -B, -I -B -W error) with identical output and zero stderr. These are recorded history, summarized in [STUDY_SUMMARY.json](STUDY_SUMMARY.json).

The shipped [verify_study.py](verify_study.py) re-derives the public claims independently: manifest hashes, tape structure, the 3,024 matched opportunities per arm and split, and the Layer A, B and C tables.

It replays the paired negation rows through [ledger.py](ledger.py) with labels recomputed from tape logits and locked cuts, re-derives the feasibility and gate logic, and recomputes the NVML energy from the raw trace for all 216 timed meters.

[mutate_study.py](mutate_study.py) applies 41 semantic negative controls against it with a 100% kill rate. Neither script loads weights, initializes CUDA or uses the network.

## Scope and limits

This is a controlled negative result for a small trained decision head on synthetic held-out syntax. The contribution is the matched comparison and the measured failure boundary. No claim of architectural priority or long-context generalization is made. The seven clause types omit cross-clause coreference and the three seeds share templates. Energy numbers cover the GPU board only.

The follow-up locked short-gate run tests a zero-shock multi-layer residual local-attention adapter anchored on the full-width probe representation, with validation-only max-margin calibration, key and object guarded retraction, and a second disjoint fresh-syntax holdout battery, keeping the exact same 16K stop gate before any OOD-58 or 512K run.
