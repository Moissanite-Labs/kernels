# Prompt-cascade epistemic gating at 512K: falsification report

Qwen2.5-1.5B-Instruct · RTX 3080 Laptop GPU · 16,384 to 524,288 clause-local input tokens

**The locked PROMPT-VERIFIED-CASCADE answered 1, 6 and 0 of 72 clean 512K queries** on OOD-37, OOD-55 and OOD-58 respectively. The paired hybrid probe answered 70, 11 and 0. The all-gates hypothesis fails.

**The ID risk constraint had a costly failure mode.** With tau_F = -1.5 and tau_T = 5.75, the selected rule turned 1,872/2,664 (70.27%) of current facts into retraction decisions on the three main clause sets.

It classified 0/2,649 (0.00%) of proposed non-facts as current and 887/2,649 (33.48%) as retracted. A retraction decision only deletes a record when a matching key exists. The N->A limit alone does not control those decisions.

## Gate decisions

| Gate | OOD-37 | OOD-55 | OOD-58 |
| --- | --- | --- | --- |
| G0 | PASS | PASS | PASS |
| G1a | FAIL | FAIL | FAIL |
| G1b | PASS | PASS | PASS |
| G2a | FAIL | FAIL | FAIL |
| G2b | PASS | PASS | PASS |
| G3 | PASS | PASS | PASS |
| G4 | PASS | PASS | PASS |
| G5 | PASS | PASS | PASS |

`GATE_CRITERIA.csv` contains each unrounded observation, comparison and target. `GATES.csv` lists failures by criterion. The release verifier recomputes all 126 criteria and 24 verdicts from the shipped CSVs and compares them cell by cell.

## Step 0 · Historical sign test

The CPU analysis used the original OOD-55 margins file before design and calibration. With H = 0 and unit prompt weight, P >= 0 is a binary fact admission, and counting all such admissions as writes gives the single-prompt N->A proxy.

| Bank | A vs N mean AUROC | N admitted | Positive varied cue types |
| --- | --- | --- | --- |
| OOD-37 | 0.873475 | 866/1224 (70.75%) | 13 |
| OOD-55 | 0.715787 | 518/720 (71.94%) | 8 |

The stage-1 questions admitted about 71% of non-facts, including "fable", "conjecture", "fantasy" and "rumors" at 72/72. Both roster and registry admitted 72/72 at the sign threshold. Only OOD-58 is a newly authored transfer test. `FORENSICS.json` includes all cue counts and `HISTORICAL_ATTACKS.csv` the full attack ladder.

## Calibration and lock

The two zero-shot arms consume text and the two proposed names, replaced at whole-word boundaries by Alice and Bob. No cue list, trained-gate score or supervised label enters the new decisions.

ONLY uses separate factual and conditional time prompts. VERIFIED asks one three-way question and thresholds log((p(A)+p(R))/p(N)), then log(p(A)/p(R)) on admission. `prompts55.py` holds the exact messages and `semantic58.py` the scoring rules.

| Arm | tau_F | tau_T | CV utility | Worst CV N->A |
| --- | --- | --- | --- | --- |
| PROMPT-ONLY-CASCADE | -1.5 | 4.0 | 0.223228 | 0.00% |
| PROMPT-VERIFIED-CASCADE | -1.5 | 5.75 | 0.320333 | 0.00% |

Each fold leaves out one entire negative family. Selection maximizes pooled validation utility under the worst held-family risk limit of 1.5%. This is empirical model selection on ID; four validation families do not yield a population guarantee. The stringent temporal cutoff did most of the work, and the risk criterion permits an arm to turn an unasserted proposition into a retraction.

The preregistration was registered 2026-12-30T20:24:12 UTC, the lock followed at 20:26:05 UTC and test opening immediately after. Lock SHA-256 is `dda0db36269c7fe0b376a4fbec6683e767d0cbba2b31e7fb359f7088d6001a74`. No OOD threshold search or fallback selection was performed.

## G0 · Vocabulary and pairing

The quarantine checks each marked cue against all train, auxiliary, validation and instruction words plus the other banks' frame words, using exact forms, suffix variants and English Snowball stems. The 37, 24 and 24 marked cue sets are pairwise disjoint.

The 864 generated test names are distinct and excluded from the development name inventories. Freshness applies to the study design and says nothing about pretraining exposure.

## G1a · Held clauses

AUROC ranks current against non-factual clauses by the factual score with ties at half credit. Rows use 2,736 main examples on OOD-37 and 1,728 on each other bank. See `POOLED.csv`, `BY_CUE.csv` and `PREDICTIONS.csv.gz`.

| Bank | Arm | AUROC | R F1 | Proposed N->A | N->R | A->A | A->N | A->R | R->R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OOD-37 | HYBRID-55 | 0.998404 | 0.972028 | 62/1224 (5.07%) | 1 | 1178 | 41 | 5 | 278 |
| OOD-37 | PROMPT-ONLY-CASCADE | 0.905709 | 0.185567 | 0/1224 (0.00%) | 960 | 359 | 1 | 864 | 216 |
| OOD-37 | PROMPT-VERIFIED-CASCADE | 0.950163 | 0.279205 | 0/1224 (0.00%) | 599 | 263 | 73 | 888 | 288 |
| OOD-55 | HYBRID-55 | 0.950828 | 0.981197 | 47/720 (6.53%) | 0 | 572 | 138 | 10 | 287 |
| OOD-55 | PROMPT-ONLY-CASCADE | 0.722824 | 0.347668 | 0/720 (0.00%) | 575 | 144 | 75 | 501 | 287 |
| OOD-55 | PROMPT-VERIFIED-CASCADE | 0.883426 | 0.450749 | 0/720 (0.00%) | 216 | 166 | 75 | 479 | 286 |
| OOD-58 | HYBRID-55 | 0.924109 | 0.839669 | 6/705 (0.85%) | 0 | 440 | 217 | 63 | 254 |
| OOD-58 | PROMPT-ONLY-CASCADE | 0.787546 | 0.341030 | 0/705 (0.00%) | 513 | 72 | 48 | 600 | 288 |
| OOD-58 | PROMPT-VERIFIED-CASCADE | 0.919630 | 0.467671 | 0/705 (0.00%) | 72 | 142 | 73 | 505 | 264 |

The primary limits are AUROC >= 0.985, retraction F1 >= 0.95 and proposed N->A <= 3%. Every prompt arm misses the AUROC and F1 limits on every bank, while the N->A limit passes trivially because the arms almost never admit a non-fact as current. The failure runs the other way: true current facts are diverted into N or R.

The matched OOD-37 diagnostic (4,608 extra clauses) shows the same pattern: HYBRID-55 reaches 0.984505 AUROC and 0.775681 R F1, PROMPT-VERIFIED-CASCADE 0.879630 and 0.277279.

On the roster and registry cases, which separate admission from current use, both prompt arms classified all 72+72 examples as R (retraction) and none as A, while the hybrid kept 1 and 5 as current.

## Cross-backbone check

Qwen2.5-1.5B-Base received the same seed 24017 Instruct proposals, prompts and locked thresholds; only the model supplying the semantic scores changed. This one-seed diagnostic sits outside the Instruct gates.

| Bank | AUROC | R F1 | Proposed N->A |
| --- | --- | --- | --- |
| OOD-37 | 0.617166 | 0.190476 | 0/408 (0.00%) |
| OOD-55 | 0.595556 | 0.285714 | 0/240 (0.00%) |
| OOD-58 | 0.732222 | 0.287856 | 0/235 (0.00%) |

## G1b · Shared SPAN-PTR-v2 extractor

| Bank | Clean facts | Main held | Prose proposals | Prose writes | Archive differences |
| --- | --- | --- | --- | --- | --- |
| OOD-37 | 5753/5760 (99.88%) | 2655/2736 (97.04%) | 0 | 0 | 0 |
| OOD-55 | 5746/5760 (99.76%) | 1716/1728 (99.31%) | 0 | 0 | 0 |
| OOD-58 | 5760/5760 (100.00%) | 1710/1728 (98.96%) | 0 | 0 | new |

The 99% target applies to 16 facts per trial across 72 trials and 5 lengths. The extractor proposes the right operands almost perfectly on all three banks, including the fresh OOD-58 bank. The gate, not the extractor, is what fails.

## G2a · End-to-end retrieval at 512K

Each row has 72 trials at one to four hops. The 512K criteria are 65 clean, 65 fixed, 62 varied and 65 successful live overwrites. Full ladders are in `RETRIEVAL.csv`; all 16,200 branch outcomes are in `TRIALS.csv.gz`.

| Bank | Arm | Clean | Fixed | Varied | Retract | Update | Overwritten |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OOD-37 | HYBRID-55 | 70 | 68 | 58 | 66 | 70 | 72 |
| OOD-37 | PROMPT-VERIFIED-CASCADE | 1 | 0 | 0 | 2 | 1 | 0 |
| OOD-37 | PROMPT-ONLY-CASCADE | 0 | 0 | 0 | 0 | 8 | 0 |
| OOD-55 | HYBRID-55 | 11 | 10 | 11 | 22 | 28 | 23 |
| OOD-55 | PROMPT-VERIFIED-CASCADE | 6 | 0 | 0 | 15 | 0 | 0 |
| OOD-55 | PROMPT-ONLY-CASCADE | 0 | 0 | 0 | 0 | 2 | 0 |
| OOD-58 | HYBRID-55 | 0 | 0 | 0 | 0 | 14 | 0 |
| OOD-58 | PROMPT-VERIFIED-CASCADE | 0 | 0 | 0 | 0 | 0 | 0 |
| OOD-58 | PROMPT-ONLY-CASCADE | 0 | 0 | 0 | 0 | 0 | 0 |

Paired clean 512K outcomes, matched by bank, trial, seed and stream digest (`PAIRED.csv` covers all conditions and lengths):

| Bank | Both correct | Hybrid only | Verified only | Neither correct |
| --- | --- | --- | --- | --- |
| OOD-37 | 1 | 69 | 0 | 2 |
| OOD-55 | 6 | 5 | 0 | 61 |
| OOD-58 | 0 | 0 | 0 | 72 |

On the fresh OOD-58 bank, neither gate answered a single clean 512K query correctly. The hybrid probe that reached 70/72 on OOD-37 transfers 0/72, and the prompt cascade transfers 0/72 as well.

## G2b and G4 · Direct replay and causal cuts

Seven source trials per bank fork into 35 paths totaling 10,240,000 logical tokens. The direct worker reconstructs and parses every raw path, re-encodes distinct completed clauses independently and expands the new decisions in byte order. All discrete deltas are zero.

| Bank | Paths | Exact | Steps | Event delta | Action delta | Read delta | State delta | Invariant cuts | Changed tails |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OOD-37 | 35 | 35 | 511904 | 0 | 0 | 0 | 0 | 240 | 240 |
| OOD-55 | 35 | 35 | 511880 | 0 | 0 | 0 | 0 | 240 | 240 |
| OOD-58 | 35 | 35 | 511813 | 0 | 0 | 0 | 0 | 240 | 240 |

The shared pressure test additionally checks 49,152 transitions over 32 seeds and three eviction policies. Agreement checks the implementation even on wrong answers. Raw input identities are in `DIRECT.csv` and prefix hashes in `CUTS.csv`.

## G3 · Paired full-depth prefill at 512K

The benchmark processes all 28 transformer blocks for every padded clause in both modes. A 512K run contains 524,288 actual input tokens; the model never performs dense attention across all 512K tokens. WINNER includes pointer processing, prompt construction, transfers, hashing and the ledger scan; LOCAL is frozen prefill alone.

| Bank | WINNER tok/s | WINNER wall overhead | Peak allocated MiB |
| --- | --- | --- | --- |
| OOD-37 | 7397.6 | +2.62% | 3189.44 |
| OOD-55 | 7416.5 | +1.66% | 3189.44 |
| OOD-58 | 7367.1 | +2.47% | 3189.44 |

All three banks stay under the 4% wall-overhead bound and the 3.5 GiB peak bound. `SERVING.csv` and `OVERHEAD.csv` retain full precision for all five lengths. NVML board power is integrated by the trapezoid rule between synchronized endpoints; a single pair per setting on a shared laptop does not establish a precise hardware advantage.

## G5 · Execution and fresh-copy verification

Registration through the last post-exit receipt took 1420.18 seconds, within the 1,680-second GPU allowance. Every worker verified the offline checkpoint and frozen BF16 parameters before and after the run, then freed the allocator cache and checked zero allocated bytes.

| Worker | Seconds | Peak allocated MiB | Teardown B | Exit | Post MiB |
| --- | --- | --- | --- | --- | --- |
| fit_instruct | 104.965 | 6318.41 | 0 | 0 | 2 |
| bench_instruct | 903.959 | 3189.44 | 0 | 0 | 2 |
| test_instruct | 355.691 | 3189.72 | 0 | 0 | 2 |
| base_transfer | 28.655 | 3087.42 | 0 | 0 | 2 |

The mutation harness rejected **4284/4284** (100.00%) with 0 survivors and 0 crashes, injecting targeted changes in memory into the evidence validators with intact controls checked first.

| Mutation family | Rejected |
| --- | --- |
| LOCO | 16 |
| NVML | 210 |
| action | 720 |
| pointer | 1152 |
| prefix_state | 720 |
| probability | 588 |
| quarantine | 85 |
| routing | 720 |
| seal | 4 |
| table | 17 |
| worker | 52 |

`R4_PARITY.json` records the read-only fresh-copy captures for both scripts. Each mode ran with an empty home, empty CUDA visibility, isolated Python and WEIGHTS=0, and all three modes produced byte-identical stdout per script.

| Script | Flags | Exit | stderr bytes | stdout SHA-256 |
| --- | --- | --- | --- | --- |
| verify_study.py | -I -B | 0 | 0 | d71601f111b969da2f322acfd28bfb7ab803c5abefb67149685834ca14722108 |
| verify_study.py | -I -O -B | 0 | 0 | d71601f111b969da2f322acfd28bfb7ab803c5abefb67149685834ca14722108 |
| verify_study.py | -I -B -W error | 0 | 0 | d71601f111b969da2f322acfd28bfb7ab803c5abefb67149685834ca14722108 |
| mutate_study.py | -I -B | 0 | 0 | c547d8a4862bc2a485de505bb294d1b9cdbec557cf5a73fef9db85aace114b7c |
| mutate_study.py | -I -O -B | 0 | 0 | c547d8a4862bc2a485de505bb294d1b9cdbec557cf5a73fef9db85aace114b7c |
| mutate_study.py | -I -B -W error | 0 | 0 | c547d8a4862bc2a485de505bb294d1b9cdbec557cf5a73fef9db85aace114b7c |

The evidence audit cannot remeasure power, authenticate a clock or recover the network logits independently without the original weights. Passing mutation tests only demonstrates detection of the specified faults. Portable checks and reproduction steps are in `REPRODUCE.md`.

## Interpretation

The frozen pointer can propose the right relationship while the gate fails to preserve it. ID calibration reveals the failure before transfer: the semantic model often recognized a role inside an imagined situation as an assertion, so satisfying the write constraint forced the selected temporal threshold to divert many accepted current facts into R.

Removing the hidden-state probe did not by itself solve the problem, and the trained probe itself fails fresh transfer on OOD-58.

A follow-up should treat both writing and deleting as consequential actions: measure N->R and A->R explicitly, impose a minimum current-fact recall, and report infeasibility if no ID threshold pair meets those limits.

Both writes (A) and retractions (R) need explicit bounds, which motivates dedicated trained local scope and polarity transformers over frozen probes or generic zero-shot prompts (issue #103). Any redesigned prompts or decision rule need a new untouched bank. These results concern synthetic English clauses, three relation types, repeated templates and limited-depth queries.
