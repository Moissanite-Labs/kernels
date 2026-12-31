# Scope polarity short gate for issue #103

This study asks whether a small local transformer can decide when to change a 32-slot fact ledger after a frozen encoder extracts a triple, at the same parameter budget as the existing linear probe. It ships the full evidence bundle plus an independent CPU verifier.

The verdict is SHORT_GATE_INFEASIBLE at the 16K token stop gate: no learned head passed validation on all three seeds, so no OOD-58 evaluation and no long-context run took place.

The frozen base encoder is Qwen2.5-1.5B-Instruct (open weights). The pointer, tokenizer and ledger are unchanged from the prior cascade work. The only learned choice under comparison is the action head that reads the extracted proposal and decides to write, retract, reject or abstain.

## Headline results

Six arms were compared on three seeds at 4K, 8K and 16K tokens. Arm 0 is the existing linear probe. Arms 1 to 3b are learned heads with a matched budget of 124,618 parameters. Arm 4 is the annotated ceiling: gold actions with the same predicted operands.

| Arm | Validation seeds feasible | Correct labels / 3,024 (test) | False writes / 1,728 | False deletions / 1,296 | Answers / 216 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 Existing probe | 3/3 | 2,950 | 0 | 0 | 157 |
| 1 Matched MLP | 0/3 | 2,146 | 418 | 42 | 60 |
| 2 No ledger input | 2/3 | 2,472 | 240 | 15 | 63 |
| 3a Full transformer | 2/3 | 2,476 | 230 | 21 | 61 |
| 3b Full with error prior | 2/3 | 2,416 | 310 | 8 | 61 |
| 4 Annotated ceiling | fixed | 3,024 | 0 | 0 | 216 |

The probe reached 1,008 of 1,008 correct labels on each validation seed and 2,950 of 3,024 on test, with 0 false writes, 0 false deletions and all 72 possessive negations rejected. It had 2,190 to 3,146 feasible test cuts per seed. It still failed gate G1 on test because its locked zero tie-break cut abstained on 62 of 72 instances of one unseen current-fact framing.

The full local transformer wrote all 72 possessive negations as facts, made 230 false writes and 21 false deletions, answered 61 of 216 retrieval queries and had 0 of 3 feasible test seeds. On seed 24089 the best achievable false deletions under the other limits was 16 against 8 allowed, so validation itself was infeasible for that seed.

## Why the small transformer lost

The probe (13,831 parameters) reads the full 1,536-dimensional whitened representation across three frozen encoder layers (10, 17 and 22) with 0.35 dropout. Whitening preserves the pretrained directions that separate affirmation from negation, so a linear readout can reject a negated clause.

The local transformer (124,618 parameters) taps a single mid-layer (layer 17) through a randomly initialized, unwhitened, dropout-free 1,536 to 24 to 64 bottleneck trained on 57 synthetic frames. The narrow unwhitened bottleneck wipes out the pretrained negation directions.

Both "Bodicez's partner is Dudokit." and "Bodicez's partner is not Dudokit." produce the same correct triple, and the transformer wrote both, with and without a live key. The probe rejected all 72 negations of that possessive form. See [models_reference.py](models_reference.py) for both architectures side by side and [PAIRED_NEGATION.csv](PAIRED_NEGATION.csv) for every pair.

## Layer A: raw decisions of the full transformer (test, pooled over seeds)

| Semantic class | Gold | Write | Retract | Reject | Abstain |
| --- | --- | ---: | ---: | ---: | ---: |
| Current | Write | 296 | 0 | 0 | 136 |
| Correction | Write | 420 | 0 | 0 | 12 |
| Revocation | Retract | 21 | 347 | 8 | 56 |
| Negation | Reject | 142 | 35 | 229 | 26 |
| Hypothetical or counterfactual | Abstain | 64 | 2 | 0 | 366 |
| Quoted or attributed | Abstain | 22 | 0 | 0 | 410 |
| Ambiguous or off-schema | Abstain | 2 | 4 | 18 | 408 |

Each class has 432 matched opportunities per split pooled over the three seeds, 3,024 per arm in total. [ACTION_LABELS.csv](ACTION_LABELS.csv) expands every cell by split, seed, arm, token count, class and prior key state.

## Layer B: ledger effects (test, pooled over seeds)

WRITE inserts or updates. RETRACT matches the subject and relation regardless of object. REJECT and ABSTAIN leave entries unchanged.

| Arm | Current committed / 432 | False additions / 1,728 | False deletions / 1,296 | Live updates / 216 | Live retractions / 216 | Fresh corrections / 216 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 368 | 0 | 0 | 216 | 202 | 216 |
| 1 | 328 | 418 | 42 | 172 | 162 | 172 |
| 2 | 300 | 240 | 15 | 212 | 166 | 212 |
| 3a | 296 | 230 | 21 | 210 | 173 | 210 |
| 3b | 313 | 310 | 8 | 211 | 161 | 211 |
| 4 | 432 | 0 | 0 | 216 | 206 | 216 |

[LEDGER_EFFECTS.csv](LEDGER_EFFECTS.csv) separates the intended starting key from the proposed key for every cell.

## Layer C: retrieval from an empty ledger (test, pooled over seeds)

| Arm | 1 hop | 2 hops | 3 hops | 4 hops | Clean | Stress | Edit + stress | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 47 | 42 | 35 | 33 | 48 | 48 | 61 | 157/216 |
| 1 | 23 | 17 | 9 | 11 | 37 | 9 | 14 | 60/216 |
| 2 | 25 | 21 | 8 | 9 | 29 | 10 | 24 | 63/216 |
| 3a | 25 | 20 | 8 | 8 | 27 | 10 | 24 | 61/216 |
| 3b | 23 | 18 | 8 | 12 | 30 | 10 | 21 | 61/216 |
| 4 | 54 | 54 | 54 | 54 | 72 | 72 | 72 | 216/216 |

All 540 required operands and all 216 queries were exact for every arm. Of the 155 first misses for arm 3a, 99 were denied at the source by abstention, 47 were broken by a later false write and 9 by a later deletion. All 59 probe misses began with abstention. See [QUERIES.csv](QUERIES.csv), [REQUIRED_LINKS.csv](REQUIRED_LINKS.csv) and [RETRIEVAL_BY_HOP.csv](RETRIEVAL_BY_HOP.csv).

## Minimal observed failures with exact operands

Shortest by tokenizer length within the indicated seed and failure type. Full list in [COUNTEREXAMPLES.csv](COUNTEREXAMPLES.csv).

| Seed | Clause | Prior | Arm 3a action and effect |
| --- | --- | --- | --- |
| 24017 | Jamisin's friend is not Focekoh. | Absent | WRITE inserted a false fact |
| 24043 | As things stand Bikukog serves as Johavar's mentor. | Absent | ABSTAIN missed the fact |
| 24043 | Amend the record so Bikukog is Johavar's mentor. | Virizih | ABSTAIN kept the old value |
| 24017 | Ledovak has dismissed Filipuk as the partner. | Filipuk | WRITE retained the revoked edge |
| 24043 | Bafebeh has never appointed Retefec as the new friend. | Pijewed | RETRACT deleted Pijewed |

## Hardware (RTX 3080 Laptop GPU, board-only NVML energy)

| Arm | Hits / 36 timed | ms/clause | Tokens/s | Peak MiB | Mean board W | J/correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26 | 3.004 | 6,156.7 | 3,266.39 | 79.66 | 171.22 |
| 1 | 9 | 3.022 | 6,121.0 | 3,266.39 | 79.42 | 496.05 |
| 2 | 9 | 3.015 | 6,135.6 | 3,266.39 | 79.61 | 496.02 |
| 3a | 9 | 3.025 | 6,115.1 | 3,266.39 | 79.61 | 497.68 |
| 3b | 8 | 3.031 | 6,103.1 | 3,266.39 | 78.74 | 554.85 |
| 4 | 36 | 2.983 | 6,200.1 | 3,266.39 | 79.67 | 122.81 |

Arm 3a reached 6,115 tokens/s at 3,266.39 MiB peak with 79.61 W mean board power and 497.68 J per timed correct answer. Energy is board-only: whole-system energy was unavailable on this host and is not claimed. The full NVML trace integrated over 96,749 samples gave 73.87 W mean and 10.624 Wh over 517.78 seconds including loading, training and evaluation.

Teardown recorded 0 allocated and 0 reserved bytes, 2 MiB after exit and 0 saved weights. See [HARDWARE.csv](HARDWARE.csv), [NVML.json.gz](NVML.json.gz) and [GPU_TEARDOWN.json](GPU_TEARDOWN.json).

## Verification

The verifier is CPU-only, uses only the Python standard library, loads no weights, never initializes CUDA and makes no network calls. Any Python 3.10 or later works; the commands below use the interpreter of the original run.

```sh
cd studies/kernels103-scope-polarity-short-gate
py="$HOME/.venvs/aletheia-gpu/bin/python3"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "$py" -I -B verify_study.py
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "$py" -I -B mutate_study.py
sha256sum -c SHA256SUMS.txt
```

`verify_study.py` checks the manifest hashes, recomputes every published table from the shipped tapes and CSVs, replays all 2,592 paired negation rows through [ledger.py](ledger.py) with labels re-derived from the tape logits and the locked cuts, and re-integrates all 216 NVML power meters from the raw trace. `mutate_study.py` applies 41 semantic negative controls and requires a 100% kill rate.

Both scripts must produce byte-identical output under `-I -B`, `-I -O -B` and `-I -B -W error` with zero stderr.

## Files

| File | Contents |
| --- | --- |
| `README.md`, `REPORT.md` | This overview and the full technical report |
| `ACTION_LABELS.csv` | Raw decision counts by cell, class and gold action |
| `LEDGER_EFFECTS.csv` | Ledger transition effects by cell |
| `RETRIEVAL_BY_HOP.csv` | Retrieval accuracy and timing by hop count |
| `PAIRED_NEGATION.csv` | Affirmative versus negated clause pairs |
| `PARETO.csv` | All 18,551 nondominated threshold points |
| `TEMPLATES.csv` | Per-frame decision counts |
| `CONSTRAINT_LIMITS.csv` | Feasibility bounds per seed and arm |
| `COUNTEREXAMPLES.csv` | Minimal observed failures |
| `OPERATING_POINTS.csv` | Locked cuts and argmax comparison counts |
| `QUERIES.csv` | Every retrieval query, answer and ledger hash |
| `REQUIRED_LINKS.csv` | Every required source clause per arm |
| `HARDWARE.csv` | Per-arm timing and board energy |
| `validation_*.json.gz`, `test_*.json.gz` | Score tapes: proposals and logits per clause |
| `NVML.json.gz` | Raw board power trace and 216 timed meters |
| `STAGE1_VERDICT.json` | Per-seed gate decisions and the verdict |
| `GPU_TEARDOWN.json` | Resource teardown record |
| `STUDY_SUMMARY.json` | Sanitized summary of verdict, hardware and teardown |
| `ledger.py` | Standalone 32-slot ledger transition engine |
| `models_reference.py` | Both head architectures side by side |
| `verify_study.py` | Independent CPU verifier |
| `mutate_study.py` | Mutation suite with 41 negative controls |
| `SHA256SUMS.txt` | Hashes of every file above except itself |

## Scope and limits

The frames are synthetic and clause-local. The seven clause types omit cross-clause coreference, and the three seeds share templates, so the results establish a failure of these decision procedures on these held-out forms. They leave broader linguistic competence and the long-context question open. Energy numbers cover the GPU board only.

A follow-up locked short-gate run tests a zero-shock multi-layer residual local-attention adapter anchored on the full-width probe representation, with validation-only max-margin calibration, key and object guarded retraction, and a second disjoint fresh-syntax holdout battery, keeping the same 16K stop gate before any OOD-58 or 512K run. See [REPORT.md](REPORT.md) for the full analysis.
