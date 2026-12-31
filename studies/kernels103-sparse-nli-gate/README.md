# Sparse clause-local entailment gate triple-holdout study for issue #103

This study asks whether four clause-local yes/no questions, asked only when a pointer proposes a write, can improve graph memory over the frozen probe. It ships the full evidence bundle plus an independent CPU verifier.

The verdict is SHORT_GATE_INFEASIBLE at the 16K token stop gate. The strongest candidate passed all six gates in 4 of 9 seed-by-test cells, so no long-context run took place.

The frozen base model is Qwen2.5-1.5B-Instruct (open weights). Six arms are compared: the original probe (0a), the four gate scores used directly (Z0), a fitted linear map over the scores plus pointer and ledger flags (Z1), the same with an object guard (Z1_ObjGuard), a fusion of the map with the frozen probe logits (Z2), and an annotated ceiling (4).

## Headline results

Each battery has 3,024 matched decisions and 216 retrieval questions across three seeds (24017, 24043, 24089). T1 and T2 repeat previously studied syntax. T3 is a fresh holdout with disjoint frames, names and filler prose.

| Arm | T1 answers /216 | T2 answers /216 | T3 answers /216 | All /648 | Cells passing all G1-G6 /9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0a Probe | 157 | 121 | 188 | 466 | control |
| Z0 Direct scores | 124 | 152 | 175 | 451 | 0 |
| Z1 Fitted map | 68 | 122 | 96 | 286 | 0 |
| Z1_ObjGuard | 68 | 122 | 96 | 286 | 0 |
| Z2 Fusion | 159 | 186 | 195 | 540 | 4 |
| 4 Annotated ceiling | 216 | 209 | 214 | 639 | control |

Z2 gains +74 answers over the probe with 0 false deletions in all nine cells and 0 gate calls on 321,504 filler clauses. It still fails: all three T1 cells miss current-fact recall, one T2 cell exceeds the false-addition limit by one, and one T3 cell ties the baseline.

## Layer A: raw labels (pooled over seeds)

| Set | Arm | WRITE | RETRACT | REJECT | ABSTAIN | Correct /3,024 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 0a | 806 | 422 | 432 | 1,364 | 2,950 |
| T1 | Z2 | 800 | 423 | 432 | 1,369 | 2,946 |
| T1 | 4 | 864 | 432 | 432 | 1,296 | 3,024 |
| T2 | 0a | 800 | 428 | 360 | 1,436 | 2,834 |
| T2 | Z2 | 871 | 432 | 393 | 1,328 | 2,968 |
| T2 | 4 | 864 | 432 | 432 | 1,296 | 3,024 |
| T3 | 0a | 810 | 434 | 360 | 1,420 | 2,880 |
| T3 | Z2 | 825 | 432 | 360 | 1,407 | 2,911 |
| T3 | 4 | 864 | 432 | 432 | 1,296 | 3,024 |

See [CONFUSION.csv](CONFUSION.csv) for all seven classes and [ACTION_LABELS.csv.gz](ACTION_LABELS.csv.gz) for every row.

## Layer B: ledger effects (pooled over seeds)

| Set | Arm | Current /432 | False adds /1,728 | False deletes /1,296 | Updates /216 | Revokes /216 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 0a | 368 | 0 | 0 | 216 | 202 |
| T1 | Z2 | 363 | 0 | 0 | 216 | 203 |
| T1 | 4 | 432 | 0 | 0 | 216 | 206 |
| T2 | 0a | 328 | 46 | 0 | 206 | 214 |
| T2 | Z2 | 413 | 24 | 0 | 212 | 216 |
| T2 | 4 | 428 | 0 | 0 | 213 | 216 |
| T3 | 0a | 412 | 10 | 1 | 191 | 216 |
| T3 | Z2 | 413 | 1 | 0 | 204 | 216 |
| T3 | 4 | 432 | 0 | 0 | 212 | 216 |

The object guard cut Z1 false deletions from 62 to 28 across the three tests while answering the same 286 questions. See [LEDGER_EFFECTS.csv.gz](LEDGER_EFFECTS.csv.gz), [GUARD_TRUTH_TABLE.csv](GUARD_TRUTH_TABLE.csv) and [GUARD_IMPACT.csv](GUARD_IMPACT.csv).

## Layer C: retrieval from an empty ledger (pooled over seeds)

| Set | Arm | All /216 | 1 hop /54 | 2 hops /54 | 3 hops /54 | 4 hops /54 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 0a | 157 | 47 | 42 | 35 | 33 |
| T1 | Z2 | 159 | 46 | 42 | 37 | 34 |
| T1 | 4 | 216 | 54 | 54 | 54 | 54 |
| T2 | 0a | 121 | 47 | 31 | 24 | 19 |
| T2 | Z2 | 186 | 53 | 49 | 45 | 39 |
| T2 | 4 | 209 | 53 | 53 | 52 | 51 |
| T3 | 0a | 188 | 51 | 48 | 44 | 45 |
| T3 | Z2 | 195 | 52 | 46 | 49 | 48 |
| T3 | 4 | 214 | 54 | 52 | 54 | 54 |

Each of the 57 missed Z2 questions on T1 had an abstention at its first broken link. See [ATTRIBUTION.csv](ATTRIBUTION.csv) and [BY_SEED.csv](BY_SEED.csv).

## Per-seed gates

Each seed must reach 130/144 current commits, at most 11/576 false additions, at most 8/432 false deletions and 7/144 raw current retractions, and at least 62/72 live corrections and 62/72 live revocations. G5 requires more answers than the probe, at least 80% of the annotated ceiling and a hit at each of two, three and four hops. G6 requires the causal and sparsity controls.

Z2 passes all six gates in 4 of 9 cells (2 of 3 on T2, 2 of 3 on T3, 0 of 3 on T1). See [GATE_GAPS.csv](GATE_GAPS.csv) and [SUMMARY_VERDICT.json](SUMMARY_VERDICT.json).

## Sparsity and cost

The 648 retrieval streams contain 334,680 closed clauses. One sparse arm triggers 12,514 clause checks (3.739%), or 50,056 questions. All 321,504 filler clauses bypass the gate with 0 calls. At 16K the fusion path sustains 5,153 input tokens/s versus 7,445 for the probe, at a flat 3,189.5 MiB allocated peak. See [CALL_AUDIT.csv](CALL_AUDIT.csv) for the per-phase request totals.

## Hardware (board-only energy)

NVML sampled the board every 5 ms. The monitored window covered 389,808 samples over 33.92 minutes at 79.02 W mean for 44.678 Wh. Energy numbers are board-only; whole-system energy was unavailable on the host and is not claimed. The worker exited with 0 bytes allocated, 0 bytes reserved and WEIGHTS=0.

See [HARDWARE.csv](HARDWARE.csv), [MEASUREMENTS.csv](MEASUREMENTS.csv), [BOARD_TOTAL.json](BOARD_TOTAL.json) and [GPU_TEARDOWN.json](GPU_TEARDOWN.json).

## Verification

The verifier is CPU-only, uses only the Python standard library, loads no weights, never initializes the GPU and makes no network calls. Any Python 3.10 or later works.

```sh
cd studies/kernels103-sparse-nli-gate
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS.txt
```

`verify_study.py` recomputes every published table from the shipped CSVs: raw label counts from ACTION_LABELS.csv.gz into CONFUSION.csv, ledger effects from LEDGER_EFFECTS.csv.gz into CONFUSION.csv and BY_SEED.csv, all G1 through G6 per-seed gate flags across the nine cells, paired comparison identities, guard rules and impact deltas, gate gap minima, controls and causality

checks, per-phase request totals from CALL_AUDIT.csv, and hardware totals from MEASUREMENTS.csv into HARDWARE.csv.

`mutate_study.py` applies 55 semantic negative controls and requires a 100% kill rate.

Both scripts produce byte-identical output under `-I -B`, `-I -O -B` and `-I -B -W error` with zero stderr. WEIGHTS=0.

## Files

| File | Contents |
| --- | --- |
| `README.md`, `REPORT.md` | This overview and the full technical report |
| `prompts.py` | The four frozen clause-local questions |
| `ACTION_LABELS.csv.gz` | Every raw decision with logits, cuts and labels |
| `LEDGER_EFFECTS.csv.gz` | Every ledger transition effect |
| `CONFUSION.csv` | Layer A raw label counts by class and gold action |
| `BY_SEED.csv` | Per-seed ledger totals and G1 through G6 flags |
| `PAIRED.csv` | Paired arm comparisons per metric |
| `ATTRIBUTION.csv` | First-miss cause per arm and split |
| `GUARD_TRUTH_TABLE.csv` | 72-case guard execution truth table |
| `GUARD_IMPACT.csv` | Per-seed guard impact deltas |
| `GATE_GAPS.csv` | Minimum count changes to reach each gate bound |
| `CONTROLS.csv` | G6 causality and sparsity control counts |
| `CAUSALITY.json` | Six causality checks per split-seed cell |
| `CALL_AUDIT.csv` | Every gate request batch with tokens and timings |
| `COUNTEREXAMPLES.csv` | Shortest observed failures with exact operands |
| `OPERATING_POINTS.csv` | Validation cuts and feasibility counts |
| `HARDWARE.csv` | Per-arm timing and board energy |
| `MEASUREMENTS.csv` | Every timed interval |
| `BOARD_TOTAL.json` | Whole-run board energy summary |
| `GPU_TEARDOWN.json` | Resource teardown record (WEIGHTS=0) |
| `SUMMARY_VERDICT.json` | Headline verdict derived from the tables |
| `MUTATIONS.json` | Mutation testing receipt |
| `verify_study.py` | Independent CPU verifier |
| `mutate_study.py` | Mutation suite with 55 negative controls |
| `SHA256SUMS.txt` | Hashes of every file above except itself |

## Scope and limits

Law-4 scope: controlled negative result on synthetic unseen wording. The contribution is the paired test of a sparse clause-local entailment gate under a locked triple holdout. These data establish neither architectural priority nor behavior beyond 16K.

The fusion arm bundles prompt evidence, pointer confidence, probe logits and ledger flags, so it cannot isolate the causal effect of any one feature. Energy numbers cover the GPU board only.

Related studies: PR #105 (Stage-1 graph-reader benchmark), PR #106 (scope-polarity short gate), PR #107 (streaming discourse register theory), PR #108 (residual-adapter dual-holdout short gate).
