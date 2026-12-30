# Residual adapter dual-holdout short gate for issue #103

This study asks whether a zero-initialized residual attention branch on top of a frozen encoder can recover facts that a bottleneck head misses, under a locked dual-holdout short gate. It ships the full evidence bundle plus an independent CPU verifier.

The verdict is SHORT_GATE_INFEASIBLE at the 16K token stop gate. No learned arm cleared all six gates for all three seeds on both batteries, so no long-context run took place.

The frozen base encoder is Qwen2.5-1.5B-Instruct (open weights). Seven arms are compared: the original linear probe (0a), the same probe with an interior cut (0b), a bottleneck transformer reference (3a_ref), two residual adapter variants (3R_NoLedger, 3R_Full), the same with an object guard (3R_Full_ObjGuard), and an annotated ceiling (4).

## Headline results

Each battery has 3,024 matched decisions and 216 retrieval questions across three seeds (24017, 24043, 24089). T1 repeats previously observed syntax. T2 is a fresh holdout with disjoint frames, names and filler prose.

| Arm | T1 labels / 3,024 | T2 labels / 3,024 | T1 answers / 216 | T2 answers / 216 | T1 seeds passing / 3 | T2 seeds passing / 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0a Probe original cut | 2,950 | 2,834 | 157 | 121 | 0 | 0 |
| 0b Probe interior cut | 2,934 | 2,824 | 147 | 112 | 0 | 0 |
| 3a_ref Bottleneck | 2,469 | 2,391 | 59 | 54 | 0 | 0 |
| 3R_NoLedger | 2,914 | 2,848 | 146 | 116 | 0 | 0 |
| 3R_Full | 2,920 | 2,848 | 146 | 115 | 0 | 0 |
| 3R_Full_ObjGuard | 2,920 | 2,848 | 146 | 115 | 0 | 0 |
| 4 Annotated ceiling | 3,024 | 3,024 | 216 | 209 | 3 | 3 |

The residual adapter repairs the bottleneck: paired against 3a_ref, 3R_Full gains a net +87 answers on T1 and +61 on T2. The full residual head rejected all 72 possessive negations on both batteries, where the bottleneck wrote all 72 as facts.

But every learned arm still missed gate G5 on every seed of both batteries. The remaining wall is template-nullspace abstention: the residual head abstains on true current-fact clauses whose framing was not seen during training, losing 70 T1 answers and 85 T2 answers to first-link abstention.

## Layer A: raw labels (pooled over seeds)

| Set | Arm | WRITE | RETRACT | REJECT | ABSTAIN | Correct / 3,024 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 0a | 806 | 422 | 432 | 1,364 | 2,950 |
| T1 | 3a_ref | 988 | 385 | 255 | 1,396 | 2,469 |
| T1 | 3R_Full | 777 | 420 | 432 | 1,395 | 2,920 |
| T1 | 4 | 864 | 432 | 432 | 1,296 | 3,024 |
| T2 | 0a | 800 | 428 | 360 | 1,436 | 2,834 |
| T2 | 3a_ref | 843 | 428 | 184 | 1,569 | 2,391 |
| T2 | 3R_Full | 778 | 428 | 382 | 1,436 | 2,848 |
| T2 | 4 | 864 | 432 | 432 | 1,296 | 3,024 |

On T2 the original probe wrote 46 negations as facts; the bottleneck wrote 72. Both residual arms wrote 32, all on fresh contrastive syntax. See [CONFUSION.csv](CONFUSION.csv) for all seven classes and [ACTION_LABELS.csv.gz](ACTION_LABELS.csv.gz) for every row.

## Layer B: ledger effects (pooled over seeds)

| Set | Arm | Current / 432 | False writes / 1,728 | False deletes / 1,296 | Updates / 216 | Revokes / 216 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 0a | 368 | 0 | 0 | 216 | 202 |
| T1 | 3a_ref | 296 | 246 | 19 | 213 | 173 |
| T1 | 3R_Full | 354 | 0 | 0 | 209 | 202 |
| T1 | 4 | 432 | 0 | 0 | 216 | 206 |
| T2 | 0a | 328 | 46 | 0 | 206 | 214 |
| T2 | 3a_ref | 241 | 200 | 4 | 189 | 211 |
| T2 | 3R_Full | 330 | 32 | 0 | 201 | 214 |
| T2 | 4 | 428 | 0 | 0 | 213 | 216 |

The object guard changed zero observed errors: no conflicting live object received a retraction in either matched probes or retrieval. See [LEDGER_EFFECTS.csv.gz](LEDGER_EFFECTS.csv.gz), [GUARD_TRUTH_TABLE.csv](GUARD_TRUTH_TABLE.csv) and [GUARD_IMPACT.csv](GUARD_IMPACT.csv).

## Layer C: retrieval from an empty ledger (pooled over seeds)

| Set | Arm | All / 216 | 1 hop / 54 | 2 hops / 54 | 3 hops / 54 | 4 hops / 54 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 0a | 157 | 47 | 42 | 35 | 33 |
| T1 | 3a_ref | 59 | 23 | 20 | 8 | 8 |
| T1 | 3R_Full | 146 | 45 | 41 | 30 | 30 |
| T1 | 4 | 216 | 54 | 54 | 54 | 54 |
| T2 | 0a | 121 | 47 | 31 | 24 | 19 |
| T2 | 3a_ref | 54 | 26 | 18 | 5 | 5 |
| T2 | 3R_Full | 115 | 43 | 28 | 25 | 19 |
| T2 | 4 | 209 | 53 | 53 | 52 | 51 |

Full lost 70 T1 answers to abstention at the first broken link. Its 101 T2 misses comprised 85 abstentions, ten later overwrites, five operand errors and one query error. See [ATTRIBUTION.csv](ATTRIBUTION.csv) and [BY_SEED.csv](BY_SEED.csv).

## Per-seed gates

Each seed must reach 130/144 current commits, at most 11/576 false additions, at most 8/432 false deletions and 7/144 raw current retractions, and at least 62/72 live corrections and 62/72 live revocations.

G5 requires more answers than the original probe, at least 80% of the annotated ceiling and a hit at each of two, three and four hops. Every learned arm missed G5 on every seed of both batteries. See [BY_SEED.csv](BY_SEED.csv) and [STAGE1_VERDICT.json](STAGE1_VERDICT.json).

## Hardware (board-only energy)

| Arm | Timed hits / 54 | Tokens/s | Peak MiB | Mean W | J/correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0a | 39 | 6,144 | 3,264.39 | 79.60 | 171.45 |
| 3a_ref | 15 | 6,105 | 3,264.40 | 78.97 | 445.08 |
| 3R_Full | 34 | 6,030 | 3,264.40 | 79.43 | 199.95 |
| 4 | 53 | 6,167 | 3,264.39 | 78.87 | 124.53 |

Energy numbers are board-only; whole-system energy was unavailable on the host and is not claimed. The monitored window lasted 776.46 s at 77.46 W mean for 16.707 Wh. See [HARDWARE.csv](HARDWARE.csv), [MEASUREMENTS.csv](MEASUREMENTS.csv) and [BOARD_TOTAL.json](BOARD_TOTAL.json).

## Verification

The verifier is CPU-only, uses only the Python standard library, loads no weights, never initializes the GPU and makes no network calls. Any Python 3.10 or later works.

```sh
cd studies/kernels103-residual-adapter-dual-holdout
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS.txt
```

`verify_study.py` recomputes every published table from the shipped CSVs: raw label counts from ACTION_LABELS.csv.gz into CONFUSION.csv, ledger effects from LEDGER_EFFECTS.csv.gz into CONFUSION.csv and BY_SEED.csv, all G1 through G6 per-seed gate flags, paired comparison identities, guard truth table consistency, controls and causality checks, and hardware totals from MEASUREMENTS.csv into HARDWARE.csv.

`mutate_study.py` applies 41 semantic negative controls and requires a 100% kill rate.

Both scripts produce byte-identical output under `-I -B`, `-I -O -B` and `-I -B -W error` with zero stderr. WEIGHTS=0.

## Files

| File | Contents |
| --- | --- |
| `README.md`, `REPORT.md` | This overview and the full technical report |
| `ACTION_LABELS.csv.gz` | Every raw decision with logits, cuts and labels |
| `LEDGER_EFFECTS.csv.gz` | Every ledger transition effect |
| `CONFUSION.csv` | Layer A raw label counts by class and gold action |
| `BY_SEED.csv` | Per-seed ledger totals and G1 through G6 flags |
| `PAIRED.csv` | Paired arm comparisons per metric |
| `ATTRIBUTION.csv` | First-miss cause per arm and split |
| `GUARD_TRUTH_TABLE.csv` | 84-case guard execution truth table |
| `GUARD_IMPACT.csv` | Per-seed guard impact (all zero deltas) |
| `CONTROLS.csv` | G6 causality control counts |
| `CAUSALITY.json` | Five causality checks per split-seed cell |
| `COUNTEREXAMPLES.csv` | Shortest observed failures with exact operands |
| `OPERATING_POINTS.csv` | Validation cuts and feasibility counts |
| `HARDWARE.csv` | Per-arm timing and board energy |
| `MEASUREMENTS.csv` | Every timed interval |
| `BOARD_TOTAL.json` | Whole-run board energy summary |
| `GPU_TEARDOWN.json` | Resource teardown record (WEIGHTS=0) |
| `STAGE1_VERDICT.json` | Per-seed gate decisions and verdict |
| `MUTATIONS.json` | Mutation testing receipt |
| `verify_study.py` | Independent CPU verifier |
| `mutate_study.py` | Mutation suite with 41 negative controls |
| `SHA256SUMS.txt` | Hashes of every file above except itself |

## Scope and limits

Law-4 scope: controlled negative result on synthetic unseen wording. The contribution is the paired test of calibration, a zero-initialized residual branch, and ledger conditioning under a locked dual holdout. These data establish neither architectural priority nor behavior beyond 16K.

The three proposed defects were hypotheses. The bundled residual change does not isolate individual layers, whitening, capacity or dropout as causes. Energy numbers cover the GPU board only.

Related studies: PR #105 (Stage-1 graph-reader benchmark), PR #106 (scope-polarity short gate), PR #107 (streaming discourse register theory).
