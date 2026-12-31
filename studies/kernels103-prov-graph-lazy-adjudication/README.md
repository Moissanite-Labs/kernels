# Append-only provenance graph and lazy query-time adjudication study for issue #103

This study asks whether keeping every proposed fact in an append-only graph, and choosing among candidates only at query time, improves long-context retrieval over an eager pointer that commits or discards each fact as it arrives. It ships the full evidence bundle plus an independent CPU verifier.

The verdict is DO_NOT_PROMOTE. One-pass graph adjudication (P2) scored 500/648 on the short tests and 62/72 at 512K, clearing the retrieval and memory gates. Stepwise adjudication (P1) reached 70/72 at 512K. The deciding failure was discourse scope: adding one preceding sentence cost 3 answers (32 to 29 out of 72) and produced a 43.06% isolated false-acceptance rate on nonbinding entries.

The frozen base model is Qwen2.5-1.5B-Instruct (open weights). Seven arms are compared: stepwise graph traversal (P1), one-pass graph expansion (P2), BM25 lexical retrieval, a 4K sliding window, a scrambled-entity null, the archived eager probe (0a), and an annotated ceiling (4).

## Headline results

Each short battery has 216 questions across three seeds (24017, 24043, 24089). The clean OOD branch has 72 questions at each of five lengths from 16K to 512K tokens.

| Arm | T1 /216 | T2 /216 | T3 /216 | All /648 | 512K /72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1 stepwise | 134 | 117 | 147 | 398 | 70 |
| P2 one-pass | 164 | 158 | 178 | 500 | 62 |
| BM25 top 16 | 55 | 62 | 45 | 162 | 5 |
| Sliding4K | 69 | 70 | 60 | 199 | 0 |
| 0a eager probe | 157 | 121 | 188 | 466 | 0 |
| Scrambled null | 0 | 0 | 1 | 1 | 0 |
| 4 annotated | 216 | 209 | 214 | 639 | 70 |

P2 gained 34 answers over the eager probe on the short tests. At 512K, P1 answered 70 of 72 and P2 answered 62 of 72, against 5 for BM25 and 0 for the eager probe and Sliding4K. Serving memory stayed flat at 3,189.11 MiB allocated across all five lengths with zero OOMs. The graph itself occupied 13,962 bytes at 512K.

## Gate results

| Gate | Result | Decisive measurement |
| --- | --- | --- |
| K1: same arm across tests | Pass, P2 only | 500 > 466 eager and 162 BM25. 62 >= 54 at 512K. +75 points on 3+4 hops vs BM25. |
| K2: serving memory | Pass | 3,189.11 MiB at every length, 0.00% growth, zero OOMs. |
| K3: preceding sentence | Fail | -4.17 points vs +25 required. 43.06% isolated false acceptance vs 5% maximum. |
| K4: controls and integrity | Pass | Zero prefix drift. Highest per-group null rate 1/72. |

## Paired discourse test

Every 16K document pairs two versions of the same path. The last key has two competing assignment sentences in the same order. One preceding sentence marks an entry as binding; the other marks it as fiction, a discarded draft or an unverified quote. Swapping the frames swaps the correct answer.

| Which entry came last | n | Clause only | With predecessor | Chose draft |
| --- | ---: | ---: | ---: | ---: |
| Official | 36 | 20 | 26 | 0 |
| Nonbinding | 36 | 12 | 3 | 23 |
| Both orders | 72 | 32 | 29 | 23 |

Saving the predecessor cost 3 answers. A separately metered diagnostic supplied the true last-hop parent and found a 31/72 (43.06%) false-acceptance rate, rising to 31/36 when the nonbinding statement came last.

## Hardware (board-only energy)

NVML sampled the board every 5 ms. The monitored window covered 199,788 samples over 17.7 minutes at 77.96 W mean for 23.03 Wh. Energy numbers are board-only; whole-system energy was unavailable on the host and is not claimed. The worker exited with 0 bytes allocated, 0 bytes reserved and WEIGHTS=0.

See [HARDWARE.csv](HARDWARE.csv), [BOARD_TOTAL.json](BOARD_TOTAL.json) and [GPU_TEARDOWN.json](GPU_TEARDOWN.json).

## Verification

The verifier is CPU-only, uses only the Python standard library, loads no weights, never initializes the GPU and makes no network calls. Any Python 3.10 or later works.

```sh
cd studies/kernels103-prov-graph-lazy-adjudication
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS.txt
```

`verify_study.py` recomputes every published table from the shipped CSVs: BY_SUITE.csv, BY_HOP.csv, BY_SEED.csv and BY_CONDITION.csv from the 7,416 rows of QUERIES.csv, SCALING_512K.csv from QUERIES.csv and HARDWARE.csv, all four gate decisions in STAGE1_VERDICT.json, and the internal identities of HARDWARE.csv and BOARD_TOTAL.json.

`mutate_study.py` applies 65 semantic negative controls and requires a 100% kill rate.

Both scripts produce byte-identical output under `-I -B`, `-I -O -B` and `-I -B -W error` with zero stderr. WEIGHTS=0.

## Files

| File | Contents |
| --- | --- |
| `README.md`, `REPORT.md`, `REPRODUCE.md` | This overview, the full technical report and reproduction notes |
| `QUERIES.csv` | All 7,416 scored arm rows |
| `BY_SUITE.csv`, `BY_HOP.csv`, `BY_SEED.csv`, `BY_CONDITION.csv` | Aggregated metrics by suite, depth, seed and condition |
| `SCALING_512K.csv` | Per-length scaling, memory and energy at five OOD lengths |
| `CANDIDATE_AUDIT.csv` | Whether the target was among the proposed candidates |
| `FRAME_AUDIT.csv` | Paired discourse framing decisions |
| `HARDWARE.csv` | Per-interval timing and board energy |
| `BOARD_TOTAL.json` | Whole-run board energy summary |
| `GPU_TEARDOWN.json` | Resource teardown record (WEIGHTS=0) |
| `CAUSALITY.json` | Prefix drift checks |
| `STAGE1_VERDICT.json` | Gate results and final decision |
| `PREREGISTRATION.json` | Sealed experimental design |
| `MUTATIONS.json` | Mutation testing receipt (247/247 killed) |
| `R4_PARITY.json` | Three-mode parity receipt |
| `OUTPUTS.json.gz` | Raw per-stream query traces with logits |
| `DOC_*.json.gz` | Raw pointer records for the discourse framing documents |
| `NVML.json.gz` | Raw board telemetry samples |
| `verify_study.py` | Independent CPU verifier |
| `mutate_study.py` | Mutation suite with 65 negative controls |
| `SHA256SUMS.txt` | Hashes of every file above except itself |

## Scope and limits

The contribution is a controlled test of append-only provenance storage with lazy query-time adjudication on synthetic relation streams. The graph cleared the retrieval and memory gates but failed the discourse-scope gate. These data establish neither architectural priority nor behavior on natural documents. Energy numbers cover the GPU board only. The 512K result concerns the clean branch only and supplies no score on the separate attack, update or retraction branches.

Related studies: PR #105 (Stage-1 graph-reader benchmark), PR #106 (scope-polarity short gate), PR #107 (streaming discourse register theory), PR #108 (residual-adapter dual-holdout short gate), PR #109 (sparse-NLI-gate triple-holdout study).
