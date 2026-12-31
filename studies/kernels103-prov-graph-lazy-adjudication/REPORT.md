# Append-only provenance graph and lazy query-time adjudication

**DO_NOT_PROMOTE.** One-pass graph adjudication (P2) scored 500/648 on the three short tests and 62/72 on the clean 512K test. Stepwise adjudication (P1) reached 70/72 at 512K, matching the annotated control, but scored 398/648 on the short tests. The deciding failure was discourse scope. Adding one preceding sentence reduced accuracy from 32/72 to 29/72. Even with the correct final parent supplied, the reader selected a nonbinding entry 31/72 times.

| Gate | Result | Decisive measurement |
| --- | --- | --- |
| K1: same arm across tests | Pass, P2 only | 500 > 466 eager and 162 BM25. 62 >= 54 at 512K. 27/36 vs 0/36 on three and four hops, +75 points. |
| K2: serving memory | Pass | 3,189.1123 MiB at every length, 0.00% growth, zero OOMs. |
| K3: preceding sentence | Fail | -4.17 points vs +25 required, 43.06% isolated false acceptance vs 5% maximum. |
| K4: controls and integrity | Pass | Zero observed prefix drift. Highest per-group null rate 1/72. |

The practical gain comes from retaining all available links until the question is known. On these clean long streams, the graph itself usually specifies the answer. A stronger test is whether the reader can choose the right claim when several survive. It struggled with that task even when all the evidence was available.

## Short holdouts

Counts are correct final answers. Each short battery and each condition contains 216 questions. NONE includes unreadable queries and chains stopped at a missing or rejected hop.

| Arm | T1 | T2 | T3 | Total /648 | Clean | Stress | Edit + stress | NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1: hop by hop | 134 | 117 | 147 | 398 | 212 | 107 | 79 | 165 |
| P2: one pass | 164 | 158 | 178 | 500 | 201 | 178 | 121 | 31 |
| BM25 top 16 | 55 | 62 | 45 | 162 | 48 | 42 | 72 | 3 |
| Sliding4K | 69 | 70 | 60 | 199 | 39 | 33 | 127 | 44 |
| 0a: eager probe | 157 | 121 | 188 | 466 | 156 | 148 | 162 | 171 |
| Scrambled null | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 614 |
| 4: annotated actions | 216 | 209 | 214 | 639 | 212 | 214 | 213 | 6 |

P2 gained 34 answers over the eager probe, or 5.25 percentage points. It gained 45 on clean cases and 30 on stress alone, then lost 41 on edits with stress. The advantage was concentrated in longer paths. At one, two, three and four hops P2 answered 104, 144, 124 and 128 out of 162 per depth. The corresponding eager counts were 145, 121, 103 and 97. P1 needed 1,455 forwards versus 647 for P2.

## Zero-retune clean OOD

Each cell is correct out of 72. The prior hybrid result and gold actions are replayed controls.

| Original tokens | P1 | P2 | BM25 | Sliding4K | 0a hybrid | Scrambled | Annotated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 71 | 59 | 12 | 6 | 0 | 0 | 71 |
| 65,536 | 70 | 59 | 21 | 0 | 0 | 0 | 70 |
| 131,072 | 71 | 65 | 13 | 0 | 0 | 0 | 71 |
| 262,144 | 68 | 61 | 10 | 0 | 0 | 1 | 68 |
| 524,288 | 70 | 62 | 5 | 0 | 0 | 0 | 70 |

Across these lengths P1 recovered 350/360, P2 recovered 306/360 and BM25 recovered 61/360. At 512K the two- through four-hop subset is 53/54 for P1, 45/54 for P2 and 4/54 for BM25.

## What changed

Each immutable edge stores the proposed subject, relation, object, one-based closing token offset, source clause and optionally the immediately preceding closed clause. Three host dictionaries index shared tuples by subject and relation, subject, and object. Every valid proposal survives, including proposals made on denials, quoted material and revocations. The append operation has no semantic gate.

P1 retrieves the chronological history for one key, scores all distinct proposed objects plus NONE and advances with the winning object. P2 expands the relation sequence over all candidate branches and takes the time-ordered union, with a fatal cap of 24 clauses. Its answer choices are all reachable final objects plus NONE.

The lexical control indexes every context clause, including repeated fillers. BM25 uses lowercase alphanumeric terms, positive Robertson IDF, k1 of 1.2 and b of 0.75. Top 16 are presented chronologically. Sliding4K inserts the last 4,096 original token IDs directly. The null rotates the graph's entity names in a fixed hash order, consistently renaming both endpoints and text while leaving the question unchanged.

The frozen offline BF16 Qwen2.5-1.5B-Instruct backbone processes the input with no stream KV cache or free decoding. Each letter is a single BPE token. Its conditional log probability is its tied FP32 projection minus the FP64 log-sum-exp over the full vocabulary. The graph adds zero model weights.

## How much did the graph actually retrieve?

On the five clean OOD grids the pointer parsed 71, 70, 71, 68 and 70 questions correctly. For all 350 correct parses, graph expansion produced a single candidate leaf and it was the target. There were no competing leaf names for the model to resolve on this clean branch. Following the unique path suffices here. The result cannot establish that a language model is needed to choose among competing facts.

| 512K hops | Questions | Correct parse | P1 | P2 | BM25 | Target in BM25 options |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18 | 17 | 17 | 17 | 1 | 17 |
| 2 | 18 | 18 | 18 | 18 | 4 | 16 |
| 3 | 18 | 18 | 18 | 13 | 0 | 15 |
| 4 | 18 | 17 | 17 | 14 | 0 | 11 |
| All | 72 | 70 | 70 | 62 | 5 | 59 |

The 3-4 hop advantage over BM25 was 35 answers for P1 and 27 for P2. At 512K, BM25 offered 366 object choices across the 72 questions, before NONE, versus 70 for P2.

## Paired discourse test

Every 16K document uses real archived WikiText-2 fillers and synthetic role statements. For each seed, 12 paths of two to four hops appear in two versions. In both versions the last key has the same two competing bare assignment sentences in the same order. One preceding sentence makes an appointment binding. The other marks the entry as fiction, a discarded draft or an unverified quote. Swapping those frames swaps the correct answer.

| Which entry came last | n | Clause only correct | With predecessor correct | With predecessor chose draft | Isolated last hop correct | Isolated last hop chose draft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official | 36 | 20 | 26 | 0 | 36 | 0 |
| Nonbinding | 36 | 12 | 3 | 23 | 5 | 31 |
| Both orders | 72 | 32 | 29 | 23 | 41 | 31 |

The K3 requirement was at least 18 extra answers and at most three false acceptances in 72 trials. Saving the predecessor cost three answers (-4.17 points). The end-to-end draft rate was 23/72 (31.94%). A separately metered diagnostic supplied the true last-hop parent. The isolated rate was 31/72 (43.06%). It rose to 31/36 when the nonbinding statement came last. This order effect is consistent with recency bias.

The local prompts and answers were identical within all 36 pairs. A deterministic reader limited to those local inputs can answer at most one question per pair correctly. The previous-context reader changed its final answer in only 3 of 36 pairs. BM25 scored 13/72, the scrambled null 0/72 and annotated actions 72/72.

## Measured scaling and board energy

The GPU was an NVIDIA GeForce RTX 3080 Laptop GPU. The same 3,189.1123046875 MiB allocated, 3,272 MiB reserved and 3,793.25 MiB sampled board usage peaks occurred at every OOD length over graph serving intervals. The one-time legacy pointer reconstruction reached 5,314.90 MiB, above the serving limit. K2 was defined on serving and excludes that setup phase.

| Tokens | Graph bytes, live | Ingest tok/s | Mean W | Wh | J/token | Tokens/J |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 13,574 | 7,749 | 76.58 | 0.04498 | 0.009883 | 101.19 |
| 65,536 | 13,604 | 7,959 | 79.02 | 0.18075 | 0.009929 | 100.72 |
| 131,072 | 13,653 | 7,733 | 79.37 | 0.37367 | 0.010263 | 97.43 |
| 262,144 | 13,692 | 7,976 | 79.51 | 0.72591 | 0.009969 | 100.31 |
| 524,288 | 13,962 | 8,007 | 79.68 | 1.44929 | 0.009951 | 100.49 |

| Tokens | P1 mean ms | P2 mean ms | BM25 mean ms | Sliding mean ms | P1 compression | P2 compression |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 83.88 | 35.29 | 77.92 | 525.07 | 38.6x | 81.0x |
| 65,536 | 80.21 | 35.01 | 77.71 | 515.60 | 159.8x | 330.9x |
| 131,072 | 82.73 | 35.47 | 77.25 | 521.32 | 308.5x | 647.7x |
| 262,144 | 78.41 | 33.78 | 73.27 | 499.11 | 650.6x | 1,360.2x |
| 524,288 | 80.99 | 34.81 | 72.22 | 513.48 | 1,261.2x | 2,628.4x |

Scaling limit: longer inputs here add almost entirely filler. Every uncached serving graph stored 16 edges. Storage grows with retained proposals and predecessor bytes. A dense history can grow without bound. Peak memory was flat over this tested range. The experiment establishes neither a universal memory bound nor lossless compression of arbitrary text.

There were 199,788 NVML samples in 1,063.46 s, averaging 77.96 W and totaling 23.03087 Wh. Energy covers the GPU board only. CPU, host RAM and conversion losses are excluded.

## Integrity and limits of verification

The guarded process ran for 17 minutes 50 seconds with a 3,600-second timeout, 10 GiB available-memory floor, idle-device check, offline model loading and expandable allocator segments. The closing backbone and pointer hashes matched their opening values. The teardown receipt records zero allocated and reserved bytes, zero OOMs and zero local model files.

Prefix evidence records zero drift over 1,080 reversed-suffix graph checks and 1,536 independent GPU clause comparisons under changed batch tails. The null scored 1/216 on T3 and 1/72 at 256K, with zero correct in each other group.

Mutation results show 247/247 killed, zero survivors. R4 records identical standard output per program with zero exits and empty standard error in normal, optimized and warnings-as-errors modes.

**Decision.** Preserve the provenance evidence for further study. The one-pass approach cleared the pooled retrieval thresholds and used less query time than P1. Its 41-answer deficit on edits and the paired framing failure make it unsuitable as the sole decision rule for current facts. A useful next experiment would hold evidence and candidate lists identical across readers, then reverse which of two conflicting entries is binding.
