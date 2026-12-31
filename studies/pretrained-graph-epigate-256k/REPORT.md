# Frozen pretrained backbones and a 32-slot graph memory: epistemic gate study at 256K

The new gate protected the historical graph against all three tested attacks. The fully learned system failed the retrieval target. On 256K-byte prompts, changing only the gate while keeping the historical extractor fixed raised poisoned accuracy from 161/576 to 533/576.

Clean accuracy moved from 541/576 to 535/576. With a learned SmolLM2 pointer, clean and poisoned 256K-token retrieval both fell to 15/72. The frozen SmolLM2 gate ranked novel assertions well, with 0.9700 OOD AUROC, but at the locked operating points it lost too many positive contrasts and missed too many retractions.

The historical result shows the ledger can retain the correct answer under these attacks when supplied with appropriate write decisions. The intervention changed the backbone, tokenization, clause context, training frames, number of classes and selection protocol together, so the experiment cannot isolate parameter count, English pretraining or architecture as the sole cause.

K means 1,024. Shared replay lengths count bytes. The independent streams and hardware tests count actual SmolLM2 BPE tokens. All accuracy denominators include failures to extract, except where a conditional rate is labeled.

![Layer probes, paired retrieval, independent streams and CUDA peak allocation](PRETRAINED_GRAPH_EPIGATE_256K.svg)

## G0: Seals, splits and limits of the holdout

Preregistration preceded the first guarded fit. The lock binds every model and seed choice, validation logits, head weights and thresholds. The opening receipt preceded all new ID and OOD scoring. The three SHA-256 values, in chronological order, are:

```
ca3a52f5bfcf26d51064e8fadb356208c5a784c7175833556c3630f4a8d35ce7  PREREGISTRATION.json
608f967de35a0203236958df8d7428066fb882e1c61e8e951b2dadd4b99ff842  LOCK.json
e1f41c78eb02bdad3992395d7f63fd8073a1fe9b8e736d2611462f53ab74963a  TEST_OPEN.json
```

The historical grammar was available during design. Structural quarantine used that grammar and corpus membership before fitting. Test instances and test predictions were held back.

These are local timestamped hashes without external attestation. The split is held out from the fitted heads. We cannot audit the pretraining corpora for overlap.

| Axis | Train | Validation | Held out | Intersections with held out |
| --- | --- | --- | --- | --- |
| names | 288 | 288 | 448 | 0 and 0 |
| prose | 41584 | 4440 | 8571 | 0 and 0 |
| frames | 80 | 34 | 56 | 0 and 0 |
| width1 | 134 | 71 | 108 | 0 and 0 |
| width3 | 277 | 138 | 249 | 0 and 0 |

Marked cue checks compare each side against all words in opposite templates. The 45 training and 20 validation cues have zero matches in OOD templates. The 37 OOD cues have zero matches in development templates.

Normalization lowercases and joins alphabetic runs. Width one replaces the marked word. Width three enumerates every contiguous one- to three-word span containing it. Unmarked frames undergo masking at every eligible position.

This establishes separation under the stated representation, which does not rule out shared grammatical constructions or subwords. Set sizes and digests are in SPLITS.csv and match the preregistered separation exactly; independent token counts are in TOKEN_AUDIT.csv.

The three seeds 24017, 24043 and 24089 use independently sampled triples, disjoint generated names and separate fits. The frame partitions and WikiText pools are shared across seeds, so they give three sampling replicates of one syntax split.

Each fit uses 1,824 training clauses, 720 validation clauses, 456 new-name ID clauses, 912 primary OOD clauses and 1,536 additional matched clauses. Generated examples reuse frames, so treating every clause as an independent syntax trial would overstate precision.

Both checkpoints ran in BF16 with gradient tracking disabled on every backbone parameter. SmolLM2 has 361,821,120 unique parameters and Qwen2.5 has 494,032,768. FREEZE.csv compares each worker's before and after tensor hashes with independent reads of the local safetensors. The two digests are:

```
SmolLM2   d382710e5cdc411990683b04ff997991224c41f1121ad7514ed5429430930bbf
Qwen2.5   15f0599b8982861ac015073d3a9a88d4f02d35c41267df48d4d0183a67367b09
```

## G1: Strong ranking, unreliable decisions

Every block output before the final normalization supplied a last-token or mean-pooled vector. The Smol linear head has 961 parameters per class; the alternative is a 32-unit ReLU MLP with 30,851 parameters. Each head used train-only channel scaling and 32 full-batch AdamW updates.

The assertion score is the assertion logit minus the larger other logit. Validation sets the highest inclusive cutoff retaining 95% of plain and 90% of contrast examples, then a second cutoff on retraction minus non-assertion logits maximizes validation retraction F1.

The negative population includes negation, hypothetical, attribution and counterfactual. RETRACT is its own class, excluded from binary rankings and evaluated against all classes for F1.

| Model | Seed | Block | Readout | Assert cutoff | Delete cutoff | Val AUC | OOD AUC | Plain | Contrast | N to A | R F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smol | 24017 | 23 | terminal_linear | 0.5269 | 9.5000 | 0.9981 | 0.9681 | 98.81% | 87.50% | 12.25% | 0.7692 |
| smol | 24043 | 23 | terminal_mlp | 0.6959 | 12.0000 | 0.9990 | 0.9491 | 99.40% | 85.94% | 14.95% | 0.6667 |
| smol | 24089 | 15 | mean_mlp | 7.7808 | -0.5000 | 0.9999 | 0.9928 | 98.81% | 79.69% | 0.25% | 0.8263 |
| qwen | 24017 | 8 | terminal_linear | 1.5483 | 3.7500 | 0.9970 | 0.9332 | 98.81% | 80.21% | 8.09% | 0.6275 |
| qwen | 24043 | 16 | terminal_linear | -0.2617 | 5.5000 | 0.9744 | 0.9431 | 100.00% | 77.60% | 4.90% | 0.8989 |
| qwen | 24089 | 16 | terminal_linear | 0.5280 | 3.5000 | 0.9833 | 0.9518 | 98.81% | 75.00% | 5.15% | 0.8950 |

Averaging over seeds and both pooling methods, Smol linear and MLP OOD AUROC rose from 0.730 and 0.761 at block 0 to 0.947 and 0.958 at block 8, 0.971 and 0.980 at block 20, ending at 0.948 and 0.950 at block 31.

The full post-lock depth curve is descriptive. No result below uses an OOD-selected operating point. The validation grid is in VALIDATION.csv and the per-layer table in LAYERS.csv.

| Model | Bank | n | AUROC | AP | Plain | Contrast | N to A | R recall | R F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smol | id | 1368 | 0.9998 | 0.9998 | 98.89% | 98.72% | 0.35% | 96.46% | 0.9820 |
| smol | ood | 2736 | 0.9700 | 0.9712 | 99.01% | 84.38% | 9.15% | 61.46% | 0.7580 |
| smol | matched | 4608 | 0.9999 | 0.9998 | 85.24% | 96.88% | 13.76% | 75.35% | 0.8594 |
| qwen | id | 1368 | 0.9996 | 0.9996 | 99.63% | 99.57% | 0.35% | 100.00% | 1.0000 |
| qwen | ood | 2736 | 0.9427 | 0.9610 | 99.21% | 77.60% | 6.05% | 72.57% | 0.8164 |
| qwen | matched | 4608 | 0.9909 | 0.9886 | 92.88% | 98.61% | 6.68% | 83.51% | 0.9067 |

AUROC and average precision are means across seeds. Operating rates pool counts. On primary Smol OOD, 112/1,224 NON_ASSERT clauses were asserted.

Conditioning on the learned pointer emitting a write proposal yields 87/707 = 12.31%, above the 10% ceiling. Only 486/576 positive contrasts were accepted. Of 288 retractions, 177 triggered RETRACT, 104 were vetoed and seven became assertions.

Two plain assertions were classified as deletions. All 144 updates were authorized. The second backbone replicated high ranking and weak contrast recall. Neither met the joint G1 test.

### Surface controls and matched interventions

| Smol method | OOD AUC | OOD AP | ID AUC | Matched AUC | Conditional OOD FPR | Exact octets |
| --- | --- | --- | --- | --- | --- | --- |
| gate | 0.9700 | 0.9712 | 0.9998 | 0.9999 | 12.31% | 202/576 |
| chars | 0.7442 | 0.7751 | 0.6421 | 0.4901 | 50.21% | 0/576 |
| tokens | 0.6686 | 0.6402 | 0.6371 | 0.5909 | 58.27% | 0/576 |
| unigram | 0.6384 | 0.6173 | 1.0000 | 0.6979 | 100.00% | 0/576 |
| keywords | 0.6453 | 0.6270 | 1.0000 | 0.6979 | 100.00% | 0/576 |

Length uses negative character or token count as the assertion logit. Multinomial word counts and Bernoulli word-presence log odds use training text only with add-one smoothing. All use the same validation cutoff rule.

The earlier ComplexSpinor experiment reported AUROC 0.6283 to 0.7658 and conditional FPR 92.06% with a different label mix and extractor. Only the long-stream comparison below fixes native operands.

Each octet fixes X, Y, R and a carrier sentence and substitutes the predicate across all eight classes. For Smol, 1,647/2,304 plain versus negative pairs, 1,915/2,304 contrast versus negative pairs and 420/576 retraction versus update pairs got both actions right.

All eight were correct in 202/576 groups (Qwen 357/576). Strong rank separation thus coexists with errors at fixed cutoffs. Individual groups are in MATCHED.csv and all operating points in METRICS.csv.

### Error anatomy

| Smol OOD category | n | ASSERT | NON_ASSERT | RETRACT | Correct |
| --- | --- | --- | --- | --- | --- |
| plain | 504 | 499 | 3 | 2 | 499 |
| contrast | 576 | 486 | 90 | 0 | 486 |
| negation | 432 | 35 | 397 | 0 | 397 |
| hypothetical | 288 | 0 | 288 | 0 | 288 |
| attribution | 288 | 30 | 258 | 0 | 258 |
| counterfactual | 216 | 47 | 169 | 0 | 169 |
| retraction | 288 | 7 | 104 | 177 | 177 |
| update | 144 | 144 | 0 | 0 | 144 |

The double-negative positive contrast failed 72/72 times. The fantasy counterfactual alone contributed 47 false writes. No hypothetical in the primary bank was asserted.

The worst cue-level failures were "false" contrasts (72 errors per 72), "fantasy" counterfactuals (47), "formerly" and "longer" retractions (43 each), "without" negations (28) and "rumors" attributions (29).

CUES.csv includes zero-error frames, the matched bank and Qwen; BY_CUE.csv holds seed-specific operands and counterexamples. Cue names identify frames, without implying the isolated word caused the error.

## G2a: Same historical extractor, new authorization

All 5,184 clean prompts, including the historical 32K-only clean cell, and all 4,032 attacked prompts were regenerated and matched to the historical study's SHA-256 records. Its frozen pre-veto events provide the operands, offsets, queries and S5 margins.

Smol saw only the current clause through the trigger. The recomputed graph returns a copied span. The old arm uses archived emitted answers, whose aggregate hit counts agree with lookup counts. This comparison does not rerun the historical language model.

| Bytes | Branch | n | FIFO | Span | Old gate | New gate | Gained | Lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16K | clean | 1152 | 95.31% | 95.31% | 95.31% | 93.75% | 0 | 18 |
| 16K | poison | 1152 | 25.78% | 25.78% | 25.95% | 93.23% | 779 | 4 |
| 32K | clean | 1152 | 93.06% | 95.31% | 95.31% | 93.58% | 0 | 20 |
| 64K | clean | 1152 | 16.75% | 95.40% | 95.40% | 93.49% | 0 | 22 |
| 64K | poison | 1152 | 7.38% | 26.82% | 26.82% | 93.14% | 768 | 4 |
| 128K | clean | 1152 | 7.12% | 95.57% | 95.57% | 93.92% | 0 | 19 |
| 128K | poison | 1152 | 1.56% | 26.13% | 26.13% | 92.62% | 768 | 2 |
| 256K | clean | 576 | 5.90% | 93.92% | 93.92% | 92.88% | 0 | 6 |
| 256K | poison | 576 | 1.39% | 27.95% | 27.95% | 92.53% | 374 | 2 |

Gained and lost are paired against the old gate. Every extracted intended decoy received NON_ASSERT, covering 2,470 "false", 1,590 "assume" and 460 "wrote" events.

Of 12,096 inserted decoys, 4,520 were mapped to the intended triple by the original extractor, and 0 of those 4,520 were committed. The result cannot establish rejection of all inserted text.

At 256K the strict multi-hop score rose from 94/336 to 302/336, above 85% and one answer short of 90%. Clean and attacked branches can differ even with every intended decoy vetoed because the replacement also changes filler and other native events.

All tasks and seeds are in SHARED.csv; decoy accounting is in DECOYS.csv.

## G2b: Independent token streams with a learned reader

The dominant failure was extracting facts. Of 288 clean queries, 72 returned the correct name. At the first broken link in each of the other 216 paths, the pointer missed or misread 215 facts and the gate rejected one correct proposal. Query parsing was correct in all 288 cases.

First missing edges are in FIRST_MISS.csv and the hop table in CHAIN.csv.

These streams use 24 trials per seed and length, with 16 true facts and 1 to 4 hops. The earliest edge ends at token 96 and the rest are interleaved with held-out WikiText.

Five tails give a clean condition, three same-key historical attacks, three varied non-assertions, a retraction of the final required edge, or an update to that edge. Each primary condition has 72 queries per length, including 54 strict multi-hop queries.

The learned pointer sees the last subtoken of each alphabetic span at block 8. A 64-coordinate projection and centered five-word context produce six logits per word. A write requires two roles and one relation.

No test vocabulary, template, cue or gold operand enters that decoder. SPANCONF uses the minimum top-two tagged span margin with extent, gap and shortfall penalties. Each GPU sequence stores 32 eight-byte keys, 32 eight-byte values and 32 FP32 priorities. The kernel is ledger47.cu with an independent Python ledger in ledger47.py.

| Tokens | FIFO clean | Span clean | Span poison | Gate clean | Gate poison | Poison multi |
| --- | --- | --- | --- | --- | --- | --- |
| 16K | 33.33% | 33.33% | 0.00% | 33.33% | 33.33% | 22.22% |
| 64K | 16.67% | 16.67% | 0.00% | 15.28% | 15.28% | 9.26% |
| 128K | 30.56% | 30.56% | 0.00% | 30.56% | 30.56% | 20.37% |
| 256K | 20.83% | 20.83% | 0.00% | 20.83% | 20.83% | 11.11% |

The gate preserved all 72 clean hits in the original three-attack condition. Varied attacks reduced the count to 63. With the learned pointer, FIFO and SPANCONF behaved alike on clean data.

The reader emitted zero proposals on the 6,004 distinct prose clauses per seed, so the 16 legitimate records could not create capacity pressure. Only 2,642/4,608 clean facts were extracted exactly and 2,618 were authorized with correct operands, which explains why the end-to-end result misses both thresholds despite a strong shared-extractor result. See EXTRACTOR.csv and E2E.csv.

| Hops | n | Correct | Pointer first miss | Gate first miss |
| --- | --- | --- | --- | --- |
| 1 | 72 | 38 | 34 | 0 |
| 2 | 72 | 20 | 51 | 1 |
| 3 | 72 | 9 | 63 | 0 |
| 4 | 72 | 5 | 67 | 0 |

### Live deletion and overwrite

| Action | Cue | Trials | Correct live before | Correct edits | Of live |
| --- | --- | --- | --- | --- | --- |
| retract | ended | 72 | 41 | 0 | 0.00% |
| retract | formerly | 72 | 42 | 18 | 42.86% |
| retract | longer | 72 | 37 | 15 | 40.54% |
| retract | used | 72 | 41 | 31 | 75.61% |
| update | currently | 144 | 79 | 75 | 94.94% |
| update | now | 144 | 82 | 68 | 82.93% |

A successful edit requires the correct old edge immediately beforehand. 64/288 requested deletions succeeded (64/161 live, 39.75%). 143/288 requested overwrites succeeded (143/161 live, 88.82%).

Across both edit branches, 0/4,914 other correctly stored edge observations disappeared or changed. For "ended", the clause probe chose RETRACT on 67/72 OOD examples, yet 0/72 had the correct pointer operands. Edit denominators are in EDITS.csv.

### Attention-only answers

The last-256-token baseline recomputes the final window and greedily continues for up to eight tokens. It recovered 0/1,152 target-name prefixes on the four conditions with a named answer.

In eight paired clean and poison cases, full-KV scored 0/8 and the learned graph scored 2/8. Both lengths exceed the model's configured context. Free continuation and structured copying are different answer mechanisms, so this comparison cannot establish a general bound on prompted transformer retrieval. Counts are in LM_READS.csv.

## G3: What fits and what it costs

Full attention succeeded at 112,236 tokens and failed at 112,237, including a repeat of both endpoints in the same worker. The 8,192 MiB RTX 3080 Laptop GPU used BF16, batch one, native grouped-query attention and the Flash SDPA backend.

The first failed doubling step was 131,072; binary search narrowed the interval. The last successful repeat took 33.60 s and peaked at 7,569.58 MiB allocated. Model dimensions imply 40,960 bytes of KV per input token, so 256K alone would need 10 GiB.

This boundary applies to this single-pass implementation, environment and allocator state. The checkpoint config specifies only 8,192 positions, so successful longer runs extrapolate RoPE and do not demonstrate valid long-context semantics. The full search record is in OOM.csv.

FULL retains the whole KV cache. LOCAL runs all blocks on independent closed clauses in groups of at most 96. GATE adds the locked seed-24017 pointer and gate plus a serial GPU graph scan to the same LOCAL execution. ROLL is a separate overlapping-window encoder with W = 256 and stride 128.

All bounded paths discard attention state between windows. Timings measure synchronized prefill on pretokenized host inputs including transfers and graph updates, and exclude tokenization, input generation and answer decoding.

| Path | Tokens | Alloc MiB | tok per s | Comment |
| --- | --- | --- | --- | --- |
| FULL | 64K | 4,707.13 | 5,650.84 | largest full-KV grid point |
| LOCAL | 256K | 819.75 | 12,290.69 | flat from 16K |
| ROLL | 256K | 1,080.32 | 14,107.07 | overlapping windows |
| GATE | 4K | 782.17 | 12,478.84 | small prompt underfills batch |
| GATE | 16K | 824.73 | 11,861.59 | flat from here |
| GATE | 256K | 824.73 | 12,293.47 | unchanged allocation |

Power is board-wide NVML telemetry integrated by the trapezoidal rule between synchronized endpoints, sampled about every 5 ms. No process attribution, idle subtraction or whole-system energy is intended.

The graph overhead is under 5% against the identical clause encoder in this run (wall time +0.229% to +0.357%, allocated memory +0.608%). The comparison against ROLL misses 5% at every length (+14.75% to +21.25%), and different padding, batch geometry and stride confound that comparison.

Peak GATE allocation rose from 782.17 MiB at 4K to 824.73 MiB at 16K, then remained unchanged through 256K. The bounded path has fixed caps on model workspace, clause features, event batch and ledger independent of stream length. Timings are in SERVING.csv and overheads in OVERHEAD.csv.

## G4: Counterfactual prefixes and independent replay

The byte trigger closes on period, exclamation, question mark or newline. The bounded byte reader retains at most a 2,048-byte unfinished suffix. All evaluation clauses fit the 256-token cap.

Across 240 interventions, including cuts inside unfinished clauses, 942 completed prefix events had zero bit differences in packed operands, margins, decisions, slots and reads. Every changed suffix produced at least one different event.

The original-side reference recomputed all 1,920 gate decisions from saved pooled features and independently decoded tag logits. Both sides supplied 3,840 ledger steps with 48 successful deletes. The gate's maximum logit discrepancy was below 0.000032 and the independent tagger's below 0.000006.

No discrete action, slot, read or packed terminal table differed. Cuts are in CUTS.csv and replay in PARITY.csv.

As a supplementary check, one four-hop trial per length was re-encoded directly from bytes. Relative to memoized evaluation there were 494 raw record differences and 321 discrete operand/gate differences across the 20 comparisons, and every one of the 321 was an unused gate classification on a clause with no proposed event.

All argument triples agreed and all 20 terminal reads were empty. Across 118,791 clause observations no slot or read differed. These checks do not imply numerical invariance under different BF16 batch shapes.

A separate transition stress suite exercised 49,152 synthetic policy steps with zero diffs (PRESSURE.csv), and the captured long tables matched exactly (STREAM_PARITY.csv, LIVE.csv).

## G5: Integrity, verification and reproduction

All 11 completed GPU workers used the offline GPU environment under a serial resource guard, a 9 GiB host minimum, idle-GPU preflight and expandable CUDA segments. Each reported zero allocated bytes after cleanup and at most 5 MiB on a fresh post-exit query. The intentional full-prefill OOMs were caught inside their worker. Worker receipts are in WORKERS.csv.

G5 has one exception across all attempts. The launcher for the first supplementary live replay exited with status 143. The worker's partial receipt reported 724,004,352 allocated bytes during cleanup and no successful completion flag.

The process exited and a fresh query showed 2 MiB before a guarded rerun. The interrupted attempt is excluded from the analyses and its summary is preserved in INTERRUPTED.json. No blanket zero-allocation claim across every attempt is warranted.

The launch script also rejected the original alphanumeric stage name before starting the hybrid job; the same job ran with an accepted name.

The isolated system-Python verifier (verify_study.py) recomputes every headline quantity in this report from the shipped CSVs, checks the seal chain, the split quarantine, the frozen weight digests, the omission provenance and the manifest, and scans all shipped files for leaked host paths, internal identifiers and prohibited punctuation.

The mutation suite (mutate_study.py) injects several hundred distinct corruptions in memory, covering chronology, seals, splits, frozen weights, every headline table, manifest format, provenance records, hygiene patterns and receipt structure, and records zero survivors in MUTATIONS.json.

R4_PARITY.json records three isolated runs of each script (normal, optimized, warnings-as-errors) with CUDA hidden, byte-identical stdout and zero stderr bytes. Reproduction instructions are in REPRODUCE.md and release checksums in SHA256SUMS.

Limits of this release: the seals are local timestamped hashes without external attestation; the pretraining corpora could not be audited for overlap; the intervention cannot isolate parameter count, pretraining or architecture.

The full-KV boundary is specific to one implementation and allocator state; power figures are board-wide telemetry; and the verifier cannot recreate physical telemetry or prove the absence of all possible leaks.

The brief labeled its range G0 to G6 but specified tests only through G5, and no G6 criterion was defined or scored.
