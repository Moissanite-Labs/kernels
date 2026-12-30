# ComplexSpinor span-confidence eviction at 256K

This study tests whether a frozen pre-argmax write-confidence score can protect a fixed-size retrieval cache during long streaming retrieval, and what an admission threshold on the same score removes.
A byte-level ComplexSpinor reader writes relation facts into a 32-slot or 128-slot table while reading synthetic prose out to 256K bytes, and seven greedy bytes must reproduce each target exactly.

The core model's 2,240,256 parameters are never updated; the only trained component is a 1,923-parameter event gate.

It follows the priority-eviction 128K study in #99, which showed that hard-count write margins collapse to a few discrete values and cannot separate facts from prose. This study replaces that signal with continuous pointer-span confidence measured before argmax.

## Key results

With a hard 32-slot budget (640 bytes of table per sequence), SPANCONF-32 matches unlimited NL5 replay on all 5,184 long prompts: 1,098/1,152 (95.31%) at 16K and 32K, 1,099/1,152 (95.40%) at 64K, 1,101/1,152 (95.57%) at 128K and 541/576 (93.92%) at 256K. At 256K it evicts zero exact entries across 19,318 replacements while FIFO-32 evicts 6,216 and falls to 34/576.

TAU-SPANCONF-32 applies the locked per-seed cutoff before admission. At 256K it cuts prose writes from 53,152 to 98 (542x) while keeping 541/576 answers correct, at the cost of one lost answer at 64K and four removed exact writes at 256K.

All five untrained arms preserve every archived answer across 11,520 unique 2K-8K prompts. The trained gate fails that gate: CONTGATE-32 and CONTGATE-128 each lose 19 answers on the 2K-4K grid and 21 on 4K-8K, 30 distinct losses, all missing required writes.

The registered forecast of a FIFO-128 cliff at 256K is falsified on the sample: streams hold 67-113 distinct native keys, all over 32 and none over 128, so FIFO-128 stays at the unlimited ceiling.

All seven bounded readers win 15/15 seed-batch and 5/5 pooled strict simultaneous comparisons (throughput up, tok/J up, peak down) against the dense A-precast control. At B=128, SPANCONF-32 delivers 348,968.7 tok/s (58.36x) at 5,944.57 tok/J (79.42x) with a 43.744 MiB peak, against 5,979.1 tok/s, 74.85 tok/J and 4,136.161 MiB for A-precast.

Honest negatives, all verified by the shipped tools: the selected S5 score relies on span geometry (geometry-free S1 admits 5,511 validation prose writes where S5 admits 8 at the same 100% recall); five normalized WikiText sentences overlap the train and test pools (post-lock sensitivity at 256K: 275/292 for SPANCONF, 271/292 for CONTGATE); and neither method rejects negation (173/198 negated

decoys returned by SPANCONF-32, 171/198 by the gate).

## Verification

`verify_study.py` is a pure standard-library CPU verifier. It recomputes every pooled serving rate from the per-seed rows and the strict win counts, the 16K/32K/64K/128K/256K hit rates and write accounting, the score separation and tail crossovers, and the precision-recall operating points at the locked thresholds.

Further checks cover the adversarial overwrite, overflow and near-fact prose tests, the archived grid regression, prefill timing, device operation summaries, serving and long-replay parity, worker teardown, board energy, the validation lock selection, and the raw-omission provenance record.

`mutate_study.py` injects 178 deterministic in-memory faults across 178 families covering all of the above plus manifest, seal, hygiene, source-scan and receipt attacks. All 178 are killed with 0 survivors.

Both tools produce byte-identical stdout under `-I -B`, `-I -O -B` and `-I -B -W error` with empty stderr and CUDA hidden; digests are sealed in `R4.json` and the mutation receipt in `MUTATIONS.json`. `sha256sum -c SHA256SUMS` covers every other file. See `REPRODUCE.md`.

The CPU verifier checks recorded evidence; it does not perform neural inference. Model weights, binaries, raw dumps, logs and the two multi-megabyte raw tables are not distributed; their row counts and SHA-256 hashes are recorded in `RAW_OMISSIONS_PROVENANCE.json`. WEIGHTS=0.

## Limits

Results are paired descriptive measurements on three seeds (24017, 24043, 24089). Prompt pairs share almost their entire text, so 1,152 outcomes are not independent trials, and the 256K cohort is half the size of the others with different sampled facts.

Each stream buries a fixed 16 facts in resampled prose.
The results do not establish capacity for a growing knowledge base, reliable interpretation of denial or quotation, or a universal context length.
Serving prompts use 8K prefixes and exert little eviction pressure; decode wins cannot predict long-context accuracy.

The 95% aspiration is missed even by the unlimited reader at 256K, where all 35 misses are missing required writes upstream of the table.
