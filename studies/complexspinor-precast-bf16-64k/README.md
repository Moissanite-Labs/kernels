# ComplexSpinor pre-cast BF16 serving and 64K retrieval

This study serves a frozen byte-level ComplexSpinor language model with BF16 pre-cast cached weights, runs a controlled 2x3 calibration sweep under a preregistered lock, and stress-tests streaming retrieval out to 64K bytes. The core model's 2,240,256 parameters are never updated.

It follows the multiscale equilibrium router study in #96 and the fused single-kernel CUDA NL5 router study in #97, both in this repository.

Pre-casting caches BF16 copies of all 17 core Linear weights and biases once per model (4,340,224 extra bytes). Standard arms cast the same operands with BF16 autocast, so the comparison isolates the cache rather than the precision. Embeddings, normalization, recurrent state and the 19,689-parameter reader keep their original precision.

## Key results

NL5-precast wins all 15 pooled strict comparisons (throughput up, peak memory down, energy per token down, at each of five batch sizes) against both the dense attention baseline A and its pre-cast arm A-precast. It also wins 3 of 3 seeds at every batch size.

At B=1 it delivers 5,188.7 tok/s; at B=128 it delivers 386,998.5 tok/s, which is 64.55x the tok/s and 83.41x the tok/J of A-precast. Measured on one RTX 3080 Laptop GPU with TF32 off, pooled over seeds 24017, 24043 and 24089.

Matched standard and pre-cast BF16 serving agree exactly: 0 differences across 67,104 compared bytes for both NL5-precast and cal2-precast, with 0 of 15 hidden, logit and final-cache mismatches. Full FP32 arithmetic diverges, and the study reports that honestly: 1,761 greedy bytes for NL5 and 1,929 for cal2, each out of 22,368. The BF16 equality claim covers matched compute only.

No calibration candidate qualified. The preregistered rule locked cal2 (w15d1, loss weight 0.15, title diversification on) for diagnostics only. It scored 383/384 passive and 1,115/1,152 multi-hop on validation, 3 multi-hop hits short of the required 1,118.

It passed 0 of 10 cells on each archived grid. The original NL5 head passed 10 of 10 on both grids and remains the qualified head. Test data played no role in selection.

At 64K the ranking reverses. NL5 scores 95.31% at 16K, 93.06% at 32K and 16.75% at 64K, because its fixed 32-slot FIFO table evicts 6,302 keys. Unlimited replay of the same detected events rescues 906 of its 959 misses, recovering 95.40%. The cal2 diagnostic holds 63.63% at 64K with 0 evictions, though it misses more annotated writes than NL5 at all three lengths.

## Verification

`verify_study.py` is a pure standard-library CPU verifier. It recomputes every pooled serving rate from the per-seed rows, the 15/15 strict win counts, the pre-cast parity totals, and the FP32 divergence counts.

Further checks cover the calibration lock arithmetic, the 16K/32K/64K accuracy and FIFO attribution, and the worker teardown receipts. Full mode also checks the sealed SHA-256 manifest, the preregistration and lock seals, WEIGHTS=0 hygiene, and zero bare asserts across all staged Python sources.

`mutate_study.py` injects 64 deterministic in-memory faults across serving pools, parity diffs, FP32 divergence, the calibration lock, 64K FIFO counts, eviction totals, worker teardown, and manifest integrity. All 64 are killed with 0 survivors. Both tools produce byte-identical stdout under three interpreter flag sets with empty stderr; digests are sealed in `R4.json`. See `REPRODUCE.md`.

The CPU verifier checks recorded evidence; it does not perform neural inference. Model weights, binaries, raw dumps and logs are not distributed with this study.

## Limits

Bare C-precast is faster than NL5-precast at all five batch sizes; the fused reader costs 5.91 us per step at B=1 and 15.95 us at B=128. Pre-casting raises peak memory relative to each standard arm. Long-context accuracy is descriptive and did not affect selection. The 64K test covers finite-capacity retrieval on synthetic prose; general long-context comprehension remains untested.
