# Evidence report: fused single-kernel CUDA NL5

This report records the measured evidence for the fused NL5 router kernel. All figures come from the staged CSV and JSON artifacts, pooled over seeds 24017, 24043 and 24089 on one RTX 3080 Laptop GPU with TF32 off. The staged CPU verifier recomputes every sum and ratio quoted here.

## Serving

Each of the 90 cells replayed 32 greedy steps over interleaved 8,192-byte prompts inside one CUDA graph. Prefill, reset and warm-up sat outside timing. Strict wins require all three inequalities (throughput up, peak memory down, energy per token down) within each seed.

| Batch | Arm | tok/s | peak MiB | us/step | vs bare C | vs unfused | tok/J | wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | 2,689.5 | 44.13 | 371.82 | +123.06 | - | 41.14 | 0/3 |
| 1 | bare C | 4,020.0 | 12.10 | 248.76 | 0.00 | - | 87.17 | 3/3 |
| 1 | NL5 unfused | 1,512.6 | 19.30 | 661.10 | +412.34 | - | 36.39 | 0/3 |
| 1 | NL5 fused | 3,905.9 | 12.35 | 256.02 | +7.27 | 2.58x | 84.19 | 3/3 |
| 128 | A | 5,941.9 | 4,132.27 | 21,543.41 | +21,153.79 | - | 74.54 | 0/3 |
| 128 | bare C | 330,047.3 | 31.52 | 387.66 | 0.00 | - | 5,399.75 | 3/3 |
| 128 | NL5 unfused | 96,994.1 | 111.70 | 1,319.53 | +931.84 | - | 1,380.61 | 3/3 |
| 128 | NL5 fused | 317,083.1 | 39.83 | 403.28 | +15.86 | 3.27x | 5,131.63 | 3/3 |

The fused arm wins 15 of 15 strict comparisons across batches 1, 8, 32, 64 and 128. Full per-seed numbers are in `SERVING.csv`, pooled numbers in `POOLED.csv`, and the ratio chart in `SERVING_NL5.svg`.

## Decision parity

The fused kernel matches the bulk reference exactly on every measured stream. Greedy, copy and action channels each cover 22,368 positions with 0 differences. Initial spans cover 699 cases with 0 differences, and two-channel probes cover 7,680 positions with 0 mismatches.

Cross-batch checks cover 315 shared rows with 0 differences. The streaming check feeds dense hidden states byte by byte from empty state and observes 0 copy and 0 action differences across 2,654,964 positions.

Maximum absolute dense logit difference between the online and bulk paths was 0.0625. FP32 dot-product association differs between the two paths, so arbitrary inputs carry no bitwise guarantee. The parity claim covers the measured streams only.

## Long-horizon stress

Each task has 192 prompts per length, 32 matched pairs per seed, with one equal-length edit changing the decisive destination. A and the bare core score 0 on every cell.

| Bytes | Task | NL5 hits | NL5-cal hits | LF hits | NL5 evictions |
| --- | --- | --- | --- | --- | --- |
| 16,384 | one | 190 | 191 | 157 | 0 |
| 16,384 | two | 185 | 192 | 127 | 0 |
| 16,384 | three | 182 | 181 | 103 | 0 |
| 16,384 | four | 167 | 184 | 94 | 0 |
| 16,384 | overwrite | 189 | 192 | 161 | 0 |
| 16,384 | passive | 180 | 175 | 94 | 0 |
| 32,768 | one | 181 | 190 | 160 | 14 |
| 32,768 | two | 182 | 191 | 139 | 16 |
| 32,768 | three | 180 | 189 | 122 | 14 |
| 32,768 | four | 163 | 186 | 96 | 28 |
| 32,768 | overwrite | 184 | 188 | 153 | 10 |
| 32,768 | passive | 168 | 160 | 101 | 24 |

NL5 totals 1,093/1,152 (94.88%) at 16K and 1,058/1,152 (91.84%) at 32K. NL5 evicted 106 keys in 50 prompts at 32K; NL5-cal evicted none. Per-seed counts are in `LONG_SEEDS.csv` and timing in `LONG_TIMING.csv`.

## Retention archive

On the primary 4K/8K grid NL5 answers 7,573 of 7,680 prompts (98.61%) and passes 10 of 10 cells. On the 2K/4K grid it answers 7,581 of 7,680 (98.71%), also 10 of 10. All three heads passed all 360 distinct causal cuts apiece, and the original head passed 22 of 22 ablations on both grids.

WikiText-2 test positions (1,572,864 sampled) produced 664 spurious writes and 61 queries for NL5, with 0 byte overrides and 0 NLL delta.

## Calibration arm (exploratory)

NL5-cal is exploratory and not gate-qualified. It cuts WikiText-2 spurious writes from 664 to 1, queries from 61 to 0, and off-gold writes from 12,654 to 38. It eliminates all 106 observed 32K FIFO evictions and lifts 16K to 1,115/1,152 (96.79%) and 32K to 1,104/1,152 (95.83%), with the 32K four-hop cell at 186/192 (96.88%). It passes 10 of 10 on the 2K/4K grid (97.54%).

It misses the 692/768 per-cell floor on the 8K passive cell at 690/768, so the 4K/8K grid passes 9 of 10 cells with a pooled 97.38%. The recipe also bundles two changes (negative training sentences and title-case name diversification), so the effect of negative examples alone cannot be isolated. `CALIBRATION.md` has the full account.

## Pre-cast BF16 diagnostic

Caching BF16 copies of the frozen affine weights costs 4,340,224 additional bytes (4.34 MB). Median GPU event time per step fell from 246.2 to 183.8 microseconds at batch 1 and from 384.6 to 312.1 microseconds at batch 128. Hidden outputs, logits and final state rings were byte-identical in all six comparisons. No serving arm used this diagnostic; it appears only in `PRECAST.csv`.

## Training and audit

Fresh selective training beat A in all three seeds under the original time, peak and energy inequalities. All 384 losses and all three final digests matched ordinary C exactly (`TRAIN.csv`, `TRAIN_CHECK.csv`). All 18 completed workers ended at zero live allocations and at most 2 MiB post-process (`WORKERS.csv`).

The source study rejected 375,337 of 375,337 injected faults with 0 survivors (`MUTATIONS.json`). The staged verifier adds its own audit: `mutate_fused_nl5_cuda_kernel.py` injects 36 deterministic faults into a temporary copy of this directory and kills all 36.

## Reproduction receipts

Both staged tools produce byte-identical stdout across three interpreter flag sets (`-I -B`, `-I -O -B`, `-I -B -W error`) with empty stderr. Digests are sealed in `R4.json`: `61b04fe8de775858...` for the verifier and `7d73d0abc450ae5f...` for the mutation audit. `SHA256SUMS` covers every staged file, and `PREREGISTRATION.sha256` seals the preregistration.

The staged preregistration is a sanitized copy of the source study's sealed contract: internal codenames were replaced with descriptive phrases and the seal was recomputed over the sanitized text. `DEVICE_OPS.csv` (1.2 MB of ordered device timings) is omitted from this distribution for size; `PROFILE.csv` and `ATEN.csv` carry the compact profile summaries.

## Limits

The CPU verifier checks sealed manifests, arithmetic consistency, parity counts, power and energy derivations, split provenance, and static source invariants. It does not perform neural inference. Full GPU re-execution requires an NVIDIA GPU with an sm_89 or newer CUDA toolchain, the frozen core and router weight artifacts (not distributed here), and the WikiText-2 corpus pinned in `SPLITS.csv`.
