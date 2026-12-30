# Evidence report: pre-cast BF16 serving, controlled calibration, 64K retrieval

This report records the measured evidence for the ComplexSpinor pre-cast BF16 study. All figures come from the staged CSV and JSON artifacts, pooled over seeds 24017, 24043 and 24089 on one RTX 3080 Laptop GPU with TF32 off. The staged CPU verifier recomputes every sum and ratio quoted here. Prior studies in this repository: the multiscale equilibrium router (#96) and the fused single-kernel CUDA NL5 router (#97).

## Serving

Each cell replayed 32 greedy steps over interleaved 8,191-byte prefixes inside one CUDA graph. Prefill, state restoration, warm-up and profiling sat outside timing. Rates pool total tokens over active synchronized seconds or joules across seeds. Delta us is relative to C-precast at the same batch. A strict win requires throughput up, peak memory down and tok/J up.

| B | Arm | tok/s | us/step | Delta us | Peak MiB | tok/J | J/tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | 2694.7 | 371.09 | 184.28 | 44.134 | 41.85 | 0.0238940 |
| 1 | A-precast | 3216.8 | 310.86 | 124.05 | 47.899 | 48.38 | 0.0206691 |
| 1 | C | 4005.2 | 249.67 | 62.86 | 12.097 | 88.30 | 0.0113248 |
| 1 | C-precast | 5353.0 | 186.81 | 0.00 | 15.862 | 122.18 | 0.0081849 |
| 1 | NL5-unfused | 1509.7 | 662.37 | 475.56 | 19.300 | 36.67 | 0.0272699 |
| 1 | NL5-fused | 3891.0 | 257.00 | 70.19 | 12.349 | 85.72 | 0.0116663 |
| 1 | NL5-precast | 5188.7 | 192.73 | 5.91 | 16.113 | 119.54 | 0.0083656 |
| 1 | cal2-fused | 3889.4 | 257.11 | 70.30 | 12.349 | 84.82 | 0.0117894 |
| 1 | cal2-precast | 5206.1 | 192.08 | 5.27 | 16.113 | 120.33 | 0.0083104 |
| 8 | A | 7299.1 | 1096.02 | 839.06 | 269.457 | 93.58 | 0.0106859 |
| 8 | A-precast | 7702.2 | 1038.67 | 781.70 | 273.235 | 98.70 | 0.0101319 |
| 8 | C | 26032.0 | 307.31 | 50.35 | 13.160 | 576.47 | 0.0017347 |
| 8 | C-precast | 31133.2 | 256.96 | 0.00 | 16.938 | 723.07 | 0.0013830 |
| 8 | NL5-unfused | 10424.9 | 767.39 | 510.43 | 22.701 | 241.59 | 0.0041392 |
| 8 | NL5-fused | 25293.7 | 316.28 | 59.32 | 13.854 | 566.24 | 0.0017660 |
| 8 | NL5-precast | 30104.5 | 265.74 | 8.78 | 17.632 | 703.87 | 0.0014207 |
| 8 | cal2-fused | 25245.9 | 316.88 | 59.92 | 13.854 | 567.54 | 0.0017620 |
| 8 | cal2-precast | 30184.3 | 265.04 | 8.08 | 17.632 | 709.11 | 0.0014102 |
| 32 | A | 5515.1 | 5802.21 | 5553.57 | 1041.992 | 69.96 | 0.0142929 |
| 32 | A-precast | 5565.6 | 5749.58 | 5500.93 | 1045.817 | 69.71 | 0.0143445 |
| 32 | C | 104119.5 | 307.34 | 58.69 | 16.805 | 2099.91 | 0.0004762 |
| 32 | C-precast | 128697.7 | 248.64 | 0.00 | 20.630 | 2670.46 | 0.0003745 |
| 32 | NL5-unfused | 36505.7 | 876.58 | 627.93 | 35.927 | 713.30 | 0.0014019 |
| 32 | NL5-fused | 100990.3 | 316.86 | 68.22 | 19.015 | 2068.47 | 0.0004834 |
| 32 | NL5-precast | 123824.9 | 258.43 | 9.78 | 22.840 | 2592.82 | 0.0003857 |
| 32 | cal2-fused | 101006.9 | 316.81 | 68.17 | 19.015 | 2071.48 | 0.0004827 |
| 32 | cal2-precast | 123925.0 | 258.22 | 9.58 | 22.840 | 2588.14 | 0.0003864 |
| 64 | A | 5647.3 | 11332.84 | 11076.73 | 2072.039 | 70.70 | 0.0141436 |
| 64 | A-precast | 5674.3 | 11278.95 | 11022.84 | 2075.927 | 71.02 | 0.0140796 |
| 64 | C | 200277.5 | 319.56 | 63.44 | 21.664 | 3579.23 | 0.0002794 |
| 64 | C-precast | 249890.7 | 256.11 | 0.00 | 25.552 | 4514.96 | 0.0002215 |
| 64 | NL5-unfused | 63270.9 | 1011.52 | 755.41 | 61.169 | 1070.55 | 0.0009341 |
| 64 | NL5-fused | 191961.0 | 333.40 | 77.29 | 25.896 | 3471.70 | 0.0002880 |
| 64 | NL5-precast | 237077.7 | 269.95 | 13.84 | 29.783 | 4259.32 | 0.0002348 |
| 64 | cal2-fused | 192765.8 | 332.01 | 75.90 | 25.896 | 3472.78 | 0.0002880 |
| 64 | cal2-precast | 238794.9 | 268.01 | 11.90 | 29.783 | 4235.55 | 0.0002361 |
| 128 | A | 5976.8 | 21416.15 | 21101.35 | 4132.272 | 74.85 | 0.0133604 |
| 128 | A-precast | 5995.0 | 21351.18 | 21036.37 | 4136.161 | 75.13 | 0.0133100 |
| 128 | C | 329736.3 | 388.19 | 73.38 | 31.522 | 5575.68 | 0.0001794 |
| 128 | C-precast | 406600.4 | 314.81 | 0.00 | 35.411 | 6646.14 | 0.0001505 |
| 128 | NL5-unfused | 96936.2 | 1320.46 | 1005.65 | 111.703 | 1410.03 | 0.0007092 |
| 128 | NL5-fused | 316569.4 | 404.33 | 89.53 | 39.828 | 5268.08 | 0.0001898 |
| 128 | NL5-precast | 386998.5 | 330.75 | 15.95 | 43.716 | 6266.46 | 0.0001596 |
| 128 | cal2-fused | 316936.8 | 403.87 | 89.06 | 39.828 | 5188.35 | 0.0001927 |
| 128 | cal2-precast | 387170.0 | 330.60 | 15.80 | 43.716 | 6216.02 | 0.0001609 |

NL5-precast wins 15 of 15 pooled strict comparisons against A and 15 of 15 against A-precast, and wins all three seeds at every batch size. At B=128 it is 64.55x A-precast on tok/s and 83.41x on tok/J.

Bare C-precast stays faster than NL5-precast at all five batches; the fused reader adds 5.91 us per step at B=1 and 15.95 us at B=128. Pre-casting raises peak memory relative to each standard arm. Per-seed metering is in `SERVING.csv`, pooled rates in `POOLED.csv`.

## Parity and precision

Matched standard and pre-cast BF16 serving agree exactly. NL5-precast and cal2-precast each show 0 differences across 67,104 compared stream bytes, with 0 of 15 hidden, logit and final-cache mismatches. The fused, unfused and calibration arms also show 0 greedy, copy, action and initial-span differences across 22,368 positions per arm (`PRECAST.csv`, `PARITY.csv`).

Full FP32 arithmetic diverges, and the study reports it. Against an all-FP32 reference rollout, NL5-precast differs on 1,761 greedy bytes, 10 copy bytes and 0 action bytes; cal2-precast differs on 1,929 greedy, 0 copy and 3 action bytes, each out of 22,368 positions (`FP32.csv`, `FP32_ROWS.csv`).

Discrete agreement also did not imply identical logits: up to 0.0625 maximum absolute component difference between cached decoding and bulk recomputation. The BF16 equality claim covers matched compute only.

## Controlled calibration and selection

The 2x3 sweep crossed ordinary-negative loss weights 0.15, 0.35 and 0.70 with title diversification OFF/ON, plus two zero-weight controls. Every fit used the original NL5 head and 4,096 fresh balanced synthetic episodes.

The preregistered thresholds were pooled passive at least 369/384 and pooled 2-4 hop at least 1,118/1,152. The evaluation inputs were transferred only after the lock (`TEST_OPEN.json`, `WORKERS.csv`).

| Recipe | Eligible | Writes | Passive /384 | Multi /1,152 | Qualified | Locked |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 OFF | yes | 4 | 339 | 790 | no | no |
| 0.15 ON | yes | 8 | 383 | 1,115 | no | yes |
| 0.35 OFF | yes | 1 | 325 | 747 | no | no |
| 0.35 ON | yes | 3 | 378 | 1,087 | no | no |
| 0.70 OFF | yes | 0 | 307 | 677 | no | no |
| 0.70 ON | yes | 1 | 377 | 1,035 | no | no |
| 0.00 OFF (control) | no | 1,273 | 372 | 1,018 | n/a | no |
| 0.00 ON (control) | no | 1,066 | 384 | 1,152 | n/a | no |
| Original NL5 | no | 1,455 | 371 | 1,037 | n/a | no |

No candidate qualified. The registered fallback locked cal2 (0.15 ON, marked w15d1) for diagnostics only: it fell 3 multi-hop hits short at 1,115 against the required 1,118.

On the archived grids cal2 passed 0 of 10 cells on both the 2K/4K and 4K/8K grids, while the original NL5 passed 10 of 10 on both (`DECISIONS.json`, `VALIDATION.csv`, `LOCK.json`). Wiki test writes fell from 664 to 2 under cal2, but that played no role in selection.

## Long-context streaming

All four arms use cached BF16 operands. Each length uses fresh prompts, seeds offset +580000, 16 directed writes per prompt and 32 matched pairs per seed per suite. A and C score 0 on every cell.

| Length | NL5-precast | cal2-precast | NL5 evictions | NL5 FIFO misses | cal2 evictions |
| --- | --- | --- | --- | --- | --- |
| 16K | 1,098/1,152 (95.31%) | 722/1,152 (62.67%) | 0 | 0 | 0 |
| 32K | 1,072/1,152 (93.06%) | 703/1,152 (61.02%) | 60 | 26 | 0 |
| 64K | 193/1,152 (16.75%) | 733/1,152 (63.63%) | 6,302 | 906 | 0 |

At 64K the NL5 table evicts 6,302 keys across 982 prompts. Unlimited replay of exactly the same accepted events rescues 906 of its 959 misses, so 193 + 906 = 1,099 of 1,152 answers (95.40%) are recoverable without any capacity limit.

Exact fact extraction stays high at 17,990 of 18,432 annotated endpoints, and all 1,152 final questions are answered exactly; the collapse comes from evicted keys, not from failed writes. cal2 holds 63.63% with 0 evictions but misses more annotated writes than NL5 at all three lengths (4,006 missing at 64K against 436).

Decision parity on the streaming path is exact: 0 copy and 0 action differences across 75,497,472 compared positions per head at 64K, plus 1,179,774 positions per head in the independent online loop (`LONG.csv`, `LONG_SEEDS.csv`, `ONLINE.csv`).

## Workers, mutations and receipts

All 11 GPU workers ended with 0 live allocator bytes and at most 2 MiB post-exit (`WORKERS.csv`, `WORKER_ENERGY.csv`). The standalone mutation suite attempted 64 deterministic in-memory faults across 64 families and killed all 64 with 0 survivors (`MUTATIONS.json`).

Both staged tools produce byte-identical stdout under `-I -B`, `-I -O -B` and `-I -B -W error` with empty stderr; digests are sealed in `R4.json`, and `SHA256SUMS` covers every staged file.

The staged `PREREGISTRATION.json` and `LOCK.json` are sanitized public copies: internal project codenames were replaced with descriptive phrases and raw dump path prefixes were removed, then the seals were recomputed.

The byte-exact originals hashed to `82d24569311103d126368043d83bd7e5dd6ab301dc2cf44a9c914858b9bb8b98` (plan) and `696350f619babc4cc8ac51fbc049ee3724848c85f4034386c643f436b91a0169` (decision); both receipts are also recorded inside the sanitized files and in `TEST_OPEN.json`.

## Limits

The CPU verifier checks sealed manifests and arithmetic consistency; it does not perform neural inference. Full GPU re-execution requires an NVIDIA GPU, the frozen weight artifacts and the WikiText-2 corpus pinned in `SPLITS.csv`, none of which are distributed.

The 64K test covers finite-capacity retrieval on synthetic prose; general long-context comprehension remains untested. Short timing intervals and board sensor smoothing limit power precision.
