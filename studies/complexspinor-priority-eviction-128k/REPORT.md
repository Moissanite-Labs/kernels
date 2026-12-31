# Evidence report: priority eviction and capacity at 128K

This report records the measured evidence for the ComplexSpinor priority-eviction study. All figures come from the staged CSV and JSON artifacts, pooled over seeds 24017, 24043 and 24089 on one RTX 3080 Laptop GPU with TF32 off. The staged CPU verifier recomputes every sum and ratio quoted here. The prior BF16 pre-cast study (#98) supplies the pinned dense A-precast control through 64K.

## Experiment design

Three paired seeds, six suites and 32 minimal-edit pairs per suite give 1,152 prompts per length. Each prompt carries 16 gold writes and one question. A hit requires the complete target as the prefix of seven greedy bytes. The reader and the cache persist across every 4,096-byte slab.

The native decision is a three-way argmax; the preregistered write margin is the winning logit minus the maximum of the other two, taken before discretization. The event MLP consumes five hard role counts and four terminator flags, so the margin carries no continuous measure of uncertainty about the selected words.

The table admits a new key into the next empty slot, then the lexicographic minimum of score and last write time. An equal score admits the newer write; a lower score is rejected. A key hit always replaces the value and score and refreshes time.

With at most M distinct keys, unthresholded policies return identical values, which the no-drift replay checks on 2,446 eligible 32-slot and 4,608 128-slot prompts.

## Exact retrieval

| Correct / 1,152 | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: |
| A-precast | 0 | 0 | 0 | timed only |
| C-precast | 0 | 0 | 0 | 0 |
| FIFO-32 | 1,098 (95.31%) | 1,072 (93.06%) | 193 (16.75%) | 82 (7.12%) |
| MINMARG-32 | 1,098 (95.31%) | 1,086 (94.27%) | 669 (58.07%) | 229 (19.88%) |
| FIFO-128 | 1,098 (95.31%) | 1,098 (95.31%) | 1,099 (95.40%) | 1,101 (95.57%) |
| MINMARG-128 | 1,098 (95.31%) | 1,098 (95.31%) | 1,099 (95.40%) | 1,101 (95.57%) |
| TAU-MINMARG-32 | 1,098 (95.31%) | 1,086 (94.27%) | 669 (58.07%) | 229 (19.88%) |
| Unlimited replay | 1,098 | 1,098 | 1,099 | 1,101 |

A supplementary fresh rerun of the dense A control scored 0/3,456 with 0 changed decisions and 0 different bytes against the pinned archive (`A_REPLICATION.csv`).

Per-suite and per-seed counts are in `LONG.csv` and `LONG_SEEDS.csv`; the verifier checks that suite rows sum to pooled rows and seed rows sum to suite rows.

## Write accounting

| Length | Operator | Exact | Off | Gate rejects | Fact rejects | Evictions | Facts evicted | Rescues |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | FIFO-32 | 17,990 | 26,462 | 0 | 0 | 6,302 | 2,697 | 906 |
| 64K | MINMARG-32 | 17,990 | 26,462 | 80 | 44 | 6,176 | 2,914 | 430 |
| 64K | FIFO-128 | 17,990 | 26,462 | 0 | 0 | 0 | 0 | 0 |
| 64K | MINMARG-128 | 17,990 | 26,462 | 0 | 0 | 0 | 0 | 0 |
| 64K | TAU-MINMARG-32 | 17,990 | 26,386 | 74 | 44 | 6,120 | 2,914 | 430 |
| 128K | FIFO-32 | 18,047 | 53,678 | 0 | 0 | 30,456 | 8,232 | 1,019 |
| 128K | MINMARG-32 | 18,047 | 53,678 | 3,574 | 1,677 | 25,090 | 7,956 | 872 |
| 128K | FIFO-128 | 18,047 | 53,678 | 0 | 0 | 0 | 0 | 0 |
| 128K | MINMARG-128 | 18,047 | 53,678 | 0 | 0 | 0 | 0 | 0 |
| 128K | TAU-MINMARG-32 | 18,047 | 53,480 | 3,476 | 1,677 | 25,008 | 7,956 | 872 |

Every reader detected all 1,152 questions at every length. At 64K, FIFO-32 answers 193 and unlimited replay of the same emitted events rescues 906 of its 959 misses, so 1,099 of 1,152 (95.40%) are recoverable without any capacity limit.

At 64K, priority gained 484 answers over FIFO-32 and lost 8; at 128K it gained 171 and lost 24.

The first-missing-link attribution partitions the MINMARG-32 misses. At 64K: 182 prose-higher, 59 prose-tie, 131 fact-higher, 58 fact-tie, 0 rejected links, 51 missing detections, 2 wrong extractions, 483 total. At 128K: 377, 252, 122, 87, 34, 51, 0, 923 total.

All 430 storage rescues at 64K and all 872 at 128K also succeeded after removing only off-position writes.

## The discrete margin collapse

The frozen nine-input event MLP collapses period-ended write margins to a few discrete values per seed. Seeds 24017 and 24089 expose exactly 3 distinct margins and seed 24043 exposes 4, and the value sets are identical at 16K, 32K, 64K and 128K (`HISTOGRAM.csv`, `MARGINS.csv`).

The verifier recomputes every mean, population standard deviation and type-7 quantile in `MARGINS.csv` from the weighted `HISTOGRAM.csv` counts.

Prose is not separable from fact by this score. The maximum prose margin strictly exceeds the minimum exact-fact margin in 1,126/1,152 prompts at 16K (97.74%) and in 1,152/1,152 prompts at 32K, 64K and 128K (`TAIL.csv`).

The discrete upper endpoint is shared between classes, and the prose median sits above the exact-fact median at every length.

## Relation retention at 128K, 32 slots

| Relation | Exact latest writes | Still present | Retained | Prose writes |
| --- | ---: | ---: | ---: | ---: |
| mentor | 6,048 | 58 | 0.96% | 12,830 |
| partner | 5,917 | 2,559 | 43.25% | 18,223 |
| friend | 5,892 | 5,642 | 95.76% | 22,625 |

All three heads rank period-ended writes in the order friend, partner, mentor, which is the order the margin score prefers, not the order the task needs (`RELATIONS.csv`).

## Adversarial tests

Lower-margin hits: 192 frozen-text probes with a changed terminator produced 167 correctly detected lower-margin pairs; all 167 updated the same slot, stored the new score and answered the question correctly (`OVERWRITE.csv`). This separates a detector failure from a table rejection.

Genuine overflow with 40 and 48 distinct keys (`OVERFLOW.csv`): at M=32 both 32-slot arms retained 96/120 and 96/144 injected values; at M=128 both 128-slot arms retained 120/120 and 144/144.

In the 40-key text test the detector missed five, so the 128-slot arms retained 115/120; in the 48-key text test they retained 144/144. Intervention probes (`PROBES.csv`) cover lower-score, tie, reject and clean cases on every arm and seed.

No-drift replay (`NO_DRIFT.csv`): with at most M distinct keys the unthresholded policies return identical values. The full copy/action tape and all seven greedy bytes match on all 2,446 eligible 32-slot prompts and all 4,608 128-slot prompts, with 0 tape changes and 0 decode changes.

## Archived grid regression

Each grid pools ten cells of 768 examples; the 4K overlap is evaluated once, so the 2K-4K grid covers the 2048 and 4096 lengths and the 4K-8K grid covers 4096 and 8192 (`ARCHIVE.csv`, `GRIDS.csv`).

| Operator | Grid | Hits / 7,680 | G2 / 10 | G5 / 22 | Exact cuts / 240 | Hit changes | Span changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO-32 | 2K-4K | 7,581 | 10 | 22 | 240 | 0 | 0 |
| FIFO-32 | 4K-8K | 7,573 | 10 | 22 | 240 | 0 | 0 |
| MINMARG-32 | 2K-4K | 7,581 | 10 | 22 | 240 | 0 | 0 |
| MINMARG-32 | 4K-8K | 7,573 | 10 | 22 | 240 | 0 | 0 |
| FIFO-128 | 2K-4K | 7,581 | 10 | 22 | 240 | 0 | 0 |
| FIFO-128 | 4K-8K | 7,573 | 10 | 22 | 240 | 0 | 0 |
| MINMARG-128 | 2K-4K | 7,581 | 10 | 22 | 240 | 0 | 0 |
| MINMARG-128 | 4K-8K | 7,573 | 10 | 22 | 240 | 0 | 0 |
| TAU-MINMARG-32 | 2K-4K | 7,581 | 10 | 22 | 240 | 0 | 0 |
| TAU-MINMARG-32 | 4K-8K | 7,573 | 10 | 22 | 240 | 0 | 0 |

All 2,160 cut comparisons in `CUTS.csv` are exact (equal hashes, zero max absolute difference). The locked scalar suppressed 40 writes on the shorter grid and 28 on the longer one with zero hit or span changes. All 220 G5 control rows in `G5.csv` passed.

## CUDA-graph serving

Each arm replayed 32 greedy graph steps over interleaved 8,191-byte prefixes. Rates pool tokens, active time and integrated board joules over seeds; peak is the maximum. A strict win requires throughput up, tok/J up and peak down simultaneously.

| B | Arm | tok/s | us/step | Peak MiB | tok/J | Ops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A-precast | 2,919.6 | 342.51 | 47.899 | 46.40 | 77 |
| 1 | C-precast | 4,475.6 | 223.44 | 15.862 | 111.66 | 109 |
| 1 | FIFO-32 | 4,469.6 | 223.74 | 16.109 | 111.71 | 110 |
| 1 | MINMARG-32 | 4,110.3 | 243.29 | 16.110 | 104.14 | 110 |
| 1 | FIFO-128 | 3,967.6 | 252.04 | 16.112 | 100.76 | 110 |
| 128 | A-precast | 5,996.5 | 21,345.86 | 4,136.161 | 75.15 | 85 |
| 128 | C-precast | 330,046.9 | 387.82 | 35.411 | 6,068.68 | 125 |
| 128 | FIFO-32 | 312,638.0 | 409.42 | 43.712 | 5,708.64 | 126 |
| 128 | MINMARG-32 | 311,688.3 | 410.67 | 43.744 | 5,681.01 | 126 |
| 128 | FIFO-128 | 316,737.7 | 404.12 | 44.087 | 5,761.56 | 126 |
| 128 | MINMARG-128 | 309,619.2 | 413.41 | 44.212 | 5,680.53 | 126 |
| 128 | TAU-MINMARG-32 | 311,688.4 | 410.67 | 43.744 | 5,723.34 | 126 |

All five readers won 15/15 seed-batch and 5/5 pooled strict comparisons against A-precast. At B=128, MINMARG-32 achieved 51.98x the throughput and 75.60x the tok/J of A-precast; its measured cost versus FIFO-32 was +1.25 us/step.

Intermediate batches (8, 32, 64) are in `POOLED.csv`; all 105 seed cells are in `SERVING.csv`. The verifier recomputes every pooled column from the per-seed rows.

`DEVICE_OPS.csv` (11,544 rows of ordered per-operation device timings, SHA-256 `1dc7a49864b1e127e6670a67ec7f471bed174bc7d6a485824da6966a02c07507`) is omitted for size.

`DEVICE_OPS_SUMMARY.csv` carries the exact per-arm, per-batch minimum, median and maximum device operation counts plus row totals; the verifier checks them against the per-seed `ops` column of `SERVING.csv` and the pooled `ops` column of `POOLED.csv`.

## Prefill and decode timing

B=1, first paired one-hop prompt per seed, five synchronized repetitions after warmup, median of the three seed medians and the largest peak (`TIMING.csv`, `PREFILL.csv`).

At 128K, A-precast prefill took 1,407.30 ms at 93,142 tok/s with a 1,583.721 MiB peak; C-precast took 130.68 ms; the five readers took 305.06 to 310.40 ms at about 64.95 MiB.

The A control uses an extended RoPE table with exact overlap; its BF16 KV cache is 4,096 x (T+7) bytes per sequence.

## Parity, workers and energy

Serving parity (`PARITY.csv`): 0 discrete differences across 67,104 checked bytes per reader (greedy, copy and emitted action) and 335,520 bytes across the five readers.

Long replay (`ONLINE.csv`): 0 differences across 283,115,520 checked positions per reader, plus 4,423,680 independently detected positions.

All 9 GPU workers ended with 0 live allocator bytes and at most 2 MiB post-exit (`WORKERS.csv`).

Board energy (`WORKER_ENERGY.csv`): the monitored workers integrated to 103,545.407 J (28.7626 Wh) by trapezoidal integration of NVML board power samples at nominal 5 ms spacing.

Scope: monitored GPU board intervals only, including validation, warmups, profiling, audit and the additional A repeat; host CPU, DRAM and PSU losses and time outside the monitored intervals are excluded. Only synchronized replay intervals count toward serving tok/J.

## Validation lock

Among 22 pooled offset candidates, 13 preserved all 24,018 exact validation facts and all 1,408 correct validation answers. The preregistered rule (minimize total prose writes, raw plus off-position, then smallest absolute offset) selected `delta_tau = -5.767349720001221`: ordinary validation writes fell from 1,455 to 1,413 and off-position writes from 2,213 to 2,209 (`LOCK.json`).

On the long test it removed 76 of 26,462 prose writes at 64K and 198 of 53,678 at 128K, added no correct answers, and failed the scalar benefit gate. Selection was locked before test opening (`TEST_OPEN.json`); the verifier checks the chronology, the selection rule and the receipts.

## Integrity and receipts

Both stdlib CPU entry points ran with CUDA hidden under `-I -B`, `-I -O -B` and `-I -B -W error`. Each produced byte-identical stdout in all three modes, exit code zero and empty stderr; digests are sealed in `R4.json` and `R4_STANDALONE.json`.

AST inspection found zero bare assertions across all staged Python sources. The standalone mutation campaign killed 130/130 with zero survivors across 130 families (`MUTATIONS.json`). The `SHA256SUMS` inventory covers every staged file.

The staged `PREREGISTRATION.json` is a sanitized public copy: internal codenames were replaced with descriptive phrases and the seal was recomputed. The byte-exact original sealed contract hashed to `aa6128fbd39051997eb639d2ff093db08ebc69d60e09d6937b93c85ef9962013` (plan), recorded inside the sanitized file and as the `plan` receipt in `LOCK.json`.

`LOCK.json` and `TEST_OPEN.json` ship byte-identical to the originals; the validation lock hashed to `2ed12e3af48f3a5c9a690531c84247b5d1440abea128e5a7141e5a9b7b705ca2`, which `TEST_OPEN.json` records.

## Limits

The CPU verifier checks sealed manifests and arithmetic consistency; it does not perform neural inference. Full GPU re-execution requires an NVIDIA GPU, the frozen weight artifacts, the pinned corpus and the raw worker dumps, none of which are distributed.

Long-context accuracy is descriptive and did not affect selection. The 128K test covers finite-capacity retrieval on synthetic prose; general long-context comprehension remains untested. Short timing intervals and board sensor smoothing limit power precision.
