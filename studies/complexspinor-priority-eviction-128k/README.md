# ComplexSpinor priority eviction at 128K

This study tests whether a frozen write-margin score can protect a fixed-size key-value cache during long streaming retrieval, and what a larger capacity recovers. A byte-level ComplexSpinor reader writes relation facts into a 32-slot or 128-slot table while reading synthetic prose out to 128K bytes, and seven greedy bytes must reproduce each target exactly. The core model's 2,240,256 parameters are never updated.

It follows the pre-cast BF16 serving and 64K retrieval study in #98, reusing its pinned dense control through 64K.

## Key results

With 128 slots, both FIFO-128 and MINMARG-128 score 1,101/1,152 (95.57%) at 128K, matching unlimited replay of the same detected events. FIFO-128 evicts nothing at any length on this ladder.

With a hard 32-slot budget, minimum-margin priority raises exact accuracy from 16.75% to 58.07% at 64K and from 7.12% to 19.88% at 128K over FIFO-32. It passes the preregistered directional gate at both lengths and fails the 90% recovery gate at both.

The proposed confidence separation fails. The frozen event MLP consumes nine hard inputs (five role counts and four terminator flags), so every accepted period-ended write exposes one of only a few discrete margins per seed: 3, 4 and 3 distinct values for the three seeds, identical at every length. Prose writes reach the same top score as genuine facts.

The maximum prose margin strictly exceeds the minimum exact-fact margin in 1,152/1,152 prompts at 64K and at 128K. A later high-scoring relation can therefore evict a genuine lower-scoring one. At 128K with 32 slots, only 0.96% of mentor writes, 43.25% of partner writes and 95.76% of friend writes are still present at the final question.

All five readers win 15/15 seed-batch and 5/5 pooled strict simultaneous comparisons (throughput up, tok/J up, peak down) against the dense A-precast control. At B=128, FIFO-128 delivers 316,737.7 tok/s at 5,761.56 tok/J with a 44.087 MiB peak, against 5,996.5 tok/s, 75.15 tok/J and 4,136.161 MiB for A-precast.

MINMARG-32 reaches 51.98x the tok/s and 75.60x the tok/J of A-precast at B=128.

## Verification

`verify_study.py` is a pure standard-library CPU verifier. It recomputes every pooled serving rate from the per-seed rows and the strict win counts, the 16K/32K/64K/128K hit rates and write accounting, and the margin distributions and crossovers.

Further checks cover relation retention, the adversarial overwrite, overflow and no-drift tests, the archived grid regression, prefill timing, device operation counts, serving and long-replay parity, worker teardown, board energy, and the validation lock selection.

`mutate_study.py` injects 130 deterministic in-memory faults across 130 families covering all of the above plus manifest, seal, hygiene and source-scan attacks. All 130 are killed with 0 survivors.

Both tools produce byte-identical stdout under `-I -B`, `-I -O -B` and `-I -B -W error` with empty stderr and CUDA hidden; digests are sealed in `R4.json` and `R4_STANDALONE.json`. See `REPRODUCE.md`.

The CPU verifier checks recorded evidence; it does not perform neural inference. Model weights, binaries, raw dumps and logs are not distributed with this study.

## Limits

Results are paired descriptive measurements on three seeds (24017, 24043, 24089). Prompt pairs share almost their entire text, so 1,152 outcomes are not independent trials.

The 128-slot arms never faced a full table on this ladder (at most 76 distinct keys per prompt), so they say nothing about behavior beyond the observed loads. Serving prompts use 8K prefixes and exert little eviction pressure; decode wins cannot predict long-context accuracy.

Continuous pre-argmax pointer-span confidence is the next architectural lever; the frozen hard-count margin cannot provide it.
