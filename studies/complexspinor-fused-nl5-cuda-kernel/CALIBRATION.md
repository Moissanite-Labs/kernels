# Exploratory calibration of the NL5 router

This note covers the NL5-cal arm, an exploratory calibration of the router head. It is not gate-qualified. The gate-qualified configuration remains the original NL5 head with the fused kernel.

## Why a calibration was tried

On WikiText-2 test positions the original NL5 head made 664 spurious writes and 61 queries across 1,572,864 sampled positions, with 0 byte overrides. Spurious writes consume memory table slots that could hold real facts. At 32K the original head also evicted 106 keys in 50 prompts under FIFO pressure, which cost long-horizon answers.

A first calibration (LF) placed raw train fragments and a newline separator before synthetic clauses. Its poor long-result exposed a possible separator shortcut, so a follow-up recipe replaced the fragments with ordinary train sentences and diversified names on half the episodes using title-case train words.

## Recipe

Both calibrations started from the same archived head per seed and used 1,024 FP32 AdamW updates, each with 96 positive and 32 negative clauses. Only the last iterate was scored. Both use no-action labels and other roles for WikiText negatives. No validation or test bytes entered either fit. Distinct SHA-256 pins establish split identity; common phrases can recur across splits.

The follow-up bundles two changes at once: negative example sentences and title-case name diversification. Because both changed together, the effect of negative examples alone cannot be isolated from this run. The follow-up is also exploratory because the LF long results were already known when it was designed.

## Results

| Measure | NL5 | NL5-cal |
| --- | --- | --- |
| WikiText-2 spurious writes | 664 | 1 |
| WikiText-2 queries | 61 | 0 |
| Off-gold writes (4K/8K) | 12,654 | 38 |
| 32K FIFO evictions | 106 | 0 |
| 16K four-hop reader | 1,093/1,152 (94.88%) | 1,115/1,152 (96.79%) |
| 32K four-hop reader | 1,058/1,152 (91.84%) | 1,104/1,152 (95.83%) |
| 32K four-hop cell | 163/192 | 186/192 (96.88%) |
| 2K/4K grid | 10/10 (98.71%) | 10/10 (97.54%) |
| 4K/8K grid | 10/10 (98.61%) | 9/10 (97.38% pooled) |
| 8K passive cell | 757/768 | 690/768 |

At 16K, NL5-cal cut filler writes from 5,886 to 18 and gained 47 answers while losing 25. At 32K, writes fell from 12,961 to 48. Of 48 misses attributed to FIFO pressure, NL5-cal recovered 45. Calibration also changes detection, so the net answer gain cannot all be attributed to eviction prevention.

## The missed floor

The 8K passive cell finished at 690 of 768, two answers below the required 692 per-cell floor. The pooled 4K/8K percentage (97.38%) exceeds 90%, but the per-cell minimum is the gate, so the 4K/8K grid passes 9 of 10 cells and gate G2 fails for this arm. The 2K/4K grid passes 10 of 10 at 97.54%.

Each head preserved exactly 768 of 768 phase rollouts on WikiText-2, with A at 0/768. Until a first error every phase byte is below 32 and cannot form an alphabetic operand, so both calibrations share the core's verified trajectory.

## Provenance

Fit provenance, per-seed digests and the frozen-core checks are in `CALIBRATION.csv`. The core parameters were identical before and after every fit, with zero core gradients. Split pins are in `SPLITS.csv`: train `2e07fe93...`, validation `93abc2e0...`, test `430983e5...` (full digests in the file).
