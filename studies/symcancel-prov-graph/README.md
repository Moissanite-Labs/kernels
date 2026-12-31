# Symmetry-Cancellation Provenance-Graph Adjudication

This study tests whether symmetry-cancellation operators can remove letter-position bias from a frozen encoder's classification of provenance-graph edges, and whether the resulting actions resolve multi-hop queries correctly at long context.

## What the graph stores

Every clause that proposes a fact appends an edge to an append-only graph. Each edge records the subject, relation, object, end offset, source text, and preceding clause. No gate or semantic label runs during ingest.

At query time, breadth-first search follows the relation sequence and collects candidate edges. A classifier labels each candidate as write, retract, or ignore. A replay engine then resolves the query by applying those actions in token order.

## The two operators

The cyclic operator (C3) scores each action by averaging centered log probabilities across three letter permutations. Any additive letter bias cancels exactly because each action visits every letter once.

The pairwise operator (K4) contrasts two competing edges across presentation order and label swap. Fixed letter differences and fixed position differences each cancel in the signed sum. Both operators reduce over exact rationals, so the cancellation is exact, not approximate.

Five arms compare these operators. S1 applies cyclic cancellation to every candidate. S1-UNBALANCED uses only the identity permutation row, with no cancellation. S2 shares S1 classifications but resolves the one competing key in each document by the pairwise contrast. S3 adds a pairwise tiebreak for equal-offset writes. The scrambled null rotates all entity names while keeping the query fixed.

## Result: partial fail

Three of four preregistered gates passed. The accuracy gate failed.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 (algebra and reproducibility) | Pass | Zero rational residual, 78/78 mutants killed, byte-identical output across three interpreter modes, zero prefix drift |
| G2 (document-frame accuracy) | Pass | S2 reached 72/72 isolated and 50/72 end-to-end, 36/36 correct flips, zero order flips, zero draft acceptances |
| G3 (short-task and long-context accuracy) | Fail | S1 scored 193/648 on short tasks (required above 500), 1/216 on edit-stress (required above 162), 56/72 at 512K (required at least 68) |
| G4 (null and resource) | Pass | Scrambled null 1/648, mean 512K latency 116.93 ms, peak memory 3,030.9 MiB flat across all five lengths, clean teardown |

## What worked

The pairwise operator achieved perfect isolated accuracy on the document-frame suite. All 72 competing-key pairs resolved correctly, with zero order flips under presentation reversal.

Peak allocated memory was exactly 3,178,189,824 bytes at every context length from 16K to 512K, with zero growth. The scrambled null scored 1/648, confirming the classifier is not guessing.

## What failed and why

The cyclic operator diluted true write signals on short tasks and out-of-distribution queries. On edit-stress, 345 of 418 edge-level disagreements between S1 and S1-UNBALANCED were cases where cyclic averaging classified an edge as nonbinding while the single-row classifier correctly identified a write.

The three-row average reduces signal magnitude by up to 3x when the model's preference is strong and position-correlated.

On out-of-distribution queries, S1 lost 47 cases to S1-UNBALANCED and gained 14, for a net of -33. In the 49 losing edges, the single-row margin averaged 1.393 while the cyclic margin averaged 0.633, a 6.18x ratio. The cancellation washes out strong signals along with bias.

On document-frame queries the opposite held: S1 gained 18 and lost 11, net +7, because the decoy drafts in that suite carry mostly letter-position bias that cancellation correctly removes.

The 22 document-frame cases where S2 dropped from isolated to end-to-end all share one cause. The pairwise contrast correctly identifies the target at the competing key, but upstream edges in the multi-hop chain are classified as nonbinding by the cyclic operator, so the chain resolves to none before reaching the competing key.

## Next step

A margin-confidence gate between the single-row and cyclic classifications would preserve strong signals while still canceling bias on weak ones. When the identity-row margin exceeds a threshold, trust the single-row classification. Below the threshold, apply cyclic cancellation.

The forensic data shows a clean separation: losing edges have single-row margins averaging 1.393, while gaining edges have margins averaging 0.404. A threshold near 1.0 would recover most losses without affecting gains. This adds no forward passes and no memory.

## Energy

Board-only NVML power at 5 ms polling. Board power includes all board activity, not chip-only power.

| Scope | Energy | Tokens | J/token | tokens/J |
| --- | ---: | ---: | ---: | ---: |
| Full run (271.9 s) | 20,858.96 J (5.794 Wh) | 162,201,601 | 0.000125 | 7,990 |
| 512K original (72 queries) | 670.80 J (0.186 Wh) | 37,748,736 | 0.0000178 | 56,275 |

Mean board power was 76.96 W over the full run and 79.67 W during 512K queries. Mean 512K latency was 116.93 ms per query.

## Verification

```sh
python3 -I -B verify.py
python3 -I -B mutate.py
sha256sum -c SHA256SUMS.txt
```

`verify.py` proves zero residual on all bias basis vectors over the rationals, exercises 405 exhaustive state-replay prefixes, and recomputes every published table from the shipped QUERIES.csv.

`mutate.py` kills 35/35 single-site mutants. Both produce byte-identical output under `-I -B`, `-I -O -B`, and `-I -B -W error`. Any Python 3.10 or later works; the scripts use only the standard library, load no weights, and make no network calls.

## Receipts

| File | Contents |
| --- | --- |
| `PREREGISTRATION.json` | Gates, arms, prompts, lengths, seeds, scoring protocol |
| `SUMMARY.json` | All group accuracies, document-frame statistics, peak memory, latencies |
| `VERDICT.json` | Gate outcomes |
| `GPU_TEARDOWN.json` | Worker exit record, memory teardown, encoder fingerprint |
| `TEST_OPEN.json` | Test-open seal |
| `R4_PARITY.json` | Three-mode interpreter parity record |
| `VERIFICATION.json` | CPU algebra and oracle verification record |
| `MUTATIONS.json` | Mutation kill record |
| `QUERIES.csv` | All 4,680 output rows with answers, hits, and timing |
| `NVML_SUMMARY.json` | Compact board-power and energy summary |
