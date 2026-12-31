# ComplexSpinor epistemic polarity falsification through 256K

This is a rigorously verified negative result for a frozen 2,240,256-parameter byte-level ComplexSpinor clause-state reader. It tests whether hidden states can block unseen denials, suppositions, attributions, counterfactuals and retractions during long-context retrieval. They did not provide generalizable OOD epistemic immunity.

## Headline falsification

SPANCONF-32 retained clean accuracy of 95.31% at 16K and 32K, 95.40% at 64K, 95.57% at 128K and 93.92% at 256K. The key-poisoned EPIGATE-SPAN-32 results were 25.95%, 26.82%, 26.13% and 27.95% at 16K, 64K, 128K and 256K. At 256K, the clean and poisoned counts were 541/576 and 161/576.

The gate committed 4,520/4,520 exactly extracted decoys. Every one of the 2,755/2,755 clean-correct exposed answers was lost. The 256K multi-hop result fell from 310/336 clean to 94/336 poisoned.

Selected-head OOD AUROC ranged from 0.6283 to 0.7658. The clause-length control scored 0.7073, so ranking alone did not establish semantic understanding. Oracle-threshold OOD false-write lower bounds ranged from 63.02% to 80.54%, far above the registered 15% limit.

The learned gate succeeded on 0/288 trials for each retraction cue and had no delete action. It lost 0 of 11,520 archived prompts and produced 0 discrete CUDA differences. At B=128 it delivered 342,537 tok/s, 57.26x A-precast throughput and 78.23x A-precast tokens per joule, with 15/15 individual and 5/5 pooled strict wins.

## Interpretation

The proposed immunity is falsified for these representations, readouts and thresholds. This is not proof that every possible ComplexSpinor readout is lexical. It does show that above-chance ranking and a frozen clause gate are insufficient protection for untrusted prose.

Larger semantic backbones and decoupled write/retract authorization are motivated by this failure, not validated by it. Parsing a correct key, authorizing a write and authorizing a retraction should fail independently.

## Evidence and verification

The directory includes the study scripts, CUDA source, figure, compact CSV and JSON evidence, `REPORT.md`, `REPRODUCE.md`, and deterministic device-operation summaries. `verify_study.py` and `mutate_study.py` use only the Python standard library and require no GPU.

The standalone mutation campaign attempts 613 faults and kills 613, with 0 survivors. Both tools pass three isolated interpreter modes with exit 0, empty stderr and byte-identical stdout. `SHA256SUMS`, `MUTATIONS.json` and `R4.json` seal the released evidence and receipts.

WEIGHTS=0. Raw captures, logs, binaries and model weights are omitted. The payload is below 2 MiB. `RAW_OMISSIONS_PROVENANCE.json` pins the omitted device trace at 8,076 rows with its exact SHA-256 and records the compact summary hash.

## Limits

Three paired seeds and repeated frames limit extrapolation, and pooled prompt counts are not independent linguistic samples. G0 remains incomplete because width-1 and width-3 masked-skeleton checks expose shared sentence patterns. The sensitivity analysis reaches the same negative conclusion without changing the locked operating points.

The CPU tools verify recorded evidence and derived metrics. They do not retrain the model, rerun physical power measurements or reconstruct the omitted raw captures. See `REPRODUCE.md` for commands and the full GPU evidence boundary.
