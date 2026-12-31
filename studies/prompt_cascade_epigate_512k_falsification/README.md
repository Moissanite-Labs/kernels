# Prompt-cascade epistemic gating at 512K: a falsification study

This directory is the published release of a completed study. The study
tested whether a frozen language model answering fixed questions can replace
a trained probe as the gate that decides which extracted facts enter a
512K-token graph memory, stay there, or get retracted.

It cannot. Both the trained probe and the prompt cascade failed on a fresh
out-of-distribution bank, and this release records the evidence, the failure
mechanism and the design consequence.

## Headline result

| Claim | OOD-37 | OOD-55 | OOD-58 |
| --- | --- | --- | --- |
| Exact operand extraction (SPAN-PTR-v2) | 99.88% | 99.76% | 100.0% |
| Trained probe, clean 512K retrieval (of 72) | 70 | 11 | 0 |
| Prompt cascade, clean 512K retrieval (of 72) | 1 | 6 | 0 |

The extractor proposes the right operands almost perfectly, yet both gates
fail to preserve them on fresh banks.

The prompt cascade also diverted 70.27% (1,872/2,664) of true current facts
into retraction decisions on the three main clause sets, because its
first-stage questions admitted about 71% of non-facts and the locked
thresholds had to compensate.

## Gate decisions

G0, G1b, G2b, G3, G4 and G5 pass on all three banks. G1a (held-clause
discrimination) and G2a (end-to-end retrieval) fail on all three banks. The
full criteria are in `GATE_CRITERIA.csv` and `GATES.csv`.

## Contents

- `REPORT.md`: full results, denominators, failure mechanism and limitations.

- `REPRODUCE.md`: portable verification commands and the omission record.

- `verify_study.py`: pure-stdlib verifier; recomputes every gate verdict from the shipped CSVs.

- `mutate_study.py`: mutation harness; 4,284 targeted faults, all rejected.

- `run_r4.py`: isolated three-mode parity runs over both scripts.

- `RAW_OMISSIONS_PROVENANCE.json`: every omitted source file with bytes and SHA-256.

- `SHA256SUMS`: manifest over all shipped files.

## Verification

```sh
export WEIGHTS=0 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
sha256sum -c SHA256SUMS
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
python3 -I -B run_r4.py
```

All four commands exit 0 with zero stderr. No GPU, network, third-party
package or model weight is needed. See `REPRODUCE.md` for what each command
checks and why some original files are omitted.
