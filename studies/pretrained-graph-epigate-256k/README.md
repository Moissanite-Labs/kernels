# Pretrained-backbone graph epistemic gate, 256K study

This directory holds the published release of a completed study that froze two pretrained language models, HuggingFaceTB/SmolLM2-360M and Qwen/Qwen2.5-0.5B, and tested whether a learned epistemic gate can protect a 32-slot graph memory on prompts up to 256K bytes.

The gate decides which extracted facts may be written, retained, retracted or overwritten. Everything needed to check the published numbers is here: canonical CSVs, the chronological seals, the reference source, a standalone CPU verifier and a mutation suite.

## Headline results

| Claim | Result |
| --- | --- |
| Historical poisoned 256K rescue, same extractor, new gate | 161/576 to 533/576 |
| Historical clean 256K, old gate to new gate | 541/576 to 535/576 |
| Intended decoys committed to the graph | 0 of 4,520 |
| SmolLM2 OOD AUROC (mean of 3 seeds) | 0.9700 |
| SmolLM2 conditional OOD false-write rate | 87/707 = 12.31% (ceiling was 10%) |
| SmolLM2 positive-contrast recall | 486/576 = 84.38% |
| SmolLM2 retraction F1 | 0.7580 |
| Qwen2.5-0.5B OOD AUROC | 0.9427 |
| Qwen2.5-0.5B exact octets | 357/576 |
| Qwen2.5-0.5B retraction F1 | 0.8164 |
| Learned-pointer 256K retrieval, clean and poisoned | 15/72 = 20.83% |
| First broken link attributed to the pointer | 215 of 216 |
| Full-KV prefill boundary on the RTX 3080 Laptop | 112,236 tokens pass, 112,237 fail |
| GATE allocated memory, 16K through 256K | flat at 824.73 MiB, 12,293 tok/s at 256K |
| Counterfactual prefix differences | 0 across 942 events and 240 cuts |
| Independent replay discrete differences | 0 |

The gate ranked novel assertions well and still made too many wrong write decisions at the locked cutoffs. The fully learned reader failed the retrieval target because it failed to extract facts, not because the gate vetoed them. Both failures are reported in REPORT.md with their denominators.

## What is shipped

- 27 canonical CSVs: splits, token audit, freeze receipts, validation grid, layer grid, metrics, matched octets, categories, cues, shared replay, decoys, end-to-end streams, first misses, extractor, edits, LM readouts, OOM search, serving, overhead, cuts, parity, live replay, pressure, stream parity, workers, chain.

- The chronological seals PREREGISTRATION.json, LOCK.json and TEST_OPEN.json, whose SHA-256 chain is quoted in REPORT.md.

- RAW_OMISSIONS_PROVENANCE.json recording the exact byte count, line count, row count and SHA-256 of every omitted file, with "weights": 0.

- INTERRUPTED.json, the receipt of the one interrupted worker attempt.

- Reference source: ledger47.cu, ledger47.py, design47.py, core47.py, cuts47.py, analysis47.py, derive47.py, paper47.py and the audit scripts.

- verify_study.py and mutate_study.py, pure standard library, no GPU, no third-party packages, no network, no sibling paths.

- R4_PARITY.json and MUTATIONS.json, the determinism and negative-control receipts, plus SHA256SUMS covering every shipped file.

## What is omitted and why

Raw event tapes (about 119 MB), build receipts, logs, the brief, per-clause dump CSVs (PREDICTIONS.csv, SHARED_OUTPUTS.csv, E2E_OUTPUTS.csv, PAIRS.csv, POOLED.csv) and every binary or weight file are omitted so the release stays under 2 MiB and ships zero weights.

Each omitted file is recorded with its digest in RAW_OMISSIONS_PROVENANCE.json, and the digests of the locked raw artifacts in LOCK.json cross-check against that record.

## Publication notes

Internal project codenames and host-specific paths were replaced with neutral descriptive tokens throughout file names, identifiers and prose before publication. All digests, counts, timestamps and numeric results are unchanged.

The chronological seal hash chain was recomputed over the published files, and REPORT.md quotes the published hashes. The historical comparison arm appears as method STUDY44 in SHARED.csv; it is the frozen gate of the earlier ComplexSpinor experiment on the same prompts.

## Verification

```bash
sha256sum -c --quiet SHA256SUMS
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
```

See REPRODUCE.md for the full determinism protocol and REPORT.md for the complete results with denominators and limitations.
