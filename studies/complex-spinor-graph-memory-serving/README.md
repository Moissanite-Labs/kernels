# Complex spinor graph memory and graphed serving

This study measures a complex-valued recurrent mixer with an online typed graph memory against Flash SDPA attention on one RTX 3080 Laptop GPU, at context length T = 8,192 byte tokens and batch sizes B = 1 to 128. Arms share one parameter count and one training budget: A (Flash SDPA), C (complex spinor pairs), C+G (C plus the graph cartridge), C-ckpt (checkpointed C), R (real diagonal) and H (hybrid).

The design, gates and decision rule were preregistered before any GPU work ran. Five of six gates pass as measured. G1 (graphed serving), G3 (typed graph retrieval), G4 (phase extrapolation), G5 (WikiText-2) and G6 (audit) pass; G2 (checkpointed training) fails on one of three seeds.

At B=128, C served 417,764.9 tokens/s against 5,951.4 for A, and C+G answered 2,304 of 2,304 held-out graph queries exactly against 31 of 2,304 for the scrambled-edge null. See REPORT.md for the full evidence, including every failed check and scope limit.

## Contents

- REPORT.md: full results, gate table, method notes, limits and the public release adaptation record.
- SERVING.svg: offline serving charts, no scripts required.
- PREREGISTRATION.json and PREREGISTRATION.sha256: the registered design, gates and decision rule, with the public-release pin.

- TRAIN.csv, DECODE.csv, DECODE_POOLED.csv, CAPACITY.csv, PHASE.csv, WIKITEXT.csv, RECALL.csv, WORKERS.csv: the primary measurement tables.
- VERDICTS.json, CORPUS.json, detectors.json, PREFIXES.json, WIKI_CLASSES.npz, MUTATIONS.json, R4.json, r4/: sealed derived artifacts and replay inputs.

- verify_audit.py, mutations.py, run_r4.py, reduce.py, replay.py, metrics.py: the CPU-only verification suite.
- prompts.py, stimuli.py, models.py, kernel_scan.py, fit.py, phase.py, graph.py, retrieval.py, wiki.py, wiki_features.py, serving.py, online.py, decode.py, limit.py, run_benchmark.py, check_corpus.py, plot.py, write_report.py: study source scripts.
- SHA256SUMS: seals for every file in this directory.

## Verify

Requires Python 3 with NumPy. No GPU, network, model weights or deep learning framework is needed.

```bash
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS
python3 -I -B verify_audit.py
python3 -I -B run_r4.py
python3 -I -B mutations.py
python3 -I -B reduce.py
sha256sum -c SHA256SUMS
```

verify_audit.py re-derives every gate, paired-seed calculation and pooled ratio from the shipped CSVs, and checks the detector provenance pins. It replays the Wiki trigger and the typed graph traversal on CPU from detectors.json, WIKI_CLASSES.npz and the deterministic stimulus generators.

run_r4.py repeats both verification scripts under three interpreter flag sets and requires byte-identical stdout. mutations.py runs 648 negative controls against the shipped predicates. reduce.py re-derives the pooled table and verdicts.

Raw worker logs, power traces, model weights and attempt receipts are not part of this bundle. REPORT.md documents what the shipped verifier recomputes, what remains recorded evidence, and the preregistration re-pin applied for public release. Tokens/J figures are board-level NVML measurements, not GPU-only.
