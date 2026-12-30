# Complex spinor long-context scaling

This study measures how a complex-valued recurrent mixer scales against Flash SDPA attention on one RTX 3080 Laptop GPU, at context lengths T = 1024, 2048, 4096 and 8192 byte tokens. Four arms share one parameter count and one training budget: A (Flash SDPA), C (complex spinor pairs), R (real diagonal) and H (hybrid). Every arm was preregistered before any GPU work ran.

The headline result is negative and reported as measured: no all-metric crossover through T = 8,192. Gates G1 and G4 pass; G2, G3, G5 and G6 fail.

At T = 8,192 the complex arm C trains 1.65x faster than A (19.994 vs 32.898 ms/step) at 1.77x the board-level energy efficiency (6,111 vs 3,449 tok/J), with lower test loss (1.94695 vs 2.34370 nats/byte, 12/12 paired seed wins) and a 765x smaller cache (44,032 B vs 33,681,408 B).

A still leads on peak training memory and eager decode latency, and every dense core fails at distance-4,000 verbatim retrieval. See REPORT.md for the full evidence.

## Contents

- REPORT.md: full results, gate table, paired statistics and limits.
- SCALING.html: offline per-seed charts, no scripts required.
- PREREGISTRATION.json: the registered design, gates and decision rule.

- TRAIN_SCALING.csv, DECODE_SCALING.csv, WIKITEXT_NLL.csv, EXTRAPOLATION.csv, NEEDLE_RECALL.csv: the five primary measurement tables.
- VERDICTS.json, CPU_REPLAY.json, NVML.json, CORPUS.json, ENVIRONMENT.json, MUTATIONS.json, R4.json: sealed derived artifacts.

- verify_audit.py, mutations.py, crosscheck.py, reduce_results.py, run_r4.py: the CPU-only verification suite.
- kernel_scan.py, models.py, numerical.py, stimuli.py, run_benchmark.py, check_corpus.py, visualize.py, write_report.py: study source scripts.
- SHA256SUMS: seals for every file in this directory.

## Verify

Requires Python 3 with NumPy. No GPU, network or model weights are needed.

```bash
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS
python3 -I -B verify_audit.py
python3 -I -B run_r4.py
python3 -I -B mutations.py
python3 -I -B crosscheck.py
```

verify_audit.py re-derives every gate, paired sign test and crossover length from the five CSVs and recomputes the CPU reference recurrence for all 16 numerical cases. run_r4.py repeats the audit under three interpreter flag sets and requires byte-identical stdout. mutations.py runs the negative-control suite. crosscheck.py recomputes gates G2 to G6 from the CSVs alone.

Raw worker logs, power traces and device scan arrays are not part of this bundle. REPORT.md documents what the shipped verifier can and cannot recompute, and the preregistration re-pin applied for public release.
