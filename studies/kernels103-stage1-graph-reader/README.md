# kernels #103 Stage 1 graph-reader benchmark

This study reports a controlled short-context experiment on one laptop GPU (RTX 3080). Eight reader arms were trained from scratch across three seeds, producing 8,064 predictions over fresh synthetic streams and a frozen historical bank from #102.

**Verdict: PARTIAL_DIAGNOSTIC_WIN. Stop at Stage 1.** Typed spans improved binding over the byte pointer baseline (Arm 1: 69 answers and 63 intact paths in 648 fresh cases, against 11 and 10 for Arm 0). The gain did not transfer to the historical bank (0/360). No candidate passed any policy gate in any of the 12 seed-by-length groups. No longer stage was launched.

## Headline results

| Arm | Fresh /648 | 102 /360 | Time vs Arm 0 | Peak MiB | Board J/hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 byte pointer | 11/10 | 0/0 | 1.00x | 18.64 | 60.80 |
| 1 typed spans | 69/63 | 0/0 | 1.44x | 20.01 | 13.11 |
| 2 bytes + local attention | 26/26 | 4/4 | 1.06x | 18.64 | 24.34 |
| 3a spans + local attention | 31/31 | 3/3 | 1.54x | 20.01 | 28.85 |
| 3b plus graph feedback | 14/14 | 0/0 | 8.85x | 19.99 | 347.14 |
| A full attention + graph | 56/51 | 0/0 | 1.60x | 301.89 | 27.74 |
| B recurrence only | 96/NA | 51/NA | 0.51x | 18.67 | 3.47 |
| Whole-word pooling | 0/0 | 0/0 | 1.44x | 20.01 | NA |

Each cell gives correct answers / strict intact chains. B matched only empty strings and has no graph or live deletion credit.

No candidate passed policy in even one of the 12 groups (0/12 policy passes). Both 3a and 3b scored 0/144 strict delayed hits. All eight arms passed the 1 GiB memory cap in 12/12 groups. Every graph reader failed all three 80% thresholds (exact write recall, live corrections, live deletions) in 12/12 groups.

## Energy

Board-only NVML serving energy was **3.09145 Wh** (26.97 W average over 412.6 seconds of timed serving, excluding training). This is board-level only. Whole-system energy was not measured. No external counter was configured. System energy remains null and fails every group. Warm-up, training, replay, file writes and gaps between cases are outside the power trace.

GPU teardown reported 0 allocated and 0 reserved bytes. No weight files were retained (WEIGHTS=0).

## Contents

- `STAGE1_GPU_BENCHMARK_REPORT.md` for the full report with all gate cells, failure analysis and replay tables
- `stage1_harness/` for the sealed benchmark code, protocol and CPU verification suites
- `stage1_gpu_run/` for the raw run evidence: per-seed per-arm summaries, compressed prediction logs, audit JSONs, derived CSVs and reproduction scripts
- `SHA256SUMS` covering every file in this directory

## Reproduction

All analysis runs on CPU. From this directory:

```sh
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --check --strict --quiet SHA256SUMS
```

From `stage1_harness/`:

```sh
sha256sum --check --strict --quiet SHA256SUMS
python3 -I -B verify_stage1_harness.py tokenizer hygiene ledger stimuli factorial parity promotion evidence
python3 -I -B diagnostic_replay.py | diff -u fixtures/replay102.json -
python3 -I -B benchmark_gen.py | diff -u fixtures/splits.json -
python3 -I -B run_r4.py | diff -u R4_PARITY.json -
```

From `stage1_gpu_run/`:

```sh
sha256sum --check --strict --quiet SHA256SUMS
python3 -I -B audit.py
python3 -I -B tables.py
python3 -I -B diagnostics.py
python3 -I -B pairs.py
python3 -I -B validate.py
```

See `stage1_harness/PROTOCOL.md` for the full run card, predeclared thresholds and stopping rules. See `stage1_gpu_run/README.md` for the evidence file inventory and field definitions.
