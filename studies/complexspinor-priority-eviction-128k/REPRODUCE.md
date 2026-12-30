# Reproducing this study

## CPU verification (no GPU needed)

Run from this directory with any Python 3. Both tools use only the standard library, never call CUDA, and never perform neural inference.

```
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS
```

`verify_study.py` recomputes every pooled serving rate (tok/s, us/step, delta us, tok/J, J/tok, board watts) from the per-seed rows in `SERVING.csv` and checks them against `POOLED.csv`.

This includes the 15/15 seed-batch and 5/5 pooled strict wins of each of the five readers against A-precast and the B=128 headline rates (FIFO-128 at 316,737.7 tok/s and 5,761.56 tok/J; MINMARG-32 at 51.98x tok/s and 75.60x tok/J versus A-precast).

Further checks cover the 16K/32K/64K/128K exact hit rates and the write accounting (18,047 exact facts, 53,678 prose writes, 30,456 FIFO-32 evictions and 0 FIFO-128 evictions at 128K), the 64K recoverable total (193 + 906 = 1,099 of 1,152), the paired gains and losses, and the first-missing-link attribution. Suite rows must sum to pooled rows and per-seed rows to suite rows.

They also cover the discrete margin collapse (per-seed distinct value sets identical at every length, every `MARGINS.csv` statistic recomputed from `HISTOGRAM.csv`) and the tail crossovers (1,152/1,152 at 64K and 128K).

Relation retention is checked at 128K with 32 slots (mentor 0.96%, partner 43.25%, friend 95.76%), along with the adversarial tests: 167/167 lower-margin hits updated and answered, 96/120 and 96/144 overflow retention at M=32 versus 120/120 and 144/144 at M=128, and 0 drift on 2,446 eligible 32-slot and 4,608 128-slot prompts.

The archived grids are checked exactly (7,581/7,680 and 7,573/7,680 hits, 10/10 G2, 22/22 G5, 240/240 exact cuts, 0 changes for all five readers), together with the fresh A-control replication (0/3,456 with 0 diffs).

Remaining checks cover prefill timing pooled from `TIMING.csv` into `PREFILL.csv` and the device-operation summary.

Parity checks cover serving (0 diffs in 335,520 bytes) and long replay (0 diffs in 283,115,520 positions per reader), worker teardown (9 workers, 0 live bytes, at most 2 MiB post-exit), board energy (103,545.407 J, 28.7626 Wh), and the validation lock (22 candidates, 13 eligible, the preregistered selection rule, chronology and receipts).

Full mode also verifies the sealed `SHA256SUMS` inventory, the `PREREGISTRATION.sha256` and `LOCK.sha256` seals, and WEIGHTS=0 hygiene (no weights, binaries, raw dumps, logs or cache directories, total under 2 MiB).

It also checks zero bare `assert` statements across all staged Python sources via the syntax tree, standard-library-only imports in the three tools, the `MUTATIONS.json` receipt, and the `R4.json` and `R4_STANDALONE.json` digests. It exits nonzero on any failure. The `--core` flag runs the data checks alone and is used only when collecting receipts before the manifest exists.

`mutate_study.py` first confirms the unmutated artifacts pass every data check, then injects 130 deterministic negative mutations into in-memory copies across 130 families.

The families cover serving pools and win flags, long-context hits and accounting, margin statistics and crossovers, relations, adversarial tests, archive grids and cuts, replication, parity, workers and energy, prefill, device operations, occupancy, the validation lock, decision flags, manifest attacks, seal attacks, hygiene rules and source scans.

The expected result is 130 attempted, 130 killed, 0 survivors. Working files are never modified; `--collect` rewrites `MUTATIONS.json` from a fresh campaign.

Both tools print byte-identical stdout under `-I -B`, `-I -O -B` and `-I -B -W error` with empty stderr and `CUDA_VISIBLE_DEVICES=""`. `run_r4.py --collect` records the digests in `R4.json` and `R4_STANDALONE.json`; `run_r4.py` re-exercises the sealed release and refuses drift.

## GPU re-execution

Full re-execution requires hardware and artifacts that are not distributed with this study:

- An NVIDIA GPU with a working CUDA toolchain (measurements were taken on an RTX 3080 Laptop, sm_86).
- The frozen core and router weight artifacts. Model weights are deliberately excluded from this repository.
- The pinned corpus and the prior-study inputs under `../prior-study/`, which `design.py`, `inference.py` and `register.py` reference read-only.
- The raw worker dumps that the original audit scripts read.

With those in place, `compile.sh` builds `nl5_priority.cu` into `build/nl5.so` with the CUDA compiler.

`worker.py` with the experiment modules (`models.py`, `fused.py`, `decode.py`, `retrieval.py`, `replay.py`, `serving.py`, `timing.py`, `ladder.py`, `archive.py`, `replicate.py`, `stress.py`, `validate.py` and the audit scripts) regenerates the evidence.

The source study's guarded host workflow scripts (`guard.sh`, `reproduce.sh`, `publish.sh`) are not distributed because they embed host-specific environment paths; `worker.py` records the guard contract they enforced.

The source study's rendering machinery (`chart.py`, `publication.py`, `rebuild.py`, `seal.py`) and its raw-evidence verifier pair are also not distributed: they render the report and figure from raw dumps that are not shipped, and the standalone `verify_study.py` and `mutate_study.py` replace them. `PRIORITY_EVICTION_128K.svg` and `REPORT.md` ship as final artifacts.

## Notes on the staged artifacts

The staged `PREREGISTRATION.json` is a sanitized public copy of the source study's sealed contract. Internal codenames were replaced with descriptive phrases and `PREREGISTRATION.sha256` was recomputed over the sanitized text.

The byte-exact original hashed to `aa6128fbd39051997eb639d2ff093db08ebc69d60e09d6937b93c85ef9962013`; that receipt is recorded inside the sanitized file, in `REPORT.md` and as the `plan` field of `LOCK.json`.

`LOCK.json` and `TEST_OPEN.json` ship byte-identical to the originals, so the lock receipt `2ed12e3af48f3a5c9a690531c84247b5d1440abea128e5a7141e5a9b7b705ca2` recorded in `TEST_OPEN.json` still verifies against `LOCK.sha256`.

`DEVICE_OPS.csv` (11,544 rows, about 4.4 MB of ordered per-operation device timings, SHA-256 `1dc7a49864b1e127e6670a67ec7f471bed174bc7d6a485824da6966a02c07507`) is omitted for size; `DEVICE_OPS_SUMMARY.csv` carries the compact exact per-arm, per-batch minimum, median and maximum operation counts and row totals, which the verifier checks against `SERVING.csv` and `POOLED.csv`.

Raw worker dumps, session logs, snapshots, inputs, weight files, the internal brief and the supplement are not distributed. `MUTATIONS.json`, `R4.json` and `R4_STANDALONE.json` describe the standalone suite staged here, not the larger raw-evidence campaign of the source study.
