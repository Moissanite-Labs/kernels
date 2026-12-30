# Reproducing this study

## CPU verification (no GPU needed)

Run from this directory with any Python 3. Both tools use only the standard library, never call CUDA, and never perform neural inference.

```
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS
```

`verify_study.py` recomputes every pooled serving rate (tok/s, us/step, delta us, tok/J, J/tok) from the per-seed rows in `SERVING.csv` and checks them against `POOLED.csv`. It verifies the 15/15 pooled strict wins of NL5-precast against both A and A-precast, the 3/3 per-seed strict wins at all five batch sizes, the B=1 and B=128 headline rates, and the 64.55x tok/s and 83.41x tok/J ratios at B=128.

Further checks cover the matched BF16 pre-cast parity (0 differences across 67,104 bytes for NL5-precast and cal2-precast, 0/15 hidden, logit and cache mismatches) and the honest FP32 divergence (1,761 NL5 and 1,929 cal2 greedy bytes out of 22,368).

They also cover the controlled 2x3 calibration lock (cal2 at 1,115 multi-hop hits against the required 1,118, 0/10 cells on both archived grids, original NL5 at 10/10 on both) and the 16K/32K/64K streaming accuracy.

The 64K FIFO attribution is checked exactly: 193 + 906 = 1,099 of 1,152 recoverable, 6,302 evictions, 17,990/18,432 exact facts, 1,152/1,152 exact questions, 0 evictions for cal2 across 75,497,472 compared positions.

Remaining checks cover the split hash provenance and the worker teardown receipts (0 live bytes, at most 2 MiB post-exit, all 11 workers).

Full mode also verifies the sealed `SHA256SUMS` inventory, the `PREREGISTRATION.sha256` and `LOCK.sha256` seals, and WEIGHTS=0 hygiene (no weights, binaries, raw dumps, logs or cache directories, total under 2 MiB).

It also checks zero bare `assert` statements across all staged Python sources via the syntax tree, and standard-library-only imports in both tools. It exits nonzero on any failure. The `--core` flag runs the data checks alone and is used only when collecting receipts before the manifest exists.

`mutate_study.py` first confirms the unmutated artifacts pass every data check, then injects 64 deterministic negative mutations into in-memory copies.

The families cover serving pools, parity diffs, FP32 divergence, the calibration lock, 64K FIFO counts, eviction totals, worker teardown, manifest and seal integrity, hygiene rules, and source scans. The expected result is 64 attempted, 64 killed, 0 survivors. Working files are never modified; `--collect` rewrites `MUTATIONS.json` from a fresh campaign.

Both tools print byte-identical stdout under `-I -B`, `-I -O -B` and `-I -B -W error`, with empty stderr. `run_r4.py --collect` records the digests in `R4.json`; `run_r4.py` re-exercises the sealed release and refuses drift. `seal.py` regenerates `SHA256SUMS`.

## GPU re-execution

Full re-execution requires hardware and artifacts that are not distributed with this study:

- An NVIDIA GPU with a working CUDA toolchain (the measurements here were taken on an RTX 3080 Laptop, sm_86).
- The frozen core and router weight artifacts. Model weights are deliberately excluded from this repository.
- The WikiText-2 corpus matching the split pins in `SPLITS.csv`, and the raw worker dumps that the original audit scripts read.

With those in place, `compile.sh` builds `nl5.cu` into `build/nl5.so` with nvcc, `reproduce.sh` drives the original guarded workflow, and `serving.py`, `streaming.py`, `fit.py`, `precast.py` and `sensitivity.py` regenerate the serving, streaming, calibration and precision evidence.

The staged `publication.py`, `chart.py`, `rebuild.py`, `register.py`, `worker.py` and `guard.sh` are the source study's release machinery, preserved after sanitization; they reference raw evidence that is not distributed and are not part of the standalone verification path.

## Notes on the staged artifacts

The staged `PREREGISTRATION.json` and `LOCK.json` are sanitized public copies of the source study's sealed contract and decision record. Internal codenames were replaced with descriptive phrases and raw dump path prefixes were removed; `PREREGISTRATION.sha256` and `LOCK.sha256` were recomputed over the sanitized text.

The byte-exact originals hashed to `82d24569311103d126368043d83bd7e5dd6ab301dc2cf44a9c914858b9bb8b98` (plan) and `696350f619babc4cc8ac51fbc049ee3724848c85f4034386c643f436b91a0169` (decision), and both receipts are recorded inside the sanitized files and in `TEST_OPEN.json`.

`DEVICE_OPS.csv` (about 3 MB of ordered per-operation device timings) is omitted for size; `DEVICE_OPS_SUMMARY.csv` carries the compact per-arm operation counts. `FP32_ROWS.csv` (about 40 KB) is included.

Raw worker dumps, session logs, snapshots, inputs and weight files are not distributed. `MUTATIONS.json` and `R4.json` describe the standalone suite staged here, not the larger raw-evidence campaign of the source study.
