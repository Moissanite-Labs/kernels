# Reproducing this study

## CPU verification (no GPU needed)

Run from this directory with any Python 3. The verifier uses only the standard library, never calls CUDA, and never performs neural inference.

```
python3 -I -B verify_fused_nl5_cuda_kernel.py
python3 -I -B mutate_fused_nl5_cuda_kernel.py
sha256sum -c SHA256SUMS
```

`verify_fused_nl5_cuda_kernel.py` checks the sealed SHA-256 manifest, the preregistration seal, and CSV and JSON arithmetic consistency. It verifies the 15/15 serving win counts, speedup, memory and energy derivations, and zero parity counts.

Further checks cover the 2K/4K/8K/16K/32K accuracy sums, split SHA-256 distinctness, the 19,689-parameter kernel layout, and static source scans for hardcoded lexicons, name lists, or gold offsets. It exits nonzero on any failure.

`mutate_fused_nl5_cuda_kernel.py` copies this directory to a temporary location and injects 36 deterministic faults. The faults cover serving numbers, parity counts, split hashes, kernel offsets, source invariants, and manifest entries. It regenerates the manifest so the manifest check cannot mask semantic failures.

The script confirms the verifier rejects every mutation. Working files are never modified. The expected result is 36 attempted, 36 killed, 0 survivors.

Both tools print byte-identical stdout under `-I -B`, `-I -O -B` and `-I -B -W error`, with empty stderr. The digests are sealed in `R4.json`.

## GPU re-execution

Full re-execution requires hardware and artifacts that are not distributed with this study:

- An NVIDIA GPU with an sm_89 or newer CUDA toolchain (the measurements here were taken on an RTX 3080 Laptop, sm_86).
- The frozen core and router weight artifacts. Model weights are deliberately excluded from this repository.
- The WikiText-2 corpus matching the split pins in `SPLITS.csv`, and the prompt generators in `design.py` and `prose.py`.

With those in place, `compile.sh` builds `nl5.cu` into `build/nl5.so` with nvcc, `fused.py` loads it through ctypes, and `serving.py`, `streaming.py`, `calibration.py` and `precast.py` regenerate the serving, streaming, calibration and pre-cast evidence. `inference.py` expects the weight artifacts at the relative paths given in its `load` function.

## Notes on the staged artifacts

The staged `PREREGISTRATION.json` is a sanitized copy of the source study's sealed contract. Internal codenames were replaced with descriptive phrases and `PREREGISTRATION.sha256` was recomputed over the sanitized text; the byte-exact original seal remains with the source study.

`DEVICE_OPS.csv` (about 1.2 MB of ordered per-operation device timings) is omitted for size. `PROFILE.csv` and `ATEN.csv` carry the compact profile summaries, and `PRECAST.csv` carries the pre-cast diagnostic. Raw worker dumps and logs are not distributed.
