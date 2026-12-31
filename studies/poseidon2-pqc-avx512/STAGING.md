# Staging and reproduction

The primary deliverable is [REPORT.md](REPORT.md). This directory is a self-contained source and receipt bundle. No network access, CUDA device or external files are needed to build it.

## Review the recorded run

Run from this directory. Verify the original manifest before regenerating receipts.

```sh
sha256sum -c SHA256SUMS
export CUDA_VISIBLE_DEVICES=""
make all
python3 -I -B verify_exact.py > check.txt
cmp check.txt R4.txt
python3 -I -B audit.py libposeidon2_pqc.so | cmp - benchmarks/assembly.csv
python3 -I -B loop_counts.py | cmp - benchmarks/loops.csv
```

The measured build used GCC 16.2.1, GNU binutils 2.47 and Python 3.14.8. Use Linux x86-64 and a CPU with AVX-512F, DQ, BW, VL, IFMA, VNNI and VBMI2. The generated functions use the GCC extended assembly interface. There is no runtime ISA fallback. The audit is intentionally specific to the linked GCC output and may reject another toolchain's instruction selection.

Review any differences before extending the allowlists. Run `make clean` before building for another host.

## Reproduce or remeasure

- `./run_r4.sh` compares complete stdout across the three Python modes and writes the common bytes to `R4.txt` plus per-mode receipts to `benchmarks/parity.csv`. Build first. The verifier raises explicit exceptions on failure in all modes.
- `./sanitize.sh` runs the differential tests and full residue sweeps with GCC undefined-behavior instrumentation and compares their transcript with the release receipt.

Assembly instructions themselves are outside UBSan instrumentation.
- `./build_and_bench.sh` rebuilds and replaces local verification, assembly and timing receipts, the report and the manifest. Linux user-mode perf events for core cycles and retired instructions must be available. Counter failure, unequal enabled and running times or a CPU mismatch abort the benchmark.

The scripts never modify system settings.
- `time_native.py` selects a logical CPU from the least busy allowed sibling pair in a one-second sample. Set `PQC_BENCH_CPU=15` to repeat the recorded affinity. Direct invocation of `./poseidon2_pqc_bench` uses CPU 7 unless given a logical CPU number. Each execution measures a single logical CPU.

Keep verification separate from timing.
- `python3 -I -B results.py` rebuilds the summary CSVs and report from the raw receipts. It validates the full workload grid, all trial orders, counter coverage, normalization, R4 parity and recorded hashes.

Different native binaries require a new measurement.
- Optional parameter provenance check with a trusted checkout of [the pinned Plonky3 commit](https://github.com/Plonky3/Plonky3/commit/0d803737b681774186cd283b1fd2d8e493655c82) is `python3 -I -B params.py --export CHECKOUT | cmp - params.json`. This command runs the pinned upstream generator.

Normal checks use the local fixture and an independent constant generator.

## Contents

| Files | Purpose |
|---|---|
| `poseidon.c`, `poseidon.h`, `generate_pose.py`, `params.json` | Scalar specialization, AVX-512 kernels, lane packing, and binary compression. The generated include is recreated by Make |
| `poly.c`, `poly.h` | Full matrix products and inverse transforms. Call `poly_init()` once before using them |
| `round.c`, `round.h` | Rounding, hints, norm, combined pipelines and native exhaustive oracle |
| `params.py`, `pose_bounds.py`, `poly_check.py`, `round_check.py`, `verify_exact.py` | Independent integer oracles, closed interval proofs and differential tests |
| `audit.py`, `loop_counts.py` | Linked symbol inspection and fixed register schedule audit |
| `bench.c`, `time_native.py`, `results.py`, `*_notes.md` | Timing, hardware metadata, exact statistics and report inputs |
| `benchmarks/raw.csv`, `metrics.csv`, `ratios.csv` | All trial observations, normalized quartiles and exact ratios in the benchmarks directory |
| `benchmarks/host.json`, `assembly.csv`, `loops.csv`, `parity.csv` | Run metadata and checks in the benchmarks directory |

Stage the files listed by `SHA256SUMS` and the manifest itself. Leave out compiler products, the generated include, temporary checks, caches and session logs. The hashes of the measured executable, shared library and generated include are recorded in `benchmarks/host.json`. 

The compression convention takes two eight-word children, adds eight zero words only for width 24 and returns the first eight outputs. Use `bb24_p3` for the upstream default. `bb24` has a distinct 20-round constant stream. The checks establish local arithmetic and the stated assembly properties. A complete protocol binding and side-channel evaluation are outside this kernel suite.
