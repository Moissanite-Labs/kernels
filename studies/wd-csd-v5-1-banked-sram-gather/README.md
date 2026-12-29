# WD-CSD v5.1 sparse gather on sm_86

This study tests how the placement of keys and values in shared memory affects sparse attention. It gives kernel developers a way to compare four layouts on the same selected rows and to measure the cost of changing tile size.

The baseline stages rows in order. The alternatives add one padding word, flip selected column bits with XOR, or rotate each 32 word segment with Bronze Dial (23,31). A fifth treatment sizes tiles for this rotation using a capacity rule derived from the Paper 7 companion analysis. All five read the same compact union and respect each head's activity mask.

[Findings](FINDINGS.md) gives the timing comparisons, crossover and power readings. [Methods](REPORT.md) derives the memory budget, describes the tests and states the limits of the proof.

## Replay

Run from the study directory. The first check needs only the standard library and reads the recorded data. It checks worklists, bank counts, tile widths, paired statistics and energy arithmetic in three interpreter modes.

```sh
./bench/check.sh
```

For fresh measurements on the original host, use the guarded script below. It requires the project resource guard, version 4.37.1 of the proof toolchain and the isolated numerical environment. Package versions and device properties are in `results/hardware.json`. The script expects its private build directory to be absent.

```sh
./bench/reproduce.sh
```

The script checks proofs while the device is idle, removes the proof build, then compiles and runs the benchmark. It writes a new sibling directory and leaves the recorded measurements in place. Timing and board readings vary between runs.

## Evidence

| File under results | Contents |
|---|---|
| sources.json | Input files, content digests and pruning counts |
| hardware.json | Device, toolchain, source digests and launch settings |
| gathers.csv | Worklist digest, exact payload checks and word count |
| timings.csv | Event batches, trial order and output errors |
| error_witnesses.json | Repeated observations at the two largest errors |
| occupancy.csv | Resource use and maximum resident blocks |
| banks.csv | Per warp requests and extra bank passes |
| latency.csv | Quartiles and median time per treatment |
| paired.csv | Paired differences, ratios, exact probabilities and decisions |
| crossover.csv | Outcomes across seven input lists for each shape and scan |
| energy.csv | Integrated board energy and query counts |
| mode_checks.json | Replay counts, maximum errors and evidence digests |

The hardware evidence covers one 8 GiB laptop device. The timed work starts after pruning and excludes the rest of a decoder. N0 covers the mathematical checks and N1 covers the standalone measurements.
