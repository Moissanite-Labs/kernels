# Archived four bit inference measurements

The archived readings for 196 dense projections report reduced stored weights from 2,944.40 to 1,109.20 MiB. The speed gain depended on how the decoder submitted its work. Graph replay and eager execution gave different results on the same prompts.

[Benchmark](BENCHMARK.md) covers latency, power, next token prediction, layer fidelity, early exits and alignment. The two checkpoints serve different purposes. The smaller one runs end to end. The larger one supplies matrices for a streaming audit.

## Reproduce the analysis

Run `./reproduce_cpu.sh` from this directory. The script uses the standard library and the system checksum utility. It checks recorded arithmetic and published projection, generation, quality, storage, fidelity, exit and retrieval tables and spectrum summaries in three interpreter modes, then checks the manifest. It reads existing files and needs neither a device nor weights.

The replay integrates power samples over recorded intervals, checks numerical tolerances and token digests, recomputes crossovers and ranks, and reconstructs stopping decisions from per-position statistics. It cannot regenerate device measurements or validate the original logits without the checkpoints.

## Inspect the evidence

* `results/projections.csv` contains the full grid, including intermediate batches. The five numbered grids retain the underlying records.
* `results/decode.csv` pairs each run with the matching dense baseline. The quality files contain full precision scores.

* `results/blueprint.json` lists each sampled matrix, header counts, errors and storage costs.
* `results/clock_inputs.json` and `results/gauge.json` contain the stopping inputs, spectra and five alignment trials.
* `results/power/` contains time, watts and board memory. Energy covers the laptop GPU board alone and excludes CPU and RAM.

The source directory includes partial device measurement routines, kernels, reference loop and fitting code for inspection. The original guarded runner, meter, build instructions and host configuration were not captured; the checkpoint model IDs, revisions, and file hashes are not recorded. SMALL_CKPT_DIR and LARGE_CKPT_DIR identify local inputs in the code but cannot identify the historical weights. SM 86 refers to the kernel's intended compilation target, not a recovered GPU identification. GPU model identity and exact torch/CUDA/nvcc/driver versions and flags were not recorded. Consequently the device measurements cannot be rerun from this package. It is an archived measurement analysis only, not a reproducible device release. Recover the original runner and input/environment receipts before claiming device reproduction; do not infer them from another experiment.
