# Four bit inference on a laptop GPU

Packing 196 dense projections reduced stored weights from 2,944.40 to 1,109.20 MiB. The speed gain depended on how the decoder submitted its work. Graph replay and eager execution gave different results on the same prompts.

[Benchmark](BENCHMARK.md) covers latency, power, next token prediction, layer fidelity, early exits and alignment. The two checkpoints serve different purposes. The smaller one runs end to end. The larger one supplies matrices for a streaming audit.

## Reproduce the analysis

Run `./reproduce_cpu.sh` from this directory. The script uses the standard library and the system checksum utility. It verifies the measurements in three interpreter modes, then checks the manifest. It reads existing files and needs neither a device nor weights.

The replay integrates power samples over recorded intervals, checks numerical tolerances and token digests, recomputes crossovers and ranks, and reconstructs stopping decisions from per-position statistics. It cannot regenerate device measurements or validate the original logits without the checkpoints.

## Inspect the evidence

* `results/projections.csv` contains the full grid, including intermediate batches. The five numbered grids retain the underlying records.
* `results/decode.csv` pairs each run with the matching dense baseline. The quality files contain full precision scores.

* `results/blueprint.json` lists each sampled matrix, header counts, errors and storage costs.
* `results/clock_inputs.json` and `results/gauge.json` contain the stopping inputs, spectra and five alignment trials.
* `results/power/` contains time, watts and board memory. Energy covers the laptop GPU board alone and excludes CPU and RAM.

The source directory includes the kernels, reference loop, fitting code and measurement routines. The device routines expect an external guarded runner, a power meter and read-only cache locations. Set SMALL_CKPT_DIR and LARGE_CKPT_DIR to those checkpoint locations before running them. The package omits host configuration, compiled objects, checkpoints and generated token sequences.
