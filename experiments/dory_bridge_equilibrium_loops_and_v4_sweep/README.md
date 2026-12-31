# Can a language model stop before its fourth pass?

This benchmark lets inference engineers check whether an earlier pass can give the same next token at lower cost. It also tests four bit weights on Qwen and Gemma. The package contains source, predictions and power readings. It contains no model weights.

## Check the measurements

Run `./reproduce_cpu.sh` from this directory. The script checks file hashes and repeats the analysis in isolated Python, with optimisation and with warnings treated as errors. It needs NumPy and Python 3.12. Set `PYTHON` to choose the interpreter.

The replay reads saved scores, selects thresholds again on validation data and counts changed predictions on test data. It checks the bound on logit drift, sums the quality measurements and integrates the power samples. It does not repeat training or inference. See [the measurements](BENCHMARK.md) for the limits of each comparison.

## Repeat the device runs

Use a working copy because a run replaces results. The launcher expects the local resource guard, an idle RTX 3080 Laptop GPU and at least 12 GiB of available host memory. Set `RESOURCE_GUARD_SCRIPT` to the guard script if it lives elsewhere; if unset, the launcher runs directly. Each stage runs in a fresh guarded process.

```sh
./stage.sh loops A
./stage.sh loops B
./stage.sh loops C
./stage.sh bridge dory
./stage.sh qwen all
./stage.sh parity qwen
./stage.sh gemma text
python3 -I -B src/windows.py
```

The runs use the offline Hugging Face cache for WikiText 2 raw, Qwen2.5-1.5B-Instruct and google/gemma-4-E2B-it. The frozen probe imports the trusted local runtime from `$HOME/hf-releases/dory-2.0-4b-spheremap-v4-lut4`. Its weights stay in that directory. The small models live in memory only.

The measured environment used PyTorch 2.15.0 with CUDA 13.2, Transformers 5.24.0, Triton 3.9.0, tokenizers 0.23.3, safetensors 0.8.0, PyArrow 26.0.1 and NumPy 2.5.5. The native build uses nvcc for compute capability 8.6. The sampler uses the Python NVML binding, which reads power from the NVIDIA driver.

## Read the evidence

* `results/positions-*.json` holds per-position choices, losses and margins. The margin is the gap between the largest and second largest scores. A flip means that the chosen token changed relative to four passes.

* `results/loops-*.json` records training traces, the split and batch hashes, the fourth and eighth pass results and the exit rules. The GPU timing includes every decision to keep going.

* `results/dory.json` records the maps fitted to frozen states and the results after all 14 output layers.

* `results/windows.csv` gives each 512 target window and its change in mean loss from NF4. Negative values favour the row.

* `results/qwen.json` contains sums for each group of 64 targets, the validation interventions and repeated decode timings. `results/gemma.json` contains window totals and relative weight errors for the active projections.

* Each `.csv.gz` contains time in seconds, watts, temperature, clock event masks and memory in MiB. The matching `.nvml.json` and `.mib` files give the stage totals and board memory after process exit.


Power readings come from an uncontrolled laptop. They cover the GPU board and exclude the CPU and RAM. Temperature, fan speed and power limits can change between runs.
