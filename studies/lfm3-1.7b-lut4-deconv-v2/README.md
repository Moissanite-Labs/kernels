# Fitting four-bit scales in causal order

This experiment compares two ways to fit the scales of a packed language model. It lets kernel developers test how closely each fit reproduces the original model while keeping every packed index fixed.

The selected arm was M2, with two Jacobi passes. It changed the FP16 scales of all 153 linear projections. The packed four-bit indices and final normalisation stayed fixed. The checkpoint uses 1,304,068,752 bytes, with no increase in size or inference operations over the original four-bit model.

## How the fits differ

Each scale sets the size of a group of 64 weights. The fit uses the input seen by the compressed model and asks what the original weights would produce on that input. Ridge regression penalises large changes to the scales.

M2 uses the student inputs from a frozen first pass. GS1 commits one layer at a time and runs that layer again with its new scales. GS2 repeats the sweep. GS_block updates the input projections before fitting the output projections within a layer. A damped update takes a fraction of the proposed step.

The [plan](PROTOCOL.md) specifies the grid and promotion rules. Of 64 calibration windows, 48 fit the scales, eight tune the settings and eight select one arm. The [freeze](results/freeze.sha256) binds the settings, input hashes, code and selection scores before evaluation.

## Results

Wiki 2K uses eight windows of 256 targets. Wiki 16K uses 32 separate windows of 512 targets. GSM8K and ARC-Challenge each use eight windows of 256 targets. Calibration shared no token 8-gram or 64-character span with these windows or the prompts.

A is the original four-bit conversion. v1 also adjusts the final normalisation. KL measures how far the next-token probabilities move from the BF16 teacher, in nats per target. Lower is better. The gain in percentage points is 100 times the KL difference between v1 and the selected arm divided by A's KL. PPL is perplexity on the reference text.

| Split | A KL | v1 KL | Selected KL | Reduction from A | Gain over v1 (pp) | v1 PPL | Selected PPL | Wins vs A | Wins vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wiki 2K | 0.129376239 | 0.101188097 | 0.093935029 | 27.3939% | +5.6062 | 37.93458 | 38.17294 | 8/8 | 8/8 |
| Wiki 16K | 0.112889467 | 0.086890674 | 0.082183966 | 27.1996% | +4.1693 | 21.34933 | 21.36116 | 32/32 | 31/32 |
| GSM8K | 0.076908744 | 0.064831378 | 0.061388936 | 20.1795% | +4.4760 | 5.89918 | 5.94656 | 8/8 | 5/8 |
| ARC-C | 0.080685116 | 0.067998091 | 0.063131916 | 21.7552% | +6.0311 | 12.28857 | 12.33241 | 8/8 | 7/8 |

M2 matched the teacher distribution more closely on every split. Its perplexity on the reference text was slightly higher than v1 on all four. Selection used only KL.

The selected model matched all 16 greedy teacher tokens on 0/8 GSM8K prompts and 1/8 ARC-Challenge prompts. This checks agreement with the teacher. Answer accuracy and a single 16K context remain untested.

[Per-window comparisons](results/audit.json) count strict wins. The reflected control moves each scale equally far in the opposite direction from A. It beat A on 0/24 short windows and 0/32 longer windows. The reflection ratio divides the resulting KL increase by the absolute KL change of the fitted model. [Scale changes](results/drift.json) cover every layer.

| Arm | Hyper-validation KL | Selection KL | R Wiki 2K | R Wiki 16K | R GSM8K | R ARC-C |
|---|---:|---:|---:|---:|---:|---:|
| M2 | 0.078734504 | 0.073424283 | 3.29764 | 3.25777 | 3.42404 | 3.52282 |
| GS1 | 0.080619987 | 0.075918980 | 3.28338 | 3.28182 | 3.73583 | 3.44856 |
| GS2 | 0.080798487 | 0.075755025 | 3.36372 | 3.40327 | 3.77897 | 3.57473 |
| GS_block | 0.080486610 | 0.075371260 | 3.29571 | 3.24259 | 3.53868 | 3.44125 |

M2 had the lowest selection KL and the lowest test KL on each split. No sequential fit reached a reflection ratio of 3. The methods also differ in their initial scales and ridge penalties, so the comparison cannot isolate the effect of changing update order alone.

## Runtime

Three alternating pairs used a 64-token prefill, 16 warmup steps, a fresh prefill and 128 cached steps. The median paired rate was 100.3095% of A on one RTX 3080 Laptop GPU. The table gives medians and peak memory.

| Arm | tok/s | NVML W | J/token | tokens/J | Wh/run | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 60.032056 | 59.288854 | 0.987620 | 1.012535 | 0.035115 | 1813.1875 |
| BEST | 60.160401 | 58.045812 | 0.964851 | 1.036430 | 0.034306 | 1813.1875 |

`UNCONTROLLED_LAPTOP_NOT_CLAIMED` applies to all six runs. NVML sampled board power at about 100 Hz. Temperature, cooling, display load and dynamic power limits can affect the readings. These runs cannot establish an efficiency gain.

The [cold reload](results/reload.json) compared 176 blocks covering 22,528 targets. All logit hashes matched and the largest absolute difference was zero. The [paired measurements](results/parity.json) use the same Gaussian lookup kernel for both arms.

## Reproduce the checks

Use Python 3.12 with PyTorch 2.15.0+cu132, Transformers 5.24.0, Triton 3.9, tokenizers and safetensors. The measured environment used the native model implementation and reference convolution. A different device or kernel can change the last bits.

From this directory, verify the saved run and run the CPU tests in three modes. No checkpoint is needed for these checks.

```bash
export PYTHON_BIN="$(command -v python3)"
sha256sum -c SHA256SUMS
sha256sum -c results/freeze.sha256
for flags in "" "-O" "-W error"; do
    "$PYTHON_BIN" -I -B $flags test_invariants.py
done
```

## Repeat the experiment

Use a fresh copy. Keep only registration.sha256 and overlap.json in its results directory. Set LFM3_BASE_MODEL to the offline snapshot directory named for revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`. Set CORPUS_CACHE_DIR to the frozen input directory and WORK_CACHE_DIR to a separate empty directory outside the source tree.

The [input pins](pins.json) cover the teacher, A.safetensors and the A, S, N_scale and S+R files ending in .slots.safetensors. The [corpus record](results/overlap.json) fixes cal.json and data.json. M2_REFERENCE optionally points to the pinned second pass. Without it the runner rebuilds M2. PROCESS_RUNNER optionally supplies an executable that takes the Python script and its arguments.

With the frozen inputs available, run these commands on an idle CUDA device. The first command fits and freezes the choice. The second opens the test file, verifies the controls, measures the candidate and records the decision. All weights and temporary logits stay in the external directories.

```bash
bash run.sh calibrate
bash run.sh evaluate
bash run.sh verify
```

To rebuild missing inputs from matching local Parquet files, install pyarrow and use the commands below in place of the first two commands above. WIKI_TRAIN and CODE_DIR supply the training file and code shards. WIKI_TEST, MATH_TEST and ARC_TEST supply the three test files. The builder checks the hashes and offsets before writing the frozen data.

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PYTHON_BIN" -I -B inputs.py calibration
"$PYTHON_BIN" -I -B controls.py
bash run.sh calibrate
"$PYTHON_BIN" -I -B inputs.py evaluation
bash run.sh evaluate
```

The source tree contains no model weights. The optional staging script requires a passing decision and a new external RELEASE_DIR. It copies the model, loader and receipts locally. It makes no network calls.
