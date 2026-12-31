# Does more prose help a packed Dory model match BF16?

This study tests two choices in calibrating Dory 2.0 4B SphereMap v4 LUT4. How many tokens should the fit use, and what happens when code replaces a quarter of the prose? The [scorecard](results/scorecard.md) gives the decision and the [audit](results/audit.json) retains the unrounded scores.

## Public checkpoints

The [live Deconv model](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv) is at commit `4a4e9c3292fbaea00ede16c0b4e8dda90fcde3ab`. Its `model.safetensors` is `2,949,579,424 B` with SHA-256 `56d8fee78a570a02758e66d3978837b986f4b8322e0fc94b54b28ec5b1fb0ef1`.

The [live baseline model](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4) is at commit `38d42c50c71f0a4b56bd292f5ecb4bbe04f9fb3c`. It has the same `2,949,579,424 B` size, an exact `0 B` delta.

The [M1 Max cross-validation directive](M1_MAX_CROSSVAL_DIRECTIVE.md) sets out three falsifiable checks for an Apple Silicon MLX and Metal peer team.

## Headline results

| Split | KL before to after | KL drop | Perplexity | Top-1 agreement |
|---|---:|---:|---:|---:|
| WikiText-2 | 0.05195 -> 0.03579 | -31.100% | 20.9537 < 21.0163 | 89.795% |
| GSM8K OOD | 0.03943 -> 0.02826 | -28.341% | 5.1321 | 94.043% |
| ARC-Challenge OOD | 0.03182 -> 0.02551 | -19.826% | 9.2530 < 9.3441 | 92.773% |

The deconvolved checkpoint won 24/24 windows against the original. The matched null, which shuffled the scale changes within each projection, won 0/24. A cold reload from disk gave `max_logit_diff = 0.0 / 0.0 / 0.0`.

Increasing the sample from 2K to 16K reduced KL on all three splits at both code ratios. In the prose condition alone, GSM8K KL fell from 0.031661 to 0.028367. Replacing a quarter of the larger prose sample with code moved it to 0.028166. Most of the GSM8K improvement in this comparison already appeared with the larger prose sample.

At 16K, the same substitution lowered ARC-Challenge KL by 0.000537 and increased WikiText-2 KL by 0.001786. The 50% code reference scored worse than the 25% fit on all three splits. These comparisons use the scales alone. The final norm brought WikiText-2 perplexity down from 21.307467 to 20.953713 for the selected mixture.

## What changes between fits

| Training targets | WikiText-2 only | 75% WikiText-2 and 25% code |
|---|---|---|
| 2,048 | 8 spaced windows | 6 shared prose windows and 2 code windows |
| 16,384 | P uses 64 spaced windows | M uses 48 shared prose windows and 16 code windows |

Each small sample draws one window from each of the corresponding large sample's eight blocks. That gives a comparison at fixed mix and another at fixed size.

The interaction in the audit subtracts the small change from the large change when code replaces prose. All effects are differences in forward KL, with negative values favoring the second condition. One sample per cell limits how well these differences predict results on other draws.

Two earlier measurements in [controls.json](controls.json) give context. The full 50% code fit uses the same 32 prose anchors and includes all 16 code windows used by M. The old adjacent 2K sample starts at training token 32768.

Nine of its token 8-grams occur in the full WikiText-2 test source and one occurs in the scored slice. That sample also changes spacing. It plays no part in fitting, selection or the matched contrasts.

## Data checks

The [manifest](results/corpus.json) identifies the training windows by source, offsets and hashes. The code windows come from the middle of long tool messages in separate training files. This sample can include logs and comments. Neither question dataset supplies training examples.

Before admitting a window, the sampler checks every eight-token sequence and every decoded 64-character substring against all three complete test sources. It also rejects repeated token 8-grams across admitted windows. [A second check](results/overlap.json) repeats the comparisons on the exact evaluation slices.

The 128 admitted windows comprise 80 prose and 48 coding examples. Of these, 16 prose and 16 coding examples are reserved for selection. The first 64 entries reproduce the original half-code sample hash. Indices into this common pool specify the other designs.

## Fitting and choosing a checkpoint

Each physical mixer projection uses the full multiband ridge grid. This fits a shared output multiplier and deviations for groups of 64 inputs. Eight folds choose a penalty by prediction error.

The fit combines all four visits to the recurrent layers and rounds the revised scales to FP16 before computing the next projection. The eight-window controls use the same grid with one window per fold. The original packed indices, quantization tables and executable kernels stay fixed.

For each 16K parent, the final norm is fitted on seven blocks and scored on the eighth, rotating through all blocks. The parent stays fixed for this step. The loss is forward KL plus 0.05 times the negative log likelihood of the observed tokens.

Three step sizes and three diagonal penalties give nine diagonal proposals. Each includes a scalar adjustment. Three pure scalars are scored separately. The selected proposal in each class is refitted on all eight blocks and rounded to the existing BF16 norm format.

The shortest distance between prose starts within either large fit is 1,791 tokens. The 16 reserved prose windows start between 256 and 1,025 tokens from a shared training start. Six directly follow a training window. All contexts reset and no token position is reused for selection, though nearby passages can share a topic.

The [preregistered rule](protocol.md) compares P, M and their diagonal variants on eight validation folds that neither fitting step saw. Each fold contains two windows per domain.

Lower mean KL across both domains selects the finalist within a family. Prose must then beat the mixed finalist on both domains to replace it. The [selection record](results/selection.json) precedes all student test scoring. Pure scalars and small fits are diagnostics.

| Arm | Prose KL | Code KL | Mean KL |
|---|---|---:|---:|
| P | 0.036081159 | 0.024150776 | 0.030115967 |
| P+N | 0.036138116 | 0.024226555 | 0.030182336 |
| M | 0.037533454 | 0.021399217 | 0.029466336 |
| M+N | 0.037504355 | 0.021338445 | 0.029421400 |

M+N won the mixed comparison. P beat it on prose and trailed it on code, so the rule retained M+N. The selected scalar for P was 0.98419362 and for M it was 0.98396194. Both diagonal proposals used these same scalar values with a penalty of 0.02. The mixed adjustment changed 3,071 of 3,072 final norm entries after rounding.

The null keeps the selected norm. A CPU generator seeded with 16005 permutes the floating point updates within each of 231 projections. The code checks sorted equality before folding. It also checks that applying each original update reproduces the candidate's stored scale exactly. The actual final norm key is `model.norm_f.weight`. All changes fit the existing tensor slots.

## Reading the measurements

Each split uses eight fresh contexts of 256 targets, with token 1 preceding each window. WikiText-2 raw test starts at token 180224. GSM8K main test starts at zero and joins questions with answers. ARC-Challenge test starts at zero and joins questions with choices.

The loader checks the file and token hashes in [prior.json](prior.json). The test forward KL uses the full BF16 teacher distribution. Perplexity uses the observed targets. Agreement counts equal argmax tokens. None of these measures establishes task accuracy.

For the continuation check, each model receives the same first 32 tokens after token 1 and generates 16 tokens independently. The layer 38 hook observes the output at zero-based index 37. Relative RMSE divides the norm of the error by the teacher norm on each pass. The new fits also record absolute RMSE. The final norm follows this hook, so its variants share the parent measurements.

Four decode pairs alternate order on four prompts. CUDA events bracket 64 steps after eight warmup steps. The change is the median of the four signed percentage changes in tokens per second.

A separate process polls NVML at about 100 Hz. Linear interpolation at the timed boundaries and trapezoidal integration give board joules. The summary pools energy and duration over the four trials per arm. It excludes loading, warmup, CPU, memory outside the GPU and display power.

Median paired decode speed changed by +0.0450% (36.862 vs 36.824 tok/s). The cold NVML run measured 71.758 W, 1.9466 J/tok, 0.5137 tok/J and 0.1384 Wh/256 tok. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Reproduction

Use a fresh copy of this directory with the offline text snapshots, the baseline packed model, the coding corpus and an SM 86 CUDA environment with `torch`, `safetensors`, `tokenizers` and `pyarrow`.

Set `DORY_BASELINE_DIR` to the baseline checkpoint, `DORY_CODE_CORPUS` to the coding parquet directory, `DORY_STAGE_DIR` to the staged Deconv directory, `NVML_MODULE` to a local `pynvml.py`, and optionally `HOST_RESOURCE_GUARD` to a GPU idle guard. Set `APROS_GATE` to a local copy of the prose gate when running `verify.sh` or `card.py`.

The native code needs nvcc and an SM 86 GPU. The trace needs about 26 GiB of temporary space in the directory named by `TMPDIR`. The run writes no weights. Its temporary files contain teacher activations. The Python and CUDA sources here cover the full experiment without imports from earlier experiments.

```bash
sha256sum -c SHA256SUMS
PYTHON=python3 bash tests.sh
bash run.sh results all
bash verify.sh results
```

The verification script rebuilds the manifest, replays the gate calculations and checks the energy integrals against the compressed samples. Use `bash verify.sh results` to refresh the packaged audit, report and checksums.

Source fingerprints cover both model trees. Every guarded stage must release all live allocations and leave less than 50 MiB on the device. Disk verification requires a separate eligible release. An in-memory round trip cannot satisfy that gate.

## Local release verification

Run the release pass separately after measurement. Start with fresh measurements in `results` and keep the teacher activations. The release command refuses an existing destination. Set `DORY_PROJECT_ROOT` to the directory holding the pre-calibration `weights.before` inventory so the inventory script can compare project-wide weight counts.

```bash
bash verify.sh results
bash run.sh results release
bash run.sh results cold
bash check_stage.sh
python3 -I -B audit.py results
python3 -I -B card.py results
bash verify.sh results
```

The release pass refits the locked arm from scratch and checks every projection decision and the final norm fit. It compares full logit hashes with the measured run. An anonymous file in RAM holds the complete shard for a byte comparison and a first reload through the original packed reader.

The staged shard retains the original header and offsets. After writing it, the program checks each tensor against either the source or the specified replacement. It imports the bundled runtime directly from the new directory and calls its packed loader on that directory. Every BF16 logit is compared as bytes and the largest absolute difference is recorded separately on each split.

The original comparison failed because Python tuples become lists when read back from JSON. The ridge records use tuples for `pair` and `etas`. The norm uses them for `steps` and `penalties`. The verifier now compares each field in its exact JSON representation. It rejects nonfinite values, missing fields and any change in a recorded number.

The parent reader handled all 9,216 output rows in the first value projection at once. The evaluation code split them into 8,192 and 1,024 rows. On the first four WikiText-2 contexts, this changed 256,527 BF16 values at that projection. The maximum absolute difference there was 0.0625. Matching the tile size alone restored identical final hidden states on the same inputs.

See the [probe output](results/tiling_probe.log) or run `bash run.sh results tiling_probe` to repeat it.

The staged reader uses the evaluation tile size for both checkpoints. The decoder pins the updated reader and weight digests. A fresh process checks both digests. It loads the staged runtime, the original checkpoint and the BF16 teacher separately. It repeats the full score and continuation checks, then runs four alternating decode pairs from disk. The shuffled control comes from the locked calibration run.

The final checks require at least 30%, 25% and 17% lower KL on WikiText-2, GSM8K and ARC-Challenge, respectively. WikiText-2 perplexity must also be at most 21.0163. These limits apply alongside the original checks on all eight windows per split, top-1 agreement and perplexity.

The [cold evaluation](results/cold.json) records the unrounded scores and logit hashes. The staged tests write their exact output, error streams and return codes under `results/test_cpu.*` and `results/verify_gpu.*`. The [file inventory](results/inventory.json) separates the project-wide totals from the files added by this experiment.

The final check requires zero weight files inside this directory and no change to the project-wide counts. It also requires matching checksums for both staged and deliverable bundles and a clean strict prose gate with duplicate checks.
