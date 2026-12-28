# Can a language model stop after two passes?

This benchmark helps inference engineers measure how much time an early exit saves and how often it changes the next token. It also checks why four bit weights can improve perplexity while moving the output distribution further from the teacher.

Read the [measurements and limits](RESULTS.md) for the three experiments.

## Check the results on a CPU

Run `./replay.sh` from this directory with Python 3.12 or later. The script checks the manifest and repeats the analysis in three interpreter modes. It needs only the standard library. It rebuilds the tables from recorded losses, decisions, generated tokens and power samples. The original logits and weights stay out of the package.

## What the numbers mean

Perplexity (PPL) is the exponential of mean negative log probability assigned to the text. KL measures the mean divergence from the teacher in nats. Top 1 measures agreement on the first choice. Top 5 measures the fraction of the teacher's five choices in the other set.

Qwen2.5 1.5B Instruct predicts 4,096 tokens in eight separate contexts from `src/eval_corpus.txt`. Gemma 4 E2B it predicts 32 windows of 512 WikiText 2 test tokens. Each Gemma window starts with the beginning token. Both use 512 WikiText 2 validation targets for calibration. Gemma uses the text tower with one layer resident at a time.

Each projection gets a vector of input root mean squares from the dense model on validation text. Version 5 raises each entry to a power of 0.25 or 0.50. The lower validation loss selects one exponent for each model and scale layout.

The encoder multiplies each weight column by that factor before fitting the lookup table. We divide the existing random sign vector by the same factor. The decoder reads that vector once per input transform.

Version 4 uses the same search with no rescaling. Each weight matrix gets 16 fitted levels. A search from 17 starting scales minimises squared error after rounding. The row variant replaces the scale for every 64 weights with one per output row.

Both layouts share a ceiling of 4.35 bits per projection weight. Actual costs differ. The figures include scale storage and lookup data. They exclude the dense embeddings and other unchanged parameters.

The temperature fit minimises validation loss in inverse temperature. The matched comparison gives each test prediction the teacher's logit standard deviation. It needs the teacher at test time. The repair experiment restores the columns with the highest validation activation levels, rounded up to one percent of each projection. These diagnostics do not qualify for the speed or storage gates.

## Training and generation

All arms use a 4,096 token byte pair vocabulary fitted to WikiText 2 training text. Four transformer layers refine a width 512 query against causal keys and values computed from the input embeddings. All four passes share the same block. Earlier exits leave this memory intact. Each seed uses the same training batches across arms.

Arm A trains on the fourth pass only. B and C add earlier prediction losses and a penalty for large steps. After the first pass each step has a length limit of 0.012 times the previous step. C also projects the update onto the tangent plane and returns the state to the unit sphere. Strong damping can leave little work for later passes. The comparison does not separate the effects of the loss and the cap.

We fit a threshold on the length of the latest step at each of the first three passes. We select one checkpoint per rule to maximise passes saved on 4,096 validation predictions. The strict rule allows no flips there. The second allows 20. A flip means the early choice differs from the fourth pass. Live decode calls the vocabulary head once after deciding the depth.

The separate bound uses the largest observed step ratios at each depth. Starting from the current step length, multiply by each successive ratio and sum the resulting lengths through pass four. This bounds hidden state travel on those observations.

Multiplication by the output matrix spectral norm and the square root of two bounds a pairwise logit gap change in real arithmetic. A larger lead certifies the choice under those ratios. Neither the observed ratios nor a validation threshold guarantees future agreement.

Each timing includes 16 prompts of 64 tokens and 64 greedy completions per prompt. We compare 1,024 generated positions against the same seed's fixed run. Reported rates use three interleaved repetitions and the median within a seed. The summary gives the mean and sample standard deviation of the three seed results.

## Frozen Dory 2.0 4B

We fit residual ridge maps and a small neural network to 2,048 validation positions. The next 512 validation positions set two thresholds, each allowing two changes. The cosine rule compares the second and third states. The margin rule runs the output layers and tests the top two logits.

A rejected proposal restores the output layers' recurrent state and overwrites the speculative keys and values. The stress run uses the validation median cosine.

Live runs use three distinct prompts and 128 cached steps each. Every method consumes its own output. A separate replay forces the fixed decoder’s generated prefix to measure how feedback changes agreement.

We use the rank 256 map and all 14 output layers. A skipped pass copies the third pass keys and values into the fourth slot and leaves the fourth pass convolution and recurrent state unchanged.

A separate 512 target test feeds every policy identical WikiText 2 prefixes and lets each maintain its own cache. A further control forces an exit on alternating positions. It computes the fourth pass even on exits to repair the cache while keeping the bridge output.

We perturb only the attention cache, only the other recurrent state, or both. The comparison counts changes on the next 64 full passes against the repaired run.

## Repeat device measurements

Use a working copy. Set `PYTHON` to the device interpreter and `GPU_SMI` to the board management executable. Set `RESOURCE_GUARD_SCRIPT` if the resource guard is outside the executable search path. Set `DORY_ROOT` to the trusted local v4 LUT4 release.

Set `HF_HUB_CACHE` to the offline cache containing the model and dataset snapshots identified in `src/data.py`. Each stage checks for an idle board and 12 GiB of available host memory.

The device runs use PyTorch 2.15.0, CUDA 13.2, Transformers 5.24.0, Triton 3.9.0, tokenizers 0.23.3, safetensors 0.8.0, PyArrow 26.0.1 and NumPy 2.5.5. Install pynvml in that interpreter or point `NVML_MODULE` at the matching cached module. The build uses nvcc for compute capability 8.6 and a temporary directory for compiled code.

```sh
./stage.sh probe inputs
./stage.sh qwen all
./stage.sh gemma text
for arm in A B C; do
    for seed in 11 22 33; do
        ./stage.sh loops "$arm$seed" || exit 1
    done
done
./stage.sh bridge dory
```

The sampler targets 100 Hz. We integrate board power over synchronised wall time by the trapezoidal rule. Repeated sensor values and sampling gaps are possible. Each stage records the largest gap, peak board memory, live allocation after cleanup and memory after process exit.

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
