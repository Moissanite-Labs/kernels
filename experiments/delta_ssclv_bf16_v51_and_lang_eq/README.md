# When does skipping a pass save work?

These experiments measure what a looped language model can skip on an 8 GiB laptop GPU. Inference engineers can replay the comparisons on a CPU, including every decision about accuracy, speed and energy.

The decoder kept every token and cache intact, but it discarded too much of each draft. The four-bit fit agreed with the teacher more often and assigned less probability to the text than v4. Letting a model stop early beat four passes, yet training it for two passes gave better predictions at a lower cost. [Results](RESULTS.md) gives the paired measurements.

## Check the results

Run `./reproduce_cpu.sh` with Python 3.12 or newer and GNU core utilities. It checks the file hashes, then runs the analysis in isolated, optimised and warnings-as-errors modes. Each run must reproduce `results/summary.json`, `results/pareto.svg` and the results page byte for byte. The script prints the summary on success.

The replay integrates the power traces over each timed interval, checks accepted prefixes against emitted tokens and compares final cache hashes. It recomputes quality scores, validation choices and pass criteria. It needs no network access or weights. It cannot recover the original cache bytes or regenerate model scores.

## Exact decoding

The decoder uses delta-pass verification (SSCLV). The first 14 layers run once per input. The next 24 share weights across four passes, each with its own history. The last 14 layers and a vocabulary projection produce the answer. The independence test clears the histories of later passes after one token, holds the next input fixed and compares the early states and histories.

The draft stops after two or three passes. A small prediction head reads the saved state directly, skipping all 14 output layers. Each head learns from the teacher's 32 highest scores and first choice on 32,768 validation positions. A further 1,024 positions select the training epoch. Neither set contains the test prompts.

Each head maps the normalised state through 1,024 hidden units to 4,096 candidate tokens drawn from the teacher's training predictions. A token outside the list forces a correction. The setting `24` means two draft passes and a block of four input positions. A block of width W proposes W minus one tokens. A full match earns one bonus token.

The verifier starts from the saved states. It runs only the remaining passes and the output layers, once per block. The decoder keeps copies of the convolution and recurrent states at each position. It restores the accepted prefix, clears unused attention slots and uses fixed decoding for a short remainder. Final hashes include all four stores and unused capacity.

The BF16 kernel reuses a weight row across the block. The order of floating-point additions matters. The down projection uses 32 lanes per row. The up projection uses consecutive 16-column tiles on a tensor core. The state update sums 512 columns at a time in 16 lanes. Drafting and fixed decoding retain the original single-token calls.

The first projection test uses the same reduction for all shapes. A second matches each shape to its scalar implementation. The order probe uses two cancelling powers of two and a unit term to identify which additions happen first. Agreement on these inputs leaves open whether an untested input can round differently.

Each prompt starts with token 1 and 32 test tokens. Timing begins on the last prompt token, after processing the first 32 positions. Standard prompts start at offsets 512, 1024 and 1536. Fresh prompts start at 143360, 147456 and 151296. Each run emits 128 tokens. Each round pools time and energy over three prompts before comparing rates.

## SphereMap four-bit weights

The earlier test starts at offset 98304. We rank its 2,048 positions by how little probability the model assigned to the actual next token. We also restore the v4 matrices of one layer at a time, keeping the earlier fit everywhere else. These changes interact, so adding them would misstate the effect of restoring several layers together.

The new fit uses 4,096 validation positions starting at offset 4096. For each input channel it measures the root mean square activation. One variant weights every token equally. The other divides each token's loss by the mean loss, squares the ratio, clips it to [0.25, 16] and normalises the weights to mean one. The teacher temperature comes from this split.

This estimates the diagonal of a weighted second moment. It gives surprising targets more influence without estimating a full Fisher matrix. The converter floors each channel relative to the layer mean, raises it to the chosen exponent and folds the inverse scale into the signed transform. The protected matrices stay fixed.

A separate 1,024 validation positions at offset 8192 select the recipe. Each weighting uses four exponents and four floors. Its best setting also runs with half the exponent in the output layers. Selection minimises the number of missed comparisons against v4. Ties go to the lowest sum of both log perplexities and KL minus the fraction of matching first choices.

The selected recipe and both controls use separate temperatures fitted on validation. The fresh test starts at offset 180224. Each of eight 256-token windows starts with token 1. KL measures how far the compressed distribution departs from the teacher. Top-1 counts identical first choices. Perplexity (PPL) scores the observed text. Lower is better for KL and PPL.

## Adaptive depth

A byte-pair tokenizer learns 4,096 symbols from the WikiText-2 training text. All three arms use the same shuffled 128-token blocks, tied embeddings, causal attention and shared feed-forward layer. Training covers one epoch. A always runs two passes. B always runs four. C learns at both depths.

C weights the two-pass loss by 0.35 and the four-pass loss by 0.65. It adds 0.1 times the mean squared change from pass three to four to encourage convergence. The early exit score is the gap between the two highest logits at pass two. Validation quantiles target 25%, 50%, 65% and 80% early exits. Ties exit early.

Selection takes the largest target within 1.5% of B on validation, or the lowest validation perplexity if none qualifies. Test perplexity covers every complete causal block. The separate rolling test scores one next token after 128 preceding tokens. It uses 2,048 successive histories starting at offset 131072.

The batch-one dispatcher recomputes the history for each query on one stream. The first static graph copies a four-byte decision into pinned host memory. The host polls the stream and launches the second static graph only when needed. Each fixed control uses one graph. Five paired rounds follow warmup.

For C, each language JSON groups the losses by exact margin. Each row holds the margin, count and summed losses at four and two passes. For A and B the rows group 4,096 positions at a time, with the last column unused. Dividing integer sums by the stored scale recovers the loss totals. This preserves the threshold comparisons and removes the need to store millions of individual losses.

## Power and timing

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

NVML polling targets 100 Hz. The sampler integrates power by linear interpolation over synchronised wall intervals. Repeated readings can reflect a slower sensor. Stage totals include setup and cleanup. The comparisons use timed intervals and medians of paired ratios. CPU polling costs fall outside the board measurement.

Each compressed CSV holds timestamps in seconds, watts, temperature, clock event masks and board memory in MiB. The accompanying stage JSON gives the mean polling rate, largest gap and peak memory. The `.mib` files record board usage after the interpreter exited.

## Repeat the hardware runs

Use a fresh copy with an empty results directory. Keep `results/inputs.json` for the input hashes and revisions. The 4B release supplies the packed weights, tokenizer and loader. The full precision source supplies the teacher and the matrices for conversion. The 8B entry is unused.

Set `PYTHON` to the GPU environment's interpreter, `RESOURCE_GUARD_SCRIPT` to the local host guard and `GPU_SMI` to the board query executable. Set `HF_HUB_CACHE` to the read-only model and dataset cache. Set `HYBRID_ROOT` to the packed v4 release directory and `HYBRID_RUNTIME` to its loader module name.

Use a private, empty `BLOCK_CACHE` outside the project for temporary matrices and draft heads. Remove it after decoding. Install the management library bindings or set `NVML_MODULE` to the Python file whose hash the sampler checks. Bitwise comparisons depend on the hardware, toolkit, tensor library and model code.

The launcher requires compute capability 8.6, 12 GiB of free host memory and an idle GPU. It sets a 1,800 second timeout per stage and checks board usage after exit. The projection stages compile every CUDA unit with warnings treated as errors.

```sh
export TRITON_DEFAULT_FP_FUSION=1
./stage.sh independence live
./stage.sh quality diagnostic
./stage.sh quality dev
./stage.sh columns bf16
./stage.sh quality final
./stage.sh order scalar
./stage.sh decode hybrid
./stage.sh columns aligned
./stage.sh distill heads
for seed in 11 22 33; do ./stage.sh language "$seed"; done
for setting in 24 34 26 36 28 38; do ./stage.sh ssclv "$setting"; done
./stage.sh columns timing
```

Retain `results/reference.json` for the earlier decoder comparison. New runs have different timestamps and timings. Use `python3 -I -B src/replay.py` to analyse them separately from the recorded measurements.
