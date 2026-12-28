# Reusing a weight read across tokens

The four-bit projections spent about 35 ms of a 50 ms decode step rotating inputs and applying weights. A static graph already issued the work. Each group of rows still computed the same rotation. We moved that transform ahead of the row loop, then used the same weight load for up to eight input vectors.

[Results](RESULTS.md) compares the two kernels, the cost of verifying a proposed continuation and the effect of stopping a looped predictor after two passes. All measurements come from one 8 GiB SM 86 GPU.

## Check the measurements

Run `./reproduce_cpu.sh` with Python 3.12 or later, Bash and GNU core utilities. It checks file hashes, hides the device and runs the replay in isolated, optimised and warnings-as-errors modes. Each run must reproduce the results page, summary and figure byte for byte. The script writes the summary to standard output.

The replay integrates power over the recorded intervals, derives quality metrics from individual scores, reconstructs each proposal and checks the accepted tokens. It compares cache and logit digests, recalculates validation choices and scores the predictions from the batch-one dispatcher. The replay cannot regenerate the tensors behind a digest without the original inputs and hardware.

## Four-bit comparison

All compressed paths retain the same protected eight-bit matrices, embedding and output head. The four-bit matrices use groups of 64. Matched NF4 uses a normalised codebook and half-precision absolute maxima with the reference projection kernel. Library NF4 uses the installed four-bit implementation on those same matrices, with block size 64 and uncompressed scale statistics.

The two v4 paths read the same indices, signs, scales and per-matrix levels. Both expand weights for multi-token prefill. Their quality comparison therefore tests the shared prefill path. Only the greedy decode comparison exercises the new width-one kernel against the reference at every step.

The full-precision teacher scores eight contiguous 256-token test windows starting at offset 180224. Each window starts with token 1. KL measures the divergence from the teacher to the compressed distribution. Top-1 counts agreements with the teacher. Raw perplexity scores the text directly. Fitted perplexity uses a temperature chosen separately for each path on 1,024 validation positions at offset 8192.

Six paired rounds each start from token 1 and the first 32 tokens of a different test window. The last prefill prediction supplies the first input. Timing covers the next 64 decisions, including the finite check and copying logits to a device buffer. Loading, packing, prefill and capture fall outside the interval. Each round rotates the order of the paths. Both variants used the same prompts.

The first variant uses 16 separate table entries in shared memory. The final variant trades possible bank conflicts for a single packed pair lookup. A 128-bit load supplies four rows on four successive visits by one lane. Four warps retain the original order of products, sums and half-precision rounding. The cached paths compute the conditioning vectors before capture.

A win requires all four quality comparisons, higher throughput and higher tokens per joule against each NF4 control. Turbo must exceed 25 tokens per second, 0.36 tokens per joule and 1.28 times reference speed, with higher efficiency than the reference. The logit tolerance is strictly below 0.001 with zero changed greedy tokens. The extra cached library control tests sensitivity to conditioning cost.

## Prompt lookup

The isolated test runs each four-bit projection and each of 77 floating-point adapters once per inventory sweep. The serial path takes one vector at a time. The chunk shares each weight across four, six or eight inputs. The adapter kernel preserves the scalar reduction order for each shape. A read here means a load in the kernel. The board measurements give no count of physical memory transactions.

The three grounded prompts cover a code edit, CSV extraction and a quotation from retrieved text. Three open-ended prompts request original prose. The texts are in `src/prompts.py`. Each round scores 128 decisions per prompt, starting from the last prompt token. Generation continues for the fixed budget even if an end marker appears. Prefill and graph capture precede timing.

The host indexes prompt spans by suffixes of four to twelve tokens. It takes the longest match, breaking ties in favour of the latest occurrence. With room for eight outputs, the verifier consumes the current token and seven proposed successors. It commits through the first disagreement or emits all eight predictions on a full match. A miss or short remainder uses one scalar step. The same policy runs on both suites.

Each recurrent pass has separate history. After a rejection the verifier restores the convolution and recurrent states at the committed length and clears later attention slots. Each final digest includes both of those stores and every key and value slot, including unused capacity. Timings include host indexing, lookups, transfers and rollback. The mean search cost excludes building the index and moving tokens.

Every round requires 384 matching tokens and three identical cache digests per suite. The four-bit kernel must at least double throughput at all three widths. On the grounded suite the target is 1.50 times Turbo speed and efficiency and 1.90 times both reference rates. On the prose suite the speed floor is 0.98 times Turbo.

## Adaptive depth

Each example contains 128 positions. A literal supplies one of 32 possible answers. A pointer gives a backward offset of one to 24 positions. The final query follows one or two pointers with probability 0.65 and three or four otherwise. We score only the next symbol after the query. Each seed uses 25,600 training histories and separate validation and test sets of 2,048 each. Duplicate histories cause the run to stop.

Attention at each position can read its parent and a zero vector. The mask enforces one hop per pass. A pointer starts with zero content. Bias-free projections keep that content zero until information arrives. A two-pass reader therefore has no information about a distant literal. This depth requirement follows from the chosen mask. It says little about a transformer with unrestricted causal attention.

A shared 256-channel block uses four heads, root mean square normalisation and a feed-forward layer. Each pass adds its update multiplied by the hyperbolic tangent of one learned scalar, initially 0.05. A normalised output projection scales cosine scores by six. The experiment measures finite passes. It makes no claim that the recurrence converges to a fixed point.

A trains for two passes and B for four. C weights the two-pass loss by 0.35 and the four-pass loss by 0.65. All three start from the same parameters within a seed and take 400 updates on identical batches of 64 histories. C exits when the gap between its top two logits reaches the threshold. Validation selects the most exits within 0.5% of its four-pass loss, breaking ties by loss.

Each fixed path uses one static graph. C copies a four-byte flag into pinned memory. A host loop polls the stream and launches the second graph only for a deep query. Five rounds each process the full held-out set at batch one, recomputing the history for every answer. The dispatcher checks the first 16 warmup outputs against direct execution.

Every seed must clear all thresholds. B must improve accuracy over A by ten percentage points overall and 25 on hard cases, with lower loss. C must improve both accuracy and loss over A and trail B by at most one point in accuracy and 2% in loss. Both C rates must reach 1.25 times B with identical repeat outputs.

## Power and timing

Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

A separate process polls NVML at 100 Hz. The sensor can repeat a reading. Each compressed CSV records monotonic seconds, watts, temperature, event masks, board memory in MiB and utilisation. We integrate linearly interpolated watts between synchronised wall timestamps. Stage totals include setup and cleanup. Each comparison pools counts, seconds and joules by round before taking paired ratios.

## Repeat on hardware

Use a fresh copy. Keep only `design.json` and `inputs.json` in its results directory. The recorded run used toolkit 13.4, tensor runtime 13.2 and the packages in `requirements.txt`. Set `HYBRID_ROOT` to the trusted packed release and `HYBRID_RUNTIME` to its loader module name. The offline hub cache supplies the original shards and text. The input checker verifies their hashes.

The launcher expects the local guard and interpreter locations in `stage.sh`. Set `HF_HUB_CACHE` if the cache is outside the default location. Use a new private `BLOCK_CACHE` outside the project for temporary matrices. The launcher requires 12 GiB of available host memory and an idle GPU. Each invocation has a 900-second limit. The build script compiles into temporary storage.

```sh
export BLOCK_CACHE="$(mktemp -d)"
python3 -I -B src/check_inputs.py
./stage.sh profile_run base
./stage.sh quality final
./stage.sh micro tiles
./stage.sh decode paired
./stage.sh depth 11
./stage.sh micro pairs
./stage.sh decode final
./stage.sh depth 22
./stage.sh depth 33
./stage.sh spec lookup
CUDA_VISIBLE_DEVICES="" python3 -I -B src/replay.py rebuilt
```

The profile stage also prepares matched NF4. Remove the temporary cache after the last hardware stage. New measurements have different timestamps and can change the decisions. The CPU replay checks the shipped run.
