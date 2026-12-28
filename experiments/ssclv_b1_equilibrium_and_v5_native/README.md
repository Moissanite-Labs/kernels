# Checking looped models on one laptop GPU

These experiments test whether a model can skip work without changing its answers. They also measure how four-bit weights change the model's predictions. [Results](RESULTS.md) gives the accuracy, speed and board energy of each method.

## Replay on a CPU

Run `./reproduce_cpu.sh` from this directory with Python 3.12 or later and GNU core utilities. The script checks the file hashes and runs the analysis in three isolated modes. It compares the output byte for byte. No model files or network access are needed.

The replay recalculates each accepted prefix, checks the program answers, integrates the board samples and scores the saved probabilities and losses. It cannot recover the original hidden states or rerun a model from those summaries. The cache checks use hashes recorded during inference.

## Running the experiments

Use a separate copy with an empty `results/` directory. Keep the supplied `results/inputs.json` as a reference for the local checkpoints. The scripts expect a laptop GPU with compute capability 8.6. The original board had 8 GiB of memory.

Set `RESOURCE_GUARD_SCRIPT` to the exclusive host guard, `GPU_SMI` to the board query tool and `PYTHON` to the absolute path of the GPU interpreter. The launcher requires an idle GPU, at least 12 GiB of available host memory and a 1,800-second limit. Run one stage at a time.

Point `HF_HUB_CACHE` at the read-only local cache. Set `BLOCK_CACHE` to a private scratch directory outside this package. Keep that directory through the last decode and decision runs. It holds the temporary packed tensors and teacher outputs.

The hybrid input is the packed 4B v4 release. The dense input is the 8B decision v3 release. Set `HYBRID_ROOT` and `DENSE_ROOT` to their directories and `HYBRID_RUNTIME` and `DENSE_RUNTIME` to the corresponding loader module names. The loaders and model code run locally. Check the files before importing them.

The reference environment used Python 3.12, torch 2.15.0, transformers 5.24.0, tokenizers 0.23.3, safetensors 0.8.0, Triton 3.9.0, pyarrow 26.0.1 and toolkit 13.4. Install the board management bindings or set `NVML_MODULE` to the file with the digest checked in `src/telemetry.py`.

NVML power readings cover the uncontrolled laptop GPU board only. They exclude the CPU, including the cost of polling, and system memory.

```sh
./stage.sh quality dense
./stage.sh quality hybrid
"$PYTHON" -I -B src/teacher.py
./stage.sh decode dense
./stage.sh decode hybrid
for seed in 11 22 33; do ./stage.sh equilibrium "$seed"; done
./stage.sh ssclv live
./stage.sh single direct
./stage.sh ssclv scalar
./stage.sh columns hybrid
./stage.sh native dense
for seed in 11 22 33; do ./stage.sh language "$seed"; done
./stage.sh fusion hybrid
./stage.sh single warm
```

## Drafting and verification

The 4B model runs four passes over shared layers. Each pass has its own attention history, convolution buffer and recurrent matrix. With separate histories, the first three passes of a token depend only on the supplied prefix and the first three histories. Verification can reuse their outputs.

Two rank-256 maps fit the difference between the shallow and fourth pass on 2,048 validation positions. The regression uses a centred input and a ridge penalty. A separate validation prompt tests the two-pass draft with four proposals per cycle.

The live prompts start with token 1 and 32 test tokens at offsets 512, 1024 and 1536. Prefill consumes 32 positions. The last prompt token supplies the first input to timed generation. Each prompt produces 128 tokens with a cache capacity of 160.

In each cycle, the decoder saves the initial state and proposes a block of tokens. The three-pass draft also applies the projected third-pass writes to a temporary fourth-pass history. That transfer consumes time even though the draft readout bypasses the fourth pass.

The last proposal supplies an extra input for the bonus prediction. Verification restores the missing passes and output layers to the initial state. Each packed projection loads a weight pair once for all positions in a block. The kernel keeps the single-token reduction order. Small uncompressed linear maps retain their single-vector calls to preserve rounding.

Convolution and recurrent updates run in token order. Attention sees only keys up to the current position. The decoder saves a state after each input and commits the one after the first mismatch, including the corrected prediction. A full match earns the bonus prediction.

The cache length hides unused attention entries until later writes replace them. A short remainder uses the fixed graph. The test compares all output tokens and the bytes of every final cache tensor. It also checks the first single-position commit against the full model for each block width.

## Adaptive depth

The program task predicts the last symbol after four instructions. An instruction applies a permutation to the symbol at its parent. Easy instructions all read the root. In a chain, the last instruction needs four steps to receive the starting symbol.

Training and test programs use disjoint instruction tuples. Each seed supplies the same 40,960 programs and 163,840 state targets to each arm. S trains at depth two. A and B train at four. B retains 5% of the old state and penalises motion where the parents have settled.

A static graph computes two passes, an early answer and the mean squared change in hidden state. A four-byte count goes to pinned host memory. The second graph reads the same state and runs two more passes when the change reaches 0.0144. The fixed policies each use a single static graph.

At batch one the dispatcher processes one input at a time on one stream. The first implementation copies depth and answer tensors on the device. The follow-up records the observed flag on the host and selects the answer directly from the graph that produced it. The host polls for stream completion.

At batch 64 and 2,048 each shuffled block contains equal numbers of easy and hard programs. The second graph has room for half a block. The host checks for overflow. A mask prevents unused rows from overwriting early exits. Each timing pass repeats the full test 16 times at these sizes.

The language experiment learns a 4,096-symbol byte-pair vocabulary on the training split of WikiText-2. Eight previous subwords supply the input. The shared update has width 512. All three models train on the same 262,144 next-token examples. B penalises the change from pass three to four.

The median change from pass one to two on 4,096 validation examples sets the exit threshold. A separate 4,096 test examples start at offset 131,072. All policies use the same batch-one dispatcher and return vocabulary scores. These measurements concern next-token prediction with supplied histories.

## Four-bit comparisons

The dense model normally sees both sides of the input. The decision test uses its own template, mask token and scoring method on 128 distinct pairs. Each pair asks for a lower cost or a higher net benefit. The two possible answers are equally frequent. No decision examples enter calibration.

For the language diagnostic, both models see only the preceding tokens. Each independent window begins with token 1 and scores 256 targets. The calibration measures the root mean square of each input channel on 4,096 validation tokens at offset 4,096. The minimum is 10% of the projection mean.

A separate 1,024 validation tokens at offset 8,192 select the exponent with the smallest divergence from the teacher. Each arm fits its own temperature on these tokens. The test uses eight windows per model. The fitted temperature affects only the calibrated perplexity column.

NF4 uses groups of 64 weights. Rotated weights use the same group size and a table of 16 levels. The v5 fit multiplies weight columns by a power of channel magnitude. It divides the existing signs by the same factor before packing. The v4 and v5 kernels therefore perform the same number of multiplies.

The hybrid model protects 29 mixer matrices and both vocabulary tables at eight bits. The dense model keeps both vocabulary tables at full precision. The dense input embedding stays on the host. Streaming the reference weights keeps the full models within the memory limit.

For the matched timing test both rotated arms store the signed scale at half precision. A separate test compares v5 with the original loader, which reconstructs byte signs. Six rounds generate 64 tokens per arm after warmup. Loading, graph capture and prefill fall outside the measurement interval.
