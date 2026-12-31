# M1 Max cross-validation directive for two zero-FLOP scale deconvolutions

This directive asks the orda-aska Apple Silicon team to repeat our zero-FLOP scale deconvolution checks on an M1 Max with 64 GB unified memory using MLX and Metal.

It covers both architecture families now published: the pure softmax Gemma 4 E4B IT stack in this directory and the hybrid linear-attention Dory 2.0 4B stack in `studies/dory-v4-lut4-multiband-deconv/`, whose companion study is in PR #79.

The operator rewrites only existing per-64-column FP16 quantization scales and one BF16 final norm vector. Checkpoint length, tensor keys, shapes and per-token operation count stay unchanged. Our CUDA results are in the [study README](README.md).

## Checkpoints to load

Gemma: [deconvolved model](https://huggingface.co/ahrazzle/Gemma-4-E4B-IT-SphereMap-v3-LUT4-Deconv) at commit `44f52a548eaf42f6cafc48e3b700ee4a73167572`, paired with `ahrazzle/Gemma-4-E4B-IT-SphereMap-v3`. Both `model.safetensors` files are `6,476,741,268 B`, SHA-256 `d75626c5969cf45b8afa651f3ff5b3ea644ee54411105b592ffa25e8548a6596` for the deconvolved shard.

The header has 1,011 tensors with identical offsets; the update changes 95 LUT4 and 248 W8 `*.scales_f16` tensors plus `model.norm.weight`.

Dory: [deconvolved model](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv) at commit `4a4e9c3292fbaea00ede16c0b4e8dda90fcde3ab`, paired with `ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4` at commit `38d42c50c71f0a4b56bd292f5ecb4bbe04f9fb3c`. Both shards are `2,949,579,424 B`, SHA-256 `56d8fee78a570a02758e66d3978837b986f4b8322e0fc94b54b28ec5b1fb0ef1` for the deconvolved shard.

## Task 1: Zero-FLOP fidelity and header parity on MLX and Metal

Load both baseline and deconvolved pairs in MLX and in a Metal packed reader. Verify byte-identical safetensors headers, offsets and payload length for each pair, then list every tensor whose bytes differ. Gemma must show exactly 343 `*.scales_f16` tensors plus `model.norm.weight`; Dory must show only its 231 scale tensors plus `model.norm_f.weight`. Report any extra changed tensor or added FLOP as a failure.

Score Gemma on the same eight 256-target windows with token 1 prefix for WikiText-2, GSM8K out of distribution and ARC-Challenge out of distribution, plus 32 windows of 512 targets for long WikiText-2.

Reference KL drops are -21.52%, -18.26%, -15.28% and -20.61%, with 23/24 short-window wins for B3 and 0/24 for the matched null. Score Dory on its eight 256-target windows; reference KL drops are -31.10% on WikiText-2, -28.34% on GSM8K and -19.83% on ARC-Challenge.

Compare blockwise logits against the CUDA receipts in `results/evaluate_B3.json` and `results/evaluate_reload.json`. Cold reload on CUDA gave `max_abs_logit_diff = 0.0` across 176/176 Gemma block hashes.

Falsification condition: any mismatch in tensor header offsets, any changed tensor outside the allowed scale and norm sets, or any Gemma KL drop below 15% on short WikiText-2 or below 12% on ARC-Challenge after BF16 rounding on Apple Silicon. Report the first layer and projection where a divergence starts.

## Task 2: Decode throughput and energy on M1 Max

Run three paired trials of 128 cached greedy steps from identical prompt token IDs for baseline and deconvolved Gemma, alternating order in fresh processes. Time the decode loop with CUDA-equivalent MLX or Metal synchronization and sample `powermetrics` board power at about 100 Hz. Report tokens per second, average W, J/tok, tok/J and Wh for 128 tokens alongside peak unified memory.

Our RTX 4060 Laptop reference is `40.66` to `40.57 tok/s`, `64.49 W`, `1.590 J/tok`, `0.629 tok/J` and `0.0565 Wh`, with `4073.19 MiB` peak NVML memory.

Falsification condition: a paired median throughput loss above 1.5% or a change in peak memory that cannot be attributed to loader alignment. Report thermal state and whether display and idle power are included, since laptop board energy is not controlled across runs.

## Task 3: Causal scale-only versus norm-only split

The Gemma audit separates the two edits. Arm N keeps baseline scales and B3's `model.norm.weight`, worsening WikiText-2 KL by 82.77% while delivering 96.6% of the log-perplexity reduction. Switching baseline scales to B3 with B3's norm fixed cuts KL from 0.118101 to 0.050713 and moves perplexity only from 84.312 to 83.946.

Build four cells on Apple Silicon using the same frozen test windows: baseline scales with baseline norm, baseline scales with B3 norm, B3 scales with baseline norm, and B3 scales with B3 norm. Report KL, observed NLL, top-1 agreement and 16-token greedy matches for each cell.

Falsification condition: the norm-only cell must reproduce more than 90% of the B3 log-perplexity reduction while worsening KL by more than 80%, and the scale-only cell must lower short WikiText-2 KL by more than 15% with at least 20/24 short-window wins. If either condition fails, report the split-wise numbers and the first layer where scale-only diverges from B3.
