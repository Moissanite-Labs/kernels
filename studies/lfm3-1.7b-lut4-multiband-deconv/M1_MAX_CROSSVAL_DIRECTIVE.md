# M1 Max cross-validation directive for LFM3-1.7B zero-FLOP scale deconvolution

This directive asks the Apple Silicon peer team to repeat the LFM3-1.7B checks on an M1 Max with unified memory using MLX and Metal. It complements the directives in [Dory-2.0-4B](https://github.com/Moissanite-Labs/kernels/pull/79) and [Gemma-4-E4B-IT](https://github.com/Moissanite-Labs/kernels/pull/80).

The operator rewrites only existing per-64-column FP16 quantization scales and one BF16 `embedding_norm` vector. Checkpoint length, tensor keys, shapes and per-token operation count stay unchanged. Our CUDA results are in the [study README](README.md).

## Checkpoint to load

Load the [deconvolved model](https://huggingface.co/ahrazzle/LFM3-1.7B-SphereMap-LUT4-Deconv) at commit `87ea768aacf97d71f730d6b39d2d16b2c88c787e`, paired with `LiquidAI/LFM3-1.7B` at revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`. Both `model.safetensors` files are `1,304,068,752 B`, SHA-256 `a2730da080b02fb0f8ac1743e003b2590612a2d5a5de9b6b42346d2f3d87f586` for the deconvolved shard.

Use `trust_remote_code=False`; loading relies on native LFM3 support in current `transformers` because the upstream `config.json` keeps its `auto_map` field without shipping remote code.

The header has 439 tensors with identical offsets. The update changes 153 packed LUT4 `*.scales_f16` tensors plus `model.embedding_norm.weight`, with `0 B` delta and `0` extra FLOPs.

## Task 1: 153-tensor LUT4 dequantize and scale-only update on a hybrid backbone

Reproduce the dequantize path in `lut4.py` on MLX and in a Metal packed reader. Verify byte-identical safetensors headers, offsets and payload length, then list every tensor whose bytes differ. Expect exactly 153 `*.scales_f16` tensors plus `model.embedding_norm.weight`, with 22,910,464 scales and 22,681,347 reflected scale entries.

The backbone mixes 13 gated short-conv layers with 6 full and 5 sliding GQA attention layers and a tied embedding/output head. Confirm each layer's group-ridge scales march forward into downstream activations, and that the packed 16-entry LUT bytes stay fixed. Report any extra changed tensor or added FLOP as a failure.

Falsification condition: any header or offset mismatch, any changed tensor outside the allowed scale and norm sets, or a short WikiText-2 KL drop below 18% or long WikiText-2 KL drop below 20% after FP16/BF16 Metal accumulation. Report the first layer and projection where divergence starts.

## Task 2: Scale-only versus norm-only PPL split and 16K context under Metal accumulation

Build the 5-arm 2x2 causal decomposition on the same frozen test windows: A baseline, S scales only, N_scale reflected null, R norm only on A, and S+R. Report KL, observed NLL, perplexity, top-1 agreement and window wins for each arm.

Our CUDA reference gives S driving 66.4% to 79.1% of S+R's perplexity drop and 92.76% to 100.22% of its KL drop on tied-head LFM3. Pure norm R cuts KL only 0.77% to 1.16%. That split is the inverse of Gemma-4-E4B-IT, where `model.norm.weight` delivers 96.6% of the log-perplexity reduction while raising KL by 82.77%.

On LFM3, `embedding_norm` is the sole readout before a tied head, so RMSNorm divides out uniform hidden-scale shrinkage.

Score 8 windows of 256 targets on WikiText-2, GSM8K and ARC-Challenge, plus 32 windows of 512 targets for long WikiText-2. Reference S+R KL drops are -21.79%, -23.03%, -15.70% and -15.72% (8/8, 32/32, 7/8 and 8/8 wins). The null N_scale won 0/24 short and 0/32 long windows and worsened KL by 84.66% to 106.01%.

The 2x2 identity `Scale + Norm + Interaction == (S+R) - A` must give residual `0.0e+00` on all 18 split and metric combinations.

Falsification condition: any Metal accumulation path that flips the S versus R perplexity dominance, any long-context KL drop below 20%, any null win, or any 2x2 residual above `1e-12`. Compare blockwise logits against `results/reload.json`, where cold reload gave `max_abs_logit_diff = 0.0` across 176/176 block hashes.

## Task 3: M1 Max unified-memory decode throughput and energy

Run three paired trials of 128 cached greedy steps from identical prompt token IDs for A and S+R, alternating order in fresh processes. Time the decode loop with MLX or Metal synchronization and sample `powermetrics` board power at about 100 Hz. Report tokens per second, average W, J/tok, tok/J and Wh for 128 tokens alongside peak unified memory at both 2K and 16K context.

Our RTX 3080 Laptop reference is `59.7373` vs `57.6409 tok/s` medians (paired median `+0.931178%`, range `95.03%` to `103.49%`), `1813.1875 MiB` peak NVML memory, `59.9231 W`, `1.0128 J/tok` and `0.0360 Wh`. Mark laptop board energy as uncontrolled and report thermal state and whether idle and display power are included.

Falsification condition: paired median throughput loss above 1.5% or a peak memory change that cannot be attributed to loader alignment.

## Task 4: Fisher-weighted ridge diagnostic from the reflection ratio

The reflected null gives `R = ΔKL(N_scale)/|ΔKL(S)| = 4.75 to 5.77`, above the 3.0 ceiling of a pure quadratic overstep. The group-ridge step fits activation-output SSE in the hidden-covariance metric `G_X`, while logits are scored in the Fisher metric `JᵀFJ`.

The `H_KL`-orthogonal component `v` contributes `ρ/η ≈ 0.30 to 0.41` of extra curvature to both reflection arms, so `G_X` is misaligned with the logit-Fisher Hessian by roughly 30% to 41%.

Replace `G_X` with `(1 - beta) G_X + beta JᵀFJ` in the 12-point Cholesky solve, choosing `beta` by the same 4-fold held-out calibration CV, and rerun the reflection pair. Prediction: `R` drops below 4.0 toward 3 or lower while keeping at least 20% KL reduction.

Falsification condition: `R` stays at or above 4.0 on 3 or more splits, KL reduction falls below 15% on any split, null wins exceed 0/24, or checkpoint bytes or FLOPs increase.

Joint 16-centroid LUT codebook deconvolution is the next zero-FLOP direction if the Fisher ridge confirms the metric mismatch.
