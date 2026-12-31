# M1 Max cross-validation directive for zero-FLOP multi-band scale deconvolution

This directive asks the orda-aska Apple Silicon team to repeat and extend our CUDA result on an M1 Max with 64 GB unified memory using MLX and Metal. Our study fits FP16 per-group scales inside an existing packed 4-bit checkpoint and folds a final gain into the existing final norm weight.

The checkpoint size, tensor keys, shapes and per-token operation count stay unchanged. Our RTX 3080 Laptop result is in the [study README](README.md).

The [live Deconv model](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv) is at commit `4a4e9c32` with `model.safetensors` SHA-256 `56d8fee78a570a02758e66d3978837b986f4b8322e0fc94b54b28ec5b1fb0ef1`. The [live baseline model](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4) is at commit `38d42c50`. Both shards are `2,949,579,424 B`, so the weight delta is `0 B`.

## Task 1: Cross-backend zero-FLOP fidelity and tile-order check on MLX and Metal

Download both commits above onto the M1 Max. Score WikiText-2, GSM8K out of distribution and ARC-Challenge out of distribution with the same eight 256-target windows and token 1 prefix documented in `protocol.md`.

Report forward KL against the BF16 teacher, perplexity, top-1 agreement and paired decode tokens per second. Sample `powermetrics` board power at about 100 Hz and report W, J/tok and tok/J with the same uncontrolled-laptop caveat used in our README.

Our reference numbers to test are KL drops of -31.100% on WikiText-2 (0.05195 to 0.03579), -28.341% on GSM8K (0.03943 to 0.02826) and -19.826% on ARC-Challenge (0.03182 to 0.02551), with 24/24 window wins and 0/24 for the matched null. A cold disk reload gave `max_logit_diff = 0.0 / 0.0 / 0.0`.

The falsifiable mechanism check is reduction tiling. Our parent reader processed all 9,216 output rows of the first value projection in one BF16 product, while the evaluation code split the same rows into 8,192 and 1,024.

On four WikiText-2 contexts that changed 256,527 BF16 values with maximum absolute difference 0.0625. Matching the tile size restored bit-identical final hidden states.

Test whether Metal FP16 or BF16 reduction tiling reproduces that non-associativity at the 8,192 versus 9,216 boundary. Falsification condition: if matching tile sizes on MLX and Metal does not give bit-identical hidden states on the same inputs, report the first layer and projection where the divergence begins and the number of differing values.

## Task 2: Adaptive per-projection shrinkage on 64 GB UMA at 8B to 32B scale

Our post-mortem showed that sharing one global `(lambda_alpha, lambda_eta)` shrinkage index across a projection chunk degrades under 50/50 prose and code bimodal spectra. The 64 GB unified memory on M1 Max keeps a BF16 teacher and a 4-bit student resident together, so multi-band ridge sweeps can run without offloading.

Fit per-projection or per-group closed-form shrinkage on MLX 4-bit checkpoints in the 8B to 32B range using a matched prose and code calibration split. Compare three arms on held-out windows from both domains: the shared global index, a per-projection index and a per-group index.

Falsification condition: per-projection or per-group shrinkage must lower mean forward KL on both domains relative to the shared global index while keeping zero added weight bytes. If it only improves one domain or increases KL on the other, report the split-wise KL and the ridge penalty chosen for each arm.

## Task 3: Margin-preserving final norm folding

Our locked fit minimized forward KL plus 0.05 times observed negative log likelihood on the existing final norm weight (`model.norm_f.weight`), changing 3,071 of 3,072 entries after rounding to the original BF16 format. That fold added 0 extra bytes and 0 extra FLOPs, but greedy continuation agreement with the BF16 teacher stayed partial.

Test the objective `KL + 0.05 NLL + gamma * top2_margin_hinge` on the same final norm weight. Sweep `gamma` on calibration folds only, then report held-out forward KL, perplexity, top-1 agreement and exact 16-token greedy continuation matches against the BF16 teacher.

Falsification condition: a positive `gamma` must increase exact greedy continuation matches without raising forward KL or perplexity above the `gamma = 0` arm on any held-out split. If any split gives back KL or perplexity, report the smallest `gamma` where that happens and the corresponding continuation count.
