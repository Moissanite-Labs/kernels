# Zero-FLOP multi-band scale deconvolution for LFM3-1.7B

This study makes a packed 4-bit LFM3-1.7B checkpoint match its BF16 teacher more closely. It changes only the existing 64-column FP16 quantization scales and one BF16 readout norm vector. The checkpoint stays the same size and inference does the same work. The method is for engineers reproducing teacher fidelity on quantized hybrid models.

## Public checkpoint

The [deconvolved model](https://huggingface.co/ahrazzle/LFM3-1.7B-SphereMap-LUT4-Deconv) is at commit `87ea768aacf97d71f730d6b39d2d16b2c88c787e`. Its `model.safetensors` is `1,304,068,752 B` with SHA-256 `a2730da080b02fb0f8ac1743e003b2590612a2d5a5de9b6b42346d2f3d87f586`.

The quantized base `LiquidAI/LFM3-1.7B` at revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5` has the same byte length, so the weight delta is `0 B`. Both files carry a byte-identical 439-tensor header with SHA-256 `2db4e72c117465bf2699825aaf335d5fcad771b84c8333bf41615b9d2919fc84` and unchanged offsets.

The update touches 153 packed LUT4 `*.scales_f16` tensors plus `model.embedding_norm.weight` (154 tensors), adding `0` extra inference FLOPs and `0 B` extra weight bytes. Of 22,910,464 scales, 22,681,347 changed; 132 BF16 tensors stay byte-identical to the base.

The backbone has 13 gated short-conv layers, 6 full GQA layers and 5 sliding GQA layers, with a tied embedding and output head. Forward marching pins the corrected scales at each layer and carries them into downstream activations.

Load with `trust_remote_code=False`. The upstream `config.json` is kept byte-identical and still carries an `auto_map` pointing to `configuration_lfm3.py` and `modeling_lfm3.py`, which are not shipped in the deconvolved release. Loading relies on native LFM3 support in current `transformers` (5.24.0 in these measurements); older versions will fail.

## Headline results

Arm S+R was selected on held-out calibration validation windows 56-63 before any test split was scored. Forward KL is measured against the full BF16 teacher distribution.

| Split | KL A | KL S | KL S+R | S KL drop | S+R KL drop | PPL A | PPL S+R | Top-1 S+R | Wins S+R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WikiText-2 2K (`8x256`) | 0.12937624 | 0.10322824 | 0.10118810 | -20.21% | -21.79% | 39.83999 | 37.93458 | 81.6406% | 8/8 |
| WikiText-2 16K (`32x512`) | 0.11288947 | 0.08817002 | 0.08689067 | -21.90% | -23.03% | 22.36216 | 21.34933 | 84.5154% | 32/32 |
| GSM8K OOD (`8x256`) | 0.07690874 | 0.06480508 | 0.06483138 | -15.74% | -15.70% | 6.06145 | 5.89918 | 88.0371% | 7/8 |
| ARC-Challenge OOD (`8x256`) | 0.08068512 | 0.06818389 | 0.06799809 | -15.49% | -15.72% | 12.68144 | 12.28857 | 87.0117% | 8/8 |

The single GSM8K regression is window 0, where S+R trades a small KL increase for lower observed negative log likelihood. The reflected null N_scale won 0/24 short windows and 0/32 long windows, and worsened KL by 84.66% to 106.01%.

## Causal 2x2 factorial split

Arms S (scales only), R (norm only on A), and S+R (both) form a clean 2x2 causal decomposition. The identity `Scale + Norm + Interaction == (S+R) - A` has residual exactly `0.0e+00` across all 18 split and metric combinations.

Pure norm R changed 2,027 of 2,048 `model.embedding_norm.weight` entries and cut KL only 0.77% to 1.16% on the four splits. Scale-only S drove 92.76%, 95.08%, 100.22% and 98.54% of S+R's KL drop, and 70.6%, 79.1%, 71.5% and 66.4% of its perplexity drop on WikiText-2 2K, WikiText-2 16K, GSM8K and ARC-Challenge.

This flips the Gemma-4-E4B-IT result. On Gemma, `model.norm.weight` is a post-hidden-state logit-temperature lever that delivers 96.6% of the perplexity gain while raising KL by 82.77%. On LFM3, `embedding_norm` is the sole readout before a tied head, so RMSNorm divides out uniform hidden-scale shrinkage and directional group-ridge scales carry the fidelity gain.

The companion studies are [Dory-2.0-4B](https://github.com/Moissanite-Labs/kernels/pull/79) and [Gemma-4-E4B-IT](https://github.com/Moissanite-Labs/kernels/pull/80).

## Reload and decode parity

A fresh process loaded the selected checkpoint and compared BF16 logits at every vocabulary entry against saved blocks of 128 targets: `max_abs_logit_diff = 0.0` across 176/176 block hashes and 22,528 targets on all four splits. All 12 measurement stages recorded `cleanup_bytes = 0` and `post_exit_mib = 2`.

Three alternating pairs of 128 cached greedy steps with a 64-token prefill on an RTX 3080 Laptop GPU ran at `59.7373` vs `57.6409 tok/s` medians (paired median `+0.931178%`, range `95.03%` to `103.49%`, retention `>= 0.985`). Peak NVML memory was `1813.1875 MiB`, average board power `59.9231 W`, energy `1.0128 J/tok` and `0.0360 Wh` for the 128-step window.

Provisional Uncontrolled Laptop Telemetry (Not a Controlled Efficiency Claim)

NVML measures GPU board power, including idle and display load. The traces exclude wall power and cover timed decode only. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). The stored traces carry `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.

## Method

For each output row, split its 64-column weight blocks into groups. Measure each group partial dot against the BF16 teacher output, then solve for one common gain and a zero-mean per-group correction by group ridge regression on 4 held-out folds.

Pick the penalty pair from a 12-point grid by pooling held-out squared error over projections sharing one input, fold `s <- fp16(s * (1 + clip(d, -0.25, 0.25)))`, and march rounded scales forward into downstream activations. Finally calibrate `model.embedding_norm.weight` on `KL + 0.05 NLL + gamma * hinge(top-2 gap)`.

The [selection record](results/selection.json) fixes the winner before test scoring. The [audit](results/audit.json) holds all five arms, paired contrasts and gate states. `results/interventions.json`, `results/storage.json`, `results/reload.json`, `results/overlap.json` and `results/fit.json` retain the storage, reflection, reload and overlap evidence.

## Calibration and evaluation splits

The 4 evaluation splits were built from public Hugging Face parquet snapshots plus a coding corpus of 255 parquet shards, with zero shared token 8-grams and zero shared 64-character spans against all 64 calibration windows.

Calibration reads 48 WikiText-2 training windows and 16 code windows (256 targets each); windows 48-55 select readout settings and windows 56-63 select S or S+R.

Pinned source SHA-256 digests are recorded in [sources.json](results/sources.json) and [overlap.json](results/overlap.json): WikiText-2 test `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` and WikiText-2 train `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`.

GSM8K test `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` and ARC-Challenge test `62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9`.

The 255-file code corpus digest is `c12d4774179eb58ab7a5133e999033295a4764105d522f3894cd85d3511bbcb9`. Frozen test input digest is `f10bb1bd45ce00180930a24c2364f6c80109e420881e3b683837147622c522b2`.

## Reproduction

Set `LFM3_BASE_MODEL` to the pinned `LiquidAI/LFM3-1.7B` snapshot, `HF_HUB_CACHE` to the dataset snapshot cache, `CORPUS_CACHE_DIR` to the directory holding the 255 coding parquet shards, and `LFM3_DECONV_CACHE_DIR` to a scratch directory for intermediate tensors.

Set `PYTHON_BIN` to a Python interpreter with `torch`, `safetensors`, `tokenizers`, `pyarrow` and `transformers` installed. The scripts write no weights into this directory.

```bash
sha256sum -c SHA256SUMS
PYTHON_BIN="${PYTHON_BIN:-python3}" bash verify.sh
PYTHON_BIN="${PYTHON_BIN:-python3}" bash run.sh all
```

`verify.sh` runs `test_invariants.py` in all three R4 modes (`-I -B`, `-I -O -B`, `-I -B -W error`) with `PYTHONDONTWRITEBYTECODE=1` and refreshes `SHA256SUMS`. `run.sh` calls `guard.sh`, a thin environment-hygiene wrapper around `${PYTHON_BIN:-python3}`.

The [M1 Max cross-validation directive](M1_MAX_CROSSVAL_DIRECTIVE.md) gives the Apple Silicon peer team falsifiable checks on Metal and MLX, including the scale-only versus norm-only split and the Fisher-weighted ridge diagnostic.
