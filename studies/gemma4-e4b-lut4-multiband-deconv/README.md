# Zero-FLOP multi-band scale deconvolution for Gemma 4 E4B IT

This study makes a packed 4-bit Gemma 4 E4B IT checkpoint match its BF16 teacher more closely. It changes only the existing 64-column FP16 scale slots and one BF16 final norm vector. The checkpoint stays the same size and inference does the same work. The method is for engineers reproducing teacher fidelity on quantized models.

## Public checkpoints

The [deconvolved model](https://huggingface.co/ahrazzle/Gemma-4-E4B-IT-SphereMap-v3-LUT4-Deconv) is at commit `44f52a548eaf42f6cafc48e3b700ee4a73167572`. Its `model.safetensors` is `6,476,741,268 B` with SHA-256 `d75626c5969cf45b8afa651f3ff5b3ea644ee54411105b592ffa25e8548a6596`.

The [quantized base](https://huggingface.co/ahrazzle/Gemma-4-E4B-IT-SphereMap-v3) has the same byte length, so the weight delta is `0 B`. Both files carry a byte-identical 1,011-tensor header with unchanged offsets. The update touches `95` LUT4 and `248` W8 `*.scales_f16` tensors (`343` projections) plus `model.norm.weight`, adding `0` extra inference FLOPs and `0 B` extra weight bytes.

The base uses pure softmax attention, per-layer embeddings and 18 KV-sharing layers `24..41` across 42 layers. Layers 15 to 23 of that range reuse layer 22 sliding KV, and layers 29, 35 and 41 reuse layer 23 full KV. Forward marching pins the corrected K/V scales at layers 22 and 23 and carries them into the shared layers.

## Headline results

Arm B3 was selected on held-out calibration validation windows 56-63 before any test split was scored. Forward KL is measured against the full BF16 teacher distribution.

| Split | KL before to after | KL drop | PPL before to after | Top-1 agreement |
|---|---:|---:|---:|---:|
| WikiText-2 2K (`8x256`) | 0.064618 -> 0.050713 | -21.52% | 95.209 -> 83.946 | 89.06% -> 89.55% |
| WikiText-2 16K (`32x512`) | 0.063268 -> 0.050229 | -20.61% | 77.918 -> 69.251 | 90.09% -> 91.21% |
| GSM8K OOD (`8x256`) | 0.031185 -> 0.025491 | -18.26% | 12.635 -> 11.986 | 95.70% -> 95.85% |
| ARC-Challenge OOD (`8x256`) | 0.047965 -> 0.040634 | -15.28% | 25.109 -> 23.381 | 91.06% -> 91.89% |

B3 won 8/8 WikiText-2 windows, 7/8 GSM8K windows, 8/8 ARC-Challenge windows and 32/32 long WikiText-2 windows. The single GSM8K regression is window 0, where KL rises by 0.002075 while perplexity drops by 0.584446 and top-1 rises by 0.390625 points. The matched null N won 0/24 short windows and worsened KL by 65% to 83% on the short splits.

## Why the perplexity gain is not a fidelity gain

Arm N keeps A's 343 scale tensors and B3's final `model.norm.weight`. That single BF16 vector changes 2,404 of 2,560 entries with a mean ratio of 1.020828, sharpening the readout logits by about 2.08%. It drops WikiText-2 perplexity from 95.209 to 84.312 while raising KL from 0.064618 to 0.118101 (+82.77%) and lowering top-1 from 89.06% to 86.38%.

The causal split is exact in the `log PPL` identity `ΔNLL = ΔKL + Δr`. On WikiText-2, 96.6% of B3's log-perplexity reduction comes from `model.norm.weight` and 3.4% from the scale deconvolution.

Holding B3's norm fixed and switching scales A to B3 (N to B3) cuts KL from 0.118101 to 0.050713 while perplexity only moves from 84.312 to 83.946. All of the KL recovery comes from directional group-ridge scales; realized-token perplexity improvement mostly reflects readout rescaling.

## Shared-input penalty pooling

B1 pools 4-fold cross-validation SSE over projections that share one input (`q/k/v` and `gate/up`), reducing the ridge hyperparameter count from 343 to 253 chunks (`187` singletons, `42` pairs, `24` triples), or -26.24%. B2 selects independently for all 343 projections.

Measured on the same 4-fold held-out projection SSE, B1's pooled policy scores `370,368,180.627` versus `370,440,335.873` under independent per-projection indices, a reduction of `72,155.246`. B2's own grid choices score `370,444,720.110`, or `76,539.483` higher.

B1 beats B2 on validation KL (`0.0442041` vs `0.0447617`) and on 3 of 4 test splits (short WikiText-2, GSM8K and long WikiText-2). 35 of 343 grid choices differ between B1 and B2, and 32 projections have pooled different from independent choices.

B3 adds a top-2 margin hinge on B1's final norm. Its validation KL is `0.0441123` with validation NLL `3.817222`, versus `0.0442041` and `3.816060` for B1. Greedy 16-token continuations stay bit-identical across B1, B2, B3 and B2+B3 (`3/8` exact matches on GSM8K and `5/8` on ARC-Challenge).

## Reload and decode parity

A cold reload from disk reproduced every block of 128 logits exactly: `max_abs_logit_diff = 0.0` across 176/176 block hashes on all four splits.

Three paired 128-step decode trials on an RTX 4060 Laptop 8 GB ran at `40.57` vs `40.66 tok/s` (`99.85%` of the baseline, paired median `-0.1537%`). Peak NVML memory was `4073.19 MiB`, average board power `64.49 W`, energy `1.590 J/tok` and `0.629 tok/J` (`0.0565 Wh` for the 128-step window). That energy figure includes laptop idle and display power and is not controlled across thermal states.

## Method

For each output row, split its 64-column weight blocks into groups. Measure each group partial dot `z_g` against the BF16 teacher output `y_r`, then solve for one common scale `alpha` and a zero-sum per-group correction `eta` by group ridge regression on 4 held-out folds.

Choose the penalty pair from a 12-point grid, fold `s <- fp16(s * clip(1 + d, 0.75, 1.25))`, and march rounded scales forward into downstream activations. Finally calibrate `model.norm.weight` on `KL + 0.05 NLL + gamma * hinge(top-2 gap)`.

The [selection protocol](protocol.md) fixes the calibration partitions, grid and tie order. The [audit](results/audit.json) keeps unrounded scores and gate states. `results/B1_ridge.json` and `results/B2_ridge.json` retain per-projection fold errors, `results/selection.json` records the pre-test freeze, and `results/evaluate_reload.json` holds the cold block hashes.

The [M1 Max cross-validation directive](M1_MAX_CROSSVAL_DIRECTIVE.md) asks the Apple Silicon peer team to check both this model and the Dory 4B deconvolution model in Metal and MLX.

## Reproduction

Copy this directory alongside the quantized base release, the cached WikiText-2, GSM8K and ARC-Challenge parquet snapshots, and a coding corpus directory. `common.py` reads the base from `~/hf-releases/gemma-4-e4b-it-spheremap-v3-lut4` and dataset snapshots from `~/.cache/huggingface/hub`.

Set `GEMMA4_CODE_CORPUS` to the coding parquet directory. Scratch activations and temporary shards go under `~/.cache/gemma4-e4b-lut4-deconv`.

The Python and CUDA sources need an SM 86 GPU with `torch`, `safetensors`, `tokenizers`, `pyarrow` and `transformers`. `decode.py` also reads NVML directly through `libnvidia-ml.so.1`. The run writes no weights into this directory.

```bash
sha256sum -c SHA256SUMS
python3 -I -B -m unittest discover -s tests -v
python3 -I -B launch.py cascade B1
python3 -I -B launch.py readout B1
python3 -I -B freeze.py
python3 -I -B audit.py
```
