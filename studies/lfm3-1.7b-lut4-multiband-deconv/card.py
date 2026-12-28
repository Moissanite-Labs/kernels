"""Render a local model card from the verified trial records."""

import json
import os
from pathlib import Path

root = Path(
    os.environ.get(
        "LFM3_RELEASE_DIR", Path.home() / "hf-releases/LFM3-1.7B-SphereMap-LUT4-Deconv"
    )
)
rec = json.loads((root / "measurements.json").read_text())
proof = json.loads((root / "verification.json").read_text())
arms = rec["arms"]


def score_row(k, label):
    a, s, b = (arms[x][k] for x in ("A", "S", "S+R"))
    return f"| {label} | {a['kl']:.8f} | {s['kl']:.8f} | {b['kl']:.8f} | {b['reduction_pct']:.4f}% | {a['ppl']:.5f} | {b['ppl']:.5f} | {b['top1_pct']:.4f}% | {b['wins']}/{'32' if k == 'long' else '8'} |"


def speed_row(label):
    t = rec["speed"][label]
    peak = max(r["gpu_temp_c"] for r in rec["trials"] if r["label"] == label)
    return (
        "| "
        + label
        + " | "
        + " | ".join(
            f"{t[k]:.6f}"
            for k in (
                "tok_s",
                "nvml_avg_power_w",
                "energy_j_per_tok",
                "energy_tok_per_j",
                "energy_wh_run",
            )
        )
        + f" | {peak} |"
    )


card = f"""---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM3-1.7B
library_name: transformers
pipeline_tag: text-generation
tags:
- lfm3
- quantized
- 4-bit
- triton
---

# LFM3-1.7B SphereMap LUT4 Deconv

<p align="center"><a href="https://huggingface.co/LiquidAI/LFM3-1.7B">Base model</a> · <a href="LICENSE">LFM Open License v1.0</a> · <a href="measurements.json">Measurements</a> · <a href="lut4.py">Loader</a></p>

This four-bit conversion of Liquid AI's LFM3-1.7B uses a lookup table for 153 linear projections. Refitting the scales and final normalisation brought next-token probabilities closer to the BF16 teacher on all four test splits. The update changes existing values, adding zero bytes and zero inference operations to the four-bit baseline.

## Model overview

| Property | Value |
|---|---|
| Base revision | `{proof["revision"]}` |
| Layers | 13 gated convolutions, 6 full and 5 sliding attention layers |
| Quantisation | Two four-bit indices per byte, one FP16 scale per 64 weights, 4.25 bits per projected weight |
| BF16 tensors | Tied embedding and output head, convolution kernels and normalisation weights |
| Checkpoint | 1,304,068,752 bytes, including 22,910,464 scales |
| SHA-256 | `{proof["sha256"]["model.safetensors"]}` |

Each group uses a signed Hadamard transform and 16 Gaussian levels. Ridge regression fits the scales to reduce projection error, sharing the choice of penalty across projections with the same input. The loader uses the same computation before and after calibration.

## Benchmark results

A is the original four-bit conversion. S changes only the scales. This checkpoint, S+R, also fits the final normalisation on S. Each KL value measures forward divergence from BF16 in nats per target. Top-1 is agreement with the teacher. Wins count windows with lower KL than A.

| Split | KL A | KL S | KL S+R | KL reduction | PPL A | PPL S+R | Top-1 S+R | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{score_row("wiki", "WikiText-2 8 × 256")}
{score_row("long", "WikiText-2 32 × 512")}
{score_row("math", "GSM8K 8 × 256")}
{score_row("arc", "ARC-Challenge 8 × 256")}

Calibration used 48 WikiText-2 training windows and 16 code windows. Of these, 48 windows supported fitting, eight selected the readout and eight selected S+R by mean KL. No calibration window shared a token 8-gram or 64-character span with the test texts.

Greedy continuations matched all 16 teacher tokens on 0/8 GSM8K and 1/8 ARC prompts for both A and S+R. These small samples measure sequence agreement. They provide no estimate of question-answering accuracy.

### Energy Efficiency & Power Profile

**Provisional Uncontrolled Laptop Telemetry (Not a Controlled Efficiency Claim)**

Three alternating pairs on an RTX 3080 Laptop GPU measured 128 cached decode steps after warmup and a 64-token prefill. The paired median speed change was {rec["paired_pct"]:+.6f}%. NVML sampled board power at 100 Hz, including idle and display load. The table gives per-column medians and maximum temperature.

| Arm | tok/s | nvml_avg_power_w | energy_j_per_tok | energy_tok_per_j | energy_wh_run | Peak °C |
|---|---:|---:|---:|---:|---:|---:|
{speed_row("A")}
{speed_row("S+R")}

Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

The trace summaries carry `UNCONTROLLED_LAPTOP_NOT_CLAIMED`. Wall-plug energy and total calibration energy were outside the measurement.

## Getting started

Use the complete directory. For a Hub copy after publication, download the full repository with `hf download ahrazzle/LFM3-1.7B-SphereMap-LUT4-Deconv --local-dir ./LFM3-1.7B-SphereMap-LUT4-Deconv`. Run the following from the model directory with native LFM3 support, PyTorch, Triton and safetensors installed.

```python
from transformers import AutoConfig, AutoTokenizer
from lut4 import load_packed
import torch

config = AutoConfig.from_pretrained(".", local_files_only=True, trust_remote_code=False)
tok = AutoTokenizer.from_pretrained(".", local_files_only=True, trust_remote_code=False)
model = load_packed(config, "model.safetensors").cuda()
ids = [config.bos_token_id] + tok.encode("The capital of France is", add_special_tokens=False)
with torch.no_grad():
    logits = model(torch.tensor([ids], device="cuda"), use_cache=False).logits
    print(tok.decode([int(logits[0, -1].argmax())]))
```

<details><summary>Offline verification</summary>

Run `sha256sum -c SHA256SUMS` and `python3 -I -B test_cpu.py`. On a compatible idle CUDA machine, `python3 -I -B verify_gpu.py` checks full-vocabulary hashes and sample differences for eight positions per split. The separate full cold reload compared all 22,528 targets and matched all 176 block hashes with maximum absolute logit difference 0.0.

</details>

## Custom infrastructure and source

The included `lut4.py` provides the custom loader and Triton kernels. Standard dense checkpoint loading cannot interpret the packed matrices. Testing used Transformers 5.24.0, PyTorch 2.15.0+cu132 and the reference PyTorch causal convolution. Kernel changes or different hardware may affect bitwise agreement and timing.

## Scope and license

Evaluation covered short text windows. Long-context fidelity, other devices and controlled energy efficiency remain untested. Liquid AI's LFM Open License v1.0 applies, including its commercial use terms. Both LICENSE and NOTICE_UPSTREAM_LICENSE.txt reproduce the upstream license. The modified model.safetensors contains quantised projections, fitted scales and a fitted final norm.
"""
(root / "README.md").write_text(card)
