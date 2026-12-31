"""Generate the public model card and a self-contained verification receipt."""

import csv, gzip, json, os, re, subprocess, sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rules import KEYS
from data import check
from fingerprint import sha

TITLES = ("WikiText-2", "GSM8K", "ARC-Challenge")
NAME = "Dory-2.0-4B-SphereMap-v4-LUT4-Deconv"
PROSE = Path(os.environ.get("APROS_GATE", "verify_apros_gate.py"))


def render(fit, audit, digest):
    best = fit["best"]
    q = fit["quality"]
    changes = " / ".join(f"{fit['criteria'][k]['drop_pct']:.3f}%" for k in KEYS)
    matches = []
    for name, k in zip(TITLES[1:], KEYS[1:], strict=True):
        for arm, label in (("A", "Original (A)"), (best, "Deconv")):
            g = fit["greedy"][arm][k]
            matches.append(
                f"| {name} | {label} | {g['exact']}/8 | {g['matched']}/128 |"
            )
    greedy = "\n".join(matches)
    rows = []
    for name, k in zip(TITLES, KEYS):
        for a, model in (("teacher", "BF16"), ("A", "Original"), (best, "Deconv")):
            m = q[k][a]
            rows.append(
                f"| {name} | {model} | {m['kl']:.10f} | {m['ppl']:.10f} | {m['top1_pct']:.8f} |"
            )
    quality = "\n".join(rows)
    rows = []
    for a, label in (("raw", "Original"), (best, "Deconv")):
        v = audit["cold"]["timing"][a]
        rows.append(
            f"| {label} | {v['median_tps']:.6f} | {v['nvml_avg_power_w']:.6f} | {v['energy_j_per_tok']:.6f} | {v['energy_tok_per_j']:.6f} | {v['energy_wh_run']:.6f} |"
        )
    energy = "\n".join(rows)
    return f"""---
library_name: custom-cuda
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4
pipeline_tag: text-generation
language:
  - en
tags:
  - dory2
  - spheremap
  - lut4
  - safetensors
  - quantized
  - cuda
  - custom_code
---

# Dory 2.0 4B SphereMap v4 LUT4 Deconv

This is a drop-in replacement for the packed CUDA model in [SphereMap v4 LUT4](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4). A per-group FP16 scale deconvolution across all 231 mixer projections, plus a zero-FLOP fold into the final `norm.weight`, brought its predictions closer to [NVIDIA Dory 2.0 4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) on 24/24 test windows.

The checkpoint remains 2,949,579,424 bytes, the same size and layout as the original. Tensor keys, shapes and data types are identical, with 0 extra weight bytes and 0 extra FLOPs per token. The same kernels run unchanged.

<p align="center"><a href="verification_receipt.json">Measurements</a> | <a href="NVML_TELEMETRY.json">Board samples</a> | <a href="SHA256SUMS">Checksums</a></p>

## Getting started

Use Linux with Python 3.12, CUDA PyTorch and nvcc. The measurements below used an RTX 3080 Laptop GPU with 8 GiB of memory and compute capability 8.6. Review the Python and CUDA files before running local code. From a complete snapshot, start with the checksum command.

```bash
hf download ahrazzle/{NAME} --local-dir ./{NAME}
cd ./{NAME}
sha256sum -c SHA256SUMS
python3 -m pip install -r requirements.txt
python3 -I -B generate_v4_turbo.py --mode turbo --prompt "How can a ring buffer tell full from empty?" --max-new-tokens 128
```

## What changed

| Checkpoint property | Value |
|---|---|
| Calibration | 16,384 tokens, 75% prose and 25% code |
| Tensor layout | 1,008 original keys, shapes and data types |
| Additional weight bytes | 0 |
| Additional operations per token | 0 |

A fit on 48 WikiText-2 training windows and 16 coding windows deconvolved the FP16 scales for groups of 64 inputs in all 231 mixer projections. It used all four recurrent passes and rounded each scale to FP16 before continuing. The packed indices, codebooks and model architecture are unchanged.

A zero-FLOP fold absorbed a scalar and a separate gain per channel into the existing BF16 final normalisation weight (`model.norm_f.weight`).

The norm fit minimized forward KL plus 0.05 times observed negative log likelihood over eight calibration folds. A separate set of 16 prose and 16 coding windows compared the mixed and prose fits with and without the norm adjustment. The mixed fit with the norm adjustment had the lowest mean KL across those two domains.

Six reserved prose windows immediately follow a training window. The contexts are separate, though the topics may be similar. Training and selection excluded both question datasets. The sampler rejected any window sharing eight consecutive tokens or 64 consecutive characters with a test source.

## Match to the teacher

Each split covers eight windows of 256 targets. A fresh context starts with token 1. WikiText-2 raw test starts at token 180224. GSM8K main test includes the question and answer, and ARC-Challenge test includes the question and choices. Both start at token zero. The [verification receipt](verification_receipt.json) includes the token hashes and unrounded measurements.

| Split | Model | Forward KL | Perplexity | Top-1 agreement (%) |
|---|---|---:|---:|---:|
{quality}

Forward KL measures how far the packed model's next-token probabilities diverge from the BF16 teacher's. After a fresh load from disk, this gap fell by {changes} against the original (A), in table order. The deconvolved checkpoint won 24/24 windows against the original. The matched null, which shuffled the scale changes within each projection, won 0/24.

Top-1 agreement counts positions where both models chose the same token. Perplexity measures probability assigned to the observed text. On GSM8K the teacher itself had higher perplexity than the original packed model. The folded model moved slightly toward the teacher on that measure.

## Greedy continuations

Each model received the first 32 tokens of each window and generated 16 more. Each step took the most probable token. The counts compare each model with the BF16 teacher.

| Split | Model | Exact continuations | Matching positions |
|---|---|---:|---:|
{greedy}

One early difference changes the remaining context. These samples measure how closely the models agree. They cannot establish reasoning accuracy on either dataset.

### Energy Efficiency & Power Profile

**Provisional Uncontrolled Laptop Telemetry (Not a Controlled Efficiency Claim)**

Four paired trials alternated model order after the disk reload. CUDA events timed 64 single-token steps after eight warmup steps per trial. Median paired throughput changed by {audit["cold"]["delta"]:+.6f}% (original calibration run {audit["delta"]:+.6f}%). NVML sampled GPU board power at about 100 Hz. Trapezoidal integration used interpolated endpoints around each timed interval.

The energy columns pool four intervals per model, excluding the CPU, system memory and screen.

| Model | Median tokens/s | Mean W | J/token | Tokens/J | Wh per 256 tokens |
|---|---:|---:|---:|---:|---:|
{energy}

The receipt records these columns as `nvml_avg_power_w`, `energy_j_per_tok`, `energy_tok_per_j` and `energy_wh_run`.

Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Integrity and license

<details>
<summary>Check the runtime and checkpoint</summary>

```bash
python3 -I -B test_cpu.py
python3 -I -B verify_gpu.py
```

The GPU check compares the two decoders on two prompts. The separate test across all three datasets used the full vocabulary. The cold process reloaded all 1,008 tensors from disk. Its `max_logit_diff` against the calibrated model was 0.0 on each of the three splits, with identical bits at every vocabulary position.

The SHA-256 digest of `model.safetensors` is `{digest}`.

The [reader](dory_lut4_v4.py) processes up to 8,192 output rows at once during prompt processing, matching the evaluation code. Larger matrix products can round differently in BF16. Both checkpoints used the same tile size in this comparison. The [decoder](v4_turbo/decode.py) checks the reader and weight digests. The [CUDA kernels](v4_turbo/) are unchanged.

</details>

The weights retain the [OpenMDW 1.1 license](LICENSE). The bundled configuration and modeling code retain their [Apache 2.0 license](LICENSE-APACHE-2.0.txt). See the [upstream notice](NOTICE_UPSTREAM_LICENSE.txt) for the original revision and attribution.
"""


def check_card(path):
    text = path.read_text()
    front = yaml.safe_load(text.split("---", 2)[1])
    check(
        all(
            front.get(k)
            for k in ("library_name", "license", "base_model", "pipeline_tag", "tags")
        ),
        "metadata",
    )
    check(not re.search(r"\u2014", text), "card punctuation")
    log = subprocess.check_output(
        ["python3", "-I", "-B", str(PROSE), "--dupes", "--strict", path.name],
        cwd=path.parent,
        text=True,
    )
    check("0 failure(s), 0 warning(s)" in log, "prose")
    return log


def finish(dest, fit, audit, receipt, out):
    check(
        dest.name == NAME
        and json.loads((dest / "config.json").read_text())["model_type"] == "dory2",
        "release",
    )
    card = dest / "README.md"
    card.write_text(render(fit, audit, receipt["sha256"]))
    (out / "card.log").write_text(check_card(card))
    timed = fit["timed"]
    with gzip.open(out / "cold.csv.gz", "rt") as f:
        samples = list(csv.DictReader(f))
    power = []
    for trial in timed:
        rows = [
            s
            for s in samples
            if trial["start"] - 0.02 <= float(s["t"]) <= trial["end"] + 0.02
        ]
        power.append(
            dict(
                trial=trial,
                samples=[
                    dict(
                        monotonic_s=float(s["t"]),
                        power_w=float(s["power"]),
                        gpu_temp_c=float(s["temp"]),
                        throttle_mask=int(s["active"]),
                        unknown_bits=int(s["active"]) & ~int(s["supported"]),
                    )
                    for s in rows
                ],
            )
        )

    def write(name, obj):
        (dest / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

    write("NVML_TELEMETRY.json", power)
    info = dict(
        energy_power_status="UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        timing=audit["cold"]["timing"],
        calibration_run_timing=audit["timing"],
        calibration_run_median_pct=audit["delta"],
        staged_tests=audit["cold"]["status"],
        post_exit_mib=audit["cold"]["post_exit_mib"],
        greedy=fit["greedy"],
        criteria=fit["criteria"],
        cold_logit_sha256=fit["logit_sha256"],
        paired_delta_pct=fit["deltas_pct"],
        median_pct=audit["cold"]["delta"],
        board=fit["board"],
        torch=fit["torch"],
        cuda=fit["cuda"],
        source_revision=fit["revision"],
        parent_sha256=json.loads((out / "pre.json").read_text())[
            "packed/model.safetensors"
        ],
        layout=fit["layout_check"],
        reload={k: v for k, v in receipt.items() if k != "path"},
        samples=fit["sources"][1:],
        metrics={
            name: {
                label: fit["quality"][k][a]
                for label, a in (
                    ("BF16", "teacher"),
                    ("original", "A"),
                    ("Deconv", fit["best"]),
                )
            }
            for name, k in zip(TITLES, KEYS)
        },
    )

    def digests():
        return {
            p.relative_to(dest).as_posix(): sha(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS"
        }

    info["file_sha256"] = digests()
    info["file_sha256"].pop("verification_receipt.json", None)
    write("verification_receipt.json", info)
    sums = digests()
    (dest / "SHA256SUMS").write_text("".join(f"{sums[k]}  {k}\n" for k in sorted(sums)))
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=dest, check=True)


def measured(out):
    cold = json.loads((out / "cold.json").read_text())
    fit = json.loads((out / "fit.json").read_text())
    return dict(cold, best=fit["best"], layout_check=fit["layout_check"])


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1])
    audit = json.loads((out / "audit.json").read_text())
    record = audit["disk_reload"]
    dest = Path(os.environ.get("DORY_STAGE_DIR", "staged")) / NAME
    check(record["path"] == str(dest) and not dest.is_symlink(), "stage")
    check(sha(dest / "model.safetensors") == record["sha256"], "checkpoint hash")
    finish(dest, measured(out), audit, record, out)
