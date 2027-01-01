# Ozaki FP16-TC Split and RNS-CRT Exact Attention on RTX 3080 Laptop (`SM_86`)

This study benchmarks exact-mantissa attention kernels on a consumer Ampere GPU. It braids two techniques: Ozaki FP16-Tensor-Core split matrix multiplication (splitting each value into `k = 3..6` exact integer mantissa slices) and INT8-Tensor-Core residue number system accumulation with Chinese Remainder Theorem reconstruction (`rns62`).

The question is whether these kernels eliminate catastrophic outlier cancellation in long-context attention (`Q K^T` and `P V`) where BF16, FP16, TF32 and strict FP32 all collapse, whilst beating the GPU's `1/64`-rate FP64 pipeline.

All measurements come from a single consolidated run on an NVIDIA GeForce RTX 3080 Laptop GPU (`SM_86`, 8 GiB VRAM). Power and energy telemetry is explicitly tagged `UNCONTROLLED_LAPTOP_NOT_CLAIMED`: the mobile chassis power envelope is uncontrolled, so energy figures are honest measurements, not controlled claims.

## Headline results

Three kill gates were set before the run. Two passed, one was falsified.

| Gate | Criterion | Verdict |
|---|---|---|
| G1: accuracy recovery | At condition number `10^7`, reach `<= 1e-9` relative error with `0%` top-5 rank flips vs FP64, where BF16/FP16 collapse | **PASS** |
| G2: speedup vs FP64 | Ozaki `k = 4..6` reaches `>= 5x` wall-clock speedup over FP64 on `seq_len = 2048..4096` | **FALSIFIED** |
| G3: honest crossover and null overhead | Pinpoint the exact condition number where each pipeline overtakes low precision, and report overhead on a matched well-conditioned null | **PASS** |

At `cond = 10^7` (`N = 4096, d = 128`), BF16, FP16, TF32 and FP32-strict all collapse (`rel_err` up to `23.0`, top-5 rank flips up to `99.8%`). `ozaki_k6`, `hybrid_rns62` and `rns62_full` all clear `<= 1e-9` with `0.00%` top-1 and top-5 rank flips, and against exact rational oracles they are `4.6x` to `128,713x` more accurate than hardware FP64 itself.

G2 was falsified on the prototype: `ozaki_k4/k5/k6` reached `4.31x / 3.26x / 2.61x` on `Q K^T` against FP64, short of the `5x` gate.

The false-bedrock audit in [FALSE_BEDROCK_AUDIT.md](FALSE_BEDROCK_AUDIT.md) shows why the initial `48.8x / 21 = ~2.3x` roofline claim was itself a false bedrock: the fused kernel sits at `644 FLOP/Byte`, above the compute-roofline ridge, and the true fused Tensor-Core ceiling is `~8.5x` to `~10.5x` at `k = 6`.

The prototype was bound by fixable implementation artefacts (redundant slice reloads, FP32-to-int32 conversion stalls, an unfused softmax), not by a silicon impossibility.

## Contents

| File | What it is |
|---|---|
| `ozaki_rns_attention_sm86.py` | The benchmark: fused Triton Ozaki split GEMM, `rns62`/`rns84` INT8-TC CRT kernels, hybrid outlier router, safe binary64 softmax, NVML telemetry |
| `RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json` | Full silicon receipt: all measurements, kill-gate verdicts, hex witnesses, NVML telemetry |
| `verify_ozaki_rns_attention.py` | Zero-shared-code independent CPU verifier (pure standard library, no GPU needed) |
| `OZAKI_RNS_ATTENTION_REPORT.md` | Full report: architecture, oracle calibration, all benchmark tables, forensics |
| `FALSE_BEDROCK_AUDIT.md` | Four-level false-bedrock audit of four unexpected results, with depth-2 targets |
| `SHA256SUMS.txt` | SHA-256 seals over every file in this directory |

## Verifying

The verifier runs on CPU only, in pure Python standard library, with zero bare `assert` statements. All three execution modes produce byte-identical stdout:

```bash
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_ozaki_rns_attention.py --receipt RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json
CUDA_VISIBLE_DEVICES="" python3 -I -O -B verify_ozaki_rns_attention.py --receipt RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error verify_ozaki_rns_attention.py --receipt RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json
```

Expected stdout SHA-256: `14a932231b4d2454159ca44b1e956bf01f73ca35ed47f8cd1e67e5065719d258`. The verifier checks five pillars: exact Ozaki reconstruction bounds, independent RNS-CRT modular plans, the 192-cell `glibc244.pdf` Table 3 softmax ULP anchor, six planted fault-injection kills, and offline re-verification of the exported silicon hex witnesses against an exact rational oracle.

## Telemetry summary (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

- Mean NVML power `55.185 W` over `104.367 s` wall time (`5,759.56 J`).
- Peak VRAM `1,444.16 MiB` (strictly under `4 GiB`); post-teardown allocated and reserved bytes both `0`.
- 6/6 planted GPU fault-injection negative controls caught.
