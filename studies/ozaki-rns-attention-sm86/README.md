# Ozaki FP16-TC Split and RNS-CRT Exact Attention on RTX 3080 Laptop (`SM_86`)

This study benchmarks archived split-mantissa attention experiments on a consumer Ampere GPU. It braids two techniques: Ozaki FP16-Tensor-Core split matrix multiplication (splitting each value into `k = 3..6` exact integer mantissa slices) and INT8-Tensor-Core residue number system accumulation with Chinese Remainder Theorem reconstruction (`rns62`).

The question is whether these kernels eliminate catastrophic outlier cancellation in long-context attention (`Q K^T` and `P V`) where BF16, FP16, TF32 and strict FP32 all collapse, whilst beating the GPU's `1/64`-rate FP64 pipeline.

All measurements come from a single consolidated run on an NVIDIA GeForce RTX 3080 Laptop GPU (`SM_86`, 8 GiB VRAM). Power and energy telemetry is explicitly tagged `UNCONTROLLED_LAPTOP_NOT_CLAIMED`: the mobile chassis power envelope is uncontrolled, so per-pipeline energy figures are run-average power × latency estimates, not measurements of pipeline power.

## Headline results

The archived run reports G1 passed against FP64 and G2 falsified. G3 is descriptive, not a pass/fail test. GPU results were not independently replayed.

| Gate | Criterion | Verdict |
|---|---|---|
| G1: accuracy recovery | At condition number `10^7`, reach `<= 1e-9` relative error with `0%` top-5 rank flips vs FP64, where BF16/FP16 collapse | **PASS** |
| G2: speedup vs FP64 | Ozaki `k = 4..6` reaches `>= 5x` wall-clock speedup over FP64 on `seq_len = 2048..4096` | **FALSIFIED** |
| G3: honest crossover and null overhead | Report observed error-threshold crossings on the sampled grid and matched-null overhead | **MEASUREMENT ONLY** |

At `cond = 10^7` (`N = 4096, d = 128`), BF16, FP16, TF32 and FP32-strict all collapse (`rel_err` up to `23.0`, top-5 rank flips up to `99.8%`). `ozaki_k6`, `hybrid_rns62` and `rns62_full` all clear `<= 1e-9` with `0.00%` top-1 and top-5 rank flips, against FP64 on the archived benchmark. Reference comparisons are seed 101 only. At condition 10^7 the N=512/1024 rns84-relative FP64-error/pipeline-error ratios are k6 3.87–6.23x, hybrid 11,733–12,276x, full RNS 92,650–129,348x; the N=64 Fraction witness ratios are 6.35x, 12,065x, 129,189x. rns84 is a related GPU kernel rather than an independent oracle. At condition 10 the hybrid is ~35x less accurate than FP64. Exact RNS accumulation refers to quantized integer inputs, not original binary64 values.

G2 was falsified on the prototype: `ozaki_k4/k5/k6` reached `4.31x / 3.26x / 2.61x` on `Q K^T` at N=4096, d=128, short of the 5x gate. Across the complete N=2048/4096 window, mean QK speedups were 3.07x / 2.12x / 1.50x (minima 1.86x / 0.98x / 0.43x); end-to-end minima 1.35x / 0.97x / 0.59x. At N=4096, d=128 k6 end-to-end is 1.64x FP64 and about 16x slower than FP16.

The false-bedrock audit in [FALSE_BEDROCK_AUDIT.md](FALSE_BEDROCK_AUDIT.md) shows why the initial `48.8x / 21 = ~2.3x` roofline claim was itself a false bedrock: the fused kernel sits at `644 FLOP/Byte`, above the compute-roofline ridge, and the alternative 8.5–10.5x estimate at k=6 is a model using assumed sustained rates, not a measured ceiling.

The audit identifies candidate prototype bottlenecks; it does not establish their causal contribution, a realizable speedup or a silicon impossibility.

## Contents

| File | What it is |
|---|---|
| `ozaki_rns_attention_sm86.py` | The benchmark: fused Triton Ozaki split GEMM, `rns62`/`rns84` INT8-TC CRT kernels, hybrid outlier router, max-shifted binary64 softmax, NVML telemetry |
| `RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json` | Original historical GPU receipt (G3 PASS was hard-coded, not a test); measurements not replayed |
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

Expected stdout SHA-256: `c55c09334c339a8435e1ad473951e10fb6959b6b1db1e3a27f63fe36d22fb6cb`. The verifier checks synthetic arithmetic and fault controls, consistency of the embedded ULP-table copy, receipt tags and flags, and two exported 8×8 corners of N=64 seed-101 witnesses against Fraction. It does not verify full benchmark cells, gate verdicts, timings, crossover sweeps or GPU fault injections. The CUDA 13.3 ULP figure is an observed maximum from a different configuration; the archived run records torch 2.15.0+cu132, runtime version unknown.

## Telemetry summary (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

- Mean NVML power `55.185 W` over `104.367 s` wall time (`5,759.56 J`).
- Peak VRAM `1,444.16 MiB` (strictly under `4 GiB`); post-teardown allocated and reserved bytes both `0`.
- Archived receipt reports 6/6 GPU negative controls caught (not independently replayed).
