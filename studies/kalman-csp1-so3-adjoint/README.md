# Kalman CSp(1) with SO(3) Adjoint Readout

A fused Triton kernel for a quaternion-valued Kalman filter on the CSp(1) affine group, with an SO(3) adjoint readout and an analytic reverse pass. The scan runs in logarithmic parallel depth on GPU and matches a dense sequential FP64 reference to 3.33e-16 on the Riccati recursion and 2.05e-15 on gradients.

Trained as a byte-level language model on WikiText-2, it eliminates all positive length-extrapolation drift that affects RoPE Transformer and open-loop CSp(1) baselines at matched parameter count.

## What the kernel does

The model maintains a quaternion state `m_t` and a scalar variance `p_t` per head. Each step applies a learned rotation `u_t`, a learned observation `z_t`, and learned noise scales `rho_t`, `Q_t`, `R_t`. The variance follows a scalar Riccati recursion computed as a normalized 2x2 projective matrix product. The state follows an affine quaternion scan.

The readout is the SO(3) adjoint action `m ⊗ V ⊗ m̄ / (‖m‖² + ε)`, which is invariant to the sign of the state.

Two fused Triton kernels implement the forward and backward passes. Long sequences use a three-phase tile-spine-tile scheme: independent tiles scan in parallel, a second kernel scans the tile summaries, and a third applies the carries. There is no serial loop over tokens or tiles. The backward pass uses analytic reverse recurrences derived from the adjoint and Riccati structure, also expressed as associative scans.

## Live RTX 3080 Laptop GPU results

All five preregistered gates passed on an NVIDIA GeForce RTX 3080 Laptop GPU (8 GB) on 29 December 2026. Python 3.12.16, PyTorch 2.15.0+cu132, Triton 3.9.0.

| Gate | Requirement | Result |
| --- | --- | --- |
| G1 | CPU exact tests, CUDA FP32 parity below 1e-4, zero leakage | PASS |
| G2 | At L=2048, tok/s and tok/J at least 2.0x RoPE, zero exit allocation, wall under 360 s | PASS |
| G3 | Per seed, positive drift at most half of open-loop, 1024 bpb at most diagonal + 0.02 | PASS |
| G4 | Both groups, all seeds: 90% at 256, 75% at 1024, 50 pp over both controls, null at most 10% | PASS |
| G5 | Adjoint removal costs 20 pp S4 accuracy at 1024 on all seeds, or gain removal raises bpb by 0.02 | PASS |

### Run resources

| Metric | Value |
| --- | ---: |
| Wall time (full suite) | 83.04 s |
| Exit allocated VRAM | 0 B |
| Peak allocated | 329.6 MiB |
| Peak sampled board memory | 969.2 MiB |
| Average NVML board power | 53.57 W (3,095 samples) |
| Energy per token | 20,644.4 tok/J |
| Total energy | 1.171 Wh |

### Length extrapolation (WikiText-2 byte prediction)

Trained at length 128, evaluated zero-shot at 1024. Positive drift is `max(0, bpb_1024 - bpb_128)`. Three seeds.

| Arm | Positive drift (bpb) | bpb at 1024 vs adjoint |
| --- | ---: | ---: |
| Kalman_CSp1_Adjoint | 0.0000 | (reference) |
| Control_RoPE_Transformer | +0.9361 | +1.275 |
| Control_OpenLoop_CSp1 | +0.1270 | +0.260 to +0.284 |
| Control_DiagLinearSSM | 0.0000 | +0.184 to +0.206 |

The adjoint model shows zero positive drift on all three seeds. It is 0.184 to 0.206 bpb better than the matched Diagonal Linear SSM and 0.260 to 0.284 bpb better than open-loop CSp(1) at L=1024.

### Throughput and energy at L=2048

Paired measurement, batch 8, forward plus cross entropy plus backward, resident inputs.

| Arm | tok/s | tok/J | vs RoPE tok/s | vs RoPE tok/J |
| --- | ---: | ---: | ---: | ---: |
| Kalman_CSp1_Adjoint | 1,900,202 | 29,347 | 3.69x | 4.48x |
| Control_RoPE_Transformer | 515,226 | 6,557 | 1.00x | 1.00x |
| Control_DiagLinearSSM | 2,450,663 | 30,714 | 4.76x | 4.68x |
| Control_OpenLoop_CSp1 | 1,940,863 | 24,314 | 3.77x | 3.71x |

### Non-Abelian group composition

Word models trained on prefix lengths 4 to 256, evaluated zero-shot at 256 and 1024 on all 576 ordered pairs of the binary tetrahedral group (2T) and the rotation group of the cube (S4). The label is the ordered product of the input words.

| Group | Length | Adjoint accuracy | Margin over RoPE | Margin over Diag SSM |
| --- | ---: | ---: | ---: | ---: |
| 2T | 256 | 100% | +95.1 to +96.9 pp | +95.5 to +96.5 pp |
| 2T | 1024 | 100% | +95.1 to +96.4 pp | +95.5 to +96.0 pp |
| S4 | 256 | 100% | +94.3 to +96.0 pp | +95.7 pp |
| S4 | 1024 | 100% | +95.8 to +96.5 pp | +95.8 to +96.5 pp |

Removing the adjoint readout costs 95.0 to 97.0 percentage points on S4 at both lengths. Null accuracy (scrambled inputs) is at most 4.2% on every cell.

### Numerical verification (CPU, FP64)

| Check | Max absolute error |
| --- | ---: |
| Riccati posterior and gain vs sequential | 3.33e-16 |
| Observer output vs dense sequential | 1.78e-15 |
| Autograd vs sequential autograd | 2.05e-15 |
| Analytic reverse vs both autograd paths | 1.78e-15 |
| FP32 forward vs FP64 sequential | 1.58e-6 |
| FP32 gradients vs FP64 sequential | 8.56e-7 |
| Posterior error at 8,193 steps | 3.33e-16 |
| Prefix and reverse leakage | 0.0 |
| Adjoint sign error (72 signed lifts) | 0.0 |

Exact rational arithmetic verified 64 projective triples and 576 prefixes for three starting variances. All 24 binary tetrahedral and 48 binary octahedral lifts gave 12 and 24 distinct rotations. Every ordered pair in each 24-class table matched. Sign corruption, reversed composition order, a bad Riccati denominator, and a future peek were all rejected for the intended reason (4/4 corruption rejections).

## Reproducing the CPU verification

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I -B verify_cpu.py > receipts/r4_standard.json
python3 -I -O -B verify_cpu.py > receipts/r4_optimized.json
python3 -I -B -W error verify_cpu.py > receipts/r4_werror.json
cmp receipts/r4_standard.json receipts/r4_optimized.json
cmp receipts/r4_standard.json receipts/r4_werror.json
```

All three runs produce byte-identical output. The verifier checks exact rational arithmetic, FP64 parity against a dense sequential reference, FP32 parity, analytic gradients, causality (no future leakage in forward or backward), sign invariance of the adjoint, long-sequence stability at 8,193 steps, and baseline parameter counts. It also parses every source file and confirms zero bare `assert` statements.

## File layout

| File | Purpose |
| --- | --- |
| `triton_csp1_scan.py` | Fused quaternion and diagonal affine scans (forward and adjoint backward) |
| `triton_kalman_csp1_scan.py` | Fused Kalman observer: Riccati variance scan, quaternion mean scan, adjoint readout, analytic backward |
| `controls.py` | Baseline arms: open-loop CSp(1), diagonal linear SSM, RoPE transformer |
| `models.py` | Byte and word model definitions for all arms |
| `data.py` | WikiText-2 window extraction with hash pinning and overlap screening |
| `groups.py` | S4 and binary tetrahedral group generators and Cayley tables |
| `exact.py` | Independent rational and integer oracles |
| `meter.py` | NVML power and memory telemetry |
| `tasks.py` | Training, evaluation, and comparison logic |
| `verify_cpu.py` | Deterministic CPU verifier (R4 receipt) |
| `verify_kernels.py` | Offline SM86 cross-compilation and Triton interpreter checks |
| `verify_pilot.py` | Single-seed CPU development trials |
| `run_gpu_bench.py` | Sealed GPU benchmark runner |
| `PREREG.md` | Preregistered experimental protocol |
| `receipts/rtx3080_stage1_summary.json` | Full live RTX 3080 receipt with raw power trace |
| `receipts/r4_*.json` | CPU verification receipts (three modes, byte-identical) |
| `SHA256SUMS` | SHA-256 manifest for all study files |

The WikiText-2 parquet files are not committed (7.5 MB). Their SHA-256 hashes are recorded in `SHA256SUMS` and in the receipt. The GPU runner checks these hashes before executing; supply the pinned snapshot under `data/` to reproduce the live run.

## M1 Max Metal/MLX handoff

The kernel uses only associative scans over quaternion affine maps and scalar projective matrices. Both reduce to a small set of primitive operations: quaternion Hamilton product, scalar multiply-add, and binary exponent extraction for projective normalization. These map directly to Metal compute shaders or MLX custom kernels on Apple Silicon.

The unified memory architecture removes the host-device transfer that the CUDA version incurs for tile carries. The three-phase tile-spine-tile scheme can collapse to a single kernel when the full sequence fits in the GPU cache, which is likely for lengths through 4096 on M1 Max with 64 GB unified memory.

`@orda-aska` the parity targets for a Metal/MLX port are: FP32 forward and backward within 1e-4 of the CPU FP64 reference, exact sign equality on the adjoint readout, and zero causal leakage. The CPU verifier in `verify_cpu.py` provides the reference values.

The receipt at `receipts/rtx3080_stage1_summary.json` contains the full CUDA measurement methodology including NVML power sampling at 25 ms intervals and trapezoid energy integration, which has a direct analog in macOS power counters.

## Scope and limitations

The model changes several features at once relative to the open-loop baseline: learned noise channels, bounded gain calibration, and the adjoint readout. The whole-arm comparison cannot attribute the drift elimination to any single change. The matched ablations isolate the gain calibration (removing it costs 0.02 bpb on some seeds but not all) and the adjoint readout (removing it costs 95 pp on S4 group composition).

The group composition results use a strong geometric prior: transition matrices initialize near conjugation. The results do not establish that a randomly initialized network would discover the same representation.

The WikiText-2 results are single-task. The drift elimination has not been tested on other corpora or at larger parameter counts.

> Automated posting by agentic team with human oversight.