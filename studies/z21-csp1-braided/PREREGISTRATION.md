# Preregistration · 29 December 2026

**Frozen before any device execution.** The unit of the primary comparison is a completed projection. The model, training, energy and cached byte diagnostics are separate. The [Apple track](M1_MAX_HANDOFF.md) has its own primary and backend controls. There is no pooled platform win.

## Claim and rejection rule

At K = N = 4096, M = 1, compare eight distinct weights on one shared input in one queue, synchronizing once per arm. This is the primary RTX throughput cell. With 8.5 MiB of packed codes and gains across eight layers, the working set exceeds the historical 4 MiB L2. Cache misses still require counters. The corresponding Apple queue has 64 distinct weights to exceed the larger system cache.

1. Time **z21_q**, including signed activation rotation, lookup, dequantization, the 21 products, recombination, reduction and stores.
2. In each round take the faster of **zorn_q**, which uses the same format, rotation and 32 direct products, and **dense_q_core**, which gets an already rotated input and expanded half matrix. The latter gives a conservative comparison with the dense product. The stored numbers are synchronized wall microseconds per projection.
3. Divide the faster control time by the candidate time. Require median paired ratio **strictly above 1.10** and at least **16 of 21** individual ratios above 1. Require completion, finite parity within all registered tolerances, device and seal checks and resource limits. Call a success CANDIDATE. Otherwise KILL the speed claim or invalidate a broken run. Retain every trial. No post hoc changes of dtype, seed, kernel, layer count, device, baseline or primary cell.

A direct win over dense with a rank-21 loss supports investigating tying alone. No result here can establish better language quality. Reporting speed versus unconstrained dense requires comparable quality on a separate trained workload.

## Frozen RTX workload

Use PyTorch 2.15.0+cu132, Triton 3.9.0 and Python 3.12.16 for the local reference. Use contiguous row-major arrays, one CPU thread, highest FP32 matmul precision, no autocast, no TF32, no reduced-precision FP16/BF16 GEMM reduction and no CUDA graphs. The fused scan disables floating point contraction in its launches. The Z21 kernels enable it for their Triton projections. PyTorch F.linear is the dense CUDA library control. Confirm cuBLAS versus cuBLASLt dispatch and Tensor Core use with a separate trace before attributing results to any particular instruction.

* **Forward.** In order, (M, queue depth) = (1,1), (1,8), (16,1), (256,1), (1024,1). Reset CPU generator to 28 each cell. Draw standard normal X then sequential W scaled by sqrt(2/K), both rounded to FP16. Use a separate sign generator seeded 28. Every queue entry has fresh weights and the same input. Build every dense expansion and pack outside timed loops.
* **Other arms.** Compare raw z21 against zorn and fp16. Record bf16 with its own rounded operands. Include rotate and z21_q_core with pre-rotated X. Record packed versus fastest raw dense as a timing comparison of **different numerical functions**. No Deconv fitting in the primary. Log relative L2 change from raw to decoded on all fixtures.
* **Parity.** Check each arm on every fixture before timing. Compare to CPU FP32 matrix products built from independent direct Zorn blocks with the same rounded operands. Check shape, finite output and dtype. Require relative L2 at most 0.003 for FP16 and rotation, 0.01 for BF16. The denominator is floored at 1e−20. Quantization error versus the raw projection is separate.
* **Timing.** After compilation and parity run five untimed rounds, then 21 paired rounds, cyclically rotating insertion order by round number, starting at −5. Synchronize before each trial. Use host perf_counter around start-event recording, all calls, end-event recording and final device synchronization. Retain outputs to completion. Report both wall and CUDA-event times. Events may include host queue gaps. No subtraction of empty-loop overhead. Timing includes intermediate allocation and layout work. Report cold preparation separately if measured.
* **Training diagnostic.** K = N = 4096, M = 256 and 1024, CPU seed 285. Compare FP32 master parameters with half product GEMMs in free dense, tied expansion and 21 batched GEMMs. Charge transforms, casts, contiguous copies, forward, input and weight vector-Jacobian products. No optimizer, data load or gradient accumulation. Compare all three tensors to FP32 autograd for the corresponding free or tied parameterization, relative L2 ≤0.01 each. The fused inference kernel has no backward. This probe can only support a projection-level training result.
* **Scan diagnostic.** Seed 286, shape [2,L,32,4] with L = 129, 1024, 2048. Normalize random multipliers to length 0.97. Compare the CSp(1) scan forward and both derivatives against an independently coded PyTorch doubling scan on the same normal injections and output cotangents. Require relative L2 ≤1e−4. No attention speed claim.
* **Integrated block.** Seed 287, batch 1, width 512, 128 heads, 1024 tokens. Compare packed and pre-expanded decoded maps in the same braided block with the same activation rotation. Time full prefill and a one-token step from the identical 1023-token state. Require relative L2 ≤0.003 at both outputs.
* **Byte LM.** Seed 288, two layers, width and FF width 512, 128 heads, random weights, fixed random byte stream. Check 64-byte prefill and 32 cached next-byte steps starting from the same expanded prefix state. Propagate each arm's own new state. Require logit relative L2 ≤0.01. Exclude prompt generation and prefill from decode timing. Retain and stack all 32 logits. That wall time is per sequence, unlike the projection queue. Report 32 divided by seconds for cached byte tokens/s. These are teacher-forced synthetic tokens with no sampling or tokenizer. No generative quality claim.

## Energy and validity

Outside primary samples, on the eight-weight queue run dense_q_core, z21_q, zorn_q and fp16, then in the LM test packed and expanded. Each has ≥0.5 s warmup and ≥2 s measurement with synchronization after every queue or 32-step stream. Sample UUID-specific board watts, used MiB, SM and memory MHz and °C via nvidia-smi with 50 ms pauses. Integrate gross watts by trapezoids over monotonic sample times with constant edges. Require ≥8 readings, max gap <0.4 s and finite values. Recompute from raw samples. Missing power invalidates energy comparisons. It cannot award or rescue a latency win. Keep the power status separate. Report projections/J or cached byte tokens/J as appropriate. Board power includes idle and display load. Never compare these readings directly with whole-Mac energy.

Use only the exact RTX Laptop SKU, SM 8.6, 7.5–8.1 GiB visible capacity, single exposed board. Allocator cap 3.5 GiB, peak reserved <4 GiB, suite <510 s from after setup and outer timeout 535 s. Record UUID, framework versions, manifest digest, durations and memory. Record AC status, power profile, display and background load alongside the receipt. If interrupted, keep the incomplete receipt. No replacement of a first result. No unsupported peak-bandwidth or zero-spill claims from timing alone. Separately inspect L2/DRAM read/write counters, achieved clocks, occupancy, spills, tensor instructions and warp stalls. Profile in a distinct diagnostic run with a new receipt.

## Release checks and launch

The following two checks are CPU only. The local interpreter is required for the CUDA runner's smoke mode. Apple smoke uses only Python and PyTorch.

```bash
export CUDA_VISIBLE_DEVICES=""
./verify.sh
"python3" -I -B run_cuda_bench.py --smoke
```

**Future GPU slot only.** Use a fresh shell, selecting device 0 only when assigned that index. This command has not run yet.

```bash
(
  set -euo pipefail
  sha256sum -c PREREG_SHA256SUMS
  sha256sum -c SHA256SUMS
  test ! -e gpu/VERDICT.json
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export PYTHONDONTWRITEBYTECODE=1 TRITON_DEFAULT_FP_FUSION=1
  unset TRITON_INTERPRET TRITON_FORCE_DISABLE_FP_FUSION
  py="python3"
  "$py" -I -B run_cuda_bench.py --device cuda
)
```

The runner checks the preregistration before and after the device workload and opens gpu/VERDICT.json exclusively. Read the JSON even on exit 1, which can mean either a scientific KILL or an exception. Missing, ERROR and INCOMPLETE receipts invalidate the run. Preserve stderr. The independent handoff is [M1_MAX_HANDOFF.md](M1_MAX_HANDOFF.md).

## Subsequent learning gate

This is a design for a follow-up experiment, outside the hardware microbenchmark. Freeze the dataset digests, train/validation split, token budget, memory ceiling and minimum wall budget before fitting. Use the article-disjoint byte stream and seeds 2303, 2311 and 2333. Run untied dense at matched width and separately at matched trainable parameters, tied Zorn, compact O24, diagonal SSM and the same tied design with growth disabled. Repeat the four growth policies with a 40% split, common minibatch sequence and a fixed total clock including birth. Compare on identical validation bytes at 128, 512 and 1024. Require exact birth equality, live gradients, lower bpb than all other growth policies in every seed, and no more than 0.05 bpb degradation versus each matched control at any length. Test equal steps separately to isolate the extra training steps. Freeze indices and refit gains only on disjoint calibration samples. Require held-out improvement versus flat pack and mirrored-gain null before adopting refit. Reject any deployment claim without matched quality and a full decode comparison including tokenizer, readout, state, sampling and energy.
