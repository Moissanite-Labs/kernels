# Dory 2.0 4B kernels for `sm_86`

This directory contains Apache-2.0 CUDA kernels for Dory 2.0 4B linear layers with 4-bit weights and 16-bit activations (W4A16). It also contains a CPU suffix automaton that looks up continuations in recent tokens and a verifier that checks draft tokens against the target.

## RTX 3080 results

The CUDA benchmarks use the Dory 2.0 4B layer dimensions and generated weights on an RTX 3080 Laptop GPU.

| Measurement | Result |
| --- | --- |
| `lm_head` at `M=1` | 369.2 GB/s, or 96.1% of the 384 GB/s rated peak |
| 124-layer linear body at `k=4`, `M=1` | 13.71 ms from summed projection timings. CUDA graph replay took 13.98 ms fused and 14.54 ms unfused in wall time. |
| Linear body at `M=16`, G6 WMMA split-K | 27.72 ms from summed projection timings |

The warmed C suffix automaton path took 10.077 µs at p95. The CPU verification harness found 0 greedy mismatches across 12,800 checks, including forced draft rejections. The timing and validation records are in [GPU_SM86_BENCH.json](GPU_SM86_BENCH.json), [CPU_LATENCY_BENCH.json](CPU_LATENCY_BENCH.json), and [CPU_R4_RESULTS.json](CPU_R4_RESULTS.json).

## Run the checks

From this directory, use Python with PyTorch and a C compiler with address and undefined behavior sanitizers. The bundled shape file contains tensor names, dtypes, and dimensions.

```sh
sha256sum -c SHA256SUMS
make test-cpu
```

For the GPU benchmark, use an `sm_86` GPU with CUDA, PyTorch, and Triton. The benchmark writes a separate report.

```sh
make test-gpu GPU_OUT=/tmp/dory2-sm86-bench.json
```

W8A16 kernels, split-K tuning for `M=4..8`, and live end-to-end generation with the kernel and draft path are next.
