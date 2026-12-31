# Packed Inkling CPU kernels and the O(5) crossover

This study applies packed Inkling-2-Mini experts to one token on a CPU and measures four ways to apply a five-dimensional orthogonal transform. The expert kernel unpacks weights inside the dot product. The transform benchmark tests when a block of Householder reflections is cheaper to apply than a precomputed dense matrix.

## Packed expert kernel

NVFP4 uses E2M1 codes, low nibble first, with one E4M3FN scale per 16 weights and an FP32 outer factor. MXFP8 uses E4M3FN codes with one E8M0 scale per 32 weights. Both paths round dequantised weights to BF16 and accumulate in FP32. Gate and up rows are interleaved in the 2,304 × 2,304 projection. The down projection is 2,304 × 1,152.

The C11 kernel has a scalar path and an AVX2/FMA path. A native build uses AVX-512F for MXFP8 when available. OpenMP distributes routed experts across threads, then the kernel sums them in ascending expert order.

## Synthetic verification and local replay

Run from the repository root with GCC, its OpenMP runtime, Python 3 and NumPy.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
python3 -I -B studies/inkling-cpu-packed-w4/verify_kernels.py
```

The default run builds both C sources in a temporary directory and uses deterministic synthetic inputs. It checks 15,925,248 unpacked integer codes per backend, bit-for-bit BF16 decode and exactly representable packed matvecs. A NumPy reference checks the full expert slice with a tolerance because SIMD changes the summation order. CI compares the JSON byte for byte across three isolated Python modes.

The original eight-thread replay on an Intel Core i9-11900H took 3.327 ms for NVFP4 and 4.242 ms for MXFP8. Each call applied eight resident experts to one token. The weights were synthetic and followed the checkpoint layout. The original replay checked 15,925,248 exact codes per backend and measured a maximum absolute output error of 3.81e-6 against a CPU PyTorch reference.

Pass `--hf-cache` to benchmark weights read from an existing Inkling-2-Mini checkpoint. The command uses the cached shard bytes from layers 0 and 20 and reports fresh eight-thread timings and error against NumPy. The timings depend on the machine and include only the expert slice. A hub cache root selects the pinned snapshot. A path to a compatible snapshot also works.

A local checkpoint run on an i9-11900H measured 1.914 ms for NVFP4 and 3.788 ms for MXFP8. It checked 15,925,248 unpacked codes and measured a maximum absolute output error of 6.10e-5.

```sh
python3 -I -B studies/inkling-cpu-packed-w4/verify_kernels.py --hf-cache /path/to/hub
```

## O(5) at dimension five

Block-UT Householder-WY represents up to five successive reflections as a compact update. It stores a unit triangular factor and applies it by forward substitution. The comparison includes sequential reflections, a precomputed dense 5 × 5 matrix for the same transform, and a Givens control. The control rotates two coordinate pairs and can flip the fifth coordinate, so it covers a restricted family of O(5) transforms.

The original benchmark used one CPU thread and timed the application of precomputed factors. At 64 heads and five reflectors, the recorded rates were as follows.

| Precision | WY | Sequential | Dense | Givens |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 396.5 | 573.5 | 841.4 | 3,339.5 |
| FP64 | 198.0 | 308.7 | 562.2 | 1,812.3 |

Rates are in millions of head operations per second. At this point, WY took 2.1–2.8 times as long as dense and about nine times as long as the Givens control. WY beat dense at one reflector in the original sweep, while sequential reflection beat WY throughout. Across 1,000 longer and shorter chains, every determinant sign agreed. The orthogonality error crossed the original thresholds in 7 FP64 and 282 FP32 chains.

The verifier checks orders zero through five against a NumPy reference and uses signed-axis fixtures for bit-for-bit matvec checks. To measure the crossover on your CPU, run the optional sweep over 64, 256 and 1,024 heads with one, three, four and five reflectors. The sweep excludes preparation and uses positive parity for the Givens control.

```sh
python3 -I -B studies/inkling-cpu-packed-w4/verify_kernels.py --o5-benchmark
```
