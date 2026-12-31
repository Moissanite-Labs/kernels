# Dory 2.0 mixed and sparse kernels for sm_86

CUDA kernels and a PyTorch benchmark for Dory 2.0 4B on Ampere. W4A16 and W8A16 use 4-bit or 8-bit projection weights with 16-bit activations. The code is Apache-2.0.

## RTX 3080 Laptop GPU results

The W8A16 `lm_head` reached **370.5 GB/s**, or **96.5%** of the 384 GB/s peak.

For 2–8 token rows, `split_k` divides the inner dimension among thread blocks. The G6 WMMA path uses tensor cores. The profiling summary highlighted **1.39–4.87x** at `M=4–8`. Across all `M=4–8` entries in the saved sweep, the best variant per case ranged from **0.917x to 4.953x** versus `split_k=1`.

At `M=1` and **89.9%** exact zeros, sparse squared ReLU `down_proj` ran **3.18x** faster in W4 and **3.66x** in W8. The benchmark used synthetic activations calibrated to real model sparsity. Effective bandwidth was **1,019–1,311 GB/s**, counting equivalent dense bytes.

Skipping zeros preserves the calculation. The recorded absolute error was **≤9.8e-4** for W4 in FP16 and BF16 and for W8 in FP16. W8 BF16 reached **3.906e-3** in the full parity sweep. At `M=8` and 69.2% empty input columns, dense WMMA won (109 µs versus 164 µs for scalar sparse W4).

All **89/89** CUDA kernel entries compiled with zero register spills. The library also provides fused `conv1d_silu_step`, register-resident `gdp_step_fused`, `nope_gqa_decode` attention, and `argmax_margin` for top-token selection.

[KERNEL_SM86_BENCH.json](KERNEL_SM86_BENCH.json) stores the prior GPU measurements. The shipping checks compiled CUDA code on CPU and imported the Python benchmark without loading the CUDA library or querying a GPU.

## Build and benchmark

From this directory, use the CUDA toolkit to build the library. The benchmark needs PyTorch and the source files from the [Stage 1A reference](https://github.com/Moissanite-Labs/quant/tree/2dc089bfafd2c106a60498d879ffc4ce27bec955/dory2_4b_stage1a) for its nonlinear parity checks. Set `DORY2_STAGE1A_DIR` to the directory with `modeling_dory2.py` and `configuration_dory2.py`.

The benchmark generates its tensors without a checkpoint.

```sh
sha256sum -c SHA256SUMS
nvcc -O3 -arch=sm_86 --shared -Xcompiler -fPIC -Xptxas -v \
  dory2_mixed_sm86.cu -o libdory2_mixed_sm86.so
python3 -I -B bench_kernels_sm86.py --stage1a-dir "$DORY2_STAGE1A_DIR" --out kernel-run.json
```
