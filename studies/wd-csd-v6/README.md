# WD-CSD v6: Hybrid Ball and Asymmetric INT8 Box KV Decode

Exact-bound sparse attention decode in Triton using 264 bytes of metadata per 32-token cluster (combining a spherical ball bound with an asymmetric INT8 axis-aligned box and one real-key pivot anchor). It skips clusters proven to carry negligible softmax mass, with zero certificate violations against FP64 references in the 48 records that carry checks (24 per version) in `GPU_BENCH_RESULTS_V6.json`.

## Live RTX 3080 benchmark

These measurements predate the overflow checks below. The original run used one `NVIDIA GeForce RTX 3080 Laptop GPU` (`torch 2.15.0+cu132`, `triton 3.9.0`, `BC=32`, `D=128`, `EXIT_VRAM_MIB = 1.0625`, `0` violations in 48 checks among 63 records).

End-to-end times use CUDA Graph replay (`end_to_end_graph_us`). Per-stage timings report both standalone 1-kernel CUDA Graphs (`stage_graph_us`) and eager-inclusive events (`eager_inclusive_us`).

| Regime (`N`, Flash `us`) | Arm | Graph (`us`) | vs Flash | vs `v5.1` | Pruned | Energy (`mJ`) | `stage_graph_sum` / `eager_stage_sum` (`us`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `onesided_skewed_128k` (`131072`, `1518.39`) | `v6 Mode B I8K/I4V` | `235.52` | `6.447x` | `11.955x` | `98.05%` | `19.05` | `238.18` / `244.86` |
| `onesided_skewed_128k` (`131072`, `1518.39`) | `v6 Mode B BF16` | `310.37` | `4.892x` | `14.800x` | `97.52%` | `26.23` | `314.17` / `313.34` |
| `anisotropic_outlier_128k` (`131072`, `1519.31`) | `v6 Mode B I8K/I4V` | `326.45` | `4.654x` | `8.458x` | `95.56%` | `27.16` | `330.21` / `312.32` |
| `anisotropic_outlier_128k` (`131072`, `1519.31`) | `v6 Mode B BF16` | `572.00` | `2.656x` | `6.234x` | `93.59%` | `49.67` | `568.42` / `570.37` |
| `isotropic_passkey` (`131072`, `1511.94`) | `v6 Mode B BF16` | `206.75` | `7.313x` | `1.040x` | `98.92%` | `17.10` | `208.27` / `216.06` |
| `isotropic_passkey` (`131072`, `1511.94`) | `v6 Mode B I8K/I4V` | `186.68` | `8.099x` | `0.957x` | `98.90%` | `16.00` | `189.02` / `196.61` |
| `dory2_4b_l5_nope` (`8192`, `124.52`) | `v6 Mode B I8K/I4V` | `79.97` | `1.557x` | `0.963x` | `65.95%` | `6.66` | `82.74` / `175.10` |
| `dory2_4b_l5_nope` (`8192`, `124.52`) | `v6 Mode B BF16` | `132.40` | `0.940x` | `0.948x` | `65.87%` | `10.71` | `128.78` / `206.78` |

## Trade-offs

- **Isotropic `128K` `I8K/I4V`:** `v6 Mode B` (`186.68 us`) is `+8.11 us` slower than `v5.1 Mode B` (`178.57 us`), trading a small spherical screen overhead for `6.23x` to `14.80x` speedups on outlier and skewed keys.

- **Small-`N` real layer (`Dory L5 8K`):** `v6 Mode B I8K/I4V` (`79.97 us`) is `+2.99 us` (`3.9%`) slower than `v5.1` (`76.98 us`) due to screen overhead. Notice also how `eager_inclusive_us` (`175.10 us`) absorbs Python/CUDA launch gaps that `stage_graph_us` (`82.74 us`) excludes.

- **Stage timing note:** `stage_graph_us` wraps each stage (`screen`, `compact`, `gather`, `reduce`) in its own 1-kernel CUDA Graph so `stage_graph_sum_us` matches `end_to_end_graph_us` closely. `eager_inclusive_us` includes host launch overhead and is recorded separately to avoid mixing timing modes.

## Reproduce (CPU-only)

```sh
cd studies/wd-csd-v6
./check.sh
```

The CPU replay needs PyTorch, NumPy, packaging and Triton 3.7.1 or newer. The script hides CUDA and runs the exact verifier, the benchmark dry run and `test_v6_cpu.py` under `-I -B`, `-I -O -B` and `-I -B -W error`. It compares stdout byte for byte and checks the file hashes. The CPU tests require Triton's interpreter and run all four production kernels. Missing dependencies fail the check.

An index needs at least one token. Optional lengths are a snapshot of an int32 or int64 tensor of shape `[B, H_q]` on the query device, with values from zero through N. Bind again to change them. A zero length gives a zero row. A nonfinite live screen bound poisons the row (count `-1`, NaN output), even if another cluster has a finite anchor.

Index integrity is verified by a keyed MAC over each tensor's `data_ptr`, `_version`, shape, stride, dtype and device. In-place writes through the normal tensor API (for example `fill_`, `copy_`) bump `_version` and are caught on the next bind or run. Writes through `.data` (for example `.data.zero_()`) bypass `_version` tracking and are not detected. Do not mutate index tensors through `.data` after building the index.

Re-running the `dory2_4b_l5_nope` live GPU suite requires a local `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` cache and its companion calibrator module.
