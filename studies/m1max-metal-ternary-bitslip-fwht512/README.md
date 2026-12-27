# Apple7 Metal Ternary Bit-Slip, 5-Trits/Byte Packing, and Zero-TGEM FWHT-512

This clean-room study builds and benchmarks packed ternary matrix-vector multiply (GEMV) kernels and 512-point Fast Walsh-Hadamard Transforms (`FWHT-512 + D_512`) on an Apple M1 Max GPU (32-core Apple7, 32,768 B max threadgroup memory or TGEM per threadgroup).

It tests 5-trits/byte base-3 weight packing (`143/80 = 1.7875 bits/w`), hybrid 1 KiB lookup table plus IEEE-754 binary16 bit-slip decoding (`mask 0xC000C000`), and binary16 versus FP32 gain tables across four Apache-2.0 shapes (`2560x2560`, `4096x2560`, `10240x2560`, `2560x10240`) from Moissanite-Labs/kernels#52.

## Summary of Live Hardware Findings

All 48 timed rows across `fwht512_apple7_bench.csv` (24 rows) and `ternary_gemv_shapes_apple7.csv` (24 rows) ran with the GPU frequency classifier locked in `P6` (`1296.0 MHz`, `>= 85%` active duty, `>= 90%` P6 active residency).

Every cold-DRAM GEMV arm streams from an `87.50–150.00 MiB` ring buffer (above M1 Max's 48 MiB System Level Cache) over `109.32–779.59 ms` `IOReport` windows with strict Tick-2 `AppleSMC` reads (`PHPC > 0` and `PMVR > 0` on 24/24 rows).

- **FWHT-512 register-only vs radix-2 TGEM:** Zero-TGEM `FWHT-512 + D_512` (`0 B` TGEM, 16 floats/lane) matches radix-2 TGEM bit-for-bit (`0.000e+00` diff, `6.22e-07` max error vs FP64, `7.15e-07` round-trip error) and beats 10-barrier radix-2 TGEM by `1.04x–1.97x` across all 6 regimes.
- **FWHT-512 radix-8 TGEM beats register shuffles:** A 2-barrier radix-8 TGEM kernel (`2,048 B`, `H_8 x H_8 x H_8`) beats zero-TGEM registers on all 6 regimes (`1.10x–1.61x`: `2.55` vs `3.09 us` at `K=2560`; `107.81` vs `141.25 us` over 64 iters, `1.37x–2.58x` over radix-2). Zero-TGEM registers win only when TGEM must stay free.
- **Cold-DRAM ternary GEMV and physical `DCS RD`:** Dense FP16 (`16.0 bpw`) saturates LPDDR5 at `322.1–349.3 GB/s` (`40.70–150.13 us`). Packed 5-trits/byte (`1.7875 bpw`) cuts physical `IOReport` `DCS RD` DRAM reads by `8.29x–8.50x` (`50.21 -> 5.91 MiB` on `10240x2560`).
- **Bit-slip vs base-3 division and fused FWHT:** Integer base-3 division (`packed_5t_branch`) runs `0.74x–0.85x` vs FP16. Hybrid 1 KiB LUT plus `0xC000C000` bit-slip (`packed_5t_bitslip`) beats branch by `2.70x–3.17x` and FP16 by `1.99x–2.65x` (`20.50–63.49 us`), cutting `PHPC + PMVR` rail-sum energy by `2.25x–2.57x`. Fused `FWHT-512` adds `1.70–3.19 us` (`1.72x–2.56x` vs FP16).
- **Unpacked 2-bit bit-slip vs checked 5-trits/byte:** Unpacked 2-bit (`2.1875 bpw`, `+22.4%` weight bytes, no illegal codes) hits `141.0–197.5 GB/s` (`3.20x–4.14x` vs FP16, `1.54x–1.66x` vs checked `packed_5t_bitslip`), cutting `IOReport` GPU energy by `1.51x–1.56x` and `PHPC + PMVR` rail-sum energy by `3.19x–3.38x`.
- **Poison-check cost and decode ALU ceiling:** Removing runtime illegal-byte checks in a matched `packed_5t_bitslip_unchecked` arm reaches `15.11–49.34 us` (`96.9–128.5 GB/s`, `2.69x–3.29x` vs FP16), narrowing the 2-bit gap to `1.19x–1.26x`. Fail-closed poison tracking causes `54.3%–69.1%` of the checked 5t-vs-2b gap; all ternary arms remain decode-ALU bound below dense FP16's `349.3 GB/s` DRAM rate.
- **128-prompt live parity gate and LUT drift:** Across 128 live prompts (`2560x2560`, 32 each of normal, 90%-sparse, `+-1000` outliers, and `1e-5` / subnormal), `packed_5t_bitslip` hits `128/128` Top-1 match against FP64 (`max rel RMSE = 1.19e-07`), `unpacked_2b_bitslip` (`128/128`), and `fwht512_plus_5t_bitslip` (`128/128`) with zero NaNs.
- **Binary16 vs FP32 gain LUT and fail-closed poison:** Binary16 gains `{635/1024, 1761/2048, 1147/1024, 379/256}` vs FP32 `{0.62, 0.86, 1.12, 1.48}` yield `2.33e-04–2.52e-04` rel RMSE across all 128 prompts (over `1,950x` above worst-case FP32 noise, `0.507` max abs diff on `+-1000` outliers). All 26 illegal-byte injections (`243..255` x 2 kernels) fail closed to `NaN` (`poison_count = 1`), while clean `242` passes with zero poison.

## Exact Integer and Rational Certificates

Both the C++ harness and pure-Python verifier prove all unit identities independently and save exact certificates in `data/ternary_bitslip_exact_certs.json`.

- **Base-3 5-trits/byte codec (`3^5 = 243`):** Codes `0..242` form an exact bijection with `{-1, 0, +1}^5` (`99.0602%` Shannon efficiency, `0` CPU and `0` GPU decode errors). Codes `243..255` (`13` illegal states) set poison bit 0 in the 1 KiB lookup table and fail closed.
- **Superblock rate (`143/80 = 1.7875 bits/w`):** One 640-weight superblock packs 128 trit bytes (`128 B`, 128-byte coalesced across 32 SIMD lanes) plus 5 groups of 128 weights (`5 x (1 B log-scale + 2 B 8x2-bit gains) = 15 B`), totaling `143 B / 640 w = 143/80 = 1.7875 bits/w`.
- **IEEE-754 binary16 bit-slip (`0xC000C000`):** Masking any 32-bit word with `0xC000C000` forces both 16-bit exponents into `{0, 16}` and clears both mantissas, giving `{+0.0, +2.0, -0.0, -2.0}`. Scaling by `0.5` yields exact `{+0.0, +1.0, -0.0, -1.0}` (`0x0000`, `0x3C00`, `0x8000`, `0xBC00`). Exhaustive CPU and GPU checks across all `65,536` 16-bit words emit `0` NaN, `0` Inf, `0` mismatches, and `[16384]*4`.

### Binary16 Dyadic Gain LUT vs FP32 Decimal Constants

| Code | Exact Rational | Binary16 Hex | Binary16 Decimal | FP32 Decimal | Delta (F16 - F32) | Rel. Drift (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `635/1024` | `0x38F6` | 0.62011718750 | 0.62 | +0.00011718750 | +0.0189% |
| 1 | `1761/2048` | `0x3AE1` | 0.85986328125 | 0.86 | -0.00013671875 | -0.0159% |
| 2 | `1147/1024` | `0x3C7B` | 1.12011718750 | 1.12 | +0.00011718750 | +0.0105% |
| 3 | `379/256` | `0x3DEC` | 1.48046875000 | 1.48 | +0.00046875000 | +0.0317% |

## Experiment 1: FWHT-512 Radix-2 TGEM, Radix-8 TGEM, and Zero-TGEM Registers

Full 24-row dataset: `data/fwht512_apple7_bench.csv` (`24/24` P6 locked). Every variant applies `D_512` and normalized Sylvester `H_512` (`rsqrt(512)`). Effective `R8 GB/s` counts logical read plus write bytes across on-chip caches and registers (exceeding M1 Max's 400 GB/s DRAM bus on resident workloads like `batch_4096blk` and `compute_64it`; `r2_raw` is `4.30 us` at `K=2560` and `278.52 us` at 64 iters).

| Regime | Blocks | Iters | `r2_raw` (us) | `r2_pad` (us) | `radix8` (us) | `reg_0B` (us) | Reg/R2 | R8/R2 | R8 GB/s | Max Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `decode_K2560` | 5 | 1 | 4.30 | 4.15 | 2.55 | 3.09 | 1.39x | 1.69x | 8.0 | 1.68e-07 |
| `decode_K4096` | 8 | 1 | 4.39 | 4.24 | 2.64 | 3.28 | 1.34x | 1.66x | 12.4 | 1.76e-07 |
| `decode_K10240` | 20 | 1 | 4.48 | 4.33 | 2.68 | 4.30 | 1.04x | 1.67x | 30.6 | 1.76e-07 |
| `batch_256blk` | 256 | 1 | 6.89 | 7.29 | 5.02 | 5.73 | 1.20x | 1.37x | 208.7 | 1.76e-07 |
| `batch_4096blk` | 4096 | 1 | 45.79 | 56.08 | 28.16 | 31.06 | 1.47x | 1.63x | 595.9 | 1.76e-07 |
| `compute_64it` | 512 | 64 | 278.52 | 381.69 | 107.81 | 141.25 | 1.97x | 2.58x | 1244.9 | 4.05e-06 |

## Experiment 2: Cold-DRAM Ring-Buffered Ternary GEMV

Full 24-row dataset: `data/ternary_gemv_shapes_apple7.csv`. All six arms share symmetric 4-row-per-SIMDgroup activation reuse (`64` threads/TG, `8` rows/TG) and FP32 accumulation. `IOReport` GPU energy measures isolated GPU power over `109.32–779.59 ms` bursts. `SMC Rail` (`smc_rail_sum_*`) is the `PHPC + PMVR` package plus memory VRM rail-sum estimate from a separate Tick-2 burst (system-total `PSTR` was not measured).

Compared with `dense_fp16` (`15.8–17.0 W` GPU, `30.9–32.9 W` `PMVR` at `322.1–349.3 GB/s`), `packed_5t_bitslip` raises GPU watts (`34.0–47.0 W`) while dropping `PMVR` (`19.4–22.8 W`). This keeps `IOReport` GPU energy near parity (`0.94x–1.00x`) while cutting `PHPC + PMVR` rail-sum energy by `2.25x–2.57x`.

| Shape | Arm | BPW | Median (us) | Speedup | Eff BW (GB/s) | DCS RD (MiB) | DCS Cut | IOR GPU (mJ) | SMC Rail (mJ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2560x2560` | `dense_fp16` | 16.0000 | 40.70 | 1.00x | 322.1 | 12.61 | 1.00x | 0.677 | 3.417 |
| `2560x2560` | `unpacked_2b_bitslip` | 2.1875 | 12.71 | 3.20x | 141.0 | 1.80 | 7.02x | 0.434 | 1.073 |
| `2560x2560` | `packed_5t_branch` | 1.7875 | 55.34 | 0.74x | 26.5 | 1.76 | 7.15x | 1.519 | 3.318 |
| `2560x2560` | `packed_5t_bitslip_unchecked` | 1.7875 | 15.11 | 2.69x | 96.9 | 1.49 | 8.44x | 0.643 | 1.264 |
| `2560x2560` | `packed_5t_bitslip` | 1.7875 | 20.50 | 1.99x | 71.5 | 1.52 | 8.29x | 0.688 | 1.434 |
| `2560x2560` | `fwht512_plus_5t_bitslip` | 1.7875 | 23.68 | 1.72x | 61.8 | 1.50 | 8.42x | 0.696 | 1.609 |
| `4096x2560` | `dense_fp16` | 16.0000 | 62.95 | 1.00x | 333.2 | 20.21 | 1.00x | 1.090 | 5.597 |
| `4096x2560` | `unpacked_2b_bitslip` | 2.1875 | 17.73 | 3.55x | 161.7 | 2.84 | 7.12x | 0.707 | 1.658 |
| `4096x2560` | `packed_5t_branch` | 1.7875 | 82.59 | 0.76x | 28.4 | 2.74 | 7.38x | 2.445 | 5.011 |
| `4096x2560` | `packed_5t_bitslip_unchecked` | 1.7875 | 21.76 | 2.89x | 107.7 | 2.37 | 8.54x | 1.025 | 1.942 |
| `4096x2560` | `packed_5t_bitslip` | 1.7875 | 29.39 | 2.14x | 79.7 | 2.42 | 8.35x | 1.092 | 2.492 |
| `4096x2560` | `fwht512_plus_5t_bitslip` | 1.7875 | 31.09 | 2.02x | 75.4 | 2.33 | 8.69x | 1.063 | 2.299 |
| `10240x2560` | `dense_fp16` | 16.0000 | 150.13 | 1.00x | 349.2 | 50.21 | 1.00x | 2.601 | 13.599 |
| `10240x2560` | `unpacked_2b_bitslip` | 2.1875 | 36.29 | 4.14x | 197.5 | 7.05 | 7.12x | 1.718 | 4.044 |
| `10240x2560` | `packed_5t_branch` | 1.7875 | 176.99 | 0.85x | 33.1 | 6.68 | 7.51x | 6.125 | 12.206 |
| `10240x2560` | `packed_5t_bitslip_unchecked` | 1.7875 | 45.60 | 3.29x | 128.5 | 5.87 | 8.55x | 2.633 | 4.712 |
| `10240x2560` | `packed_5t_bitslip` | 1.7875 | 56.67 | 2.65x | 103.4 | 5.91 | 8.49x | 2.761 | 5.284 |
| `10240x2560` | `fwht512_plus_5t_bitslip` | 1.7875 | 58.53 | 2.56x | 100.1 | 5.70 | 8.81x | 2.724 | 5.034 |
| `2560x10240` | `dense_fp16` | 16.0000 | 150.08 | 1.00x | 349.3 | 50.55 | 1.00x | 2.685 | 12.949 |
| `2560x10240` | `unpacked_2b_bitslip` | 2.1875 | 41.28 | 3.64x | 173.6 | 7.02 | 7.20x | 1.763 | 3.869 |
| `2560x10240` | `packed_5t_branch` | 1.7875 | 201.41 | 0.75x | 29.1 | 6.71 | 7.54x | 6.238 | 11.317 |
| `2560x10240` | `packed_5t_bitslip_unchecked` | 1.7875 | 49.34 | 3.04x | 118.7 | 5.85 | 8.64x | 2.594 | 4.546 |
| `2560x10240` | `packed_5t_bitslip` | 1.7875 | 63.49 | 2.36x | 92.3 | 5.94 | 8.50x | 2.777 | 5.065 |
| `2560x10240` | `fwht512_plus_5t_bitslip` | 1.7875 | 66.58 | 2.25x | 88.0 | 5.79 | 8.73x | 2.708 | 5.319 |

## Experiment 3: 128-Prompt Parity Gate and Poison Matrix

Full datasets: `data/ternary_128prompt_parity.csv` (128 prompts on `2560x2560`) and `data/ternary_poison_tests.csv` (28 tests covering clean boundary `242` and all 13 illegal codes `243..255` across both packed kernels).

| Prompt Regime | Prompts | 5t vs FP64 Max Rel | 5t vs 2b Max Abs | FWHT vs FP64 Max Abs | F16 vs F32 LUT Max Abs | F16 vs F32 LUT Max Rel | Top-1 Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` | 32 | 1.08e-07 | 4.77e-06 | 4.53e-06 | 7.81e-03 | 2.50e-04 | 32/32 |
| `sparse_90pct` | 32 | 8.38e-08 | 4.77e-06 | 4.19e-06 | 7.78e-03 | 2.52e-04 | 32/32 |
| `hdr_outlier_1e3` | 32 | 1.19e-07 | 3.05e-04 | 3.38e-04 | 5.07e-01 | 2.47e-04 | 32/32 |
| `small_subnormal` | 32 | 1.16e-07 | 4.37e-11 | 4.57e-11 | 6.89e-08 | 2.46e-04 | 32/32 |

## Build and Verification

All compiled binaries and mode markers live outside this folder in `../bin/`. Switching between telemetry mode (`HAVE_M1MAX_SENSE=1`, linking `IOKit` + `CoreFoundation` and loading `IOReport` via `dlopen`) and standalone Metal mode (`SENSE_DIR=/nonexistent`, `HAVE_M1MAX_SENSE=0`) triggers an automatic rebuild without `make clean`.

Live `selftest` verifies all 4 FWHT kernels, all 5 GEMV arms (`nans=0`), 26/26 dual-kernel illegal-byte poison catches, and live `IOReport`/`AppleSMC` reads when built in telemetry mode. Standalone Metal mode still requires macOS on Apple Silicon.

```bash
# 1. Offline verification (pure Python 3 stdlib, SHA256SUMS, 3-mode -I parity, 32-probe --fault-test)
./r4.sh

# 2. Build and run live Metal selftest without telemetry helper (requires macOS Apple Silicon)
make SENSE_DIR=/nonexistent selftest

# 3. Build and run live Metal selftest with auto-detected telemetry helper
make selftest
```
