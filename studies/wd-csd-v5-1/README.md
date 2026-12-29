# WD-CSD v5.1: Certified Fast KV-Cache Attention Decode for `sm_86`

WD-CSD v5.1 is a Triton attention decode kernel that skips provably negligible key-value clusters during long-context generation without losing rare high-score tokens. It is built for single-GPU decoding (`8K` to `128K` context) where every output must carry a strict, verifiable error bound.

The engine combines a certified cluster-centroid lower bound (`lo_mean`), split-half packed 4-bit values with 8-bit keys, keyed metadata MAC seals, and CUDA Graph capture.

## Live RTX 3080 (`sm_86`) Results

All 42 arms ran on a single NVIDIA GeForce RTX 3080 Laptop GPU (`8 GiB`, 48 SMs, `384 GB/s`, PyTorch `2.15.0+cu132`, Triton `3.9.0`). The baseline uses strict `FLASH_ATTENTION` with `100 Hz` NVML energy telemetry, `teardown_allocated_bytes = 0`, and `EXIT_VRAM_MIB = 1.0625`.

Every arm recorded **0 violations** across all five independent FP64 certificate checks (interval bounds, softmax pruned mass with zero slack, kept-set error, end-to-end error vs original BF16 KV, and a priori bound) plus bit-exact eager vs CUDA Graph parity (`GPU_BENCH_RESULTS_V5_1.json`).

| Workload (`BC=32`, `D=128`) | Flash BF16 (`us` / `mJ`) | v5.1 Mode A `int8k_int4v` (`us` / `x`) | v5.1 Mode B `int8k_int4v` (`us` / `x` / `mJ`) | Pruned (Mode B) | Violations |
|---|---:|---:|---:|---:|---:|
| Synthetic `8K` (`H=32, Hkv=8`) | `135.1` / `9.90` | `61.1` (`2.21x`) | `42.8` (`3.16x` / `2.66`) | `95.1%` | `0` |
| Synthetic `16K` (`H=32, Hkv=8`) | `209.6` / `18.07` | `113.2` (`1.85x`) | `56.7` (`3.70x` / `4.80`) | `94.7%` | `0` |
| Synthetic `32K` (`H=32, Hkv=8`) | `399.6` / `33.74` | `151.2` (`2.64x`) | `76.1` (`5.25x` / `6.07`) | `98.2%` | `0` |
| Synthetic `64K` (`H=32, Hkv=8`) | `771.6` / `66.30` | `249.3` (`3.09x`) | `124.5` (`6.20x` / `10.36`) | `97.3%` | `0` |
| Synthetic `128K` (`H=32, Hkv=8`) | `1517.8` / `124.73` | `525.2` (`2.89x`) | **`178.4` (`8.51x` / `16.27`)** | `98.3%` | `0` |
| Real `Dory-2.0-4B` L5 `8K` (`H=24, Hkv=8`) | `123.8` / `10.61` | `76.1` (`1.63x`) | **`75.8` (`1.63x` / `6.21`)** | `65.1%` | `0` |

At `128K` Mode B, `bf16` hits `215.0 us` (`7.06x`, `331.5 GB/s` gather bandwidth vs Flash `353.7 GB/s`) and `int8_kv` hits `180.3 us` (`8.42x`, `14.90 mJ`, `8.37x` lower energy).

Per-stage CUDA events (`screen_us`, `compact_us`, `gather_us`, `reduce_us`) are recorded in eager `bound.run()` and include host launch gaps (`128K` Mode B `int8k_int4v`: `108.5 / 13.3 / 72.7 / 10.2 us`, eager sum `204.7 us` vs `178.4 us` CUDA Graph; `Dory-2.0-4B` L5: `31.7 / 20.5 / 78.8 / 8.2 us`, eager sum `139.2 us` vs `75.8 us` CUDA Graph).

## Kernel Architecture and Root-Cause Fix

An earlier prototype (`v5`) attempted an explicit GQA union gather using `M=16`-padded IEEE FP32 `tl.dot`. Disassembly showed `144 LDS.128 + 64 LDS.64` per 32-token cluster at 512-byte stride (`0 mod 32` banks, 16-way bank conflicts), `16 KB` shared memory, `75%` dummy warps, and `~20 GB/s` (`729.4 us` at `128K` Mode B; `412.9 us` on `Dory-2.0-4B` Layer 5).

WD-CSD v5.1 removes `tl.dot` completely and uses an X-major per-head split-K grid `grid=(B*Hq, 64)` that co-schedules sibling query heads onto the `4 MB` L2 cache:

- **Gather (`_wd_csd_gather_v5_1_kernel`):** 4 warps, 2 stages, `<= 96` registers, `0` spills, `0` `ld.global.b8`, `LDG.E.128` keys, single `LDG.E.64` split-half INT4-V load, hoisted `Q`/`Mu`, `512 B` shared memory, `4` `LDS.128`, 5 CTAs per SM (`240` chip-wide), and full-cluster `s_tile = c_tile`.

- **Compaction (`_wd_csd_compact_v5_1_kernel`):** Launches `B * Hq` CTAs (`32` vs `8` in v5, `PACK=512` for `C >= 512`, `40` registers), cutting `128K` compaction from `39.9 us` down to `13.3 us`.

- **Screening (`_wd_csd_screen_split_v5_1_kernel`):** Hoists `L2`/`L1` query norms outside the cluster loop (`0` inner-loop `MUFU.SQRT`, `30` vs `46` barriers), uses exact 1-wave `S_SCR=6` (`48` CTAs) at `8K`, and selects `chunk_c=8` for `C <= 512` and `16` for `C > 512`.

- **Mode B (`lo_mean`):** Pairs the cluster-min anchor with `lo_mean = mid - ((1/255)*abs_dot + 2^-126*q_l1*scale) - pad` on fully live clusters, falling back to `lo_min` on partially masked clusters. Verified over exact rationals (`fractions.Fraction`) across BF16 rounding, subnormal FTZ, and cancellation.

## Verification and Reproduction

All CPU checks run with `CUDA_VISIBLE_DEVICES=""` and reproduce bit-exact outputs across `-I -B`, `-I -O -B`, and `-I -B -W error`:

```bash
# 1. Pure-Python exact rational oracle (5 suites, 8 counterexamples, 16 planted faults)
CUDA_VISIBLE_DEVICES="" python3 -I -B studies/wd-csd-v5-1/verify_v5_1_exact_bound.py

# 2. Offline sm_86 PTX/cubin gate (59 variants across 8K..128K) + CPU interpreter & fuzzer
CUDA_VISIBLE_DEVICES="" python3 -I -B studies/wd-csd-v5-1/test_wd_csd_v5_1_cpu.py

# 3. Benchmark CPU dry-run (checks Dory-2.0-4B snapshot and NVML ABI)
CUDA_VISIBLE_DEVICES="" python3 -I -B studies/wd-csd-v5-1/bench_wd_csd_v5_1_gpu.py --dry-run

# 4. Live RTX 3080 benchmark (requires single idle 8 GiB sm_86 GPU)
CUDA_VISIBLE_DEVICES=0 FLA_TILELANG=0 TRITON_INTERPRET=0 \
  python3 -I -B studies/wd-csd-v5-1/bench_wd_csd_v5_1_gpu.py --run-live-gpu

# 5. Verify integrity manifest
(cd studies/wd-csd-v5-1 && sha256sum -c SHA256SUMS)
```

## Files

- `wd_csd_v5_1_triton.py`: Production Triton kernels, quantization and index builders, keyed MAC seals, `certify_output_bound`, `BoundDecodeV5_1`, and CUDA Graph wrapper.

- `verify_v5_1_exact_bound.py`: Zero-dependency `fractions.Fraction` oracle proving the 3-term bound, Mode B `lo_mean`, split-half INT4-V roundtrip, and `16/16` fault rejections.

- `test_wd_csd_v5_1_cpu.py`: Offline `sm_86` `ptxas -v` verification (59 cubins, zero spills, zero `ld.global.b8`, anti-`tl.dot` gates) plus `TRITON_INTERPRET=1` FP64 audit and tamper/aliasing fuzzer.

- `bench_wd_csd_v5_1_gpu.py`, `wd_csd_calibrator.py`, `GPU_BENCH_RESULTS_V5_1.json`, `SHA256SUMS`: Live RTX 3080 harness (`100 Hz` NVML v2, Flash-only baseline), Kubo-Ando calibrator, 42-arm trace, and SHA-256 manifest.
