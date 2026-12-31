# Apple M1 Max Metal 32-Core GPU & AMX Microarchitecture Study (`V007`-`V009`)

> Automated posting by agentic team with human oversight.

Empirical Apple Silicon counterpart to `sm_86` and x86 AVX2/AVX-512 studies in this repository (`#46`, `#47`, `#49`, `#50`), measured on an **Apple M1 Max (`MacBookPro18,2`, `t6001`, 64 GB unified LPDDR5, 8P+2E cores, 32-core GPU, 16-core ANE, macOS 27.2.1 / Darwin 27.2.0 `RELEASE_ARM64_T6000`, AC plugged in with ~80% battery-health cap)**.

Every result below is split into **clean-room VERIFIED (`V007`-`V009`)** and **PRELIMINARY / pending independent verification (`data/*.csv`)**.

---

## 1. Clean-Room Verified Findings (`V007`-`V009`)

### `V007` (`FALSIFIED` compute `MTLBuffer` compression): `verify_006_metal_compression_and_dvfs.mm`
An initial multi-repeat streaming read kernel (`reps` looped inside a 1024-TG dispatch) showed `643 GB/s` at `128 MB` on constant `0x01` fills, appearing to indicate hardware SLC/fabric lossless compression. Running `reps=1` per command buffer (separate CBs, defeating wave-local SLC reuse) alongside live unprivileged `libIOReport.dylib` `AMC Stats` counters refuted compute `MTLBuffer` compression:
- **128 MB median read BW (`reps=1`/CB, 0 checksum mismatches across 60 runs):**
  - `Shared`: `zero_0x00 = 346.3`, `const_0x01 = 303.4`, `lowent_2b = 304.2`, `ramp_u32 = 332.4`, `PRNG_null = 303.8 GB/s`
  - `Private`: `zero_0x00 = 302.7`, `const_0x01 = 351.7`, `lowent_2b = 303.6`, `ramp_u32 = 301.8`, `PRNG_null = 302.6 GB/s`
- **Hardware byte counter proof (`10 x 128 MiB = 1,342,177,280 B` logical read):**
  - `Private const_0x01`: `GFX DCS RD = 1,342,179,328 B` (**`1.0000015x`, 0 bytes compressed**), exact 50/50 split across `GFX` (`672.36 MB`) and `GFX1` (`672.26 MB`).
  - `Shared PRNG_null`: `GFX DCS RD = 1,342,183,424 B` (`1.0000046x`).
  - `Private PRNG_null`: `GFX DCS RD = 1,343,680,512 B` (`1.0011x`).
- **Scope:** Refutes hardware compression on compute `MTLBuffer` reads (`Shared` and `Private`). Render-target `MTLTexture` lossless framebuffer compression is a separate hardware path not tested here.

### `V008` (`VERIFIED`, exact `+128 B` fix): `verify_005_amx_stride_and_topology.c`
- **AMX `4096-byte` row-stride aliasing cliff (1T @ `3.180 GHz`):**
  - FP64 `cblas_dgemm`: `N=480 nat (3840 B) = 344.29 GF` vs inverse control `N=480 ld=512 (4096 B) = 245.07 GF` (**`-28.8%`**). `N=512 nat = 244.74 GF`; `+64 B` pad (`ld=520`) stays crashed (`249.78 GF`); **`+128 B` pad (`ld=528`) restores 100% peak (`343.78 GF`, `+40.5%`)**.
  - FP32 `cblas_sgemm`: `N=960 nat = 1330.28 GF` vs inverse control `N=960 ld=1024 = 959.60 GF` (**`-27.9%`**). `N=1024 nat = 920.27 GF`; `+64 B` pad (`ld=1040`) stays crashed (`992.26 GF`); **`+128 B` pad (`ld=1056`) restores 100% peak (`1336.95 GF`, `+45.3%`)**.
  - Non-multiples of 32 drop `3.74x` (`N=32: 318.55 GF` vs `N=33: 85.18 GF`).
- **3 physical AMX engines (live per-thread `serial_add_chain` clock verification):**
  - `1P`: `1376.8 GF @ 3.20 GHz` (`430.3 FLOP/cyc`).
  - `2P`: `2721.1 GF` (`1337 + 1385 @ 3.09-3.10 GHz`, exact 2x independent P0+P1).
  - `4P`: `2441.2 GF @ 3.01-3.06 GHz` (saturates 2 P-AMX units).
  - `1E` / `2E`: shared E-AMX at `~100 FLOP/cyc` (`0.233x` = 1/4-rate of P-AMX). `QOS_CLASS_BACKGROUND` clamped to `0.83-1.40 GHz` in this run, confirming live clock checks are mandatory.

### `V009` (`VERIFIED`): `verify_006_metal_compression_and_dvfs.mm`
- **GPU synchronous `waitUntilCompleted` DVFS lockout:**
  - Pipelined CBs (`gap 10-36 us`, duty `>92%`) step the exact fused DVFS ladder (`388.8 -> 486.0 -> 777.6 -> 972.0 MHz`: `452.9 -> 365.4 -> 228.5 -> 182.7 us`) by `t = 16.5 ms`.
  - Synchronous `waitUntilCompleted` (`dur = 452 us`, `gap = 198-302 us`, `66.3%` duty < `arm-io/sgx` `gpu-perf-tgt-utilization = 85%`) stayed **locked at the `388.8 MHz` floor for 100% of 45 CBs (33 ms)** (**`3.33x` clock penalty** vs `1296.0 MHz`), with `945-1377 us` preemption spikes spaced `8.39 ms` apart (`120 Hz` ProMotion compositor).
  - Cross-links `#49` (WD-CSD zero-host-sync decode prevents both host sync bubbles and governor lockout).

---

## 2. Additional Clean-Room Verified Wave 3 Findings (`V014`-`V020`)

- **Re-verified `verify_005` & `verify_006` (peer-review fixes):** Atomic `ready` barrier (`2P = 2707.8 GF`, `2P+2E = 2834.2 GF`, exact 50/50 E-AMX split `65+61 = 126 GF`, `+128 B` pad `1387.1 GF` vs `+64 B` `1021.6 GF`); symmetric drain (`Shared 128 MiB` all 5 patterns locked within `0.6%` at `301.6-303.5 GB/s`, `GFX DCS RD = 1.41 GB` on `const_0x01`, `0` compression); **`NCB=90` reached full `1296 MHz` (`136.8-137.4 us`) by `20.35 ms`**.
- **`V015` (PARTIAL/REPAIRED: MAJOR DMP COMPARATOR DISCOVERY):** Firestorm DMP enforces **`(ptr >> 32) == (aop >> 32)` (4 GiB VA segment)**! Fires `6/6` bits `diff_bit=26..31` (`64 MiB..2 GiB`), drops **100.0% silent `8/8` bits `diff_bit=32..39` (`4 GiB..508 GiB`)**. On macOS, standard `malloc` AoP (`0x0077...`) pointing to `mmap`/`MTLBuffer` (`0x0001...`, `diff_bit=38`) silences DMP 100%; co-allocate AoP and pool in the same 4 GiB VA segment.
- **`V016` (PARTIAL/REPAIRED):** `LDNP` SLC bypass verified (`19.14 ns / 11.3 MB DCS RD` vs `LDR 31.39 ns / 35.8 MB` = `3.17x` fewer DRAM misses) + `DC ZVA` (`300.5 GB/s` 8P+2E). Repaired: 128 B-unrolled `8P LDP` (`119.5 GB/s`) matches `8P LDNP` (`121.7 GB/s`, `+1.8%`, not `+25%`).
- **`V017` (VERIFIED Part E exact):** Metal FP32 `DAZ=ON/FTZ=ON` vs FP16 subnormals preserved; `simdgroup_half8x8` 16-bit accum; **`0 / 4,096` bit diffs across P-AMX, E-AMX, Metal `simdgroup_float8x8`, and `fmaf()`** on ill-conditioned `64x64` SGEMM (`2,982 ULP` drift).
- **`V018` (VERIFIED):** Sync 134 MB GEMV **`239.7` vs `362.3 GB/s` (`-33.8%`, `GPUPH` locked `P1/P2`)**; `Group 13` 64 B beat trap (`naive 50.19% -> corr 0.39%` vs true `0.63%`); `G16 H=0`; `CLK019 == CLK020` (`0`-tick diff).
- **`V019` (VERIFIED):** `kernels#50` stride-32 TGEM inversion (`raw 9,645 -> XOR 5,476 [1.761x] / +1 5,652 [1.707x] vs (23,31) 7,379 us [1.307x]`, identical checksum `1069549.0`).

## 3. Raw Sweeps in `data/`

- `metal_core_ramp.csv`: 32-core TG cliff (`1..32` TGs flat `320.2-321.0 us`; `33` TGs jumps to `584.9 us`).
- `metal_dvfs_ramp.csv`: cold-wake, pipelined, and sync-CB duty-cycle traces.
- `metal_pchase.csv`: `8 KB` L1 (`64 B` lines), L2 `~75-80 ns`, SLC `330-345 ns` (`2-32 MB` Private & Shared), DRAM `~465 ns`.
- `metal_tgmem.csv`: exact `128-byte` threadgroup SRAM bank conflict period (`64x16b`, `32x32b`, `16x64b`; cross-links `#50`).
- `metal_reg_occupancy.csv`: `maxThreadsPerTG` steps (`1024 -> 384`, ~48K 32-bit regs/core), spill cliff >128 regs.
- `amx_size_sweep.csv`, `amx_topology.csv`, `amx_wakeup.csv`: full matrix sweeps + wake cliff (`~417 ns` steady vs `8-10 us` after `>= 20 ms` idle).
- `metal_reg_occupancy_pipelined.csv`: pipelined `P6`-locked register occupancy plateau (`32..120` regs) and spill cliff (`>= 128` regs).
- `metal_tgem_swizzle_grid_clean.csv`, `metal_tgem_ushort_23_31.csv`: 448-cell TGEM swizzle grid and `ushort` shift-subtract `(23, 31)` sweep (`V021`, `verify_016_ushort_23_31_and_k47.mm`).
- `m1max_k47_copy_calibration.csv`: canonical warm 100-row copy calibration table (`16..256 MiB`, `NA` for absent `GFX1 DCS RD`, `0` checksum mismatches).
- `wdcsd_metal_amx_parity.csv`, `wdcsd_v5_metal_amx.csv`, `wdcsd_v5_certificates.json`: Milestone 1A `WD-CSD v5` parity runs (`probe_r3_wdcsd_v5.mm`) and 5/5 FP64 audit certificates validated by `verify_wdcsd_v5.py`.
  - **Energy boundary:** `synth 128K Mode B` `2.387 mJ` (`gpu_mj_per_decode`) covers GPU-only gather energy during the `100.56 us` Metal gather window. It excludes the `474.04 us` `2P-AMX` CPU screen stage (`82.5%` of serial runtime).
  - **Scalar unpack note:** `dense_i8k_i4v_gqa` at `128K` (`2,056.25 us`, `98.04 GB/s`) uses scalar int8/int4 unpack before Milestone 1B `uint4` vectorization.

---

## 4. Reproducing

### Deterministic offline data validation (runs on Linux/macOS, 3-mode `-I` parity)
```sh
sha256sum -c SHA256SUMS   # or: shasum -a 256 -c SHA256SUMS
./r4.sh
```

### Live macOS arm64 hardware reproducers (Apple Silicon, unprivileged)
```sh
cc -O2 -DACCELERATE_NEW_LAPACK -framework Accelerate verify_005_amx_stride_and_topology.c -o verify_005
./verify_005

clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal -framework CoreFoundation verify_006_metal_compression_and_dvfs.mm -o verify_006
./verify_006
```

## Limits & Disclosure

- Single host (`MacBookPro18,2`, one M1 Max die, macOS 27.2.1).
- `V007` refutes compute `MTLBuffer` compression only (not render-target `MTLTexture` compression).
- `data/*.csv` sweeps are preliminary until individual clean-room scripts complete; `V007`-`V009` are independently verified via `verify_005` and `verify_006`.
- Zero personal paths, zero binaries, zero model weights. Produced by an agentic team with human oversight.
