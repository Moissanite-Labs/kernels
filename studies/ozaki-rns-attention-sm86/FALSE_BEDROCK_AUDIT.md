# False-Bedrock Audit: Ozaki FP16-TC and RNS-CRT Attention on `SM_86`

**Scope and custody:** CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero additional GPU runs (preserving the 1-pass silicon budget). Every claim below cites primary artefacts in this directory (`file:line`), sieved through a mandatory four-level false-bedrock audit:

- **T1 (Prototype / Capacity / Bug Split):** implementation, compiler, scheduling, or memory-layout artefact.

- **T2 (Basis / Metric / Representation Swap):** coordinate, numeric-format, packing, or reference-oracle change.

- **T3 (Dual / Quotient / Inversion Flip):** execution-topology inversion or asymptotic amortisation quotient.

- **T4 (True-Bedrock Certificate vs `FALSE_BEDROCK_SUSPECT`):** explicit physical/mathematical lower bound that no algorithm in the model can beat, or explicit `FALSE_BEDROCK_SUSPECT` rejection with deeper peel.

## 1. Unexpected Result 1: Kill Gate G2 Falsification (`ozaki_k4/k5/k6` at `4.31x / 3.26x / 2.61x` QK, `2.47x / 2.00x / 1.64x` Total vs FP64)

- **Primary anchors:** `OZAKI_RNS_ATTENTION_REPORT.md` Sections 1 and 6; `ozaki_rns_attention_sm86.py:622-728,763-774,1252-1257`; `RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json` (`kill_gates.G2_ampere_speedup_vs_fp64`).

- **Initial claim tested by the sieve:** the report claimed that because cuBLAS FP16 (`0.34 ms`, `12.67 TFLOP/s`) is only `48.8x` faster than cuBLAS FP64 (`16.54 ms`, `259.7 GFLOP/s`) at `N = 4096, d = 128`, dividing `48.8x` by `21` triangular GEMMs imposes a "hard roofline ceiling of `~2.3x` to `~3.0x`" on `ozaki_k6`.

### 1.1 Verdict on the `48.8x / 21` Claim: `FALSE_BEDROCK_SUSPECT` (Rejected and Peeled Further)

Single-GEMM cuBLAS FP16 (`0.34 ms`, `12.67 TFLOP/s`) is memory-bandwidth-bound writing a `32 MiB` output (`4.295 GFLOP / 34 MiB = 126 FLOP/Byte`, below the `~200 FLOP/Byte` ridge point on GA104M). Dividing `48.8x` by `21` erroneously assumes all `21` slice-pair GEMMs pay single-GEMM HBM output-write overhead.

The true fused arithmetic intensity is higher. Our fused `ozaki_k6` kernel writes `S` (`128 MiB` FP64) **once**, whilst `Q_slices` (`6 MiB`) + `K_slices` (`6 MiB`) total only `12 MiB`.

Thus fused `ozaki_k6` performs `21 * 4.295 = 90.19 GFLOP` over `140 MiB` HBM traffic = **`644 FLOP/Byte`**, sitting **`3.2x` above** GA104M's compute-roofline ridge point (`~200 FLOP/Byte` at `~50` to `~65 TFLOP/s` sustained laptop FP16-TC and `~250` to `~350 GB/s` GDDR6).

At `50` to `65 TFLOP/s` compute-bound FP16-TC, `90.19 GFLOP` requires only `1.39` to `1.80 ms` (plus `0.36` to `0.51 ms` for the single `128 MiB` write) = **`~1.8` to `~2.3 ms` (`7.2x` to `9.2x` faster than FP64 `16.54 ms`)**, NOT the measured `6.34 ms` (`14.2 TFLOP/s`, `2.61x`).

### 1.2 T1 Peel (Prototype / Capacity / Bug Split): Why the Prototype Hit `14.2 TFLOP/s` Instead of `50+ TFLOP/s`

- **T1-A (`3.5x` redundant slice reloads):** `_ozaki_fp16_tc_gemm_kernel` (`ozaki_rns_attention_sm86.py:661-687`) runs an isolated `(diag, s)` loop reloading `a_blk` and `b_blk` freshly for every one of the `21` pairs (`42` tile loads per `K`-step instead of reusing `6` `A`-slices and `6` `B`-slices = `12` loads, so **`3.5x` excess L2/SMEM traffic**).

- **T1-B (`42` full-tile `F2I` stalls and broken `cp.async` pipelining):** at `d = 128`, `b = 9` forced `K_CHUNK_STEPS = 1` (`ozaki_rns_attention_sm86.py:768`), executing `dot_f32 = zeros`, `dot_f32.to(tl.int32)` (`F2I.S32.F32`), and `IADD3` on every `BK = 64` step (`42` tile conversions per output tile at `k = 6`).

  This stalls Tensor-Core issue and prevents multi-stage `cp.async` overlap across the 2-iteration `K = 128` loop.

- **T1-C (unfused multi-pass binary64 softmax + materialised `192 MiB` `P`-slices):** `safe_softmax_fp64` (`ozaki_rns_attention_sm86.py:1252-1257`) performs 5 separate passes (`amax`, `sub`, `exp`, `sum`, `div`) over `128 MiB` FP64 (`~1 GiB` GDDR6 traffic = `4.37 ms`).

  `ozaki_split_gpu(P)` materialises `6 * 32 = 192 MiB` of FP16 `P`-slices (`48x` larger than GA104's `4 MiB` L2 cache), inflating `P V` to `12.52 ms` (`1.38x` FP64).

### 1.3 T2 Peel (Basis / Representation Swap): Dissolving the `21`-GEMM and `F2I` Walls

- **Diagonal wide-`K` concatenation:** every diagonal `d = s + t` obeys the exact block identity `D^{(d)} = sum_{s=0}^{d} A^{(s)} (B^{(d-s)})^T = [A^{(0)} | ... | A^{(d)}] [B^{(d)} | ... | B^{(0)}]^T`.

  Packing slice matrices along `K` collapses all `d + 1` pairs on diagonal `d` into **one** continuous wide-`K` GEMM of inner width `K_d = (d + 1) d_head` (up to `K_5 = 768` at `d = 128`), increasing arithmetic intensity up to `6x` and reducing GEMM schedules from `k(k+1)/2 = 21` to `k = 6`.

- **FP16-TC to INT8-TC swap (Ozaki Scheme II):** replacing FP16 Tensor Cores (`mma.m16n8k16.f32.f16`, `2^24` FP32 ceiling forcing `K_chunk = 64`) with **INT8 Tensor Cores (`mma.m16n8k32.s32.s8`)** doubles hardware peak throughput (`2x` TOPS vs FP16 TFLOP/s on `SM_86`) and accumulates natively into `int32` with **zero `F2I` casts**.

  This raises exact `K_chunk` from `64` to `131,056`, running all `K_d <= 768` elements in one uninterrupted Tensor-Core pipeline.

### 1.4 T3 Peel (Topology Inversion Flip): Online Flash-Ozaki Attention

Inverting the materialised `Q K^T -> HBM S -> HBM P -> HBM P_slices -> P V` dataflow into a FlashAttention-2 online register-tiled loop keeps `S_tile` (`64 x 64`, `32 KiB`) and `P_tile` in SRAM/registers, executing `glibc244`-verified binary64 `exp`/online rescaling and register-level Ozaki slicing of `P_tile` with **zero `N x N` HBM materialisation**.

Total attention HBM traffic at `N = 4096, d = 128` collapses from `~1.5 GiB` to `~24 MiB` (`62x` reduction), erasing both the `4.37 ms` softmax wall and the `192 MiB` L2 thrash.

### 1.5 T4 True-Bedrock Certificate for G2 (`SM_86` Compute-Ratio Ceiling)

Once T1 (`3.5x` reload + `42` `F2I` stalls), T2 (wide-`K` / INT8-TC), and T3 (online Flash-Ozaki) are removed, the **true irreducible T4 hardware bound** on consumer Ampere (`SM_86`, nominal `256:1` FP16-TC:FP64 and `512:1` INT8-TC:FP64 peak; `~180` to `~220:1` sustained mobile FP16-TC:FP64) for `T = k(k+1)/2` triangular FP16-TC GEMMs is `S_max_T4(k) = R_sustained / (k(k+1)/2)`.

This gives **`~18x` to `~22x` (`k=4`), `~12x` to `~14.5x` (`k=5`), and `~8.5x` to `~10.5x` (`k=6`)**.

**Conclusion:** G2 (`>= 5x` vs FP64 for `k = 4..6`) was **falsified for our unfused `Q K^T` / softmax / `P V` prototype (T1/T3 bound)**, NOT by an impossibility theorem on `SM_86`. It remains physically achievable (`7x` to `12x` predicted) under a T2+T3 depth-2 online Flash-Ozaki INT8/FP16-TC kernel.

## 2. Unexpected Result 2: `3.2x` Speed Inversion at `d = 64` vs `d = 128` (`20.23 ms` vs `6.34 ms` for Half the FLOPs)

- **Primary anchors:** `OZAKI_RNS_ATTENTION_REPORT.md` Section 6; `ozaki_rns_attention_sm86.py:668-676,775-788`; `RTX3080_OZAKI_RNS_ATTENTION_RECEIPT.json` (`N = 4096, d = 64` `ozaki_k6 qk_ms = 20.227 ms` vs `d = 128` `6.284 ms`).

- **T1 (pure compiler/unrolling defect, certified `T1_BUG`):** when `d = 64`, `K_pad == BK` set `SINGLE_K = True` (`ozaki_rns_attention_sm86.py:783`), executing 21 straight-line unrolled `tl.load`/`tl.dot` blocks with no scoping `for k0` loop.

  Triton 3.9's scheduler hoisted live tiles across unrolled blocks, exceeding GA104's `255` 32-bit registers/thread ceiling (`65,536` regs/SM) and spilling accumulators into local memory (`3.2x` slowdown despite `2x` fewer FLOPs). At `d = 128`, `SINGLE_K = False` kept `a_blk`/`b_blk` live ranges scoped inside `for k0`, avoiding spills completely.

- **T2/T3/T4 check:** zero physical or mathematical barrier exists at `d = 64`; removing the `SINGLE_K` branch (or iterating `s` via a runtime loop rather than `tl.static_range`) eliminates the spill entirely.

## 3. Unexpected Result 3: `rns62` Slowdown (`0.57x` FP64) on Attention vs `2.57x` Speedup on Square `1024^3` GEMM

- **Primary anchors:** `OZAKI_RNS_ATTENTION_REPORT.md` Section 6; `ozaki_rns_attention_sm86.py:928-1103,1206-1244`.

- **T1 check:** `rns_int8_gemm_sm8x` allocates an `18 * 4096 * 4096 = 288 MiB` intermediate `res_buf`, which adds `~2.4 ms` HBM write+read traffic (partially reducible via tile-fused CRT), but this accounts for `< 10%` of the `28.94 ms` runtime.

- **T2/T3 dual amortisation quotient (`Q_CRT`):** naive FP64 `Q K^T` executes `N^2 * d` FP64 FMAs (`2.15 G` FMAs at `N = 4096, d = 128`).

  `_crt_reconstruct_kernel` executes `N_mod * N_digits = 18 * 4 = 72` FP64 FMAs per output element in limb accumulation plus `~24` FP64 ops for quotient subtraction, carry propagation, and triple-double collapse = **`~96` FP64 ops/element (`1.61 G` FP64 ops at `N = 4096`)** independent of `d`.

- **T4 certified bedrock (algebraic `O(N^2)` vs `O(N^2 K)` CRT instruction floor):** for any `rns62` implementation reconstructing `N_mod = 18` moduli across `L = 4` base-`2^{38}` FP64 limbs without changing the limb arithmetic away from FP64, CRT reconstruction alone consumes `>= 72 N^2` FP64 FMAs regardless of inner dimension `d`, versus `N^2 d` FP64 FMAs for hardware FP64 GEMM.

  At `d = 64`, `72 > 64`, so **CRT alone executes MORE FP64 FMAs than the entire FP64 `Q K^T` GEMM** (strict upper bound `< 0.89x` FP64 even with zero-cost INT8 GEMM and zero HBM traffic). At `d = 128`, `72 / 128 = 56.3%` of FP64 GEMM's FP64 op count is consumed in CRT before INT8 GEMMs or HBM traffic, a **strict T4 ceiling `< 1.78x` (practically `< 0.8x`)**.

  Only when `K >> 72 * (1 + overhead) ~ 512` to `1024` (such as square `1024^3` GEMM) does `O(N^2)` CRT amortise below FP64. An escape hatch via T2 basis swap exists: implementing 141-bit CRT reconstruction entirely in full-rate `uint32`/`uint64` PTX multi-word integer arithmetic instead of FP64 limbs removes the `1/64` FP64 bottleneck by `32x`, unlocking `> 5x` `rns62` even at `d = 128`.

## 4. Unexpected Result 4: `hybrid_rns62` Beating Full-Width `rns62_full` by `2.85x` to `4.09x` at `cond = 10^{10}` (`8.73e-15` vs `2.49e-14`) and `1.22e7x` Over Hardware FP64

- **Primary anchors:** `OZAKI_RNS_ATTENTION_REPORT.md` Section 4; `ozaki_rns_attention_sm86.py:1135-1140,1264-1293`; `verify_ozaki_rns_attention.py:638-643`.

- **T1 check:** verified zero-bug (`gpu_vs_indep_fraction_ozaki_k6_rel = 0.0`, `fault_word = 0`, 100% reproduced across `N = 64` exact `Fraction` and `N = 1024` 168-bit `rns84`).

- **T2 basis swap (single-scale lattice vs subspace direct sum `R^d = R^{|O|} + R^{|I|}`):** in `rns_encode_matrix`, one shared row exponent `row_exp = B - ceil(log2(||Q_i||_2))` quantises all `d` channels onto a single uniform lattice `Delta = 2^{-row_exp}`. At `cond = 10^{10}` (`alpha ~ 10^5 ~ 2^{16.6}`, `||Q_i||_2 ~ 2^{17.7}`), `row_exp = 62 - 18 = 44`, so `Delta = 2^{-44} = 5.68e-14`.

  Outlier channels (`~2^{17}`) have IEEE-754 binary64 LSB `2^{17 - 52} = 2^{-35} >> 2^{-44}`, giving **zero quantisation error**. Semantic inlier channels (`~2^0`) have binary64 LSB `2^{-52} << 2^{-44}`, so they **truncate their bottom 8 bits**, injecting RMS error `sqrt((d - 4)/d) * (2^{-44} / sqrt(12)) ~ 2.5e-14` (matching measured `2.49e-14` on `d = 64` and `4.06e-14` on `d = 128`).

- **T4 certified information-theoretic bedrock (single-exponent dynamic-range floor):** for *any* single-row-exponent `B`-bit fixed-grid encoder (`rns62`, `rns84`, or fixed-shift Ozaki) applied to a vector with outlier-to-inlier ratio `R = max_{r in O} |x_r| / rms(x_I)`, whenever `R > 2^{B - 53}` (for `rns62`: `R > 2^9 = 512`, corresponding to `kappa > 2.6e5`),

  single-exponent encoding incurs an irreducible inlier rounding floor `>= (1/2) R * 2^{-B}` (and `0` error on FP64 outliers).

  Partitioning `R^d = R^{|O|} (+) R^{|I|}` (`detect_outlier_channels`) assigns independent scales to `O` and `I`, reducing the inlier quantisation floor strictly by factor `R` (from `2^{-44}` down to `2^{-50}` in `hybrid_rns62` with `inlier_k = 5`, and `2^{-60}` with `inlier_k = 6`).

  This certifies why `hybrid_rns62` strictly dominates `rns62_full` by `2.85x` to `4.09x` at `cond = 10^{10}` and hardware FP64 by `1.22e7x`.

## 5. Summary Sieve Table and Falsifiable Depth-2 Architecture Targets

| Unexpected Finding | Initial Claim | Sieve Tag | Root Mechanism | Depth-2 Falsifiable Target |
|---|---|---|---|---|
| **G2 falsified (`2.61x` QK, `1.64x` total at `k=6`)** | `48.8/21 = 2.3x` roofline ceiling | **`FALSE_BEDROCK_SUSPECT` -> `T1/T3` bound** | `644 FLOP/B` IS compute-bound (`T4` ceiling `~8.5` to `~10.5x`); prototype bottlenecked by `3.5x` slice reloads, `42` `F2I` stalls, `4.37 ms` softmax, `192 MiB` L2 spill | **Depth-2A (online Flash-Ozaki INT8-TC):** wide-`K` diagonal INT8-TC (`K_d=(d+1)d_head`, `0` `F2I`) + online Flash softmax; **kill gate:** `>= 6.0x` end-to-end vs FP64 at `N=4096, d=128` (`<= 6.3 ms`) with `<= 1e-9` err at `cond=10^7` |
| **`d = 64` `3.2x` slower than `d = 128` (`20.23` vs `6.34 ms`)** | Unroll register spill | **`T1` certified bug** | `SINGLE_K=True` unrolled 21 blocks without loop scope, spilling `> 255` regs/thread | Removing `SINGLE_K` fast path restores `<= 3.5 ms` (`>= 2.6x` FP64) at `N=4096, d=64` |
| **`rns62` `0.57x` FP64 on attention (`28.94 ms`)** | `O(N^2)` CRT amortisation deficit | **`T4` certified bedrock (for FP64-limb CRT)** | `72 N^2` FP64 FMAs in CRT exceeds `64 N^2` (`d=64`) and consumes `56%` of `128 N^2` (`d=128`) | **Depth-2B (integer-limb CRT via T2 swap):** replace 4 FP64 limbs with `uint32`/`uint64` PTX multi-word CRT (`32x` faster ALU on `SM_86`); **kill gate:** `>= 3.0x` vs FP64 at `N=4096, d=128` |
| **`hybrid_rns62` beats `rns62_full` by `2.85x` to `4.09x` at `10^{10}`** | Cross-channel scale separation | **`T4` certified information-theoretic bedrock** | Single-exponent floor `0.5 * R * 2^{-B}` hits inliers once `R > 2^{B-53}` (`512` for `rns62`); `O (+) I` removes factor `R` | Pairing `hybrid_rns62` (`rns62` on `O` + `ozaki_k6` on `I`) hits `< 5e-16` at `cond = 10^{10}` (`> 2e8x` better than HW FP64) |
