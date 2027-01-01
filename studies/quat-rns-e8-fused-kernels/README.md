# Register-Fused Quaternion RNS and Warp-Fused E8 Kernels

This study provides two register-fused GPU kernel families and standalone Lean 4 proofs. It covers exact quaternion matrix multiplication using residue number systems (related to #103, #123, and #128) and exact E8 lattice quantization with a 128-point Hadamard transform and null-code pruning (related to #130).

Unfused PyTorch versions of both methods lose to dense baselines on real GPUs because they move intermediate tensors to and from global memory many times per call. Fusing packing, modular reconstruction, the Hadamard transform, E8 lattice search, and sorting into registers removes those memory trips and exposes the true compute limit.

## Contents

| File | Purpose |
|---|---|
| `triton_quat_rns_fused.py` | Triton kernels that encode quaternion matrices into centered signed 8-bit 2x2 residue panels and run unpack plus signed Garner reconstruction in registers. |
| `e8_warp_fused.cu` | Zero-shared-memory CUDA half-warp kernels for the 128-point Sylvester Hadamard transform, Conway-Sloane E8 Shell-1 search, bitonic-16 null-code-240 selection, and query-fused zero-table decode. |
| `BENCH_RECEIPT_FUSED.json` | Single-machine laptop GPU verification and timing receipt (uncontrolled laptop run, not a server benchmark claim). |
| `QuatRnsE8FusedCore.lean` | Standalone Lean 4.37.1 proofs using only core `Init` (38 public theorems: 28 main numbered theorems and 10 helper lemmas, zero external libraries). |
| `check_axioms.lean` | Axiom check script printing dependencies for all 28 main theorems. |
| `verify_quat_rns_e8_fused.py` | Independent pure-Python exact integer and rational verifier with zero bare asserts and byte-identical output across isolated, optimized, and warning-as-error runs. |
| `SHA256SUMS.txt` | SHA-256 checksums covering every study file. |

## Formal proofs in Lean 4

All proofs live in `QuatRnsE8FusedCore.lean`. They pass `lean --root=. -DwarningAsError=true`, `leanchecker --fresh`, and an uncached transitive fixed-point axiom audit over all 442 declarations (`policy_violations=0`, `cache_underreports=0`, `kernel_closure_extras=0`).

### Quaternion splitting (`T1` to `T12`)

Over any odd modulus `m`, choosing integers `a, b` with `a^2 + b^2 + 1 = 0 (mod m)` splits integer quaternions modulo `m` into 2x2 matrices modulo `m`. This halves scalar multiply-adds per channel from `16 N^3` to `8 N^3`. Centered signed residues in `[-125, 125]` raise the safe 32-bit accumulation length fourfold to `N_max = 68,719`.

All 53 odd prime-power channels up to 256 split cleanly (354 bits of capacity). Only `p = 2` fails because `a^2 + b^2 + 1` is never divisible by 4. On the 24 channels congruent to `1 (mod 4)`, setting `b = 0` halves encode and unpack multiplications while covering 64-bit exact math in 9 channels (`[157..241]`, `M = 5.41e20 > 2^68`) and 128-bit math in 18 channels.

### Top-digit-centered signed Garner (`T13` to `T18b`)

Standard unsigned Garner Horner evaluation overflows 64-bit signed integers on negative outputs whenever `M` exceeds `2^64`. Centering only the top mixed-radix digit (`v_top -> v_top - m_top` when `v_top > m_top / 2`) before Horner evaluation reconstructs every integer in `[-(m_top - 1 - m_top / 2) * P_top, (m_top / 2 + 1) * P_top - 1]` with no final modulo step.

Every intermediate Horner accumulator stays bounded between `min(X, 0)` and `max(X, 0)`. This guarantees zero signed 64-bit overflow at every Horner step for all 64-bit signed targets, even when `M > 2^68`.

### Constant-time Conway-Sloane E8 and null-code-240 (`T19` to `T27`)

Over all 8-element integer vectors, the maximum inner product across all 240 E8 Shell-1 roots equals the larger of two closed-form expressions. Type A (112 roots) gives twice the sum of the two largest magnitudes. Type B (128 roots) gives the sum of all magnitudes minus twice the smallest magnitude whenever the count of negative entries is odd.

The 128 even-parity sign masks map to indices `0..127` via one right shift (`neg_mask >> 1`) with inverse `(hi7 << 1) | (popcount(hi7) & 1)`, removing the 240-entry lookup table in both encode and decode. For 16 chunks per 128-dimensional block, monotonicity of the squared-sum score proves that testing the 16 sorted prefixes matches all `65,535` subsets at 18 bytes per 128 dims.

## Single-machine laptop GPU timings (uncontrolled)

Timings come from `BENCH_RECEIPT_FUSED.json` on one NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB VRAM, TF32 off, PyTorch 2.15.0+cu132, Triton 3.9.0). These are uncontrolled single-machine laptop measurements, not controlled server benchmarks. Post-exit VRAM returned to 2 MiB with zero active compute apps.

### Quaternion RNS cold end-to-end latency

Exactness was verified with zero maximum error across all `4 * N^2` signed outputs at every tested size `N = 64..1024`. A wide 64-bit stress test at `N = 256` with inputs in `[-50000, 50000]` (outputs in `[-1.146e11, +1.180e11]`) showed `0` error across all `262,144` entries and 32 independent Python `int` checks, while FP32 had `23,871` max error.

| Size N | School16 FP64 | School16 FP32 | School16 FP16 | School16 INT8 (narrow) | 1-ch Fused Cold E2E | 9-ch Unfused Cold E2E | 9-ch Fused Enc / GEMM / Epil | 9-ch Fused Cold E2E | 9-ch Stationary-B E2E |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.620 ms | 0.199 ms | 0.210 ms | 0.180 ms | 0.066 ms | 5.538 ms | 0.045 / 0.091 / 0.063 | 0.192 ms | 0.185 ms |
| 128 | 1.113 ms | 0.207 ms | 0.212 ms | 0.183 ms | 0.067 ms | 5.530 ms | 0.040 / 0.092 / 0.065 | 0.192 ms | 0.188 ms |
| 256 | 3.073 ms | 0.207 ms | 0.214 ms | 0.191 ms | 0.072 ms | 6.069 ms | 0.059 / 0.164 / 0.097 | 0.258 ms | 0.251 ms |
| 512 | 17.647 ms | 0.763 ms | 0.292 ms | 0.353 ms | 0.189 ms | 9.200 ms | 0.116 / 0.714 / 0.192 | 1.203 ms | 1.184 ms |
| 1024 | 127.369 ms | 4.904 ms | 1.385 ms | 1.766 ms | 0.948 ms | 41.841 ms | 0.365 / 7.259 / 0.575 | 8.088 ms | 7.771 ms |

Register fusion speeds up 9-channel 64-bit exact cold runs by 5.17x at `N = 1024` (28.91x at `N = 64`) over unfused PyTorch, cutting encode plus epilogue time to `0.940 ms` (10.3% of total) and beating exact FP64 by 3.24x to 15.75x across all sizes. Single-channel fused execution (`0.948 ms` at `N = 1024`) beats FP64, FP32, narrow INT8, and FP16.

At `N = 1024`, 9-channel 64-bit exact cold latency (`8.088 ms`) stays slower than lossy FP32 (`4.904 ms`), narrow INT8 (`1.766 ms`), and lossy FP16 (`1.385 ms`). Because `7.259 ms` (89.7%) is spent inside the nine `torch._int_mm` calls, the remaining gap is the 9-channel compute cost of exact 64-bit math over 8-bit tensor cores, not encode or decode traffic.

### E8 codec and query-fused decode (8,192 blocks of dim 128)

Across all `131,072` chunks, the warp-register CUDA encoder matched the 240-root lookup baseline on `131,072 / 131,072` raw root indices and `131,072 / 131,072` null-code-240 bytes (`0.0` optimality gap, `7.15e-7` max FP32 scale diff, `2,211` pruned null chunks). Query-fused decode matched explicit dequantization plus inverse `H128` within `7.63e-6` across all `8,192` keys.

| Pipeline (8,192 x 128 FP32) | Cold Latency | Ratio vs Baseline |
|---|---:|---:|
| Unfused PyTorch Conway-Sloane + H128 + Null-240 | 1.4509 ms | 0.54x (slower than LUT) |
| cuBLAS 240-root LUT + H128 + Null-240 | 0.9198 ms | 0.85x |
| cuBLAS 240-root LUT + paired H64 | 0.7787 ms | 1.00x (encode baseline) |
| Warp-register CUDA F3 (H128 + Conway-Sloane + Bitonic-16 Null-240) | 0.0314 ms | 24.77x vs H64 LUT (29.25x vs H128 LUT, 46.14x vs PyTorch) |
| Naive explicit decode (241-LUT + inverse H128 + dot) | 0.1096 ms | 1.00x (decode baseline) |
| Warp-register CUDA F4 query-fused zero-LUT decode (18 B/128d) | 0.0170 ms | 6.46x faster |

## Reproduction

Run inside `studies/quat-rns-e8-fused-kernels/`:

```bash
# 1. Exact Python verification (3 isolated modes, byte-identical output)
python3 -I -B verify_quat_rns_e8_fused.py
python3 -I -O -B verify_quat_rns_e8_fused.py
python3 -I -B -W error verify_quat_rns_e8_fused.py

# 2. Standalone Lean 4.37.1 proof and independent kernel check
lean --root=. -M 2048 -j 1 -DwarningAsError=true -o QuatRnsE8FusedCore.olean QuatRnsE8FusedCore.lean
LEAN_PATH=. leanchecker --fresh QuatRnsE8FusedCore
LEAN_PATH=. lean -M 2048 -j 1 -DwarningAsError=true check_axioms.lean
rm -f QuatRnsE8FusedCore.olean

# 3. Checksums
sha256sum -c SHA256SUMS.txt
```
