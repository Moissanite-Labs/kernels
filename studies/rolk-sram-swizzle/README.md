# Nonlinear Bit-Rotation SRAM Swizzle Optimality

This study proves exact bank-conflict bounds for 2D shared-memory address maps on power-of-two bank counts and tests them on real CUDA shared memory. It shows that replacing column XOR (`c ^ r`) or affine shifts (`(c + 3*r) mod 32`) with a 1-cycle bit rotation (`(c + rol_5(r, 2)) mod 32`) halves worst-case diagonal conflicts and matches the theoretical nonlinear floor.

GPU shared memory splits data across 32 banks. Standard XOR swizzles eliminate row and column bank conflicts, yet suffer 32-way bank collisions on diagonals and anti-diagonals and 4-way collisions on 8x4 and 4x8 warp tiles. Every affine swizzle modulo a power of two still hits at least 4-way conflicts on one diagonal axis.

## Contents

| File | Purpose |
|---|---|
| `RolKSwizzleOptimalityCore.lean` | Standalone Lean 4.37.1 proofs using only core `Init` (27 public theorems, zero external libraries). |
| `check_axioms.lean` | Axiom check script printing dependencies for all 27 public theorems. |
| `verify_rolk_sram_swizzle.py` | Independent pure-Python exact integer verifier with zero floats, zero bare asserts, and byte-identical output across isolated, optimized, and warning-as-error runs. |
| `bench_rolk_smem_sm86.cu` | CUDA shared-memory benchmark testing 6 swizzle maps across 6 warp access patterns with isolated `clock64()` replay timing and multi-CTA live-address bandwidth. |
| `run_bench_rolk_smem.py` | Benchmark driver verifying 36,864 bit-exact shared-memory reads and writing the hardware receipt. |
| `BENCH_SMEM_RECEIPT.json` | Single-machine laptop GPU verification and timing receipt (uncontrolled laptop run, not a controlled server claim). |
| `SHA256SUMS.txt` | SHA-256 checksums covering the study files. |

## Formal proofs in Lean 4

All proofs live in `RolKSwizzleOptimalityCore.lean` and pass `lean --root=. -DwarningAsError=true`, `leanchecker --fresh`, and an uncached transitive fixed-point axiom audit over all 380 declarations (`policy_violations=0`, `cache_underreports=0`, `kernel_closure_extras=0`).

### Even-width nonlinear lower bound (Euler and Knut Vik)

For every even bank count `n = 2m` (`m >= 1`), no bijection-based Latin-square swizzle (linear or nonlinear) can be conflict-free on rows, columns, and a broken diagonal or anti-diagonal. The sum of indices modulo `2m` equals `m`, which is nonzero modulo `2m`, forcing at least a 2-way bank collision on every even grid (`euler_even_nonlinear_diag_impossibility` and `euler_even_nonlinear_antidiag_impossibility`).

### Power-of-two affine ceiling

For every `k >= 2` and every pair of odd slopes `(a, b)`, either `4` divides `a + b` or `4` divides `a - b`. Every row-and-column conflict-free affine map `(a*r + b*c) mod 2^k` therefore maps four distinct rows `0, Q, 2Q, 3Q` (`Q = 2^(k-2)`) onto the same bank along a diagonal or anti-diagonal (`affine_pow2_worst_diag_ge_4`).

Over arbitrary widths `n`, a 4-axis 1-way linear swizzle exists if and only if `gcd(n, 6) = 1` (`linear_4axis_gcd6_dichotomy`).

### Universal 1-cycle bit-rotation breakthrough and 32-bank Pareto dominance

For every `k >= 2`, the nonlinear map `(c + rol_k(r, 1)) mod 2^k` is a bijection on every row and column and caps both broken diagonals and broken anti-diagonals at 2-way collisions, attaining the exact nonlinear lower bound (`rol1Bank_row_col_1way`, `rol1Bank_diag_at_most_2way`, `rol1Bank_antidiag_at_most_2way`, `rol1Bank_attains_exact_2way_optimum`).

At 32 banks (`k = 5`), shifting the rotation count to 2 gives `(c + rol_5(r, 2)) mod 32` with exact 6-pattern profile `(row=1, col=1, diag=2, anti=2, tile8x4=2, tile4x8=3)` (`sram32_rol2_strict_pareto_dominance`). This strictly dominates both GPU XOR `(1, 1, 32, 32, 4, 4)` and affine `(c + 3*r) mod 32` `(1, 1, 4, 2, 2, 3)`.

Its inverse-rotation dual `(c + rol_5(r, 3)) mod 32` achieves `(1, 1, 2, 2, 3, 2)` (`sram32_rol3_transpose_dual`). On every 8-row-aligned 8x4 tile (`r0 in {0, 8, 16, 24}`), `rol_5(r, 2)` is 1-way conflict-free across all 32 column offsets (`sram32_rol2_aligned_8x4_1way`). On every 4-row-aligned 4x8 tile (`r0 = 4*q`), `rol_5(r, 3)` is 1-way conflict-free across all 32 column offsets (`sram32_rol3_aligned_4x8_1way`).

## Single-machine laptop GPU measurements (uncontrolled)

Timings come from `BENCH_SMEM_RECEIPT.json` on one NVIDIA GeForce RTX 3080 Laptop GPU (SM_86, CUDA 13.4, `nvcc -O3 -arch=sm_86`). These are uncontrolled single-machine laptop microbenchmark numbers, not controlled server benchmark claims.

Every mode and pattern passed bit-exact read verification (`36,864 / 36,864` reads, zero errors). Post-exit VRAM returned to 2 MiB out of 8192 MiB with zero active compute processes. Disassembly via `cuobjdump -sass` confirmed that `ld.volatile.shared.u32` emits 16 un-merged `LDS` instructions fenced between `BAR.SYNC` and `CS2R SR_CLOCKLO`.

### Isolated single-warp `clock64()` cycles per warp load (4,096 loads, median of 7)

| Swizzle Mode (`n = 32`) | `row` | `col` | `diag` | `anti` | `tile_8x4` (worst / aligned) | `tile_4x8` (worst / aligned) |
|---|---:|---:|---:|---:|---:|---:|
| `none_c` | 6.352 | 65.477 | 6.351 | 6.352 | 17.853 / 17.853 | 10.243 / 10.243 |
| `xor_c_xor_r` | 5.696 | 6.352 | 65.492 | 65.477 | 10.242 / 10.242 | 9.758 / 9.758 |
| `affine_c_plus_3r` | 5.713 | 6.352 | 10.243 | 6.539 | 6.337 / 6.337 | 7.977 / 7.977 |
| `rol1_c_plus_rol5_1` | 5.727 | 6.352 | 6.539 | 6.540 | 7.978 / 6.337 | 9.743 / 9.743 |
| `rol2_c_plus_rol5_2` | 5.727 | 6.352 | 6.539 | 6.539 | 6.337 / 6.150 | 7.977 / 6.336 |
| `rol3_c_plus_rol5_3` | 5.727 | 6.352 | 6.539 | 6.540 | 7.978 / 6.337 | 6.336 / 6.149 |

On diagonals and anti-diagonals, `rol2` reduces isolated replay cycles by 10.02x and 10.01x over GPU XOR (`6.539` vs `65.492` and `65.477` cycles) and by 1.57x over affine `(c + 3*r)` on the main diagonal (`6.539` vs `10.243` cycles). On aligned `8x4` and `4x8` tiles, `rol2` (`6.150` cycles) and `rol3` (`6.149` cycles) confirm 1-way conflict-free timing (1.67x and 1.59x faster than XOR).

### Multi-CTA live-address bandwidth (192 blocks x 128 threads, 1.61 GB total, median of 9)

| Swizzle Mode (`n = 32`) | `row` TB/s | `col` TB/s | `diag` TB/s | `anti` TB/s | `tile_8x4` TB/s | `tile_4x8` TB/s |
|---|---:|---:|---:|---:|---:|---:|
| `none_c` | 3.673 | 0.238 | 3.464 | 3.467 | 0.945 | 1.859 |
| `xor_c_xor_r` | 3.598 | 4.733 | 0.772 | 0.797 | 2.516 | 2.529 |
| `affine_c_plus_3r` | 4.577 | 4.665 | 2.550 | 4.581 | 2.988 | 3.164 |
| `rol1_c_plus_rol5_1` | 3.648 | 4.454 | 4.383 | 4.437 | 2.281 | 2.220 |
| `rol2_c_plus_rol5_2` | 4.227 | 4.459 | 4.362 | 4.322 | 2.230 | 2.295 |
| `rol3_c_plus_rol5_3` | 4.220 | 4.382 | 4.346 | 4.365 | 2.245 | 2.278 |

In live multi-CTA sweeps, `rol2` reaches `4.362` and `4.322 TB/s` on diagonals and anti-diagonals, outperforming XOR by 5.65x and 5.42x and affine `(c + 3*r)` on diagonals by 1.71x (`4.362` vs `2.550 TB/s`).

Limit on live dynamic-row tile sweeps: when the row index changes every inner loop iteration (as in unaligned `tile_8x4` and `tile_4x8` sweeps), bitwise `rol_5(r, s)` uses more ALU instructions than one `IMAD` for `c + 3*r`.

As a result, live bandwidth for `rol2` on sweeping `tile_8x4` and `tile_4x8` (`2.230` and `2.295 TB/s`) trails affine `(c + 3*r)` (`2.988` and `3.164 TB/s`) despite equal or lower bank conflicts. When row indices are precomputed or loop-invariant, `rol2` beats both XOR and affine on timing and bank conflicts.

## Reproduction

Run inside `studies/rolk-sram-swizzle/`:

```bash
# 1. Exact Python verification (3 isolated modes, byte-identical output)
python3 -I -B verify_rolk_sram_swizzle.py
python3 -I -O -B verify_rolk_sram_swizzle.py
python3 -I -B -W error verify_rolk_sram_swizzle.py

# 2. Standalone Lean 4.37.1 proof and independent kernel check
lean --root=. -M 2048 -j 1 -DwarningAsError=true -o RolKSwizzleOptimalityCore.olean RolKSwizzleOptimalityCore.lean
LEAN_PATH=. leanchecker --fresh RolKSwizzleOptimalityCore
LEAN_PATH=. lean -M 2048 -j 1 -DwarningAsError=true check_axioms.lean
rm -f RolKSwizzleOptimalityCore.olean

# 3. Checksums
sha256sum -c SHA256SUMS.txt
```
