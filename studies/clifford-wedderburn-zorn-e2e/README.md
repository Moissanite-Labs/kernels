# End-to-End Clifford, Dirac, and Split-Octonion Kernels

This study packages machine-checked Lean 4 proofs, exact Python verifiers, and single-machine laptop GPU and CPU benchmarks for algebraic matrix multiplication (addressing #128) and selective conceptual-graph query amortization (addressing #103).

It covers ordinary real controls, spacetime Dirac Cl(1,3), six-dimensional Cl(0,6), and non-associative Zorn split-octonion matrices, with zero overlap against #130, #131, and #132.

Kernel engineers can use these proofs and per-stage timings to see where algebraic packing pays for its encode and decode overhead and where dense baselines remain faster. Every GPU benchmark cell runs an independent arbitrary-precision Python integer check so lossy floating-point runs never enter speedup rankings.

## Contents

| File | Role |
|---|---|
| `CliffordWedderburnZornCore.lean` | Standalone Lean 4.37.1 proofs importing only core `Init` (32 public theorems, zero external libraries, zero warnings). |
| `check_axioms.lean` | Prints the axiom dependencies of all 32 public theorems (standard axioms or empty only). |
| `verify_clifford_wedderburn_zorn.py` | Pure Python 3 standard-library verifier using exact integers and fractions, zero bare asserts, and byte-identical output across isolated, optimized, and warning-as-error runs. |
| `bench_clifford_wedderburn_zorn_sm86.py` | Reproducible GPU and CPU wall-time benchmark with per-stage CUDA event splits, independent Python integer exactness verification on every cell, and a 16-world CPU stage benchmark. |
| `RECEIPT_SM86_CPU_E2E.json` | Single-machine laptop GPU and CPU benchmark receipt (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`, 93 GPU cells and 7 CPU context lengths). |
| `SHA256SUMS.txt` | SHA-256 checksums for every tracked file in this study. |

## Formal proofs in Lean 4

All 32 public theorems in `CliffordWedderburnZornCore.lean` pass `lean --root=. -DwarningAsError=true`, `leanchecker --fresh`, and an uncached transitive fixed-point axiom audit across 611 roots (4,463 exact nodes and 4,586 hardened nodes, with `policy_violations=0`, `cache_underreports=0`, and `kernel_closure_extras=0`).

### Representation-change amortization (`T1` to `T7`)

Transforming a computation with encode cost `E`, decode cost `D`, per-query transformed cost `C_alg`, and baseline cost `C_base` saves time across `R` queries if and only if `E + D < R * (C_base - C_alg)`. When `C_alg >= C_base` and `E + D >= 0`, no reuse count wins.

For cubic matrix multiplication with quadratic pack overhead `beta * N^2`, cold single-shot execution wins if and only if `beta < (alpha_b - alpha_a) * N`. For quadratic attention against a linear graph compiler with constant query cost, a finite cold context crossover `L0` always exists even when the linear parser is slower per token than matrix multiplication.

The 16-world paired sign test gives raw p-value `1 / 65536` and Holm-6 adjusted p-value `3 / 32768 < 0.0001`, clearing the 0.05 significance threshold where a 6-world test (`5 / 32 = 0.15625`) fails.

### Wedderburn Dirac splitting (`T8` to `T16`)

Over the integers and reals, `a^2 + b^2 + 1 > 0` blocks any real embedding of Dirac `Cl(1,3)` into 4x4 real matrices. Modulo any integer `m` dividing `a^2 + b^2 + 1`, the map `Cl(1,3) -> M_2(H) -> M_4(Z/mZ)` is an exact ring homomorphism with an exact left inverse.

This collapses schoolbook `256 N^3` scalar multiply-adds into one `(4N) x (4N)` 8-bit matrix multiply (`64 N^3`, exact 4x reduction).

A universal quadratic Hensel lifting step lifts roots modulo `m` to roots modulo `m^2`, bringing `169 = 13^2` (root `70`) directly into the top-9 Tier-A (`b = 0`) pool `[241, 233, 229, 197, 193, 181, 173, 169, 157]` with product exceeding `2^68`. All 53 odd Chebyshev prime-powers up to 256 split cleanly, and 24 of them lie in Tier-A.

### Six-dimensional Cl(0,6) Kronecker-Pauli butterfly (`T17` to `T24`)

Six explicit signed Kronecker products of 2x2 real Pauli matrices satisfy all `Cl(0,6)` relations and biject the 64 Clifford blades onto the 64 signed Pauli triples with orthogonal Gram `8 I_64` and per-entry L1 norm 8.

Factoring pack and unpack along the three tensor axes cuts additions from 512 dense operations to 192 additions (exact 8/3x reduction, zero multiplications, zero 64x64 tables) while collapsing matrix multiply-adds 8x (`4096 N^3 -> 512 N^3`).

At `N = 512` with 24-bit accumulation, the L1 growth hits the exact binary32 precision ceiling `8 * 512 * 64^2 = 16,777,216 = 2^24`. Under any odd modulus `m`, reducing inside the butterfly absorbs the L1 factor of 8 for free, and scaling by `8^-1 mod m` recovers every entry identically modulo `m`.

### Non-associative Zorn width-4K panels and Chebyshev 362-bit pool (`T25` to `T32`)

An explicit integer triple gives a non-zero associator for split-octonion Zorn multiplication, ruling out any associative matrix embedding. Even without associativity, every `K`-term Zorn matrix product splits into 8 width-`4K` dot products with zero decode additions, halving multiply-adds from `64 M K N` to `32 M K N`.

Exact signed 32-bit accumulation limits are proved with sharp overflow bounds: `K_max = 8,256` for unsigned 8-bit inputs, `32,767` for centered signed 8-bit inputs in `[-128, 127]`, and `33,286` for symmetric `[-127, 127]`. Centering modulo 256 preserves Zorn multiplication identically while lifting `K_max` nearly 4x, giving zero transfer regret on `512^3` 24-bit workloads (`peak = 8,388,608 < 2^31`).

Replacing primes with maximal prime-powers up to 256 keeps 54 pairwise coprime channels while raising exact range above `2^362`: an exact `2,027,025x` lift over `256` plus 53 odd primes (`341` bits) and `259,459,200x` over all 54 primes (`334` bits).

## Single-machine laptop GPU measurements (uncontrolled)

Timings in `RECEIPT_SM86_CPU_E2E.json` come from one NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB VRAM, driver `615.78.08`, CUDA `13.2`, PyTorch `2.15.0+cu132`, Triton `3.9.0`, TF32 off). These are uncontrolled single-machine laptop measurements (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`), not datacenter claims. Post-exit VRAM returned to `2 MiB` with `0` active compute apps and `0` bytes allocated in PyTorch.

Across all 93 GPU cells, 84 exact methods passed independent Python integer verification with `max_abs_err = 0`. All 9 lossy FP32 control cells (`R_fp32_lossy_control` with errors `6,667` to `5.28e10`, and `dirac_m2h_hl8_fp32_lossy` with errors `93` to `787`) were flagged as inexact and excluded from winners.

| Algebra and tier | Size N | Baseline (exact) | Transformed method (exact) | Dev E2E (ms) | Cold E2E (ms) | Stationary-B (ms) | Verdict |
|---|---:|---|---|---:|---:|---:|---|
| Real `low_exact` | 1024 | `R_direct_fp32` (0.256 / 1.526) | `R_direct_int8` | 0.110 | 0.871 | 0.110 | Native INT8 wins (negative control, 2.34x dev / 1.75x cold) |
| Real `wide_42b` | 256 | `R_fp64_native` (0.261 / 0.474) | `R_fused_triton_9ch_rns_int8` | 0.347 | 0.588 | 0.331 | RNS loses at small N (1.33x slower dev, 7.27x at N=64) |
| Real `wide_42b` | 1024 | `R_fp64_native` (7.947 / 10.336) | `R_fused_triton_9ch_rns_int8` | 2.504 | 4.864 | 2.172 | Crosses over at N>=512: 3.17x vs FP64, 1.89x vs Ozaki FP32 |
| Dirac `wide_64b` | 512 | `dirac_m2h_hl8_fp64` (76.454 / 93.816) | `dirac_fused_triton_m4_9ch_int8` | 16.709 | 30.682 | 15.666 | Wins all N=32..512 (4.35x to 7.65x dev, 3.06x to 5.93x cold) |
| Dirac `mod_241` | 512 | `dirac_m2h_hl8_fp64` (76.454) | `dirac_fused_triton_m4_1ch_mod241` | 1.135 | 8.442 | 0.995 | 67.4x dev vs FP64; PCIe dominates cold (stay device-resident) |
| Cl(0,6) `low_exact` | 256 | `cl06_butterfly_m8_fp32` (5.999 / 10.493) | `cl06_fused_triton_butterfly_m8_int8_direct` | 2.557 | 5.130 | 2.414 | Wins all N=16..256 (2.35x to 5.61x dev, 2.04x to 3.68x cold) |
| Cl(0,6) `wide_64b` | 128 | `cl06_butterfly_m8_fp64` (10.018 / 12.363) | `cl06_fused_triton_butterfly_m8_9ch_int8` | 11.076 | 13.297 | 8.172 | Loses cold/dev (1.11x slower) on 4x-reload pack; wins stat-B 1.14x |
| Cl(0,6) `wide_64b` | 256 | `cl06_butterfly_m8_fp64` (70.997 / 88.293) | `cl06_fused_triton_butterfly_m8_9ch_int8` | 53.842 | 70.720 | 39.228 | GEMM 8.04x faster; wins 1.32x dev / 1.25x cold / 1.74x stat-B |
| Zorn `low_24b` | 512 | `zorn_8gemm_fp32` (2.654 / 4.995) | `zorn_fused_triton_8gemm_int8_direct` | 0.728 | 2.180 | 0.699 | Wins all N=32..512 (3.65x dev / 2.29x cold at N=512, 0 ppm regret) |
| Zorn `wide_64b` | 128 | `zorn_8gemm_fp64` (1.664 / 2.070) | `zorn_fused_triton_8gemm_9ch_int8` | 1.710 | 2.109 | 1.741 | Loses at N<=128 (2.86x at N=32, 1.03x tie at 128) on 72 launches |
| Zorn `wide_64b` | 512 | `zorn_8gemm_fp64` (37.003 / 41.543) | `zorn_fused_triton_8gemm_9ch_int8` | 10.568 | 13.984 | 9.926 | Crosses over at N>=256: 3.50x dev / 2.97x cold / 3.73x stat-B |

## Real CPU stage timings and 16-world CLCI-v2 fixture

The shared 16-world `CLCI-v2` fixture (`464` items, SHA-256 `caee2af608dd9ecbde82095ee96273ae93f3883a4e8e23f06590b9a14582e2bc`, zero world overlap, live gold-mutation non-leakage verified) separates surface shortcuts from structural graph reasoning.

Surface control `Ctrl-4` drops to `48 / 96` (50.0%) on unseen Swahili and `0 / 64` on corrections. Selective residual graph `Arm D` clears `320 / 320` unseen worlds, `64 / 64` corrections, and `32 / 32` wordplay items with `0 / 368` non-residual fetches (`16 / 16` paired world wins).

Without Swahili lexical entries (`parse_seen_lexicon_only`), `Arm D` scores `48 / 96` (50.0%), establishing the zero-shot lexical floor below the `96 / 96` multilingual structural ceiling. Host `RAPL` energy counters were unreadable without root (`UNREADABLE_NONROOT`), so energy is omitted rather than estimated.

| Context length L | Attention A1 cold (ms) | Graph D encode (ms) | Graph D cold (ms) | Graph D amort-4 (ms) | Cold ratio A1/D | Amort-4 ratio A1/D | Peak RAM A1 / D (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | 0.2885 | 0.0897 | 0.1008 | 0.0335 | 2.86x | 8.60x | 33.42 / 3.70 (9.0x) |
| 64 | 0.4039 | 0.3618 | 0.3730 | 0.1017 | 1.08x | 3.97x | 148.67 / 3.38 (44.0x) |
| 128 | 0.5548 | 0.7322 | 0.7433 | 0.1942 | 0.75x (loss) | 2.86x | 423.24 / 5.06 (83.6x) |
| 256 | 1.0132 | 1.5086 | 1.5208 | 0.3893 | 0.67x (loss) | 2.60x | 1,357.08 / 9.31 (145.8x) |
| 512 | 2.2830 | 3.1518 | 3.1649 | 0.8011 | 0.72x (loss) | 2.85x | 4,760.77 / 17.81 (267.3x) |
| 1024 | 7.8031 | 6.4743 | 6.4885 | 1.6328 | 1.20x (crossover) | 4.78x | 17,712.14 / 35.00 (506.1x) |

Interpreted Python string parsing makes single-query `Arm D` lose to vectorized BLAS attention at `L = 128..512`, confirming why op-count models alone are insufficient. Quadratic attention overtakes linear parsing at `L = 1024` (1.20x cold speedup and 506x lower peak memory), while 4-query graph reuse wins at every length (2.60x to 8.60x).

## Reproduction

Run from `studies/clifford-wedderburn-zorn-e2e/`:

```sh
# 1. Exact Python verification (3 isolated modes, byte-identical stdout)
python3 -I -B verify_clifford_wedderburn_zorn.py > /tmp/cwz_m1.out
python3 -I -O -B verify_clifford_wedderburn_zorn.py > /tmp/cwz_m2.out
python3 -I -B -W error verify_clifford_wedderburn_zorn.py > /tmp/cwz_m3.out
cmp /tmp/cwz_m1.out /tmp/cwz_m2.out && cmp /tmp/cwz_m1.out /tmp/cwz_m3.out
rm -f /tmp/cwz_m1.out /tmp/cwz_m2.out /tmp/cwz_m3.out

# 2. Standalone Lean 4.37.1 proofs and independent kernel check
lean --root=. -M 2048 -j 1 -DwarningAsError=true -o CliffordWedderburnZornCore.olean CliffordWedderburnZornCore.lean
LEAN_PATH=. leanchecker --fresh CliffordWedderburnZornCore
LEAN_PATH=. lean -M 2048 -j 1 -DwarningAsError=true check_axioms.lean
rm -f CliffordWedderburnZornCore.olean

# 3. Checksums
sha256sum -c SHA256SUMS.txt
```

To re-run the optional GPU and CPU wall-time benchmark (requires PyTorch with CUDA and Triton):

```sh
python3 -I -B bench_clifford_wedderburn_zorn_sm86.py
```

## Boundaries

All GPU timings belong to one laptop RTX 3080 with TF32 disabled and do not extrapolate to datacenter hardware. Wide 9-channel `Cl(0,6)` loses at `N = 128` because the unrolled Triton packer reloads each input coordinate four times; a shared-memory single-load butterfly is left for follow-on kernel work.

Similarly, 9-channel Zorn loses at `N <= 128` due to 72 sequential matmul launches, and single-query CPU graph compilation loses at `L = 128..512` due to Python string parsing.
