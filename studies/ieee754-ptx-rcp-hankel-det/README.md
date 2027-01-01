# IEEE-754 PTX Reciprocal Division, 2-Adic Hankel Determinants, and Scalar Bit-Width Walls

This study packages standalone Lean 4.37.1 proofs and an exact Python 3 standard-library verifier covering four exactness and representation boundaries in GPU compilers, exact linear algebra, and fast Fourier circuits.

It proves two IEEE-754 rounding and sign-of-zero defects in reciprocal-based GPU division lowering together with their repairs, and proves the exact token crossover where ahead-of-time compilation overtakes just-in-time compilation on regressing workloads.

It also formalizes cyclic mod-2 block-Hankel invertibility and centered signed-integer recovery for deterministic exact determinants, and establishes sharp factorial bit-width walls against floating-point and residue-number ceilings.

Compiler and kernel engineers can use these proofs and exact verifiers to check branchless GPU floating-point lowering guards, budget build-versus-runtime tradeoffs, and verify when residue-number channels run out of bit width.

## Contents

| File | Role |
|---|---|
| `Ieee754PtxRcpHankelDetCore.lean` | Standalone Lean 4.37.1 proofs importing only core `Init` (39 public theorems, zero external libraries, zero warnings). |
| `check_axioms.lean` | Prints the axiom dependencies of all 39 public theorems (standard axioms or empty only). |
| `verify_ieee754_ptx_rcp_hankel_det.py` | Pure Python 3 standard-library verifier using exact integers and fractions, zero bare asserts, and byte-identical output across isolated, optimized, and warning-as-error runs. |
| `SHA256SUMS.txt` | SHA-256 checksums for every tracked file in this study. |

## Formal proofs in Lean 4

All 39 public theorems in `Ieee754PtxRcpHankelDetCore.lean` compile cleanly under `lean --root=. -M 2048 -j 1 -DwarningAsError=true`, pass `leanchecker --fresh`, and pass an uncached transitive fixed-point axiom audit across 497 roots (2,882 exact nodes and 2,983 hardened nodes, with `policy_violations=0`, `cache_underreports=0`, and `kernel_closure_extras=0`).

Axiom breakdown across the 39 public theorems: 10 zero-axiom, 1 `[propext]`, 3 `[propext, Classical.choice]`, and 25 standard `[propext, Classical.choice, Quot.sound]`, with zero `ofReduceBool`, `native_decide`, or `sorry`.

### Pillar 1: IEEE-754 binary64 PTX reciprocal trap and guard repair (`T1` to `T10`)

Using an exact integer dyadic rounding function `rnDiv`, we prove exact midpoint tie-to-even and above-midpoint rounding rules. For binary64 divisor `d = 2 - 2^-52` (`0x3fffffffffffffff`), exact `1 / d` sits strictly above `0.5 + 2^-54` and rounds up to `0x3fe0000000000001`.

From hardware seed `0.5` (`0x3fe0000000000000`), both the cubic Halley step and final Newton step hit the exact midpoint tie `0.5 + 2^-54` and round to even back down to `0.5`.

Branchless reciprocal division `q = a * r`, `rest = fma.rn(-d, q, a)`, `fma.rn(r, rest, q)` hits the same tie-to-even trap for every power-of-2 pair `(2^k, 2^m * (2 - 2^-52))`. It under-rounds by 1 ULP (`0x3fe0000000000000` vs `0x3fe0000000000001` for `1.0 / d`, and `0x4010000000000000` vs `0x4010000000000001` for `8.0 / d`).

Inside the tame and apart range `[2^-60, 2^60]`, this covers `29,040` positive-dividend pairs and `58,080` signed-dividend pairs with strictly normal quotient exponents in `[1, 2046]`.

Adding the upper-20-bit mantissa guard `(upper_bits(d) & 0xfffff) != 0xfffff` catches every such divisor and restores exact IEEE-754 rounding. A separate control proves that constant-divisor lowering using exact `rn(1 / d) = 0x3fe0000000000001` avoids the trap.

### Pillar 2: IEEE-754 NaN sign-of-zero flip and JIT crossover law (`T11` to `T20`)

In IEEE-754, `sqrt(-1.0)` produces `NaN`, and `fmax(NaN, -2.0)` returns `-2.0`. A compiler pass that marks `sqrt`, `fabs`, or `x * x` as unconditionally nonnegative and propagates that flag across `fmax(a, b)` via logical OR falsely classifies `fmax(sqrt(-1.0), -2.0)` as positive.

When `+0.0` divides `-2.0` on a reciprocal fast path using round-toward-negative-infinity (`fma.rm`) for the residual, the fast path computes `q = -0.0`, `rest = fma.rm(+2.0, -0.0, +0.0) = -0.0`, and `fma.rn(-0.5, -0.0, -0.0) = +0.0`. This flips IEEE-754 `-0.0` to `+0.0` in both binary32 and binary64.

A control theorem confirms that `fma.rm` preserves both `+0.0` and `-0.0` whenever `d > 0`. Structural induction then proves that a three-valued nonneg-and-not-NaN predicate eliminates the sign flip universally.

For ahead-of-time versus just-in-time compilation with build saving `E_aot - E_jit_build`, first-launch compile latency `E_jit_load`, and throughput rates `r_jit < r_aot`, cleared-integer inequalities prove exact crossover conditions and monotonicity in `E_jit_load`.

Even at `E_jit_load = 0`, saving `145.8` seconds of clean build time crosses over in favor of ahead-of-time compilation at `631,574` tokens for `193` vs `202` tok/s (`0.95x`) and `1,163,618` tokens for `68.9` vs `69.5` tok/s (`0.99x`).

### Pillar 3: Dixon 2-adic Hankel invertibility, centered recovery, and Hilbert valuation (`T21` to `T30`)

For any integer matrix preconditioned modulo 2 to the `N`-cycle shift `M` on `N = m * d`, the projected block-Hankel moments `H_k = X_m^T L^k Y_m` satisfy `(H_k mod 2)_{r, c} = 1` if and only if `k = d - 1` and `r = c` for all `k < 2 * d - 1`. The block-Hankel operator therefore reduces modulo 2 to the block reversal `J`, whose involution `J (J v) = v` guarantees invertibility modulo every `2^s`.

We prove correctness and uniqueness of Dixon 2-adic lifting, exact signed integer recovery via `centerMod2Pow` for every integer strictly inside `(-2^(s-1), 2^(s-1))`, and the height window `2^(k * b) < 2^(4 * d * b + 3)` for all `k < 4 * d`.

We further prove 2-adic valuation conservation `v_2(det A) = sum e_i` for odd reduced massagers, exact Cauchy-Hilbert scaled determinants and 2-adic valuations `(0, 2, 0, 5, 4)` for `n = 2..6`, and the geometric-series bound `dyadicNestedWork a L < 2 * (2^L)^a` for `a >= 3`.

### Pillar 4: Scalar bit-width walls and normal contraction bound (`T31` to `T38`)

For recursive tetration `tower 0 m = m`, `tower (h + 1) m = 2 ^ tower h m`, monotonicity and exact values confirm `tower 2 6 = 2^64`.

Sharp factorial threshold theorems prove the exact index `k` where `k!` first exceeds common hardware and residue-number bit-width ceilings: `k = 11` for binary32 (`24` bits), `k = 19` for binary64 (`53` bits), `k = 22` for 9-channel RNS (`68` bits), and `k = 75` for 54-channel Chebyshev RNS (`362` bits).

For any real symmetric positive-semidefinite contraction with eigenvalues in `[0, 1]` (such as the normalized Hilbert matrix `H_N / pi`), a universal integer distance bound proves `(x - lam)^2 + y^2 >= (R - S)^2`, giving Kreiss constant `K = 1` and growth exponent `beta(1) = 0`.

Two final theorems verify the Pythagorean Kreiss identities and universal positivity of every coefficient in the first two Kreiss tridiagonal polynomial minors for all rational `0 < d < 1`.

## Reproduction

Run from `studies/ieee754-ptx-rcp-hankel-det/`:

```sh
# 1. Exact Python verification (3 isolated modes, byte-identical stdout)
python3 -I -B verify_ieee754_ptx_rcp_hankel_det.py > /tmp/ihd_m1.out
python3 -I -O -B verify_ieee754_ptx_rcp_hankel_det.py > /tmp/ihd_m2.out
python3 -I -B -W error verify_ieee754_ptx_rcp_hankel_det.py > /tmp/ihd_m3.out
cmp /tmp/ihd_m1.out /tmp/ihd_m2.out && cmp /tmp/ihd_m1.out /tmp/ihd_m3.out
rm -f /tmp/ihd_m1.out /tmp/ihd_m2.out /tmp/ihd_m3.out

# 2. Standalone Lean 4.37.1 proofs and independent kernel check
lean --root=. -M 2048 -j 1 -DwarningAsError=true -o Ieee754PtxRcpHankelDetCore.olean Ieee754PtxRcpHankelDetCore.lean
LEAN_PATH=. leanchecker --fresh Ieee754PtxRcpHankelDetCore
LEAN_PATH=. lean -M 2048 -j 1 -DwarningAsError=true check_axioms.lean
rm -f Ieee754PtxRcpHankelDetCore.olean

# 3. Checksums
sha256sum -c SHA256SUMS.txt
```
