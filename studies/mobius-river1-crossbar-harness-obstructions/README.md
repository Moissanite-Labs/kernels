# Mobius Curvature Jets, River-1 Kernel Obstructions, Crossbar Sneak-Path, Spectral Mixing, and Harness Non-Conjugacy

This study provides a pure-Init Lean 4.37.1 formalization (82 public theorems) and a standalone zero-float Python verifier covering five exact algebraic obstructions in numerical kernels, crossbar hardware, dynamical systems, and stateful harnesses.

Every proof compiles against Lean core alone with zero Mathlib imports, zero `sorry`, zero `native_decide`, and zero floating-point arithmetic. The Python verifier runs completely offline with standard-library integers and fractions only, plus five fail-closed negative mutation traps.

## Files

| File | Role |
| --- | --- |
| `MobiusRiver1CrossbarHarnessCore.lean` | Pure-Init Lean 4.37.1 formalization (82 public theorems, zero Mathlib, zero `sorry`, zero `native_decide`) |
| `check_axioms.lean` | `#print axioms` audit covering every public theorem (`82/82`) |
| `verify_mobius_river1_crossbar_harness.py` | Standalone exact verifier (zero floats, zero bare asserts, zero true division, five negative traps) |
| `lean-toolchain` | Pinned Lean toolchain (`leanprover/lean4:v4.37.1`) |
| `SHA256SUMS.txt` | SHA-256 digests for all study files |

## Summary of proved results

### Part 1: Canonical-flat Mobius curvature jets and stereographic gauge

- **Universal Thomas-Wigner associator equals Riemann tensor:** With `rho = K / 4`, Mobius gyroaddition in `Z[rho]/(rho^3)` recovers `x + y` at order `0` and `||x||^2 y - ||y||^2 x + 2 <x, y> y` at order `1`. Its order-1 associator equals `2 * (<y, z> x - <x, z> y)` for all 3D integer vectors `x, y, z`.

- **Curvature symmetries and vanishing loci:** The order-1 associator vanishes when `y = t * x` or when `z` is orthogonal to `x` and `y`, is skew-symmetric in `(x, y)`, and satisfies the First Bianchi identity. On `(2, -1, 3), (-1, 4, 1), (3, 2, -2)`, order-1 and order-2 jets equal `(8, 10, 22)` and `(776, 1096, -44)`.

- **Gauge jump and number-theory witnesses:** Under `x_v2 = 2 * x_v1`, conformal denominators match identically while the Poincare metric carries an exact factor of `4` (`4 * I` vs `I` at `K = 0`). Constructive checks confirm `7` coprime pairs in `[1, 3]^2` (`16` points of `P^1(Q)`) and the Reyssat `abc` triple `2 + 3^10 * 109 = 23^5` (`rad = 15042`, `rad^16 < c^10`).

### Part 2: River-1 architecture kernel obstructions

- **Sinkhorn `+ eps` sub-stochasticity:** Positive `eps` in every denominator forces `S / (S + eps) < 1`. For any `N >= 1`, the uniform fixed point `x* = (1 - eps) / N` has row and column sum `1 - eps` (`999999/1000000` at `N = 4, eps = 10^-6`).

- **Sparse column mass collapse:** Any sparse column with pre-normalization sum `S = eps` loses half its mass in one step (`S / (S + eps) = 1/2`), and any `0 < S < eps` loses strictly more than half.

- **Adaptive NVFP4 `4/6` vs `6`-max crossover:** Exact nearest-even E2M1 rounding (`{0, 1/2, 1, 3/2, 2, 3, 4, 6}`) proves neither ceiling dominates all 16-element blocks. On peak `1` plus 15 entries at `5/6`, `4`-max beats `6`-max by `4x` (`5/48` vs `5/12`); on `1/3`, `6`-max hits `0` while `4`-max incurs `5/192`.

- **Engram hash moduli and int64 headroom:** All 48 layer-1 and layer-30 moduli are genuine primes summing to `733,337,300` and `733,351,712` (`234,670,241,920` table parameters; `2,396,591,751,168` routed expert parameters). The largest multiplier product `7,013,420,225,326,413,405` stays below `2^63`.

- **Engram CRT bottleneck and Pigeonhole collisions:** The eight 4-gram moduli are pairwise coprime with `199`-bit CRT capacity, yet routing all eight heads through one 63-bit hash forces `8/8` correlated clashes. Because `79,750^4 = 40,450,395,003,906,250,000 > 4 * 2^63`, pure-Init `Fin` Pigeonhole forces at least `31,227,022,967,051,474,192` collisions.

- **Clipped SSMax crossover and log-entropy brackets:** The clamp boundary `1 + (p + 1)/2048 = 3` occurs at `p = 4095`. At `1M` context (`p = 1,048,575`), the scaled ratio is `171`, bracketed by `(5/3)^10 < 171 < (1673/1000)^10`; at `64K` (`p = 65,535`), the ratio `11` strictly undershoots `(4/3)^10`.

### Part 3: Two-proportion binomial tests and passive crossbar Kirchhoff sneak-path

- **Exact equal-sample two-proportion `z^2` statistics:** The pooled-variance ratio simplifies to `2 * n * (k1 - k2)^2 / ((k1 + k2) * (2n - k1 - k2))`. At `n = 300`, `286` vs `204` gives `40344/539` (`> 74`), `134` vs `105` gives `504600/86279` (`> 5`), and `188` vs `184` gives `200/1767` (`< 1/8`, statistical noise); flip rate `15/30 = 1/2` and `k = 20 > 6 * 3`.

- **Universal passive `N x N` crossbar Kirchhoff uniqueness:** A Sum-of-Squares energy proof over all `2(N - 1)` floating nodes proves `u* = (N - 1)/(2N - 1)`, `v* = N/(2N - 1)` is the unique KCL solution for every `N >= 2`.

- **Linear sneak-path conductance growth:** Total read conductance equals `G_target + ((N - 1)^2 / (2N - 1)) * G_0`, bounded strictly within `((N - 2)/2, N/2)` for all `N >= 2` (`1/3` at `N = 2`, `81/19` at `N = 10`, `3969/127 > 31.25` at `N = 64`).

### Part 4: Rational `SO(2, Q)` spectral mixing and `C^r` bump blowup

- **Universal discriminant factorization and mixing threshold:** For any integer rotation `rotMat p q` and `diag(l1, l2)`, the discriminant factors as `(p^2 + q^2)(l1 - l2)^2 - q^2(l1 + l2)^2`. When `p^2 + q^2 = r^2`, complex mixing (`disc < 0`) holds if and only if `|q / r| > |l1 - l2| / |l1 + l2|`.

- **Concrete thresholds and 4-step accumulation:** On contracting `diag(2, 1/4)` (`det = 1/2`), the threshold is `7/9`. Triple `(4, 3, 5)` stays real (`31/25`), `(5, 12, 13)` mixes (`-3383/2704`), and small rotation `(24, 7, 25)` fails at step 1 (`1666/625`) yet mixes in 4 exact `SO(2, Q)` steps (`-2682049150991/2441406250000`).

- **Geometric `C^r` bump blowup:** Localizing a `C^1` perturbation `eps` onto width `0 < delta < 1` grows strictly as `eps / delta^(r - 1)` across regularity orders `r >= 2` (`10 > 1` for `eps = 1/100, delta = 1/1000` at `r = 2`).

### Part 5: Stateful harness non-conjugacy and rectangular puncture census

- **Append-only and budget-bounded non-conjugacy:** Any stateful harness with snapshot overwrite forces every transition-preserved state predicate to be constant. Therefore, any harness carrying a non-decreasing sequence counter (`seq s <= seq t`, such as an append-only audit log) or non-increasing gas budget (`budget t <= budget s`) fails overwrite and cannot be isomorphic to any state-complete harness.

- **Synchronous puncture obstruction:** Synchronous product harnesses force rectangular success sets and cannot puncture single points. For all `m, n >= 2`, no single-point puncture on an `m x n` grid is rectangular.

- **Exact finite rectangle census:** Distinct nonempty factor pairs produce distinct rectangles, giving `(2^m - 1)(2^n - 1) + 1 < 2^(m * n)` for all `m, n >= 2`. Exhaustive bitmask checks confirm `10/16` (`2x2`), `22/64` (`2x3`), and `50/512` (`3x3`) rectangles with zero rectangular single-point punctures.

## Scope limits

No GPU kernel, neural-network weight file, or network request is executed in this study. All proofs and Python checks run offline using exact integer and rational arithmetic.

## Reproduction

```bash
# Python R4 3-mode verification (byte-identical stdout, zero stderr)
python3 -I -B verify_mobius_river1_crossbar_harness.py
python3 -I -O -B verify_mobius_river1_crossbar_harness.py
python3 -I -B -W error verify_mobius_river1_crossbar_harness.py

# Lean 4.37.1 verification (pure Init, zero Mathlib)
lean -DwarningAsError=true -M 2048 -j 1 -o /tmp/MobiusRiver1CrossbarHarnessCore.olean MobiusRiver1CrossbarHarnessCore.lean
LEAN_PATH=/tmp leanchecker --fresh MobiusRiver1CrossbarHarnessCore
LEAN_PATH=/tmp lean -DwarningAsError=true -M 2048 -j 1 check_axioms.lean

# File seal check
sha256sum -c SHA256SUMS.txt
```
