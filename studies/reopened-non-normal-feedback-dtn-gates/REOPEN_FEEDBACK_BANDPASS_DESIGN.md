# Reopened Class-A Operator Prototypes: Metric-Safe Layer Guard, Unstable-Mode Feedback, Anisotropic Bandpass

Design companion to `reopen_feedback_and_bandpass_proto.py`. Every claim below is
checked by that script in exact `int`/`Fraction` arithmetic (pure standard library,
zero floats, zero bare `assert`s, deterministic output). Scope is finite exact
operator algebra only: **NO_FORCED_LINK** from any result here to PDE blowup,
cosmic censorship, learned-weight causality, hardware energy floors, or inference
accuracy/throughput. Column norms, operator norms, and spectral radii are kept
distinct throughout; no causal attribution to unmeasured weights is made anywhere.

## Module 1: Metric-Safe Non-Normal Layer Guard (mechanisms A-2 / A-5)

Let `U = [[a,b],[c,d]]` be a rational invertible transport, `Delta = ad - bc != 0`,
`R = U^-1 D U` for diagonal damping `D = diag(r,t)`, `0 < r,t <= 1`, and `M = R D`
(the two-pass operator). Define exactly

```
g = bc/Delta,   A = a^2(c^2+d^2)/Delta^2,   B = d^2(a^2+b^2)/Delta^2.
```

**Uniform-diagonal certificate (valid for EVERY diagonal `D` at once):**

| Property for all `0 < r,t <= 1` | Necessary & sufficient condition |
|---|---|
| `\|R\|_2 <= 1` (one pass) | `ac + bd = 0` (rows of `U` orthogonal) |
| `\|M\|_2 <= 1` (two passes) | `A <= 1` and `B <= 1` |
| `rho(M) <= 1` | `-2 <= g <= 0` |

The script verifies the underlying exact identity on a frame × damping grid:

```
det(I - M^T M) = (1 - r^4)(1 - t^4) - (r - t)^2 ((A-1) r^2 + 2 g r t + (B-1) t^2),
```

and exhaustively enumerates all **496** invertible integer frames with entries in
`{-2..2}`, counting **80 / 248 / 456** frames satisfying the one-pass / two-pass-norm /
spectral uniform conditions respectively (matched enumeration control).

**Frame-switched Sylvester safety (concrete deployed `M`):** the exact
leading-minor test `I - M^T M > 0` certifies `\|M\|_2 < 1`, and since
`max_{Q in SO(2)} rho(QM) = \|M\|_2`, it certifies `rho(QM) < 1` for **every** frame
switch `Q`. The script demonstrates both directions on an exact rational rotation
grid (36 Pythagorean rotations): a Sylvester-safe two-pass shear stays spectrally
stable under all 36 switches, while the unsafe cat-map operator exhibits 23/36
switches with `rho(QM) > 1`.

**Cat-map witness (A-5):** for `U = [[2,1],[1,1]]` (det 1) and `D = diag(3/4, 1/4)`,
pure damping contracts every basis vector, yet the retrace gives
`R e1 = (5/4, -1)` with `\|R e1\|_2^2 = 41/16 > 1`, and the exact metric-defect
congruence `I - R^T R = U^T (H - D H D) U` with `H = U^-T U^-1 = [[2,-3],[-3,5]]`
has `det(H - DHD) = -471/256 < 0`. Alternating transports yield `R^T R` with
`det = 9/256` and characteristic polynomial negative at 1 (spectral radius > 1);
a quarter-turn switch `Q90 R` also has `rho > 1`. The uniform-diagonal certificate
**REJECTS** this transport (`g = 1`, `A = 8`, `B = 5`, `ac+bd = 3`: all conditions
fail), and the concrete Sylvester test **REJECTS** the deployed two-pass matrix.

**Stabilization filter (cures, both re-certified ACCEPT):**
1. *Isotropic damping* `D_iso = (3/4) I`: `[D_iso, U U^T] = 0`, so
   `H - D H D = (7/16) H > 0`, `R = D_iso` exactly (zero excess gain), and the
   cured quarter-turn stays strictly contractive.
2. *Metric-aligned anisotropic damping*: with the rational rotation
   `Q34 = (1/5)[[3,-4],[4,3]]`, `U2 = Q34 diag(2,1) Q34^T` and
   `D_align = Q34 diag(3/4,1/4) Q34^T` satisfy `[D_align, U2 U2^T] = 0`, giving
   `R = D_align` exactly and a strictly positive-definite defect, anisotropic
   damping survives when aligned with the metric.

The filter pipeline is: uniform-diagonal certificate (strongest, all `D`) →
concrete Sylvester certificate at the deployed `D` → metric-aligned cure →
re-certify. The two certificate families are independent: a nonzero upper shear
`s = 1/2` has `g = 0`, `A = 1` but `B = 5/4 > 1` (uniform two-pass norm FAILS)
while its concrete two-pass matrix at `(r,t) = (3/5,1/5)` passes Sylvester and all
36 grid frame switches.

**Bandpass dwell-time diagnostic:** for `M_k = (U^-1 D^k U) D^k` with
`U = [[1, 4/3],[0,1]]`, `v = 99/100`, `D = diag(v^9, v)` (reversed rates),
`M_k = [[r^2k, s(r^k - t^k) t^k],[0, t^2k]]` and the exact margin

```
det(I - M_k^T M_k) = (1 - r^4k)(1 - t^4k) - s^2 (r^k - t^k)^2 t^2k
```

is **positive (safe) for k in {1,2,3}, negative (expansive) for k in [4..17], and
positive (safe) again for k >= 18**, verified for `k = 1..30` against both the
closed form and the full-matrix Sylvester test at `k in {1,3,4,10,17,18,30}`.
Matched null: the forward rate order `(r,t) = (v, v^9)` **never** amplifies for
any `k = 1..30`. Single-pass control: `R^k = U^-1 D^k U` has strictly decreasing
`phi(k) = (r^k - t^k)^2 / ((1 - r^2k)(1 - t^2k))` on a four-point `(r,t)` grid,
`k = 1..8` (monotone safe dwell, the paradox is genuinely two-pass).

## Module 2: Schur-Stable Unstable-Mode Feedback Controller (mechanism A-3)

Loop (discrete time, `a = 5/4 > 1` unstable hidden mode, `q = 1/4`, gain `g = 1/2`,
input path `c`):

```
x' = a x + y + c d,     y' = q y + d - g x,     M = [[a, 1], [-g, q]]
L = (a-1)(1-q) = 3/16,  V = 1 - a q = 11/16.
```

* **Internal stability exactly `L < g < V`** (Jury test on
  `P(lam) = (lam-a)(lam-q) + g`: `P(1) = g - L > 0`, `P(-1) > 0`,
  `det M = aq + g = 13/16 < 1`; interval nonempty iff `a + q < 2`).
* **Strict DC disturbance rejection exactly `2L < g < V` at `c = 0`:** solving
  `(I - M)(x,y)^T = (0,d)^T` gives `y/d = -(a-1)/(g-L) = -4/5` versus the open
  channel `1/(1-q) = 4/3`; improvement over open starts strictly above `2L = 3/8`
  (exact cross-multiplication). Unit step from rest: `y_3 = 13/16` (closed),
  `21/16` (open), `29/16` (reversed sign).
* **Matched null (wrong sign):** `g = -1/2` gives `P(1) < 0` (root outside the
  unit disk); simulation shows the hidden mode growing geometrically
  (`|x_20| > 100|x_10|`, `|x_40| > 100|x_20|`) and the output exploding, a quiet
  output can hide instability, and a wrong sign destabilizes.
* **Exact Lyapunov metric:** `P0 = [[1/2,1/2],[1/2,1]]` is SPD and
  `M^T P0 M = (13/16) P0` exactly, with `13/16 < 100/121` (contraction factor
  `< 10/11`); `b = (c,1)^T` gives `b^T P0 b = 5/8` and `ell P0^-1 ell^T = 5/8`
  for `ell = (g, a-1)`.
* **Exact interval cancellation `g c = 1 - a`:** at `c = -(a-1)/g = -1/2` the
  one-step identity `ell.(u_{n+1} - u_n) = (g-L) y_n + (g c + a - 1) d_n` loses
  its `d`-term, so every interval sum telescopes:
  `sum_{j=m}^{n-1} y_j = ell.(u_n - u_m)/(g - L)`. Verified on a 60-tick
  adversarial bounded disturbance for **all** `m < n` (1830 exact identities);
  max observed `|sum| = 15265/4096 <= 44` (the certified all-horizon bound from
  dual Cauchy-Schwarz: `2 * 11 * (5/8) / (5/16) = 44`), and
  `||u_n||^2_P0 <= 605/8` throughout. Worst-case interval averages are `<= 44/N`.
* **Matched nulls:** the open loop (`g = 0`) unit-step sums grow like `4n/3`
  (sum over 60 ticks `> 60`); with the wrong input path `c = 0` the `d`-coefficient
  `a - 1 != 0` survives, the unit step converges to the nonzero limit `-4/5`, and
  interval sums grow linearly (no horizon-independent bound exists for `c != (1-a)/g`).
* **Bode waterbed / quarter-frequency peak monitor (honest `L^inf` exposure):**
  with `H(lam) = (lam - a)/((lam-a)(lam-q) + g)` (closed, `c = 0`) and
  `H_o(lam) = 1/(lam - q)` (open), the exact equivalence
  `|H|^2 > |H_o|^2  <=>  g + 2 Re((lam-a)(lam-q)) < 0` (for `g > 0`) is verified on
  an exact Gaussian-rational unit-circle grid. At the quarter-frequency point
  `lam = i` (period-4 input): `|H(i)|^2 = 656/585 > 16/17 = |H_o(i)|^2` and
  `656/585 > 1`, **the DC-successful loop amplifies quarter-frequency
  oscillations both absolutely and relative to open** (cross-multiplied:
  `656*17 = 11152 > 9360 = 585*16`). DC and Nyquist monitors attenuate
  (`|H(1)|^2 = 16/25 = (4/5)^2`, `|H(-1)|^2 < 1`).
* **Universal waterbed floor for ANY input path `c`:** the closed/open ratio
  `F(lam) = (lam - a - g c)(lam - q)/P(lam) = 1 + (b1 lam + b0)/P(lam)` has exact
  Laurent coefficients `h1 = -g c`, `h2 = -g(1 + a c)` (verified), and its exact
  mean-square on the unit circle, computed in closed form from the 2x2 Lyapunov
  equation `X = A^T X A + e1 e1^T` and cross-checked against 120-term series
  partial sums, satisfies
  `mean |F|^2 >= 1 + h1^2 + h2^2 = 1 + g^2(c^2 + (1+ac)^2) >= 1 + g^2/(1+a^2) = 45/41 > 1`
  (completing the square in `c`, minimum `1/(1+a^2)` at `c = -a/(1+a^2)`, all
  verified exactly). Hence **max_{|lam|=1} |F|^2 > 1 for every `c`**: exact DC
  interval cancellation still pays an unavoidable pointwise frequency cost.
  Exact means: `2651/795` at `c = 0`, `376/159` at `c = -1/2`; the grid exhibits
  concrete amplified frequencies (`|F|^2 = 2385/97` at `c = 0`, `1696/97` at
  `c = -1/2`). This is the honest wall: no pointwise `L^inf` attenuation and no
  arbitrarily small primitive error follow from the interval bound.

## Module 3: Anisotropic Sheared-Damping Bandpass & Symplectic J_4 Lift (mechanism A-6)

With shear `s = 4`, `U = [[1,4],[0,1]]`, `D_k = diag((3/4)^k, (1/4)^k)`,
`R_k = U^-1 D_k U = [[r^k, s(r^k - t^k)],[0, t^k]]`:

* **Exact finite-horizon transient gain (e2 readout):** `k = 0` gives exactly 1;
  `k = 1` gives `65/16 > 1` (peak); `k = 2` gives `1025/256 > 1`; the readout is
  below 1 for all `k >= 5`.
* **Full operator-norm window:** the exact margin
  `det(I - R_k^T R_k) = (1 - r^2k)(1 - t^2k) - s^2 (r^k - t^k)^2` is negative
  exactly for `k in {1,2,3,4}` and positive for `k = 5..40` (cross-checked against
  full-matrix Sylvester tests at `k in {1,4,5,6,40}`).
* **Guaranteed contraction for `k >= k0 = 6`, ZERO exponential blowup:** the exact
  Frobenius tail bound `||R_k||_F^2 = r^2k + s^2(r^k-t^k)^2 + t^2k <= (2+s^2) r^2k
  = 18 (9/16)^k` holds for all `k = 0..40`, is `< 1` from `k0 = 6` (and `> 1` at
  `k = 5`, so `k0` is sharp for this bound), decays like `(3/4)^k`, **not**
  `e^{+ad}`, and is `< 10^-8` by `k = 40`; per-`k` Sylvester PD confirms
  contraction for every `k = 6..40`. The reciprocal-scaling overflow wall is
  thereby avoided by finite-lag anisotropic shear, not by any 2D invariant
  bilinear form.
* **Exact symplectic cotangent lift:** `S_k = diag(R_k, R_k^-T)` (4x4) satisfies
  `S_k^T J_4 S_k = J_4` exactly for `k = 0..8` with `J_4 = [[0,I],[-I,0]]`, and
  `det S_k = 1` (volume preserving). Honest boundary: the bare damped `R_k` alone
  has `det = (3/16)^k < 1` for `k >= 1` and is **not** itself symplectic, the
  lift pays for loss by expansion in the conjugate variables.
* **Matched null (Class C wall):** for the dilation-rotation `G = 2 * Q34`
  (`|lam| = 2 != 1`), `||G^T M G||_F^2 = lam^4 ||M||_F^2 != ||M||_F^2` on three
  test matrices, no nonzero bilinear form is invariant, so the bandpass never
  relies on one.

## Verification Receipt

* Script: `reopen_feedback_and_bandpass_proto.py`, pure stdlib (`fractions`,
  `sys`), `int`/`Fraction` only, **zero floats, zero bare `assert`s** (all checks
  route through a counting `check()` that raises `RuntimeError` on failure),
  deterministic output, no external state.
* Result: **PASS**, `TOTAL_EXACT_CHECKS: 2957`, `MATCHED_NULL_CHECKS: 38`.
* 3-mode byte-identical parity (all with `PYCACHE=0`, i.e. `PYTHONDONTWRITEBYTECODE=1`
  plus `-B`; no `__pycache__` produced):
  * `python3 -I -B` → rc 0, stderr **0 B**
  * `python3 -I -O -B` → rc 0, stderr **0 B**
  * `python3 -I -B -W error` → rc 0, stderr **0 B**
  * stdout SHA-256 identical across all three modes:
    `0c51f71abd400b6f38f47105870dcf397cf489e64f61d05ea8adf29da832177e`
* Matched nulls (38) cover: forward-order dwell never amplifies (`k = 1..30`),
  negative-`g` destabilization and explosion, open-loop sum growth, wrong-`c`
  linear sum growth, and the `|lam| != 1` bilinear-invariance wall.

## Kill Gates / Falsifiers (for independent adversarial verification)

1. Any frame in the 496-frame enumeration whose uniform classification disagrees
   with the `ac+bd = 0` / `A,B <= 1` / `-2 <= g <= 0` table, or counts other than
   496 / 80 / 248 / 456.
2. Any `(U, r, t)` where the two-pass determinant identity fails exactly.
3. Any `k in 1..30` where the dwell margin sign disagrees with the full-matrix
   Sylvester test, or any forward-order `k` with margin `<= 0`.
4. Any stable `g` outside `(L, V)`, any `g` in `(2L, V)` failing DC improvement,
  or any interval sum violating the telescoping identity / the bound 44.
5. Any unit-circle grid point violating the frequency-test equivalence, or any
   `c` with waterbed mean-square `<= 1`.
6. Any `k` where the bandpass margin sign disagrees with Sylvester, any
   `k >= 6` failing contraction, any `k` violating the Frobenius tail bound, or
   any `k in 0..8` where the cotangent lift fails to preserve `J_4` exactly.

## Integration Notes

The three modules are self-contained exact building blocks intended for downstream
exact-kernel and physics operator libraries: the guard exports
`uniform_diagonal_cert` / `sylvester_pd` / `spectral_radius_le_one_2x2` plus the
dwell diagnostic; the feedback module exports the loop simulator, Jury test,
Lyapunov certificate, telescoping identity, and waterbed monitor; the bandpass
module exports `R_k` construction, margin classification, tail bound, and the
`J_4` cotangent lift. All interfaces are pure `Fraction` in / `Fraction` out.
