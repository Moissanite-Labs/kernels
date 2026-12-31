# Why the reopened prototypes peel (T1-T4 false-bedrock sieve)

Each chain tests an apparent obstacle in four ways. T1 checks a prototype by
exact substitution to exclude a numerical artifact. T2 changes basis, metric,
or measured quantity. T3 tries a dual construction, inversion, or quotient
that could bypass the obstacle. T4 identifies the hypotheses under which the
remaining obstruction has a proof. All T1/T2/T3 instances below were replayed
by the independent exact oracle (16,355 checks, zero shared code).

## 1. Why can strict damping amplify a measured norm? (A-2/A-5 guard)

- **T1.** Cat map `U = [[2,1],[1,1]]`, `D = diag(3/4,1/4)`: pure damping
  contracts both basis vectors, yet the retrace gives `R e1 = (5/4,-1)` with
  squared length `41/16 > 1`, exact substitution, no artifact.
- **T2.** In transport coordinates the unit ball is an ellipsoid with metric
  `H = U^{-T}U^{-1} = [[2,-3],[-3,5]]`; the defect `H - DHD` has
  `det = -471/256 < 0`, so a diagonal contraction can leave the ellipsoid.
  Column norm (`41/16`) and operator norm (`lambda_max(R^T R)` in
  `(45/16, 23/8)`) are certified as *distinct* quantities.
- **T3.** Erase the anisotropy (`D_iso = (3/4)I`): `[D_iso, UU^T] = 0`,
  `R == D_iso` exactly, zero gain. Align anisotropic damping with the metric
  eigenbasis (`Q34` rotation): `[D_align, U2 U2^T] = 0`, `R == D_align`.
  Every gain disappears under metric commutation.
- **T4.** A negative direction of `H - DHD` is necessary and sufficient for
  one-pass gain; the uniform criteria `A <= 1, B <= 1` (two-pass norm) and
  `-2 <= g <= 0` (spectral) are necessary and sufficient over *all* diagonal
  dampings, verified on 496 frames x 16 dampings plus exact limiting
  rank-one projection identities. **NO_FORCED_LINK** to any learned system.

## 2. Why can a safe single pass become unsafe when repeated? (dwell diagnostic)

- **T1.** `M_k = (U^{-1}D^kU)D^k` at `v = 99/100, s = 4/3, D = diag(v^9, v)`:
  full-matrix Sylvester tests give safe `k = 1..3`, expansive `k = 4..17`,
  safe `k >= 18`, replayed exactly for `k = 1..30`.
- **T2.** Change the measured quantity: the single-pass retrace
  `R_k = U^{-1}D^kU` has strictly decreasing
  `phi(k) = (r^k-t^k)^2/((1-r^{2k})(1-t^{2k}))` on four `(r,t)` pairs, the
  paradox is genuinely two-pass, not one-pass.
- **T3.** Reverse the rate order (`D = diag(v, v^9)`): the margin stays
  positive for all `k = 1..30` (matched null), the expansive window is a
  reversed-rate phenomenon, not generic.
- **T4.** The exact margin `det(I - M_k^T M_k) = (1-r^{4k})(1-t^{4k}) -
  s^2(r^k-t^k)^2 t^{2k}` decides every `k`; the window boundaries are exact
  rational sign changes, not numerical noise.

## 3. Why can an unstable mode protect the target? (A-3 feedback)

- **T1.** `a = 5/4 > 1, q = 1/4, g = 1/2`: Jury test passes
  (`P(1) = g - L = 5/16 > 0`, `det = 13/16 < 1`); unit step gives
  `y_3 = 13/16` closed vs `21/16` open vs `29/16` wrong-sign.
- **T2.** Separate the measured quantities: internal roots (char poly), DC
  gain (`-4/5` vs open `4/3`, improvement iff `2L < g`), and interval sums
  (telescoping `ell.(u_n - u_m)/(g-L)` exactly at `gc = 1-a`; per-step defect
  `= (gc + a - 1)d` proves the cancellation condition is exact and necessary).
- **T3.** Flip the sign (`g = -1/2`): `P(1) < 0`, hidden mode grows
  geometrically while the first samples look identical, a quiet output can
  hide instability (matched null).
- **T4.** Stability needs `L < g < V`; DC improvement needs `2L < g < V`;
  bounded interval sums need `gc = 1-a` inside the stable interval. The Bode
  waterbed is unavoidable: mean-square floor `1 + g^2/(1+a^2) = 45/41 > 1`
  for every input path `c` (completing-the-square identity), quarter-frequency
  `|H(i)|^2 = 656/585 > 16/17`, the `L^inf` cost is honestly exposed, not
  hidden. **NO_FORCED_LINK** to any recurrent learned system.

## 4. Why does the bandpass not blow up? (A-6)

- **T1.** Shear `s = 4`, `D^k = diag((3/4)^k, (1/4)^k)`: column norms
  `1, 65/16, 1025/256, ...` peak at `k = 1` then decay below 1 by `k = 6`.
- **T2.** Operator norm vs column norm kept distinct: full-norm unsafe window
  is exactly `[1..4]` (full-matrix Sylvester, `k = 1..40`), while the e2 column
  readout stays above 1 only at `k = 1,2`, different windows, both exact.
- **T3.** The symplectic cotangent lift `diag(R_k, R_k^{-T})` preserves `J_4`
  exactly for `k = 0..8` (det 1), the dual construction recovers volume
  preservation that bare damping loses (`det R_k = (rt)^k < 1`).
- **T4.** Eventual contraction is proven, not observed: Frobenius tail
  `\|R_k\|_F^2 <= 18(9/16)^k < 1` for `k >= 6` (sharp: exceeds 1 at `k = 5`),
  zero `e^{+ad}` blowup. The C-4 wall stands: no nonzero bilinear form is
  invariant under `|lam| != 1` (`lam^4` Frobenius scaling null).

## 5. Why can disjoint regions be steered independently? (A-4a DtN)

- **T1.** Asymmetric contacts derive `T = (1/12)[[2,1],[1,2]]` from an actual
  graph Laplacian Schur complement (re-derived independently); interior drop
  `(1,0)` is produced by boundary voltages `(8,-4)`.
- **T2.** Eliminate the interior: the Schur complement
  `S = [[6,-3/4],[-3/4,27/4]]` (`det = 639/16`) is the boundary current
  response; the Tellegen identity `P = v_B.i_B = 540` equals the edge
  dissipation sum computed independently, the boundary-input budget is
  explicit, no free lunch.
- **T3.** Symmetric contacts (`t = 0`): `T(0)` has equal columns, rank 1,
  common-mode image only; target `(1,0)` unreachable for *any* boundary input.
  As `t -> 0` the steering cost `\|T(t)^{-1}\|_F^2` diverges
  `160 -> 12318208/5329` exactly.
- **T4.** Full row rank is exactly the ability to prescribe every drop pair;
  `det(T(t)) = t(62-29t)/1584` gives the full parametrized family with the
  deadlock endpoint at `t = 0`. Conditioning gate `kappa_2(T) = 3 < 10^2`
  passes exactly. **NO_FORCED_LINK** to PDE/continuum analogues or hardware.

## 6. Why does the XOR gate need nonlinear mixing? (A-4b)

- **T1.** Quadratic beat `2cos(t1)cos(t2) = cos(t1-t2) + cos(t1+t2)` verified
  pointwise-exact at rational angles; 4-point and 6-point carriers both give
  readout `S = a XOR b` with `Delta = -2`.
- **T2.** Change the readout class: every additive/separable score
  `S(a,b) = A(a) + B(b)` has `Delta = 0` identically (625 exhaustive tables
  plus the general algebraic identity), the linear wall is exact.
- **T3.** Replace the product by a sum in the mixer (linear mixing null):
  `Delta = 0`, the cross-term is necessary in this model, not incidental.
- **T4.** The fast (sum-frequency) term averages to zero over the carrier
  period, leaving the slow DC beat `(-1)^(a+b)`; the mixer is a bilinear
  element. **NO_FORCED_LINK**: passive *linear* media cannot realize XOR;
  no hardware/energy claim is made (stage-1 energy gates remain open).

## 7. Why do decoupled gates and clean scratch work? (B-1, B-3)

- **T1.** FSM with `B = 2 < C = 4`: 12 reachable states, 2 hidden-window
  states (`s=1, v=0, B <= e < C`); formation fires inside the window with
  `pub` disabled and `ret` enabled; 0 false retractions over every firing.
- **T2.** Coupled null `B = C = 2`: window empty (14 reachable states), `pub`
  enabled immediately at formation, the decoupling is exactly the gap `B < C`.
- **T3.** Poison trace: decoupled gate retracts while hidden, final `(0,0,0)`,
  never visible; coupled gate publishes immediately, final `(2,1,1)`, `ret`
  disabled once visible, stuck visible.
- **T4.** Clean-scratch circuit `(x,b,0) -> (x, b^f(x), 0)`: permutation +
  involution + scratch restored on all inputs (0 corruptions, exhaustive);
  dirty catalytic witness `(0,0,1,0) -> (0,0,1,1)` corrupts the borrowed word
  (8/16) while the target bit stays correct, restoration, not reversibility
  alone, is the property that fails. Stage-1 empirical gates (OOD FPR,
  instruction-count comparisons) remain open and unclaimed.

## Replay scope and trust boundary

All T1-T3 instances above were replayed by
`verify_reopen_prototypes_independent.py` (16,355 exact checks, pure
`int`/`Fraction`, zero shared code with either prototype, zero floats, zero
bare asserts). T4 statements are the surviving hypothesis boundaries; anything
outside them, learned weights, PDE/GR analogues, hardware energy, retrieval
accuracy, is **NO_FORCED_LINK** and remains an open stage-1 experimental
gate, not a verified claim.
