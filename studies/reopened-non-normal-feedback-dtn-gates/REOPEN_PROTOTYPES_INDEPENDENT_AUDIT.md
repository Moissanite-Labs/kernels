# Independent Adversarial Audit, Reopened Operator Prototypes

**Auditor role:** independent exact oracle, falsifier, final sealer.
**Scope:** both builder prototypes (`reopen_feedback_and_bandpass_proto.py`,
`reopen_passive_dtn_and_gates_proto.py`) and their design companions, attacked
against every kill gate of the reopen archaeology findings (classes A-2..A-6,
B-1, B-3, C-1..C-7) with a zero-shared-code exact `int`/`Fraction` oracle
(`verify_reopen_prototypes_independent.py`).

**Verdict: PASS, seal granted.** 16,355 independent exact checks, 0 failures.
Every headline claim of both prototypes was re-derived from scratch and
confirmed; matched negative nulls all behave as claimed. One note-level
finding (F-1) recorded below; zero kills.

## 1. Check enforcement summary

| Check | Requirement | Result |
|---|---|---|
| Column vs operator norm | exact distinction | **ENFORCED.** `\|R e1\|^2 = 41/16` certified as a *column* norm only; true operator norm `\|R\|_2^2 = lambda_max(R^T R)` certified in the exact rational interval `(45/16, 23/8)` via char-poly sign changes, strictly *above* the column norm. Both builders keep the quantities distinct. |
| Bode waterbed honesty | quarter-frequency amplification exposed | **ENFORCED.** Quarter-frequency `|H(i)|^2 = 656/585 > 16/17 = |H_open(i)|^2` re-derived from state space with exact Gaussian-rational arithmetic; universal floor `1 + g^2/(1+a^2) = 45/41 > 1` verified via completing-the-square identity; amplified frequencies exhibited on an independent exact unit-circle grid for every input path `c`. |
| Zero exponential blowup | exact eventual contraction | **ENFORCED.** Bandpass column norms peak at `65/16` (k=1), `1025/256` (k=2), contract below 1 for all `k >= 6` (exact det identity `det(I - R_k^T R_k) = (1-r^2k)(1-t^2k) - s^2(r^k-t^k)^2` verified against full matrices for k=0..24); Frobenius tail `18*(9/16)^k` sharp at `k0=6`. |
| Boundary-input accounting | explicit, no free lunch | **ENFORCED.** DtN steering to interior drop `(1,0)` requires boundary voltages `(8,-4)`; Tellegen identity `P = v_B . i_B = 540` verified two independent exact ways (Schur form == edge dissipation sum). No free lunch: `\|T(t)^{-1}\|_F^2` diverges `160 -> 12318208/5329` as `t -> 0`. |
| Nonlinear-mixing accounting | explicit cross-term necessity | **ENFORCED.** XOR `Delta = -2` achieved only via the quadratic beat term; additive/separable readouts proven `Delta = 0` (exhaustive 625-table null + general separable-score identity); linear (sum) mixing null gives `Delta = 0$. The cross-term is necessary in this model. |
| Scope discipline | no causal attribution to unmeasured learned weights; strict NO_FORCED_LINK to PDE/GR/hardware | **ENFORCED.** Static tokenized scan of all three scripts: 0 float literals, 0 bare asserts, 0 forbidden numeric imports. NO_FORCED_LINK register present in each artifact set (see F-1). Stage-1 empirical kill gates (learned-weight benchmarks, retrieval accuracy, hardware energy floors) remain **OPEN** and are explicitly not claimed by either prototype. |

## 2. Claim-by-claim attack results (builder prototype 1: guard / feedback / bandpass)

All re-derived independently with oracle-owned code (own Gauss-Jordan inverse,
own complex arithmetic, own Sylvester tests, zero shared code):

- **Guard enumeration:** 496 invertible integer frames in `{-2..2}^4`; counts
  **80 / 248 / 456** (one-pass / two-pass-norm / spectral) reproduced exactly.
- **Two-pass determinant identity** `det(I - M^T M) = (1-r^4)(1-t^4) - (r-t)^2((A-1)r^2 + 2grt + (B-1)t^2)`
  verified on an independent 6-frame x 4-damping grid (24 exact identities).
- **Cat-map witness:** `R e1 = (5/4, -1)`, column norm `41/16 > 1`,
  `det(H - DHD) = -471/256 < 0`, congruence `I - R^T R = U^T(H-DHD)U`,
  `det(R^T R) = 9/256`, char poly at 1 negative, quarter-turn `rho > 1`, all
  confirmed; uniform certificate correctly REJECTS (`g=1, A=8, B=5`).
- **Cures:** isotropic (`R == D_iso`, defect `(7/16)H`) and metric-aligned
  anisotropic (`[D_align, U2 U2^T] = 0`, `R == D_align`) both confirmed ACCEPT.
- **Dwell diagnostic (headline claim):** unsafe window **`[4..17]`** re-computed
  with full-matrix Sylvester tests (not the builder's closed form) for
  `k = 1..30` at `v = 99/100, s = 4/3, D = diag(v^9, v)`, **confirmed exactly**;
  forward-order null clean for all `k = 1..30`; single-pass `phi(k)` strictly
  decreasing on all four `(r,t)` pairs.
- **Feedback:** Jury stability (`P(1) = g - L > 0`, `det = 13/16 < 1`), Lyapunov
  `M^T P0 M = (13/16) P0`, DC `-4/5` vs open `4/3`, unit-step `y_3 =
  13/16, 21/16, 29/16` (independent simulator), telescoping identity with exact
  cancellation condition `g c = 1 - a` (per-step defect `= (gc + a - 1) d`
  verified; matched null at `c = 0` fails as claimed).
- **Waterbed means (deep claim):** builder's exact Lyapunov means
  `2651/795` (c=0) and `376/159` (c=-1/2) attacked via an independent Laurent
  series: coefficients `c_1 = -gc`, `c_2 = -g(1+ac)`, recurrence
  `c_k = p1 c_{k-1} - p0 c_{k-2}`; 120-term exact partial sums lie below the
  claimed means with tail `< 10^-8`, the claimed values are the true infinite
  Parseval sums, not underestimates. Floor `45/41` confirmed.
- **Bandpass:** full-norm unsafe window **`[1..4]`** re-computed full-matrix for
  `k = 1..40`, confirmed; tail bound sharp (`18*(9/16)^6 < 1 < 18*(9/16)^5`);
  symplectic cotangent lift `diag(R_k, R_k^{-T})` preserves `J_4` exactly for
  `k = 0..8` (oracle-owned 4x4 code); C-4 bilinear wall null (`|lam|=2` forces
  `M = 0` via `lam^4` Frobenius scaling) confirmed.

## 3. Claim-by-claim attack results (builder prototype 2: DtN / XOR / gates)

- **DtN derived from graph Laplacian (not posited):** the builder's parametrized
  contact family was re-encoded from its spec and re-derived with oracle-owned
  Laplacian/Schur code: `det(T(t)) = t(62-29t)/1584` confirmed at
  `t in {0, 1/4, 1/2, 3/4, 1}`; `T(1) = (1/12)[[2,1],[1,2]]`, `det = 1/48`,
  `T^{-1} = [[8,-4],[-4,8]]`; Schur complement `S = [[6,-3/4],[-3/4,27/4]]`,
  `det(S) = 639/16`; symmetric endpoint `T(0) = [[8/33,8/33],[5/22,5/22]]`
  rank 1, target `(1,0)` unreachable (common-mode span only).
- **Conditioning kill gate:** `kappa_F(T)^2 = (5/72)*160 = 100/9 < 10^4` and the
  exact spectral `kappa_2(T) = 3 < 10^2` (rational eigenvalues `1/4, 1/12`
  certified via char poly), gate **PASS** exactly.
- **XOR:** beat identity `2cos cos = cos + cos` verified pointwise-exact at
  rational angles; `Delta = -2` on both carrier families (4-point and 6-point);
  additive wall `Delta = 0` on all 625 exhaustive tables plus the general
  separable-score identity; fast (sum-frequency) term averages to 0.
- **B-1 finite-state gate:** builder's FSM re-implemented from spec , 
  reachable states **12**, hidden window **2**, coupled (`B=C`) reachable **14**
  with empty window; invariants (pub needs `e >= C`, form needs `e >= B`, ret
  needs `v = 0`, visible implies staged) hold over every firing; poison trace
  contrast confirmed (decoupled `(0,0,0)` never visible vs coupled `(2,1,1)`
  stuck visible, ret disabled).
- **B-3 circuits:** clean net is a permutation + involution with scratch
  restored on all inputs (0 corruptions, exhaustive); dirty catalytic witness
  `(0,0,1,0) -> (0,0,1,1)` exact with 8/16 borrowed-word corruptions while the
  target bit stays correct (corruption isolated in the borrowed word) , 
  matched null behaves exactly as claimed.

## 4. Class C still-dead controls (re-verified exactly)

C-1 rate-distortion miss ratio `83646064/390625` (> 214x); C-3 centralizer wall
`\|[Q,D]\|_F^2 = 32/25 > 0`; C-4 sign-group count `4 < 8` and bilinear
invariance wall; C-5 bit count `1232 > 1024`; C-6 Legendre `(21/181) = -1`
(`21^90 == 180 mod 181`). All remain 100% closed; no prototype claims otherwise.

## 5. Findings register

- **F-1 (note, non-blocking):** the feedback/bandpass prototype *script* does
  not itself print a NO_FORCED_LINK register (its companion design doc carries
  it); the DtN prototype script prints it in stdout. Substance of scope discipline is
  satisfied at the artifact-set level; recorded for consistency.
- **F-2 (note, non-blocking):** the DtN stdout says the linear wall is
  "proven" via 625 exhaustive additive tables; the general fact (separable
  scores have `Delta = 0` identically) is one line of algebra and is verified
  generally by this oracle, wording nit only, claim itself correct.
- **F-3 (scope):** Stage-1 empirical kill gates from the archaeology findings
  (e.g. repeated-kick reduction on frozen crops, retrieval accuracy at length,
  hardware energy vs routed dynamic energy, OOD false-positive rates) are
  **not verifiable by any exact oracle** and remain open experimental gates.
  Neither prototype claims them; any future claim of them without measurement
  is a kill on sight (no causal attribution to unmeasured learned weights).
- **Zero kills.** No claim in either prototype failed independent exact
  re-derivation.

## 6. Parity and hygiene (all three scripts)

3-mode runs (`-I -B`, `-I -O -B`, `-I -B -W error`), `PYCACHE=0`,
`PYTHONDONTWRITEBYTECODE=1`: byte-identical stdout per script, **0 B stderr**,
exit 0, no `__pycache__` created.

| Script | stdout SHA-256 (identical across 3 modes) |
|---|---|
| `reopen_feedback_and_bandpass_proto.py` | `0c51f71abd400b6f38f47105870dcf397cf489e64f61d05ea8adf29da832177e` |
| `reopen_passive_dtn_and_gates_proto.py` | `85acb56dcdd4c01f540bb9d91753dd6271d58ff57fe5c9ff0fd2a006738ff782` |
| `verify_reopen_prototypes_independent.py` | `666764fdb18dcf380201d41e400b93959d69e6744c7d777dc5a7e87dd7bba021` |

Oracle self-discipline: 16,355 exact checks, 0 float literals (tokenized scan),
0 bare asserts (failures raise `ExactOracleError`), pure stdlib
`int`/`Fraction`, deterministic output, runs both prototypes as isolated
subprocesses (rc 0, 0 B stderr, deterministic stdout, needle cross-checks).
