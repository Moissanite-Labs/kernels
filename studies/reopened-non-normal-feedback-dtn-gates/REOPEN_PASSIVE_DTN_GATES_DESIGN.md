# Reopened Passive-Chip Mechanisms: Asymmetric DtN, Beat-Mixing XOR, and Decoupled Gates

Design companion to `reopen_passive_dtn_and_gates_proto.py` (exact `int`/`Fraction`
stdlib prototype, 869 exact checks, zero floats, zero bare asserts). Audit classes
addressed: **A-4a**, **A-4b**, **B-1**, **B-3**, with matched negative nulls against
the still-dead Class C walls (notably the linear-additive reciprocity wall underlying
C-3/C-4-style linear obstructions and the C-5 thermal/energy accounting discipline).

All claims below are exact rational/integer statements verified by the prototype.
Nothing here is a hardware, PDE, or gravity claim; see the `NO_FORCED_LINK` section.

---

## 1. A-4a: Asymmetric Exterior Dirichlet-to-Neumann (DtN) Contact Coupling

### Model

Finite resistor graph, 4 nodes: boundary ports `B1, B2` (indices 0, 1) and interior
nodes `I1, I2` (indices 2, 3). Edges carry positive rational conductances; `j = -1`
denotes a conductance to ground. The grounded Laplacian `L` is symmetric positive
semidefinite, and every principal minor that includes a ground path is positive
definite.

Partition `L` into boundary/interior blocks. Interior nodes carry no external current
injection, so `L_IB v_B + L_II v_I = 0`, giving the **boundary-to-interior transfer**

```
T = -L_II^{-1} L_IB        (v_I = T v_B)
```

and the boundary **DtN Schur complement** (boundary currents induced by boundary
voltages)

```
S = L_BB - L_BI L_II^{-1} L_IB        (i_B = S v_B).
```

### Symmetric deadlock (matched NULL)

Contact matrix `C = [[6,6],[8,8]]` (rows `I1,I2`; cols `B1,B2`) with interior edge
`I1-I2 = 12` and grounds `g1 = 12, g2 = 20` (interior totals `A = 36`, `D = 48`).
The columns of `C` are equal, the placement is invariant under the `B1 <-> B2` swap , 
and the prototype verifies exactly:

- `T_sym = [[8/33, 8/33], [5/22, 5/22]]`, `det(T_sym) = 0`, `rank(T_sym) = 1`.
- Equal columns mean `T_sym v_B` depends only on the **common mode** `v_B1 + v_B2`;
  the differential mode is blocked. Independent steering of `I1` alone is impossible:
  the target drop `(1,0)` is not in `col(T_sym)` (exact rank check on the augmented
  matrix: `rank([T_sym | (1,0)]) = 2 > 1`).

This is the shattered premise made precise: **symmetric passive contacts deadlock** , 
reciprocity plus swap symmetry confines the boundary-to-interior transfer to rank 1.

### Asymmetric full-rank placement

Contact matrix `C = [[5,1],[2,7]]`, same interior edge `12`, grounds `g1 = 18`,
`g2 = 27` (same interior totals `A = 36`, `D = 48`, so `det(L_II) = 1584` throughout).
The placement is genuinely asymmetric (`B1` favors `I1` 5-vs-2, `B2` favors `I2`
7-vs-1, grounds differ). Exact results:

- `T = (1/12) [[2,1],[1,2]]`, **`det(T) = 1/48`** (full rank),
- `T^{-1} = [[8,-4],[-4,8]]`, verified `T T^{-1} = I`,
- DtN map `S = [[6, -3/4], [-3/4, 27/4]]`, symmetric (reciprocity of `L` preserved),
  `det(S) = 639/16 > 0` (positive definite).

### Parametrized family

`C(t) = [[6-t, 6-5t], [8-6t, 8-t]]`, `g1(t) = 12+6t`, `g2(t) = 20+7t`, interior edge
`12`, for rational `t in [0,1]`. All conductances stay positive on the whole interval
(the deadlock at `t = 0` comes from **symmetry**, not from zero conductances).
The prototype verifies at `t in {0, 1/4, 1/2, 3/4, 1}`:

```
det(T(t)) = t(62 - 29t) / 1584
```

- `det(T(0)) = 0` (deadlock endpoint), `det(T(1)) = 33/1584 = 1/48`,
- `det(T(t)) > 0` for all tested `t in (0,1]`, full rank throughout the open interval.

### Boundary-input budget: no free lunch

Full rank is **not** free. Steering the interior to the unit drop `v_I* = (1,0)`
requires boundary voltages `v_B = T^{-1} v_I* = (8, -4)`, inducing boundary currents
`i_B = S v_B = (51, -33)` and injected power

```
P = v_B . i_B = 540,
```

verified two independent exact ways: the Schur quadratic form `v_B^T S v_B` and the
edge-by-edge dissipation `sum_edges c (dv)^2` over the full voltage vector
`(8, -4, 1, 0)`, both equal **540** exactly (Tellegen identity for this network).

As the placement approaches symmetry the cost diverges exactly: along the family,
`||T(t)^{-1}||_F^2` takes values `160` (t=1) `< 210816/361` (t=1/2) `< 12318208/5329`
(t=1/4), and the steering cost `||T(t)^{-1} e1||^2` takes `80 < 505152/1805 <
5822720/5329`, strictly rising as `t -> 0+`, undefined at `t = 0` (singular).
**Accounting statement:** every unit of independent interior steering is paid for by
boundary voltage/current/power computed exactly above; rank is bought with boundary
budget, never created from nothing.

### Condition-number kill gate

`kappa_2(T) <= kappa_F(T)` and `kappa_F(T)^2 = ||T||_F^2 ||T^{-1}||_F^2 =
(5/72) * 160 = 100/9 < 10^4`, so `kappa_2(T) < 100` exactly, the audit kill gate
`kappa(T) < 10^2` holds with margin at the exact-rational level (Frobenius bound;
no floats, no eigenvalue approximations).

---

## 2. A-4b: Harmonic Quadratic Beat-Mixing XOR Gate

### Linear-additive reciprocity wall (matched NULL)

Any readout **additive in the two key bits**, `S(a,b) = A(a) + B(b)` with *arbitrary*
rational tables `A, B : {0,1} -> Q`, has interaction difference

```
Delta = S(0,0) + S(1,1) - S(0,1) - S(1,0) = 0.
```

The prototype verifies this **exhaustively over all 625 tables** with entries in
`{0, 1, -1, 1/2, -3/7}` (plus the symbolic identity in every case). This is the precise
form of the passive-linear wall: a linear medium superposes responses, so any
separable/additive readout of two independently phase-coded carriers has `Delta = 0`
and cannot realize XOR (`Delta = -2`).

### Quadratic beat mixing (wall broken exactly)

Fast carrier sampled at `theta_k = k*pi/2`, `k = 0..3`, with exact rational cosines
`c_k = cos(k*pi/2) = (1, 0, -1, 0)`. Phase coding by bits: `t1 = (k+2a)pi/2`,
`t2 = (k+2b)pi/2`. The prototype verifies **pointwise (16 cases)** the exact
trigonometric identity

```
2 cos(t1) cos(t2) = cos(t1 - t2) + cos(t1 + t2)
```

with all terms exact rationals. Averaging over the period:

- the **fast (sum-frequency) term** `cos((k+a+b)pi) = (-1)^(k+a+b)` averages to
  exactly `0` over `k = 0..3` (verified for all `a,b`);
- the **slow (difference-frequency/DC) beat** survives:
  `B(a,b) = (1/4) sum_k 2 u_a(k) v_b(k) = (-1)^(a+b)` with phase-coded carriers
  `u_a(k) = (-1)^a c_k`, `v_b(k) = (-1)^b c_k`;
- DC readout `S(a,b) = (1 - B(a,b))/2 = a XOR b` exactly for all four `(a,b)`, giving
  **`Delta = -2`**, the nonlinear interaction the additive wall forbids.

Second carrier family member: 6-point carrier `cos(k*pi/3) = (1, 1/2, -1/2, -1,
-1/2, 1/2)` (exact values), period energy `sum 2c^2 = 6`, beat average again exactly
`(-1)^(a+b)`, XOR exact, `Delta = -2`. The mechanism is therefore not an artifact of
one carrier shape.

`Delta = -2 != 0` also proves the beat score is **not** representable as any additive
table, the wall is broken by an explicitly nonlinear (bilinear) element, not by a
linear trick.

---

## 3. B-1: Decoupled Formation-Staging-Retraction Gate

Exact finite-state model. State `(e, s, v)`: `e` = internal evidence counter
(`0..Emax`), `s` = staged (internally formed) flag, `v` = externally visible flag.
Thresholds: **formation at `e >= B` (internal only)**, **visibility at `e >= C`
(external only), with `B < C`** (prototype uses `B = 2, C = 4, Emax = 5`).
Transitions: `obs` (evidence +1, capped), `form` (guard `e >= B, s = 0, v = 0`;
internal only), `pub` (guard `s = 1, v = 0, e >= C`), `ret` (guard `s = 1, v = 0`;
resets `(s,e) -> (0,0)`, delayed retraction of **hidden** updates only).

Exhaustive fixpoint enumeration of all reachable states (12 states) and every
transition firing verifies:

- **I1/I2:** `pub` never fires with `e < C`; `form` never fires with `e < B`.
- **I3 (decoupling witness):** `form` fires inside the hidden window `B <= e < C`
  with `v = 0` before and after, internal formation strictly precedes any external
  visibility.
- **I4/I5 (staging window):** reachable states with `s = 1, v = 0, B <= e < C` exist
  (2 states); throughout the window `pub` is **disabled** and `ret` is **enabled** , 
  a guaranteed retraction window of width `C - B` evidence units.
- **I6:** `ret` never fires from a visible state, **0 false retractions** of valid
  (visible) updates, structurally enforced by the guard.
- **I7:** `v = 1` implies `s = 1`.

**Matched NULL (coupled gate `B' = C' = 2`):** the window `[B', C')` is empty (0
states), and reachable staged-hidden states exist where `pub` is *already enabled* , 
formation and publication eligibility coincide, so no guaranteed hiding window exists.

**Exact poison-trace contrast:**

- Decoupled: `obs, obs, form, ret` -> formed hidden at `(2,1,0)`, retracted to
  `(0,0,0)`; **never externally visible at any step**.
- Coupled: `obs, obs, form, pub` -> `(2,1,1)` visible immediately after formation,
  and `ret` is then **disabled** (guard `v = 0` fails), the poison is stuck visible.

This is the reopened memory-gate architecture: formation threshold `B` decoupled from
visibility/leakage threshold `C` (`B < C`) yields a reversible staging area with
delayed retraction of unseen updates.

---

## 4. B-3: Clean-Scratch Reversible Permutation vs Dirty-Word Corruption

**Clean-scratch XOR circuit (3 bits `(x, b, c)`).** For each of the 4 functions
`f: {0,1} -> {0,1}`, the circuit `U_f ; CNOT(c->b) ; U_f` with `U_f: c -> c ^ f(x)`
nets to `(x, b, c) -> (x, b ^ c ^ f(x), c)`. Verified exhaustively over all 8 states
and all 4 functions:

- each step and the net map are **bijections** (permutation circuits);
- the net map is an **involution** (applying twice = identity);
- the scratch bit `c` is **restored on all 8 inputs** (0 corruptions);
- on the clean subspace: `(x, b, 0) -> (x, b ^ f(x), 0)` **exactly**, and this spec
  map is itself a bijection on the 4 clean states.

**Same-width 4-bit comparison `(x, b, w1, w0)`** with borrowed word `w = (w1, w0)`:

- **Clean-4** (scratch `w0` used *with* restoration, `f(x) = x`): net
  `(x, b, w1, w0) -> (x, b ^ w0 ^ x, w1, w0)`, a permutation of all 16 states, the
  borrowed word preserved on **all 16 inputs (0 corruptions)**, and exact XOR
  `b ^ x` whenever `w0 = 0`.
- **Dirty-4** (catalytic, no restoration): `CNOT(x->b)` then `CNOT(w1->w0)`, net
  `(x, b, w1, w0) -> (x, b ^ x, w1, w0 ^ w1)`. Globally still a permutation
  (reversible), target bit `b ^ x` correct on all 16 states, but the borrowed word
  is **corrupted on 8 of 16 states**, including the exact required witness
  **`(0,0,1,0) -> (0,0,1,1)`**.

**Matched null:** clean corruptions `0` < dirty corruptions `8`. The precise B-3
statement: clean-scratch XOR is a reversible permutation that returns the scratch
exactly; dirty-word catalytic use, even when globally reversible and even when the
target computation stays correct, does not return the lender's word. (Restoration of
dirty words under modular commutator-shift conditions is a separate extension and is
*not* claimed here.)

---

## 5. NO_FORCED_LINK and Honest Scope

- The beat-mixing XOR requires a **nonlinear (bilinear) element** (quadratic mixer).
  Passive **linear** reciprocal media are proven above to have `Delta = 0` for every
  additive readout (625/625 exhaustive tables). **No claim is made or implied that
  linear passive hardware realizes XOR**, and no PDE/GR/hardware performance claim is
  derived from these finite exact models.
- The DtN results are exact finite-graph statements; continuity/PDE analogues and any
  energy-per-token hardware comparison (thermal `kT/C` floors, mixer energy vs routed
  dynamic energy) remain **unverified stage-1 kill gates**, explicitly out of scope
  here.
- Class C walls (rate-distortion, centralizer, group/rep, counting/thermal,
  arithmetic, invariant-theoretic obstructions) are untouched by everything above.

## 6. Reproduction / Parity

```
PYTHONDONTWRITEBYTECODE=1 python3 -I -B       reopen_passive_dtn_and_gates_proto.py
PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B    reopen_passive_dtn_and_gates_proto.py
PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error reopen_passive_dtn_and_gates_proto.py
```

All three modes: exit 0, **0-byte stderr**, byte-identical stdout
(SHA-256 `85acb56dcdd4c01f540bb9d91753dd6271d58ff57fe5c9ff0fd2a006738ff782`),
no `__pycache__` created, zero bare `assert`s, zero float literals, 869 exact checks.
Prototype SHA-256: `de6f5fc6ce4862286aadfe07baf1bbdf12a8f1969cf36987ae06445a184bf51f`.
