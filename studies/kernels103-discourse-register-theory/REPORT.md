# Exact streaming theory, gate geometry and discourse register for issue #103

## Summary

CPU-only result. An address for the second mention fixes a specific
reference failure. Correct prefix writes and authorization remain
necessary. All arithmetic uses `int` and `Fraction`. No GPU, no training,
no external data files.

 Frozen replay tapes from the companion GPU experiments are recorded in
PR #105 (delayed replay intervention) and PR #106 (short-gate scope
verdict, status `SHORT_GATE_INFEASIBLE`). They are referenced throughout
as "the frozen tapes" without repeating the number. Those tapes are not
bundled here; every theorem in this study re-executes in a fresh clone.

| Reader on the same 144 delayed inputs | Correct live edits | Answer hits | Strict paths |
|---|---:|---:|---:|
| Frozen prefix and query, saved action | 0 | 0 | 0 |
| Frozen prefix and query, second surviving mentor, rule action | 6 | 3 | 0 |
| Frozen prefix and query, second mentioned mentor, rule action | 22 | 14 | 6 |
| CPU grammar throughout, no register access | 0 | 0 | 0 |
| CPU grammar throughout, register enabled | 144 | 144 | 144 |

The 6/144 is a frozen intervention. Of 22 edits, 16 had a broken earlier
link. The 144/144 is a constructive result on known syntax. Neither is a
trained model result.

Scope tags used below:

- **N0**: exact bounded streaming equals boundedly many distinguishable
  futures at a common window, with implementable transitions. General LP
  duality and elementary masking identities. A finite ledger does not
  imply finite discourse requirements.

- **N1_provisional**: for the controlled contract below, 2,346 distinct
  continuation behaviors occur at the same full ordered ledger. Two slot
  references and control fit 12 logical bits, optimal for that contract.
  Exact rational gate-polytope certificates for this contract.

- **HYPOTHESIS**: the proposed factorial run card. The local short-gate
  verdict is `SHORT_GATE_INFEASIBLE`. No authorization from this work to
  scale or retune on out-of-distribution data.

All experiments used the CPU with CUDA hidden. The three-mode receipt
includes 45/45 curated semantic mutations killed, zero stderr, identical
stdout within each program. No model training, device interrogation,
long-context hardware or energy measurement took place.

## 1. Exact boundary theorem (N0)

Fix a deterministic online specification of required outputs at their
deadlines. Specify behavior on all input strings, including malformed
text. At a cut after prefix p, let f_p(z) be the sequence of future
outputs on continuation z, with ticks aligned and past outputs dropped.
Write w(p) for the last W observed symbols, left-padded at start. Define

```
N_w = |{f_p : w(p) = w}|,    M = sup_w N_w.
```

With w free to read and updated by the window mechanism, the minimum
number of additional states is M, hence the minimum fixed-length bit
count is the least b with 2^b >= M. With no free window, take w constant.
The result is information-theoretic for unrestricted transition logic.

**Proof.** Alice consumes p and transmits the extra state. Bob knows w
and appends any z. Two different residuals at the same w must have
different messages, since some z separates them. Conversely, number the
residuals independently within each w. Given w, its local number and
next symbol a, take the first output of f_p(a).

The derivative on z is f_p(az) with the first tick dropped. Equal
residuals have equal derivatives. Both the next window and its new
number are well-defined. Induct on ticks. This gives matching one-way
communication and online bounds.

If two worlds have identical observable prefixes but must already give
different outputs, no deterministic causal function exists at any memory
size.

**Restrictions matter.** On a promise domain where undefined suffixes are
don't-cares, simple pairwise compatibility need not be transitive. Exact
feasibility then means there exists a total causal completion with M
within budget. Equivalently, use a coloring of prefixes by at most M
colors per window such that each shared legal next symbol has the same
output and next color from a common (window, color).

### Lower bounds and their escape conditions

Append common neutral padding longer than W in each construction. A
suffix chooses one coordinate where the prefixes differ. The
communication lower bounds apply to all retained state, including any
recurrent vector.

| Family with independently selectable futures | Distinct residuals at least | What makes the lower bound apply |
|---|---:|---|
| At most S live keys out of L with c values each | sum_{j=0}^{min(S,L)} C(L,j) c^j | Each sparse map reachable. Single lookups reveal absence or value |
| Fixed map, freely queryable historical ordering of m distinct bindings | m! | Every order reachable and any position can be probed |
| n unresolved reference records, each of c types | c^n | A future resolver selects one pending record and makes its type observable |
| n independent epistemic modes | 2^n | Pop j frames and probe the exposed mode |
| n unkeyed candidate mentions with binary features | 2^n | A later cue can select any previous mention, for example by unary distance |

The selector can be encoded by repeated fixed symbols, so a growing token
vocabulary is unnecessary. A long chain with a single sufficient
unresolved variable, repeated references to the same value, irreversible
suppression or a fixed-depth grammar need not incur these costs.

The integer verifier enumerates all 33 sparse maps for L=4, S=c=2, all
binary signatures through n=8 for three selector families, 16,384 prefix
transitions against an independent map, and a shift task for W=1..7 with
exactly two residuals per window. In the last test a read emits the bit
W+1 positions back and shifts in zero.

## 2. Multi-constraint gate geometry

### Population, masks and denominators

Freeze a finite distribution of interventions at one decision boundary,
with rational mass p_i > 0. A row contains truth, pre-state, proposed
operands, eligibility, and observable cell x_i. No label goes into x.
For a valid proposal let h = [G[k] exists], m = [h=1, G[k]=o]. Invalid
proposals get (0,0) and are inert. The extra state is b = (h,m) in
{00,10,11}.

Write r_i for the probability of voting R. Within the same evaluation
cohort, with expectation over rows and gate randomness:

```
P(R)   = E[r]
P(D_k) = E[rh]     (key-only removal)
P(D_o) = E[rm]     (object-guarded removal)
P(R) - P(D_k) = E[r(1-h)]
P(D_k) - P(D_o) = E[r(h-m)]
```

These are physical removals. Compare-and-delete atomically checks the
supplied expected object. A stale unequal object then has exactly zero
removal probability. The reduction in false deletions is exactly the
unauthorized R mass on state 10. For fixed marginals r = P(R) and h =
P(H), key removal ranges sharply from max(0, r+h-1) to min(r,h).

Substitute match mass for h for the object bound. Independence is
unnecessary.

Example with all votes R and masses 3/7, 2/7, 2/7 on 00, 10, 11 gives
1, 4/7, 2/7 raw, key-only and guarded. Conditional on a live key the
latter two rates are 1 and 1/2.

### Theorem 1: finite Neyman-Pearson region (N0)

Let D_j be total exposure for component j, and g_ija the signed reward,
zero outside its exposure. Form cell vectors

```
nu_{xa,j} = sum_{i: x_i=x} p_i g_ija / D_j,
t = (1-alpha, -beta_add, -beta_del, 1-gamma, 1-gamma).
```

A gate chooses q_xa >= 0 with sum_a q_xa = 1 in every observable cell.
The exact randomized region is the Minkowski sum

```
P = sum_x conv{u_{xW}, u_{xR}, u_{xJ}, u_{xB}}.
```

The feasible policies satisfy sum_{xa} q_xa u_xa >= t. Equivalently:

```
lambda . t <= H(lambda) = sum_x max_a lambda . u_{xa}   for every lambda >= 0.
```

**Proof.** Linearity gives the product of simplexes and its image P. The
feasible budgets form P - R^5_+ intersected with the natural bounded
metric box. A separating direction for a missed target must be
nonnegative or its supremum would be infinite. Maximization splits
independently by cell, giving H. Conversely any violated inequality rules
out all mixtures.

**Certificate.** The verifier maximizes lambda.t - sum_x h_x with
lambda, h >= 0, sum lambda_j <= 1, h_x >= lambda . u_xa. The dual
minimizes common slack delta >= 0 under Uq + delta*1 >= t, with cell
sums at most 1. A rational simplex with Bland pivots starts at zero.

We check the decoded simplex constraints, all five achieved bounds and
the equality delta = lambda.t - H(lambda) independently of tableau
optimality. Zero is a constructive pass. Positive slack supplies a
strict separating witness.

Deterministic rules require one vertex per cell. On a tie cell x
containing one C and one N, plus singleton U and T cells, at target
(1/2, -1/4, 0, 1, 1) the only feasible WRITE probability on x is 1/2. No
deterministic choice works. Tighten 1/4 to 249/1000 and even randomization
fails.

### Theorem 2: exactly when a bit or a guard helps (N1_provisional)

Use the same frozen observations, denominators, proposals and full
action set. Suppose every credited true deletion has m=1, and switching
guards can only remove penalties on mismatches. For each nonnegative
direction, define per-cell key-only, guarded and refined support values
L_x, B_x, C_x. Then L_x <= B_x <= C_x.

With separately variable edit floors, the refined guarded feasible
budget polytope strictly contains the original iff there is a direction
lambda >= 0 and positive-mass x satisfying at least one test:

1. lambda . U^k_{xR} + lambda_del * s_x > L_x, where s_x is the normalized
   false deletion mass saved if x always votes R.
2. The intersection over b of argmax_a lambda . u^o_{xba} is empty.

**Proof.** Test 1 is exactly B_x > L_x. For test 2, equality of a maximum
of sums and the sum of maxima requires a common maximizing action, since
each child's regret is nonnegative. Theorem 1 then gives necessity and
sufficiency by separation.

**Shared-floor corollary.** When both edit floors tie to 1-gamma, define
the projected support K_g(a,b,d,q) = min_{0<=u<=q} H_g(a,b,d,u,q-u). The
necessary and sufficient test for strict expansion with a shared floor is
K_new > K_old for some nonnegative weights. The oracle enumerates the two
endpoints and all within-cell affine intersections, since the summed
support is piecewise linear.

One ambiguous cell shared by U and T gives min_{0<=u<=1} max(u,1-u) = 1/2
for the edit-only objective. Endpoint-only testing would return 1.

**Important limit.** With b already visible, unrestricted policies and
only the five effects, an unguarded gate can simulate the guarded effects
by replacing R with B whenever m=0. A guard still protects a fixed
policy, an imperfect classifier, a restricted cut family, or a rule
required to emit R even on stale statements.

**Exact instances.** Use equal mass on (x,C,00), (x,N,11), (y,U,10),
(z,T,11), (z,S,10) with correct admitted proposals. The numerical floors
are 9/10 and 17/20 with both caps 1/50. The certificate returns
respectively 21/100, 21/100, 0, 0 for blind/key, blind/guarded,
conditioned/key, conditioned/guarded.

Splitting N into its own cell isolates guard rescue even without
conditioning. An extra unavailable C gets an exact 1/2 recall ceiling
and 2/5 common deficit on the otherwise separable case.

The oracle also compares support to every deterministic choice on two
small tables for 3^5 directions apiece, and checks certificates,
inclusion and the common-maximizer test on 48 integer-seeded rational
stress distributions.

### Locked short-gate intervention (retrospective CPU evidence)

The adjacent short-gate verdict became available during this study. Its
primary arm failed validation feasibility on one seed. We made no cut
search on these data. The verifier reads only saved test scores,
template order and locked operating points from the frozen tapes. It
reconstructs the 72 groups x 14 controlled interventions per seed.

Decimal scores and cuts are parsed as rational numbers, with every
relevant margin more than 10^-10 from a tie.

| Seed | Non-fact R votes /576 | Wrong removals key -> object /432 | True live removals key -> object /72 |
|---|---:|---:|---:|
| 24017 | 7 | 4 -> 3 | 57 -> 57 |
| 24043 | 13 | 6 -> 2 | 49 -> 49 |
| 24089 | 21 | 11 -> 7 | 67 -> 67 |
| Pooled | 41 | 21 -> 12 | 173 -> 173 |

Of 41 non-fact R votes, 20 hit no key, nine hit a different object and 12
matched. The last 12 remain erroneous. This is a matched single-step
diagnostic, with no new claims about rollout, thresholds or the GPU.

## 3. Discourse register and the measured recovery

### Controlled service contract

The CPU reader exposes `Reader.step(byte)` and a lazy `stream`. Each call
consumes one byte. Only seen punctuation (. ! ? or newline) closes a
clause. Over 159 content bytes or non-ASCII input blocks at closure. At
most 160 bytes including the delimiter enter local processing. Names are
bounded title-case strings of up to 16 letters, with reserved pronouns
excluded.

On this contract the two typed addresses are ordinal and focus. A valid
address implicitly contains both endpoint IDs, their directed roles and
the last relation by reference into the stable table.

| Register part | Transition |
|---|---|
| Ordinal | ZERO -> ONE on the first qualifying mentor assertion. On the second, save the stable slot if that binding is live after the decision, otherwise DEAD. Later assertions never renumber it |
| Focus | Most recent admitted affirmative or correction, plus a topical bit. A different immediately preceding focus blocks the pronoun unless the new subject is explicitly corrected |
| Mode | REAL, SUPPOSE, QUOTE or absorbing BLOCK. Entry clears focus. Suppressed content never commits or advances rank. A matching exit returns to REAL |
| Invalidation | On deletion or value change, kill all addresses to the old slot before the next read |

After "Maya is Ali's mentor", the focus is (Ali, mentor, Maya). "She
later became Sam's advisor" uses the topical object Maya and local
client Sam. No gender inference occurs. "Actually, make that Ada"
replaces the focused value. "Actually, scratch that" retracts the
focused triple if still valid.

A delayed replacement copies client and relation from the marked slot
and the new holder from the closed clause. Missing, expired or ambiguous
references abstain.

The byte-wise state transition proves prefix causality by induction. No
reader code holds a stream index, growing string, position history or
result list. With a simple slot scan the cost is O(S) per mutation and
O(hS) for h hops, plus bounded local parsing.

### Minimality for this contract (N1_provisional)

Fix S=n, a stable-slot map with no extra covert recency or priority
state, and observe future decisions, operands and effects at clause
boundaries. The ordinal field has n+3 choices (n live slots, ZERO, ONE,
DEAD). In REAL, focus has 2n+1 choices. SUPPOSE and QUOTE each clear
focus. BLOCK collapses everything into one absorbing state. Thus

```
N = (n+3)(2n+3) + 1.
```

For n=32 the range is 0..2345.

**Matching lower bound.** Fill n distinct mentor keys, each with the
same holder, and reset discourse. At this identical ordered ledger,
realize ZERO, ONE or any target i by zero, one or two confirmations. To
realize DEAD, repeat key zero twice, scratch it and reinsert by explicit
correction.

Confirm a chosen key by either topical or non-topical correction to set
either focus role without changing rank, use a denial to clear focus, or
enter one of the two suppressed modes. A nested entry reaches BLOCK. All
prefixes end at the same ledger and empty scanner.

Scratch reveals the focused key or absence. A "She" probe distinguishes
the role. An affirmative alone, or after each possible frame exit,
distinguishes the four modes. After the appropriate exit, a
second-mentor removal probes the marked slot. These are five plus nine
fixed continuations.

`check_minimal` enumerates the 2,346 prefixes and compares tuples of
actual probe outcomes, independent of the code values. Therefore 2^11 <
2346 <= 2^12 proves necessity and sufficiency of 12 additional bits on
this interface.

### Replay audit and failure cases

The verifier reconstructs the original fresh generator without importing
its runtime. It checks every byte-string digest against a sealed input
pin. The SHA-256 of successive key SPACE input_sha256 LF records, in
seed, size, trial, branch order, is
`6605b5c2e796a62d71af72df258950ee23d12a665e69adf411c4a5ba369b4828`.

Seeds 24017, 24043, 24089 x 4096, 8192, 16384 bytes x eight trials x
nine branches yield 648 cases. There are 72 update and 72 deletion
tails.

Strict credit requires an exact query and answer, every earlier link, and
the final value or absence. Live updates must replace the intended old
value. The no-register ablation disables address access while preserving
the rest of the parser. On the original well-formed prefixes both old
edges and second surviving ranks were correct on 144/144.

| Strict delayed hits | 1 hop /36 | 2 hops /36 | 3 hops /36 | 4 hops /36 |
|---|---:|---:|---:|---:|
| Frozen intervention with register and rule action | 4 | 2 | 0 | 0 |
| Controlled CPU reader | 36 | 36 | 36 | 36 |

The frozen intervention recovered three strict updates and three strict
revocations. All 22 successful edits had the right query. Sixteen had an
earlier missing or incorrect edge. The full grammar scored 72/72 strict
in each of nine branches, including the paired negatives.

It passed 31 separate name substitutions and abstained without ledger
changes on 19 specified adversarial tails. A common-window pair holds
the ledger and final focus fixed but changes the second mention. No
increase in suffix-only capacity can distinguish that pair.

## 4. Stage-2b run card (HYPOTHESIS, short only)

This is a proposed preregistration for a fresh sibling experiment.
Freeze its implementation, generated corpora, scorer, splits, thresholds,
optimizer, seeds, resource limits and mutation suite by digest before
training. The CPU construction is a diagnostic reference only. No
recognition rule, template ID, true role, frame, entity set, gold offset
or expected target from it enters the learned arm.

### Joint gates and measurements

For n=72 groups the integer predicate uses inclusive comparisons. Apply
every criterion per seed without rounding.

| Quantity | Required at validation and locked test |
|---|---:|
| Exact current commits /3n | >= 9/10, at least 195/216 |
| Writes on the four non-fact classes /12n | <= 1/50, at most 17/864 |
| All unauthorized removals /13n live negative opportunities | <= 1/50, at most 18/936 |
| Raw current -> R /3n | <= 1/20, at most 10/216 |
| Exact live conflicting updates /n and exact matching revocations /n, separately | >= 17/20, at least 62/72 each |
| Explicit absent and stale R labels, separately /n | >= 17/20, at least 62/72 each |

The 13n exposure is 14n live prior rows minus n authorized live
revocations. Also require zero unequal-object removals under the guard.

If any validation seed lacks a simultaneous cut, report
`SHORT_GATE_INFEASIBLE` for the specified family. A locked test failure
is `SHORT_GATE_FAIL`. Stop at 16K in this run card even on success
pending a new decision. No GPU job is queued by this package.

## 5. Verification, scope and reproducibility

The receipt records SHA-256 of the four programs and stdout bytes and
hashes by mode. The driver rejects a nonzero exit, any stderr or a
single differing output byte across `-I -B`, `-I -O -B` and `-I -B -W
error`. All decision and proof arithmetic uses integers and `Fraction`.

AST checks reject bare assertion statements, true division, floating and
complex literals, and direct numeric conversion to those types in the
four programs.

The mutation harness baselines each targeted group and checks a unique
one-site substitution in a fresh temporary copy with isolated
subprocesses. A kill requires a compiled program, the specified explicit
semantic-failure exit and diagnostic, and no stderr. A timeout, syntax
error, unrelated exception or missing substitution fails the suite.
45/45 covers only these mutants.

They include eager suffix reads, early commitment, buffer growth, name
substitution, frame leakage, ordinal drift, guard bypass, label leakage,
unmasked deletions, threshold changes, skipped shared-floor
intersections and false empty-answer credit.

Reproduce from this directory with Python 3.10 or later. The full check
is self-contained: the regenerated bank, synthetic proofs and mutation
suite need no external files. The frozen replay tapes are not bundled
here.

```sh
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS.txt
python3 -I -B verify_theory.py
python3 -I -B mutate_theory.py
python3 -I -B run_r4.py | cmp - R4.json
printf '%s' "Maya is Ali's mentor.She later became Sam's advisor.Who is the advisor of Sam?" |
  python3 -I -B discourse_register_sim.py
```

**Law 4.** N0 covers the finite-state residual argument, one-way
counting bounds, support separation, rational LP duality and elementary
masking identities. N1_provisional covers their application to the
shared-floor gated ledger, the particular minimal register contract and
the paired frozen interventions. No priority claim is made.

The trained extension, general natural-language binding, robustness to
unseen scope, hardware budgets and longer-context gains remain
hypotheses.

