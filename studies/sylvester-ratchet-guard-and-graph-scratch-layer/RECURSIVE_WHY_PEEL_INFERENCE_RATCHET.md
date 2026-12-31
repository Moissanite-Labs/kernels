# Recursive Why-Peel: Inference Graph Ratchet

## Scope and adversarial verdict

This sieve separates exact finite algebra from deployment claims. T1 uses exact substitution; T2 changes basis, metric, or measured quantity; T3 tries an inverse, dual, quotient, or matched null; T4 states the hypotheses needed for a proof. The independent oracle shares no project code and uses only `int`/`Fraction` arithmetic.

The full ratchet gate survived the norm, block-coupling, dwell, and feedback attacks below. The graph attack exposed a real residue/overflow rest-point bug in the initial build; subsequent full-word restoration and read/shell fuzz passed. The attack also broke broader wordings that equate spectral radius with norm safety, monotone single-pass gain with safety, reversibility with clean scratch, shell identity with full-address identity, or self-comparison with conservation evidence. Those wordings are false bedrock and are excluded.

## T1: Exact substitution

1. **Spectral-only guard.** For `M=[[1/2,2],[0,1/2]]`, both eigenvalues are `1/2`, but `M(0,1)=(2,1/2)` and the squared gain is `17/4`. The Sylvester complement rejects the block. A determinant-only rule also fails: `M=2I` has positive complement determinant `9` while the complement is negative definite.
2. **Proper-block guard.** For
   `M=[[1/2,9/20,9/20],[0,1/2,9/20],[0,0,1/2]]`,
   the spectral radius is `1/2` and every proper principal `2 x 2` complement block is positive definite. Nevertheless the full determinant is `-13419/160000`; on `(1,1,1)` the squared gain is `83/80`. Only the full `3 x 3` determinant catches this attack. Direct replay rejected it, and 19,683 exhaustive `3 x 3` differential cases agreed with an independent leading-minor oracle.
3. **Dwell chain.** At `v=99/100`, `s=4/3`, `r=v^9`, and `t=v`, the two-pass chain is safe for `k=1..3`, expansive for `k=4..17`, and safe for every `k>=18`. Full-matrix determinants agree with the independent closed form. The forward-rate matched null is safe throughout the tested finite range and has a separate exact tail bound.
4. **False single-pass inference.** With the same parameters, the single-pass map at `k=1` expands on `(1,-1)` even though its scalar `phi(k)` strictly decreases over the tested range. Monotone `phi` is therefore not a norm-safety certificate. The shipped two-pass proof does not rely on that inference.
5. **Feedback.** The scalar plant satisfies `B=129/512`, `C=2`, and the bounded-state energy invariant `E<=5/4`. Sign-aligned inputs through 512 steps do not breach it. The one-shot minimum occurs at `L=512`, where `lambda^512>3/5`; the persistent reference remains exactly at `x=1`. The matched unguarded one-shot null first breaches `C` at step `2`.
6. **Graph primitives.** Exhaustive permutations through seven slots round-trip exactly. A duplicate address, a live/scratch swap, and a same-shell collision at positive distances `2` and `3` supply concrete aliasing attacks. The initial graph build accepted a residue with overflow bit `1` even when `residue+65521>=65536`, causing `joined word range` to fail; rest-point loading and mid-flight noncanonical pairs must be distinguished. Independent replay then passed 266,734 read-gate net/inverse cases, all 65,536 word patterns, 120 additional full-word overflow restorations, and exact shell retrieval with scrambled nulls. The repaired build rejects all 65,506 noncanonical overflow pairs, accepts 510/510 clean typed handoffs, rejects 3,564 of 3,570 corruptions with only six documented zero-residual no-op flag flips accepted, and reports zero false accepts. The full-modulus hash collision count is checked equal to zero. Final coverage repair materializes the small-domain iterator and reaches 76,519 declared read-gate cases. The chain now emits `T−1` spec-aligned edges and replays with `v < end`, agreeing at every tested boundary. A self-consistent reduced-modulus collision is explicitly accepted even by full acceptance, so collision safety is correctly restricted to the proven full-modulus injectivity boundary rather than payload consistency.

## T2: Change basis, metric, or measured quantity

- Eigenvalue magnitude measures asymptotic modal growth, not the Euclidean one-step norm. Non-normal coupling invalidates the substitution of one for the other.
- In a transport basis, diagonal damping acts on an ellipsoid rather than a Euclidean ball. The uniform-basis scalars `A=a^2(c^2+d^2)/Delta^2`, `B=d^2(a^2+b^2)/Delta^2`, and `g=bc/Delta` must be evaluated for the stated two-pass map and damping square. Grid replay is a regression test, not the universal proof.
- The feedback cap is in the declared state-energy metric. Bounded energy does not imply target preservation: the matched scrambled input stays bounded while its target error grows. Channel amplitude `B` and energy `C` are separate monitored quantities.
- A shell number is only a scale bucket. Exact retrieval requires the full graph index within that bucket. Likewise, a finite horizon replay does not measure arbitrary-context behavior.
- Arbitrary permutation specification is not constant-size: the exact bit lengths of `8!`, `16!`, and `32!` are `16`, `45`, and `118`. An `O(1)` extra-space check for a fixed supplied witness must not be misreported as an `O(1)`-bit description of an arbitrary permutation. Likewise, an event containing an unbounded integer needs more than a fixed 128 bits, and a `16K+16` audit is horizon-independent only when `K` is fixed; the reference chain itself uses `K=3,8,18,63` as `T` grows.

## T3: Inverse, dual, quotient, and matched nulls

- Reversing the damping order supplies a matched dwell null; removing feedback or changing its sign supplies matched energy nulls. Rotating a greedy input sequence preserves its multiset while changing the output trajectory.
- An inverse permutation proves reversibility only for the full state on which it acts. A live/scratch swap still round-trips while moving live data into scratch, so a slot-type invariant is an independent requirement.
- A quotient that keeps only a shell address merges distinct facts. Full-address lookup distinguishes them; scrambling addresses is detected by exact payload mismatch.
- `H(addr)==H(addr)` and `downstream(h)==downstream(h)` are substitutions, not conservation or gated-versus-ungated tests. The final closed-branch equality is likewise definitional; the seal relies on poison non-evaluation and the open-branch bounds, not that equality alone. Independent evidence compares distinct pre/post records, tests scrambled-address rejection, checks hash injectivity over 20,748 declared-horizon addresses, and bounds the exact downstream residual `A(h-Q(h))`.
- A clean-scratched readout on one slice does not prove restoration of every live word or every dirty-scratch initial condition. The proof must quantify over the full register state and the allowed initial scratch slice.

## T4: Hypotheses that carry the proof

1. **Norm gate:** for real rational `M`, strict contraction is exactly positive definiteness of the full `I-M^T M`. For block compositions, all leading minors of the full complement are required; diagonal-block or proper-principal checks alone are insufficient.
2. **Uniform basis:** the certificate applies only to the declared real `2 x 2` transport, the stated two-pass order, and the declared damping interval. Strict deployment needs a positive margin because the uniform certificate is non-strict at boundaries.
3. **Dwell tail:** with `x=v^(4k)`, the reverse-chain determinant is `(1-x)H(x)/9`, where `H(x)=9-16x-16x^2+16x^3+16x^4-9x^9`. On `0<=x<=1/2`, `H'(x)<=-12`; since `v^72<1/2` and `H(v^72)>0`, the exact tail follows for all `k>=18`. This argument is parameter-specific.
4. **Feedback:** the cap follows from the exact closed recurrence and input bounds `|s|<=1`, `|z|<=1/2`, not from the finite traces alone. Retention claims are limited to the stated persistent and one-shot experiments at `L=64..512`.
5. **Graph layer:** exact recovery requires a bijection on the full register, unique in-range addresses, disjoint live/scratch types or an explicit typed permutation, clean-scratch restoration on every allowed initial state, and full-index lookup. `words()` is valid only at canonical rest points; mid-flight residue/overflow pairs need a separate typed invariant. The 160-bit undo witness is valid only inside the declared 32-bit event universe. The `16K+16` restore ledger is a fixed-geometry snapshot bound, not a bound on `K`, the shell table, or the larger mid-flight trace. A guard-consuming handoff needs an actual acceptance function. None of these follows from reversibility or self-comparison alone.

## False-bedrock disposition

| Apparent bedrock | Verdict | Required replacement |
| --- | --- | --- |
| `rho(M)<1` implies one-step safety | Broken | Full Sylvester/norm certificate |
| Safe diagonal blocks imply a safe composition | Broken | Full-composition positive-definiteness test |
| Decreasing single-pass `phi` implies safety | Broken | Direct norm certificate for each map |
| Bounded feedback energy preserves the target | Broken | Separate exact retention invariant and scrambled null |
| Reversibility implies clean isolated scratch | Broken | Full-state bijection plus slot-type and cleanup invariants |
| Shell identity implies exact addressing | Broken | Full graph index within each shell |
| Arbitrary permutation witness has `O(1)` bits | Broken | Fixed-witness cost stated separately from description size |
| Self-comparison proves hash conservation or a closed gate | Broken | Distinct pre/post records and an actual typed acceptance test |
| Unbounded event fields fit a fixed 160-bit undo record | Broken | Explicit field widths or a size-dependent bound |
| `16K+16` is horizon-independent while `K` grows | Broken | Constant only at fixed scratch geometry |

## NO_FORCED_LINK boundary

Every result here is exact rational algebra or an explicitly bounded finite replay. No GPU wall-clock, memory traffic, throughput, perplexity, accuracy, or trained-weight result was measured. No such result is implied. Continuous norm certification also does not certify a discrete addressing rule; their interface requires the separate exact handoff contract.
