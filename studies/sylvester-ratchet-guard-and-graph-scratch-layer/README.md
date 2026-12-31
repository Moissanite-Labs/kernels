# Sylvester non-normal ratchet guard and clean-scratch reversible graph layer

Two exact-algebra studies for inference state blocks, using only integer and
rational arithmetic from the Python standard library. The first proves when a
real 2x2 state matrix contracts in Euclidean norm and when it does not. The
second builds a reversible graph read layer on a clean scratch register and
proves every 16-bit word returns bit-identical after each gate. No floats, no
network access, no file writes outside the process.

## Ratchet guard

`state_ratchet_guard.py` certifies strict Euclidean norm contraction through
the three-scalar Sylvester test `I - M^T M > 0` for real rational 2x2 blocks.
Spectral radius alone is not sufficient: the nilpotent block `[[0,2],[0,0]]`
has spectral radius 0 but exact gain 4 on `(0,1)`. The guard runs 22,060 exact
checks covering:

- Full 2x2 and block-triangular gates. Diagonal blocks that pass individually
  can still compose to an expansive map through the coupling term. The full
  complement `I - M^T M` is always formed and tested.
- A dwell chain at `v = 99/100`, `s = 4/3`, `r = v^9`, `t = v`. The two-pass
  composition is safe at `k = 1..3`, expansive at `k = 4..17` with an exact
  rational gain witness above 1, and safe again at `k >= 18` by an exact
  rational tail bound. Eigenvalue clipping is the identity on these blocks and
  cannot repair the expansive interval.
- A matched forward null (swapped damping order) that is safe for every
  `k >= 1` by finite checks through `k = 31` plus an exact tail bound.
- Controlled feedback on an open unstable lane `a = 5/4` closed to
  `lambda = 1023/1024`. The channel bound `B = 129/512` stays below the energy
  cap `C = 2`. One-shot, persistent, and greedy sign-aligned inputs through
  512 steps all respect both bounds. The matched unguarded null breaches the
  cap at step 2.

See [INFERENCE_RATCHET_GUARD_SPEC.md](INFERENCE_RATCHET_GUARD_SPEC.md) for the
full derivation.

## Clean-scratch graph layer

`graph_scratch_operator.py` implements a reversible permutation gate on a
scratch register of `K` slots, each holding one 16-bit word split as
`(residue mod 65521, overflow bit)`. All 65,536 word patterns round-trip
exactly; the overflow bit separates `0` from `65,521` where plain reduction
would alias them. Verified across 76,519 declared read-gate cases:

- Net-map and inverse-gate checks at moduli 7 and 11 over the full declared
  `(x, y, s, j)` domains, plus 64 production-modulus stateful trials.
- Bit-identical scratch restoration including overflow bits, on canonical and
  noncanonical tapes.
- A 160-bit undo witness (128-bit event + 32-bit clock) inside a declared
  32-bit address universe, independent of `|V|` and `|E|` within that universe.
- Zero hash collisions over all 16,383 declared addresses at the full modulus.
  A reduced-modulus demo shows that a self-consistent record carrying a
  colliding hash is accepted even by full acceptance, so collision safety
  rests on full-modulus injectivity, not on payload consistency.
- Spec-aligned `T-1` chain replay with filter `v < end`, agreeing at every
  tested boundary for `T = 64, 512, 4096`.
- A mid-flight swap-gate trace-leak seal: a swap gate that writes answer data
  into a scratch slot round-trips (before/after audit passes) while leaking
  live data mid-flight. Only the trace audit detects it.

See [GRAPH_SCRATCH_LAYER_SPEC.md](GRAPH_SCRATCH_LAYER_SPEC.md) for the full
derivation.

## Independent adversarial oracle

`verify_inference_graph_ratchet_independent.py` shares zero code with the two
prototype scripts. It independently re-derives every claim using only
`int`/`Fraction` arithmetic: 1,153,915 exact checks and 87 matched nulls. It
includes a 3x3 coupling attack where every proper principal 2x2 block is safe
but the full determinant is `-13419/160000`, caught only by the full 3x3 test
across 19,683 exhaustive differential cases.

## False-bedrock sieve

[RECURSIVE_WHY_PEEL_INFERENCE_RATCHET.md](RECURSIVE_WHY_PEEL_INFERENCE_RATCHET.md)
records the T1-T4 adversarial sieve: ten apparent bedrock claims that broke
under attack and the exact replacement each one requires. Spectral radius is
not norm safety. Safe diagonal blocks do not compose safely. Reversibility
does not imply clean scratch. Shell identity is not full-address identity.

## Verification

All three scripts pass three isolated modes (`python3 -I -B`,
`python3 -I -O -B`, `python3 -I -B -W error`) with byte-identical stdout,
0 B stderr, and no bytecode cache. Stdout SHA-256 digests:

| Script | SHA-256 |
|---|---|
| `state_ratchet_guard.py` | `6fc7b8bf96ba8452e57eb4b0513a5a1d544f4d96f7ec7066e61992e3d9750efb` |
| `graph_scratch_operator.py` | `f923114fddf630cad37907a6cb445298e048cfba13396c59316e9ea182820e1b` |
| `verify_inference_graph_ratchet_independent.py` | `9301750faf2e525deaac5139b6329bba02396e751d28c2c4ba0c62e499ed2bc7` |

`SHA256SUMS.txt` covers all seven files in this directory. Run
`sha256sum -c SHA256SUMS.txt` to verify.

## Boundary

Every result here is exact rational algebra or an explicitly bounded finite
replay. No GPU wall-clock, memory traffic, throughput, perplexity, accuracy,
or trained-weight result was measured. No such result is implied
(`NO_FORCED_LINK`). Continuous norm certification does not certify a discrete
addressing rule; their interface requires the separate exact handoff contract
documented in the graph layer spec.
