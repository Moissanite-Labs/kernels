# Engram/NVFlare Hash + HE Bounds Pure-Init Lean 4.37.1 Study

This standalone study formalizes 17 theorems in `Init`-only Lean 4.37.1 alongside an independent zero-float Python oracle. It gives machine-checked proofs for hash-modulus collision collapse, gated-projection orthogonality loss, partial-HE limb rounding sign flip, multiparty intersection obstruction, and weighted-average dominance. No Mathlib and no floating-point arithmetic are used.

## Contents

- `EngramNvflareHashHEBoundsCore.lean`: 17 theorems in `Init`-only Lean 4.37.1 (zero Mathlib, zero `Std`, zero `sorry`, zero `native_decide`, zero `ofReduceBool`, zero `set_option` overrides). 9 are universally quantified over Int/Nat/List; 8 are concrete counterexample witnesses proved by `decide`.

- `check_axioms.lean`: `#print axioms` audit covering all 17 theorems.

- `verify_engram_nvflare.py`: self-contained Python 3 oracle using only `int` (zero floats, zero bare `assert`).

- `lean-toolchain`: pins `leanprover/lean4:v4.37.1`.

- `SHA256SUMS.txt`: SHA-256 manifest sealing the study files.

## Certified Results

| Group | Theorems | Content |
|---|---|---|
| E1 collision collapse | 3 | Universal forward direction (equal scalars give equal residues mod every p); CRT injectivity witness for coprime moduli 3,5 over [0,15); separation witness (share one residue, differ on another). |
| E5/E6 projection | 6 | Universal projector annihilation `projClear v v = (0,0)` for all v (via `Int.mul_comm`); orthogonality witness; collision witness (two distinct contexts project to the same output); distinct-before witness; output-projection orthogonality-destruction witness. |
| F4 rounding sign flip | 1 | Universal over half-scale `Bh>0`: at `d/B=3/2` the floor limb `+Bh` and the round-half-to-even limb `-Bh` have opposite signs and equal magnitude. |
| F2/F3 intersection | 4 | Universal membership iff and monotonicity (more sets only shrink); four-site witness with empty global intersection but nonempty partial intersection `{30}`. |
| F6 dominance | 4 | Universal over Nat weights: Byzantine share `>= 1/2` when `wb >= H`; honest share `<= 1/2`; strict dominance when `H < wb`; threshold restatement. |

Universal theorems (9): `e1_shared_scalar_forward`, `e5_projector_annihilates_v`, `f4_sign_flip`, `f2_inter_mem_iff`, `f3_inter_monotone`, `f6_byzantine_share_ge_half`, `f6_honest_share_le_half`, `f6_strict_dominance`, `f6_dominance_threshold`.

Witness theorems (8): `e1_crt_witness`, `e1_residue_collision_witness`, `e5_projector_orthogonal_witness`, `e5_collision_witness`, `e5_distinct_before_projection`, `e6_orthogonality_destroyed`, `f2_global_empty`, `f2_partial_nonempty`.

## How to Replay

Run the Python oracle across three isolated modes (byte-identical stdout, empty stderr):

```bash
python3 -I -B verify_engram_nvflare.py > out_ib.txt
python3 -I -O -B verify_engram_nvflare.py > out_iob.txt
python3 -I -B -W error verify_engram_nvflare.py > out_ibwe.txt
sha256sum out_ib.txt out_iob.txt out_ibwe.txt
```

Compile with warnings as errors, run the fresh kernel checker, and audit axioms. Each Lean invocation may be wrapped in a local `host_resource_guard.py --pool lean --exec -- ...` serializer.

```bash
TMPD="$(mktemp -d)"
lean -M 2048 -j 1 -DwarningAsError=true -o "$TMPD/EngramNvflareHashHEBoundsCore.olean" EngramNvflareHashHEBoundsCore.lean
LEAN_PATH="$TMPD:$(lean --print-libdir)" leanchecker --fresh EngramNvflareHashHEBoundsCore
LEAN_PATH="$TMPD:$(lean --print-libdir)" lean -M 2048 -j 1 -DwarningAsError=true check_axioms.lean
rm -f "$TMPD/EngramNvflareHashHEBoundsCore.olean" && rmdir "$TMPD"
sha256sum -c SHA256SUMS.txt
```

The uncached transitive axiom audit (`--all --compare-lean-cache --fail-on-cache-bug`) reports `policy_violations=0 cache_underreports=0 kernel_closure_extras=0`.

## Scope Limits

Certifies universal linear/integer arithmetic laws and concrete finite witnesses in `Init`-only Lean.

The general CRT injectivity for arbitrary coprime modulus lists (reverse direction) requires a coprime-product-divides lemma (Bezout) that is outside pure `Init`; only the forward direction and a finite coprime witness are formalized.

Universal non-linear polynomial identities (for example full projector idempotence `Q^2 = Q` for all v) require ring normalization outside pure `Init`; the universal annihilation law `Q v = 0` and concrete collision/orthogonality witnesses are formalized instead.

Real-world reachability of the witnesses (deployment configuration, caller input domains) is not claimed.
