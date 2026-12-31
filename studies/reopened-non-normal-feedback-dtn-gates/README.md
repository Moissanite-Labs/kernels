# Reopened non-normal feedback, bandpass, and passive DtN gates

Three exact-arithmetic prototypes check whether reopened operator mechanisms hold up under rational scrutiny. Every claim is verified in pure `int`/`Fraction` arithmetic: zero floats, zero bare asserts, deterministic output.

A non-normal transport layer can amplify a signal that pure damping should contract. An unstable mode inside a feedback loop can still yield a stable system. An anisotropic bandpass shows transient gain without exponential blowup. On the passive side, an asymmetric graph Laplacian yields a full-rank Dirichlet-to-Neumann map where symmetric contacts deadlock, a quadratic beat mixer realises XOR that linear media cannot, and decoupled staging thresholds give a retraction window that coupled thresholds lack.

## Contents

| File | Role |
|---|---|
| `reopen_feedback_and_bandpass_proto.py` | Guard, feedback, bandpass prototype. 2,957 exact checks. |
| `REOPEN_FEEDBACK_BANDPASS_DESIGN.md` | Design notes and falsification criteria. |
| `reopen_passive_dtn_and_gates_proto.py` | DtN, beat-mixing XOR, FSM, reversible gates. 869 exact checks. |
| `REOPEN_PASSIVE_DTN_GATES_DESIGN.md` | Design notes and falsification criteria. |
| `verify_reopen_prototypes_independent.py` | Independent oracle, zero shared code. 16,355 exact checks. |
| `REOPEN_PROTOTYPES_INDEPENDENT_AUDIT.md` | Adversarial audit: every claim re-derived. |
| `RECURSIVE_WHY_PEEL_REOPEN_PROTOTYPES.md` | T1-T4 sieve: why each apparent obstacle fails. |
| `SHA256SUMS.txt` | SHA-256 digests for all files. |

## Results

### Guard, feedback, bandpass (2,957 checks)

- 496 invertible integer frames enumerated; 80, 248, and 456 satisfy the one-pass, two-pass-norm, and spectral uniform conditions respectively.
- Cat-map witness: pure damping contracts both basis vectors, yet the retrace gives `R e1 = (5/4, -1)` with squared norm `41/16 > 1`. The uniform certificate rejects this transport.
- Dwell diagnostic: the two-pass operator `M_k = (U^-1 D^k U) D^k` is safe for `k = 1..3`, expansive for `k = 4..17`, safe again for `k >= 18`. The single-pass retrace never amplifies.
- Feedback with unstable mode `a = 5/4`: internal stability exactly `L < g < V`, DC rejection exactly `2L < g < V`, interval cancellation exactly `g c = 1 - a`. The Bode waterbed floor `1 + g^2/(1+a^2) = 45/41 > 1` holds for every input path.
- Bandpass with shear `s = 4`: column norms peak at `65/16` (k=1) and `1025/256` (k=2), then contract below 1 for all `k >= 6`. The symplectic cotangent lift `diag(R_k, R_k^-T)` preserves `J_4` exactly for `k = 0..8`.

### Passive DtN, XOR, gates (869 checks)

- Asymmetric contacts on a 4-node graph yield transfer matrix `T = (1/12)[[2,1],[1,2]]` with `det(T) = 1/48` (full rank). Symmetric contacts deadlock at `det(T) = 0`, rank 1, common-mode only.
- Steering the interior to drop `(1,0)` costs boundary voltages `(8,-4)` and injected power `P = 540`, verified two independent ways (Schur form and edge dissipation sum).
- Beat-mixing XOR: `2 cos(t1) cos(t2)` realises `Delta = -2` on two carrier families. All 625 additive tables give `Delta = 0`. Passive linear media cannot realise XOR.
- Decoupled FSM with `B = 2 < C = 4`: 12 reachable states, 2 hidden-window states, 0 false retractions. The coupled gate `B = C = 2` has an empty window and publishes poison immediately.
- Clean-scratch reversible circuit: permutation, involution, scratch restored on all 8 inputs (0 corruptions). Dirty-word catalytic use corrupts 8 of 16 borrowed-word states.

### Independent oracle (16,355 checks)

Zero shared code with either prototype. Re-derives every headline claim from scratch using its own Gauss-Jordan inverse, complex arithmetic, and Sylvester tests. Runs both prototypes as isolated subprocesses and cross-checks their output against expected values.

## Reproduce

```bash
python3 -I -B reopen_feedback_and_bandpass_proto.py
python3 -I -B reopen_passive_dtn_and_gates_proto.py
python3 -I -B verify_reopen_prototypes_independent.py
```

Each script exits 0 with zero stderr. Output is byte-identical across `-I -B`, `-I -O -B`, and `-I -B -W error`. No `__pycache__` is created.

## Scope

These are finite exact-algebra results on small rational models. They make no claim about PDE blowup, cosmic censorship, learned-weight causality, hardware energy floors, or inference accuracy. Those remain open experimental questions. The beat-mixing XOR requires a nonlinear (bilinear) element; passive linear media are proven to have `Delta = 0` for every additive readout.
