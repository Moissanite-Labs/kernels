# Streaming discourse register and exact rational gate polytope

A CPU-only, pure-stdlib Python study for issue #103. A byte-at-a-time
reader for a controlled language proves that two slot addresses plus
finite control recover delayed references that a clause-only window
cannot. An exact rational linear program separates feasible gate
policies from infeasible ones. All arithmetic uses `int` and `Fraction`.
No GPU, no model training, no external data files.

## What is proven

| Claim | Scope | Result |
|---|---|---|
| Bounded streaming needs only boundedly many distinguishable futures at a fixed window | N0 | Exact boundary theorem with one-way communication proof |
| 2,346 distinct continuation behaviors at one full ordered ledger need 12 logical bits | N1_provisional | Constructive upper bound plus matching lower bound, `2^11 < 2346 <= 2^12` |
| Controlled delayed retrieval: 0/144 without register, 144/144 with | N1_provisional | 648 regenerated fixtures, 9 branches, 4 hop counts, strict path scoring; the 0/144 ablation is by construction (disabled ordinal-reference access abstains) |
| Rational LP gate polytope: feasibility and separation certificates | N0 (duality), N1_provisional (application) | Exact `Fraction` simplex with Bland pivots, dual certificate checked independently |
| Object-guarded RETRACT algebra | N1_provisional | Key-only vs object-guarded deletion rates, sharp mask intervals, guard rescue instances |
| 45/45 semantic mutations killed | N1_provisional | Single-site mutants, each requiring an explicit semantic failure, never a crash |

## Files

| File | Role |
|---|---|
| `discourse_register_sim.py` | Byte-at-a-time reference transducer. stdin filter, stdlib only |
| `verify_theory.py` | All exact checks: streaming bounds, discourse register, minimality, LP geometry, gate panel, window, scoring, regenerated bank |
| `mutate_theory.py` | 45 single-site semantic mutants, each must fail with a specific check message |
| `run_r4.py` | Three-mode parity driver (`-I -B`, `-I -O -B`, `-I -B -W error`), byte-identical stdout, zero stderr |
| `R4.json` | Recorded receipt: SHA-256 of each program, per-mode exit codes, stdout hashes |
| `REPORT.md` | Full theorems, proofs, rational certificates, scope tags |
| `SHA256SUMS.txt` | Checksums over all other shipped files |

## Reproduce

Python 3.10 or later. No third-party packages. Run from this directory:

```sh
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS.txt
python3 -I -B verify_theory.py
python3 -I -B mutate_theory.py
python3 -I -B run_r4.py --standalone | cmp - R4.json
printf '%s' "Maya is Ali's mentor.She later became Sam's advisor.Who is the advisor of Sam?" |
  python3 -I -B discourse_register_sim.py
```

Each script also runs under `-I -O -B` and `-I -B -W error` with identical
stdout and zero stderr. The AST hygiene check in `verify_theory.py` rejects
bare `assert` statements, true division, float and complex literals, and
direct numeric conversion calls across all four programs.

## Scope and limits

CPU-only verification. No GPU work, no long-context scaling claims, no
energy measurements. Companion PR #105 and PR #106 motivate this study; #106 reports
`SHORT_GATE_INFEASIBLE`. Their experiment tapes are not bundled or
read by this verifier. No quantitative intervention result from them is
claimed here. The finite checks in this package re-execute in a fresh
clone with zero external dependencies.

The trained extension, general natural-language binding, robustness to
unseen scope, and hardware budgets remain hypotheses, not results.

