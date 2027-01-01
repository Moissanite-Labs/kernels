# Deterministic inference envelope

This study defines when a contracting inference stack can publish a rounded result and still recover the original input from a protected record. Researchers can inspect exact proofs, two separately implemented verifiers and an adversarial audit.

## Contents

| File | Purpose |
|---|---|
| [Monograph](POST_TRANSFORMER_DETERMINISTIC_INFERENCE_MONOGRAPH.md) | Theorem, proofs and worked 640-bit example |
| [Structural review](RECURSIVE_WHY_PEEL_AI_MONOGRAPH.md) | Assumptions and decision boundaries |
| [Adversarial audit](AI_MONOGRAPH_ADVERSARIAL_AUDIT.md) | Source checks and attempts to break the equivalence |
| [Verification receipt](AI_MONOGRAPH_RECEIPT.md) | Execution results and scope |
| [Primary verifier](verify_ai_inference_monograph.py) | Exact finite checks and mutation tests |
| [Independent verifier](verify_ai_inference_monograph_independent.py) | Separate implementation of the exact checks |
| [Manifest](SHA256SUMS.txt) | SHA-256 hashes for every other file |

## Result

For the worked example, recovery requires coupling of at least $1/3$, strict local stability requires less than $3/4$, and the unit scaled budget allows at most $13/56$. A budget of two admits the interval $[1/3,1/2]$.

Both verifiers passed isolated execution with optimisation disabled and enabled, and with warnings treated as errors. All modes returned zero, produced byte-identical standard output, wrote 0 B to standard error and created no bytecode cache. Manifest verification passed for every listed file.

**NO_FORCED_LINK.** These conditional algebraic and discrete results do not establish correct learned extraction, semantic accuracy, quality at scale, training convergence, physical reversibility, energy consumption or device throughput.

Exact modular arithmetic and rational matrix evaluation specify a reproducible reference. A deployed kernel must independently satisfy the arithmetic, ordering and fault assumptions. Neither a sparse graph nor a rotation supplies evidence of learned behaviour or device performance.
