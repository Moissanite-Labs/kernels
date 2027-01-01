# Skip-DAG settling bounds and 1.125-bit E8 KV codec repairs

This study packages exact math checks and machine-checked proofs for two kernel design problems: low-bit key-value (KV) cache compression with the 8-dimensional E8 sphere lattice, and fast local relaxation on networks with shortcut edges. It supplies finite arithmetic examples, isolated-spike ideal-codebook comparisons, and synthetic CPU controls, with no model weights.

## What this proves and checks

Low-bit E8 KV codecs pack 16 blocks of 8 numbers under one shared 16-bit scale factor (18 bytes per 128 values, or 1.125 bits per element). When two separate 64-wide Walsh-Hadamard transforms sit inside one 128-wide scale group, an isolated spike in one half leaves the other half at zero.

Averaging the shared scale across all 16 blocks drops half of the spike energy, even when every nonzero block lands on an exact E8 lattice vector.

| Kernel topic | Exact result | Verified by |
|---|---|---|
| E8 Type-B sign stabilizer | Even-parity sign flips and coordinate swaps form the group `2^7 semidirect S_8` (order 5,160,960). Input signs break 0 of 512 chunks; output signs stay even by setting bit 7 to the XOR of bits 0 to 6. | `PcDagPhaseE8Core.lean`, `verify_pc_dag_phase_e8.py` |
| Paired 64-wide E8 outlier loss | Sharing one radius across two 64-wide halves caps retained energy on any single-coordinate spike at 1/2 (exact 50% loss). | `paired_h64_half_energy_ceiling`, `paired_h64_loss_and_repairs_exact` |
| Isolated-spike ideal-codebook examples | H128 or an ideal reserved zero vector (slot 240 in the proposed format) retains the full energy for a single-coordinate spike, assuming an unquantized shared radius. On all 128 two-spike inputs e_j ± e_(j+64), H128 instead retains 1/2. This is not a general repair, and no rotary-segment or serialized codec implementation is tested. | Python Suite 4; Lean proves only score-level saturation identities. |
| Certified Gaussian shrinkage | Exact rational simplex integration using Stormer's pi series brackets the 16-block Gaussian slope at `[0.68102157613605505264, 0.68102157613605505265]`, strictly above the hardcoded `0.6801` value by `0.00092158`. | `verify_pc_dag_phase_e8.py` (Suite 5) |
| Supplied cache arithmetic witnesses | For the specified weights and values, equal partitions and opposite numerators follow algebraically. The sliding-window theorem compares visible-A token counts under order reversal. No general necessity theorem for merge rules or rotary implementation is proved. | Lean arithmetic identities; Python Suite 6 supplied formulas |
| Local relaxation comparison | Matched 256-input mean task: serial 1,964 ticks / 1,001,640 edge-ops; corrected skip 32 / 48,960; tree-only 30 / 30,600; unit-gain skip 2,867 ticks. Serial-to-corrected-skip ratio 61.375 in ticks and about 20.46 in edge-ops; the tree alone is better. | Python Suite 2, floating-point iteration with exact same-function fixture checks |
| Conditional arithmetic chain | The Lean conservation lemma composes three assumed Nat inequalities. Suite 1 checks a matrix inverse identity and example column norms, not a general norm-conservation theorem. | Lean conditional lemma, Python Suite 1 |

The unsupported cost-floor calculation based on unprovenanced literals has been removed.

## Files

| File | Role |
|---|---|
| `PcDagPhaseE8Core.lean` | Standalone Lean 4.37.1 proofs importing only `Init` (18 public theorems, zero external libraries, zero warnings). |
| `check_axioms.lean` | Prints the axiom dependencies of all 18 public theorems (standard axioms or empty only). |
| `verify_pc_dag_phase_e8.py` | Pure Python 3 standard-library verifier covering six suites with exact integers/fractions and floating-point settling simulations, zero bare `assert` nodes, and deterministic JSON output. |
| `SHA256SUMS.txt` | SHA-256 checksums for all tracked files in this directory. |

## Reproduction

Run the Python verifier in three isolated modes from this directory and confirm byte-identical output:

```sh
cd studies/pc-dag-phase-e8-invariants
python3 -I -B verify_pc_dag_phase_e8.py > /tmp/e8_m1.json
python3 -I -O -B verify_pc_dag_phase_e8.py > /tmp/e8_m2.json
python3 -I -B -W error verify_pc_dag_phase_e8.py > /tmp/e8_m3.json
cmp /tmp/e8_m1.json /tmp/e8_m2.json && cmp /tmp/e8_m1.json /tmp/e8_m3.json
rm -f /tmp/e8_m1.json /tmp/e8_m2.json /tmp/e8_m3.json
```

Compile and check the standalone Lean 4.37.1 proofs and checksums:

```sh
cd studies/pc-dag-phase-e8-invariants
lean -DwarningAsError=true --root=. -o PcDagPhaseE8Core.olean PcDagPhaseE8Core.lean
LEAN_PATH=. leanchecker --fresh PcDagPhaseE8Core
LEAN_PATH=. lean -DwarningAsError=true check_axioms.lean
rm -f PcDagPhaseE8Core.olean
sha256sum -c SHA256SUMS.txt
```

## Boundaries

All checks use synthetic CPU inputs. The exact identities, sampled floating-point iteration counts and operation-accounting fixtures are separate evidence. No wall-clock speedup, general nonlinear-layer result, deployed codec, or GPU/model-weight validation is claimed.

The certified Gaussian constant `0.6810215761...` describes isotropic Gaussian vectors. Real KV distributions still need workload calibration before changing production temperature bias.
