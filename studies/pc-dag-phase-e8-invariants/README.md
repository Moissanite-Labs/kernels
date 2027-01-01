# Skip-DAG settling bounds and 1.125-bit E8 KV codec repairs

This study packages exact math checks and machine-checked proofs for two kernel design problems: low-bit key-value (KV) cache compression with the 8-dimensional E8 sphere lattice, and fast local relaxation on networks with shortcut edges. It gives kernel engineers exact failure witnesses, fixed-byte repairs, and certified calibration constants that run on CPU with no model weights.

## What this proves and checks

Low-bit E8 KV codecs pack 16 blocks of 8 numbers under one shared 16-bit scale factor (18 bytes per 128 values, or 1.125 bits per element). When two separate 64-wide Walsh-Hadamard transforms sit inside one 128-wide scale group, an isolated spike in one half leaves the other half at zero.

Averaging the shared scale across all 16 blocks drops half of the spike energy, even when every nonzero block lands on an exact E8 lattice vector.

| Kernel topic | Exact result | Verified by |
|---|---|---|
| E8 Type-B sign stabilizer | Even-parity sign flips and coordinate swaps form the group `2^7 semidirect S_8` (order 5,160,960). Input signs break 0 of 512 chunks; output signs stay even by setting bit 7 to the XOR of bits 0 to 6. | `PcDagPhaseE8Core.lean`, `verify_pc_dag_phase_e8.py` |
| Paired 64-wide E8 outlier loss | Sharing one radius across two 64-wide halves caps retained energy on any single-coordinate spike at 1/2 (exact 50% loss). | `paired_h64_half_energy_ceiling`, `paired_h64_loss_and_repairs_exact` |
| Fixed-byte 1.125-bit repairs | One extra 128-wide butterfly stage (within homogeneous rotary or non-rotary segments) or reserving lookup slot 240 as a zero vector restores full energy retention (`alpha = 1`, zero squared error) at the same 18-byte footprint. | `paired_h64_loss_and_repairs_exact`, `verify_pc_dag_phase_e8.py` |
| Certified Gaussian shrinkage | Exact rational simplex integration using Stormer's pi series brackets the 16-block Gaussian slope at `[0.68102157613605505264, 0.68102157613605505265]`, strictly above the hardcoded `0.6801` value by `0.00092158`. | `verify_pc_dag_phase_e8.py` (Suite 5) |
| Frozen cache commutativity | Sequential rotary shifts can flip the attention output sign while keeping zero partition-energy gap (`F_B - F_A = 0`). Partial sliding-window truncation (`0 < w < a + b`) forces different visible token counts under reversal (`w - b != min(a, w)`). | `rope_zero_gap_opposite_outputs`, `swa_partial_truncation_support_change` |
| Local relaxation conservation | Diagonal rescaling obeys `R * sqrt(kappa(G)) >= ||(I - J)^(-1)||_2`. On a matched 256-input sum, a contractive serial chain (`q = 1/2`) plus a binary mean tree settles in 32 heavy-ball steps against 1,964 for the serial chain, while the same tree on a unit-gain chain (`q = 1`) regresses to 2,867 steps. | `pc_conservation_norm_core`, `telescoping_skip_dag_same_function`, `verify_pc_dag_phase_e8.py` |
| Fixed-cost floor for local settling | Non-relaxation work (forward pass, six-step gain estimation, and weight readout) already exceeds 3.56 times the cost of standard backpropagation, blocking a tenfold total speedup even at zero ticks unless gain estimation is cut. | `verify_pc_dag_phase_e8.py` (Suite 2) |

## Files

| File | Role |
|---|---|
| `PcDagPhaseE8Core.lean` | Standalone Lean 4.37.1 proofs importing only `Init` (18 public theorems, zero external libraries, zero warnings). |
| `check_axioms.lean` | Prints the axiom dependencies of all 18 public theorems (standard axioms or empty only). |
| `verify_pc_dag_phase_e8.py` | Pure Python 3 standard-library verifier covering all six suites with exact integers and fractions, zero bare `assert` nodes, and deterministic JSON output. |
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

All Python and Lean checks run on synthetic inputs and exact rational identities on CPU, with no model weights or GPU timing claims. The lossless 1,964-to-32 step reduction holds on additive linear-telescoping tasks and does not automatically parallelize arbitrary nonlinear layers.

The certified Gaussian constant `0.6810215761...` describes isotropic Gaussian vectors. Real KV distributions still need workload calibration before changing production temperature bias.
