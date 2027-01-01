# Verification receipt for the deterministic inference envelope

The [monograph](POST_TRANSFORMER_DETERMINISTIC_INFERENCE_MONOGRAPH.md) proves an equivalence for a frozen simultaneous stack with an exact graph route, a specified projected bin and a protected fixed-width undo record. The [structural review](RECURSIVE_WHY_PEEL_AI_MONOGRAPH.md) tests the premises. The [independent audit](AI_MONOGRAPH_ADVERSARIAL_AUDIT.md) checks the proofs, source locations and failure cases.

## Result

A 640-bit page with 626 reserved bits leaves three protected rank bits. At the stated read position, rollback requires $S\ge1/3$ and strict local birth requires $S<3/4$. With exponential rate $7/8$, the unit normalised Stein budget allows at most $13/56$. A budget of two admits at least $[1/3,1/2]$. For $S=1/3$ the exact recovery dwells are three and four.

These statements assume the metadata, bin, fault model and retained controls of §§1 and 5.

The proof covers arbitrary depths and discounts. The two scripts run exact finite checks and verify the all-discount polynomial certificate for the worked table. No reference directory, numerical library, accelerator or build step is required.

## Reproduction

Verify the [manifest](SHA256SUMS.txt) and run each verifier in the directory containing these release files. The manifest covers every other file in this directory and excludes itself.

All modes used isolated execution and disabled bytecode writing. One mode enabled optimisation, and another treated warnings as errors. Each run also used a fresh directory containing only the tested script.

All six runs exited with status zero. Output was compared byte for byte across modes. Standard error was 0 B in each run. No other files appeared, including bytecode or cache directories. **PYCACHE=0**.

| Script | Standard output | SHA-256 of standard output in each mode |
|---|---:|---|
| [Primary](verify_ai_inference_monograph.py) | 419 B | `1a037da45bec33008b1d7fce2178ad56b489d3c118c54f0d805f7ad54148682f` |
| [Independent](verify_ai_inference_monograph_independent.py) | 380 B | `7dc23438ed8188b627ff743683cf94cb8cfdfbc8cdf21032e05d9dbb1159893b` |

## Checks and limitations

* The primary verifier tests stamped route changes, field correction, the protected inverse through both snapshots and every single and double position pattern on a 640-bit page. Linearity makes the syndrome response independent of the payload.

* It compares 84 projected matrix powers with the transfer formula, checks integer propagation for all 64 table inputs, solves both triangular Stein equations, tests 648 reduced budget defects and verifies two positive polynomial expansions. It also checks the dwell window, observer crossover and three minimal failures.

* Twelve executable mutations must fail their probes. They change a stamp, parity handling, payload capacity, history multiplicity, rounding, path count, rotation direction, strictness, spectral criterion, repeated unit root, rate scaling or shear charge.

* The independent audit records a separate implementation, checks and mutation trials. Both approaches use integers and rational numbers. The finite loops support the analytic proofs and do not replace their quantifiers.

* All 39 items in the five supplied reference manifests and nine items in the supplementary expansion manifest passed checksum verification. The source guide in §8 and the audit identify the results used.

**NO_FORCED_LINK.** This certificate covers exact arithmetic under the specified bounds and contracts. It contains no measurements of physical devices, learned routing accuracy, training performance or large-scale inference quality.
