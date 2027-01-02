# FTLC x GeomComm x RRNS x QGK Collision Study

Cross-domain operator-collision study colliding four public primary sources against each other:

1. **GeomComm** — a geometric-theory-of-communication repository (Cayley-Dickson folding verifier + Lean channel model): Hadamard sign-twin zero-divisor recovery in 16D/32D, any-block octonionic fold-back, and 32D mod-5 epistemological separation, collided with Shannon-Hartley capacity and Mandelbaum-Watson `[257, 263]` `d_min=3` RRNS ECC.
2. **FTLC** — an experimental fast-compile CUDA C++ compiler project (public benchmark docs): roofline decode ceiling and exact build-vs-JIT amortization crossover.
3. **QGK / Tadpole** — Quantum Generator Kernel (`su(2^eta)` VGG) and Tadpole (3D PDE online single-channel spatial-crop autoencoder) papers: Lie-algebra capacity vs exponential Haar/depolarizing concentration, Eckart-Young SIC-POVM ceiling, online I/O collapse vs single-channel degeneracy and crop spectral truncation.
4. **Derrick / Singlet** — a public 9-model x 31-criterion model falsification arena and a fundamental-constants fitting project: exact-Q 3D Derrick collapse vs Skyrme quartic escape, and a `d ln M_W / d ln a = 23` sensitivity cliff.

## Files

| File | Purpose |
| :--- | :--- |
| [`verify_ftlc_geomcomm_qgk_collision.py`](verify_ftlc_geomcomm_qgk_collision.py) | Pure-stdlib CPU-only oracle: 6 checks + 7 adversarial traps, exact-`Fraction` (LAYER1_EXACT_INT_Q) + float64 (LAYER2) |
| [`verification_output.json`](verification_output.json) | Captured stdout of the verifier (byte-identical across all 3 run modes) |
| [`REPORT.md`](REPORT.md) | Full technical report with exact proofs, phase walls, and honest scope limits |

## Verification

```bash
python3 -I -B verify_ftlc_geomcomm_qgk_collision.py          # mode 1
python3 -I -O -B verify_ftlc_geomcomm_qgk_collision.py        # mode 2 (asserts stripped)
python3 -I -B -W error verify_ftlc_geomcomm_qgk_collision.py  # mode 3 (warnings as errors)
```

All 3 modes exit `0` with `0 B` stderr and **byte-identical stdout** (SHA-256 `d099bbc6fcc7f8f7de5a518633894c8c0dd2c4c639396a6ab0257f0a0297c5f9`): **6/6 checks PASS, 7/7 traps PASS**, `0` bare `assert` statements, `0` host-path leaks, `WEIGHTS=0` (no binary weights or checkpoints).

## Headline Collisions

- 16D sedenion zero-divisor syndrome is `d_min=2` **detect-only** (cannot localize which Hadamard view failed) vs Mandelbaum-Watson `[257, 263] > p_max=251` RRNS `d_min=3` with **50/50** exact single-fault localization + correction (and an honest 50/50 two-fault ceiling).
- FTLC B200-class exact-Q roofline ridge `I* = 1125/4 = 281.25 FLOP/B` locks batch-1 decode (a +25% ALU speedup yields exactly 0% decode gain); build-vs-JIT amortization inverts at exactly `N_cross = 5.631` 100k-token prefill batches under a 0.95x prefill regression.
- Any single-generator abelian quantum kernel hits the universal Eckart-Young SIC-POVM ceiling `KTA <= sqrt(2/3) = 0.816497`, while non-commuting `su(2)` QGK achieves `KTA = 1.000000`; scaling to `eta = 12` collapses Haar kernel std to `2.44e-4` and depolarizing survival below 1%.
- Tadpole online buffering cuts I/O by exactly `78,125x`, but single-channel `u` is exactly degenerate between left/right-moving waves at `t=0` (antipodal `cos = -1.0` later) and a `W=16` crop of an `N=64` periodic mode inflates boundary discontinuity `187.3x`.
- Exact-Q `D=3` pure-scalar Derrick collapse (`E'(1) = -I_2 - 3 I_0 < 0` strictly) vs Skyrme escape (`E''(1) = 2 I_2 + 12 I_0 = 34 > 0`); Singlet `1%` shift in `a` amplifies to `+25.72%` `M_W` error (`2571.6x` the claimed `1e-4` precision).
