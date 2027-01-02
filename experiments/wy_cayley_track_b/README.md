# TRACK B: attributed re-certification: Exact rational chunkwise WY-Cayley block identity (Bischof-Van Loan / Schreiber-Van Loan)

This is a TRACK B attributed re-certification of the classical compact WY
representation for products of Householder matrices due to Bischof and Van
Loan (1987), "The WY Representation for Products of Householder Matrices",
SIAM J. Sci. Stat. Comput. 8(1), s2-s13, and Schreiber and Van Loan (1989),
"A Storage-Efficient WY Representation for Products of Householder
Transformations", SIAM J. Sci. Stat. Comput. 10(1), 53-57, specialized to
exact rational Cayley/Householder block products. Zero priority or novelty
claims are made.

## Claim

One claim only: exact rational verification of the chunkwise WY-Cayley
orthogonal/Householder product identity. For rank-2 skew generators
J_t = U_t V_t^T with Cayley factors Q_t = (I - J_t)^-1 (I + J_t), any chunk
of C factors composes exactly over the rationals as

    Q_C ... Q_1 = I + 2 U M^-1 V^T,

where U = [U_1 ... U_C] and V = [V_1 ... V_C] are d x 2C and M is the
2C x 2C block-lower-triangular matrix with diagonal blocks
I_2 - V_t^T U_t and strictly lower blocks -2 V_i^T U_j for i > j. The
classical Householder compact WY product H_1 H_2 ... H_C = I - Y T Y^T with
upper triangular T is verified in the same exact arithmetic. Every check
uses fractions.Fraction only: no floats, no bare asserts, deterministic
fixed inputs, plus falsification traps confirming that corrupted variants
of the identity do not hold.

## Files

- `verify_wy_cayley_identity.py`: standalone, standard library only.
- `README.md`: this file.

## Reproduction

From this directory, with Python 3:

    python3 -I -B verify_wy_cayley_identity.py

The same output is produced under `python3 -I -O -B` and
`python3 -I -B -W error`. Exit code 0 and a final
`ALL CHECKS PASSED` line indicate success; any failed check raises
`RuntimeError` with a nonzero exit.

## Scope

This package makes no runtime, cost, throughput, hardware, memory, or
capacity claims. It contains no weights or binary artifacts.
