# Binary64 transcendental ULP gate

This note separates library functions allowed by an empirical ULP screen from functions banned for certified use. It covers GNU libc 2.44, CUDA 13.3.1 and LLVM libc 22.1.8 for GPU and CPU kernel authors.

## Source and evidence limit

The source is “Accuracy of Mathematical Functions in Single, Double, Double Extended, and Quadruple Precision” by Brian Gladman, Vincenzo Innocente, John Mather, Katsuhisa Ozaki and Paul Zimmermann, dated August 2026. Table 3 gives the binary64 results. The paper's source and test material is at https://gitlab.inria.fr/zimmerma/math_accuracy.

The PDF SHA-256 is `9559545b1a6f445234fb969e7909e50be07f42b00e878d15e4fc2b5264a6a402`. The layout-preserved text SHA-256 is `e4ccee39ef0be19424d356f5520cf0ef590d09ec346be4962656bb450e700769`.

The paper uses round-to-nearest-even and GNU MPFR at higher precision as the reference. Binary64 search is not exhaustive. Every finite binary64 value below is a lower bound on the largest error found, not an upper bound on all possible error.

“Allowed” therefore means only that the reported value fits this empirical screen. It does not prove safety, correct rounding or suitability for every input. Certified kernels still need an independent high-precision reference check and directed-rounding tests. Blank cells are marked “not provided”, not zero error. Detailed Tables 8 and 11 confirm the LLVM and CUDA column assignments.

## Gate rule

| Label | Rule |
|---|---|
| A | Reported finite value at most 1.1 ULP |
| B | Reported finite value above 1.1 and at most 3.1 ULP |
| C | Reported finite value above 3.1 and at most 5.1 ULP |
| BANNED | Above 5.1 ULP, infinite or wrong-sign result, explicit hazard override, or no binary64 implementation |

The explicit overrides are a conservative policy choice. They ban GNU libc `cbrt`, `log10`, `compoundn`, `sinh` and Bessel functions; CUDA `erfc`, `tgamma`, `lgamma` and Bessel functions; and LLVM `pow`. An override applies even when the reported number falls inside band C. Functions outside the tables below are not approved by this summary.

## GNU libc 2.44

| Function | Reported ULP | Gate |
|---|---:|---|
| `acos` | 0.523 | A |
| `acosh` | 0.500 | A |
| `asin` | 0.516 | A |
| `asinh` | 0.500 | A |
| `atan` | 0.523 | A |
| `atanh` | 0.500 | A |
| `cbrt` | 3.67 | BANNED, explicit override |
| `cos` | 0.516 | A |
| `cosh` | 0.500 | A |
| `erf` | 0.500 | A |
| `erfc` | 0.500 | A |
| `exp` | 0.511 | A |
| `exp10` | 0.513 | A |
| `exp2` | 0.511 | A |
| `expm1` | 0.913 | A |
| `j0` | 4.51e14 | BANNED |
| `j1` | 4.47e14 | BANNED |
| `lgamma` | 0.500 | A |
| `log` | 0.520 | A |
| `log10` | 1.62 | BANNED, explicit override |
| `log1p` | 0.899 | A |
| `log2` | 0.548 | A |
| `sin` | 0.516 | A |
| `sinh` | 1.94e19 | BANNED, finite but huge |
| `sqrt` | 0.500 | A |
| `tan` | 0.619 | A |
| `tanh` | 0.500 | A |
| `tgamma` | 0.500 | A |
| `y0` | 5.93e15 | BANNED |
| `y1` | 5.56e15 | BANNED |
| `atan2` | 0.524 | A |
| `hypot` | 0.792 | A |
| `pow` | 0.523 | A |
| `compoundn` | 712 | BANNED |
| `pown` | 0.508 | A |
| `rootn` | 1.91 | B |

The paper says the ten 0.500 ULP functions “seem to be” correctly rounded. That wording is not a proof for every input.

## CUDA 13.3.1

| Function | Reported ULP | Gate |
|---|---:|---|
| `acos` | 1.53 | B |
| `acosh` | 2.52 | B |
| `asin` | 1.99 | B |
| `asinh` | 2.29 | B |
| `atan` | 1.77 | B |
| `atanh` | 2.50 | B |
| `cbrt` | 0.501 | A |
| `cos` | 1.52 | B |
| `cosh` | 1.40 | B |
| `erf` | 1.50 | B |
| `erfc` | 4.51 | BANNED, explicit override |
| `exp` | 0.928 | A |
| `exp10` | 1.11 | B |
| `exp2` | 0.948 | A |
| `expm1` | 1.18 | B |
| `j0` | 3.08e20 | BANNED |
| `j1` | 1.73e21 | BANNED |
| `lgamma` | 5.11e15 | BANNED |
| `log` | 0.564 | A |
| `log10` | 1.43 | B |
| `log1p` | 1.50 | B |
| `log2` | 1.31 | B |
| `sin` | 1.52 | B |
| `sinh` | 1.51 | B |
| `sqrt` | 0.500 | A |
| `tan` | 2.09 | B |
| `tanh` | 1.48 | B |
| `tgamma` | 10.1 | BANNED |
| `y0` | 1.18e21 | BANNED |
| `y1` | 1.17e21 | BANNED |
| `atan2` | 1.77 | B |
| `hypot` | 1.89 | B |
| `pow` | 1.84 | B |

The corrected CUDA column assigns 2.52 to `acosh`, 2.29 to `asinh`, 2.50 to `atanh`, 1.40 to `cosh`, 1.50 to `erf`, 4.51 to `erfc` and 1.89 to `hypot`. The smaller adjacent values belong to ROCm 7.2.4.

## LLVM libc 22.1.8

| Function | Reported ULP | Gate |
|---|---:|---|
| `acos` | 0.500 | A |
| `acosh` | Not provided | BANNED, no binary64 implementation |
| `asin` | 0.500 | A |
| `asinh` | Not provided | BANNED, no binary64 implementation |
| `atan` | 1.00 | A |
| `atanh` | Not provided | BANNED, no binary64 implementation |
| `cbrt` | 0.500 | A |
| `cos` | 0.500 | A |
| `cosh` | Not provided | BANNED, no binary64 implementation |
| `erf` | Not provided | BANNED, no binary64 implementation |
| `erfc` | Not provided | BANNED, no binary64 implementation |
| `exp` | 0.500 | A |
| `exp10` | 0.500 | A |
| `exp2` | 0.500 | A |
| `expm1` | 0.500 | A |
| `j0`, `j1`, `y0`, `y1` | Not provided | BANNED, no binary64 implementation |
| `lgamma` | Not provided | BANNED, no binary64 implementation |
| `log` | 0.500 | A |
| `log10` | 0.500 | A |
| `log1p` | 0.500 | A |
| `log2` | 0.500 | A |
| `sin` | 0.500 | A |
| `sinh` | Not provided | BANNED, no binary64 implementation |
| `sqrt` | 0.500 | A |
| `tan` | 0.500 | A |
| `tanh` | Not provided | BANNED, no binary64 implementation |
| `tgamma` | Not provided | BANNED, no binary64 implementation |
| `atan2` | 0.501 | A |
| `hypot` | 0.500 | A |
| `pow` | Infinite, wrong sign | BANNED |

For one recorded input, LLVM `pow` returns negative infinity where the reference result is positive infinity. The paper describes the other implemented LLVM functions except `atan`, `atan2` and `pow` as seeming correctly rounded. This is not an exhaustive proof.

## Certified-use boundary

Do not call a library routine from the banned table inside a certified kernel. Do not treat band A, B or C as a correctness proof. Use an allowed routine only inside the tested library version and input domain, with an independent reference check that bounds the remaining error.
