# Certified RNS and Ozaki Schur Arithmetic

Pure Python standard library modules for exact integer matrix products, safe floating-point slice schedules, and dropped-bit interval bounds. These are arithmetic building blocks for numerical proof verifiers. Exponent alignment and any pivot-sign certification are the caller’s responsibility; neither is implemented here.

## Modules

- `ozaki_schur.py`: Splits integers into low-bit floating-point slices so each slice product is exact in IEEE-754 binary64. Compares three schedules at `n = 152,642` and `beta = 17` bits (102-bit target):

  - Sum-paired 21-call products exceed `2^53 - 1` by `1,482,119,057,068,297` (safe up to `n = 131,074`).

  - Concat-fused 21-launch products fit below `2^53` and execute 36 width-`K` products of work.

  - Symmetric Gram `A @ A.T` takes 21 width-`K` products by summing each cross block and its transpose in the integer accumulator.

  - Includes the 8-term and 6-term binary64 inertia sign-flip witnesses (`-2` vs `+1.0`, `+2` vs `-1.0`).

  - Evaluates the assumed (not derived here) error-budget model below for double-double rounds (passes 13,287 real rounds at `n = 152,642`, fails at 13,288; binary64 fails at round 1).

- `aligned_crt_rns.py`: Chinese Remainder Theorem (CRT, reconstructing an integer from remainders modulo pairwise coprime integers) modulus selection. Matches 25 real and 58 complex Gaussian channels at 180 bits (28 and 68 at 204 bits):

  - Enforces the Cauchy-Schwarz norm gate inside `rns_dot` before reducing any vector.

  - Computes the Kulisch floor (`P >= 2^4221`) for unaligned binary64 sums versus the aligned `2^131` floor.

  - Returns exact dropped-bit interval bounds for fine-grid rounding.

  - Checks signed 32-bit tile safety (`130,944` launched step and `131,056` block cap fit; `131,072` overflows).

- `quat_m2_rns.py`: Exact integer quaternion matrix multiplication through `H(Z)/(p) ~= M_2(F_p)` across all 53 odd primes `p <= 251`. Reduces every input modulo `p` before packing signed 32-bit integers into the optional C kernel (temporary directory when `gcc` is present, pure Python fallback otherwise).

- `verify_certified_rns_schur.py`: Standalone deterministic verifier with zero `numpy` dependency, zero bare `assert` statements, isolated-mode (`-I`) import handling, and no wall-clock timing in stdout.

The round model tested is `2^(-104) * rounds * 10 * (cx+1) * n * (1 + 2^(-30)) < 1/delta_denom`, with `cx=0` for real and 1 for complex. The package computes its exact integer crossing without a search cap; it does not establish that model as a floating-point error theorem.

## Scope limits

- The `P >= 2^131` bound applies only to inputs already aligned to a common fixed-point exponent. Unaligned binary64 dot products of length `J <= 2^24` span 4,090 place values and need `P >= 2^4221` (or a dropped-bit interval bound).

- The quaternion `M_2(F_p)` embedding uses `8 N^3` modular multiplications per prime, compared with 16 for coordinate-schoolbook Hamilton multiplication or 8 for a structured alternative. The default integer CRT routine runs all 53 primes, so its count is 53 times this per-prime figure plus conversion/CRT work. No speedup is measured. Ozaki launch and width-K counts are pure-Python emulation operation counts only.

- Exact APIs refuse non-integer inputs and ragged matrices. The modular quaternion routine validates a signed-int32 odd prime and witness, and conservatively refuses any shape/modulus exceeding its int64 accumulator bound; it applies this contract even without GCC.

- Elementary functions (`exp`, `log`, `sin`, `cos`) are out of scope for these matrix modules.

## Verification

Run across all three isolated Python modes (stdout must match byte-for-byte with empty stderr):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B certified_rns_schur/verify_certified_rns_schur.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B certified_rns_schur/verify_certified_rns_schur.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error certified_rns_schur/verify_certified_rns_schur.py
```
