# AVX-512 delayed-reduction kernels for PQC and ZK fields

These kernels multiply field elements in AVX-512 registers and delay the modular reduction until several products have summed together. One signed 64-bit accumulator absorbs four products per output coordinate, so a quartic convolution needs four reductions at the end instead of sixteen after every product.

The code covers the BabyBear and KoalaBear quartic extensions, Goldilocks, Mersenne31, and the Kyber and Dilithium transforms. An independent Python verifier checks every kernel against exact integer arithmetic and proves that no intermediate value can overflow its machine word.

## Contents

| File | Role |
|---|---|
| `bear.hpp` | BabyBear and KoalaBear extension products, dots, batch inversion, FRI folds |
| `wide.hpp` | Goldilocks (IFMA, radix 2^52) and Mersenne31 tower products |
| `ntt.hpp` | radix-4 and radix-8 NTT plans for the 31-bit fields |
| `pqc.hpp` | Kyber and Dilithium NTT plans |
| `driver.cpp` | benchmark harness and the wire protocol the verifier drives |
| `verify_exact.py` | independent exact verifier: integer identities, range certificates, differential tests |
| `receipts/` | median timings, a summary JSON, and the verification transcript |

## Measured speedups

Measured on one pinned logical CPU of an Intel Core i9-11900H (Tiger Lake), 13 rounds in randomised order, median wall time per operation. Standard is the local eager SIMD implementation that reduces after every product; Karatsuba is the local recursive Karatsuba.

All ratios compare local C++ implementations on this one CPU.

| Workload | Standard ns/op | Delayed ns/op | Speedup | vs Karatsuba |
|---|---:|---:|---:|---:|
| BabyBear quartic | 4.5131 | 1.6316 | 2.766x | 3.000x |
| KoalaBear quartic | 4.7961 | 2.0994 | 2.284x | 2.585x |
| Goldilocks quartic | 9.0230 | 5.0522 | 1.786x | 1.415x |
| Mersenne31 quartic | 3.6455 | 2.2937 | 1.589x | 1.685x |
| Kyber NTT, 256 coefficients | 89.8292 | 68.1800 | 1.318x | n/a |
| Dilithium NTT, 256 coefficients | 341.1487 | 293.6134 | 1.162x | n/a |

Full median tables with quartiles, core cycles and PMU counters are in [receipts/benchmark-medians.csv](receipts/benchmark-medians.csv).

Some results went the other way, and those dispatch boundaries are part of the finding. For Goldilocks the IFMA base product lost to the ordinary split product at degree one. For Mersenne31 quadratic multiplication Karatsuba won.

The seven-product rank option lost to the delayed quartic on both Bear fields because interpolation cost outweighed the lower bilinear rank.

## Why the delayed sums cannot overflow

Each kernel carries an exact worst-case interval certificate that the verifier checks before any timing claim. The tightest cases sit at zero whole spare bits, so the proofs carry the result:

- BabyBear quartic numerator: magnitude at most 9119789254619168768 < 2^63, slack 103582782235607040.

- KoalaBear quartic numerator: magnitude at most 9142377611257708544 < 2^63, slack 80994425597067264.

- Mersenne31 tower: every signed partial sum is bounded by 6B^2 = 6917529014756179974 with B = (p-1)/2, a bound attainable at the corners; the unsigned bias keeps the result inside [2305843017803628538, 16140901047315988486] < 2^64.

- Goldilocks: the radix-2^52 IFMA schedule finishes below 99360671073763306, seven spare bits.

- Kyber and Dilithium: exact per-level extrema over all butterfly levels give final output intervals [-12670, 16006] and [0, 108846386].

Because (p-1)^2 is divisible by R = 2^32 for the Bear fields, p^-1 = 2 - p (mod R), so the Montgomery factor forms from the signed low word alone and the whole subtraction fits by the gaps above.

## Prior art and scope

**N0, established.** Plonky3 already delays the four products of its specialised AVX-512 quartic and ships a four-term AVX-512 dot; its BabyBear and KoalaBear quartic constants (11 and 3) match the ones here.

Seiler's signed Montgomery arithmetic and the improved Plantard scaling agree with the PQC kernels on both moduli, which the verifier checks directly at the boundary points. Harvey's redundant-input Shoup multiplication is valid at 64-bit word size and does not apply directly at 32 bits.

**N1, choices made here.** The combination of eight independent products per vector, centred words and a dyadic quotient that leaves an exact, possibly non-canonical representative of the scale; the signed Mersenne31 tower expansion with its 2^32 p bias; the weighted three-accumulator IFMA schedule for Goldilocks; IFMA52 Shoup with a Barrett finish for Dilithium and signed Montgomery for Kyber.

**N2.** No new research result is claimed and no upstream timing comparison is made.

## Verification

Build and run the exact verifier:

```sh
make avx512_kernels
python3 -I -B verify_exact.py
python3 -I -O -B verify_exact.py
python3 -I -B -W error verify_exact.py
```

All three runs exit 0 with byte-identical output ending in PASS. The verifier proves primality of every modulus with Lucas certificates and checks every overflow interval.

It compares each kernel against exact Python integer arithmetic on edge values, full Cartesian products of six-symbol alphabets and 100000 PRNG inputs per operation. It also drives complete NTT, FRI and PQC transforms through the wire protocol. The full output is in [receipts/verify-r4.txt](receipts/verify-r4.txt) and the transcript hash in [receipts/summary.json](receipts/summary.json).

To reproduce the timings, pin the benchmark to one idle logical CPU:

```sh
make bench CPU=7
```

## Porting note

The schedules are written against AVX-512 intrinsics, but delaying reductions is portable. A NEON or AMX port on Apple Silicon needs the same interval certificates re-derived for its accumulators, since the zero-spare-bit bounds above leave no room for a sloppier sum. The verifier is architecture-independent Python; only the binary side changes. `@orda-aska` may want to run that cross-architecture check.
