# Poseidon2 and post-quantum AVX-512 kernels

This study measures whether delaying modular reduction speeds up AVX-512 implementations of Poseidon2, ML-KEM and ML-DSA matrix products, and ML-DSA rounding. It includes C source, Python verification scripts and recorded benchmark data. The full findings are in [REPORT.md](REPORT.md).

## What was tested

Three implementation strategies were compared on one Intel Core i9-11900H logical CPU:

- **Scalar**: plain C with no SIMD instructions.
- **Eager SIMD**: AVX-512 with a modular reduction after every arithmetic operation.
- **Delayed SIMD**: AVX-512 that accumulates several operations before reducing.

The workloads cover Poseidon2 permutations over three fields (BabyBear, KoalaBear, Mersenne31) at widths 16 and 24, a binary Merkle tree layer, complete NTT-domain matrix-vector products with inverse transforms for ML-KEM-768, ML-KEM-1024, ML-DSA-65 and ML-DSA-87, and the ML-DSA rounding pipeline (Power2Round, Decompose, MakeHint, UseHint, norm check).

## Results

Delayed reduction won in some cases and lost in others.

**Wins:**

| Workload | Speedup vs eager SIMD |
|---|---:|
| ML-KEM-768 PolyVec | 1.545x |
| ML-KEM-1024 PolyVec | 1.620x |
| ML-DSA-65 PolyVec | 1.737x |
| ML-DSA-87 PolyVec | 1.864x |
| ML-DSA rounding pipeline (g=95232) | 1.191x |
| ML-DSA rounding pipeline (g=261888) | 1.218x |
| BabyBear Poseidon2 (12 of 12 comparisons) | up to 1.041x |

BabyBear Poseidon2 also ran up to 12.68x faster than scalar.

**Losses:**

| Workload | Result |
|---|---|
| KoalaBear Poseidon2 | 0 of 8 comparisons won |
| Mersenne31 Poseidon2 | 0 of 8 comparisons won |
| Standalone MakeHint (g=95232) | 0.986x (eager SIMD won) |

The KoalaBear and Mersenne31 losses happen because the delayed schedule needs extra lane-splitting and recombination work that outweighs the saved reductions. The standalone MakeHint loss at g=95232 comes from 64-bit ZMM lane doubling in the eager path.

## Verification

All arithmetic was checked against independent Python integer oracles. The verification covers:

- 10,016 random Poseidon2 states per profile plus boundary and known-answer tests
- All 69 minors of the 4x4 MDS block in every field
- 160 complete matrix-vector products and 840 output polynomials per variant
- Two full residue sweeps of all 8,380,417 ML-DSA rounding inputs
- Assembly audit confirming zero stack spills and zero function calls in every SIMD permutation body

Three Python interpreter modes (`-I -B`, `-I -O -B`, `-I -B -W error`) produce byte-identical output.

## Reproduction

See [STAGING.md](STAGING.md) for build and verification instructions. The short version:

```sh
sha256sum -c SHA256SUMS
export CUDA_VISIBLE_DEVICES=""
make all
./run_r4.sh
python3 -I -B audit.py libposeidon2_pqc.so
python3 -I -B loop_counts.py
```

Requires Linux x86-64 with AVX-512F, DQ, BW, VL, IFMA, VNNI and VBMI2. The measured build used GCC 16.2.1.

## Contents

| Path | Purpose |
|---|---|
| `REPORT.md` | Full findings, methodology and detailed results tables |
| `STAGING.md` | Build, verification and reproduction instructions |
| `poseidon.c`, `poseidon.h` | Poseidon2 scalar reference and SIMD dispatch |
| `poly.c`, `poly.h` | ML-KEM and ML-DSA matrix products with inverse NTT |
| `round.c`, `round.h` | ML-DSA rounding, hints and norm pipelines |
| `generate_pose.py` | Generates AVX-512 kernels from `params.json` |
| `params.json` | Poseidon2 round constants and field parameters |
| `verify_exact.py` | Main differential verifier against Python oracles |
| `audit.py` | Assembly-level audit of the compiled shared library |
| `loop_counts.py` | Register allocation and loop trip count verification |
| `benchmarks/` | Recorded timing data, assembly counts and host metadata |
