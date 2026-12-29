## PolyVec products and inverse transforms

Each call takes canonical, row-major, 32-bit NTT residues for a matrix and vector. It produces all 256 coefficients of every output polynomial in ordinary canonical form. The timed paths include packing, input-dependent weighting, the matrix product, a row-local inverse transform and output conversion. Only public permutation and root tables are prepared ahead of time. There is no forward transform or protocol-level sampling, signing or decapsulation in this workload.

[FIPS 203, Algorithms 10 to 12](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf#page=35) use 128 quadratic factors. For pair $i$ the weight is $g_i=17^{2\operatorname{rev}_7(i)+1}$. Both SIMD paths cache $(b_0,g_ib_1\bmod q)$ and $(b_1,b_0)$ once per input vector. Two VNNI dot products against $(a_0,a_1)$ then give the even and odd outputs. [FIPS 204, Algorithms 42, 45 and 48](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf#page=54) use 256 scalar factors with root 1753. Here IFMA52 adds exact products into 64-bit lanes. The eager paths canonicalize each base or pointwise result and every column sum. The delayed paths reduce only after the last column. The inverse runs immediately on each completed row.

| Parameters | Maximum dot | Dot REDCs, eager to delayed | All SIMD REDCs, eager to delayed | Final lazy range before scale |
|---|---:|---:|---:|---:|
| ML-KEM-768 | 66,453,504 | 2,304 to 768 | 6,528 to 4,992 | [−26,624, 26,624] |
| ML-KEM-1024 | 88,604,672 | 4,096 to 1,024 | 9,728 to 6,656 | [−26,624, 26,624] |
| ML-DSA-65 | 351,156,861,665,280 | 7,680 to 1,536 | 15,360 to 9,216 | [−1,072,693,248, 1,093,623,808] |
| ML-DSA-87 | 491,619,606,331,392 | 14,336 to 2,048 | 24,576 to 12,288 | [−1,072,693,248, 1,101,996,032] |

Counts are per-coefficient Montgomery reductions (REDCs) for one full call. Only the dot count falls by a factor of $\ell$. Each KEM transform retains $7\cdot128+256$ REDCs. The KEM cache computes $256\ell$ weighting lanes, half discarded by blending. Each DSA transform retains $8\cdot128+256$ REDCs. These counts exclude Barrett normalization, masked corrections and packing.

For $B=2^{16}$ or $2^{32}$, take $m$ as the signed low word of $Tq^{-1}$. Equal low words make $(T-mq)/B$ exact. KEM subtracts the two signed high halves and DSA subtracts in full width. Intentional low-word projections are explicit. Twiddles carry one factor of $B$ and the final scale carries $B^2/n$ for $n=128$ or $256$. This cancels the factors from the dot and final REDCs. With inputs in $[0,q-1]$, each accumulation is bounded by $2\ell(q-1)^2$ for KEM or $\ell(q-1)^2$ for DSA. Every DSA product fits 52 bits.

`poly_check.py` checks both schedules with closed integer intervals. Given $[L,H]$, the delayed butterfly uses $[2L,2H]$ and $[L-H,H-L]$, multiplying the latter by a centered twiddle before REDC. KEM normalizes both halves after stage three. The verifier exhausts $[-30720,30719]$, covering every input to this rounded Barrett step, and proves the residual is in $[-1664,1664]$. DSA needs no intermediate sum normalization. Final REDCs lie strictly between $-q$ and $q$, so one masked addition suffices.

The Python oracle undoes the evaluation order with a natural-order inverse DFT and a twist, splitting the two parity classes for KEM. Across four parameter sets, 32 deterministic random and eight edge matrices each exercise 840 output polynomials per variant. Separate native checks cover all 128 KEM weights on a six-value Cartesian boundary set (165,888 pairs), 61,440 Barrett inputs and 491,520 Montgomery products. SIMD control flow depends on public dimensions, block positions and compiler stack guards. Shuffles and twiddle addresses follow public indices.

**N0.** [mlkem-native](https://github.com/pq-code-package/mlkem-native/blob/main/mlkem/src/poly_k.c#L135-L184) documents cached weighting and a single reduction of a 32-bit dot. [Dilithium AVX2](https://github.com/pq-crystals/dilithium/blob/master/avx2/pointwise.S#L123-L194) accumulates 64-bit products before reduction. **N1.** The local VNNI and IFMA52 schedules, inverse-stage bounds and native comparison are implementation results. No N2 priority or upstream speedup is claimed.
