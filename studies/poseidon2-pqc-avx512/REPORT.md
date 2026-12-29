# Poseidon2 and post-quantum AVX-512 kernels

Measured 2026-12-29 on one logical CPU of the 11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz. This study covers Poseidon2, one binary Merkle layer, complete NTT-domain matrix products followed by inverse transforms, and ML-DSA rounding.

## Findings

* **PolyVec** was faster with delayed reduction in 4 of 4 comparisons with eager SIMD. Median speedups were ML-KEM-768 1.545×, ML-KEM-1024 1.620×, ML-DSA-65 1.737×, ML-DSA-87 1.864×. Each operation includes all output polynomials and inverse transforms. * **Poseidon2** benefited from delayed reduction in 12 of 28 comparisons. The split was BabyBear 12/12, KoalaBear 0/8, Mersenne31 0/8.

The interquartile intervals overlapped in 4 comparisons. For batches of 4,096 permutations the range was 0.914× to 1.024×. Scalar had the lowest single-message median in 6 of 7 profiles. A vector call with one useful message pays for 16 lanes. * **Rounding** achieved combined pipeline speedups of g=95232 1.191×, g=261888 1.218×. Standalone MakeHint has a different cost because the pipeline already needs the low part.

The assembly audit found no conditional jumps or data-dependent addressing in the 14 SIMD rounding bodies. * **Register use** stayed within the available ZMM registers at both widths. No SIMD permutation uses the stack or calls another function. The end-to-end wrappers have separate packing buffers. The wider linear layers pay for lane splitting, recombination and folding even when no state spills occur.

* **Compatibility** requires the 21-round BabyBear width-24 profile for the pinned upstream default. The requested 20-round profile is included as a separate experiment. Both full linear layers are invertible. Only the four-word block passes the full MDS test.

The next table lists eager / delayed medians. Parent throughput includes input gathering, the permutation, truncation to eight words and output placement. The last column counts retired instructions per permutation in the batch.

| Case | M perms/s | M parents/s, 4,096 leaves | M parents/s, 65,536 leaves | Batch instructions/perm |
|---|---:|---:|---:|---:|
| BB16 | 6.131 / 6.275 | 5.839 / 5.949 | 5.826 / 5.927 | 824.5 / 854.3 |
| BB24/20 | 3.755 / 3.838 | 3.578 / 3.699 | 3.617 / 3.712 | 1364.5 / 1392.0 |
| KB16 | 8.749 / 7.993 | 7.946 / 7.233 | 7.823 / 7.199 | 679.8 / 736.3 |
| KB24 | 5.010 / 4.654 | 5.133 / 4.772 | 5.157 / 4.756 | 1064.7 / 1131.8 |
| M31-16 | 9.380 / 8.879 | 8.670 / 8.305 | 8.064 / 7.919 | 627.5 / 691.5 |
| M31-24 | 5.737 / 5.524 | 5.307 / 5.113 | 5.202 / 5.034 | 1052.5 / 1131.5 |
| BB24/21 | 3.641 / 3.728 | 3.482 / 3.625 | 2.884 / 2.931 | 1385.5 / 1413.1 |

## Law-4 accounting

**N0** covers the published algorithms, parameter sets, Montgomery and Mersenne reduction, and prior delayed accumulation. **N1** covers the fixed register allocation, the chosen correction boundaries, VNNI and IFMA52 schedules, integer certificates and local timings. **N2** is unclaimed. No upstream prover, Rust implementation or complete KEM or signature operation was timed.

These measurements do not establish market-wide bottlenecks, security of a custom parameter set, or FIPS validation.

The delayed or fused path failed to beat the eager wall median on **17 of 36** comparisons. The list includes all losses even if their interquartile ranges overlap.

* **KB16** lost on single, batch, 4k leaves, 64k leaves.
* **KB24** lost on single, batch, 4k leaves, 64k leaves.
* **M31-16** lost on single, batch, 4k leaves, 64k leaves.
* **M31-24** lost on single, batch, 4k leaves, 64k leaves.
* **g=95232** lost on MakeHint.

The 4×4 step replaces 13 eager field corrections with four output folds per block. Carrying two groups of eight signed 64-bit lanes through that step increases the number of machine operations. The seventh-power chain offers more opportunities to skip corrections than the cubic chain.

In the matrix products, each additional column saves a reduction per output coefficient while the inverse transform retains its twiddle products. The measured counts and intervals below bound what can be inferred from those differences. Close results on this shared machine warrant a deployment-specific rerun.

## Verification receipt

| Check | Result |
|---|---|
| Python 3.14.8 | Three isolated runs, byte-identical stdout, SHA-256 `91f9a4462ab464b7c514376afb9b95b0bcce98d896b72f687ce4354f9c05a1be` |
| Poseidon2 | 10,016 random states per profile, 70,112 total, plus 448 boundary or known-answer states. Scalar C, eager and delayed SIMD matched Python on every output word |
| Layouts | Seven single calls and 128 parent hashes per profile against Python, plus complete native layer comparisons before timing |
| Matrices | All 69 minors of the four-word block in every field. Direct and factored determinants agree for every width |
| PolyVec | 160 complete matrix-vector inputs and 840 output polynomials per variant checked by Python |
| ML-DSA | Two full residue sweeps, both hint bits, nine offsets per residue, and an exact interval partition for both MakeHint arguments |
| Native | 60 symbols audited in `libposeidon2_pqc.so`, SHA-256 `8ba30eb48c8dd3d7a05bbc84093aca666670ba4a6ce70e198915513bbc39a4d0` |

`R4.txt` contains the full deterministic transcript, including the PolyVec stage bounds and all field determinants. Random tests use fixed seeds 520000 through 520006 and 520203204. The Python oracle computes ordinary modular powers and direct integer matrix products. It does not use a Montgomery or packed SIMD representation.

## Poseidon2 parameters and compatibility

The reference is [Plonky3 workspace version 0.8.0](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/Cargo.toml#L177-L183) at commit `0d803737b681774186cd283b1fd2d8e493655c82`. All profiles start with one external matrix application, then run four full rounds, the stated partial rounds on coordinate zero, and another four full rounds.

The field links give the default constants, diagonal arithmetic and test vectors.

| Field | Prime | Exponent | Partial rounds at 16 | Partial rounds at 24 | Diagonal and known answers |
|---|---:|---:|---:|---:|---|
| [BabyBear](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/baby-bear/src/poseidon2.rs#L35-L57) | 2013265921 | 7 | 13 | 21 default, 20 custom | [Diagonal](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/baby-bear/src/poseidon2.rs#L395-L450) · [Tests](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/baby-bear/src/poseidon2.rs#L599-L638) |
| [KoalaBear](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/koala-bear/src/poseidon2.rs#L35-L62) | 2130706433 | 3 | 20 | 23 | [Diagonal](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/koala-bear/src/poseidon2.rs#L407-L461) · [Tests](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/koala-bear/src/poseidon2.rs#L614-L653) |
| [Mersenne31](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/mersenne-31/src/poseidon2.rs#L27-L59) | 2147483647 | 5 | 14 | 22 | [Shifts](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/mersenne-31/src/poseidon2.rs#L371-L395) · [Tests](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/mersenne-31/src/poseidon2.rs#L588-L621) |

**BabyBear at width 24 has two distinct outputs.** Use `bb24_p3` for the pinned default. The requested `bb24` uses 20 partial rounds and a fresh [Grain seed](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/poseidon2/generate_constants.py#L889-L981) encoding that count. Changing the count changes the constant stream from the outset.

This custom benchmark profile has no interoperability or security claim.

`params.json` stores canonical integers. The export in `params.py` checks the pinned source hashes and compares every generated default round constant with the corresponding Rust literal. It extracts six Rust known answers, reducing the one oversized BabyBear test input word modulo the prime.

For the extra profile it evaluates the [upstream dense reference](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/poseidon2/generate_constants.py#L1332-L1399) on inputs 0 through 23. Offline verification checks the fixture hash, regenerates all seven constant streams and diagonals independently, and evaluates the seven known answers with Python integers.

The [external layer](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/poseidon2/src/external.rs#L26-L156) uses the requested Plonky3 `MDSMat4` block $B$ with first row $(2,3,1,1)$ and successive right rotations. The separate Horizen Labs `HLMDSMat4` begins with $(5,7,1,3)$ and would change the outputs.

For $m=t/4$ and all-ones matrix $J$, the full matrices are $M_E=(I_m+J_m)\otimes B$ and [$M_I=J_t+\operatorname{diag}(d)$](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/poseidon2/src/internal.rs#L46-L56).

**The 4 × 4 block is MDS. Both full matrices are invertible and fail the full MDS criterion.** All 69 nonempty square minors of $B$ are nonzero in each field. In either full matrix, rows 0 and 4 restricted to columns 8 and 12 coincide, using zero-based indices. Modular elimination agrees with the determinant formulas $(m+1)^4\det(B)^m$ and $(\prod_i d_i)(1+\sum_i d_i^{-1})$.

The exact nonzero residues are in `R4.txt`.

**N0** includes upstream SIMD work. Plonky3 already [absorbs signed Bear constants into S-box inputs](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/monty-31/src/x86_64_avx512/poseidon2.rs#L242-L261) and [specializes Mersenne31 internal rounds](https://github.com/Plonky3/Plonky3/blob/0d803737b681774186cd283b1fd2d8e493655c82/mersenne-31/src/x86_64_avx512/poseidon2.rs#L192-L227).

The speed ratios compare the local implementations only.

## Exact ranges and implementation

The API accepts ordinary residues in $[0,p-1]$. The scalar C reference uses specialized integer remainders. Each generated SIMD function works on 16 independent states, each lane assigned to one message. The register schedule keeps coordinate $j$ in ZMM $j$ between rounds. At width 24 it still leaves eight temporaries. The C driver uses intrinsics for the layout operations.

The Python generator emits GCC extended inline assembly inside C11 functions to make the physical assignment explicit. The two SIMD paths share data layout, exponents, conversion boundaries and output format. The eager path corrects each field addition, subtraction and multiplication before reuse.

### Nonlinear layer

For the Bears let $R=2^{32}$. The entry multiply by $R^2\bmod p$ moves the state into Montgomery form. The exit multiply by one removes the remaining factor. A delayed round adds the encoded constant minus $p$ to a canonical coordinate. This gives $[-p,p-2]$ even when the encoded constant is zero. Given $T=xy$, set $m$ to the signed low word of the product of the low word of $T$ and $p^{-1}\bmod R$.

The signed 64-bit difference $T-mp$ is divisible by $R$. Its high word has magnitude bounded by $p^2/R+p/2<p$. The generator splits even and odd lanes, computes the two signed products and interleaves the quotient words. It omits every conditional sign repair between consecutive powers. BabyBear uses $x^2,x^4,x^3,x^7$ and KoalaBear uses $x^2,x^3$.

For Mersenne31 write $T=2^{31}h+l$ with $0\le l\le p$. Joining the word halves with a one-bit double shift yields the low 32 bits of the arithmetic quotient, which fits a signed lane. For $h\ge0$ compute $(l-p)+h$, otherwise compute $l+h$. The first formula also covers every square. As $-p\le h\le p-1$, both paths stay in $[-p,p-1]$. A signed representative of zero can be $-p$.

This permits $x^2,x^4,x^5$ without an intervening canonical result. The eager path uses nonnegative products and corrects $l+h$ immediately.

### Linear layers

* The delayed four-word block sign-extends each lane, computes $s=a+b+c+d+7p$, then adds one of $a+2b,b+2c,c+2d,d+2a$. All 13 arithmetic additions for the underlying block operate without intermediate field reductions. The bias is shared. Each output belongs to $[0,14p-7]$ before folding. The largest intermediate still fits a signed 64-bit lane.

* For a block-column sum or the sum of internal coordinates 1 through $t-1$, the kernel first adds canonical inputs in pairs. The maximum is $2p-2<2^{32}$. It widens those pairs unsigned and sums them with a possible single tail. The internal sum is bounded by $(t-1)(p-1)$. With that sum reduced to $S$ and the corrected nonlinear value $y$, the first output is $S-y$ because $d_0=-2$. Every other output uses $S+y$.

This separates the long sum from the nonlinear dependency. * Write $\delta=2^{31}-p$. The fold $F(u)=(u\bmod 2^{31})+\delta\lfloor u/2^{31}\rfloor$ preserves the residue. The BabyBear internal sum has two folds, the first in 64-bit lanes. Other sums and blocks take one. The last fold is always below $2p$, so one compare and masked subtraction suffices.

Canonical values are restored at the block, broadcast and round boundaries. The schedule removes intermediate corrections and retains the reductions needed to close the ranges. * Small integral diagonals use field additions and subtractions. For $f=2^k$ dividing $p-1$, the Bear inverse-power product uses $\lfloor x/f\rfloor-(x\bmod f)((p-1)/f)$ followed by a sign repair. The second term is at most $(f-1)(p-1)/f<p$.

A negative diagonal changes the final addition to subtraction. Larger Mersenne31 powers use a 31-bit rotation, which preserves the set of canonical residues.

The verifier propagates closed Python integer intervals through every round with the actual constants and checks each input to a narrowing operation. Lane rearrangements, masks, intentional low-word products and high-word extraction have explicit modular or bit-field semantics. The claims concern arithmetic before intentional projections and the retained results.

They do not mean every Montgomery low-word product fits one word. These are source-level range arguments, complemented by independent differential tests and inspection of the generated code. They are not a compiler proof.

## PolyVec products and inverse transforms

Each call takes canonical, row-major, 32-bit NTT residues for a matrix and vector. It produces all 256 coefficients of every output polynomial in ordinary canonical form. The timed paths include packing, input-dependent weighting, the matrix product, a row-local inverse transform and output conversion. Only public permutation and root tables are prepared ahead of time.

There is no forward transform or protocol-level sampling, signing or decapsulation in this workload.

[FIPS 203, Algorithms 10 to 12](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf#page=35) use 128 quadratic factors. For pair $i$ the weight is $g_i=17^{2\operatorname{rev}_7(i)+1}$. Both SIMD paths cache $(b_0,g_ib_1\bmod q)$ and $(b_1,b_0)$ once per input vector. Two VNNI dot products against $(a_0,a_1)$ then give the even and odd outputs.

[FIPS 204, Algorithms 42, 45 and 48](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf#page=54) use 256 scalar factors with root 1753. Here IFMA52 adds exact products into 64-bit lanes. The eager paths canonicalize each base or pointwise result and every column sum. The delayed paths reduce only after the last column. The inverse runs immediately on each completed row.

| Parameters | Maximum dot | Dot REDCs, eager to delayed | All SIMD REDCs, eager to delayed | Final lazy range before scale |
|---|---:|---:|---:|---:|
| ML-KEM-768 | 66,453,504 | 2,304 to 768 | 6,528 to 4,992 | [−26,624, 26,624] |
| ML-KEM-1024 | 88,604,672 | 4,096 to 1,024 | 9,728 to 6,656 | [−26,624, 26,624] |
| ML-DSA-65 | 351,156,861,665,280 | 7,680 to 1,536 | 15,360 to 9,216 | [−1,072,693,248, 1,093,623,808] |
| ML-DSA-87 | 491,619,606,331,392 | 14,336 to 2,048 | 24,576 to 12,288 | [−1,072,693,248, 1,101,996,032] |

Counts are per-coefficient Montgomery reductions (REDCs) for one full call. Only the dot count falls by a factor of $\ell$. Each KEM transform retains $7\cdot128+256$ REDCs. The KEM cache computes $256\ell$ weighting lanes, half discarded by blending. Each DSA transform retains $8\cdot128+256$ REDCs. These counts exclude Barrett normalization, masked corrections and packing.

For $B=2^{16}$ or $2^{32}$, take $m$ as the signed low word of $Tq^{-1}$. Equal low words make $(T-mq)/B$ exact. KEM subtracts the two signed high halves and DSA subtracts in full width. Intentional low-word projections are explicit. Twiddles carry one factor of $B$ and the final scale carries $B^2/n$ for $n=128$ or $256$. This cancels the factors from the dot and final REDCs.

With inputs in $[0,q-1]$, each accumulation is bounded by $2\ell(q-1)^2$ for KEM or $\ell(q-1)^2$ for DSA. Every DSA product fits 52 bits.

`poly_check.py` checks both schedules with closed integer intervals. Given $[L,H]$, the delayed butterfly uses $[2L,2H]$ and $[L-H,H-L]$, multiplying the latter by a centered twiddle before REDC. KEM normalizes both halves after stage three. The verifier exhausts $[-30720,30719]$, covering every input to this rounded Barrett step, and proves the residual is in $[-1664,1664]$.

DSA needs no intermediate sum normalization. Final REDCs lie strictly between $-q$ and $q$, so one masked addition suffices.

The Python oracle undoes the evaluation order with a natural-order inverse DFT and a twist, splitting the two parity classes for KEM. Across four parameter sets, 32 deterministic random and eight edge matrices each exercise 840 output polynomials per variant. Separate native checks cover all 128 KEM weights on a six-value Cartesian boundary set (165,888 pairs), 61,440 Barrett inputs and 491,520 Montgomery products.

SIMD control flow depends on public dimensions, block positions and compiler stack guards. Shuffles and twiddle addresses follow public indices.

**N0.** [mlkem-native](https://github.com/pq-code-package/mlkem-native/blob/main/mlkem/src/poly_k.c#L135-L184) documents cached weighting and a single reduction of a 32-bit dot. [Dilithium AVX2](https://github.com/pq-crystals/dilithium/blob/master/avx2/pointwise.S#L123-L194) accumulates 64-bit products before reduction.

**N1.** The local VNNI and IFMA52 schedules, inverse-stage bounds and native comparison are implementation results. No N2 priority or upstream speedup is claimed.

## ML-DSA rounding and hints

[FIPS 204 §7.4, Algorithms 35 through 40](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf#page=50) define Power2Round, Decompose, HighBits, LowBits, MakeHint and UseHint. The separate norm helper returns one if any centered magnitude reaches or exceeds a public bound.

Both SIMD pipelines read canonical polynomials $r,z$ and write six polynomials per call, covering both splits, MakeHint and UseHint with the computed hint. They also return the norm flag. This combines arithmetic used at different protocol stages into one benchmark.

Let $g=\gamma_2$, $\alpha=2g$ and $m=(q-1)/\alpha$. Power2Round adds 4,095 before shifting by 13, keeping the positive tie. Decompose forms $x=\lfloor(r+g-1)/2^s\rfloor$, then $T=\lfloor xc/2^b\rfloor$. The verifier checks every possible $x$ against division by $\alpha/2^s$. At $T=m$ the high part wraps to zero and the low part $r-T\alpha$ decreases by one. All intermediates fit signed 32 bits.

| $m$ | $g$ | $s$ | $c$ | $b$ | Max $x$ | Max $xc$ |
|---:|---:|---:|---:|---:|---:|---:|
| 44 | 95,232 | 11 | 2,819 | 18 | 4,138 | 11,665,022 |
| 16 | 261,888 | 9 | 16,401 | 24 | 16,879 | 276,832,479 |

**N0** includes [Dilithium's low-part overflow test](https://github.com/pq-crystals/dilithium/blob/master/ref/rounding.c#L50-L65). **N1** here covers the local AVX-512 schedules and their verification. Eager computes HighBits again on $(r+z)\bmod q$. The fused schedule uses $r=H\alpha+L\pmod q$. The bin for $H$ has low endpoints $a=-g+[H\ne0]$ and $g$. For any canonical $z$, $u=L+z$ lies in $[a,g+q-1]$.

In this range only the gap between $[a,g]$ and $[q+a,q+g]$ changes the high bits. Two comparisons therefore give MakeHint exactly as $g<u\le q-g-[H=0]$, avoiding a modular reduction and second quotient. UseHint changes $H$ by the signed hint modulo $m$, with positive step only when $L>0$.

**Coverage.** For each $g$, the native sweep covers all 8,380,417 residues, both UseHint bits, and nine MakeHint tests per residue. The latter include a permutation of every $z$, four fixed offsets and both sides of both gap boundaries. Separately, Python partitions the shifted low part at every bin and comparison boundary.

The 2,025 and 289 constant-decision intervals prove the MakeHint identity for all 70,231,389,093,889 ordered pairs per parameter. The native sweep does not enumerate that Cartesian product. Python also checks both sides of every split against all three paths and places norm boundary values of either sign at every position.

### Assembly audit scope

`audit.py` counts static instruction sites in each linked symbol via GNU `objdump -d`, including internal padding and guard failure paths. A vector stack site is an instruction with a vector or mask register and an explicit stack or frame pointer memory operand. This count includes local arrays and misses accesses through copied stack pointers. It cannot classify every such site as a compiler spill.

The separate Poseidon2 SIMD check also rejects stack pointer use, pushes, pops and calls.

All fourteen SIMD rounding symbols have fixed instruction sequences. The audit allows only listed register operations and unmasked vector memory operands at constant offsets from unchanged argument pointers. There are zero jumps, calls, indexed loads or stores in these bodies. The eight SIMD PolyVec symbols have public loop bounds and compiler stack guards.

The audit checks conditional jump sources, scalar memory operands and vector destinations. The indexed twiddle loads in eager ML-DSA advance by 16 coefficients per iteration. No SIMD PolyVec symbol gathers, scatters or uses a mask on memory. Scalar references and test drivers are outside this constant-time scope. These checks cover control flow and addressing on the measured build.

They provide no general microarchitectural leakage guarantee.

## Native measurement protocol

`bench.c` pins its only thread to one logical CPU and checks the CPU after every sample. It uses separate xorshift32 streams for canonical inputs (seed `0x520052`) and trial order (seed `0xd0052`). Before timing a group it compares every output word and applicable norm flag with the scalar path. The single-state check chains three permutations.

Each variant gets two warmup calls. A pilot doubles in length until it takes at least 100 µs. The driver chooses the nearest whole number of calls for a 2 ms target, with a minimum of one, and warms up once at that batch length. The 13 measured trials each use a fresh Fisher-Yates shuffle of the variants within each workload. Standalone MakeHint compares two SIMD schedules.

Power2Round, norm, Decompose and UseHint use identical SIMD arithmetic in both pipelines, so their standalone comparisons time that body once against scalar. The CSV records zero-based trial and call order, repetitions, total operations and raw counter deltas. No outliers are discarded.

Wall time uses `CLOCK_MONOTONIC_RAW` around an LFENCE-bracketed timestamp counter interval. A pinned per-thread Linux perf group measures user-mode core cycles and retired instructions around both clock reads. The driver rejects samples with unequal enabled and running times. Timestamp ticks and core cycles are separate quantities.

The timed region includes function dispatch, the repetition loop, input loads and output stores. Each call has a compiler fence. A volatile sink consumes a result after timing. Allocation, input generation, plan setup, validation and CSV output are outside the interval. Buffers are reused, and frequency, preemption and sibling activity are uncontrolled.

- **Single** feeds a complete output back as the next input through alternating buffers. Only one state is counted per call. The vector path broadcasts it to 16 lanes and extracts lane zero.
- **Batch** measures 4,096 independent states in groups of 16 with coordinate-major lanes.

It counts one operation per permutation.
- **Layer** reads adjacent eight-word child digests and writes the first eight output words per pair. Width 24 fills the final eight input words with zero. Packing and output placement are timed. The two layers count 2,048 and 32,768 parent hashes.
- **PolyVec** counts one complete matrix-vector product and all inverse transforms.

**Rounding** counts one 256-coefficient polynomial per pipeline or standalone call. The pipeline uses a public norm bound equal to its gamma parameter. Standalone norm uses 95,232. Standalone UseHint reads precomputed scalar MakeHint bits.

### Host and units

The driver ran on logical CPU 15. Its SMT sibling is CPU 7. The one-second selection sample recorded 30.7% activity on the selected thread. During the entire run the host reported CPU 15 at 99.9%, CPU 7 at 23.8%. These are aggregate busy fractions across all tasks on each thread. The median per-sample ratio of PMU running time to elapsed wall time across workloads ranged from 1.000 to 1.001.

The counters bracket the wall clock interval and can include a small extra cost. In 2 of 1,560 samples, PMU running time fell below 98% of wall time. All samples are included. Scheduling and turbo frequency can change the ratios. No verification ran alongside this timing pass.

The build used gcc (GCC) 16.2.1 20260810 with `-O3 -std=c11 -march=native -Wall -Wextra -Werror -Wpedantic -fPIC`. The CPU exposes AVX-512F, DQ, BW, VL, VNNI, IFMA and VBMI2. GPU visibility was empty. The driver SHA-256 is `51ee477c696ce31db9fb0303d3ac967556ccc8cd6bae84c70329b4139bead340`. `benchmarks/host.json` records the toolchain, CPU, microcode, affinity and hashes.

All 1,560 trial rows are in `benchmarks/raw.csv`.

For the 13 normalized measurements, Q1, median and Q3 use zero-based ranks 3, 6 and 9. IQR is Q3 minus Q1. Throughput in millions per second is 1,000 divided by median ns/op. CPU cycles and retired instructions are independent medians. The speedup is the comparator wall median divided by the last path's median. Fractions use the exact unrounded sample ratios. Their precision does not imply timing certainty.

`benchmarks/metrics.csv` includes rational values for all summaries and TSC ticks, and `benchmarks/ratios.csv` gives both exact ratios.

### Wall speedups

Bold entries are losses. The target is delayed for permutations, products and MakeHint, fast for the combined pipeline and AVX-512 for the shared standalone routines.

| Case | Workload | Comparator | Exact ratio | Speedup | vs scalar | IQR overlap |
|---|---|---|---:|---:|---:|---|
| BB16 | single | eager | 1603125/1568098 | 1.0223× | 0.7782× | no |
| BB16 | batch | eager | 2004365/1958224 | 1.0236× | 8.4961× | no |
| BB16 | 4k leaves | eager | 2104530/2065657 | 1.0188× | 8.0519× | no |
| BB16 | 64k leaves | eager | 5624577/5528312 | 1.0174× | 7.9932× | no |
| BB24/20 | single | eager | 323991248/317892815 | 1.0192× | 0.6105× | no |
| BB24/20 | batch | eager | 2181577/2134427 | 1.0221× | 9.9220× | no |
| BB24/20 | 4k leaves | eager | 2289506/2214445 | 1.0339× | 9.6641× | no |
| BB24/20 | 64k leaves | eager | 9059713/8828533 | 1.0262× | 9.5844× | no |
| KB16 | single | eager | 382949210/420855563 | **0.9099×** | 0.6133× | no |
| KB16 | batch | eager | 1872611/2049735 | **0.9136×** | 10.0818× | no |
| KB16 | 4k leaves | eager | 4810911/5285608 | **0.9102×** | 9.2430× | no |
| KB16 | 64k leaves | eager | 4188623/4551542 | **0.9203×** | 9.2631× | no |
| KB24 | single | eager | 297957793/326622294 | **0.9122×** | 0.7009× | no |
| KB24 | batch | eager | 4905098/5280117 | **0.9290×** | 11.3878× | yes |
| KB24 | 4k leaves | eager | 997417/1072882 | **0.9297×** | 10.7963× | no |
| KB24 | 64k leaves | eager | 6353977/6890216 | **0.9222×** | 10.8892× | no |
| M31-16 | single | eager | 761304563/802687149 | **0.9484×** | 0.8309× | no |
| M31-16 | batch | eager | 8733684/9226645 | **0.9466×** | 13.4895× | no |
| M31-16 | 4k leaves | eager | 17007608/17755983 | **0.9579×** | 12.1603× | no |
| M31-16 | 64k leaves | eager | 2031729/2068852 | **0.9821×** | 12.5217× | yes |
| M31-24 | single | eager | 28514528/29624375 | **0.9625×** | 0.9657× | no |
| M31-24 | batch | eager | 1070923/1112266 | **0.9628×** | 15.7276× | yes |
| M31-24 | 4k leaves | eager | 1929673/2002838 | **0.9635×** | 14.6877× | no |
| M31-24 | 64k leaves | eager | 6299603/6509850 | **0.9677×** | 15.0506× | no |
| BB24/21 | single | eager | 312770400/302398727 | 1.0343× | 0.6165× | no |
| BB24/21 | batch | eager | 2250168/2197523 | 1.0240× | 10.0138× | no |
| BB24/21 | 4k leaves | eager | 882336/847543 | 1.0411× | 9.7189× | no |
| BB24/21 | 64k leaves | eager | 1623281/1597229 | 1.0163× | 12.6834× | yes |
| ML-KEM-768 | PolyVec | eager | 170766093/110544421 | 1.5448× | 29.0707× | no |
| ML-KEM-1024 | PolyVec | eager | 2004049501/1236824925 | 1.6203× | 30.3524× | no |
| ML-DSA-65 | PolyVec | eager | 1190969325/685658522 | 1.7370× | 10.5361× | no |
| ML-DSA-87 | PolyVec | eager | 354257141/190046742 | 1.8641× | 10.9303× | no |
| g=95232 | pipeline | eager | 4101349481/3442189920 | 1.1915× | 27.0658× | no |
| g=261888 | pipeline | eager | 39040822520/32051860017 | 1.2181× | 33.6090× | no |
| both | Power2Round | scalar | 36642725726/1276400741 | 28.7079× | 28.7079× | no |
| both | PolyChkNorm | scalar | 223585197583/4563939636 | 48.9895× | 48.9895× | no |
| g=95232 | Decompose | scalar | 8604170497/683109007 | 12.5956× | 12.5956× | no |
| g=261888 | Decompose | scalar | 2558241727/143694752 | 17.8033× | 17.8033× | no |
| g=95232 | MakeHint | eager | 6170500225/6255128406 | **0.9865×** | 25.1829× | yes |
| g=261888 | MakeHint | eager | 39300021045/34862051372 | 1.1273× | 31.9980× | no |
| g=95232 | UseHint | scalar | 546917905/43494334 | 12.5745× | 12.5745× | no |
| g=261888 | UseHint | scalar | 3502319584/211720383 | 16.5422× | 16.5422× | no |

### Full Poseidon2 results

One operation means one useful permutation for single and batch, or one parent hash for a layer. The 4k and 64k labels mean 4,096 and 65,536 child digests. The compression convention is local and uses no domain tag. Protocols requiring other padding or domain separation need their own binding.

| Case | Workload | Path | ns/op | Q1 to Q3 | IQR | M op/s | cycles/op | inst/op |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BB16 | single | scalar | 2293.703 | 2213.891 to 2317.889 | 103.998 | 0.4360 | 7737.91 | 14329.30 |
| BB16 | single | eager | 3013.393 | 3006.065 to 3062.295 | 56.229 | 0.3319 | 10149.63 | 13436.36 |
| BB16 | single | delayed | 2947.553 | 2943.151 to 2957.838 | 14.687 | 0.3393 | 9938.16 | 13913.35 |
| BB16 | batch | scalar | 1353.941 | 1351.638 to 1387.262 | 35.624 | 0.7386 | 4712.39 | 14443.20 |
| BB16 | batch | eager | 163.116 | 162.602 to 163.612 | 1.010 | 6.1306 | 568.18 | 824.53 |
| BB16 | batch | delayed | 159.361 | 157.999 to 160.887 | 2.888 | 6.2751 | 550.26 | 854.35 |
| BB16 | 4k leaves | scalar | 1353.560 | 1339.708 to 1361.497 | 21.789 | 0.7388 | 4660.53 | 14309.14 |
| BB16 | 4k leaves | eager | 171.267 | 169.976 to 173.207 | 3.231 | 5.8388 | 590.89 | 829.55 |
| BB16 | 4k leaves | delayed | 168.104 | 167.609 to 168.951 | 1.342 | 5.9487 | 582.14 | 859.36 |
| BB16 | 64k leaves | scalar | 1348.539 | 1341.470 to 1374.234 | 32.764 | 0.7415 | 4694.34 | 14309.01 |
| BB16 | 64k leaves | eager | 171.648 | 170.828 to 172.850 | 2.022 | 5.8259 | 596.40 | 829.51 |
| BB16 | 64k leaves | delayed | 168.711 | 166.945 to 169.088 | 2.143 | 5.9273 | 585.23 | 859.32 |
| BB24/20 | single | scalar | 2559.129 | 2556.260 to 2569.933 | 13.672 | 0.3908 | 8902.39 | 30654.32 |
| BB24/20 | single | eager | 4272.544 | 4265.210 to 4296.921 | 31.711 | 0.2341 | 14852.43 | 22172.51 |
| BB24/20 | single | delayed | 4192.122 | 4177.445 to 4206.435 | 28.990 | 0.2385 | 14574.14 | 22612.50 |
| BB24/20 | batch | scalar | 2585.187 | 2545.133 to 2589.976 | 44.843 | 0.3868 | 8996.93 | 30832.20 |
| BB24/20 | batch | eager | 266.306 | 265.103 to 268.763 | 3.660 | 3.7551 | 926.27 | 1364.54 |
| BB24/20 | batch | delayed | 260.550 | 258.534 to 261.178 | 2.644 | 3.8380 | 906.41 | 1392.04 |
| BB24/20 | 4k leaves | scalar | 2612.367 | 2596.933 to 2633.664 | 36.731 | 0.3828 | 8932.24 | 30634.14 |
| BB24/20 | 4k leaves | eager | 279.481 | 277.289 to 284.440 | 7.151 | 3.5781 | 964.51 | 1372.37 |
| BB24/20 | 4k leaves | delayed | 270.318 | 268.036 to 274.062 | 6.025 | 3.6993 | 937.07 | 1399.87 |
| BB24/20 | 64k leaves | scalar | 2582.282 | 2567.692 to 2605.579 | 37.887 | 0.3873 | 8930.14 | 30634.01 |
| BB24/20 | 64k leaves | eager | 276.480 | 273.013 to 277.295 | 4.282 | 3.6169 | 962.92 | 1372.32 |
| BB24/20 | 64k leaves | delayed | 269.425 | 267.748 to 272.612 | 4.864 | 3.7116 | 933.96 | 1399.82 |
| KB16 | single | scalar | 1287.980 | 1284.279 to 1300.610 | 16.331 | 0.7764 | 4464.82 | 13902.15 |
| KB16 | single | eager | 1910.905 | 1889.134 to 1946.284 | 57.150 | 0.5233 | 6615.77 | 11120.23 |
| KB16 | single | delayed | 2100.057 | 2090.525 to 2143.745 | 53.221 | 0.4762 | 7273.27 | 12024.25 |
| KB16 | batch | scalar | 1261.294 | 1229.564 to 1265.588 | 36.025 | 0.7928 | 4521.94 | 14016.20 |
| KB16 | batch | eager | 114.295 | 112.629 to 115.921 | 3.292 | 8.7493 | 409.38 | 679.78 |
| KB16 | batch | delayed | 125.106 | 123.765 to 125.841 | 2.076 | 7.9932 | 450.75 | 736.28 |
| KB16 | 4k leaves | scalar | 1277.937 | 1271.575 to 1280.031 | 8.456 | 0.7825 | 4446.52 | 13882.14 |
| KB16 | 4k leaves | eager | 125.843 | 124.535 to 126.517 | 1.982 | 7.9464 | 440.22 | 684.79 |
| KB16 | 4k leaves | delayed | 138.261 | 137.543 to 138.797 | 1.254 | 7.2327 | 481.49 | 741.29 |
| KB16 | 64k leaves | scalar | 1286.661 | 1278.730 to 1289.908 | 11.177 | 0.7772 | 4451.65 | 13882.01 |
| KB16 | 64k leaves | eager | 127.827 | 120.784 to 128.490 | 7.706 | 7.8231 | 445.78 | 684.76 |
| KB16 | 64k leaves | delayed | 138.902 | 135.385 to 141.605 | 6.219 | 7.1993 | 485.55 | 741.26 |
| KB24 | single | scalar | 2347.447 | 2296.709 to 2354.777 | 58.068 | 0.4260 | 7966.24 | 29426.28 |
| KB24 | single | eager | 3055.225 | 3029.599 to 3120.448 | 90.849 | 0.3273 | 10510.90 | 17375.37 |
| KB24 | single | delayed | 3349.148 | 3270.488 to 3376.194 | 105.706 | 0.2986 | 11340.39 | 18448.40 |
| KB24 | batch | scalar | 2446.652 | 2346.184 to 2486.957 | 140.773 | 0.4087 | 8044.29 | 29604.20 |
| KB24 | batch | eager | 199.589 | 193.140 to 205.831 | 12.691 | 5.0103 | 655.93 | 1064.72 |
| KB24 | batch | delayed | 214.849 | 201.677 to 220.668 | 18.991 | 4.6544 | 708.04 | 1131.79 |
| KB24 | 4k leaves | scalar | 2262.335 | 2253.128 to 2292.273 | 39.145 | 0.4420 | 7972.17 | 29406.14 |
| KB24 | 4k leaves | eager | 194.808 | 191.917 to 197.096 | 5.178 | 5.1333 | 685.65 | 1072.55 |
| KB24 | 4k leaves | delayed | 209.547 | 205.757 to 211.798 | 6.040 | 4.7722 | 735.40 | 1139.61 |
| KB24 | 64k leaves | scalar | 2289.693 | 2263.808 to 2310.793 | 46.986 | 0.4367 | 8086.81 | 29406.01 |
| KB24 | 64k leaves | eager | 193.908 | 192.949 to 196.240 | 3.291 | 5.1571 | 687.40 | 1072.51 |
| KB24 | 64k leaves | delayed | 210.273 | 208.255 to 212.560 | 4.306 | 4.7557 | 740.91 | 1139.57 |
| M31-16 | single | scalar | 1488.837 | 1470.806 to 1495.218 | 24.412 | 0.6717 | 5228.62 | 16955.18 |
| M31-16 | single | eager | 1699.443 | 1675.114 to 1716.231 | 41.117 | 0.5884 | 5978.32 | 10284.20 |
| M31-16 | single | delayed | 1791.820 | 1773.404 to 1799.212 | 25.808 | 0.5581 | 6301.36 | 11308.21 |
| M31-16 | batch | scalar | 1519.317 | 1486.847 to 1533.906 | 47.058 | 0.6582 | 5295.66 | 17069.20 |
| M31-16 | batch | eager | 106.612 | 105.514 to 108.977 | 3.463 | 9.3798 | 371.75 | 627.53 |
| M31-16 | batch | delayed | 112.630 | 109.871 to 115.030 | 5.159 | 8.8786 | 391.60 | 691.53 |
| M31-16 | 4k leaves | scalar | 1464.282 | 1462.452 to 1500.870 | 38.418 | 0.6829 | 5229.69 | 16935.14 |
| M31-16 | 4k leaves | eager | 115.340 | 113.529 to 116.317 | 2.789 | 8.6700 | 405.17 | 632.54 |
| M31-16 | 4k leaves | delayed | 120.415 | 119.006 to 120.575 | 1.568 | 8.3046 | 419.98 | 696.54 |
| M31-16 | 64k leaves | scalar | 1581.152 | 1514.504 to 1605.791 | 91.288 | 0.6325 | 5238.08 | 16935.01 |
| M31-16 | 64k leaves | eager | 124.007 | 121.136 to 125.755 | 4.620 | 8.0641 | 406.37 | 632.51 |
| M31-16 | 64k leaves | delayed | 126.273 | 122.605 to 130.146 | 7.541 | 7.9194 | 425.98 | 696.51 |
| M31-24 | single | scalar | 2940.269 | 2925.255 to 2985.590 | 60.335 | 0.3401 | 9856.64 | 34747.36 |
| M31-24 | single | eager | 2930.578 | 2914.601 to 2954.268 | 39.666 | 0.3412 | 9812.49 | 17180.35 |
| M31-24 | single | delayed | 3044.643 | 3011.087 to 3086.939 | 75.853 | 0.3284 | 10175.82 | 18444.36 |
| M31-24 | batch | scalar | 2847.213 | 2697.353 to 2874.524 | 177.172 | 0.3512 | 9921.66 | 34925.20 |
| M31-24 | batch | eager | 174.304 | 167.152 to 177.786 | 10.634 | 5.7371 | 610.62 | 1052.53 |
| M31-24 | batch | delayed | 181.033 | 173.333 to 182.950 | 9.617 | 5.5239 | 635.89 | 1131.53 |
| M31-24 | 4k leaves | scalar | 2872.767 | 2847.250 to 2899.706 | 52.456 | 0.3481 | 9871.90 | 34727.14 |
| M31-24 | 4k leaves | eager | 188.445 | 186.927 to 189.659 | 2.732 | 5.3066 | 642.24 | 1060.36 |
| M31-24 | 4k leaves | delayed | 195.590 | 191.114 to 197.210 | 6.097 | 5.1127 | 664.42 | 1139.36 |
| M31-24 | 64k leaves | scalar | 2990.022 | 2881.751 to 3049.097 | 167.346 | 0.3344 | 9941.55 | 34727.01 |
| M31-24 | 64k leaves | eager | 192.249 | 190.367 to 195.004 | 4.637 | 5.2016 | 647.55 | 1060.32 |
| M31-24 | 64k leaves | delayed | 198.665 | 197.100 to 203.233 | 6.133 | 5.0336 | 670.62 | 1139.32 |
| BB24/21 | single | scalar | 2648.969 | 2616.090 to 2679.957 | 63.867 | 0.3775 | 9075.79 | 31290.32 |
| BB24/21 | single | eager | 4444.276 | 4356.715 to 4485.071 | 128.356 | 0.2250 | 15186.10 | 22508.52 |
| BB24/21 | single | delayed | 4296.901 | 4254.757 to 4350.649 | 95.893 | 0.2327 | 14723.97 | 22949.52 |
| BB24/21 | batch | scalar | 2686.237 | 2676.148 to 2705.760 | 29.612 | 0.3723 | 9176.68 | 31468.20 |
| BB24/21 | batch | eager | 274.679 | 271.784 to 277.993 | 6.210 | 3.6406 | 944.85 | 1385.54 |
| BB24/21 | batch | delayed | 268.252 | 265.137 to 269.948 | 4.811 | 3.7278 | 913.31 | 1413.11 |
| BB24/21 | 4k leaves | scalar | 2681.379 | 2649.933 to 2691.739 | 41.806 | 0.3729 | 9089.59 | 31270.14 |
| BB24/21 | 4k leaves | eager | 287.219 | 280.839 to 288.527 | 7.688 | 3.4817 | 975.71 | 1393.38 |
| BB24/21 | 4k leaves | delayed | 275.893 | 272.185 to 280.382 | 8.197 | 3.6246 | 946.23 | 1420.94 |
| BB24/21 | 64k leaves | scalar | 4327.646 | 2713.161 to 4443.527 | 1730.366 | 0.2311 | 13545.13 | 31270.01 |
| BB24/21 | 64k leaves | eager | 346.770 | 287.683 to 479.355 | 191.672 | 2.8838 | 1091.18 | 1393.32 |
| BB24/21 | 64k leaves | delayed | 341.205 | 284.434 to 478.213 | 193.780 | 2.9308 | 1067.31 | 1420.88 |

### Full PQC results

One operation means one complete PolyVec output or one 256-coefficient polynomial for the rounding functions.

| Case | Workload | Path | ns/op | Q1 to Q3 | IQR | M op/s | cycles/op | inst/op |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ML-KEM-768 | PolyVec | scalar | 20112.284 | 20047.884 to 20312.474 | 264.589 | 0.0497 | 61642.69 | 148783.59 |
| ML-KEM-768 | PolyVec | eager | 1068.738 | 1061.959 to 1071.590 | 9.631 | 0.9357 | 3279.10 | 4061.14 |
| ML-KEM-768 | PolyVec | delayed | 691.841 | 687.367 to 701.008 | 13.641 | 1.4454 | 2124.16 | 2763.09 |
| ML-KEM-1024 | PolyVec | scalar | 30059.221 | 29954.529 to 30669.662 | 715.132 | 0.0333 | 92032.68 | 218485.62 |
| ML-KEM-1024 | PolyVec | eager | 1604.668 | 1600.893 to 1618.685 | 17.792 | 0.6232 | 4923.53 | 6021.20 |
| ML-KEM-1024 | PolyVec | delayed | 990.341 | 976.135 to 1008.246 | 32.111 | 1.0098 | 3001.19 | 3873.12 |
| ML-DSA-65 | PolyVec | scalar | 35684.474 | 35450.579 to 36562.000 | 1111.421 | 0.0280 | 109301.09 | 262414.30 |
| ML-DSA-65 | PolyVec | eager | 5882.899 | 5797.506 to 5969.160 | 171.653 | 0.1700 | 17940.00 | 24824.75 |
| ML-DSA-65 | PolyVec | delayed | 3386.871 | 3312.221 to 3477.575 | 165.354 | 0.2953 | 10384.74 | 12742.39 |
| ML-DSA-87 | PolyVec | scalar | 54360.429 | 53990.286 to 55118.600 | 1128.314 | 0.0184 | 166448.77 | 397197.00 |
| ML-DSA-87 | PolyVec | eager | 9270.592 | 9248.549 to 9361.976 | 113.427 | 0.1079 | 28569.80 | 38420.19 |
| ML-DSA-87 | PolyVec | delayed | 4973.353 | 4946.757 to 5013.256 | 66.499 | 0.2011 | 15244.26 | 18523.66 |
| g=95232 | pipeline | scalar | 4020.806 | 4003.837 to 4045.686 | 41.849 | 0.2487 | 12366.16 | 28891.49 |
| g=95232 | pipeline | eager | 177.004 | 176.492 to 178.383 | 1.891 | 5.6496 | 544.66 | 782.02 |
| g=95232 | pipeline | fast | 148.557 | 148.185 to 149.650 | 1.465 | 6.7314 | 456.91 | 719.02 |
| g=261888 | pipeline | scalar | 4331.387 | 4323.744 to 4406.015 | 82.271 | 0.2309 | 13323.39 | 30295.52 |
| g=261888 | pipeline | eager | 156.977 | 156.260 to 160.013 | 3.753 | 6.3703 | 482.47 | 750.02 |
| g=261888 | pipeline | fast | 128.876 | 127.809 to 129.672 | 1.863 | 7.7594 | 394.25 | 655.01 |
| both | Power2Round | scalar | 654.386 | 652.435 to 665.134 | 12.700 | 1.5281 | 2009.67 | 5129.07 |
| both | Power2Round | avx512 | 22.795 | 22.757 to 23.131 | 0.374 | 43.8699 | 70.14 | 123.00 |
| both | PolyChkNorm | scalar | 812.947 | 807.501 to 814.703 | 7.202 | 1.2301 | 2498.19 | 5901.10 |
| both | PolyChkNorm | avx512 | 16.594 | 16.472 to 16.675 | 0.203 | 60.2616 | 51.03 | 81.00 |
| g=95232 | Decompose | scalar | 865.374 | 863.349 to 869.427 | 6.078 | 1.1556 | 2663.30 | 6661.10 |
| g=95232 | Decompose | avx512 | 68.704 | 68.215 to 69.032 | 0.816 | 14.5551 | 210.40 | 289.01 |
| g=261888 | Decompose | scalar | 1081.658 | 1078.468 to 1085.014 | 6.545 | 0.9245 | 3334.25 | 7653.13 |
| g=261888 | Decompose | avx512 | 60.756 | 60.650 to 61.018 | 0.368 | 16.4593 | 187.07 | 288.01 |
| g=95232 | MakeHint | scalar | 2290.981 | 2286.655 to 2299.236 | 12.581 | 0.4365 | 7037.04 | 16139.27 |
| g=95232 | MakeHint | eager | 89.743 | 88.756 to 91.135 | 2.379 | 11.1430 | 276.18 | 323.01 |
| g=95232 | MakeHint | delayed | 90.974 | 90.715 to 92.295 | 1.580 | 10.9922 | 279.42 | 389.01 |
| g=261888 | MakeHint | scalar | 2629.968 | 2620.820 to 2649.711 | 28.891 | 0.3802 | 8078.93 | 18187.31 |
| g=261888 | MakeHint | eager | 92.655 | 92.287 to 93.522 | 1.235 | 10.7928 | 283.94 | 384.01 |
| g=261888 | MakeHint | delayed | 82.192 | 80.993 to 82.729 | 1.735 | 12.1667 | 252.73 | 388.01 |
| g=95232 | UseHint | scalar | 1204.495 | 1200.251 to 1208.845 | 8.594 | 0.8302 | 3699.23 | 10008.15 |
| g=95232 | UseHint | avx512 | 95.789 | 95.656 to 96.514 | 0.858 | 10.4396 | 294.70 | 419.01 |
| g=261888 | UseHint | scalar | 1237.495 | 1228.866 to 1257.646 | 28.780 | 0.8081 | 3799.19 | 9864.15 |
| g=261888 | UseHint | avx512 | 74.808 | 73.918 to 75.393 | 1.475 | 13.3675 | 229.06 | 355.01 |

### Register and loop audit

`loop_counts.py` checks the exact input and output register sequence, loop trip counts, branch destinations and memory operands. The only memory reads inside the three permutation loops are broadcasts from the constant tables. Each coordinate is loaded once and written once per 16 messages. The fixed cost includes setup, the initial matrix, any field conversions and the return.

For each kernel, multiplying the full body by eight and the partial body by the profile's partial count, then adding the fixed cost, gives the instruction count per batch of 16. The separate hardware instruction measurements include wrapper overhead.

| Symbol | Loads | Stores | Fixed | Full body | Partial body | Instructions per 16 |
|---|---:|---:|---:|---:|---:|---:|
| `bb16_eager` | 16 | 16 | 743 | 1165 | 240 | 13183 |
| `bb16_delayed` | 16 | 16 | 931 | 1193 | 245 | 13660 |
| `bb24_eager` | 24 | 24 | 1111 | 1749 | 336 | 21823 |
| `bb24_delayed` | 24 | 24 | 1371 | 1769 | 337 | 22263 |
| `kb16_eager` | 16 | 16 | 743 | 733 | 213 | 10867 |
| `kb16_delayed` | 16 | 16 | 931 | 825 | 212 | 11771 |
| `kb24_eager` | 24 | 24 | 1111 | 1101 | 309 | 17026 |
| `kb24_delayed` | 24 | 24 | 1371 | 1217 | 304 | 18099 |
| `m31_16_eager` | 16 | 16 | 291 | 892 | 186 | 10031 |
| `m31_16_delayed` | 16 | 16 | 461 | 997 | 187 | 11055 |
| `m31_24_eager` | 24 | 24 | 435 | 1340 | 258 | 16831 |
| `m31_24_delayed` | 24 | 24 | 669 | 1477 | 255 | 18095 |
| `bb24_p3_eager` | 24 | 24 | 1111 | 1749 | 336 | 22159 |
| `bb24_p3_delayed` | 24 | 24 | 1371 | 1769 | 337 | 22600 |

### Static assembly counts

The columns count instruction sites, including loops once. Jcc counts conditional jumps. The detailed CSV includes indexed and masked memory sites. In the permutation bodies the three jumps repeat the public initial, internal and final rounds. The layer wrapper gathers and scatters at public offsets. Its vector stack count includes the packing buffer.

| Symbol | Instructions | Vector stack | Calls | Jcc | JMP | Gather | Scatter |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bb16_scalar` | 2045 | 2 | 1 | 4 | 3 | 0 | 0 |
| `bb16_eager` | 3313 | 0 | 0 | 3 | 0 | 0 | 0 |
| `bb16_delayed` | 3562 | 0 | 0 | 3 | 0 | 0 | 0 |
| `bb24_scalar` | 925 | 3 | 1 | 9 | 7 | 0 | 0 |
| `bb24_eager` | 4945 | 0 | 0 | 3 | 0 | 0 | 0 |
| `bb24_delayed` | 5246 | 0 | 0 | 3 | 0 | 0 | 0 |
| `kb16_scalar` | 1819 | 2 | 1 | 4 | 2 | 0 | 0 |
| `kb16_eager` | 2422 | 0 | 0 | 3 | 0 | 0 | 0 |
| `kb16_delayed` | 2793 | 0 | 0 | 3 | 0 | 0 | 0 |
| `kb24_scalar` | 1060 | 3 | 1 | 9 | 7 | 0 | 0 |
| `kb24_eager` | 3622 | 0 | 0 | 3 | 0 | 0 | 0 |
| `kb24_delayed` | 4109 | 0 | 0 | 3 | 0 | 0 | 0 |
| `m31_16_scalar` | 2418 | 2 | 1 | 4 | 2 | 0 | 0 |
| `m31_16_eager` | 2261 | 0 | 0 | 3 | 0 | 0 | 0 |
| `m31_16_delayed` | 2642 | 0 | 0 | 3 | 0 | 0 | 0 |
| `m31_24_scalar` | 1197 | 3 | 1 | 9 | 7 | 0 | 0 |
| `m31_24_eager` | 3373 | 0 | 0 | 3 | 0 | 0 | 0 |
| `m31_24_delayed` | 3878 | 0 | 0 | 3 | 0 | 0 | 0 |
| `bb24_p3_scalar` | 926 | 3 | 1 | 9 | 7 | 0 | 0 |
| `bb24_p3_eager` | 4945 | 0 | 0 | 3 | 0 | 0 | 0 |
| `bb24_p3_delayed` | 5246 | 0 | 0 | 3 | 0 | 0 | 0 |
| `pose_single` | 77 | 0 | 2 | 7 | 1 | 0 | 0 |
| `pose_batch` | 246 | 0 | 4 | 23 | 4 | 0 | 0 |
| `pose_layer` | 167 | 28 | 4 | 7 | 2 | 16 | 8 |
| `poly_kem3_scalar` | 261 | 0 | 1 | 7 | 0 | 0 | 0 |
| `poly_kem3_eager` | 825 | 8 | 1 | 4 | 0 | 0 | 0 |
| `poly_kem3_delayed` | 612 | 8 | 1 | 4 | 0 | 0 | 0 |
| `poly_kem4_scalar` | 235 | 0 | 1 | 7 | 0 | 0 | 0 |
| `poly_kem4_eager` | 861 | 8 | 1 | 4 | 0 | 0 | 0 |
| `poly_kem4_delayed` | 635 | 8 | 1 | 4 | 0 | 0 | 0 |
| `poly_dsa65_scalar` | 158 | 0 | 1 | 8 | 1 | 0 | 0 |
| `poly_dsa65_eager` | 1086 | 32 | 1 | 8 | 0 | 0 | 0 |
| `poly_dsa65_delayed` | 1192 | 32 | 1 | 4 | 0 | 0 | 0 |
| `poly_dsa87_scalar` | 162 | 0 | 1 | 8 | 0 | 0 | 0 |
| `poly_dsa87_eager` | 1124 | 32 | 1 | 8 | 0 | 0 | 0 |
| `poly_dsa87_delayed` | 1208 | 32 | 1 | 4 | 0 | 0 | 0 |
| `round_power2` | 117 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round_norm` | 74 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round44_decompose` | 283 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round44_makehint` | 382 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round44_makehint_eager` | 316 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round44_usehint` | 412 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round44_eager` | 773 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round44_fast` | 710 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round16_decompose` | 282 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round16_makehint` | 381 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round16_makehint_eager` | 377 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round16_usehint` | 348 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round16_eager` | 741 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round16_fast` | 646 | 0 | 0 | 0 | 0 | 0 | 0 |
| `round_power2_scalar` | 23 | 0 | 0 | 1 | 0 | 0 | 0 |
| `round_norm_scalar` | 29 | 0 | 0 | 1 | 0 | 0 | 0 |
| `round44_decompose_scalar` | 37 | 0 | 0 | 3 | 0 | 0 | 0 |
| `round44_makehint_scalar` | 67 | 0 | 0 | 1 | 0 | 0 | 0 |
| `round44_usehint_scalar` | 69 | 0 | 0 | 7 | 4 | 0 | 0 |
| `round16_decompose_scalar` | 41 | 0 | 0 | 3 | 0 | 0 | 0 |
| `round16_makehint_scalar` | 75 | 0 | 0 | 1 | 0 | 0 | 0 |
| `round16_usehint_scalar` | 70 | 0 | 0 | 7 | 4 | 0 | 0 |
| `round44_scalar` | 138 | 0 | 0 | 3 | 2 | 0 | 0 |
| `round16_scalar` | 145 | 0 | 0 | 3 | 2 | 0 | 0 |

## Reproduction

Run `./build_and_bench.sh` on compatible Linux hardware with user-mode PMU access. The script rebuilds the C objects, compares the three verification modes, audits the linked library, records a new timing pass, renders this report and updates the manifest. See `STAGING.md` for individual checks and artifact boundaries.
