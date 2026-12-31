## ML-DSA rounding and hints

[FIPS 204 §7.4, Algorithms 35 through 40](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf#page=50) define Power2Round, Decompose, HighBits, LowBits, MakeHint and UseHint. The separate norm helper returns one if any centered magnitude reaches or exceeds a public bound. Both SIMD pipelines read canonical polynomials $r,z$ and write six polynomials per call, covering both splits, MakeHint and UseHint with the computed hint. They also return the norm flag. This combines arithmetic used at different protocol stages into one benchmark.

Let $g=\gamma_2$, $\alpha=2g$ and $m=(q-1)/\alpha$. Power2Round adds 4,095 before shifting by 13, keeping the positive tie. Decompose forms $x=\lfloor(r+g-1)/2^s\rfloor$, then $T=\lfloor xc/2^b\rfloor$. The verifier checks every possible $x$ against division by $\alpha/2^s$. At $T=m$ the high part wraps to zero and the low part $r-T\alpha$ decreases by one. All intermediates fit signed 32 bits.

| $m$ | $g$ | $s$ | $c$ | $b$ | Max $x$ | Max $xc$ |
|---:|---:|---:|---:|---:|---:|---:|
| 44 | 95,232 | 11 | 2,819 | 18 | 4,138 | 11,665,022 |
| 16 | 261,888 | 9 | 16,401 | 24 | 16,879 | 276,832,479 |

**N0** includes [Dilithium's low-part overflow test](https://github.com/pq-crystals/dilithium/blob/master/ref/rounding.c#L50-L65). **N1** here covers the local AVX-512 schedules and their verification. Eager computes HighBits again on $(r+z)\bmod q$. The fused schedule uses $r=H\alpha+L\pmod q$. The bin for $H$ has low endpoints $a=-g+[H\ne0]$ and $g$. For any canonical $z$, $u=L+z$ lies in $[a,g+q-1]$. In this range only the gap between $[a,g]$ and $[q+a,q+g]$ changes the high bits. Two comparisons therefore give MakeHint exactly as $g<u\le q-g-[H=0]$, avoiding a modular reduction and second quotient. UseHint changes $H$ by the signed hint modulo $m$, with positive step only when $L>0$.

**Coverage.** For each $g$, the native sweep covers all 8,380,417 residues, both UseHint bits, and nine MakeHint tests per residue. The latter include a permutation of every $z$, four fixed offsets and both sides of both gap boundaries. Separately, Python partitions the shifted low part at every bin and comparison boundary. The 2,025 and 289 constant-decision intervals prove the MakeHint identity for all 70,231,389,093,889 ordered pairs per parameter. The native sweep does not enumerate that Cartesian product. Python also checks both sides of every split against all three paths and places norm boundary values of either sign at every position.

### Assembly audit scope

`audit.py` counts static instruction sites in each linked symbol via GNU `objdump -d`, including internal padding and guard failure paths. A vector stack site is an instruction with a vector or mask register and an explicit stack or frame pointer memory operand. This count includes local arrays and misses accesses through copied stack pointers. It cannot classify every such site as a compiler spill. The separate Poseidon2 SIMD check also rejects stack pointer use, pushes, pops and calls.

All fourteen SIMD rounding symbols have fixed instruction sequences. The audit allows only listed register operations and unmasked vector memory operands at constant offsets from unchanged argument pointers. There are zero jumps, calls, indexed loads or stores in these bodies. The eight SIMD PolyVec symbols have public loop bounds and compiler stack guards. The audit checks conditional jump sources, scalar memory operands and vector destinations. The indexed twiddle loads in eager ML-DSA advance by 16 coefficients per iteration. No SIMD PolyVec symbol gathers, scatters or uses a mask on memory. Scalar references and test drivers are outside this constant-time scope. These checks cover control flow and addressing on the measured build. They provide no general microarchitectural leakage guarantee.
