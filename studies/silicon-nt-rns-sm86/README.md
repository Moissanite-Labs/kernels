# Split algebraic orders for exact INT8 tensor-core RNS arithmetic

This study implements exact integer matrix multiplication over split algebraic orders on signed 8-bit hardware. It maps quaternion, Clifford, and integral octonion matrix products onto real modular GEMMs with zero rounding error and verifies five algebras live on an RTX 3080 Laptop GPU (SM_86).

A residue number system (RNS) replaces wide integer arithmetic with independent modular channels modulo small pairwise coprime integers. Splitting an algebra modulo each prime turns structured hypercomplex products into ordinary real matrix multiplications.

## Files

| File | Role |
| --- | --- |
| `algebraic_order_rns_engine.py` | Pure-stdlib CPU RNS engine and exactness oracle across Gaussian, Eisenstein, Hurwitz, `Cl(2,0)`, `Cl(3,0)`, `Cl(1,3)`, `Cl(0,6)`, and `Zorn-E8` mod 256 (`N=4` at 64, 128, 180, and 256 bits; 0 integer discrepancies) |
| `zorn_e8_rns_engine.py` | Pure-stdlib Coxeter `E_8` integral octonion engine: 53/53 odd-prime Zorn split, `p=2` isomorphism `O_{E8}/(2) ~= Zorn(F_2)`, Artin-Hensel-Peirce lift to `256`, `65536`, and `2^32`, and 8-GEMM `4K` schedule (`K <= 33286` signed) |
| `bench_sm86_rns_tc.py` | Guarded SM_86 `torch._int_mm` benchmark with child-process 0 B VRAM teardown check |
| `RECEIPT_GPU.json` | Recorded SM_86 exactness and timing receipt (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`, 0 discrepancies, 0 B teardown) |
| `verify_receipt_gpu.py` | Offline standard-library verifier for `RECEIPT_GPU.json` and `bench_sm86_rns_tc.py` |
| `SHA256SUMS.txt` | SHA-256 digests for all study files |

## Channel counts and Brauer-Wall splitting

At 180 bits (`need = 2^189 + 2^169`), the Gaussian (`Z[i]`) plan uses 20 split moduli and 6 inert moduli for 58 channels against 100 naive real channels (`50/29`), which is optimal by dynamic programming over pairwise coprime moduli up to 256. Eisenstein (`Z[w]`) achieves 57 channels (21 split, 5 inert), with channel counts `27/38/57/66` versus Gaussian `28/39/58/68` across `90/128/180/204` bits.

Noncommutative Brauer-Wall orders split at Chebotarev density 1 across all 53 odd primes up to 251 (333.88 floor bits versus 66.00 bits for the 10 split primes of `Z[zeta_8]`, a 5.06x INT8 range advantage at the same 4x MAC collapse):

| Order | Split matrix algebra | Odd-prime pool | Naive vs split MACs | Exact collapse |
| --- | --- | --- | --- | --- |
| Gaussian `Z[i]`, Eisenstein `Z[w]` | `F_p x F_p` | `1 mod 4` / `1 mod 3` | `4 N^3 -> 2 N^3` | `2/1` |
| Hurwitz `O_{D4}`, `Cl(2,0)` | `M_2(F_p)` | all odd primes | `16 N^3 -> 8 N^3` | `2/1` |
| `Cl(3,0)` | `M_2(F_p) x M_2(F_p)` | `1 mod 4` | `64 N^3 -> 16 N^3` | `4/1` |
| Dirac `Cl(1,3)` | `M_4(F_p)` | all odd primes (40/40 odd coprime) | `256 N^3 -> 64 N^3` | `4/1` |
| `Cl(0,6)` | `M_8(Z)` (`det = 2^96`) | all odd primes (witness-free) | `4096 N^3 -> 512 N^3` | `8/1` |
| `Cl(0,8)` (counted only) | `M_16(Z)` | all odd primes (counted) | `65536 N^3 -> 4096 N^3` | `16/1` |
| Coxeter `O_{E8}` mod 256 | `Zorn(Z/256Z)` | `2^k` (low-byte mask) | `64 N^3 -> 32 N^3` | `2/1` |

Two witness-free odd-prime companions in the same Brauer-Wall family are `Cl(2,1) ~= M_2(Z[1/2]) x M_2(Z[1/2])` (`det = 2^8`, `4/1` on all odd primes) and Majorana `Cl(3,1) ~= M_4(Z[1/2])` (`det = 2^16`, `4/1` on all odd primes); they are noted as algebraic companions and are not timed in `RECEIPT_GPU.json`.

## 2-adic ramification: Hurwitz D4 vs Coxeter E8

At `p = 2`, the Hurwitz quaternion order `O_{D4}/(2)` (order 16) is ramified and carries a 4-element nilpotent radical of index 2 whose quotient is `F_4`. In contrast, Coxeter's integral `E_8` octonion order `O_{E8}` stays unramified at `p = 2`: `O_{E8}/(2) ~= Zorn(F_2)` is simple with polar rank 8, 136 norm-zero elements (Arf invariant 0), 63 nonzero square-zero elements, 74 idempotents, and zero proper ideals.

Iterating the quadratic Artin-Hensel polynomial `e <- 3e^2 - 2e^3`, which satisfies `(3e^2 - 2e^3)^2 - (3e^2 - 2e^3) = (e^2 - e)^2 (4(e^2 - e) - 3)`, lifts all 74 mod-2 idempotents to moduli `256`, `65536`, and `2^32`. The resulting Peirce frames match all 64 Zorn basis products with zero failures, allowing mod-256 octonion matrix multiplication via `& 0xFF` without modular division.

## Dual silicon conservation laws

Commutative cyclotomic or NTT splitting obeys `S_NTT * delta = 1`: an `S`-fold split cuts Chebotarev prime density to `delta = 1/S`, shrinking the single-digit INT8 CRT range.

Noncommutative Artin-Wedderburn splitting preserves density `delta = 1` across odd primes and trades single-block inner width instead: packing into `M_r(F_p)` grows the GEMM inner dimension by `r`, giving `S_AW * (K_max / K_1) = 1` with `K_max = floor((2^31 - 1) / (r * m_max^2))`. Using signed centered residues `[-p/2, p/2]` restores 4x accumulator headroom over unsigned `[0, p-1]`.

## SM_86 GPU receipt (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

Every timing row below comes from `RECEIPT_GPU.json` on an NVIDIA GeForce RTX 3080 Laptop GPU (compute capability 8.6, `allow_tf32 = False`, entry cap 120, largest accumulator `117,964,800 < 2^31`).

All 15 GEMM rows and all 5 end-to-end encode/GEMM/decode checks (`N = 16, p = 241`; `Zorn-E8` at `N = 32`, mod 256) reported `0` integer discrepancies and `0` modular mismatches, with `0 B` VRAM teardown (`2 MiB -> 2 MiB`, `0` compute apps remaining).

| Order | `N` | INT8 ms | Naive FP32 ms | Naive FP32 / INT8 | Exact MAC collapse | Basis / fused note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Hurwitz | 1024 | 0.6692 | 3.3188 | 4.9594x | 2/1 | |
| `Cl(3,0)` | 1024 | 1.3309 | 13.9039 | 10.4471x | 4/1 | |
| `Cl(0,6)` | 1024 | 54.5853 | 1333.7180 | 24.4336x | 8/1 | basis 1.9019 ms |
| `Cl(1,3)` | 1024 | 5.6535 | 68.6449 | 12.1420x | 4/1 | basis 1.4060 ms |
| `Zorn-E8` mod 256 | 1024 | 3.1816 | 13.7093 | 4.3090x | 2/1 | fused 3.1466 ms (26 launches) |

Wall-clock ratios against naive FP32 combine launch overhead, INT8 versus FP32 throughput, and algebraic collapse; exact algorithmic savings are the `Exact MAC collapse` column. A separate exhaustive compiler DP script was omitted from this study because its full sweep exceeded the 15-second offline self-test cap.

## Run

```bash
python3 -I -B algebraic_order_rns_engine.py
python3 -I -B zorn_e8_rns_engine.py
python3 -I -B verify_receipt_gpu.py
sha256sum -c SHA256SUMS.txt
```

Each offline Python command produces byte-identical stdout with zero stderr across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`. To re-run the live SM_86 benchmark on a capability-8.6 GPU with PyTorch installed, run `python3 -I -B bench_sm86_rns_tc.py` on an idle GPU.
