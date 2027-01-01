# Split algebraic orders: CPU residue arithmetic and archived INT8 tile measurements

This study supplies exact CPU residue-arithmetic oracles for split algebraic orders and an archived RTX 3080 Laptop GPU (SM_86) experiment. The archive reports raw single-channel INT8 tile checks and separate small, single-modulus algebra checks. Neither is a timed wide-integer exact algebra product.

A residue number system (RNS) replaces wide integer arithmetic with independent modular channels modulo small pairwise coprime integers. Splitting an algebra modulo each prime turns structured hypercomplex products into ordinary real matrix multiplications.

## Files

| File | Role |
| --- | --- |
| `algebraic_order_rns_engine.py` | Pure-stdlib CPU RNS engine and exactness oracle across Gaussian, Eisenstein, Hurwitz, `Cl(2,0)`, `Cl(3,0)`, `Cl(1,3)`, `Cl(0,6)`, and separate `Zorn-E8` mod 256 checks (CPU `N=4` at target widths 64, 128, 180, and 256 bits; wider primes used in some cases; 0 integer discrepancies) |
| `zorn_e8_rns_engine.py` | Pure-stdlib Coxeter `E_8` integral octonion engine: 53/53 odd-prime Zorn split, `p=2` isomorphism `O_{E8}/(2) ~= Zorn(F_2)`, Artin-Hensel-Peirce lift to `256`, `65536`, and `2^32`, and 8-GEMM `4K` schedule (signed INT32 exact bound `K <= 32767` for mod 256) |
| `bench_sm86_rns_tc.py` | Guarded SM_86 `torch._int_mm` benchmark with child-process 0 B VRAM teardown check |
| `RECEIPT_GPU.json` | Recorded SM_86 exactness and timing receipt (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`, 0 discrepancies, 0 B teardown) |
| `verify_receipt_gpu.py` | Offline standard-library verifier for `RECEIPT_GPU.json` and `bench_sm86_rns_tc.py` |
| `SHA256SUMS.txt` | SHA-256 digests for all study files |

## Channel counts and Brauer-Wall splitting

At 180 bits (`need = 2^189 + 2^169`), the Gaussian (`Z[i]`) plan uses 20 split moduli and 6 inert moduli for 58 channels against 100 naive real channels (`50/29`), a minimum over prefix lengths of the two shipped greedy descending tables, not an established global optimum. Eisenstein (`Z[w]`) achieves 57 channels (21 split, 5 inert), with channel counts `27/38/57/66` versus Gaussian `28/39/58/68` across `90/128/180/204` bits.

Hurwitz, Cl(2,0), Cl(1,3) and Cl(0,6) split over odd primes; Cl(3,0) instead requires primes congruent to 1 mod 4 for its displayed split. The product of the 53 odd primes up to 251 has log2 capacity 333.88 bits versus 66.00 bits for the 10 split primes of `Z[zeta_8]`, a 5.06x ratio of logarithmic capacities. The 4/1 MAC count comparison applies to Cl(1,3), not every order:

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

The shipped Gaussian and Eisenstein composite-modulus plans count channels; they are not executed as a matrix product. The CPU wide-integer oracle uses ordinary Python integers and permits primes up to 4000. Gaussian and Cl(3,0) use primes up to 281 at 180 bits (four above 251), and up to 397 at 256 bits (13 above 251). Eisenstein uses up to 283 (three above 251) and 397 (12 above 251). Those primes do not fit centered signed INT8. For the four other tested orders the selected primes stay below 251 through 256 bits, but the products still run on CPU, not INT8 hardware.

## 2-adic ramification: Hurwitz D4 vs Coxeter E8

At `p = 2`, the Hurwitz quaternion order `O_{D4}/(2)` (order 16) is ramified and carries a 4-element nilpotent radical of index 2 whose quotient is `F_4`. In contrast, Coxeter's integral `E_8` octonion order `O_{E8}` stays unramified at `p = 2`: `O_{E8}/(2) ~= Zorn(F_2)` is simple with polar rank 8, 136 norm-zero elements (Arf invariant 0), 63 nonzero square-zero elements, 74 idempotents, and zero proper ideals.

Iterating the quadratic Artin-Hensel polynomial `e <- 3e^2 - 2e^3`, which satisfies `(3e^2 - 2e^3)^2 - (3e^2 - 2e^3) = (e^2 - e)^2 (4(e^2 - e) - 3)`, lifts all 74 mod-2 idempotents to moduli `256`, `65536`, and `2^32`. The resulting Peirce frames match all 64 Zorn basis products with zero failures, allowing mod-256 octonion matrix multiplication via `& 0xFF` without modular division.

## Dual silicon conservation laws

Commutative cyclotomic or NTT splitting obeys `S_NTT * delta = 1`: an `S`-fold split cuts Chebotarev prime density to `delta = 1/S`, shrinking the single-digit INT8 CRT range.

For the orders admitting a full split over all odd primes (not Cl(3,0)), Artin-Wedderburn splitting preserves density `delta = 1` and trades single-block inner width instead: packing into `M_r(F_p)` grows the GEMM inner dimension by `r`, giving `S_AW * (K_max / K_1) = 1` with `K_max = floor((2^31 - 1) / (r * m_max^2))`. For odd moduli, centered residues can give about four times the accumulator headroom of unsigned residues. The exact signed INT32 bounds for a four-term fused dot are `floor((2^31 - 1)/(4*127^2)) = 33286` at radius 127 and `floor((2^31 - 1)/(4*128^2)) = 32767` at radius 128. Mod-256 signed bytes include -128, so 32767 is the applicable no-overflow bound.

## SM_86 GPU receipt (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

Every timing row below comes from the archived receipt on an NVIDIA GeForce RTX 3080 Laptop GPU (compute capability 8.6, TF32 disabled; largest recorded accumulator bound 117,964,800 < 2^31). Software/driver versions and timing spread were not recorded.

* The 15 rows time raw single-channel tile GEMMs or Zorn term GEMMs at N=256, 512 and 1024, not full algebra products. They report zero integer discrepancies versus CPU float64 products, not modular mismatches; the separate Zorn low-byte spot compares two CPU calculations, not GPU output.
* Five separate, untimed single-modulus algebra checks report zero integer and modular mismatches: N=16, p=241, coefficients bounded by 12 for four non-Zorn cases, and N=32, mod 256, for Zorn. Encoding and decoding use CPU Python; no CRT reconstruction is checked on GPU. The archive reports 0 B VRAM teardown (2 MiB before and after, no compute apps after exit).
* The reduced FP32 and FP64 columns use the corresponding tile schedule, but both INT8 operands are cast inside the timed region (including conversion and allocation costs); the INT8 schedule requires no such casts. These are not cast-free GEMM baselines. The reduced FP32/INT8 ratios combine cast overhead with GEMM time, and the separate contributions were not recorded. Naive FP32 times separate launches on unrelated random real matrices with no recombination. No column times a bit-exact end-to-end product. MAC-count ratios are arithmetic counts, not throughput.

| Order | N | INT8 ms | Reduced FP32 ms | Reduced FP64 ms | Reduced FP32 / INT8 | Naive FP32 ms | Naive FP32 / INT8 | MAC-count ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hurwitz | 256 | 0.0220 | 0.0611 | 1.6415 | 2.78x | 0.2897 | 13.1876x | 2/1 |
| hurwitz | 512 | 0.1058 | 0.2928 | 10.9819 | 2.77x | 0.7608 | 7.1931x | 2/1 |
| hurwitz | 1024 | 0.6692 | 2.0091 | 85.1123 | 3.00x | 3.3188 | 4.9594x | 2/1 |
| cl30 | 256 | 0.0967 | 0.1324 | 3.3987 | 1.37x | 0.9144 | 9.4541x | 4/1 |
| cl30 | 512 | 0.1602 | 0.5068 | 16.6794 | 3.16x | 9.4710 | 59.1368x | 4/1 |
| cl30 | 1024 | 1.3309 | 4.2490 | 127.8981 | 3.19x | 13.9039 | 10.4471x | 4/1 |
| cl06 | 256 | 0.6718 | 2.0149 | 78.5946 | 3.00x | 65.1069 | 96.9075x | 8/1 |
| cl06 | 512 | 5.3711 | 17.3343 | 496.7803 | 3.23x | 202.3526 | 37.6744x | 8/1 |
| cl06 | 1024 | 54.5853 | 105.6024 | 3922.7075 | 1.93x | 1333.7180 | 24.4336x | 8/1 |
| cl13 | 256 | 0.1009 | 0.2958 | 11.0659 | 2.93x | 4.2875 | 42.5076x | 4/1 |
| cl13 | 512 | 0.6938 | 2.0079 | 67.0899 | 2.89x | 9.8099 | 14.1402x | 4/1 |
| cl13 | 1024 | 5.6535 | 17.3679 | 493.1052 | 3.07x | 68.6449 | 12.1420x | 4/1 |
| e8_zorn_mod256 | 256 | 0.7489 | 2.3110 | 8.5985 | 3.09x | 1.4961 | 1.9977x | 2/1 |
| e8_zorn_mod256 | 512 | 0.9066 | 1.8685 | 48.9216 | 2.06x | 3.1386 | 3.4621x | 2/1 |
| e8_zorn_mod256 | 1024 | 3.1816 | 9.7217 | 256.2581 | 3.06x | 13.7093 | 4.3090x | 2/1 |

The archived basis-transform measurements time only one operand encode and one decode (Cl(0,6): 1.9019 ms, Cl(1,3): 1.4060 ms at N=1024); they omit the second encode and modular reduction. The archived Zorn fused timing at N=1024 is 3.1466 ms (26 launches), also a term schedule rather than a complete product.

The offline receipt verifier checks consistency of archived fields, not actual measurements. The exhaustive compiler DP script is not shipped; optimality over all moduli is not established. A controlled comparison of complete, exact products remains follow-up #128.

## Run

```bash
python3 -I -B algebraic_order_rns_engine.py
python3 -I -B zorn_e8_rns_engine.py
python3 -I -B verify_receipt_gpu.py
sha256sum -c SHA256SUMS.txt
```

Each offline Python command produces byte-identical stdout with zero stderr across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`. The archived receipt is immutable evidence for this study. A live rerun on an idle capability-8.6 GPU with PyTorch installed should use a separate scratch copy of the study: `python3 -I -B bench_sm86_rns_tc.py` overwrites that copy of RECEIPT_GPU.json. Do not overwrite the committed archive or its manifest. No live rerun was performed for this revision.
