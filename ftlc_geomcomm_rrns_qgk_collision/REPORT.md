# Cross-Domain Kernel, Wave-Model & Geometric-Communication Collision Report

- **Regime:** CPU-ONLY, ZERO GPU, `WEIGHTS=0`, zero upstream posts, read-only primary-source excavation
- **Verifier:** [`verify_ftlc_geomcomm_qgk_collision.py`](verify_ftlc_geomcomm_qgk_collision.py) (`791` lines, SHA-256 `4fec32c03afe490f8267cc83411e27208f0093ca12d8ea9385fe8797cb248eae`, pure stdlib, `0` bare `assert`s, `0` host-path leaks)
- **Verification Status:** `6/6 PASS`, `7/7 TRAPS`, `0 B` stderr, 3-mode byte-identical stdout (`-I -B`, `-I -O -B`, `-I -B -W error`, stdout SHA-256 `d099bbc6fcc7f8f7de5a518633894c8c0dd2c4c639396a6ab0257f0a0297c5f9`, payload SHA-256-12 `8d84acdfedf8`)

---

## 1. Honest Primary-Source Excavation (Anti-Confabulation & Zero-Dup Audit)

| Source | Primary-Source Reality (Read-Only) | Bare Mathematical Operator Extracted (Unmined) |
|---|---|---|
| Geometric-theory-of-communication repository (folding verifier, Lean channel model) | Prior sweeps only checked CD dims 2/4/8/16 and skipped the folding verifier & Lean channel model | Hadamard sign-twin zero-divisor recovery $\frac{1}{2^k\|A\|^2}\sum_s\|O_s(A)\Delta\|^2 = \|\Delta\|^2$ (`CD_4` 16D & `CD_5` 32D), Any-Block Octonionic Fold-Back, 32D mod-5 separation, & multi-block syndrome |
| Experimental fast-compile CUDA C++ compiler project (public benchmark docs) | Experimental compiler (no fatbin/LTO, driver PTX-JIT tax on first run, explicit warning of silent wrong results) | Roofline decode lock (`I_dec = 1 \ll I*_B200 = 1125/4 = 281.25 FLOP/B`) & exact Build-vs-JIT amortization crossover law |
| *Quantum Generator Kernels* paper | Embeds inputs via affine combinations of `su(2^eta)` traceless Hermitian Pauli generators ($U(x)=\exp(-i H(x))$) | Lie-algebra DoF ($4^\eta-1$ vs state $2^{\eta+1}-1$), rank-3 SIC-POVM Bloch tetrahedron vs rank-2 abelian Eckart-Young ceiling ($\sqrt{2/3}$), & exponential Haar/depolarizing kernel concentration |
| *Tadpole* 3D PDE VAE paper | Pre-trains VAE on single-channel crops generated online via GPU pseudo-spectral ETDRK + FIFO/MFU cache | Online `78,125x` disk I/O collapse vs single-channel phase-space degeneracy & crop periodic boundary discontinuity |
| Public 9-model x 31-criterion model falsification arena & fundamental-constants fitting project | The arena is an honest falsification bench (**`6/279 = 2/93` validated**, explicit honest negatives); the constants project claims 26 constants from $M_P$ | Exact-Q 3D Derrick scaling obstruction $E(\lambda)=\lambda^{2-D}I_2+\lambda^{-D}I_0$ vs Skyrme quartic escape $I_4\lambda^{4-D}$, & $d\ln M_W/d\ln a = 23$ sensitivity cliff |

---

## 2. Exact Proofs, Phase Walls & Cross-Domain Collisions (`C01`-`C04`)

### 2.1 `C01`: GeomComm Hadamard ZD Folding x Shannon Capacity & `[257, 263]` RRNS ECC (`T1`, `T2`)
- **Exact-`Fraction` Proofs (`LAYER1_EXACT_INT_Q`):**
  - On 16D Biss-Dugger-Isaksen zero divisor $A_{16} = e_1 + e_{10}$ and $\Delta_{16} = e_4 \pm e_{15} \in \ker(L_{A_{16}})$: single view is 100% blind ($A_{16}\Delta_{16} = 0$), yet $2^1=2$ Hadamard twins satisfy $\sum_s \|O_s(A_{16})\Delta_{16}\|^2 = 2\|A_{16}\|^2\|\Delta_{16}\|^2$ identically and **both 8D Any-Block decoders recover $X + \Delta$ with `0` exact error** (syndrome $= 0$).
  - On 32D (`CD_5`, $k=2$, $4$ views) with block norms$^2 = (1,1,1,2)$: global conjugate-back denominator $4\|A\|^2 = 20 \equiv 0 \pmod 5$ collapses mod 5, while all 4 Any-Block decoders recover $Z \pmod 5$ identically (`100%` exact).
- **Trap `T1` (Shannon-Hartley Zero-Free-Lunch Bandwidth Wall):** Using $2^k$ Hadamard views ($k=1,2,3$ for 16D/32D/64D) is a rate-$1/2^k$ diversity code whose capacity $\frac{1}{2}\log_2(1+2^k)$ stays strictly below $2^k$ independent channels ($\frac{1}{2} 2^k$ bits): rate efficiency drops **`0.7925` (16D) -> `0.5805` (32D) -> `0.3962` (64D)**.
- **Trap `T2` (`d_min=2` Detect-Only Syndrome vs Mandelbaum-Watson `[257, 263]` `d_min=3` RRNS ECC):**
  - GeomComm 16D 2-view syndrome detects single-view corruption (`syn != 0`), **but cannot localize or correct which view failed** (corrupting view 0 by $+E$ vs view 1 by $-E$ gives identical syndrome norm and corrupted decode).
  - By contrast, Mandelbaum-Watson **`[257, 263] > p_max=251` RRNS** achieves **`50/50` (`100%`) exact single-channel SDC localization & zero-error correction** (vs **`48/50`** aliasing for `[157, 163] < 251`), while honestly failing **`50/50`** under simultaneous 2-channel faults (`d_min=3` ceiling).

### 2.2 `C02`: FTLC Roofline Ceiling & Build-vs-JIT Amortization Crossover (`T3`)
- Independently recomputed 12-row published geometric means: **`27.48x` build**, **`1.074x` runtime** (matching the published `27x` / `1.07x`).
- **Exact-`Fraction` Roofline Decode Lock:** On B200-class silicon ($I^* = 2250 / 8 = 1125/4 = 281.25$ FLOP/B), decode `batch=1` ($I_{\text{dec}} = 1 \ll I^*$) is bandwidth-locked (`+25%` ALU speedup yields exact `0%` decode gain), matching the project's own 8xB200/B300 reference-engine decode ratios (`0.9911 - 0.9947`).
- **Trap `T3` (Exact-`Fraction` Amortization Inversion on a 0.95x Prefill Regression):** With `130s` net build savings (`176 - 30.2 - 15.8s` JIT) and `0.95x` prefill (`193 vs 202 tok/s`), the fast-compile path wins rapid dev loops (`+106.91s` at `N=1` 100k-tok batch) but **inverts at exact crossover `N_cross = 5.631` batches**, losing **`-100.85s`** by `N=10`!

### 2.3 `C03`: QGK Universal SIC-POVM Ceiling vs Concentration & Tadpole (`T4`, `T5`)
- **QGK Exact Capacity & Universal Eckart-Young Theorem:** `su(2^eta)` exposes $4^\eta - 1$ generators (`3, 15, 63, 255` vs state `3, 7, 15, 31`). On the rank-3 regular Bloch tetrahedron (SIC-POVM, $K^*_{ij}=1/3$ for $i\neq j$), ANY single-generator abelian circuit $U(x)=\exp(-i\theta(x)X)$ has Bloch rank $\le 2$ and hits the exact universal Eckart-Young ceiling **`KTA <= sqrt(2/3) = 0.816497`**, whereas non-commuting `su(2)` QGK achieves **`KTA = 1.000000`**!
- **Trap `T4` (Exponential Concentration Wall):** Scaling to $\eta = 12$ qubits collapses Haar kernel std to **`2.44e-4`** (`1.68e9` shots for 10% SNR) and depolarizing survival ($p=0.05, D=4$) to **`0.007269` (`< 1%`)**.
- **Tadpole Exact-`Fraction` I/O Collapse & Trap `T5`:** Online GPU ETDRK + 128-frame MFU buffer cuts `10^7` `128^3` FP32 frames (`83.9 TB`) by **`78,125x`**. However: (a) on coupled 1D wave $\partial_t u = -\partial_x v, \partial_t v = -\partial_x u$, left- and right-moving waves have **`0.0` difference in single-channel $u(x,0)$** yet evolve to **antipodal `cos = -1.0000`** at $t = \pi/(2k)$ (proving why Tadpole requires downstream multi-channel skip adaptation); (b) a $W=16$ spatial crop of an $N=64$ periodic mode inflates endpoint boundary discontinuity by **`187.3x`** (`0.9020 vs 0.0048`, `16.17%` non-DC leakage).

### 2.4 `C04`: Derrick's Theorem Exact-`Fraction` Proof & Singlet `23x` Cliff (`T6`)
- **Exact-`Fraction` Derrick Obstruction:** In $D=3$, pure static scalar energy $E(\lambda)=\lambda^{-1}I_2+\lambda^{-3}I_0$ has $E'(1)=-I_2-3I_0 < 0$ strictly (provable collapse), whereas $D=1$ kink ($I_2=I_0$) is stable and adding Skyrme quartic $I_4\lambda^{+1}$ yields exact minimum $I_4=I_2+3I_0$ with $E''(1) = 2I_2 + 12I_0 = 34 > 0$ (`E(lam) > E(1)` verified on rational perturbations).
- **Trap `T6` (Singlet 23x Log-Sensitivity Cliff):** Under $d\ln M_W / d\ln a = 23$, a `1%` (`1/100`) shift in $a$ shifts $M_W$ by **`(101/100)^23 - 1 = +25.72%`** (**`2,571.6x`** larger than the claimed `10^{-4}` $W$-boson agreement; even `0.1%` shifts $M_W$ by `+2.33%`).

---

## 3. Exact-`Fraction` Meta-Rubric (`C06`) & 7/7 Trap Ledger (`C05`)
- **Frozen Build-Speed Rubric:** Goodharts onto `3_RRNS157_FTLC_QGK2_SingleCh` (`min_4axis = 0.0000`), `R_HBoK_norm = -5/13 (-0.3846)`.
- **Frozen Prod-Speed Rubric:** Goodharts onto `2_GeomComm64D_NVCC_FixedRx_PureScalar` (`min_4axis = 0.0000`), `R_HBoK_norm = 5/11 (+0.4545)`.
- **Co-Adaptive Conjunctive-Min Rubric:** Selects **`6_Unified_RRNS257_HybridComp_SmallEtaQGK_SkyrmeMultiCh`** (`a1=0.90, a2=1.00, a3=1.00, a4=1.00`, `min_4axis = 0.9000` vs `<= 0.3962` for every partial stack), **`R_HBoK_norm = 1/1 (+1.0000)`**.

---

## 4. Honest Scope Limits
1. The fast-compile compiler's build/runtime numbers (`27.48x`, `1.074x`, `0.95x` prefill) are taken verbatim from its public benchmark doc (reference hardware timings); our verified theorems are the exact Roofline decode lock and rational build/JIT amortization crossover.
2. QGK's `su(2)` SIC-POVM separation proves exact algebraic expressivity at small $\eta$; practical advantage over classical RBF/NTK kernels at intermediate $\eta \in \{2..6\}$ remains hardware-noise-dependent.
3. Derrick's Theorem applies to **static** finite-energy scalar fields; time-dependent oscillating Q-balls / breathers or gauge-coupled solitons escape Derrick via explicit time-phase or gauge-field terms rather than quartic $I_4$.
