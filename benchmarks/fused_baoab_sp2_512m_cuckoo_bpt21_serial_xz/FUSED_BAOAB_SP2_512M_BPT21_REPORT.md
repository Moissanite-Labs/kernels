# Live Single-GPU Hardware Capstone: Fused Triton BAOAB-S2 + Sp(2) Cayley + 512M Cuckoo-4 + 20.30M-Shot BPT=21 Serial X->Z qLDPC

- **Hardware / Environment:** Single 8 GiB consumer laptop GPU (`sm_86`, uncontrolled laptop environment), PyTorch `2.15+cu132`, Triton `3.9`.
- **Verification & Hygiene:** `12/12` pure-stdlib CPU exact-Q and algebraic checks `PASS` (3-mode byte-identical across `-I -B`, `-I -O -B`, `-I -B -W error`), `6/6` adversarial traps fired (`BREAKTHROUGH`), `0` saved checkpoints, (`0 B` PyTorch teardown, GPU idle `2 MiB / 0 %`).

## 1. Pillar 1: Fused Triton BAOAB-S2 + Zero-Inversion 10D Sp(2) Cayley Router + S^3->S^2 Hopf

- **Fused Triton Register-Resident Autograd Kernel (`B = 4, L = 512, m = 455` unit spheres):** Analytical hand-derived Triton forward+backward matches PyTorch autograd to **`fwd_max_err = 4.77e-07`**, **`bwd_max_err = 1.34e-05`** across all 8 inputs (`zq 1.91e-06`, `zv 7.75e-07`, `g_sph 3.58e-07`, `c_ou 1.91e-06`, `hh 1.34e-05`, `fg 1.91e-06`, `hg 3.81e-06`, `mw 5.72e-06`), cutting microbench step latency **`8.68x`** (`58.640 ms` unfused PyTorch -> **`6.756 ms`** fused Triton).
- **Exact Zero-Inversion `10D Sp(2) ~= Spin(5) subset SU(4)` Cayley-Hamilton Router (`720` params = `2,880 B <= 3.12 KiB`):** For every skew-Hermitian $X \in \mathfrak{sp}(2) \subset \mathfrak{su}(4)$ (`X^T J + J X = 0`), $\mathrm{Tr}(X) = \mathrm{Tr}(X^3) = 0$ identically, so `det(Cayley(h X)) = 1` holds identically for all step scales `h` via the pole-free closed form $U = ((1 + c_2 - c_4)I + 2(1 + c_2)Y + 2Y^2 + 2Y^3)/(1 + c_2 + c_4)$ with $Y = \frac{1}{2}hX$ and denominator $1 + c_2 + c_4 \ge 1$ (zero `matrix_exp`, zero `linalg.solve`). Certified in exact-Q (`sp2_zeroinv_eq_schur = True`) and live GPU (`unit = 2.98e-07`, `symp = 2.39e-07`, `det1 = 2.47e-07` vs naive `su(4)` with `Tr(X^3) != 0` drifting `det1 = 0.182615`, `symp = 0.941177`).
- **Zero-LayerNorm `2.1M` (`2,097,664` exact params) 3-Seed Ablation (`L = 512`, Base BPB: StructB `17.7893`, Real Prose `4.0913`):**

| Arm (`2,097,664` params) | `nn.LayerNorm` | `ms/step` | StructB Rapid12 | StructB Conv45 | Prose Rapid12 | Prose Conv45 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `fused_baoab_sp2_hopf_1x` | **0** | 8.295 | 10.8445 | 6.0815 | 6.4348 | 3.8631 |
| `gated_w37_mixer_1x` | 21 | 5.792 | 9.7942 | **5.5886** | **3.8986** | **3.6102** |
| `dense_swiglu_1x` | 21 | **5.138** | **9.3253** | 5.8395 | 3.9006 | 3.6324 |

- **Honest Scope:** Fused `BAOAB-S2` + `Sp(2)` + `S^3 -> S^2` Hopf eliminates all `nn.LayerNorm` layers, holds `max | ||q|| - 1 | = 2.38e-07`, `max | q . v | = 2.64e-07`, `max | ||hopf|| - 1 | = 6.56e-07`, finite gradients across all steps, and slashes training step time to `8.295 ms/step` (within `1.43x` of `gated_w37` and `1.61x` of `dense_swiglu`). However, at `2.1M` both `gated_w37` (`5.5886` / `3.6102`) and `dense_swiglu` (`5.8395` / `3.6324`) beat the Hopf-projected readout (`6.0815` / `3.8631`), indicating that collapsing the `U(1)` fiber phase before projection loses expressivity relative to full spinor coordinates.

## 2. Pillar 2: Live 512M (536,870,912 Tokens) 30-Bit Cuckoo-4 & Mixed-Age K=2M / 16 MiB Stress

- **30-Bit Epoch Packing (`(epoch_30 << 33) | (fp25 << 8) | val8`):** Bit `63 == 0` stays strictly non-negative through `1,073,741,823` (`1B` tokens), whereas legacy 29-bit `<< 34` overflows negative at `2^29 = 536,870,912`.
- **Mixed-Age `16 MiB` (`2,097,152` slots across `2,048` shards of `1,024` slots) Stress:** At `100.0%` load (`K = 2,097,152`), independent Poisson shard overflow imposes a `1.25%` ceiling (`98.75%` max occupancy, `97.50%` max old recall). Legacy conditional-stop (`max_kicks = 16`) stalls at `88.78%` old (`94.44%` occ). Deterministic-rotation unconditional kick (`max_kicks = 96`) recovers **`95.77%` old recall** (`97.72%` occ, `99.0%` of the Poisson shard ceiling, `0.0%` wrong FP), while `32 MiB` (`50%` load) holds **`100.0%` (`0.0%` wrong FP)**.

| `16 MiB` Policy (`2,097,152` slots) | `50%` (`1.05M`) Old / Occ | `75%` (`1.57M`) Old / Occ | `87.5%` (`1.84M`) Old / Occ | `93.8%` (`1.97M`) Old / Occ | `100%` (`2.10M`) Old / Occ | `125%` (`2.62M`) Old / Occ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy Cond-Kick (`16`) | - | 99.82% / 74.92% | - | - | 88.78% / 94.44% | - |
| Uncond-Kick (`96`) | 100.00% / 50.00% | **100.00%** / **75.00%** | 99.99% / 87.50% | 99.87% / 93.69% | **95.77%** / **97.72%** | 62.92% / 99.63% |

| Sequence Length `T` | Wall Time (`ms`) | Throughput (`tok/s`) | Live Peak VRAM (`MiB`) | `O(T)` KV Cache (`GiB`) | `O(T^2)` ALiBi Mask (`GiB`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 365.28 | **179,415** | **829.6** | 0.88 | 128.00 |
| 1,048,576 | 5,856.71 | 179,038 | **829.6** | 14.00 | 32,768.00 |
| 4,194,304 | 23,426.46 | 179,041 | **829.6** | 56.00 | 524,288.00 |
| **536,870,912 (512M)** | 3,030,135.57 | 177,177 | 829.8 (`+0.2` delta) | **7,168.00 (7.00 TiB)** | **8,589,934,592 (8.00 EiB)** |

- **Live `512M` 3-Gen Overwrite (`>=319,614,288`-token span):** `OnlineCuckoo4EpochFPEngram30` scores **`256/256` (`[64, 64, 128]`, `0` V1/V2 ghosts)** vs Static Count-Min (`133/256`, `[64, 29, 40]`, `74` V1 + `41` V2 ghosts, mean G3 ghost prob `0.6667`).

## 3. Pillar 3: Live 20,300,000-Shot 7-Code qLDPC (BPT=21, D_4xZ_3^2, Serial X->Z & 2-Pass X<->Z)

All 7 CSS codes are built from scratch, certified pairwise non-isomorphic via `(n, k, Tr((H H^T)^3), Tr((H H^T)^4))`, `girth = 6`, **`0` syndrome mismatches** across **`20,300,000` live GPU shots (`51,182 shots/s` aggregate)**, and **`0/64` CPU/GPU 3x64-bit OSD parity mismatches** on both `Abelian_w8_Z14xZ6_168_18_14` (`BPT = 21`) and `NonAbelian_w8_D4xZ3sq_144_12_12`. Both `D_4 x Z_3^2` (`row 6-cyc hist {69:36, 75:36}`) and `O(19,3)` (`{3:45, 6:45}`) exhibit 2-orbit non-transitive check-orbit structure, reported structurally without inferring non-2BGA from non-transitivity alone; `O(13,3)` distance is scoped to `d <= 18` within this GPU harness.

| Code (`w` / 6-cyc/row) | `[[n,k,d]]` (`BPT`) | Depol `.02` Ind / 2P | Depol `.03` Ind | Depol `.03` 1P `X->Z` | Depol `.03` 2P `X<->Z` (Gain) | Depol `.05` 2P | Indep `.02` | `3R .02` | `5R .015` | `5R .02` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Z14xZ6` (`w=8`, `66`) | `[[168,18,14]]` (`21`) | **4.40e-5** / **0.00e+0** | **4.07e-4** | **2.27e-4** (`1.79x`) | 6.00e-5 (`6.78x`) | 2.77e-3 | **4.73e-4** | 2.02e-3 | 1.12e-3 | 3.64e-3 |
| `D4xZ3^2` (`w=8`, `69/75`) | `[[144,12,12]]` (`12`) | 8.80e-5 / 4.00e-6 | 8.60e-4 | 3.93e-4 (`2.19x`) | 1.07e-4 (`8.06x`) | 4.28e-3 | 9.47e-4 | 3.02e-3 | 1.35e-3 | 6.16e-3 |
| `Z12xZ6` (`w=8`, `85`) | `[[144,14,14]]` (`19.1`) | 7.20e-5 / 4.00e-6 | 7.13e-4 | 3.87e-4 (`1.85x`) | 8.67e-5 (`8.23x`) | 4.14e-3 | 7.27e-4 | 2.94e-3 | 1.09e-3 | 5.70e-3 |
| `O(19,3)` (`w=6`, `3/6`) | `[[180,12,12]]` (`9.6`) | 6.40e-4 / 6.00e-5 | 2.15e-3 | 1.13e-3 (`1.89x`) | 2.40e-4 (`8.94x`) | 1.59e-3 | 2.17e-3 | 7.20e-4 | 2.80e-4 | 2.27e-3 |
| `BB_Gross` (`w=6`, `6`) | `[[144,12,12]]` (`12`) | 1.18e-3 / 1.36e-4 | 3.81e-3 | 2.07e-3 (`1.84x`) | 5.27e-4 (`7.23x`) | 2.93e-3 | 3.25e-3 | 2.48e-3 | 9.60e-4 | 6.79e-3 |
| `O(13,3)` (`w=6`, `3`) | `[[288,12,<=18]]` (`13.5`) | 1.56e-4 / 2.00e-5 | 7.13e-4 | 3.67e-4 (`1.95x`) | **5.33e-5** (**`13.38x`**) | **5.00e-4** | 5.93e-4 | 8.00e-5 | 1.00e-5 | 1.20e-4 |
| `BB_TwoGross` (`w=6`, `6`) | `[[288,12,18]]` (`13.5`) | 4.20e-4 / 3.20e-5 | 1.40e-3 | 8.20e-4 (`1.71x`) | 2.33e-4 (`6.00x`) | 1.09e-3 | 1.53e-3 | **4.00e-5** | **0.00e+0** | **7.00e-5** |

- **Zero-Leakage Depolarizing Bayes Reweighting (`P(e_Z=1 | e_X=1) = 1/2`, `P(e_Z=1 | e_X=0) = (p/3)/(1 - 2p/3)`):** Using ONLY syndrome-decoded `e_hat_X` (and symmetrically `e_hat_Z`), 1-Pass Serial `X -> Z` slashes depolarizing LER by **`1.71x-2.19x`** across ALL 7 codes at `p = 0.03` (and **`11.0x`** on `[[168,18,14]]` at `p = 0.02`), while 2-Pass Symmetric `X <-> Z` delivers **`6.00x-13.38x`** LER reduction at `p = 0.03` (`13.38x` on `O(13,3) [[288]]`, `8.94x` on `O(19,3) [[180]]`, `8.23x` on `Z12xZ6`, `8.06x` on `D4xZ3^2`, `6.78x` on `BPT=21 [[168,18,14]]`) and **`0/250K`** on `[[168,18,14]]` at `p = 0.02` (`22.0x` on `D4xZ3^2`, `18.0x` on `Z12xZ6`, `13.13x` on `BB_TwoGross`).
- **Sharp Code-Capacity vs `5R-H_5D` Crossover:** At `p <= 0.03` code capacity, `w=8 [[168,18,14]]` (`66` 6-cycles/row, fewer than `[[144,14,14]]`'s `85`) beats EVERY `n=144..288` code under independent CSS decoding (`9.36x < BB_Gross`, `3.44x < BB_TwoGross`, `1.75x < O(13,3)` at `p = 0.03` depol). At `p = 0.05` depol and under `3R/5R` noisy syndromes, low-cycle `w=6` codes invert the ranking (`BB_TwoGross` `0/500K` across `5R .005-.015` and `7.00e-5` @ `.02`; `O(13,3)` `1.20e-4`; `O(19,3)` `2.27e-3` vs `w=8` `3.64e-3..6.16e-3`), while `H_5D` beats Naive Last-Round by `110x-11,333x` across all 7 codes at `p = 0.02`.

## 4. Pillar 4: Exact-Q Selector Audit & Artifacts

- **Exact-Q Multi-Metric Selector (`T6`):** Speed-Only ranking suffers Goodhart inversion (`A = -0.0618`, picking `Fused_Sp2_512M_Uncond_IndepCSS`); Min-Gate recovers exact oracle alignment (`A = 1/1 = +1.0000`, `Fused_Sp2_512M_Uncond_SerialXZ_BPT21`).
- **Artifacts:** `triton_fused_baoab_sp2_512m_bpt21_serial_xz.py`, `verify_fused_baoab_sp2_512m_bpt21_cpu.py`, `fused_baoab_sp2_512m_bpt21_results.json`, `FUSED_BAOAB_SP2_512M_BPT21_REPORT.md`.
