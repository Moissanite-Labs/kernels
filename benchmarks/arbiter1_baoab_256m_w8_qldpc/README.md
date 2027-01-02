# ARBITER1 Cayley-BAOAB + 773p G_2/Spin(6) Router + 256M Cuckoo-4 + 22M-Shot w=8 vs w=6 qLDPC

Live GPU hardware benchmark suite plus a pure-stdlib CPU exact-Q verifier that
independently re-derives every algebraic claim and audits the recorded live
measurements. Pure Python stdlib only in the verifier (zero torch, zero numpy,
zero triton, zero bare asserts).

## Disclosures (read first)

- `UNCONTROLLED_LAPTOP_NOT_CLAIMED`: every GPU number in this directory was
  measured on a single uncontrolled laptop with an `8 GiB consumer laptop GPU`.
  These are honest live measurements, not a controlled, certified, or
  reproducible hardware claim.
- `WEIGHTS=0`: zero weight files (`.pt`, `.bin`, `.safetensors`, `.npy`,
  `.npz`) exist anywhere in this directory, and the live run saved
  `0` checkpoints (`saved_checkpoints = 0`).
- `0 B` GPU teardown: `vram_after_bytes = 0` after the run; the post-run GPU
  memory query showed `2 MiB / 0 %` (idle).
- Environment: PyTorch `2.15+cu132`, Triton `3.9`, uncontrolled laptop.

## Files

- `triton_arbiter1_baoab_256m_w8_qldpc.py` - live GPU benchmark suite
  (recorded run; not re-executed by the CPU verifier).
- `verify_arbiter1_baoab_256m_w8_cpu.py` - pure-stdlib CPU exact-Q verifier
  (12 checks, C01..C12).
- `arbiter1_baoab_256m_w8_results.json` - recorded live measurements audited
  by the verifier (checks C07..C12 read this file, located relative to the
  verifier's own `__file__`).
- `README.md` - this file.

## Exact CPU reproduction

From the repository root:

```
python3 -I -B benchmarks/arbiter1_baoab_256m_w8_qldpc/verify_arbiter1_baoab_256m_w8_cpu.py
```

The output is byte-identical (same stdout SHA-256) across all three modes:

```
python3 -I -B benchmarks/arbiter1_baoab_256m_w8_qldpc/verify_arbiter1_baoab_256m_w8_cpu.py
python3 -I -O -B benchmarks/arbiter1_baoab_256m_w8_qldpc/verify_arbiter1_baoab_256m_w8_cpu.py
python3 -I -B -W error benchmarks/arbiter1_baoab_256m_w8_qldpc/verify_arbiter1_baoab_256m_w8_cpu.py
```

Expected result: exit code `0`, zero bytes on stderr, `12/12` checks `PASS`,
`6/6` adversarial traps fired, verdict `BREAKTHROUGH`.

## Pillar 1A: H^2 Poincare IEEE-754 RNE Collapse vs 29-Bit Epoch 256M Cuckoo-4

Exact rational Mobius gap `1 - r_k = 2 / (3^k + 1)` vs live IEEE-754
Round-to-Nearest-Even (RNE) half-ULP saturation (`1 - r_k < 2^-(p_mant + 2)`)
and `N = 4,096` sibling-key collisions:

| Precision | Mantissa `p` | Exact RNE `k` | GPU Cast `r==1` `k` | GPU Iter `r==1` `k` | Naive ULP `k` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 7 | **7** | **7** | **7** | 6 |
| `fp16` | 10 | **9** | **9** | 8 | 8 |
| `fp32` | 23 | **17** | **17** | **17** | 16 |
| `fp64` | 52 | **35** | **35** | **35** | 35 |

At the RNE wall `k`, sibling-key collision rate is `99.98%` with `100.0%` of
colliding pairs saturating at `r == 1.0` (`0.0%` at `1.0` for the naive wall).

- 29-bit epoch Cuckoo-4 (`(epoch_29 << 34) | (fp26 << 8) | val8`, bit `63 == 0`
  through `512M` tokens): verified non-overflow live at `epoch = 268,435,456`
  (legacy 28-bit `<< 35` flips negative). Mixed-age `32.00 MiB` recall hits
  `100.0%` (`0.0%` wrong FP) from `K = 65K` through `K = 2,097,152` (`50%` load).

| Sequence Length `T` | Wall Time (`ms`) | Throughput (`tok/s`) | Live Peak VRAM (`MiB`) | `O(T)` KV Cache (`GiB`) | `O(T^2)` ALiBi Mask (`GiB`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 365.48 | 179,315 | 829.6 | 0.88 | 128.00 |
| 1,048,576 | 5,851.35 | 179,202 | 829.6 | 14.00 | 32,768.00 |
| 4,194,304 | 23,355.70 | **179,584** | 829.6 | 56.00 | 524,288.00 |
| **268,435,456 (256M)** | 1,503,431.86 | 178,549 | **829.8** (`+0.2` delta) | **3,584.00 (3.50 TiB)** | **2,147,483,648 (2.00 EiB)** |

- Live `256M` 3-gen multi-overwrite (`>159.6M` span): the dynamic Cuckoo-4
  epoch engram scores `256/256` (`[64, 64, 128]`, `0` V1/V2 ghosts) vs static
  Count-Min failure (`131/256`, `[64, 27, 40]`, `77` V1 + `38` V2 ghosts, mean
  G3 ghost prob `0.6667`).

## Pillar 1B: Zero-LayerNorm BAOAB-S2 + 773p G_2/Spin(6) Router + Active-EIG / Woodbury

- Exact geometric invariants: `baoab_s2_spinor_mixer_1x` uses `0`
  `nn.LayerNorm` modules (`m = 114` / `455` unit spheres), preserving
  `max | ||q|| - 1 | = 2.38e-07` and `max | q . v | = 2.09e-07` (`0.5M`) /
  `2.68e-07` (`2.1M`), with glial contraction isolated to the middle `O` step.
- Exact `773`-param (`3,092 B = 3.02 KiB <= 3.12 KiB`) `G_2/Spin(6)` router:
  `matrix_exp` on `g_2 subset so(7)` preserves the cubic octonionic Fano 3-form
  `phi` to `3.58e-07` (`2.1M`) / `4.77e-07` (`0.5M`), whereas naive quadratic
  Cayley leaves cubic `G_2` at `O(||A||^3)` (`4.08e-03 .. 6.17e-03` drift).
- Exact parameter-matched 3-seed ablation (`L = 512`; base BPB: StructB
  `17.7893`, real prose `4.0913`):

| Scale (Exact Params) | Arm | `ms/step` | StructB Rapid12 | StructB Conv45 | Prose Rapid12 | Prose Conv45 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `0.5M` (`526,336`) | `baoab_s2_spinor_mixer_1x` (`LN=0`) | 21.70 | **8.3838** | 5.8834 | 3.7663 | 3.6651 |
| `0.5M` (`526,336`) | `gated_w37_mixer_1x` | 2.19 | 9.9369 | 5.7846 | 3.7330 | 3.6599 |
| `0.5M` (`526,336`) | `dense_swiglu_1x` | **2.02** | 9.9165 | **5.6260** | **3.7324** | **3.6321** |
| `2.1M` (`2,097,664`) | `baoab_s2_spinor_mixer_1x` (`LN=0`) | 54.90 | 12.3853 | **5.5592** | 7.0742 | 3.7944 |
| `2.1M` (`2,097,664`) | `gated_w37_mixer_1x` | 6.04 | 9.7942 | 5.5886 | **3.8986** | **3.6102** |
| `2.1M` (`2,097,664`) | `dense_swiglu_1x` | **5.25** | **9.3253** | 5.8395 | 3.9006 | 3.6324 |

- Honest scope: at `2.1M`, zero-LayerNorm `baoab_s2_spinor_mixer_1x` finishes
  first on StructB Conv45 (`5.5592` vs `5.5886` / `5.8395`) and first on `0.5M`
  StructB Rapid12 (`8.3838`), while `gated_w37` wins `2.1M` prose (`3.6102`)
  and the unfused PyTorch BAOAB runs `9.1x-10.5x` slower per step (motivating a
  fused Triton Rodrigues-Cayley kernel).
- Live GPU Active-EIG + Woodbury grafting (`d = 64`, `M = 512`, `B = 64`,
  `20.84 ms`, exact-inv err `3.28e-07`): `log det(Lambda)` jumps
  `17.2568 -> 44.2594` (`+27.0027`), posterior `Tr(Lambda^-1)` drops `-43.64%`
  (`56.97 -> 32.11`), probe MSE drops `-71.93%` (`0.8555 -> 0.2401`).
  Orthogonal graft forgetting is `5.96e-08` vs correlated forgetting `0.1000`
  (exact `-1/10`). Budgeted `B = 1,024` CRT8 admission lifts skewed-stream
  unique recall from `25.0%` (FIFO) to `100.0%` (Active-EIG).

## Pillar 2: Live 22,000,000-Shot w=8 vs w=6 qLDPC Threshold Crossover

All 5 codes are built from scratch, certified pairwise non-isomorphic via
`(n, k, Tr((H H^T)^3), Tr((H H^T)^4))`, `girth = 6`, `0` syndrome mismatches
across `22,000,000` live GPU shots (`146,090 shots/s`), and `0/64` CPU/GPU
3x64-bit OSD parity mismatches on both `Abelian_w8_Z12xZ6_144_14_14`
(`w=8, m=72`) and `NonCayley_O19_3_Prism_180_12_12` (`w=6, m=90`; orbit
non-transitivity is reported structurally without inferring non-2BGA from
non-transitivity alone).

| Code (Family / `w` / 6-cyc per row) | `[[n,k,d]]` (`BPT`) | Depol `.01` XZ | Depol `.03` XZ | Depol `.05` XZ | Indep `.01` CS | Indep `.03` CS | `3R-H_3D .015` | `5R-H_5D .008` | `5R-H_5D .015` | `5R-H_5D .02` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Abelian_w8_Z12xZ6_144_14_14` (`w=8`, `85`) | `[[144,14,14]]` (`19.06`) | **2.00e-6** | **3.45e-4** | 9.96e-3 | **7.50e-6** | 9.78e-3 | 4.48e-4 | 7.45e-4 | 1.04e-3 | 5.78e-3 |
| `Abelian_w8_Z12xZ6_144_16_12` (`w=8`, `63`) | `[[144,16,12]]` (`16.00`) | **2.00e-6** | 4.85e-4 | 1.05e-2 | 1.00e-5 | 1.08e-2 | 5.12e-4 | 7.10e-4 | 1.20e-3 | 6.57e-3 |
| `NonCayley_O19_3_Prism_180_12_12` (`w=6`, `3/6`) | `[[180,12,12]]` (`9.60`) | 5.00e-5 | 1.35e-3 | **6.20e-3** | 3.15e-4 | **7.29e-3** | **1.12e-4** | **0.00e+0** | **3.52e-4** | **2.38e-3** |
| `IBM_Gross_w6_144_12_12` (`w=6`, `6`) | `[[144,12,12]]` (`12.00`) | 1.02e-4 | 2.12e-3 | 9.79e-3 | 5.48e-4 | 1.16e-2 | 4.24e-4 | 3.00e-5 | 9.60e-4 | 6.15e-3 |
| `Eichler_O13_3_w6_120_8_12` (`w=6`, `4/11`) | `[[120,8,12]]` (`9.60`) | 4.40e-5 | 1.22e-3 | 7.60e-3 | 2.63e-4 | 8.65e-3 | 4.48e-4 | 3.00e-5 | 8.00e-4 | 6.04e-3 |

Sharp 4-regime crossover law:

1. Low-to-mid code capacity (`p <= 0.04` depol, `p <= 0.02` indep): `w=8`
   `[[144,14,14]]` dominates every `w=6` code (`51.0x` better than IBM Gross at
   `p=0.01` depol, `73.0x` at `p=0.01` indep, `0/500K` at `p=0.005`).
2. High-noise code capacity (`p = 0.05` depol, `p >= 0.03` indep): check-weight-8
   cycle density (`63-85` 6-cycles/row vs `3-11` for `w=6`) forces a sharp
   crossover (`p_x ~ 0.043` depol, `~0.027` indep); `O(19,3)` `[[180,12,12]]`
   takes first place (`6.20e-3` depol, `6.62e-2` vs `1.68e-1` indep at `.05`).
3. 3R/5R phenomenological noisy syndromes (`H_3D` / `H_5D`): complete inversion
   across `p_rd = 0.005..0.015`; `O(19,3)` `[[180,12,12]]` scores `0 / 450,000`
   across `p_rd = 0.005..0.008` in both `H_3D` and `H_5D` (`26.2x` better than
   `w=8` `[[144,14,14]]` at `5R .01`: `3.33e-5` vs `8.73e-4`). Space-time `H_5D`
   still beats naive last-round by `156x-563x` on `w=8` (`1.04e-3` vs `0.5857`
   at `.015`) and `315x-953x` on `O(19,3)` (`3.52e-4` vs `0.3356` at `.015`).

## Pillar 3: Exact-Q Selector Audit

Speed-only ranking suffers Goodhart inversion (`A = -0.5306`, picking
`Poincare_H2_BF16_Static_Naive5R`); the min-gate recovers exact oracle
alignment (`A = 1/1 = +1.0000`, `Cuckoo4_29bit_EIG_BAOAB_w8_H5D`). The CPU
verifier recomputes both rank-agreement values exactly with `Fraction`
arithmetic (check C10).

## Verification summary

- `12/12` pure-stdlib CPU checks `PASS` (C01 hygiene, C02 five non-isomorphic
  CSS codes re-derived exactly, C03 256M baselines + 29-bit epoch bit-pack,
  C04 H^2 RNE precision wall, C05 G_2 dim-14 + Cayley SO(3,Q) + 773p router
  budget, C06 Active-EIG determinant lemma + Woodbury forgetting, C07..C12 live
  JSON audit).
- `6/6` adversarial traps fired (`T1`..`T6`), verdict `BREAKTHROUGH`.
- Byte-identical deterministic stdout across `-I -B`, `-I -O -B`, and
  `-I -B -W error`.
