# Live 1.07B-Token Flat-VRAM Streaming, Fused Lie-Group Triton Kernels, and 31.56M-Shot 7-Code qLDPC Benchmark

**Hardware & Verification:** Single 8 GiB consumer laptop GPU (`SM_86`), `UNCONTROLLED_LAPTOP_NOT_CLAIMED`, uncontrolled thermal/power regime; **0 B** VRAM teardown (`2 MiB / 0 %` idle), **0** saved checkpoints, **6/6** adversarial traps (`BREAKTHROUGH`), **12/12 PASS** pure-stdlib zero-float exact-`Q` 3-mode byte-identical CPU verifier.

---

## 1. Fused Zero-Inversion `Sp(3)`/`Sp(4)` & Reversible `G_2`/`Spin(7)` Split-Cayley + 2.1M Race

| Kernel / Manifold | Dim / Form Check | Fwd / Bwd Err | Group / Form Err (vs Pade Escape) | Fused ms | Speedup (vs Solve/Givens, vs `matrix_exp`) |
|---|---|---|---|---|---|
| `Sp(3)` Zero-Inv (`tl.float64` Newton) | `21D` / `det=1` | `5.62e-7` / `9.49e-8` rel | `unit=5.75e-8`, `det1=8.34e-8` | `0.410` | **`3.86x`** vs solve, **`8.13x`** vs `mexp` |
| `Sp(4)` Zero-Inv (`tl.float64` Newton) | `36D` / `det=1` | `5.40e-7` / `6.51e-8` rel | `unit=6.59e-8`, `det1=9.27e-8` | `0.427` | **`4.21x`** vs solve, **`8.18x`** vs `mexp` |
| `G_2` Reversible `E^3=-E` Split-Cayley | `14D` / `3`-form `phi` | `1.67e-6` / `4.78e-7` rel | **`0/35`** (`3.58e-7`) vs Pade `[1/1]` `8/35` (`0.130`), `[2/2]` `4/35`, dense `35/35` | `0.325` | **`78.35x`** vs Givens, **`7.82x`** vs `mexp` |
| `Spin(7)` Reversible `E^3=-E` Split-Cayley | `21D` / `4`-form `Phi` | `1.91e-6` / `5.02e-7` rel | **`0/70`** (`5.96e-7`) vs Pade `[1/1]` `16/70` (`0.182`), `[2/2]` `8/70`, dense `70/70` | **`0.318`** | **`118.88x`** vs Givens, **`8.29x`** vs `mexp` |

*Exact-`Q` CPU verifier proves `det(Cayley(hX)) = 1` identically in `h` on compact `sp(3)` (`U_00 = -581/7367 + i 2556/7367`) & `sp(4)` (`-313/8737 - i 1350/8737`), and exact `0/35` (`G_2`) / `0/70` (`Spin(7)`) calibration invariance vs monolithic Pade escape.*

**Exact Parameter-Matched `2.1M` (`2,097,664p`, 3-Seed) Residual Mixer Race (Honest Tradeoff):**

| Arm (`2,097,664` params each) | LayerNorms | `ms/step` | `struct_B` `conv45` BPB (base `7.9852`) | `real_prose` `conv45` BPB (base `7.9447`) | Finite Grads |
|---|---|---|---|---|---|
| `fused_sp3_g2_baoab_1x` | **`0`** | `27.723` | `1.2935 +- 0.1161` | `4.6759 +- 0.0766` | `True` |
| `gated_w37_mixer_1x` | `15` | `17.627` | **`0.8873 +- 0.0271`** | `3.6319 +- 0.0916` | `True` |
| `dense_swiglu_1x` | `15` | **`12.753`** | `0.8920 +- 0.0284` | **`3.4633 +- 0.1111`** | `True` |

*Honest limitation:* Zero-LN `fused_sp3_g2_baoab_1x` maintains finite gradients and bounded norm with `0` LayerNorms, but trails both `15`-LN baselines in 45-step convergence (`+0.406` BPB on `struct_B`, `+1.213` BPB on `real_prose`) and step latency (`2.17x` slower than `dense_swiglu_1x`) due to smaller FFN slot width under spherical routing projections.

---

## 2. Live 1.07 Billion Token (`2^30`) Flat-VRAM Stream & Reversible-XOR `4x4` Cuckoo

| Context `T` (tokens) | Elapsed | Throughput (`tok/s`) | Peak VRAM (MiB) | `O(T)` KV Baseline | `O(T^2)` Mask Baseline |
|---|---|---|---|---|---|
| `65,536` (`64K`) | `0.194 s` | **`337,065`** | **`753.7`** | `0.88 GiB` | `128.00 GiB` (OOM) |
| `1,048,576` (`1M`) | `3.133 s` | `334,725` | **`753.7`** | `14.00 GiB` | `32.00 TiB` (OOM) |
| `4,194,304` (`4M`) | `12.606 s` | `332,723` | **`753.7`** | `56.00 GiB` | `512.00 TiB` (OOM) |
| **`1,073,741,824` (`1.07B`)** | `3,306.6 s` | `324,726` | **`753.7` (`+0.0` delta)** | `14.00 TiB` | `32.00 EiB` (OOM) |

- **31-Bit Epoch Non-Overflow & 3-Gen Exact Retrieval at `1.07B`:** Packing `(epoch_31 << 32) | (fp22 << 10) | (bi_2 << 8) | val8` keeps signed `bit 63 == 0` through `2.147B` tokens (legacy 30-bit `<< 33` overflows negative at `2^30`). Across `>= 641,178,688`-token write-to-overwrite spans, dynamic Cuckoo hits **`256/256`** (`[64, 64, 128]`, **`0` ghost V1, `0` ghost V2**, `0.0` ghost prob) vs Static Count-Min **`80/256`** (`50` V1 ghosts, `30` V2 ghosts, `0.4479` ghost prob), with `544,792 B` exact recurrent state + `32 MiB` LUT.
- **L2-Resident `64`-Shard Reversible-XOR `4x4` Bucketed Cuckoo (`41/42`-bit effective key hash via `b0 = tb ^ d_bi`):**
  - `16 MiB` (`K=2,097,152`, `100%` load): Legacy `2048`-sh Cond(16) `89.78%` (`94.89%` occ) & Uncond(96) `98.10%` (`98.99%` occ) -> **XOR-`4x4` `99.56%` old recall (`99.77%` occ, `0.00019%` wrong FP, `99.98%` fresh)** (`100.0%` through `93.8%` load; drops to `62.82%` old / `97.18%` fresh at `125%` overload).
  - `32 MiB` (`K=4,194,304`, `100%` load): **`99.66%` old recall (`99.82%` occ, `0.00005%` wrong FP, `99.98%` fresh)** (`100.0%` through `93.8%` load).

---

## 3. Live `31.56M`-Shot 7-Code qLDPC (`BPT=32`, Non-Abelian `D_4 x Z_16`, `O(13,3)`) & `boxplus` Fix

All 7 pairwise non-isomorphic CSS codes are built from scratch, verified girth `6`, exact Tanner `(tr3, tr4)`, minimal-weight logical witnesses, **`0` syndrome mismatches** across **`31,560,000`** GPU shots (`56,741 shots/s`), and **`0/64`** CPU/GPU `3x64`-bit OSD-0/CS parity mismatches on both `Z_16 x Z_4 x Z_2` and `D_4 x Z_16`.

| Code `[[n, k, d]]` (`w`, `BPT`) | `6`-Cyc/Row (X) | Depol `p=0.03` Indep -> 2P (`Gain`) | `5R-H_5D` `p=0.02` Indep -> 2P | `5R-H_5D` `p=0.025` Indep -> 2P (`Gain`) |
|---|---|---|---|---|
| `Abelian Z16xZ4xZ2 [[256,32,16]]` (`8`, **`32`**) | `{48: 128}` | **`2.12e-4`** -> **`2.00e-5`** (`10.60x`) | `3.00e-5` -> **`0.00e+0`** | `1.40e-4` -> `2.00e-5` (`7.00x`) |
| `NonAbelian D4xZ16 [[256,26,16]]` (`8`, `26`) | `{24:32,30:64,36:32}` | `2.72e-4` -> `6.00e-5` (`4.53x`) | `6.00e-5` -> **`0.00e+0`** | `2.30e-4` -> **`0.00e+0`** (`>23x`) |
| `Abelian Z24xZ4 [[192,20,16]]` (`8`, `80/3`) | `{54: 96}` | `3.24e-4` -> `2.80e-5` (**`11.57x`**) | `1.60e-4` -> `2.00e-5` | `6.80e-4` -> `5.00e-5` (`13.60x`) |
| `Abelian Z14xZ6 [[168,18,14]]` (`8`, `21`) | `{66: 84}` | `4.88e-4` -> `7.20e-5` (`6.78x`) | `2.30e-4` -> **`0.00e+0`** | `1.19e-3` -> `5.00e-5` (**`23.80x`**) |
| `Eichler O(13,3) [[288,12,18]]` (`6`, `27/2`) | **`{3: 144}`** | `7.16e-4` -> `6.40e-5` (`11.19x`) | **`0.00e+0`** -> **`0.00e+0`** | `3.00e-5` -> **`0.00e+0`** (`>3x`) |
| `BB TwoGross [[288,12,18]]` (`6`, `27/2`) | `{6: 144}` | `1.58e-3` -> `1.76e-4` (`8.98x`) | **`0.00e+0`** -> **`0.00e+0`** | **`2.00e-5`** -> **`0.00e+0`** (`>2x`) |
| `BB Gross [[144,12,12]]` (`6`, `12`) | `{6: 72}` | `3.51e-3` -> `5.32e-4` (`6.59x`) | `3.40e-4` -> `3.00e-5` | `1.76e-3` -> `1.90e-4` (`9.26x`) |

- **Space-Time Numerical-Stability Discovery (`boxplus` vs `float32 tanh`):** In `5R-H_5D` OSD fallback, naive `float32` `2 atanh(prod_r tanh(L_r/2))` saturates `>99%` of high-degree `w=8` clean qubits to `1.0f`, creating a non-monotonic fake error floor (`136` errors / `2.27e-3` across `60,000` shots at `p=0.01` on `Z16xZ4xZ2`). Exact log-domain `boxplus` (`a [+] b = sgn(a)sgn(b)min(|a|,|b|) + log1p(exp(-|a+b|)) - log1p(exp(-|a-b|))`) eliminates it completely (**`136 -> 0` errors**, `0/850,000` failures across `p=0.005..0.015`).
- **Structural Regime Crossovers:** (1) On spatial depolarizing `p=0.03`, `w=8` `Z16xZ4xZ2` (`BPT=32`) leads (`2.00e-5` 2P), while `w=6` `O(13,3)` (`3` 6-cycles/row) beats matched `[[288,12,18]]` `TwoGross` (`6` 6-cycles/row) by **`2.75x`** (`6.40e-5` vs `1.76e-4`). (2) Under `5R-H_5D` measurement noise (`p=0.02..0.025`), `w=6 d=18` codes (`0` failures through `p=0.02`) edge out `w=8` codes before 2P, and 2-Pass `X<->Z` drives `D4xZ16`, `O(13,3)`, and `TwoGross` to `0/100,000` at `p=0.025` (naive last-round fails at `0.427..0.750`). (3) Non-abelian `D4xZ16` carries an asymmetric 3-orbit row 6-cycle profile `{24:32, 30:64, 36:32}` (distinct from uniform abelian rows; scope-safe observation without universal non-abelian claim) and exhibits a smaller `p=0.03` depol 2P factor (`4.53x`, vs `26.0x` at `p=0.02` and `>23x` at `5R p=0.025`).

---

## 4. Exact-`Q` Multi-Metric Selector Audit

Speed-only ranking exhibits negative exact-`Q` rank agreement (`-0.1861`), mis-selecting `ExactSplit_1B_XOR4x4_IndepCSS_Only`; minimum-gate selection restores `1/1` (`1.0000`) agreement, uniquely selecting `FusedSp3G2_1B_XOR4x4_2Pass5R_BPT32_O13_3`.

---

## 5. Artifact SHA-256 and Reproducibility

| File | SHA-256 |
|---|---|
| `verify_1b_sp3_sp4_g2_spin7_bpt32_o13_3_cpu.py` | `3ace3a711a3753b2971dcebe31c48ba1345feb96d5f2b02da6b074879a4b5bb7` |
| `triton_1b_sp3_sp4_g2_spin7_bpt32_o13_3.py` | `1555ba6fd620cb170c8a94873db3bcab945f998a434cfa11195ca95e3d97875a` |
| `results_1b_sp3_sp4_g2_spin7_bpt32_o13_3.json` | `0d50dea591c8ac0673ffd60aa8495c4eac190de5c7ef548387967ef18fa30056` |

Reproduce the pure-stdlib zero-float exact-`Q` CPU verification (byte-identical 3-mode check, no GPU needed):

```bash
python3 -I -B studies/streaming_1b_sp3_sp4_g2_spin7_log_boxplus/verify_1b_sp3_sp4_g2_spin7_bpt32_o13_3_cpu.py
```

The Triton GPU script and JSON results require a CUDA `SM_86` class device and are not part of the zero-float CPU gate.
