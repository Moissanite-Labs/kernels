# Dory 2.0 4B SphereMap v4 LUT4

**PROMOTE**. Calibration selected M+N. All three fidelity checks passed.
Cold reload of M+NormFold. The KL reductions in split order were 31.099659124920066% / 28.34060979147547% / 19.826418339675623%.
Each cell gives forward KL, perplexity, top-1 agreement (%) and windows won against A out of eight.

| Arm | WikiText-2 | GSM8K | ARC-Challenge |
| --- | --- | --- | --- |
| BF16 | 0.00000000 / 20.519131 / 100.000 / - | 0.00000000 / 5.210164 / 100.000 / - | 0.00000000 / 9.363816 / 100.000 / - |
| A | 0.05194951 / 21.016333 / 87.988 / - | 0.03943085 / 5.130874 / 93.359 / - | 0.03182208 / 9.344136 / 91.650 / - |
| 2K adjacent ref | 0.03379060 / 20.918114 / 89.600 / 8 | 0.03286123 / 5.140983 / 93.750 / 8 | 0.02714237 / 9.359423 / 92.236 / 8 |
| 2K prose | 0.03900524 / 21.346431 / 89.453 / 8 | 0.03166134 / 5.140725 / 93.555 / 7 | 0.02622112 / 9.306373 / 92.822 / 8 |
| 2K 75/25 | 0.04021335 / 21.257464 / 89.795 / 8 | 0.03096454 / 5.130474 / 93.945 / 8 | 0.02612185 / 9.272159 / 93.018 / 8 |
| P 16K-Prose | 0.03404543 / 21.236879 / 89.795 / 8 | 0.02836682 / 5.171435 / 93.848 / 8 | 0.02580269 / 9.326535 / 92.676 / 8 |
| M 16K-75/25 | 0.03583096 / 21.307467 / 89.795 / 8 | 0.02816633 / 5.163432 / 94.043 / 8 | 0.02526532 / 9.332949 / 92.920 / 8 |
| P+NormFold | 0.03447656 / 20.884949 / 89.844 / 8 | 0.02846776 / 5.143134 / 93.799 / 8 | 0.02601320 / 9.274939 / 92.676 / 8 |
| M+NormFold | 0.03579339109134364 / 20.95371347132549 / 89.794921875 / 8 | 0.028255906160561027 / 5.132136279880828 / 94.04296875 / 8 | 0.02551289792930404 / 9.253040393844103 / 92.7734375 / 8 |
| 16K-50/50 ref | 0.03819861 / 21.384949 / 89.209 / 8 | 0.02839484 / 5.139152 / 94.434 / 8 | 0.02579066 / 9.316828 / 92.920 / 8 |
| Null | 0.06824773 / 20.842412 / 86.768 / 0 | 0.05555064 / 5.110882 / 91.357 / 0 | 0.04756485 / 9.314513 / 90.479 / 0 |

We excluded the adjacent 2K reference from these contrasts. It shares nine token 8-grams with WikiText-2 test, including one scored match.
Increasing prose from 2K to 16K changed KL by -0.004960 / -0.003295 / -0.000418. Replacing 25% of 16K prose with code changed KL by +0.001786 / -0.000200 / -0.000537. Increasing code to 50% changed KL by +0.002368 / +0.000229 / +0.000525.

Greedy cells count exact 16-token continuations and matching positions. Layer 38 cells give relative RMSE (%) on passes one through four. The final norm leaves all four passes unchanged.

| Arm | GSM8K greedy | ARC greedy | WikiText-2 | GSM8K | ARC-Challenge |
| --- | --- | --- | --- | --- | --- |
| A | 1/8, 70/128 | 2/8, 60/128 | 14.52 / 28.40 / 23.19 / 11.30 | 11.88 / 35.81 / 33.31 / 16.36 | 12.90 / 26.81 / 23.47 / 12.19 |
| 2K adjacent ref | 4/8, 101/128 | 5/8, 83/128 | 11.98 / 22.75 / 18.39 / 9.36 | 10.85 / 32.66 / 30.65 / 15.15 | 12.02 / 24.52 / 21.33 / 11.73 |
| 2K prose | 3/8, 83/128 | 3/8, 71/128 | 12.74 / 23.97 / 20.23 / 9.98 | 10.72 / 31.21 / 29.25 / 14.78 | 11.85 / 23.49 / 21.15 / 11.56 |
| 2K 75/25 | 3/8, 87/128 | 1/8, 62/128 | 12.79 / 24.44 / 20.39 / 10.05 | 10.72 / 31.95 / 29.80 / 14.78 | 11.80 / 23.70 / 21.37 / 11.84 |
| P 16K-Prose | 4/8, 94/128 | 4/8, 73/128 | 11.95 / 22.96 / 19.46 / 9.55 | 10.49 / 30.88 / 28.45 / 14.50 | 11.51 / 23.19 / 20.68 / 11.18 |
| M 16K-75/25 | 3/8, 77/128 | 2/8, 67/128 | 12.16 / 23.46 / 19.78 / 9.77 | 10.39 / 30.67 / 28.53 / 14.05 | 11.53 / 23.57 / 20.62 / 11.22 |
| P+NormFold | 3/8, 78/128 | 3/8, 69/128 | 11.95 / 22.96 / 19.46 / 9.55 | 10.49 / 30.88 / 28.45 / 14.50 | 11.51 / 23.19 / 20.68 / 11.18 |
| M+NormFold | 3/8, 77/128 | 3/8, 69/128 | 12.16 / 23.46 / 19.78 / 9.77 | 10.39 / 30.67 / 28.53 / 14.05 | 11.53 / 23.57 / 20.62 / 11.22 |
| 16K-50/50 ref | 4/8, 94/128 | 2/8, 66/128 | 12.37 / 23.76 / 20.09 / 9.74 | 10.37 / 30.03 / 28.49 / 14.11 | 11.55 / 23.45 / 20.96 / 11.38 |
| Null | 0/8, 60/128 | 2/8, 59/128 | 17.14 / 31.27 / 25.13 / 16.48 | 15.15 / 41.49 / 36.41 / 21.76 | 16.41 / 31.68 / 26.91 / 18.37 |

CUDA events timed 64 tokens after eight warmups in each of four alternating pairs. NVML measured board power on the RTX 3080 Laptop GPU.

| Arm | Median tok/s | W | J/tok | tok/J | Wh for 256 tokens |
| --- | --- | --- | --- | --- | --- |
| A | 36.823716 | 70.280359 | 1.907538 | 0.524236 | 0.135647 |
| M+N | 36.862185 | 71.758207 | 1.946615 | 0.513712 | 0.138426 |

Paired changes were -0.1894% / +0.3044% / -0.0953% / +0.1854%. The median was +0.045048%. The earlier in-memory median was +0.003355%.
Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

| Gate | Result | Evidence |
| --- | --- | --- |
| Gate 1 | PASS | All thresholds met, 24/24 window wins against A and 0/24 for Null |
| Gate 2 | PASS | Matched 2 by 2 design with zero 8-token or 64-character overlaps in the new samples |
| Gate 3 | PASS | 0 extra weight bytes. Identical 1,008 keys, shapes and dtypes. Disk max_logit_diff = 0.0 / 0.0 / 0.0. |
| Gate 4 | PASS | Three test modes, prose, source hashes, manifests and project file inventory |

Staged directory `staged/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv/`. The 2,949,579,424-byte shard has SHA-256 `56d8fee78a570a02758e66d3978837b986f4b8322e0fc94b54b28ec5b1fb0ef1`.

The fit check compared tuples with JSON lists for ridge `pair` and `etas`. The norm had the same issue for `steps` and `penalties`. Timing and memory were log output only. Exact JSON comparison passed for 231 projections across 52 layers and the norm, with no numeric tolerance.

A second mismatch began at layer 0 `v_proj` on unchanged weights. The staged reader now uses the measured 8,192-row tiles instead of one 9,216-row product. The decoder checks both updated digests. Fresh disk logits matched all three original hashes.

Staged `test_cpu.py` RC 0 in all three modes (`-I -B`, `-I -O -B`, `-I -B -W error`) and `verify_gpu.py` RC 0. Exact output: `results/*.{stdout,stderr}`. Post-exit VRAM: 2, 2 and 2 MiB.
SHA256SUMS passed for 34/34 staged files and 91/91 deliverable files. Strict apros with duplicate checks returned 0/0 on both READMEs and this report. Deliverable `test_invariants.py` passed 18 tests with RC 0 in all three modes.

The experiment contains 0 matching files. The project contains 40 .safetensors, 171 .pt and 1539 .bin files. The pre-run comparison found 0 additions and 0 removals.
