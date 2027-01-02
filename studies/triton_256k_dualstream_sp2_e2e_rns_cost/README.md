# Triton 256K Weft-104 Dual-Stream + Sp(2) + Kernels #103 E2E RNS/ECC Cost Study

Verified GPU/Triton hardware study captured on an NVIDIA GeForce RTX 3080 Laptop GPU
(8 GiB VRAM, `sm_86`, bf16). Environment declaration: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`
(single-host laptop timings; not a controlled benchmark claim). `WEIGHTS=0` — no model
weights or binaries are included. Refs #103.

## Contents

| File | Description |
|---|---|
| `REPORT.md` | Full study report: benchmark tables, exact-algebra results, adversarial traps, honest failure boundaries |
| `triton_256k_weft104_kernels103.py` | The GPU/Triton experiment script that produced the results (requires CUDA + Triton and sibling experiment modules from the original workspace; not runnable standalone from this directory) |
| `move1_partj_256k_results.json` | Captured GPU results (all numbers referenced by the report and verifier) |
| `verify_move1_part_j_cpu.py` | Pure-stdlib exact CPU verifier — audits the captured JSON plus exact-fraction (`Fraction`) algebraic proofs; zero numpy/torch/GPU, zero bare `assert` statements |

## Headline results

| Result | Value |
|---|---|
| Live `256K` (`262,144`-token) context push on 8 GiB | **`173,116 tok/s` in `4,636.7 MiB` (`4.53 GiB`)** vs `2,048 GiB` (2 TiB) ALiBi mask = **`8,073,246.8x` KV cut**, `100.0%` verbatim recall (`64/64` needles) |
| Streaming parity discovery | Direct `F.avg_pool1d` replaces FP32 `cumsum` (catastrophic cancellation at `T=262,144`): literal `0.0` bit-exact tiled-vs-monolithic parity, `99.9939%` argmax agreement vs legacy |
| `256K` parallel Kalman 2-bit gauge | `336.18 -> 15.100 ms` (`22.26x`), `7.11x` KV `256 -> 36 MiB`, 4-regime needle `1.0000` vs Post-RoPE `0.0547` |
| `256K` fused Triton `SU(4)` Cayley (`262,144 x 512`) | `12.82 ms` vs PyTorch `exp(A)` `48.89 ms` (`3.81x` faster) |
| `Sp(2) ~= SO(5) subset SU(4)` cubic Casimir (live GPU + exact `Q(i)`) | `e_3 = tr(H^3)/3 = 0 <=> det(Cayley) = +1`: Sp(2) GPU `max|det-1| = 4.17e-7`, exact `Q(i)` witness `det = 1 + 0i`; generic SU(4) `0.291783` / `1113/1625 + 1184/1625 i != 1` |
| Weft-104 dual-stream adaptive (`1,600p = 6.250 KiB`, `0/5` dead params) | 3-seed (`2027/3037/4049`) 5-way ablation sweeps **#1 on all four boards** — StructB Rapid12 `9.0460` / Conv45 `5.5786`, real prose Rapid12 `5.6648` / Conv45 `5.2343` — vs `329x`-larger (`2,056 KiB`) steelmanned SwiGLU; honest caveat: real-prose Rapid12 edge (`-0.023 BPB`) is inside overlapping 1-sigma seed bands (statistical parity, not a separated win) |
| Kernels #103 full E2E encode+compute+decode cost (`N = 128..4096`) | MW-14 E2E beats FP64 at every size (`3.82x–4.65x`); `E+D` overhead share falls `87.9% -> 16.2%`, CRT crossover `N_crt* ~ 1,500`; AutoECC `4.30x > FP64` at `N=4096` with bit-exact integers + SDC correction; catalytic RRNS `162.6 Meval/s` |
| Honest FP32 boundary | At `N >= 512` native FP32 wins raw speed (`0.16x–0.61x`): RNS/MW is strictly an exact/stiff/SDC-immune **FP64** accelerator, not a non-stiff FP32 replacement |
| Lorentz vs Poincaré (`R = 8.5..25.0`) | BF16 Poincaré collapses at `R=8.5` (`0.0156`), FP32 Poincaré at `R=25` (`0.0156`); Lorentz holds `1.0000` |
| Adversarial traps | `6/6` fired; co-adaptive min-gate rubric scores exact `R_HBoK = 1/1` vs naive speed-only `-0.7763` (Goodhart trap) |

## Verifying

CPU-only, pure standard library (no GPU, no third-party packages):

```bash
python3 -I -B verify_move1_part_j_cpu.py          # mode 1
python3 -I -O -B verify_move1_part_j_cpu.py        # mode 2 (optimized)
python3 -I -B -W error verify_move1_part_j_cpu.py  # mode 3 (warnings as errors)
```

All three modes must exit `0` with empty stderr and byte-identical stdout ending in
`SUMMARY: PASS=11, FAIL=0, TRAPS=6/6` (11/11 checks pass, 6/6 adversarial traps fired).
Recorded stdout SHA-256 (all three modes):
`166e5c37345f48f8b342e4a5602d952d2fe2909a552665fd4a07e45bc607c050`.

## Hardware caveats

- All timings are single-host laptop measurements (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`):
  an NVIDIA GeForce RTX 3080 Laptop GPU with 8 GiB VRAM (`sm_86`, `1:64` FP64 hardware
  ratio, bf16/TF32 tensor cores). Absolute throughputs and the FP64 speedup ratios are
  hardware-specific; on datacenter `1:2` FP64 parts (H100/B200) the FP64 crossover
  tightens proportionally.
- The GPU script is archived for reproducibility of the captured numbers; it is not
  re-executed by the CPU verifier, which audits the captured JSON plus exact-fraction
  algebraic proofs only.
