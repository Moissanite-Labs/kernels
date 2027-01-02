# Live 8M-Token Flat-VRAM Streaming, L2-Tiled N=4096 Quaternion M_2(F_p) RNS-ECC, and Triton Brandt / Double-Paley(25) Sparse Expander Router

**Benchmark caveat: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.** All timings were measured on one uncontrolled single laptop with an NVIDIA GeForce RTX 3080 Laptop GPU (`8 GiB` VRAM, `sm_86`, BF16/FP16 Tensor Cores, PyTorch `2.15+cu132`, Triton `3.9`). These are single-machine measurements, not controlled claims.

**Artifacts:** `triton_8m_quat4096_rns_ecc_brandt_paley_router.py` (live GPU benchmark/kernel suite), `verify_streaming_8m_cpu.py` (pure-stdlib exact CPU verifier), `streaming_8m_results.json` (full recorded measurements), this `README.md`. `WEIGHTS=0`: four text artifacts only, zero checkpoints (`saved_checkpoints=0`), `0 B` PyTorch VRAM teardown, idle GPU `2 MiB / 0 %`.

**Audit:** pure-stdlib CPU verifier passes `14/14` checks with `6/6` adversarial traps, byte-identical stdout across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error` (`0` bytes stderr), `0` bare asserts, `0` host-path leaks, `0` em/en dashes.

## 1. Unified All-Winner Ablation and Zero-Confound `P_perp(h)` vs Whitening Isolation

All arms share the exact frozen 22.34M pure-DeltaNet core (`seeds = [2027, 3037, 4049]`). `BodyWashSp2Graft` (`1,024` params) certifies `unitary_err = 5.36e-7`, `symplectic_err = 2.98e-7`, `det_minus_1_err = 4.17e-7`, and strict contraction `||U||_2 = 0.8878 <= 1`.

- **Clean isolation (zero confound):** removing RMS whitening at fixed `P_perp(h)` delivers `-0.5518 BPB` on StructB (`2.1400 -> 1.5882`) and `-0.1166 BPB` on Prose (`3.5865 -> 3.4699`); switching `P_perp(h) -> P_perp(k)` unwhitened adds a further `-0.0540 BPB` (StructB) and `-0.0211 BPB` (Prose, `#1` on Prose).
- **Unified winners:** `unified_bwsp2_orthgp` is `#1` on StructB Rapid12 at `1.9772 +/- 0.1839` (base `17.8195`); `unified_bwsp2_crt8gp` is `#1` on StructB Conv45 at `1.4403 +/- 0.1314`.
- **ReDAPT recurrence side-by-side (`k = 1, 3, 5`, Prose) vs SwiGLU baseline:** `Unified` unadapted `[3.7928, 14.5652, 21.7872]` -> 15-step Looped-SFT `[4.1574, 4.9259, 6.4026]` (`-15.38 BPB` at `k=5`); `DenseSwiGLU` (`2.13x` params, zero-init residual `w2`) unadapted `[3.8766, 4.0348, 4.9848]` -> Looped-SFT `[4.0139, 3.9366, 4.0104]`. `Unified` wins `k=1` (`3.7928 < 3.8766`); zero-init SwiGLU degrades less unadapted and stays lower after looped SFT at `k=3,5`.

## 2. Live 8,388,608-Token (8M) Flat-VRAM Streaming and >4.36M-Apart Online Recall

Exact constant recurrent state (`626.02 KiB` FP32 = `641,048 B`) plus an 8-prime Count-Min online LUT (`8.03 MiB` = `8,419,328 B`, zero preloading, zero logit boost, sparse `0.4/0.6` probability blend):

| Sequence Length `T` | Latency | Throughput | Peak GPU VRAM | `O(T)` KV Cache | `O(T^2)` ALiBi Mask |
|---:|---:|---:|---:|---:|---:|
| `65,536` (`64K`) | `378.30 ms` | `173,237 tok/s` | `842.6 MiB` | `0.88 GiB` | `128.00 GiB` (OOM) |
| `1,048,576` (`1M`) | `6,051.13 ms` | `173,286 tok/s` | `842.7 MiB` | `14.00 GiB` | `32.00 TiB` (OOM) |
| `4,194,304` (`4M`) | `24,205.89 ms` | `173,276 tok/s` | `842.7 MiB` | `56.00 GiB` | `512.00 TiB` (OOM) |
| **`8,388,608` (`8M`)** | **`48,448.15 ms`** | **`173,146 tok/s`** | **`842.7 MiB` (`+0.1 MiB`)** | **`112.00 GiB`** | **`2.00 PiB` (OOM)** |

- The `64K -> 8M` VRAM delta is `0.1 MiB` (`842.6 -> 842.7 MiB`) versus `112 GiB` linear KV cache and `2.00 PiB` quadratic ALiBi mask (both OOM).
- Live 8M mixed stream (`min_sep = 4,362,690` tokens, `>4.36M` apart): **`256/256` (`100.0%`)** genuine online write-to-read recall. BCD `11.4168 -> 5.9153` (`-5.50 BPB`), A `3.3753 -> 3.3749`, Prose `3.7013 -> 3.6987`.
- State compression at 8M: `187,598x` (`626.02 KiB` state) / `13,273x` (`8.64 MiB` state+LUT) versus the `112 GiB` KV cache.

## 3. L2-Tiled 64x64 Quaternion `M_2(F_p)` RNS-Tensor-Core GEMM (`N=512..4096`) + Layer ECC

Every kernel uses signed centered residues in `[-125, +125]`. Both **matched reduction cadence** (`REDUCE_EVERY=4` on both Naive-16 and L2-`M_2(F_p)`) and **matched worst-case FP32 accumulator bound** (`8.0M < 2^24`: `RE=4` for 4-dot Naive-16 vs `RE=16` for 1-dot L2-`M_2(F_p)`) are timed explicitly; all errors are exact `0.0`:

| Real `N` (`N_q`) | FP64 | Naive16 (`RE=4`) | L2-`M_2` (`RE=4`) | L2-`M_2` (`RE=16`) | MW `do_ecc=True` (16-SDC) | MW vs FP64 | Fixed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `512` (`256`) | `3.42 ms` | `0.36 ms` | `0.17 ms` (**2.14x**) | `0.15 ms` (**2.41x**) | `1.31 ms` (`err=0`) | **2.62x** | `48/48` |
| `1024` (`512`) | `24.33 ms` | `3.26 ms` | `1.03 ms` (**3.17x**) | `0.98 ms` (**3.31x**) | `4.86 ms` (`err=0`) | **5.01x** | `48/48` |
| `2048` (`1024`) | `133.69 ms` | `26.65 ms` | `6.81 ms` (**3.92x**) | `7.57 ms` (**3.52x**) | `22.74 ms` (`err=0`) | **5.88x** | `48/48` |
| **`4096` (`2048`)** | **`1041.56 ms`** | **`213.42 ms`** | **`89.44 ms` (2.39x)** | **`71.12 ms` (3.00x)** | **`135.64 ms` (`err=0`)** | **7.68x** | **`48/48`** |

- `RE=4` L2-`M_2(F_p)` beats Naive16 by up to `3.92x` (at `N=2048`); bound-matched `RE=16` achieves `3.00x` at `N=4096`; MW `do_ecc=True` runs `7.68x` faster than FP64 at `N=4096` with all `48/48` injected SDCs repaired to exact `0.0`.
- **Live Quat-`Sp(2)` linear layer ECC (`N=1024`, 16 matrix SDCs):** unprotected RNS yields catastrophic `err = 3.92e+27`; MW `do_ecc=True` detects and repairs `48/48` corrupted quaternion components to literal `err = 0.0`.

## 4. Triton Brandt and Double-Paley(25) Ramanujan Expanders + Exact-Q Kalman Bridge

Fused Triton sparse degree-`D` expander router kernel (`O(D T d)` FLOPs):

| Graph Topology | `V` | Deg | `|lam_2|` (Bound) | Ramanujan | Steps to `1e-3` | `T = 256K` Latency |
|---|---:|---:|---:|:---:|---:|---:|
| `B_47(5)` Brandt | `5` | `6` | `4.2535` (`4.4721`) | Yes | `15` | `5.014 ms` |
| `B_53(5)` Brandt | `5` | `6` | `2.9032` (`4.4721`) | Yes | `8` | `7.049 ms` |
| `C_14(+-1,+-3,+-4)` | `14` | `6` | `2.6920` (`4.4721`) | Yes | **7** (`7.29x` vs Barbell14) | `10.237 ms` |
| `Barbell14(q=5)` | `14` | `6` | `5.5311` (`4.4721`) | No | `51` | `10.231 ms` |
| `Double_Paley25` (`SRG(25,12,5,6)`) | `50` | `24` | `5.0000` (`9.5917`) | Yes | **3** (**`157.0x`** vs Barbell50) | `36.681 ms` |
| `Barbell50(q=23)` | `50` | `24` | `23.8510` (`9.5917`) | No | `471` | `36.673 ms` |

- Brandt `B_47`/`B_53`/`C_14` expanders mix up to `7.29x` faster than `Barbell14`; the `256K`-token stream mixes in `7.05 ms` on `B_53(5)`. Double-Paley(25) (`50` vertices, `|lam_2| = 5`) mixes in `3` steps versus `471` for `Barbell50` (`157.0x`).
- **Exact-Q Kesten-McKay <-> AR(1) Kalman bridge:** verified across all `42/42` `(q, N)` pairs (`q in {3,5,7,11,23,47}`, `N = 2..8`) in exact rational arithmetic that `((q^2 - 1)/q) K_N(1/q)^{-1} = M_N(q) + ((q-1)^2/q) I_N`, proving `[M_N(q), K_N(1/q)] = 0` and the `O(1)` Robin Brownian-bridge inverse.
- **Double-Paley minimal polynomial:** verified in exact `Z` that the `50v` `Double_Paley25` adjacency satisfies `(A-24I)A(A+I)(A^2-25I) = 0` (`max|lam| = 5 << 9.5917`).

## Reproduce

- CPU exact verifier (no GPU required): `python3 -I -B verify_streaming_8m_cpu.py`; also run `-I -O -B` and `-I -B -W error`. All three modes must exit `0`, print `14/14 PASS` with `6/6` traps, and produce byte-identical stdout with `0` bytes stderr.
- Live GPU suite (recorded run; not re-executed for this package): `python3 triton_8m_quat4096_rns_ecc_brandt_paley_router.py` writes `streaming_8m_results.json` next to itself.
