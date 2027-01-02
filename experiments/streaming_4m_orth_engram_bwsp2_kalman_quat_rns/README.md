# Live 4M-Token Flat-VRAM Streaming: Gate-Preserving Orthogonal Engram, Contractive BodyWash-Sp(2) Polar, Exact Recursive Dual-Flat Kalman, and Quaternion M_2(F_p) RNS-Tensor-Core GEMM

**Benchmark caveat: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.** All timings were measured on one uncontrolled single laptop with an RTX 3080 Laptop GPU (`8 GiB` VRAM, `sm_86`, BF16/FP16 Tensor Cores, Triton + PyTorch). These are single-machine measurements, not controlled claims.

**Artifacts:** `triton_4m_orth_engram_bwsp2_kalman_quat_rns.py` (live GPU benchmark/kernel suite), `verify_streaming_4m_cpu.py` (pure-stdlib exact CPU verifier), `streaming_4m_results.json` (full recorded measurements). `WEIGHTS=0`: four text artifacts only, zero checkpoints, `0 B` VRAM teardown.

**Audit:** `12/12 PASS` pure-stdlib CPU verifier with `6/6` adversarial traps, byte-identical stdout across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error` (`0` bytes stderr), `0` bare asserts, `0` host-path leaks, `0` em/en dashes.

## 1. Live 4M Flat-VRAM Streaming

- `4,194,304`-token (`4M`) stream at `173,419 tok/s` with peak VRAM `824.0 MiB`; the `64K -> 4M` delta is `0.1 MiB` (`823.9 -> 824.0 MiB`) versus `56 GiB` linear `O(T)` KV cache and `512 TiB` quadratic `O(T^2)` ALiBi mask (both OOM at 4M).
- `256/256` (`100.0%`) genuine online write-then-read recall across a minimum separation of `2,181,090` tokens (`>2.18M`), using an `8.03 MiB` 8-prime coprime Count-Min LUT plus `626.02 KiB` FP32 recurrent state, with zero preload and zero logit boost.
- Mixed 4M metrics: BCD `11.4164 -> 6.3851` (`-5.03 BPB`), A `3.4179 -> 3.4148`, Prose `3.6846 -> 3.6809`.

## 2. Gate-Preserving Orthogonal Engram (Zero RMS Whitening)

Per-group RMS whitening divides rare/low-confidence lookups by their own RMS, amplifying their contribution `10x` in norm (`100x` in variance) and defeating the cosine confidence gate. Projecting orthogonally against the key direction instead (`P_perp(k) u`, no whitening) cures the live `100.1x` rare-bucket variance blowup, preserves `64/64` 2-hop associative recall in all four arms, and wins `#1` overall across 3 seeds:

| Arm (conv45) | Prose BPB | StructB BPB | 2-Hop |
|---|---:|---:|---:|
| orth whitened | `3.5882 +/- 0.0654` | `2.1654 +/- 0.1181` | `64/64` |
| additive | `3.4708 +/- 0.0529` | `1.5878 +/- 0.1496` | `64/64` |
| **orth gate-preserving** | **`3.4487 +/- 0.0437`** | **`1.5258 +/- 0.0731`** | **`64/64`** |
| crt8 orth gate-preserving | `3.4786 +/- 0.0380` | `1.5780 +/- 0.2022` | `64/64` |

## 3. Contractive BodyWash-Sp(2) Multiplicative Polar Graft

`U = Q_Sp(2) * P_BW` composes exact Sp(2) Cayley symplectic rotations (`unitary_err = 4.77e-07`, `symplectic_err = 2.98e-07`) with a strictly contractive symmetric polar factor, guaranteeing `||U||_2 = 0.8851 <= 1`:

- `1024` params (`4.0 KiB` FP32), `514x` smaller than the `526,336`-param dense SwiGLU.
- `1.307 ms` at 8K sequence length (vs `1.650 ms` dense SwiGLU).
- Multi-layer recurrence stability: unadapted norm ratios `[0.8906, 0.7085, 0.5649]` at `k = 1, 3, 5` keep the graft strictly contractive, limiting unadapted `k = 5` BPB to `26.4533` versus `36.8716` for unconstrained additive Sp(2) (`-10.42 BPB`); after looped SFT the contractive arm drops to `8.6857` at `k = 5` (`-17.77 BPB` versus its own unadapted value).

## 4. Exact Recursive Dual-Flat Kalman (`P_n = 36/(36n+1)`)

- Cures frozen-gain `K = 36/37` variance inflation of `1.9347x` (exact rational `97309/50653`) and fixed EMA `alpha = 15/16` inflation of `1.7251x` (`n = 32`: `1.5879x`), verified over `32,768` live GPU Monte-Carlo trials.
- `128K` carry-handoff error exactly `0.0` (`25.67x` parallel speedup, `119.61 -> 4.66 ms`); `64K` sequential parity `3.58e-05`.
- Continuous Global-4M scan: `114.15 ms` (`33.53x` over the sequential 128K estimate) with retrieval accuracy `1.0000` versus `0.0527` for the fair mean-centered post-RoPE baseline.

## 5. Live GPU Quaternion M_2(F_p) RNS-Tensor-Core GEMM

Splitting `H(Z)/(p) ~= M_2(F_p)` over 12 split primes (exact ring homomorphism verified; the ramified `p = 2` nilpotent radical `(1+i)^2 = 0 mod 2` is excluded) compresses `16 N^3` naive Hamilton quaternion MACs per prime down to `(2N)^3 = 8 N^3`, an exact `2.0x` MAC cut on FP16 Tensor Cores at `0.0` error versus Naive-16:

| N | M_2(F_p) vs Naive-16 | MW do_ecc=True SDC repair | vs FP64 E2E |
|---:|---:|---:|---:|
| 512 | `2.55x` | `48/48` fixed, err `0.0` | `3.28x` |
| 1024 | `2.64x` | `48/48` fixed, err `0.0` | `4.80x` |
| 2048 | `1.44x` | `48/48` fixed, err `0.0` | `3.82x` |

Two Mandelbaum-Wolf check primes `[257, 263]` detect and repair all `48/48` injected live GPU matrix SDCs to exact `0.0` error.

## Reproduce

- CPU exact verifier (no GPU required): `python3 -I -B verify_streaming_4m_cpu.py`; also run `-I -O -B` and `-I -B -W error`. All three modes must exit `0`, print `12/12 PASS` with `6/6` traps, and produce byte-identical stdout.
- Live GPU suite (recorded run; not re-executed for this package): `python3 triton_4m_orth_engram_bwsp2_kalman_quat_rns.py` writes `streaming_4m_results.json` next to itself.
