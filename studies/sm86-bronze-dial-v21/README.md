# Bronze Dial v2.1: Law S2, full-drain identifiability, and verified sm_86 schedules

This directory holds the Bronze Dial v2.1 Law S2 queue model, C++20 `constexpr` schedule synthesizer (`branchless_ptx_synth.hpp`), CUDA `sm_86` compile check, and pure Lean 4.37.1 proof (`BronzeDialQueueTheoremV21.lean`, 70 theorems, 0 sorry, standard axioms only, `leanchecker --fresh` in `lean_stdout.txt`). All results re-score recorded RTX 3080 probe medians offline on CPU (`THEOREM_AND_BENCHMARK_REPORT_V21.md`).

## Summary

| Gate | Baseline | Law S2 (36 training rows) | Law S2 + `w` (`w = 4.5` from `N=64` full drains) |
|---|---|---|---|
| G1. H median error (`186` probes, `< 2%`) | `0.938%` | **`0.923%` pass** | `0.923%` |
| G2. H reversals (`0` required) | `2 / 404` | **`0 / 414` pass** | `0 / 414` |
| G3. W median error & reversals (`843` probes) | `2.354%`, `0 / 829` | **`1.665%`, `0 / 829` pass** | `1.014%`, `0 / 829` |
| G3b. W full-drain subset (`288` rows, `< 2%`) | `5.821%` | **`7.815%` fail** | **`1.175%` pass** |

- **Obstruction (`identifiability.py`):** In all `36` training rows, quiet runs never exceed `4` loads, so `w` never activates (`Fisher I_ww = 0`). No method calibrated solely on those `36` rows can guarantee better than `3.57%` median error on the `288` full-drain rows (`4.95%` worst case); adding `w = 4.5` cycles per load (`18` per tile) from `N=64` full drains closes `G3b` to `1.175%`.

- **C++20 `branchless_ptx_synth.hpp` & `sm86_compile_check.cu`:** Integer-rational `constexpr` synthesis reproduces `1,518 / 1,518` recorded programs, rejects `576 / 576` mutants, and emits branchless `sm_86` `DEPBAR.LE` schedules (`64/64` row/column tile warps conflict-free for `2^k` strides `<= 32`).

- **Lean 4.37.1 (`BronzeDialQueueTheoremV21.lean`):** Proves `70 / 70` theorems (`knee`, byte-tile ceiling scaling, `row ^^^ col` bank conflict freedom up to stride `32`, and `[1, 2, ..., 2, 1]` double-buffer optimality), refuting two brief misstatements (the knee of `6` belongs to `2048 B` tiles rather than `1024 B`, and XOR swizzle is conflict-free at power-of-two strides only up to `32`).

## Replay

```sh
cd studies/sm86-bronze-dial-v21
sha256sum -c SHA256SUMS
./r4.sh
./lean_check.sh
```
