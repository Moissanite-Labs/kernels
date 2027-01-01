# Shared-memory bank maps, epilogue waits, and bare-chip pulse baselines (`sm_86`)

This study tests four raw-pulse hardware abstractions drawn from the EIM-1 archive against electrical engineering and GPU microarchitecture baselines, using core Lean 4.37.1 proofs (`22/22` theorems) and two independent pure-Python exact-arithmetic simulators (`38,582` checks plus a separate cross-check suite).

## Headline verdict

No EIM-1 artifact beats standard wire codes, clocks, bank maps, or delay-insensitive logic as a universal replacement. Each axis either collapses to a known construction (`N0`) or loses on a measured trade-off.

Testing those abstractions at the bare-chip level nonetheless yields four verified engineering results (`N1`, none depending on the golden ratio):

1. **Aligned power-of-two bank map (`bank = (x + 23*(x>>5) + 31*(x>>10)) & 31`):** Serves all aligned power-of-two strides through 1024 in 1 pass on 32 banks, cutting worst-case arbitrary-stride conflicts from 32 passes (two-digit XOR swizzle) and 14 passes (Rau `GF(32)` CRC-5 polynomial `x^5 + x^2 + 1`) down to **8 passes** across all bases 0 to 1023.

2. **Unaligned bank-conflict wall (proved in Lean 4):** With 32 banks and 32 lanes, no bank map of any kind can make two strides `s` and `2^t s` (`t >= 1`) conflict-free from every base (`BareChip.Banks.one_per_chain`). At most 512 of the strides 1 to 1024, and at most one power of two, can be free from every base, matching plain low-bit interleaving.

3. **Base-0 all-stride bank map existence (proved in Lean 4):** Assigning each prime up to 31 a discrete-log weight modulo 31 gives a 32-bank map that is 1-pass conflict-free at every stride from base 0 (`BareChip.Banks.perfect_free`), though row indexing requires a full lookup table.

4. **Staggered epilogue waits eliminate the Law S2 empty-queue penalty (`w = 4.5` cycles/load):** Issuing one wait per tile instead of a single drain-all `wait_group(0)` prevents `quiet_extra_loads` (`run > 4`) and cuts recorded `sm_86` cycles from **9,851 to 8,665 (-12.0%)** at depth 4 and from **8,186 to 6,752 (-17.5%)** at depth 8.

## Summary across all four axes

| Axis | Verdict | Key measured and proved facts |
|---|---|---|
| 1. Dot/burst wire grammar | Collapses (`N0`) | Dot wire equals NRZ (`BareChip.Wire.dots_bits`); clock grammar equals `(0, k-1)` RLL at capacity (`0.6942` bit/slot at `k=2`); `R_B` counts hidden arrival histories, not wire capacity; Bus-Invert `8+1` spends `837/256` transitions/8b (`2.4468` bit/trans); counted `75/77 + parity` (`0.974`, 100% 1-bit detection) dominates vow tags (`0.946`, `12641/14336 = 88.18%`); Lear `[64, 27, 8]` loses to extended BCH `[64, 45, 8]`. |
| 2a. Golden and coprime bank maps | Golden loses; digit skew `(23, 31)` wins (`N1`) | Every rotation multiplier fails at some stride `<= 1024` (`BareChip.Banks.rotation_wall`); golden hash puts 32/32 lanes in one bank at Fibonacci stride `F_15 = 610` (`BareChip.Banks.golden_610`). Odd linear `(a*x + b) & 31` equals low bits (`BareChip.Banks.affine_same`). Digit skew `(23, 31)` hits 1 pass on all aligned powers of two `<= 1024` with worst case 8 (vs 14 for Rau CRC-5 and 32 for XOR). |
| 2b. Golden pulse train | Trade-off, not a win (`N0`/`N1`) | Cuts low-frequency supply-rail droop by `12.4x` to `20.6x` against an LFSR (`< 1` pulse cumulative spread vs `20.17`), yet attains the maximum possible spectral Bragg peak (`27.75 dB` peak-to-mean, `PAPR = 310.34` at `N=1023` vs LFSR `1.0000` and Rudin-Shapiro `1.9981`). A plain clock beats it on low-frequency ripple. |
| 3. `[1,2,2,2,1]` credit protocol | Optimal only at short latency (`N1` epilogue fix) | Optimal up to 52 cycles of copy latency; at `sm_86` latency (`252.25` cycles), depth 2 loses `2.34x` on recorded 2048B runs (`10,527` vs `4,490` cycles at depth 8). One wait per tile removes 100% of the `w = 4.5` penalty (`-12.0%` at depth 4, `-17.5%` at depth 8). |
| 4. Hume clock vs async VLSI | Forward collapses (`N0`); `det L` debug (`N1`) | `(h - d_v)_+` equals one extra static timing pass (`33,792` checks on an `8x8` multiplier); slack is invariant under all legal retimings (`BareChip.Clock.slack_retime`, 80 Leiserson-Saxe retimings); dot/silence cannot be delay-insensitive (Sperner bound). Kirchhoff `det L` (`3, 7, 8`) counts arrival orders erased by C-element timestamps. |

## Files

| File | Contents |
|---|---|
| `Eim1BareChip.lean` | Core Lean 4.37.1 proof (`22/22` theorems, zero Mathlib, zero `sorry`, standard axioms only) |
| `lean_stdout.txt` | Recorded `#print axioms` and Lean 4.37.1 output from `leanchecker --fresh` |
| `lean_check.sh` | Portable script to compile `Eim1BareChip.lean`, run `leanchecker --fresh`, and verify axioms |
| `eim1_bare_chip_sim.py` | Primary simulator (`38,582` exact checks, zero bare `assert` statements) |
| `r4.sh`, `r4_stdout.txt` | Three-mode deterministic replay (`-I -B`, `-I -O -B`, `-I -B -W error`) and reference digest |
| `verify_eim1_bare_chip_binary.py` | Independent cross-check suite (Rau `GF(32)` CRC-5, Rudin-Shapiro, single-copy-per-tile Law S2, Kirchhoff `det L`) |
| `EIM1_BARE_CHIP_BINARY_ANALYSIS.md` | Full technical report, tables, and prior-art references |
| `SHA256SUMS` | SHA-256 checksums for all study files |

The two Axis 3 scripts model different tile granularities. `eim1_bare_chip_sim.py` models the recorded 2048-byte tiles (four 512-byte copies and four loads per tile, within 1.6% to 3.0% of recorded `sm_86` cycles).

`verify_eim1_bare_chip_binary.py` models a simplified 1-copy, 4-load tile unit to isolate the epilogue wait mechanism (saving 170.0 cycles at depth 6 and 235.75 cycles at depth 8). Both confirm zero `w = 4.5` penalty under one-wait-per-tile epilogues.

## Reproducing the checks

From this folder:

```bash
./r4.sh
for flag in "" "-O" "-W error"; do
  python3 -I -B $flag verify_eim1_bare_chip_binary.py | sha256sum
done
./lean_check.sh
sha256sum -c SHA256SUMS
```

## Limits

- Bank maps are evaluated by exact pass counts across strides 1 to 1024; they were not executed as live GPU kernels.

- Supply-rail ripple uses a single second-order resonance model (`Q = 5`) and cumulative charge discrepancy to rank pulse trains rather than predict board voltages.

- Recorded copy-queue timings come from one RTX 3080 (`sm_86`) calibration set; `Eim1BareChip.lean` proves the wire, bank-map, and retiming theorems, while spectral and ripple comparisons rest on the Python suites.
