# SWAR Odd-Lattice Unpacking, Barrett Division Walls, and Benchmark Obstructions

This standalone study provides pure-`Init` Lean 4.37.1 proofs (61 public theorems) and an exact Python 3 standard-library verifier covering GPU SWAR bit-unpacking, 32-bit Barrett division range cliffs, KV-cache centroid defects, and exact rational benchmark scoring and statistical walls.

Kernel and inference engineers can use these proofs to check carry-free byte unpack biases, catch 32-bit Barrett divider overflows before kernel dispatch, and verify quality-gate and scoring bounds.

## Contents

| File | Role |
| --- | --- |
| `SwarOddLatticeBarrettRsiCore.lean` | 61 public `import Init` Lean 4.37.1 theorems (15 `RatQ` foundation lemmas and 46 pillar theorems); zero Mathlib, zero Std, zero `sorry`, zero `native_decide`, zero `ofReduceBool`, zero heartbeat or recursion overrides. |
| `check_axioms.lean` | `#print axioms` audit over all 61 public theorems (15 zero-axiom, 6 `[propext]`, 1 `[propext, Classical.choice]`, 39 standard; zero custom or forbidden axioms). |
| `lean-toolchain` | Pins `leanprover/lean4:v4.37.1`. |
| `verify_swar_oddlattice_barrett_rsi.py` | Standalone Python 3 standard-library verifier using exact `int` and `fractions.Fraction` only (zero floats, zero bare `assert` statements). |
| `SHA256SUMS.txt` | SHA-256 manifest covering the five study files. |

## How to Replay

Run the exact Python verifier across three strict interpreter modes. All three runs exit 0 with byte-identical stdout SHA-256 `560548e443d99dc8c33ad81fdfb0c7ae318cc4ff25b067a0ebc2ed9a08f7d9cb` and report SHA-256 `799835817ddc31842cd6ae3e40a152b4d9ca830d04ff1b1e6208372060981adf`:

```bash
python3 -I -B verify_swar_oddlattice_barrett_rsi.py > out_ib.txt
python3 -I -O -B verify_swar_oddlattice_barrett_rsi.py > out_iob.txt
python3 -I -B -W error verify_swar_oddlattice_barrett_rsi.py > out_ibwe.txt
sha256sum out_ib.txt out_iob.txt out_ibwe.txt
```

Compile `SwarOddLatticeBarrettRsiCore.lean` with warnings treated as errors, run the fresh kernel checker, inspect axioms, and check the manifest:

```bash
TMPD="$(mktemp -d)"
lean -M 2048 -j 1 -DwarningAsError=true -o "$TMPD/SwarOddLatticeBarrettRsiCore.olean" SwarOddLatticeBarrettRsiCore.lean
LEAN_PATH="$TMPD:$(lean --print-libdir)" leanchecker --fresh SwarOddLatticeBarrettRsiCore
LEAN_PATH="$TMPD:$(lean --print-libdir)" lean -M 2048 -j 1 -DwarningAsError=true check_axioms.lean
rm -f "$TMPD/SwarOddLatticeBarrettRsiCore.olean" && rmdir "$TMPD"
sha256sum -c SHA256SUMS.txt
```

## Certified Mathematical Statements

- **Pillar 1 (19 theorems): SWAR odd-lattice unpacking, Barrett walls, and quantization bounds.** Proves for all `1 <= k <= 7` and `u < 2^k` that `bias(k) = 129 - 2^k` gives carry-free 4-lane `uint32` unpacking `((2u + bias(k)) ^^^ 128) = 2u - (2^k - 1)` in signed `int8`, unifying `k = 2, 4, 5` with `k = 1, 3, 6, 7`, and proves the sharp `k = 8` carry and `int8` wall.

- **Barrett range cliff and repair (Pillar 1):** Proves universal exactness and overshoot criteria, shows `d = 3, E = 32` fails at `2^31`, and proves `d = 132, E = 32` (`magic = 32,537,632`) is safe through `33,554,530` yet fails at `33,554,531` (over 63x below `2^31`). Proves `E = 37, magic = 1,041,204,193 < 2^30` (`rem = 4`) is exact for all `u < 2^32`, while `E = 36` still fails.

- **Tile bitrates and step errors (Pillar 1):** Certifies exact tile bitrates (`257/128` for 2-bit affine tiles, `513/128` for 4-bit zero-polar tiles), rational Gaussian MSE ratio bounds (`> 185/100` for scalar 2-bit vs polar 2-bit; `> 1098/1000` for `e2m1` vs uniform odd 4-bit), and exact `e2m1` relative step errors (`1/3` on `[1/2, 1]`, `1/5` on `[1, 6]`).

- **Pillar 2 (9 theorems): KV centroid AM-GM deficit and RSI counterexamples.** Proves partition deficit `(a^2 + b^2) - 2ab = (a - b)^2` (witness `a = 3, b = 1` gives `4`) and retrieval error `(a^2 - b^2)(v_1 - v_2)/(2(a^2 + b^2))` (`2/5`, limit `1/2`). Gives counterexamples to stop-grad no-manipulation, Goodhart gating (`(87/100)^50 < 1/1000`), and nonlinear or sequential rollback.

- **Pillar 3 (13 theorems): Reciprocal asymmetry and MoE gate arbitrage.** Proves `S_max(1/x) - S_min(x) = 100(x - 1)(7x - 10)/(3x)` on 30% linear windows, negative on `(1, 10/7)` with floor `> -9` (`-80/9` at `6/5`) and positive on `(0, 1)` (`+450/23` cap gap at `20/23` vs `11/14`). Proves rank inversion, zero-score witness, `29/32` and `461/512` (`304/253x`) gate bypasses, and minimax repair (`<= 10/9x`).

- **Pillar 4 (5 theorems): Fisher test, effective bitrate, and router survival.** Certifies Fisher `p = 113/323` two-sided (`113/646` one-sided) for `2/10` vs `5/10`, mixed-precision bitrate `1904/193 > 9.865 bpw` (`1960/193 > 10.155` with adapter) vs `4.00514 bpw` (`11.733 GB < 11.9 GB`), decay `p^(T+1) < p^T` with `(165/172)^T` brackets at `T = 8, 12, 25`, harness shares (`9/19`, `5/23`, `12/19`), and `43/7` MDE.

## Scope and Limits

The Lean theorems establish exact integer, bitwise, and rational arithmetic identities, finite-sample combinatorial ratios, and explicit algebraic counterexamples. Continuous Gaussian integral MSE values (`0.118846`, `0.064238`, `0.012685`, `0.011543`) are supplied rational bounds whose ratios are certified in Lean; no continuous measure-theoretic integration or GPU silicon timing benchmark is formalized here.
