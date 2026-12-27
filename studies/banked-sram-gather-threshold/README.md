# Sharp Gather-Column Bank-Conflict Thresholds in Banked SRAM and Apple7 TGEM

This study proves an exact integer phase transition governing the tradeoff between same-field column reads and distinct-field gathers in balanced banked SRAM, alongside a companion exact lattice conflict law and non-affine separation for digit-affine GPU swizzles.

For `B = q * h` banks (`q >= 2`, `h >= 2`), `p > B` words per record, `k = ceil(p / h) < B`, `d = k * h - p`, and `g = gcd(h, d)`, every balanced layout with same-field conflict at most `h` incurs worst-case distinct-field gather conflict at least `k`. The minimum over balanced layouts equals `k` if and only if `h <= q*d + gcd(h, d)`, and `k + 1` otherwise.

Every theorem in Part E uses pure integer and rational arithmetic with zero floating-point rounding and zero sampling. Part I reports live 32-core Apple M1 Max (Apple7) Metal threadgroup memory (TGEM) realizations (`oracle_class: sampled`), kept strictly separate from Part E proofs.

## 1. Prior Art Boundary and Novelty Scope

Established background (`N0`) cited here:

- **Uncapacitated uniform-margin arrays:** Mark Mordechai Etkind and Nir Lev (`arXiv:2207.08116`, *Isr. J. Math.* 2025), M. Loukaki (`arXiv:2202.00639`), V. Klee and C. Witzgall (1968), and J. A. De Loera and E. D. Kim (`arXiv:1307.0124`) characterize minimum total support `m + n - gcd(m, n)` without an entry cap `h` or minimax row-support objective.
- **Splittable bin packing and fair division:** G. Jaykrishnan and A. Levin (*TCS* 2023, DOI `10.1016/j.tcs.2023.114202`, `arXiv:2204.04685`) and L. Epstein, A. Levin, and R. van Stee (*Algorithmica* 2010) give heterogeneous EPTAS algorithms, and W. Gasarch et al. (*Mathematical Muffin Morsels*, 2020) maximize minimum piece size.
- **Parallel memory skewing and lattices:** P. Budnik and D. J. Kuck (1971), H. D. Shapiro (1978), H. A. G. Wijshoff and J. van Leeuwen (*IEEE TC* 1985 and 1987), D. T. Harper III and J. R. Jump (1987), M. Valero, T. Lang et al. (*ISCA* 1992), and A. Seznec and J. Lenfant (*IEEE TPDS* 1994) establish linear skewing baselines.
- **Lattice capacity and GPU bank swizzling:** A. Darte, R. Schreiber, and G. Villard (*IEEE TC* 2005), C. Gou and G. N. Gaydadjiev (2012), Wang et al. (*PACT* 2026, DOI `10.1145/3838684.3846858`), and classical Minkowski/Thue/spectral-test geometry of numbers establish capacity and XOR-swizzle baselines.

New verified contributions (`N2`) in this bundle:

1. **Primary theorem (`K1-E`) exact gather-column minimax threshold:** Under uniform entry cap `H(f) <= h`, `min W(f) = k` if and only if `h <= q*d + gcd(h, d)`, else `k + 1`. The proof combines a bipartite deficit-graph component-divisibility obstruction (`(h / g) | u`, `C <= q * g`, `E >= B + n - C`) with a constructive interval-overlap converse and universal `k + 1` construction.
2. **Non-local Apple7 obstruction (`B = 32, q = 2, h = 16, p = 41`):** Inside the non-local band `q*d + g < h <= (q + 1)*d` (`15 < 16 <= 21`, containing `85` triples in the `5,501`-triple sweep), valid local column partitions like `(9, 9, 14)` exist, yet global connectivity forbids `W = 3`.
3. **Zero-padding row-preserving Apple7 hardware map:** Whenever `h | B` and `gcd(B, p) | h`, `F_h(x) = B*r + h*floor(c/h) + ((B*r mod p + c) mod h)` permutes each aligned `B`-word row in place with `H <= h` and `W <= ceil((p + h - gcd(B, p)) / h)`. It attains global optimality on 41-word (`(16, 4)`, `(8, 6)`) and 66-word (`(8, 9)`, `(16, 5)`) tiles, halving old `(23,31)` gather conflict `18 -> 9`.
4. **Companion theorem (`K1-B`) lattice law and non-affine separation:** On `[0, B^2)` with `gcd(c, B) = 1`, `max_{s,b} W = ceil(B / lam(c))`, forcing `2^m + 2` at `B = 4^m` (`m >= 2`, odd `c`). On 8,192 words, `5 * 5 * 2 = 50 > 32` forces `W >= 8` for all `1,024` normalized 3-digit affine maps (low-digit coeff `1`). Tables break both floors: `g16` hits `W = 4 < 6` (`256` w), and `g256` hits `W = 7 < 8` (`8,192` w).

## 2. Part E (Exact): Verified Mathematical Tables

All counts and conflict bounds in this section are exact integers certified with zero floating-point operations.

| Exact Verification Pillar | Scope | Verified Exact Result | Proof Engine |
| --- | --- | --- | --- |
| `K1-E` minimax sweep (`q in 2..8, h in 2..18, B <= 64`) | `5,501` admissible triples | `4,738` feasible (`W = k`), `763` obstructed (`W = k + 1`), `85` in non-local band (`0` failures) | Lean kernel (theorem) + Python (`5,501` sweep) |
| Apple7 41-word tile (`1,312` words, `5,248` B) | All `27,070` distinct-field progressions | Old `(23,31)` `(H=8, W=10)` peaks at `8`, `K1 h=16` `(H=16, W=4, opt)` peaks at `4` sharp at `(13, 173)`, worst gather `10 -> 2` | Lean kernel (`H`, `W`, sharpness) + Python (`27,070` sweep, old) |
| Apple7 66-word tile (`2,112` words, `8,448` B) | All `43,599` distinct-field progressions | Old `(23,31)` `(H=8, W=18)` peaks at `8`, `K1 h=8` `(H=8, W=9, opt)` drops worst gather `18 -> 4`, progression peak `9` (honest caveat) | Lean kernel (`H`, `W`) + Python (`43,599` sweep, old) |
| Modular-wrap counterexamples for old `(23,31)` | `32` distinct wrapped addresses | Mod `32,768` `(1025, 0)` hits `32`-way, mod `8,192` `(372, 0)` hits `10`-way, mod `8,192` `(2761, 4176)` hits `16`-way | Lean kernel + Python |
| `K1-B` 2-digit lattice law (`B = 16, 32`) | All `8 + 16` odd coefficients | `0` mismatches vs `ceil(B / lam(c))`, `B = 16` opt `6`, `B = 32` opt `7` at `c in {5, 13, 19, 27}` | Lean kernel (law, `B = 16` opt, `c = 5` value) + Python (`B = 32` opt) |
| `K1-B` affine vs non-affine separation | `B = 16` (`256` w) and `B = 32` (`8,192` w) | All `1,024` normalized 3-digit affine pairs hit `W >= 8`, `g16` hits `W = 4 < 6` (kernel), `g256` hits `W = 7 < 8` (sound exe + Python) | Lean kernel (floor, `g16`, sound) + exe (`g256`) + Python |

## 3. Part I (Sampled): Live 32-Core Apple7 Metal GPU TGEM Measurements

Live Apple M1 Max (32-core Apple7 GPU) Metal benchmarks (`src/k1_apple7_tgem_bench.mm`, `128` threadgroups x `256` threads, `6,000` iterations, `7` randomized-order trials, RNG seed `20261227`) are recorded in `data/part_i_apple7_metal.json` and `data/part_i_apple7_metal.csv` with `oracle_class: sampled` and are never used in any Part E proof.

Device functional verification checked all `23,232` words across all six layouts (`k1_41_h16`, `k1_41_h8`, `k1_66_h8`, `k1_66_h16`, `old_23_31`, `nonaffine_g256`) with `0` mismatches, exact inverse recovery, and `100%` row preservation.

The gather rows below compare against the old `(23,31)` layout's worst gather (`18 -> 4` and `10 -> 2`). Comparing each layout's own worst measured distinct-field case gives `2.22x` (66-word) and `2.60x` (41-word). Plain linear addressing also runs faster on the 66-word gather (`1.80` ms vs `2.30` ms for `k1_66_h8`), while suffering `32`-way conflict on stride-32 gathers.

| Benchmark Group (Mode) | Baseline `(23,31)` or `c=23` | Candidate `K1` or `g256` | Exact Median Ratio (Exact `Fraction`) | Throughput Shift |
| --- | --- | --- | --- | --- |
| 66-word old-worst gather (`18 -> 4`, precomp) | `9,367,833` ns (`0.336` TB/s) | `k1_66_h8`: `2,303,958` ns (`1.365` TB/s) | `4.066x` (`3122611/767986`) | `k1_66_h16` hits `4.698x` (`1.578` TB/s) |
| 66-word old-worst gather (`18 -> 4`, inline `% 66`) | `9,326,125` ns (`0.337` TB/s) | `k1_66_h8`: `2,391,584` ns (`1.315` TB/s) | `3.900x` (`9326125/2391584`) | `k1_66_h16` hits `4.203x` (`1.418` TB/s) |
| 66-word same-field `s = 66` (`8 -> 8`, precomp) | `3,902,750` ns (`0.806` TB/s) | `k1_66_h8`: `3,716,750` ns (`0.846` TB/s) | `1.050x` (matched budget) | No column regression |
| 66-word negative control `s = 32` (`1 -> 9`) | `1,232,667` ns (`2.552` TB/s) | `k1_66_h8`: `4,216,834` ns (`0.746` TB/s) | `0.292x` (predicted slowdown) | Honest negative control |
| 41-word old-worst gather (`10 -> 2`, precomp / inline) | `5,252,250` / `5,252,625` ns | `k1_41_h16`: `1,263,167` / `1,970,833` ns | `4.158x` precomp / `2.665x` inline | `0.599 -> 2.490` / `1.596` TB/s |
| 41-word favorable `s = 33` (`8 -> 3`, precomp) | `4,178,083` ns (`0.753` TB/s) | `k1_41_h16`: `1,632,708` ns (`1.927` TB/s) | `2.559x` (`596869/233244`) | Sharpness `(13,173)` hits `1.273x` |
| 41-word controls (`s = 32` neg / `s = 41` col) | `1,232,250` / `4,178,125` ns | `k1_41_h16`: `1,799,375` / `8,474,625` ns | `0.685x` / `0.493x` (expected) | `k1_41_h8` on `s = 41` hits `0.844` TB/s |
| 4 KiB worst witness (`c = 23` `8` vs `c = 5` `7`) | `3,718,500` ns (`0.846` TB/s) | `affine2d_c5`: `3,256,125` ns (`0.966` TB/s) | `1.142x` (`9916/8683`) | Matches exact `8/7 = 1.143x` |
| 32 KiB wrapped `(2761, 4176)` (`16 -> 3`, pre / inl) | `8,252,208` / `8,511,750` ns | `nonaffine_g256`: `1,709,375` / `2,257,292` ns | `4.828x` precomp / `3.771x` inline | Minimax worst `8` vs `7`: `1.259x` |

## 4. Formal Verification, Scope Boundaries, and Authorship Split

- **Pure-`Init` Lean `v4.36.0` package (`lean/`, `10` modules, `3,624` LOC):** Authored by Claude Code `claude-opus-5-6` (`--effort high`), routed `ROUTE_GREEN` via `ant-router` (`6da73fa34e4a3b5b3bae1cdabd27cd23cce691b359cb124d8c3bb45bbfde8cf7`). Built with `warningAsError = true` and `leanchecker --fresh`.
- **Lean axiom and signature audit:** `Check.lean` and `CheckSignatures.lean` verify `33/33` headline theorems (`6` literal `[]` axioms, `27` `[propext, Quot.sound]`), `14` definition locks, and `722/722` proof-library constants (`0` forbidden axioms, `0` `Classical.choice`).
- **Kernel vs compiled vs Python boundary:** Kernel proofs cover `K1-E`, `(32, 41, 16)` impossibility, all four Apple7 `(H, W)` upper bounds with `(32, 41, 16)` optimality, sharpness `(13, 173)`, three wraps, affine floors, `g16`, and `checkTable8192_sound`. Compiled `check_k1_certs` and Python run `checkTable8192 g256 7 = true`. Python covers the `5,501`, `27,070`, `43,599`, and old `(23,31)` sweeps.
- **Exact-`Fraction` verifier, fault suite, and live Metal benchmark (`verify_k1_banked_sram.py`, `src/`):** Authored by Gemini Neon (`accelerators`), keeping Regular Codex `gpt-6.2-sol` clean-room uninvolved for independent verification.
- **Embedded `counterfactual-harness` (`vendor/`, MIT, `11` pinned files incl. `COUNTERFACTUAL_HARNESS_LICENSE`):** Grades read-only `data/k1_verdict.json` (`eps = 1/20`, `FLOAT_FORBIDDEN`): `0/10` decoys pass, `4/4` symmetries have `max_drop = 0`, `6/6` controls pass, `84,341` exact Part E frames match, `all_gates_passed = true`, and `final_score = 0.506168912660` (hard-zeroed on any failure).

## 5. Reproduction

Run the full isolated verification suite from this directory:

```sh
./r4.sh
```

`r4.sh` enforces pre-Python symlink bans (`-type l` and `[ ! -L lean/.lake ]`), strict `SHA256SUMS` line validation (`^[0-9a-f]{64}  [A-Za-z0-9_./-]+$`), bidirectional completeness, a Stage 1 `lean/` and `vendor/` tree-digest pin, and string-aware Lean token hygiene.

It then runs `lake build` (from scratch when `lean/.lake` is absent), `leanchecker --fresh`, exact `Check.lean` / `CheckSignatures.lean` / `check_k1_certs` stdout digests, 3-mode `-I` parity of `verify_k1_banked_sram.py`, `81/81` kind-pinned planted faults across `60` error codes, `counterfactual-harness` grading and self-test, and a final `SHA256SUMS` check.
