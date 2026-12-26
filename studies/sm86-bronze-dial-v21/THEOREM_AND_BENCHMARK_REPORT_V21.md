# Bronze Dial v2.1: Law S2, the full-drain obstruction, and three new Lean theorems (sm_86)

2026-12-26. CPU only: no GPU run, no push. Every input is a v2 file pinned by hash. All timings are v2's recorded medians (one RTX 3080 Laptop GPU).

## Result

| Gate, fixed before scoring | v2 Law S | **S2, 36 rows, 3 constants** | S2 + w (36 rows + 1 constant from N=64 full drains) |
|---|---|---|---|
| G1. H, 186 probes, median < 2 % | 0.938 % | **0.923 % pass** | same |
| G2. H, zero reversals | 2 / 404 | **0 / 414 pass** | same |
| G3. W, 843 kernels, median < 2 % and zero reversals | 2.354 %, 0 / 829 | **1.665 %, 0 / 829 pass** | 1.014 %, 0 / 829 pass |
| G3b. The 288 full-drain rows of W, median < 2 % | 5.821 % | **7.815 % fail** | **1.175 % pass** |

**The 36 rows do not solve the full drain.** G3 passes for S2 because 555 of its 843 rows contain no full drain. On the 288 that do, S2 is
worse than v2. By the decision rule in `PREREGISTRATION_V21.md` this is the obstruction case, proved below.

- Leave one N out, 222 static probes: median 0.470 %, max 4.202 % (v2: 0.954 %, 6.300 %).
- Permutation nulls on H, 2,000 draws each: best 35.46 % within N, 24.50 % within (N,B). p = 0.0005 for both, the smallest possible value.
- Worst H error: 5.93 % at N=120, B=6, lag 5. Worst W error for S2 + w: 5.03 % at N=16, B=3, linear.
- H and W were never fitted, but they were not blind: v2's residual summaries had been read before S2 was designed.
- v2's isolation set was not rescored. Its timings are not in the v2 directory.

## Law S2: what the machine does

Stall counts, scoreboard masks and wait literals are read from the binary. Three things are new relative to Law S.

1. **One queue, program order.** A load waits behind every copy request issued before it.
2. **Loads delay copies.** Each `LDS.128` takes the shared-memory port from arriving data for `pd` cycles. Copies in flight land that much later, unless the return stream has idle time to absorb it.
3. **Two rates are fixed, not fitted.** Load occupancy is 4 cycles (512 B at 128 B/clk, the published GA10x L1 width). Copy spacing is 16 cycles (512 B at 32 B/clk; no NVIDIA figure was found, v2 measured 31.93).

| Constant | Value (cycles) | Source |
|---|---|---|
| occ, load occupancy | 4 | fixed |
| gap, copy spacing | 16 | fixed |
| lat, copy latency | 252.25 | 36 rows |
| lds, load result latency | 28.75 | 36 rows |
| pd, port time taken per load | 2.25 | 36 rows |
| w, extra occupancy per load in a sustained quiet run | 4.5 | N=64 full drains only |

Training loss falls from 0.0204 (Law S, four fitted constants) to 0.0090 (three). All 18 starts reach the same optimum.

**Search record.** About 20 variants were compared on the 36 rows before the freeze (`exploration_s2.cpp`). Best losses: Law S form 0.0202, program-order queue alone 0.0205,
latency growing with queue length 0.0150, loads delaying every copy in flight 0.0117, the same with idle time absorbing the delay 0.0090 (chosen, two rates fixed).
Variants with one or two more free constants reached 0.0081 to 0.0087 and were not chosen. The form of w was picked on the N=64 arm.

**Cause of the G2 reversal.** At B=6, a depth-5 pipeline is latency-bound with almost no idle time (5 x 64 = 320 against a 322.7-cycle round trip), so every delay caused by a load lengthens the round trip. Depth 6 has one spare tile that absorbs it. Law S has no such delay and saw a tie. S2 with pd = 0 refitted on the 36 rows returns to near ties of 0.1 to 0.4 %, in the wrong order at five of the six sizes. S2 gets the order right but overstates the gap: 10.3 % and 10.6 % predicted, 3.1 % and 3.2 % measured.

**Cause of the G3 error: a sink rate, not a restart.** Draining the queue costs nothing measurable. On the N=64 arm:

| Program after `wait_group(0)` | Copies in flight during the sinks | Error without w, B = 2 to 8 |
|---|---|---|
| `W R W R W R ...` (interleaved) | yes | -1.7 to 0.0 % |
| `W W W W ...` (batched) | none | -3.7 to -10.6 % |

The missing time is about 15 cycles per tile after the first. Back-to-back loads run at 8.5 cycles each (60 B/clk), not 4. The brief's drain or barrier restart latency is not supported.

**The audit's constants.** tau_r = 68.33 and tau_w = 24.71 used as gap and occ, with the rest refitted on the 36 rows, give a loss of 0.0276 against 0.0090. They were estimated for a different queue model.

## Why 36 rows cannot determine the full drain

Call loads issued while every requested copy is already retired a *quiet run*. It is a property of the instruction order alone.

**Lemma.** `w` enters the law only at the fifth and later loads of a quiet run. The longest quiet run is 4 loads in all 36 training rows (and in all 186 H rows). In the 288 full-drain rows it is 8 to 28. So the 36 predictions are the same function of the other constants for every value of w.

1. **Fisher information.** With y = T(theta, w) + noise, I = J' S J for any noise precision S. The w column of J is zero, so I_ww = 0 exactly, for any noise level and any number of repeats. The rank at the fitted point is 5 of 6 with right-hand slopes and 4 with left-hand slopes (occ sits on a kink, see below). In both cases every one of the 24 drain rows tested raises it by one.
2. **Two-point bound.** The training data have the same distribution under w = 0 and w = 4.5, so any procedure outputs the same prediction P for a drain row. Then max(|P/T0 - 1|, |P/T1 - 1|) >= (T1 - T0)/(T1 + T0). The median of this bound over the 288 rows is **3.57 %**, its maximum 4.95 %. No 36-row method can promise 2 % there.
3. **One constant is enough and one is needed.** Zero constants fail by item 2. With w = 4.5 cycles per load, or **18 cycles per tile after the first**, G3b passes. Single N=64 rows give w = 5.0 to 5.125 for B = 4 to 8, and 7.4 and 6.0 at B = 2 and 3. After the fact, on every fourth drain row, any w from 4.1 to 6.1 would have passed.

A second degeneracy affects the shared constants. For every occ from 2 to 4 cycles with occ + lds = 32.75, all 35 training kernels get identical predictions. Up to occ = 10 the loss stays within 0.0084 to 0.0090. That is why occ and gap are fixed at hardware widths. This bound holds inside the S2 family; it is not a statement about every conceivable model.

## Lean: `BronzeDialQueueTheoremV21.lean`

Lean 4.37.1, core only. **70 / 70 theorems, 0 errors, 0 warnings, 0 `sorry`**, and `leanchecker --fresh` exits 0. `#print axioms` on every theorem
lists nothing outside `propext`, `Classical.choice`, `Quot.sound`. The first run passed; two witnesses were then added to show the new hypotheses are satisfiable
(`byte_attained`, `ping_pong_ports`), and the final file was checked again. Both `if_pos` and `if_neg` were deprecated and are replaced by `ite_eq_left` and `ite_eq_right`.

- **Theorem 3, knee in bytes.** `S`-byte tiles, `R` bytes per cycle, hold `L`: `b` slots reach the drain rate on every tile iff b >= ceil(L R / S). Scaling is exact with ceilings: depth(k S) = ceil(depth(S) / k). Below the knee one more slot is strictly faster.
- **Theorem 4, swizzle.** `bank = col ^^^ row` is conflict-free for every row warp and column warp of a 32x32 tile, for general 2^k tiles, and at strides 1, 2, 4, 8, 16, 32. The storage map is injective, and (r,c) and (c,r) share a bank. Unswizzled stride 32 has degree 32.
- **Theorem 5, double buffer.** With two buffers and more than two tiles, the schedule is hazard-free with load vector `[1, 2, .., 2, 1]` iff lead >= 1 and lag <= b - 1. Any one-port schedule finishing in n + 1 steps is this one. One buffer needs 2n steps.

### Two statements in the brief are false as written
- **"1024-byte tiles saturate at B = 6."** With v2's constants the knee is **6 at 2048 bytes, 11 at 1024 and 21 at 512** (`sm86_table`). The measured knee of 6 belongs to 2 KiB tiles. Smaller tiles are stopped at depth 8 by the eight group credits, not by saturation. No 1024-byte depth sweep was recorded.
- **"Conflict-free at any power-of-two stride."** True up to stride 32, which is what `row < 32` allows. Beyond that it fails: 2 passes at 64, 4 at 128, 32 at 1024 (`pow_two_iff`, `wide_degree`). The swizzle also needs 31 and 32 passes at strides 31 and 33, which are free without it.

## `branchless_ptx_synth.hpp` v2.1

- New: `saturation_depth`, `optimal_depth(tile_bytes, latency, drain)` (knee capped at 8 credits), `AutoLag`, `swizzled_smem_col`, `swizzled_smem_word`. Integer rationals only. Invalid or overflowing input returns 0.
- `g++ -std=c++20 -O2 -Wall -Wextra -Werror` is clean. **1,518 / 1,518** recorded programs reproduced, now including the interleaving of waits. **576 / 576** mutants rejected. 32 row and 32 column warps conflict-free.
- The programs are recovered from the sm_86 tapes, because `programs.csv` lies outside the permitted directory.
- nvcc for sm_86, compiled and not executed: 64 literal `DEPBAR.LE` per kernel, depth 6 for 2048-byte and 8 for 512-byte tiles, no branches.

## Replay

`./r4.sh` (about 30 s) refits, rescores, reproves the rank statements and runs the C++ and sm_86 checks in three Python modes. `./lean_check.sh` runs Lean through the host guard.
