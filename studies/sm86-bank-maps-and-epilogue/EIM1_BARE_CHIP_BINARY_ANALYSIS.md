# EIM-1 read as raw pulses: what survives against EE baselines

2026-12-26. CPU only. Numbers are in `r4_stdout.txt` (38,582 checks). Statements marked **[Lean]** are kernel-checked in `Eim1BareChip.lean` (22 theorems, core Lean 4.37.1).

## Answer

**No EIM-1 artifact gives a better wire code, clock, bank map or clockless language than known practice.** Each one is either identical to a known construction or strictly beaten by one.

| Axis | Verdict | Deciding fact |
|---|---|---|
| 1. Dot wire as a line code | Collapses | The dot wire is plain NRZ. The clock grammar is a (0,k-1) run-length code at Shannon capacity. |
| 2a. Golden bank map | Loses | Every rotation hash, golden or not, has a stride up to 1024 that puts lanes 1 to 31 in one bank. 11,463 of 16,384 multipliers have a lower mean. |
| 2b. Golden pulse clock | Trade, not a win | It has the largest possible spectral peak. It is quiet at low frequency, but so is any evenly spaced train, and a plain clock is quieter. |
| 3. `[1,2,2,2,1]` pulse protocol | Optimal only below 52 cycles of latency | At 252.25 cycles it is 2.34 times slower than depth 8 (10,527 against 4,490 recorded cycles). |
| 4. Hume clock as clockless logic | Collapses | It is max-plus timing analysis. Its outputs do not change under retiming, so they cannot guide it. |

Four results from the tests are useful. None depends on the golden ratio or on the EIM-1 archive.

1. **The stride-64 wall can be removed for aligned accesses** with `bank = (x + 23*(x>>5) + 31*(x>>10)) & 31`. All powers of two up to 1024 take one pass, and the worst stride takes 8 passes instead of 32.
2. **For unaligned accesses the wall is a theorem.** With 32 banks, at most one power-of-two stride can be conflict-free from every base, whatever the map.
3. **One wait per tile removes the empty-queue penalty.** v2.1's own records show 12.0 % and 17.5 % fewer cycles with the same transfers and buffers.
4. **A 32-bank map exists that is conflict-free at every stride from base 0**, with no limit on the stride. It needs a lookup table, so it is an existence result.

Novelty: N0 = known, N1 = a new combination or corollary here with no priority claim, N2 = candidate new result. **There is no N2 in this report.**

## Corrections to the brief

- `R_B` is not a channel rate. It counts the bits the dot wire *loses* per burst.
- `12641/14336` belongs to the vow's position tags (q = 7, 11 words). It is not a property of the Lear cube, which catches every single flip.
- `(a*n + b) mod 32` with odd `a` only renames the banks. Its conflicts equal those of plain low-order bits at every stride **[Lean]**.
- The `w = 4.5` penalty comes from the wait literal, not from the pulse pattern.
- Law S2 ranks depth 6 ahead of 8 by 18 cycles. The recorded run has 8 ahead of 6 by 16 cycles (0.4 %). The model's strict optimum at 6 is not real.

I also expected the LFSR to give the lowest supply ripple. The simulation showed the opposite below f = 1/8, and the report follows the simulation.

---

## Axis 1. Dot timing as a wire code

**The dot wire is NRZ (N0) [Lean].** Queue `q`, arrival `a`, dot if `q + a > 0`. Sending bits as arrivals of 0 or 1 returns the same bits, so all `2^n` patterns occur and capacity is exactly 1 bit per slot. Larger bursts add nothing: `2,0` and `1,1` give the same dots from any queue.

**What `R_B` is (N1).** Let `g(x) = x + .. + x^B` and `lambda = min g(x)/(x-1)`, reached at `x*`. Put `p_a = lambda^-[a>0] x*^(a-1)`. The weights sum to one, and `lambda = g'(x*)` gives mean load `sum a p_a = 1`. Hence entropy per slot is `P(a>0) log2 lambda`. So `R_B` is the arrival source's entropy per burst at load one, where the server never idles and the dot wire is constant. At B = 2 the source sent on two level wires carries 1.4897 bit/slot at 1.5349 bit/transition. NRZ on the same wires carries 2 at 2.

**Bounds that hold for every code (N0).**
- *Finite.* From a known line state, `M` distinct words of `n` slots have `M` distinct transition vectors. Their total transition count is at least that of the `M` lightest vectors. 256 words on 9 wires need 837/256 on average, and bus-invert spends exactly that.
- *Asymptotic, with gaps of at most k slots.* Gap entropy at mean `m` is at most `log2 g(x) - m log2 x`, which gives the last column below. No entry can exceed 1. (1,7) and (2,7) also enforce a minimum gap, which this bound ignores.

| Code | bit/slot | bit/transition | longest gap | single flips caught in block | share of bound |
|---|---:|---:|---:|---:|---:|
| NRZ | 1.0000 | 2.0000 | none | 0 | 1.000 |
| **EIM dot wire** | 1.0000 | 2.0000 | none | 0 | 1.000 |
| Manchester | 0.5000 | 0.6667 | 2 | 1 | 0.776 |
| MFM, (1,3) RLL | 0.5000 | 1.3333 | 4 | 0.75 | 0.815 |
| 8b/10b | 0.8000 | 1.3082 | 5 | 0.6461 | 0.564 |
| 64b/66b | 0.9697 | 1.9104 | 66 | 0.0303 | 0.784 |
| 4-PPM / 64-PPM | 0.5000 / 0.0938 | 1.0667 / 3.0007 | 6 / 126 | 1 | 0.466 / 0.434 |
| Bus-invert 8+1 | 0.8889 | 2.4468 | none | 0 | 0.843 |
| T0 32+1, random data | 0.9697 | 2.0000 | none | 0 | 0.821 |
| NRZ + 1 parity per 64 | 0.9846 | 1.9692 | none | 1 | 0.854 |
| (1,7) / (2,7) RLL at capacity | 0.6793 / 0.5174 | 2.3053 / 2.3431 | 8 | n/a | 0.769 / 0.821 |
| (0,1) / (0,2) / (0,4) RLL at capacity | 0.6942 / 0.8791 / 0.9752 | 0.9594 / 1.4216 / 1.8129 | 2 / 3 / 5 | n/a | 1.000 |
| **EIM clock, complemented, k = 2 / 3 / 5** | same | same | same | n/a | 1.000 |
| **EIM vow tags** | 0.9460 | 1.8921 | 12 | 0.8818 | 0.734 |
| **EIM Lear cube [64,27,8]** | 0.4219 | 0.8438 | none | 1 | 0.171 |
| Counted block 64/66 + parity | 0.9697 | 1.9368 | 7 | 1 | 0.855 |
| Counted block 75/77 + parity | 0.9740 | 2.0929 | 12 | 1 | 0.876 |
| Counted block 64/80 + parity | 0.8000 | 1.4654 | 3 | 1 | 0.925 |

8b/10b also catches flips later through running disparity. T0 spends no transitions while an address count runs (binary 1.998, Gray 1); the EIM grammar has no address predictor.

**Verdicts**
- *Clock grammar.* "No k long beats in a row", complemented and read as transition marks, equals the (0,k-1) run-length constraint. Rate and mark density agree to 1e-9 with the constraint graph. Kautz used Fibonacci codes for clock recovery in 1965. **N0.**
- *Vow tags.* This is the only EIM entry that no named line code beats on all four measures. A counted block with one parity bit does: more rate, more bits per transition, the same gap, all flips caught. **Dominated.**
- *Lear cube.* Extended BCH [64,45,8] has the same distance and 18 more bits (distance certified by enumerating all 2^19 dual words). **Dominated.**
- *Return grid.* `g_24 = 144`, against 2^24 - 1 for a 24-bit counter, which is 116,508 times finer. For n divisible by 4, `5 g_n^2 = L_n - 2`, so the grid grows only like the square root of the clock's state count. **Dominated.**

**Side result (N0 method).** The counted 64/66 block beats 64b/66b on rate (tie), energy, gap (7 against 66) and detection (1 against 0.03). It has costs the four measures miss: no DC balance, a 66-stage counting codec, and an undetected error can corrupt the whole block. The same caution applies to 64/80 against 8b/10b.

---

## Axis 2a. Bank maps for 32 lanes and 32 banks

Passes needed = most lanes in one bank. All strides 1 to 1024 are counted equally. *Aligned* means base 0. For the digit maps any base that is a multiple of 1024 words behaves the same.

| Map | worst (aligned) | mean (aligned) | free strides | strides 1, 2, 4, .., 1024 | worst / mean, any base 0..1023 |
|---|---:|---:|---:|---|---:|
| Low bits; also `21a+13` | 32 | 3.5000 | 512 | 1 2 4 8 16 32 32 32 32 32 32 | 32 / 3.5000 |
| XOR swizzle, v2.1 | 32 | 3.2021 | 47 | 1 1 1 1 1 1 2 4 8 16 32 | 32 / 3.0883 |
| XOR fold, 3 digits | 32 | 4.0684 | 12 | all 1 | not run |
| Golden wheel / golden hash | 32 (stride 610) | 2.6777 | 17 | 2 2 2 2 4 4 3 2 2 2 3 | 32 / 2.6375 |
| Golden row turn | 15 | 2.8486 | 4 | 1 1 3 2 2 2 2 2 2 4 4 | 16 / 2.8476 |
| Fibonacci digit skew 21, 13 | 15 | 2.8154 | 11 | all 1 | 16 / 2.8384 |
| Polynomial x^5+x^2+1 | 14 | 3.4551 | 26 | all 1 | 24 / 3.4778 |
| **Digit skew 23, 31** | **8** | 2.8057 | 11 | all 1 | **8 / 2.8086** |
| Prime logarithm mod 31 | **1** | **1.0000** | **1024** | all 1 | not run (base 0 only) |
| 37 banks, `x mod 37` | 32 | 1.8174 | 997 | all 1 | same at any base |

**Does a Fibonacci swizzle break the wall? Yes from an aligned base, but not because it is Fibonacci.**
- Write the address in base-32 digits and use `d0 + a d1 + b d2 mod 32`. For stride 2^k the lane index splits into a low part, which moves in steps of a power of two, and a high part, which an odd multiplier keeps distinct below that step. So **all 256 odd pairs** pass at every power of two **[Lean]**. This is skewed storage, known since 1971. **N0.**
- Among the 256 pairs, (21,13) is beaten by 76 on the mean and by 57 on the worst case. The best pair is (23,31). It was chosen by exhaustive search over aligned strides, and its worst case is still 8 over all bases 0 to 1023, which were not used in the choice. **N1.**
- It costs five integer operations against three, and it permutes each 32-word row in place. The golden wheel does not, so it would also need a second row map.
- It is not a free default. Low bits need 1 pass at every odd stride from every base; the skew averages 2.81 there and needs 2 at unaligned unit stride.

**Theorem: no rotation escapes (N1, from Dirichlet) [Lean].** For every multiplier `K` and modulus `M`, some stride `s <= 1024` sends lanes 1 to 31 to one bank.
*Proof.* Put the 1025 points `K j / M mod 1` into 1024 equal bins. Two share a bin, so their index difference `s` moves the point by less than 1/1024. Lanes 0 to 31 then span less than 31/1024 < 1/32 of the circle, on one side of zero. ∎
The golden ratio is the number hardest to approximate, which only decides *which* strides fail: 610 and 987, both Fibonacci.

**Theorem: one stride per doubling chain (N1) [Lean].** Let `f` map addresses to 32 banks. If stride `s` takes one pass from every base, then no stride `2^t s` with `t >= 1` does.
*Proof.* Lanes 0..31 and 1..32 both fill all 32 banks, so `f(x + 32 s) = f(x)`. If `t < 5`, lane `2^(5-t)` of stride `2^t s` lands on `x + 32 s`. If `t >= 5`, lane 1 lands on a multiple of `32 s`. Either way it meets lane 0. ∎
So at most 512 of the strides 1..1024, and at most one power of two, can be free from every base. Low bits reach 512, so **no swizzle beats plain interleaving on that count.** Vector-machine papers state the related one-family limit for linear maps. This version covers any map.

**Theorem: from base 0 every stride can be free (N0 mathematics, N1 use) [Lean].** Give each prime up to 31 a value mod 31 (2:1 3:5 5:12 7:20 11:26 13:28 17:9 19:16 23:19 29:23 31:30), let the bank be the sum over the prime factors of the address, and give address 0 the last bank.
*Proof.* The sum turns products into sums, so lanes `i = 1..31` get `h(s) + h(i)`, and the 31 values `h(i)` are distinct. ∎
Bijections of this kind come from work on Graham's problem (Forcade and Pollington 1990). In hardware, bank = `(h(stride) + h(lane)) mod 31` takes two small tables, but the row index needs a full table and the fullest bank holds 1075 words instead of 1024.

## Axis 2b. Golden pulses against a clock and an LFSR

| Train | largest line / AC power | peak to mean | window spread | edges per pulse | worst ripple | worst ripple, f <= 1/8 |
|---|---:|---:|---:|---:|---:|---:|
| LFSR, 512 of 1023 | 0.0020 | 0.00 dB | 39 | 1.000 | 21.37 | 21.37 |
| Balanced, 512 of 1023 | 0.8106 | 26.17 dB | 1 | 1.996 | 3.71 | 1.38 |
| One block, 512 of 1023 | 0.8106 | 26.17 dB | 511 | 0.004 | 34.41 | 34.41 |
| **Golden, 987 of 1597** | 0.7457 | 27.75 dB | 1 | 1.236 | 3.12 | 1.60 |
| Clock 1010.. | 1.0000 | 30.10 dB | 1 | 2.000 | 3.71 | 0.52 |

Ripple is peak to peak in units of one pulse's step, for one resonance with Q = 5 and 64 frequencies. The golden row has a higher pulse rate (0.618) than the others (0.5).

**Theorem: golden pulses have the worst possible spectral peak (N0 lemma, N1 use).** For prime `N` and `p` pulses, every nonzero line obeys `|X_k| <= sin(pi p/N) / sin(pi/N)`, and the balanced word reaches it.
*Proof.* `X_k` is a sum of `p` distinct N-th roots of unity. Its length in any direction is largest for `p` neighbouring roots. A balanced word's pulse positions are `k` times an interval mod `N`, so one of its lines sums neighbours. ∎
All 330 words at (11,7) and 1,287 at (13,8) confirm the bound. Equality holds only for multiplied intervals, 55 and 78 words. The LFSR is the opposite extreme: its autocorrelation is exactly 256 at every shift, so all lines are equal, which is the least peak Parseval allows.

When `p` and `N` are coprime, the balanced spectrum is a **permutation** of the spectrum of one long pulse. Even spacing removes no power. It moves the strong lines away from low frequency.

- *EMI peak:* at equal length and pulse count the balanced train loses to the LFSR by 26.17 dB. The golden train's own peak is 27.75 dB above its mean line.
- *Low-frequency droop:* golden beats the LFSR at all 16 tested frequencies up to 1/8, by 12.4 times at 1/64. The plain clock beats golden at all 16.
- *Resonance at the golden tone, 0.382:* golden 1.66 against 1.69 at Q = 2, then worse: 3.06 against 2.89 at Q = 5 and 20.29 against 8.70 at Q = 40.
- *Is the golden density special?* No. Of 70 balanced densities, 11 have lower worst ripple and 18 lower ripple below 1/8.
- *Edges:* at density above one half a balanced word isolates every gap, so it has the most edges possible for its pulse count.

A balanced word is what a first-order sigma-delta modulator or Bresenham divider emits for a constant input. **N0.**

---

## Axis 3. Issue and retire pulses

Four 512-byte copies per tile, at most 8 credits, Law S2 with `w = 4.5`. The bare-word model is within 3.0 % of v2.1's recorded cycles at all eight depths and within 1.6 % on the four full-drain runs.

- **In unit beats, `[1,2,2,2,1]` is the unique shortest schedule** with one port per wire (exhaustive to 6 tiles; proved for all sizes in v2.1).
- **In cycles it is not.** Over every legal word of 4, 6, 8 and 10 tiles, the model optimum is unique: issue to depth d, then alternate, `R^d (WR)^(N-d) W^d`. On 4 tiles ping-pong takes 756.00 cycles and `RRRRWWWW` takes 576.00.
- **Where double buffering is enough.** Over all 1,430 words of 8 tiles, depth 2 stays optimal up to a copy latency of 52 cycles. The machine has 252.25.
- **Current steps do not rescue it.** All nine nondominated words have the same largest change between neighbouring 64-cycle windows (64 busy cycles, set by start-up). Ping-pong lowers the peak window from 80 to 75 and takes 65 % more cycles.
- **Loop law (N0).** Cycles per tile follow `max(64, 320.25 / C)`: exact at C = 1, 2, 6 and 8, and 0.7 % to 11 % above it at C = 3 to 5, where load interference has no idle time to hide in.
- **As a language it is silent at its best.** Cap C allows `2 log2(2 cos(pi/(C+2)))` bits per tile of ordering freedom, 1.8552 at C = 8. The fastest word is unique, so using that freedom costs time.

**The empty-queue penalty (N1).** The penalty needs more than one tile retired after a wait for *everything*. If each retire waits for its own tile, no word can trigger it.

| 64 tiles, full drains | one wait for all | one wait per tile | saving |
|---|---:|---:|---:|
| Depth 4, recorded | 9,851 | 8,665 | 12.0 % |
| Depth 8, recorded | 8,186 | 6,752 | 17.5 % |
| Depth 8, rolling word, for scale | 6,488 | 4,490 | 30.8 % |

With one wait per tile, all 1,430 words take the same time for `w = 0` and `w = 4.5`. Such programs carry zero Fisher information on `w`: the fix also hides the constant.

---

## Axis 4. Hume clock as clockless logic

- **Same object as a timed marked graph (N0).** Event times of a five-stage Muller pipeline, simulated gate by gate with C-elements, equal `max(t_(i-1)(k), t_(i+1)(k-1)) + delay` in all 91 events. Elastic circuits and latency-insensitive protocols use the same graphs with register tokens.
- **`p_v = (h - d_v)+` is two ordinary timing passes (N0).** On an 8x8 array multiplier (192 nodes, 448 edges) it equals re-run analysis in 33,792 cases. There `d_v` is arrival time minus path delay from the late input, so one extra pass gives every `h`. Railway max-plus theory calls these distances the recovery matrix.
- **`det L` adds nothing on acyclic logic.** It is the product of tie counts (67,108,864 on a 4x4 multiplier, whose latest output is fixed by speeding up one edge). Two circuits with `det L = 2` need 1 and 2 edges, so it does not price a repair.
- **None of it can guide retiming [Lean].** Moving registers by `r` and shifting the schedule by `P r` leaves every slack unchanged. On the Leiserson-Saxe correlator all 80 legal retimings in range, with periods from 13 to 30, share one slack vector.
- **`2^f` orders.** One bit resolves a connected group of meetings, but logging the raw source times is cheaper (65 values against 128 for 64 meetings) and leaves nothing to resolve.
- **Dot = 1, absence = 0 cannot be clockless (N0).** A receiver without a clock must never see one codeword on the way to another, so no codeword may cover another. The empty word is covered by every word. The largest such code on n wires has `C(n, n/2)` words: 0.500 bit per wire at n = 2 (dual rail) and 0.948 at n = 64. NULL Convention Logic pays 2 wires and 2 transitions per bit for this.

**Hardware synthesis win: none.** The formulas also need known delays, the opposite of what delay-insensitive logic assumes.

---

## Why each result stops where it does

T1 = the tempting reading, rejected. T2 = the mechanism. T3 = the change that breaks it. T4 = where the chain stops.

| Result | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| Dot wire is NRZ | "2.54 bits per burst is a high rate" | `R_B` counts histories hidden behind one dot pattern | Cap bursts at 1 and the loss is zero | n binary slots have 2^n patterns |
| Clock grammar is RLL | "Golden timing is a new code" | It forbids k equal marks in a row | Swap marks and spaces and it becomes a clock-recovery limit | Shannon capacity of the constraint graph |
| Vow tags look nondominated | "It beats every line code somewhere" | The named list had no code with both a short gap and full detection | Add a counted block with parity and it loses on all counts | Single-flip detection needs distance 2, so at most 2^(n-1) words; vow has fewer and misses 11.8 % |
| Stride-64 wall | "XOR hashing is broken" | Two digits are folded and the third is dropped | Weight the third digit by an odd number and the aligned wall goes | From every base: 32 lanes, 32 banks, pigeonhole, one stride per chain |
| Golden hash fails | "phi avoids every resonance" | Being hard to approximate delays the bad stride | Replace phi by all 16,384 multipliers and each still fails | Dirichlet's theorem (pigeonhole on a circle) |
| All-stride map | "Contradicts the wall" | It uses products, and base 0 makes lanes products | Move the base by one word and lanes are no longer products | Unique factorization plus one bijection on 1..31 |
| Golden pulse spectrum | "Irrational spacing spreads the spectrum" | It permutes the lines of one long pulse | Use an LFSR: flat lines, but ripple rises 12 times at 1/64 | Parseval fixes total power. Neighbouring roots of unity give the largest line |
| Low-frequency quiet | "phi is optimal for droop" | Every window has the same pulse count within one | Change the density: 11 of 70 are better. A plain clock is better too | Counts are integers, so any train that is not constant has a spread of at least 1 |
| Ping-pong optimum | "Two buffers suffice" | Unit latency hides the round trip | Raise latency past 52 cycles and it loses | Credits in the loop divided by round-trip time |
| Empty-queue penalty | "Draining costs a restart" | One wait for all leaves loads with no copies in flight | Give each tile its own wait and it vanishes, as recorded | `I_ww = 0` for such programs. The *physical* cause of 8.5-cycle loads is not identified by these data |
| Lift formula, `det L` | "A new timing engine" | Shortest slack distance is arrival minus path delay | Retime the circuit and nothing moves | Slack is invariant under register moves |
| Clockless dots | "Silence can mean 0" | Silence also means "not yet" | Give each bit two wires and it works, at half the rate | Sperner's theorem on uncovered sets |

## Limits

- Energy counts transitions per wire. Coupling between neighbouring wires is not modelled.
- The ripple test uses one second-order resonance. It ranks pulse trains and does not predict volts.
- Bank results count passes, with strides weighted equally. Nothing was run on a GPU, and a real workload has its own stride mix.
- Exhaustive copy schedules stop at 10 tiles. Larger sizes use the same word family and v2.1 records from one laptop GPU.
- The spectral, entropy and self-timed results have written or cited proofs plus finite checks. They are not in the Lean file.
- Prior art was checked by web search. I read abstracts and later descriptions, not the full papers. No priority is claimed.

## Independent audit in `verify_eim1_bare_chip_binary.py`

The companion script `verify_eim1_bare_chip_binary.py` checks these axes independently. It agrees on the shared Axis 1 and 2a figures (bus-invert 2.4468, golden hash mean 2.6777 with 32 lanes in one bank at stride 610, polynomial map worst case 14, 37 banks 1.8174).

Its Axis 3 cycle counts are not comparable. It issues one 512-byte copy per tile but drains four loads, so its 3,044.25 cycles for 64 tiles at depth 6 is below the 4,096-cycle copy floor for 2,048-byte tiles. The recorded value is 4,506. It also lists 8b/10b detection as 100 %, which counts later disparity checks. The 64.6 % here counts the word itself.

## Prior art

- Clock-recovery Fibonacci codes: [Kautz 1965](https://doi.org/10.1109/tit.1965.1053772). On-chip Fibonacci bus codes: [Duan, Cordero Calle, Khatri 2009](https://people.engr.tamu.edu/sunilkhatri/projects-web/papers/duan-cacdesign.pdf).
- Low-power bus codes: [Stan and Burleson](https://www.isy.liu.se/edu/kurs/TSTE85/forelasning/[Stan97].pdf); [optimal memoryless bus codes](https://arxiv.org/pdf/0712.2640).
- Polynomial interleaving: [Rau 1991](https://doi.org/10.1109/ISCA.1991.1021601). Skewed storage (Budnik and Kuck 1971) and prime banks (Lawrie and Vora): [US 4,051,551](https://patents.google.com/patent/US4051551). Stride families: [Valero et al.](https://core.ac.uk/download/224976213.pdf).
- Colourings behind the all-stride map: [n-smooth numbers with n colours](https://arxiv.org/pdf/1902.00446), [obstructions to colouring arithmetic graphs](https://arxiv.org/pdf/2609.15081).
- Balanced words: [Sturmian words](https://en.wikipedia.org/wiki/Sturmian_word). Recovery matrix: [Goverde 2002 slides](https://i11www.iti.kit.edu/extra/amore/files/ressemoct2002/Goverde.pdf). Delay-insensitive codes: [Verhoeff 1988](https://link.springer.com/doi/10.1007/BF01788562).

## Replay

`./r4.sh` runs three Python modes at the same time in about 15 seconds. `./lean_check.sh` runs Lean and `leanchecker --fresh`. `python3 -I -B eim1_bare_chip_sim.py 2a` runs one section.
