# Statements, proofs and limits

## Model

Let `B` be a power of two, at least 4. Write the running sum as `B + x`. For `x <= 0` every integer `x` can be stored. For `x > 0` only even `x` can be stored. Rounding to the nearest stored value, with ties to the even mantissa, is

| exact offset `y` | `R(y)` |
|---|---|
| `y <= 0` or `y` even | `y` |
| `y > 0`, `y = 1 mod 4` | `y - 1` |
| `y > 0`, `y = 3 mod 4` | `y + 1` |

A word `w = t1 t2 ... tn` over a set `A` of integers acts by `x -> R(x + t1)`, then `t2`, and so on. A starting offset is legal if it can be stored. `A` is **free** if two different words over `A` always differ at some legal starting offset. The model has one boundary. It covers sums that stay between `B/2` and `2B`.

## Theorem 1: which sets are free

**Statement.** `A` is free if and only if all of these hold: `A` does not contain 0, `A` does not contain both signs, the positive part of `A` avoids `F1` to `F10`, and the magnitudes of the negative part avoid `N1` to `N7`.

Below, `z`, `u`, `e`, `d` stand for letters equal to 0, 1, 2, 3 mod 4. "Example" is a set caught by that pattern and by no other, with two words that have one map.

| Upward | Letters in `A` | Example and equal words |
|---|---|---|
| F1 | two different `z` | `{4,8}`: 4 4 = 8 |
| F2 | `z`, and different `a`, `b` not divisible by 4 with `a = b mod z` | `{1,4,5}`: 1 4 = 5 |
| F3 | `z`, an odd `a`, and `b` in another nonzero class mod 4 | `{2,4,5}`: 2 2 5 = 4 5 |
| F4 | two different odd letters in one class mod 4, and a letter in another nonzero class | `{1,5,6}`: 5 1 6 1 = 6 6 1 |
| F5 | an odd `a` and `2a` | `{1,2}`: 1 1 2 1 = 2 2 1 |
| F6 | `u`, `d`, `e` with `e = 2u mod (u+d)` or `e = 2d mod (u+d)` | `{5,6,11}`: 6 5 11 = 11 11 |
| F7 | `u`, `d` and different `e`, `f` with `e = f mod (u+d)` | `{5,6,7,18}`: 6 5 7 5 = 18 5 |
| F8 | `d`, and 1 or 2 | `{1,3}`: 1 3 1 3 = 1 1 3 3 |
| F9 | 1 and two different `e` | `{1,6,10}`: 1 1 1 6 1 6 1 = 10 6 1 |
| F10 | 2, `u`, and `e` other than 2 | `{2,5,6}`: 2 2 2 5 = 6 5 |

| Downward (magnitudes) | Letters in `-A` | Example and equal words (magnitudes) |
|---|---|---|
| N1 | two different even letters | `{2,4}`: 2 2 = 4 |
| N2 | an even `m` and different odd `a`, `b` with `a = b mod m` | `{1,4,5}`: 1 4 1 = 1 5 |
| N3 | 3, `z`, `u` | `{1,3,4}`: 1 1 3 = 1 4 |
| N4 | 3, `e` | `{2,3}`: 3 2 2 2 2 = 3 2 3 3 |
| N5 | 1, 2 | `{1,2}`: 1 1 2 1 = 1 2 2 |
| N6 | 3 and two different `u` | `{1,3,5}`: 1 1 3 1 = 1 5 |
| N7 | 3, `u`, and different `a`, `b` equal to 3 mod 4 with `a = b mod (u+3)`. One of them may be 3 | `{1,3,7}`: 1 1 3 3 = 1 7 |

**Lean.** `RneFree.complete` states this for every set of integers, finite or not. `complete_equal_length` gives the same answer when only words of equal length are compared and 0 is not in `A`. The only change with 0 allowed is that `{0}` itself is free at each fixed length (`fixed_all`).

**Outline.** For positive letters, put letters in front of a word one at a time. The output differences of the word then grow like a tape: a new letter `a` adds `a` symbols, and what it adds depends only on the letter and on one of three phases.

Two words have one map only if they write the same tape and end in the same phase. Each pattern gives an explicit second spelling. When no pattern occurs, the tape can be read back letter by letter.

For negative letters the tape is the list of how often each negative output occurs, and letters are added at the end. Mixed signs are handled by counting: long words of two block types have too few possible maps.

**Four letters are needed.** Among subsets of `{5,6,7,18}` only the full set fails to be free (`up_quartet`). The same holds for `{-3,-5,-7,-15}` (`down_quartet`).

**Sizes 1 to 20, checked in Python.** All 1,048,575 nonempty sets, for each sign:

| | Free, counting the empty set | Not free | Smallest bad sets with 2, 3, 4 letters |
|---|---|---|---|
| Upward | 611 | 1,047,965 | 25, 523, 1 |
| Downward | 2,749 | 1,045,827 | 51, 122, 2 |

The second downward quartet is `{3,7,9,19}`. The verifier checks two words for each smallest bad set, over the full finite range below. It decides each largest free set by a search on pairs of partial words.

Every set in the range contains one of the smallest bad sets or lies inside one of the largest free sets. The pattern table proposes those lists, and the direct checks confirm them.

## A finite range of starting values is enough

For words `w`, `v` let `N` be at least the sum of `|t| + 1` over the letters of each. If the results agree for all legal `x` with `-N <= x <= N + 3`, they agree for every legal `x`. This is `windowZ`. If also `4N <= B` and `2N + 3 < B`, every running sum in that range stays between `B/2` and `2B`, so the model matches the real format (`rangeZ`, `safeZ`). `fp32_down` and `phase_trap` are proved instances at `B = 2^24`.

## Theorem 2: group sizes for `{a, 2a}`

**Statement.** Let `a` be odd and positive, and `n >= 1`. Put two words of length `n` over `{a, 2a}` in one group when they have one map. Every group has size `C(s,k)` for some `0 <= k <= s` with `1 + 3s <= n + k`. Every such size occurs.

**Lean.** `class_size` gives the size of each group. `peak_bound` gives the inequality and `peak_sharp` gives a word for every allowed pair. `recurrence` and `initial` fix the number `c(n)` of groups:

`c(n+6) + 6c(n+3) + c(n) = 3c(n+5) + 3c(n+2) + 2c(n+1)`, starting 1, 2, 4, 8, 16, 32.

**Outline.** At certain places in a word a letter `2a` can be replaced by `a a` without changing the map. Doing this wherever possible gives one standard form for each map. If the standard form has `s` such places, a word of length `n` in the group keeps `2a` at exactly `k` of them.

| Length | Number of maps | Largest group |
|---|---|---|
| 10 | 858 | 4 |
| 32 | 507030013 | 1287 = C(13,8) |
| 64 | 79600155148395216 | 7726160 |
| 128 | 1856333674626772700391800852182968 | 352870329957600 |

The Python verifier counts the groups from raw maps to length 14 for `a = 1` and to length 10 for `a = 3, 5, 7`. It checks the counts to length 128 with generating functions, and the total number of words in each case.

## Mixed signs: an explicit pair

Lean proves that some pair exists (`mixed_collision`). The explicit pair below has a paper proof, and Python checks it for all 1,024 pairs with magnitudes up to 32.

Take `a, b > 0`, `g = gcd(a,b)`, `r = 2b/g`, `s = 2a/g`, `L = ra`. Let `P` be `a` repeated `r` times, `Q` be `-b` repeated `s` times, `U = PQ`, `V = QQPP`, `W = QPQP`. Let `D` be the total change of `U` far above the boundary, `T = 2s(b+1) + 4` and `K = L + T + 1`.

| Case | Two words with one map |
|---|---|
| `D > 0` | `U` repeated `K` times then `V`, and the same then `W` |
| `D < 0` | `V` then `U` repeated `K` times, and `W` then the same |
| `a`, `b` both even | `V` and `W` |
| `a = b` | `-b -b a a` and `-b a -b a` |

Both words use the same letters equally often and sum to zero.

**Proof.** From `x <= 0`, `V` and `W` never pass the boundary, and both return `x`. From `x >= T` neither reaches the boundary, and they agree because the first odd letter fixes the phase. So they can differ only between 0 and `T`.

*The size of `D`.* Let `e(t)` be 0 for even `t`, -1 for `t = 1 mod 4` and +1 for `t = 3 mod 4`. Far above the boundary, a letter `t` moves a multiple of 4 by `t + e(t)`. The exact sum of `U` is zero, so

`D = r e(a) + s e(-b) = (2/g) (b e(a) + a e(-b))`.

This is 0 only if `a` and `b` are both even or `a = b`. It is always a multiple of 4, because `U` sends multiples of 4 to multiples of 4 there: every odd letter lands on one, and if only one of `a`, `b` is odd, the block of even letters moves by `2ab/g`, a multiple of 4. From a start equal to 2 mod 4 only the first odd letter rounds the other way. That changes the total by 2 at most, so there `U` moves a start by between `D - 2` and `D + 2`.

*One use of `U` from `x > 0`.* Ignore the boundary for a moment and round as if the coarse grid went on below it. That run ends between `x + D - 2` and `x + D + 2`, and it never rises during `Q`. The real run is the same until some exact sum is at most 0. After that it stays at most 0, because only letters `-b` are left.

*Case `D > 0`: the threshold.* Here `D >= 4`, so the run on the endless grid ends at `x + 2` or higher. It never rises during `Q`, so all its values there are at least `x + 2 >= 4`, and no exact sum reaches 0. The real run is therefore the same, and `U(x) >= x + 2` for every legal `x > 0`.

From `-L` every step is exact, so `U(-L) = -L`. Let `m` be the largest start at most 0 with `U(m) <= m`. Then `-L <= m <= 0`. `U` keeps order, so a start at or below `m` stays at or below `m`. Every start above `m` rises by at least 1 at each use. After `K = L + T + 1` uses it is at least `m + 1 + K > T`. So after `K` uses of `U` no value lies strictly between 0 and `T`, and `V` and `W` agree on all of them.

*Case `D < 0`: everything meets.* Here `D <= -4`. From a legal `x > 0` the real run ends at most at `x - 2`, or it ends at most at 0, which is also at most `x - 2`. So `U(x) <= x - 2`. By order `U(0) <= U(2) <= 0`.

Let `0 < x < T`. Both `V` and `W` return 0 from 0 and keep order, so they send `x` to 0 or higher. Each has `2(r + s)` letters, exact sum zero and an error of at most 1 per letter. So both results lie between 0 and `H = T + 2(r + s)`.

After `H/2` uses of `U`, every start from 0 to `H` is at most 0. The values `0, U(0), U(U(0)), ...` never rise and never go below `U(-L) = -L`, so after at most `L` uses they stop at one value `p`. Take a start `y` from 0 to `H` and write `U^i` for `i` uses. With `h = H/2`, order gives `U^(h+L)(0) <= U^(h+L)(y) <= U^L(0)`. Both ends are `p`. So `h + L` uses send the whole range to `p`.

That is few enough, since `T/2 = L + s + 2` gives `h + L = L + T/2 + r + s <= L + T < K` when `r <= L + 2`, and `L = ra >= r`. So `V` then `U^K` and `W` then `U^K` both end at `p`.

*Case `D = 0`.* If both letters are even, all steps from a legal start above zero are exact. If `a = b`, then `-a` followed by `a` has the same effect once or twice.

The verifier finds `D < 0`, `D = 0`, `D > 0` for 376, 272 and 376 pairs. For 90 pairs it also writes both words out and compares every starting value in the finite range.

## Match between `{-1,-2}` and `{a, 2a}`

Let `a` be positive and odd. At each length, the groups for `{-1,-2}` over all legal starts have the same list of sizes as the groups for `{a, 2a}`. The groups themselves differ.

**Proof.** Write `A` for the odd letter and `B` for the even one. Read downward words left to right and upward words right to left. A word is a run of `B` only, or it starts with `i` letters `B` and one `A`. What follows that first `A` splits in one way into tokens `A`, `BA`, `BB` and at most one final `B`.

*Downward, the rule and its starting phase.* `BB` and `ABA` have the same effect from every `x <= 0` and from every multiple of 4 (`down_slot`). From `x = 2` they do not: `BB` gives -2 and `ABA` gives -3. So the rule may be used only where such starts are excluded. The first `A` does that. It sends each legal value to a multiple of 4 or to a value at most 0, and every token keeps this property. This is why the split starts after the first `A`.

*Downward, different token lists have different maps.* Replace each `BB` by `A` and `BA`. This leaves a list of tokens `A` and `BA`, with `c` tokens `BA`, and `f = 0` or 1 final `B`. Let `S` be the sum of all magnitudes in the word.

1. From `x <= 0` all steps are exact, so the map gives `S`.
2. If the word contains `A`, starts up to `2i` give `x - S`, and `x = 2i + 2` gives `x - S - 1`. So the map gives `i`. If no start is off by this amount, the word has only letters `B`, and `S` gives its length.
3. The start `2i + 2 + 4j` reaches `4j` after the first `A`. Above zero `A` changes nothing and `BA` subtracts 4. At or below zero they subtract 1 and 3. Let `F(j)` be the result. For large `j` it is `4(j - c) - 2f`, which gives `c` and `f`.
4. For `1 <= j <= c`, the start `4j` reaches 0 at the `j`-th `BA`. So `F(j) - F(j-1)` is 3 plus the number of tokens `A` between the `BA` before it, or the start of the list, and the `j`-th `BA`. `F(c)` gives the number of tokens `A` after the last `BA`.

So the map fixes the whole list, and two words have one map exactly when their lists agree.

*Upward.* Here `BB` acts like `BA` and then `A`, again only after the first `A`. In Lean, `same_iff` shows that two words have one map exactly when their standard forms agree, and the standard form applies this rule wherever it can.

*The match.* Keep the initial run and the final `B`, and reverse the order of the tokens between them. This keeps the length and can be undone. It turns `A`, `BA` into `BA`, `A`, so it carries the downward rule to the upward rule, and each downward group to an upward group of the same size.

Using only starts divisible by four gives fewer groups: 757 instead of 858 at length 10. The words `-2 -2 -1 -2 -1` and `-1 -2 -1 -2 -2` show why. They agree on all multiples of four and differ from `x = 2` (`phase_trap`).

## Bits needed for a summary

Let `A` be a finite nonempty set that is free, and fix `n`. The `|A|^n` words of length `n` have different maps. A single message that lets a reader find the result from every legal start must differ for each map.

If all messages have the same length, that length is at least `ceil(n * log2(|A|))` bits. Sending the position of the word in a list of all words reaches this bound. In a prefix-free code no message is the start of another. Its longest message has the same lower bound, because at most `2^k` messages can have length `k` or less.

Some such rule on the messages is needed. If the reader is told by other means where a message ends, `{3,7,11,15,19}` with `n = 1` needs only five nonempty messages of at most 2 bits, and `log2(5)` is larger than 2. This is a paper argument that uses Theorem 1. The format must be wide enough for the finite range above. It says nothing about protocols where the reader sends its starting value first.

## Runs on the M1 Max

`B = 2^24` and `C = 2^25`. Bits are raw FP32 words in hexadecimal.

| First word | Second word | Start | First result | Second result |
|---|---|---|---|---|
| (3, 5) 16 times | (5, 3) 16 times | `B - 122` | `4b800002` | `4b800004` |
| (-5, -7) 16 times | (-7, -5) 16 times | `B + 8` | `4b7fff49` | `4b7fff47` |
| (-3, -5) 16 times | (-5, -3) 16 times | `B + 4` | `4b7fff83` | `4b7fff84` |
| -1, -5 | -5, -1 | `B + 4` | `4b7fffff` | `4b7ffffe` |
| -2, -2, -1, -2, -1 | -1, -2, -1, -2, -2 | `B + 2` | `4b7ffffa` | `4b7ffff9` |
| 6, 1, 1, 10, 1 | 10, 1, 1, 6, 1 | `C - 4` | `4c000002` | `4c000004` |
| 6, 5, 7, 5 | 18, 5 | `C - 16` | `4c000002` | `4c000001` |

The last two pairs are equal in the model at `B`. They differ near `C`, where the spacing changes again. This is a limit of the model with one boundary.

Eight other pairs with one map were compared over ranges of 11 to 91 starts, and all agreed. All 1,024 words of length 10 over seven letter pairs were run too:

| Letters | Different rows, starts in steps of 2 | Different rows, starts in steps of 4 |
|---|---|---|
| -5, -7 | 1,024 | 1,024 |
| -3, -5 | 1,024 | 1,024 |
| -3, -7 | 1,024 | 1,024 |
| -1, -2 | 858 | 757 |
| -2, -4 | 11 | 11 |

Upward, `{1,2}` gives 858 rows and `{3,5}` gives 1,024.

Four arms ran: scalar ARM64 addition, Metal addition, Metal fused multiply-add by one, and a Metal 8 by 8 matrix kernel. Every word equals the integer oracle.

The compiler turned integers into floats with vector instructions, which is exact here. Every addition in the CPU arm is a scalar `fadd`.

For the matrix arm (`simdgroup_float8x8`), the recorded outputs agree bit for bit with the serial oracle on these inputs. This does not show in which order the hardware adds. AMX, NEON vector addition and CUDA are untested. `serial.cu` was not executed. Speed was not measured.

## How the proofs are checked

- The library has 24 modules and uses only the part of Lean that loads by default. `VerifyAxioms.lean` lists 260 theorems. They use at most the axioms `propext` and `Quot.sound`.
- `CheckSignatures.lean` compares the built library with a written copy of every definition and theorem statement, and with a full list of its 2,018 constants. It also fixes instance priorities, how definitions unfold, and the order of `VerifyAxioms.lean`.
- `leanchecker --fresh` replays all three Lean targets. The separate Rust checker `nanoda` accepted 3,894 declarations with no error.
- The Python verifier shares no code with the generator. It uses integers and fractions only, and plants faults to show that each check can fail.

## Bugs found while building

- The verifier has a shortcut for adding one letter many times. Its first version was wrong for the letter -1 when a value lands on zero. The comparison with single steps caught it, and that comparison is still in the verifier. No reported number changed.
- One replacement for a proof step brought in the axiom `Classical.choice`. The axiom list showed it, and the step was rewritten.

## Limits

- One boundary, ties to even, integer letters. Other rounding modes and sums that cross two boundaries are not covered.
- The table of sets is exact for magnitudes up to 20 in Python. Beyond that the claim rests on the Lean proof.
- Theorem 2 needs `a` positive. With `a = -5` all 1,024 words of length 10 have different maps.
- The short mixed construction and the match between signs are proved on paper only, with the finite checks given above.
- No outside party has checked this bundle yet.

## References

1. Artem D. Popkov (2026), "Information bounds and exact indices for ordered floating-point addition", [10.5281/zenodo.25244220](https://doi.org/10.5281/zenodo.25244220). The closest earlier work. It asks how many bits describe the map of a list of additions in the worst case. We ask which operand sets give different maps to different lists.
2. Chen and Gong (2026), "Logit Leakage through Floating-Point Bias Addition", [arXiv:2610.16790](https://arxiv.org/abs/2610.16790).
3. Mikaitis and Woolfenden (2026), "Analysis and Detection of Stagnation in Floating-Point Summation", [arXiv:2610.10819](https://arxiv.org/abs/2610.10819).
4. Cassaigne and Nicolas (2012), "On the decidability of semigroup freeness", [arXiv:0808.3112](https://arxiv.org/abs/0808.3112), [10.1051/ita/2012010](https://doi.org/10.1051/ita/2012010).
5. Doroshenko (2005) and (2009), [10.1007/s00233-009-9178-5](https://doi.org/10.1007/s00233-009-9178-5). The 2005 text could not be retrieved. The 2009 paper was checked by its metadata only.
6. Huffman (1959), [10.1109/tct.1959.1086614](https://doi.org/10.1109/tct.1959.1086614). Even (1962), [10.1109/focs.1962.6](https://doi.org/10.1109/focs.1962.6). Even (1965), [10.1109/pgec.1965.263996](https://doi.org/10.1109/pgec.1965.263996).
7. Ziv and Lempel (1977), [10.1109/tit.1977.1055714](https://doi.org/10.1109/tit.1977.1055714), and (1978), [10.1109/tit.1978.1055934](https://doi.org/10.1109/tit.1978.1055934).
8. Berstel, Perrin and Reutenauer (2009), [10.1017/cbo9781139195768](https://doi.org/10.1017/cbo9781139195768).
9. Sardinas and Patterson (1953), the test for unique decoding.
10. Marcus, Roth and Siegel (1995, 2001), constrained coding.
11. Kapre and DeHon (2007), [10.1109/arith.2007.25](https://doi.org/10.1109/arith.2007.25).
12. Kadric, Gurniak and DeHon (2016), [10.1109/tc.2016.2532874](https://doi.org/10.1109/tc.2016.2532874).
13. Demmel and Nguyen (2013), [10.1109/arith.2013.9](https://doi.org/10.1109/arith.2013.9), and (2015), [10.1109/tc.2014.2345391](https://doi.org/10.1109/tc.2014.2345391).
14. Rump, Ogita and Oishi (2008), [10.1137/050645671](https://doi.org/10.1137/050645671).
15. Muller and others (2018), [10.1007/978-3-319-76526-6](https://doi.org/10.1007/978-3-319-76526-6).
16. Boldo and Melquiond (2017), formal proofs about floating-point algorithms.
17. Higham (2002), [10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027).
18. Blelloch (1990), prefix sums.
19. Blanchard, Higham and Mary (2020), [10.1137/19m1257780](https://doi.org/10.1137/19m1257780).
20. Higgins (1992), [10.1093/oso/9780198535775.001.0001](https://doi.org/10.1093/oso/9780198535775.001.0001). Ganyushkin and Mazorchuk (2009), [10.1007/978-1-84800-281-4](https://doi.org/10.1007/978-1-84800-281-4).
