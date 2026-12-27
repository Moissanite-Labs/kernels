# Which operand sets lose order information in ties-to-even addition?

A computer that adds a list of numbers one at a time rounds after each step. Near a power of two the rounding step changes size, so the order of the numbers can change the answer. This study asks when two different lists always give the same answer, whatever value the sum starts from.

A set of integers is called **free** when no two different lists drawn from it do that. We give the full list of sets that are free and the full list of reasons a set is not, for ties-to-even rounding around one power of two. The proof is checked in Lean. The examples were run on an Apple M1 Max, on both the CPU and the GPU.

## Setting

Fix a large power of two `B`. Below `B` every integer is exact. Above `B` only even integers can be stored, and a tie goes to the multiple of four. In FP32 this happens at `B = 2^24`. Operands are integers counted in units of the last place below `B`. A list is read left to right.

## Results

1. **Full classification.** A set of integers is free if and only if it does not contain zero, does not mix signs, and avoids 17 small patterns: ten for positive operands (`F1` to `F10`) and seven for negative operands (`N1` to `N7`). Each pattern involves at most four operands and each is needed. The patterns are in [THEOREM_AND_PROOFS.md](THEOREM_AND_PROOFS.md).
2. **Four operands can be required.** `{5,6,7,18}` is not free upward, and `{-3,-5,-7,-15}` is not free downward. In both cases every smaller subset is free, so a test of pairs or triples misses them.
3. **Sign matters.** `{3,5}` is free with either sign. `{1,3}` and `{5,7,9,13}` are free downward but not upward.
4. **Exact counts for `{a, 2a}`, with `a` positive and odd.** Lists of length `n >= 1` that share one map come in groups of size `C(s,k)`, with `0 <= k <= s` and `1 + 3s <= n + k`. Every such size occurs. At length 10 the 1,024 lists give 858 different maps. At length 128 they give 1856333674626772700391800852182968. Negative `a` is different: with `a = -5`, all 1,024 lists of length 10 over `{-5,-10}` have different maps.
5. **Mixed signs never work.** For any positive `a` and `b` there are two different orderings of the same operands from `{a, -b}`, with sum zero, that agree from every starting value.
6. **Cost of a summary.** Let `A` be free, finite and nonempty. Someone sends one message that lets a reader compute the result of `n` operands from `A` for every starting value. If all messages have the same number of bits, that number is at least `ceil(n * log2(|A|))`, and sending the list itself in that many bits reaches it. The longest message of a prefix-free code, where no message is the start of another, has the same lower bound.

Among sets of magnitudes 1 to 20 there are 611 free sets upward and 2,749 downward. Both counts include the empty set.

## What backs each claim

| Claim | Lean proof | Exact Python check | Run on hardware |
|---|---|---|---|
| Classification, any set of integers | yes, `complete` | all 1,048,575 nonempty sets of magnitudes 1 to 20, for each sign | selected lists |
| Four-operand cases | yes, `up_quartet` and `down_quartet` | yes | yes |
| A finite range of starting values decides equality | yes, `windowZ` | used throughout | no |
| Group sizes `C(s,k)` for `{a, 2a}`, `a` positive and odd | yes, `class_size`, `peak_bound`, `peak_sharp` | all lists to length 14, series to length 128 | length 10 |
| Some collision for every mixed pair | yes, `mixed_collision` | see next row | two examples |
| The explicit short construction for mixed pairs | paper proof only | all 1,024 pairs with magnitudes up to 32 | no |
| Match between `{-1,-2}` and `{a,2a}`, `a` positive and odd | paper proof only | 65,534 lists, to length 14 | length 10 |
| Bit bound `ceil(n * log2(\|A\|))` | one-line paper proof | no | no |

Hardware results are tests on listed inputs. They are not a proof about the chips.

| Arm on the M1 Max | Words recorded | Words that differ from the integer oracle |
|---|---|---|
| ARM64 scalar `fadd` | 245,936 | 0 |
| Metal GPU, addition | 245,936 | 0 |
| Metal GPU, fused multiply-add by one | 1,200 recorded, 244,736 by digest | 0 |
| Metal GPU, `simdgroup_float8x8` | 1,200 recorded, 244,736 by digest | 0 |

AMX, NEON vector addition and CUDA are untested. `hardware/serial.cu` is supplied for others to run and was not executed here. Speed was not measured.

## Check it

```
./r4.sh
```

This needs Python 3.10 or later and Lean 4.36.0, through `lake`. It uses no network and no GPU.

The script checks all digests, runs the verifier in three Python modes, plants faults, builds the Lean library from nothing and replays it in the Lean kernel checker. It removes its Lean build at the end.

If the second checker `nanoda` is installed with the Lean toolchain it is run too, and otherwise that step says it was skipped.

To repeat the hardware run on a Mac, follow the build line at the top of `hardware/k2_m1max_runner.mm`. The verifier then compares each recorded word with integer arithmetic.

## Files

| Path | Content |
|---|---|
| `THEOREM_AND_PROOFS.md` | statements, proof outlines and limits |
| `lean/` | 24 library modules, `VerifyAxioms.lean`, `CheckSignatures.lean` |
| `src/generate_k2_witnesses.py` | writes the raw witness files |
| `src/verify_k2_rne_alphabets.py` | separate verifier, reads only unless asked for `--emit-verdict` |
| `hardware/` | Metal kernels, Mac runner, CUDA kernel |
| `data/` | witnesses, hardware record, Lean axiom list, verdict, scope record |
| `vendor/counterfactual_harness/` | the unmodified grader used for the verdict |

## Closest earlier work

**Artem D. Popkov, "Information bounds and exact indices for ordered floating-point addition" (2026, [10.5281/zenodo.25244220](https://doi.org/10.5281/zenodo.25244220))** is the nearest. It studies the same object, the function that a list of rounded additions applies to its starting value, in two neighbouring binades.

Popkov finds how many bits are needed in the worst case over all lists, of order `m log2(1 + 2^p/m)`, and gives exact index structures. The binomial coefficients there bound the number of different maps from below. Ours are the exact sizes of groups of lists with one map. That paper does not classify operand sets.

- Chen and Gong, "Logit Leakage through Floating-Point Bias Addition" (2026), [arXiv:2610.16790](https://arxiv.org/abs/2610.16790): one ties-to-even addition at an exponent boundary, used as a side channel.
- Mikaitis and Woolfenden, "Analysis and Detection of Stagnation in Floating-Point Summation" (2026), [arXiv:2610.10819](https://arxiv.org/abs/2610.10819): when a running sum stops moving.
- Cassaigne and Nicolas, "On the decidability of semigroup freeness" (2012), [arXiv:0808.3112](https://arxiv.org/abs/0808.3112): deciding whether a semigroup is free.
- Kapre and DeHon 2007, [10.1109/arith.2007.25](https://doi.org/10.1109/arith.2007.25), and Kadric, Gurniak and DeHon 2016, [10.1109/tc.2016.2532874](https://doi.org/10.1109/tc.2016.2532874): parallel accumulation that keeps the serial result.
- Demmel and Nguyen, [10.1109/arith.2013.9](https://doi.org/10.1109/arith.2013.9) and [10.1109/tc.2014.2345391](https://doi.org/10.1109/tc.2014.2345391): sums that do not depend on order.
- Huffman 1959, [10.1109/tct.1959.1086614](https://doi.org/10.1109/tct.1959.1086614), and Even 1965, [10.1109/pgec.1965.263996](https://doi.org/10.1109/pgec.1965.263996): finite machines that lose no information.
- Doroshenko 2005 and 2009, [10.1007/s00233-009-9178-5](https://doi.org/10.1007/s00233-009-9178-5): free semigroups of expanding monotone maps. Our maps are not one-to-one, so that result does not apply. We could not get the 2005 paper in full, and we checked the 2009 one by its metadata only.

The full reference list is at the end of [THEOREM_AND_PROOFS.md](THEOREM_AND_PROOFS.md). We found no earlier statement of results 1 to 5. A search cannot rule one out.
