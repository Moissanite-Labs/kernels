# Where the speculative decision changes

Let the target and proposal have integer masses P and Q on a common
denominator. The [speculative guard](https://arxiv.org/abs/2211.17192) for a draw k/n in (0, 1] is `k Q ≤ n P`. For a coin
in [0, 1) use `k Q < n P`. Both products fit in 64 bits for 32-bit operands.
Zero target mass always rejects, even at the left endpoint. A zero proposal
mass cannot generate a proposal and fails closed.

## A ratio just below one

Take a significand of t bits including the leading bit, K = 2^t, H = 64K
and N = 2H. In units of 1/N, transfer d tickets from the first token to
the second.

```
Q = (H,     H/2,     H/2)
P = (H - d, H/2 + d, H/2)
```

For d = 1 and u = (N − 1)/N, the exact cap is (N − 2)/N. The correct
decision is reject. Rounding the wider ratio to nearest, ties to even,
gives 1 for d = 1 through 32 because the spacing below 1 is 1/K.
Rounding the two inputs first also merges those 32 pairs and erases their
entire residual d/N. Thus a positive correction to token 1 disappears.

Both precisions give 1,024 false accepts and 992 false rejects over
d = 1…64 and u = (N − e)/N for e = 1…128. The exact cut is e ≥ 2d.
These 8,192 draws per precision isolate the cap error by retaining the
full coin precision. Their frequency is specific to this grid.

**Distinct inputs already stored at the same precision cannot divide up
to one.** For positive finite p < q, the predecessor gap at q is at
least q/K, including at powers of two and in the subnormal range.
Hence p/q ≤ 1 − 1/K. Division can still change a decision. For instance
p = 1/2, q = 3/4 gives 2/3, which rounds upwards at both precisions.
At u equal to that rounded quotient the inclusive rule falsely accepts.

For every pair p = a/64, q = b/64 with 1/2 ≤ a/b < 1 and b ≤ 64,
take u equal to the rounded quotient. The two error columns concern
different endpoint conventions.

| Format | t | Inclusive false accepts | Strict false rejects | Exact ties |
| --- | ---: | ---: | ---: | ---: |
| float32 | 24 | 530 | 382 | 112 |
| bfloat16 | 8 | 480 | 432 | 112 |

## Watermark mass and the correction law

The mask update multiplies each mass by 1 + g − G, where g is a bit
and G is the selected probability. In units of 1/H, sum H/2, five
copies of 33, then H/2 − 192. These selected masses are representable.
Their exact sum leaves 27/H for the unselected scale. Each intermediate
addition of 33 rounds to an increment of 64, so the final sum overshoots
one by 128/H. Exact accumulation preserves the small positive scale.

For a proposal i, use Qᵢ equiprobable tickets, with labels 1…Qᵢ for
the inclusive rule or 0…Qᵢ−1 for the strict rule. Both retain exactly
min(Pᵢ, Qᵢ) tickets. The rejected mass equals Z = Σ max(Pᵢ − Qᵢ, 0)
in ticket units. On rejection, a uniform ticket in 1…Z selects the
first residual prefix reaching it. The alias table partitions 4Z tickets
into four equal columns and yields the same law. At Z = 0 no residual
draw is legal. Adding retained and replacement counts recovers P exactly.

Across both precisions, the replay checks 20,480 boundary decisions
(16,384 wide draws and 2,048 native pairs under both endpoint rules).
The exact guard has zero errors. The C replay also exhausts both coin conventions, all prefix tickets and
all alias tickets on a signed Q15 table, a mask on base-two integer
logits (−3, −1, −3, −2), and an identity control. The oracle computes
the interval widths with rational arithmetic. Zero ULP here means
zero decision or ticket-count error relative to the exact table.
An arbitrary fixed-width coin grid can still bias sampling.

The timer traverses the Q15 table 256 times with an odd ticket stride,
cycling through the alias columns on rejection and checking the output
histogram. It measures decisions with a prebuilt table. This deterministic
enumeration gives no random-number, text generation or detector calibration
benchmark.
