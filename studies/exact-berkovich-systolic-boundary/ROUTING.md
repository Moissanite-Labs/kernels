# Which four destinations would you keep?

Give both routers the same five-bit ID, all 32 possible destinations and
four slots, including the option of staying put. Change how the next ID is
generated while keeping the source and destination marginals uniform.
The direction of the accuracy gap reverses.

| Channel | Tree hit rate | Circle hit rate | Tree distortion² | Circle distortion² |
|---|---:|---:|---:|---:|
| A · prefix edits | 3/4 | 9/16 | 961/256 | 24986/9 |
| B · angular motion | 21/32 | 3/4 | 900 | 256/65 |

## Generate the traffic first

**A.** Flip a mask of bits by XOR. The masks (0, 1, 2, 3, 4, 8, 16)
have multiplicities (2, 4, 4, 2, 2, 1, 1) out of 16. For the separate
distortion measurement use the shortest path on the bit cube where
flipping bit j costs 2^j. That distance is the integer value of XOR.
It adds the costs of *all* changed bits.

**B.** Start uniformly on a circle whose circumference is 32. Draw a
fair direction, then draw a distance uniformly from [1/2, 1) or [1, 3)
with equal probability of selecting each interval. This continuous joint
law is invariant under rotation and reflection. Quantise both endpoints
by taking the integer part modulo 32. A shift of j + f bins crosses
j + 1 boundaries with probability f because the starting phase is uniform.
Integrating f gives the signed steps (0, 1, −1, 2, −2, 3, −3) with counts
(2, 4, 4, 2, 2, 1, 1). The reference distance is shortest hop count on
the ring.

Thus each channel has 512 equally weighted source and edit combinations,
the same conditional entropy, the same probability of staying put and the
same number of tickets for every destination. Neither generator queries
a ranking. The two reference metrics only enter the distortion calculation.

## Decode each ID

The [Berkovich arc metric](https://arxiv.org/abs/2609.25501) on the
finite subtree of Γ₂ uses balls (x, r). Write the ID bits in reverse order
to put the prefix at the low end. The smallest ball containing (x, r)
and (y, s) has radius R = max(r, s, |x−y|₂), where |0|₂ = 0 and
|z|₂ = 2^(−v₂(z)) otherwise. The path length is 2R − r − s.
The oracle follows the two chains of nested balls to their first common
ancestor and checks the valuation formula. Each edge has length equal
to the change in radius. Filling in these segments makes a real tree,
hence CAT(0) since every triangle is a tripod. The radius-zero leaves
alone carry twice the ultrametric.

For S¹ use the four numerator pairs (1100,105), (1073,264), (975,520),
(855,700) over 1105. Reflect across the diagonal and take all quarter
turns in angular order. Each vector has norm one, its antipode is 16 IDs
away and the second moment is I/2. Ranking by squared chord length
2 − 2⟨u,v⟩ gives the geodesic order. We average over the eight distinct
cyclic origins of this dictionary, splitting cutoff ties equally.
Further shifts repeat by quarter-turn symmetry.

The matched width is the transmitted index. The fixed decoders differ
in arithmetic and storage. We measure the scale-free distortion squared
as max(d²/ref²) divided by min(d²/ref²) across all 496 unordered pairs
and all origins, with d the arc length or chord length. Squaring keeps
both extrema rational. This is a bound across the whole dictionary family.

## Count the hits

The tree keeps the aligned block of four sharing the first three bits.
The circle keeps the centre, both immediate neighbours and half the
mass on each second neighbour, averaged over origins. The replay checks
these probabilities for every pair. In A the tree retains 12 tickets.
The circle gets two stays, four one-bit steps, half of the four XOR-2
edits and half of the two XOR-3 edits, giving nine. In B the circle
keeps 12. The tree keeps nine at the two ends of each block and 12 in
the interior. These counts give the exact margins 3/16 and 3/32.

## A sharp gate on Γ₂ × S¹

Mix the channels equally. Supply h independent past transitions from
the current channel, each with a fresh uniform source. Use the tree if
any past cyclic displacement is at least four, otherwise the circle.
The only extra state needed after observing the history is one bit.
The gate sees neither the channel label nor the current destination.
It does have information the two fixed policies ignore.

The chance of choosing the circle is m = (3/4)^h in A and one in B.
Integrating over histories gives gains (3/32 − m·3/16)/2 over the tree
and (1−m)·3/32 over the circle. The solo mixed rates are 45/64 and 21/32.
With stale history drawn from the opposite channel the gate loses to
both. These are conditional results for a deliberately persistent signal.

| h | Gated hits | Gain over tree | Gain over circle | Stale hits |
|---:|---:|---:|---:|---:|
| 1 | 87/128 | −3/128 | 3/128 | 165/256 |
| 2 | 357/512 | −3/512 | 21/512 | 651/1024 |
| 3 | 1455/2048 | 15/2048 | 111/2048 | 2577/4096 |
| 4 | 5901/8192 | 141/8192 | 525/8192 | 10227/16384 |
| 5 | 23847/32768 | 807/32768 | 2343/32768 | 40665/65536 |
| 6 | 96117/131072 | 3957/131072 | 10101/131072 | 161931/262144 |
| 7 | 386655/524288 | 18015/524288 | 42591/524288 | 645537/1048576 |
| 8 | 1553181/2097152 | 78621/2097152 | 176925/2097152 | 2575587/4194304 |

## Two matched nulls

One permutation unit in the paired test is the whole source ID. Swap the
two policies with a fair coin for that ID, sharing the sign across all its
tickets, origins, histories and contrasts. This tests exchangeability
within source. In the assignment test, draw one uniform permutation of
the 32 codebook entries and apply it to both endpoints, both channels
and both decoders. This preserves every self visit and destination count
while randomising alignment. The gate still sees the original history.

Each null uses 10,000 draws. Each draw consumes one 64-bit word for
the signs and then a Fisher–Yates shuffle with rejection to avoid modulo
bias. Both programs start the same SplitMix64 stream at
`0x243f6a8885a308d3`. Count absolute gaps at least as large as observed.
Use (count+1)/10001 and take the running maximum of the sorted p-values
times the number of hypotheses remaining, capped at one. Holm covers
all 36 comparisons together. The table gives adjusted numerators over
10001. Every gate − circle comparison has the same tail because its
contrast is a positive multiple of A's. The transcript places each of
these immediately after the corresponding gate − tree contrast.

| Contrast | Paired exceedances | Assignment exceedances | Paired Holm | Assignment Holm |
|---|---:|---:|---:|---:|
| A, tree − circle | 0 | 0 | 36 | 36 |
| B, circle − tree | 1 | 1 | 36 | 36 |
| 1, gate − tree | 0 | 1705 | 36 | 10001 |
| 2, gate − tree | 3071 | 6907 | 10001 | 10001 |
| 3, gate − tree | 2492 | 5947 | 10001 | 10001 |
| 4, gate − tree | 179 | 1932 | 1440 | 10001 |
| 5, gate − tree | 21 | 534 | 242 | 3745 |
| 6, gate − tree | 5 | 157 | 78 | 1422 |
| 7, gate − tree | 3 | 39 | 56 | 400 |
| 8, gate − tree | 1 | 18 | 36 | 228 |
| 1 through 8, gate − circle | 0 | 0 | 36 | 36 |

As an independent check, the per-source (A, B) differences in units
of 1/128 are (32, 24) at the 16 block ends and (16, 0) elsewhere.
The two counts of positive signs therefore suffice to sum the exact
paired tails with 17 × 17 binomial weights. The raw paired tail for
four observations against the tree is 9006409/536870912.

Accuracy first beats both solos at h = 3. At 5%, h = 7 and 8 clear both
comparisons under both nulls on this stream. The assignment result for
h = 7 rests on 39 exceedances and is sensitive to Monte Carlo variation.
These tests describe the alignment of the two specified
traffic laws with the codebooks. They give no estimate of how often
either law occurs in a learned workload.
