# When the bank map pays for itself

Bronze Dial with adaptive tiles beat plain staging in 105 of 336 sparse attention tests. It never recorded a win over padding or XOR. The main cost was the size of the tile. At 64 KiB, only one block could run at a time on each multiprocessor.

## Paired outcomes

Each row compares the named treatment with a baseline over the same 336 regimes. A tie means the two corrected tests did not jointly resolve a direction. Each regime used 20 paired trials. The family contains 4,704 tests.

| Treatment | Baseline | Wins | Ties | Losses |
|---|---|---|---|---|
| Adaptive Bronze Dial | Plain | 105 | 0 | 231 |
| Adaptive Bronze Dial | One word of padding | 0 | 1 | 335 |
| Adaptive Bronze Dial | XOR | 0 | 2 | 334 |
| Adaptive Bronze Dial | Fixed Bronze Dial | 22 | 62 | 252 |
| Fixed Bronze Dial | Plain | 168 | 0 | 168 |
| Fixed Bronze Dial | One word of padding | 0 | 1 | 335 |
| Fixed Bronze Dial | XOR | 0 | 2 | 334 |

The one unresolved padding comparison used a uniform list of 32 positions at length 131,072 with two heads of dimension 64. The XOR ties used four heads of dimension 64, once on a full prefix of 32 and once on a cluster list of 64 at length 131,072. All three used column reads.

## Crossover against plain staging

The table covers column reads. Each cell holds for all seven input cases at that shape. The budgets were 32, 64, 128, 256, 512 and 1,024 retained rows. The crossover lies between tested budgets. We did not sample the intervening values.

| Head dimension | Heads per group | Adaptive wins | Plain wins |
|---|---|---|---|
| 64 | 2 | 32 and 64 | 128 through 1,024 |
| 128 | 2 | 32 | 64 through 1,024 |
| 64 | 4 | All six | None |
| 128 | 4 | All six | None |

With row reads, plain staging won all 168 comparisons against the adaptive treatment. On a full prefix of 1,024 rows with four heads of dimension 64, the median times were 381.440 µs for plain, 413.064 µs for fixed Bronze Dial and 675.883 µs for adaptive Bronze Dial. The fixed map added 31.583 µs by the paired median despite zero extra bank passes for either layout.

## What changed at the threshold

For two heads and a stride list at length 131,072, the column scan changed direction as soon as the allocation reached 64 KiB. Times below are medians in microseconds per launch. The last column gives the median of plain time divided by adaptive time within each pair.

| Dimension | Rows | Plain | Padding | XOR | Fixed | Adaptive | Ratio |
|---|---|---|---|---|---|---|---|
| 64 | 64 | 28.109 | 19.457 | 19.883 | 20.565 | 20.469 | 1.3754 |
| 64 | 128 | 53.925 | 36.432 | 37.205 | 38.997 | 71.849 | 0.7509 |
| 128 | 32 | 27.989 | 18.944 | 19.541 | 19.883 | 19.883 | 1.4059 |
| 128 | 64 | 52.480 | 35.328 | 36.523 | 37.120 | 69.167 | 0.7591 |

In the first two rows, the paired median saving changed from 7.679 µs to a loss of 17.867 µs. The interquartile ranges were 0.095 and 0.169 µs respectively. All 20 differences had the same sign within each row. Each test gave 1/524288 before correction and 147/16384 after correction.

Both Bronze Dial calls used identical parameters at 32 rows. All 56 comparisons there were unresolved. At dimension 64 and 64 rows, a 32 KiB tile replaced two 16 KiB tiles. It won 22 comparisons against fixed Bronze Dial and tied six. At 64 KiB it lost all 252 comparisons against the fixed map.

The device allowed five resident blocks at 16 KiB, three at 32 KiB and one at 64 KiB. With 96 blocks and 48 multiprocessors, the last case requires at least two waves. The occupancy numbers are resource limits. The experiment changed loop count and tile size together, so it cannot assign the entire time difference to occupancy.

## How many bank passes disappeared

On clustered input at length 131,072 with 1,024 survivors, dimension 128 and four heads, each warp issued 10,240 shared requests. The plain column scan required 126,976 extra passes per warp, or 48,758,784 per launch. All other layouts needed zero extra passes in the integer oracle.

The fixed map reduced the paired median time by 523.225 µs against plain staging. Adaptive sizing gave back 507.904 µs against the fixed map. Padding took 546.903 µs per launch and adaptive Bronze Dial took 1,099.349 µs. Removing the conflict did not make these layouts equally fast.

## Board energy

The first column of energy values uses the clustered case above. The second uses the full prefix row scan with dimension 64 and four heads. Values are millijoules per attention query. Each window ran for at least two seconds.

| Treatment | Cluster | Prefix |
|---|---|---|
| Plain | 5.1674 | 2.0952 |
| Padding | 3.1805 | 2.0861 |
| XOR | 3.3773 | 2.2102 |
| Fixed Bronze Dial | 3.8953 | 2.5447 |
| Adaptive Bronze Dial | 5.8090 | 3.3344 |

There were 2,051 samples across ten windows. The sensor returned only five or six distinct power values per window. Whole board readings on the laptop include idle, video memory and display overhead. A single window per treatment and case cannot establish small energy differences.

## Numerical limits

All 8,670,412,800 integer words matched. The same number of floating point words matched bit for bit. Gather error was zero. All five attention outputs agreed bit for bit within each scan.

The largest absolute error against the double precision reference was 2.097492073582785e-6. The largest relative error was 15.52555934559582. That element had a reference of -2.5469618282422087e-9 and an observed value of -4.208996884358385e-8. Its absolute error was 3.954300701534164e-8. A separate run reproduced both maxima.

The timings cover a standalone gather and attention kernel on one sm_86 laptop. They do not compare complete decoders or establish a speedup over the original v5.1 implementation.
