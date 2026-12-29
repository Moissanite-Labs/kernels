# Sparse attention after selection

This study measures the cost of reading the keys and values that survive pruning. Each query head uses its own subset. The experiment starts with the list of selected positions and ends with a weighted sum for each query.

## What runs on the device

WD-CSD v5.1 keeps a compact list per query head. This experiment takes the union of those lists as in v5. A bit in each entry tells each head whether to include the row. Grouped query attention means that several query heads use the same key and value cache.

One launch processes 12 query positions against a common cache with eight key and value heads. Each of the 96 blocks handles one position and one group. Each query head gets a warp of 32 threads. The 12 positions share the same list and masks. This is a cache reuse experiment.

Each block copies selected keys and values into separate planes in shared memory. Every plane starts on a 32 word boundary. A lane reads one 32 bit word at a time. The compiler emitted scalar shared loads and stores. The 24 compiled entries include eight gather checks. None reported a register spill.

For a surviving key, the score is the dot product with the query divided by the square root of the head dimension. The input origin is zero. Inactive scores take negative infinity. Every 32 rows the warp updates the running maximum, rescales the denominator and numerator, then adds the new weights and weighted values. The final division gives the attention output.

The column scan assigns one survivor to each lane for the dot product. The row scan assigns adjacent features of one survivor to adjacent lanes and reduces the products across the warp. Both scans read values along rows. Both execute the same work for masked entries, with zero weight. No matrix multiplication instruction is required.

## What changes between treatments

Let r be the compact row within a tile, c the feature and D the head dimension. The logical word is x = rD + c. Integer division rounds down. The physical offset within a plane is as follows.

| Layout | Offset | Tile in survivors |
|---|---|---|
| naive | x | 32 |
| pad1 | x + r | 32 |
| xor_swizzle | rD + (c XOR (r mod 32)) | 32 |
| bronze_dial_only | 32 floor(x/32) + b(x) | 32 |
| bronze_dial_plus_paper7 | Same digit map | Capacity rule below |

The map `bronze_dial_23_31` uses b(x) = (x + 23 floor(x/32) + 31 floor(x/1024)) mod 32. The map rotates each segment of 32 words in place. The fixed and adaptive calls use the same compiled entry. At 32 survivors their launch parameters also coincide.

For a fixed feature, consecutive compact rows differ by D words. With D equal to 64 or 128 the plain layout sends 32 distinct words to one bank. Padding advances one bank per row. XOR and the digit map also spread the column over all 32 banks. Along a row, every layout already uses every bank once.

The oracle counts distinct words per bank within one scalar warp instruction. Its pass count is the largest such count. Extra passes equal that number less one. It enumerates both planes, the cooperative stores and the two read patterns. The totals exclude global memory, arithmetic and synchronisation. They describe bank service demand. They do not measure elapsed cycles.

Original token positions select global addresses only. Changing their spacing can change cache behaviour while leaving every shared offset unchanged. In particular, stride stress here comes from the column scan. A full prefix can still incur conflicts under that scan.

## How many rows fit

Paper 7 permits an adaptive choice when the bound holds for every candidate. Its rank argument supplies no device byte budget. The companion SRAM analysis counts distinct fields per bank in a particular layout. The capacity rule here applies the same pointwise reasoning to the stored words.

In that companion layout, each group of h columns rotates by the starting word of its row modulo D. For h dividing 32, D greater than 32 and t = gcd(32,D) dividing h, put u = ceil(D/h) and d = uh minus D. The field width is W = ceil((D + h minus t)/h). This equals u plus one if d + t is less than h, and u otherwise.

The integer oracle checks 178 eligible pairs with h in {4, 8, 16} and D from 33 to 96. At h = 16 and D = 35 it counts four fields. For the measured dimensions, h = t = 32 and W = D/32. Each bank b in the companion layout sees the fields b + 32j for 0 ≤ j < W.

Field width and bank conflicts measure different things. The digit map can change which fields appear at a bank. Every 32 word segment still gives each bank one word, so a page of 32 survivors costs 8 × 32 × 32 × W bytes for two planes. The equality with 8 × 32 × D relies on aligned D. No claim about general layout optimality follows.

For capacity C and k survivors the block reserves the smaller of ceil(k/32) and floor(C/page bytes) pages. It processes any remaining rows in later tiles. The whole set fits precisely when ceil(k/32) pages fit. The same bound holds after any data dependent removal of rows. The measured budgets use complete pages.

The experiment sets C to 65,536 bytes per block. One page needs 16,384 bytes at D = 64 and 32,768 at D = 128. This permits 128 or 64 survivors respectively. The policy maximises rows per tile. It has no term for the number of blocks that can run together.

## Workloads and reference

The matrix crosses D in {64, 128}, group size in {2, 4} and k in {32, 64, 128, 256, 512, 1024}. Each sparse pattern runs at lengths 8,192 and 131,072. The prefix uses length k, so every position participates. Both scans run on all 168 combinations.

The stride list starts at zero with spacing N/k. Uniform lists sample distinct positions without replacement and sort them.

Cluster lists sample complete blocks of 32 positions. All heads share one anchor. A designated head owns the other blocks except at indices divisible by eight. Those blocks go to a different head unless shared.

The prefix and both unclustered lists activate every head. The cluster generator follows the block size and head imbalance in the earlier pruning measurements. These are synthetic lists. At length 131,072 the earlier per head counts ranged from one to 806 clusters with a median of four. The records give aggregate counts only.

The cache contains seeded single precision normal draws. Each shape uses a prefix of the same buffer. Each trial draws new queries and regenerates the list. Seed 6324 supplies the cache. The worklist digest covers the ordered indices followed by masks as little endian 32 bit words.

A separate gather kernel uses the same staging routine and reads each compact word back by column. Each treatment checks all eight key planes and all eight value planes, once for the shared input of both scans. One pass compares the floating point bits and the promoted values. Another uses the original flat word offset as a unique integer payload.

The host computes the reference directly in double precision with a masked softmax over gathered rows. It checks every output of every treatment outside the timing window. This reference has ordinary floating point rounding. It does not evaluate real exponentials exactly.

The absolute error limit is 0.00001. Relative error divides by the magnitude of each reference element without a floor. A nonzero difference at a zero reference fails. Within each scan all treatments must agree bit for bit. Different scans sum the dot products in different orders.

## Paired comparisons

The run shuffles all 3,360 input trials. Each regime has 20 seeds. Each treatment occupies each of the five positions four times. Scan order alternates. Three warmup launches precede each event interval of 12 launches. The time includes any gaps between these launches. Transfers, checks and generation of indices are outside the interval.

The raw event value is a hexadecimal single precision time in milliseconds. Replay converts that number to a rational time per launch. Quartiles interpolate at positions (n minus 1) times 0.25, 0.5 and 0.75 in the sorted sample. The interquartile range is the upper quartile less the lower.

Each contrast pairs a baseline and a target on the same seed. The difference is baseline time less target time. The ratio divides baseline by target. The table reports medians of paired differences and ratios. The separate latency table reports each treatment on its own.

The two sided sign test drops zero differences and doubles the smaller binomial tail. The signed rank test drops zeros and assigns tied absolute differences their mean rank. Replay counts all possible signs with integer coefficients on doubled ranks. It doubles the smaller inclusive tail and caps both probabilities at one.

Holm correction covers both tests for seven contrasts in each of 336 regimes, giving 4,704 hypotheses. A win or loss requires both adjusted probabilities at most 0.05 and matching signs for the median difference and signed rank balance. A tie means unresolved under this rule. It gives no equivalence bound.

Both tests assume independent paired trials. The signed rank test also assumes symmetric differences under the null. Random order limits drift but cannot remove thermal dependence. The results describe repeated trials on one device.

## Board energy

Separate windows use a clustered column scan and a prefix row scan. Each treatment runs for at least 1.2 seconds before the measured window of at least two seconds. Batches of 64 launches run to completion. The sampler requests a power reading about every 10 milliseconds. Repeated readings reflect the sensor update rate.

Replay interpolates power at the window boundaries and integrates trapezoids using integer timestamps and milliwatts. Average power divides joules by wall time. The token count is 12 query positions times the number of launches. Each position spans all eight groups. One token here means one attention query, with no other layers or decoding steps.

Whole board readings on this laptop include idle draw, video memory and display overhead. They include host pacing and sensor averaging effects. The raw power log includes times, clocks, temperatures and launch counts. Each treatment has a single window per case, so these energy figures are descriptive.

## Proof boundary

The 27 theorems cover the integer map, its inverse, aligned strides, field images, page allocation and the two gathered rows for arbitrary payloads and indices. A stride of 32 from base 32 needs two passes under the digit map. Alignment matters.

The formal statements cover the address equations. They do not verify compiled instructions, memory ordering, floating point error, the upstream pruning rule or throughput. The software oracle checks the measured shapes separately. The hardware comparisons test this standalone staging design against its own controls.
