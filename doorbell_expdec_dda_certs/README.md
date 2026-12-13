# When two passes share a spill address

Pass zero writes `1` and reads back `3`. Both doorbells completed in order.
The error occurred because the cache distinguished the two passes while they
were resident and lost that distinction when it wrote them back.

This is a CPU model of cache ownership, two-plane shared memory and a depth
bank. A value here can stand for a KV entry or recurrent state. The tests use
distinct integer versions so a stale read is observable even when the tag on
the newly issued request is correct.

## Reproduce

From this directory on Linux, with Python 3.11+, a C11 compiler with address
and undefined behaviour sanitisers, and Lean 4.36.0 on the path, run

```sh
python3 -I -B check.py
```

The runner builds in a temporary directory. It compares the complete JSON from
`verify.py` under `-I -B`, `-I -O -B` and `-I -B -W error` with `verify.c` under
`-O3` and `-O1 -fsanitize=address,undefined`. Both C builds use
`-std=c11 -pedantic -Wall -Wextra -Werror`. The report includes checksums over
reads, word addresses and depth predictions. Timing stays outside the digest.

## Five requests, two slots

Fix one sequence, two layers and two passes. Each drain reads the previous
value and installs its issue epoch. The faulty spill address omits the pass.

| Request | Pass, layer | Victim | Correct read | Shared address |
| ---: | --- | --- | ---: | ---: |
| 1 | 0, 0 | — | 0 | 0 |
| 2 | 0, 1 | — | 0 | 0 |
| 3 | 1, 0 | 0, 0 | 0 | 1 |
| 4 | 1, 1 | 0, 1 | 0 | 2 |
| 5 | 0, 0 | 1, 0 | 1 | 3 |

For one pass the projection is injective. Before the first eviction there is
no spill to collide with. Both facts explain why the faulty implementation
passes all 654 single-pass traces and every two-request prefix in the serial sweep.

The guarded address is `seq * T * L + pass * L + layer`. Reservation locks the
key and slot, including on a hit. The producer publishes only for the matching
sequence, pass, layer and epoch. The consumer drains a ready slot exactly once,
which is where the read and update take effect. A full set of busy slots stalls
the producer. The C verifier stops before its epoch would exceed `INT_MAX`.

For each `T = 1…8` the serial sweep covers every four-request word over two
sequences, layers 0 and 1, and the first and last pass. The asynchronous sweep
holds issue order fixed and explores every legal publication and drain order
for four requests with a repeated first key. Together these give 28,928 words
and 3,176 schedules. Longer runs visit every pass and add 122,912 drains,
including a replay on the same slot and owner 65,536 epochs later. Across
251,328 reads the shared address gives 124,705 wrong values. The guarded
cache agrees with a separate unbounded store on every read.

## An EXPDEC-style two-plane layout and modulo GDN dispatch

A warp reads a fixed column across 32 rows. For lane `i` the bank is
`i XOR (column % 32)`. Within the column's 32-word block choose offset
`(bank - row * stride) mod 32`, where `row` is the physical row for that lane.
Each plane spans `rows * stride` words. The inverse must recover the plane,
row and column, since a permutation can still fetch the wrong data.

All 1,728 transactions touch 32 distinct banks across both planes, 32 or 64
rows and pitches of 32, 36, 40, 64, 68 and 72 words. Plain pitches 36 and 40
give four- and eight-way conflicts. Dropping one lane bit gives two-way
conflicts. A one-word overrun lands at word 4,096, the start of the other
plane. Across 33 stages the next publication alternates between finishing
before and after the current drain. Stage `s + 2` must wait for stage `s` to drain.

For `HK` dividing `HV`, `divmod(vh, HK)` gives the group and query head.
Each query gets one value per group. The sweep checks 19,008 mappings over
256 geometries. At `HK = 16, HV = 32`, contiguous grouping agrees only at
lanes 0 and 31. The verifier rejects precisely the other 30.

## When earlier values help in DDA

Each of 256 synthetic trials carries a signed cue through 64 to 1,024
distractors. The target is 320 times the original cue. Over 64 residual
updates the gain on the carried signal falls from 320 to 160 or rises from
160 to 320. Both directions use the same cues, gaps and layer noise.
The second case makes the early values stale by construction.

At the final readout, mix half the current value with half a weighted mean
of values saved before layers 0, 16, 32 and 48. The four values are local to
the query, so storage is constant in sequence length. The early, uniform and
shuffled weights have numerators `(5,1,1,1)`, `(2,2,2,2)` and `(1,1,1,5)`
over eight. Positive lift means lower MSE relative to the residual alone.

| Signal | Residual MSE | Early MSE | Early lift | Uniform lift | Shuffled lift | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Decay | 35,014,831.00 | 14,547,229.70 | +58.45% | +47.99% | +35.75% | Pass |
| Stale | 5,884,772.25 | 9,088,607.91 | −54.44% | −24.00% | −4.24% | Prune |

The gate requires at least 2% lower MSE and strictly less than 5% extra
arithmetic. A four-tap dot product, coefficient complement and blend cost
11 operations against 256 for the residual updates, or 4.296875%. This counts
scalar multiplications and additions, excluding indexing, storage and verification.
The gate compares integers before rounding. Divide each reported squared-error
numerator by `mse_den` to recover its MSE. Even the shuffled weights help
under decay, so the full improvement cannot be attributed to the early weighting.

## What the checks establish

[Guard.lean](Guard.lean) imports only `Init.Data.Int.Basic`. The runner audits
all 35 theorems for empty axiom sets and runs `leanchecker --fresh Guard`
below 250 MiB peak RSS. The proofs cover address injectivity, preservation of
logical reads across writeback, serialisation at drain with exclusive keys,
replay rejection, the 32-bank XOR bijection, tile bounds, plane separation and
modulo dispatch. Clearing denominators gives a coordinatewise infinity-norm
bound for arbitrary finite convex depth banks over signed inputs.

The mutation gate pairs 25 cache faults, 26 tile and dispatch faults and
24 depth faults with clean controls. All 75 faults were detected and all 75
controls passed. The cases include a binary64 comparison that rounds a missed
lift threshold into a pass. The result covers these specific injections.

The benchmark counts an entire cache transaction, a 32-lane warp, one head
mapping and a four-tap blend as four checks. It requires a median of at least
30 million checks/s over three runs of 16 million checks each. The proof
concerns the abstract protocol. The CPU runs measure verifier throughput.
Neither establishes device synchronisation or recall on trained workloads.
