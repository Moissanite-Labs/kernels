# Independent checks of the exact inference path

**Conditional pass · SYMBOLIC_ALGORITHMIC_REFERENCE · NO_PROMOTION**

The frozen [report](TRI_OPERATOR_FINAL_REPORT.md), [specification](TRI_OPERATOR_RELATIONAL_SPEC.md) and [recursive checks](RECURSIVE_WHY_PEEL_TRI_OPERATOR.md) support the binary boundary-query construction under their stated cost model. Three qualifications matter in use. The closed gate must enclose the entire side computation. Retained key and value rows must remain stable. The lossless archive needs intact frames.

The [standalone oracle](verify_tri_operator_independent.py) uses only the standard library and runs with all other project files absent. The [differential driver](check_tri_operator_differential.py) loads the targets and oracle separately. It computes expected answers from the oracle or from direct mathematical checks. The oracle pushes along outgoing edges and reverses those operations. A second method counts paths backward. A full prefix cache supplies the path truth. Test copies, fan-out lists and exact arithmetic are charged to the test bench.

## T1 · Audit the live state

For 65,536 events, 17 bits describe the event count. The tile has 1,056 bits, followed by a carry bit. Each of 63 labels and each of 63 dirty words costs 16 bits plus one check or overflow bit. Sixteen 18-bit indices cover three geometry fields, input position, stamp, both endpoints, tile number, length and cursor, sweep position, two parents, target and two loop bounds. Sixteen 17-bit registers cover the field operations, answer and control. Unsigned sums fit because even 65,520 + 65,521 is below 131,072. Subtractions can add the modulus first. The predecessor sentinel is 63, which fits six bits.

The independent packing check writes and reads every field of a stress snapshot. The implicit path takes **3,759 bits**. Explicit predecessors add 756 bits. Rounding the complete allocations to bytes gives 470 and 565. These reservations assume supplied geometry, typed banks with fixed bases and indexing relative to each bank. Variable addresses, separate bank alignment, source replay, full graph validation, arbitrary-width channel math and the codec would have their own costs. The snapshot checks field capacity. The host programs use substantially more storage.

Every one of the 65,536 possible single dirty words returned unchanged. A reduction without the quotient bit would merge 0 and 65,521. The independent and primary reads matched on 876 path queries and 3,072 general linear queries across seeded random, high and edge-case tapes. All 100 nonlinear circuits matched a direct integer evaluator with exact restoration. The nonlinear construction separately charges recursion and recomputation. The full graph passed 1,296 prefix checks against fresh adjacency traversal, replay and three interleaved shards. All 1,071 single flips in the 63 protected pairs were rejected before writing the tape. Flipping two bits can change a zero label into three with valid parity.

## T2 · Count exactly what survives

For each distinct tile-count prefix, record the set of possible last token bits. Let \((a,b,c)\) count prefixes with sets \(\{0\},\{1\},\{0,1\}\), initially \((1,0,0)\). At each tile of width \(2\le w<65521\), update simultaneously

\[
(a',b',c')=\big(b,\ a+b+c,\ (w-1)(a+b)+wc\big).
\]

For a desired count \(0\le r\le w-2\), either ending is possible from either incoming bit \(x\). To end in one, place \(w-r-1\) zeros before \(r+1\) ones. To end in zero, place \(r+1-x\) ones before the remaining zeros. Count \(w-1\) forces one from incoming zero and zero from incoming one. Count \(w\) requires a one on entry and all ones thereafter. The three sets prevent double counting.

Every boundary answer vector determines its count vector by successive modular differences. Apply 62 widths of 1,056 then one width of 64. The exact class count \(D=a+b+c\), printed by the oracle, obeys \(2^{628}<D<2^{629}\). This independently certifies **629 persistent answer bits** for the full set of 63 queries with no replay or additional history. Small shapes were also exhaustively enumerated. At width six, 11000000 and 00011000 give the same tile counts but disagree at position two. A linear cache retains that distinction. A running residue and one carry suffice for the endpoint alone.

## T3 · Attack the assumptions

| Matched change | Observed consequence |
|---|---|
| Replace the suffix predicate or swap the two causal labels on the balanced eight-token pair | The exact cache scores 2/2 at boundary six. Both nulls score 0/2 there and 2/2 at the endpoint. The shared endpoint alone caps first-boundary accuracy at 1/2. |
| Walk the saturated-logit generator backward | The floored central averages are 2, 5, 153, 2,068 and 20,651. The separate eight-bit rounded pool first merges its complementary values at 8,178. The growing exact cache still distinguishes them. |
| Round the borrowed affine register on the forward pass | At eight fractional bits and depths 8, 9, 12 and 16, half-up restoration errors are 0, 1, 15 and 255. Nearest-even gives signed error -1 past depth eight. A different half-step deposit at depth 16 loses 128 in the read and 1/512 on the tape. |
| Vary the common nuisance and attack opposite noise corners | All 692 strict-interior cases recover the integer. The primary decoder rejects three ambiguous midpoints. Twelve cases above the radius silently select the adjacent integer. The closest tested gap on either side of 1/6 is \(2^{-120}\). |
| Corrupt the five-lane cycle reading | Third differences correct 405 one-lane cases. The two-lane change from zero to (0,0,2,6,0) decodes to two. |
| Change only the binding of a diagnostic write with the gate closed | The isolated squared-loss change is exactly zero. Aliasing the first base coordinate changes it by three. The lazy latch skips a throwing callback. The diagnostic inference routine itself rejects ambiguous observations before returning either output. |
| Quantize two halves with a shared scale | The first reconstructed word changes from 102 to zero. Twelve intact independent frames match byte for byte, including all 65,536 ordered word patterns. In the zero frame with 32 columns, toggling bit seven of byte 57 (zero-based) silently changes word zero to eight. Structural parsing provides no general integrity guarantee. |
| Overwrite the nested rows after retaining attention state by reference | With one key 1 and value 2, appending query/key 1 and value 0 gives 1. Changing the saved inputs to key 2 and value 20 changes the result to 40/3. Keep the original rows immutable or charge for ownership and any copies. |

The quantized-risk upper bound in the specification also requires every measurement inside the bin range, as in the observer manuscript. With the scalar identity, codebook \(\{2,4\}\), two bins and range \([-1,1]\), clipping both measurements into the top bin gives squared risk 1, exceeding the putative upper bound 1/4.

## T4 · Limit the conclusions

**Certified within the declared models.** The directed graph recurrence, restoration, closed-gate isolation, sharp open radius, answer-bit optimum and exact frame lengths pass. A 64-word zero frame costs 1,232 bits against 1,024 raw. All set partitions through nine queries at three history lengths confirm the cold, no-retention tile minimum. The driver checks 567 cost settings, 132 split runs, a rational continuation after 16,384 rows, 1,992 quantum budgets and 2,400 synthetic dispatch snapshots. The dispatch tests exercise reservation pressure and worker occupancy. They do not establish reachability of every snapshot. The offline cohort relaxation yields 43,096,688 additive pairs per worker.

**False generalizations.** The packed path cannot answer arbitrary interior questions. A gate cannot undo earlier mutations. A lossless frame can carry an incorrect value. An exact dense schedule gives no universal work bound for approximate or structured operators. The full-forward contract and dispatch contract require separate quality, timing and memory measurements. The reported trial breakdown was not re-fetched in this audit. A zero-reward count cannot establish a bottleneck. Hardware speed, trained quality, device memory use and deadline compliance remain open.

## Reproduction and digests

Run the five programs and the fenced Python block of the recursive analysis from the project root with each of `-I -B`, `-I -O -B` and `-I -B -W error`. Repeat the standalone oracle alone in an otherwise empty directory. All runs must exit successfully with zero stderr bytes and byte-identical stdout per target. No bytecode cache may appear. Syntax-tree checks must find zero float or complex literals and zero assertion statements in these programs, the graph reference and the recursive analysis block. Source and stdout digests are recorded in `SHA256SUMS.txt`.
