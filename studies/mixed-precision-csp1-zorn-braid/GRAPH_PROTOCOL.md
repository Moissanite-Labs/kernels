# Public byte protocol

Each example is a complete prefix of exactly L bytes. The expected next byte is withheld. Every neural arm gets those L bytes as ordinary token IDs in 0…255. There is no task embedding, special padding channel or answer mask. The sidecar reads exactly the same bytes. Its parser and algorithms are an additional, hand-coded capability with zero learned parameters. An always-query sidecar can solve these tasks without a backbone. The benchmark must separate that ceiling from any gain attributed to routing.

## Wire format

The four ASCII bytes `G40!` precede zero or more four-byte instructions and one four-byte query at the end. Each record is `op, bank, i, j` in unsigned bytes. Bank 0…3 selects one relation and its separate register files. Vertex and key IDs range from 0 through 31. The initial graph and key map in each bank are empty. Decimal registers start at zero. Each complete call creates fresh state.

| op | Public instruction |
| --- | --- |
| 224 | Insert directed edge i → j in the selected relation. |
| 225 | Assign byte j to key i. |
| 226 | Copy the current byte at key j into key i, by value. |
| 227, 228 | Set position i of decimal operand A or B to digit j. Position 0 denotes units. Each operand has 12 positions. |

| op | Public terminal query | Scored sample support |
| --- | --- | --- |
| 240 | Is j reachable from i, allowing a zero-length path? | 0, 1 |
| 241 | How many edges are in a shortest i → j path? | 2…6 |
| 242 | Is there a nonempty directed cycle through i? Requires j = i. | 0, 1 |
| 243 | What is the parity of the shortest i → j path? | 0, 1 |
| 244 | Was key i most recently written before key j? | 0, 1 |
| 245 | Return digit i of A+B. Requires j = 0. | 0…9 |
| 246 | Return the current byte at key i. Requires j = 0. | 0…9 |

Distance and parity yield 255 when unreachable. Addition supports positions 0…12 including carry-out. Only one answer byte is scored per example. This is a test of digit retrieval after exact addition, not sequence generation of the full result. Malformed records, embedded queries, unbound reads and invalid operands raise `ValueError`. The public `is_query` check recognizes framing. It does not grant validity to the body.

## Exactness and resource bounds

Induct over public records. Edge insertion preserves precisely the union of directed edges by bank. Each assignment or copy overwrites one destination with its new value and write time, leaving every other entry unchanged. Copies read the pre-update source. Digit writes modify precisely one base-ten place. These invariants give exact order and binding answers.

Breadth-first search pops vertices in nondecreasing depth. The first edge into the target gives the minimal positive path length. Zero-length paths are handled separately. For an anchored cycle, the search checks for return to the source before testing membership in the visited set. Thus it detects a positive return even on a self-loop. Exhaustion proves absence. Reachability and parity follow.

For addition, after k columns, the integer represented by the low k positions of the two operands summed equals the emitted low k digits plus the carry times 10^k. Taking quotient and remainder of the next column total by ten preserves the equation. The total is at most 19. The last carry is retained. No floating-point quantity participates in the exact answer.

Parsing costs O(L). A graph query additionally costs O(V+E) and addition O(D) for D digits. The implementation stores O(B(V²+K+D)) bounded slots for B banks, K keys, V vertices and D digits. Write times use O(log L) bits each. Input storage, the neural cache and host-device transfers are separate costs. There is no claim of constant-time exact reasoning or unbounded graph capacity.

## Information boundary and negative controls

`graph.py` imports only the queue and binary-record reader. The inference call consumes immutable bytes, has no instance state, and cannot read labels, templates, seeds, file contents, previous calls or future bytes through its implemented data flow. The framing predicate uses public bytes alone. Therefore for any two evaluator records with identical prefix bytes, substituting labels, task metadata or held-out references leaves the sidecar output unchanged. This noninterference property assumes the sealed code and unchanged constants. It does not establish that a generator is free of all statistical shortcuts or that a neural policy is calibrated.

The evaluator in `graph_cases.py` labels generator tuples before serialization. It relaxes directed edges by Bellman–Ford, traces assignments and copies backward, and computes the sum using positional integer powers. The sidecar uses none of those label routines. Generator target choices only condition construction and are checked against independent semantics. The shuffled twin orientation and pair index are absent from the wire.

Each twin pair has two different labels, equal byte histograms, and identical final 75% of the input including the query. Only two early records differ. A deterministic function of that suffix, histogram, or both must give the same prediction on the pair and scores at most 50%. Replacing each input by its twin while retaining the original target makes an exact executor score zero. With five pairs per task each answer in the designated support occurs equally often. Task supports differ, so a single overall 1/256 chance rate would be misleading.

* Reachability, cycles, distance and parity change by redirecting an early edge. A second edge preserves the byte counts. Vertex IDs and relation banks are randomized. Unrelated cycles remain present and distance and parity have a competing longer path.
* Order exchanges the first two relevant writes. Binding exchanges assigned values, copies them through other keys and overwrites their sources.
* Addition exchanges a units digit with another bank's digit across the carry threshold. Every intermediate column through position i−1 sums to nine. The scored position i is in 8…11. One early units decision therefore changes the high digit even at 4,096 bytes.

The CPU verifier checks 280 balanced examples, 1,456 additional queries on independently randomized programs, 256 complete additions including maximal carry propagation, 11 malformed streams and fresh-state isolation. For seed 407003, the ordered concatenation of each prefix and its withheld label in ascending length order has SHA-256 `617ab9ddc87013c30466311d8003af75337ca8250e8d520b525a0908b4cff860`.
