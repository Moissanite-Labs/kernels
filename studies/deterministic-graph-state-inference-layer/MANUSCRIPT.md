# Exact graph state for late queries and noisy cycle observations

**Decision.** Use a typed table for mutable facts and a separate forest for additive constraints. Preserve the original text and make every write conditional on contextual authorization. The symbolic reference passes. **NO_PROMOTION** for learned extraction, GPU speed or fabric choice.

The main result is a way to **merge noisy evidence in any shard order while retaining the first contradiction**. Subtracting a tree path before correcting a sensor error makes a cycle identifiable even when none of its individual edge values are identifiable. Keep the raw observations on a small subset of edges so the receiver can change the tree.

A 65,536-event example retains 32 records, including the offending chord. An independent 32-key table ties the graph on direct retrieval.

## 1. Boundary with the transformer

[The graph-aware tokenization study](https://github.com/Moissanite-Labs/kernels/issues/103) attributes 215 of 216 first misses on required clean chains to binding. An exact ledger cannot repair an operand it never receives. The following split gives a diagnostic ceiling and an interface for a causal reader.

1. Preserve ordinary tokens. A span proposer can attach overlapping candidate IDs, relation types, offsets and hypotheses. A contextual reader can use full-width calibrated features from several frozen layers and local attention. It decides whether to authorize, correct, retract or abstain. Only a resolved decision and a unique source handle reach the state machine.

   A rejected proposal advances the clock without mutating facts. Keep an external proposal tape if later adjudication is required.

2. For a query, retrieve the typed path, including the source handle of each successful hop. Stop at the first missing key. A separate constraint query can veto a proposed answer, with an explicit policy for missing or inconsistent evidence. Neither equality of numerical potentials nor connectivity merges entity IDs.

3. For [graph-conditioned execution](https://github.com/Moissanite-Labs/weft-loom/issues/96), restrict a side branch to the retrieved neighbors and keep the sequential fallback. Each hop executes one typed gather, with a declared hop budget. Routing is discrete and frozen in this study. No gradients pass through IDs.

   The fact graph, execution order and physical routes have distinct semantics. Fixed routing is an essential control.

**Closed-gate lemma.** At layer ℓ use `h′ = h` by returning the original input object when the gate is zero. Otherwise use `h′ = h + γΔ`. Branch before invoking the side computation in a deployed caller. Python evaluates function arguments eagerly, so pass `None` on the closed branch.

With the same tokens, masks, cache, parameters, operation order, random draws and downstream state, induction over downstream maps gives identical logits and hence identical loss, `|ΔL₀| = 0`. A shared mutable cache, a consumed random draw or different batch arithmetic voids the premise. Multiplication by zero after an invalid intermediate is unsafe.

The executable checks identity and exact three-logit equality on 32 width-1536 inputs, then an open half-gate with logit change `(1/2, −3/2, 0)`. Open-gate utility remains unmeasured. There is no pretrained checkpoint measurement here.

## 2. Operators and invariants

Let `V = {0,…,n−1}` and let `R` contain r relation IDs. Use one strictly increasing nonzero stamp per event, unique across shards. Arithmetic for constraints is in `F = Z/65521Z`. Trial division through 255 suffices to check primality.

**Mutable facts.** For each relation a, the partial function `Tₐ(u)` has at most one live destination and its latest source stamp. Equivalently, the incidence matrix of that typed relation has a one-hot or zero row at each source. A write replaces one row. An object-guarded drop clears the row only on an exact match.

An explicit unconditional drop clears the key irrespective of destination. A walk applies the indicated functions left to right, with a missing destination absorbing. Induction on the hop count proves the endpoint and the entire chain of handles. Rebinding an intermediate updates every alias on its next read. For `A→B→D` and `A→C→D`, endpoint scoring alone misses the wrong middle hop.

**Equations.** Each directed link e from u to v has label d and incidence row `Bₑ = eᵥᵀ − eᵤᵀ`. This is the constant one-dimensional sheaf with identity restrictions and coboundary B. The equation is `Bx = d`. The state maintains a spanning forest with potential differences, factoring out one additive constant in each connected component. Links accumulate.

A mutable fact retraction has no effect on the equations. Start a new epoch and rebuild from retained authorized constraints for arbitrary equation deletions.

**Theorem 1.** A component is consistent exactly when every signed fundamental cycle sum vanishes. To see necessity, telescope the potential differences along a closed walk. For sufficiency choose a tree root at zero and integrate along its unique paths. Each chord is satisfied exactly when its label equals the signed tree difference. This includes parallel arcs and loops.

The forest equations have a unique solution modulo the root constants, so a bad chord and its tree path form a certificate.

In `find(u) = (a,s)`, s is the potential at u less the potential at root a. For `find(v) = (b,t)`, attaching b below a requires `x[b]−x[a] = d+s−t`. Reverse the sign on swapping roots. For equal roots that same expression is the cycle residual. Keep the earliest nonzero chord by stamp, taking the earlier witness when components merge.

The original accepted edges are stored separately because union parents can represent derived equations. `diff` returns `None` across components, `"conflict"` for every connected pair in a bad component, otherwise `(t−s) mod 65521`. No contradictory component supplies a numerical answer.

Union by size at least doubles the containing component for every depth increase. Without path compression the worst case is at most `⌊log₂ n⌋` parent steps. Writes and single-hop reads are O(1), a k-hop trace costs O(k), and equation insertion, difference and witness lookup cost O(log n) for n ≥ 2. Expanding a certificate path from the stored forest by a scan costs O(n) work and scratch.

The logarithmic bound covers the witness handle. These are word-RAM bounds with addressable, preallocated tables, bounded stamps and fixed-width field operations. No bound independent of k applies to reading k arbitrary relation IDs.

## 3. Compaction under reorder and continuation

Let C(E) scan stamped equations in ascending stamp order. Keep all component-joining edges and the first inconsistent chord **per final component**. With c final components there are n−c joining edges and at most c witnesses. Thus at most n records suffice. The bound is sharp for this representation, for example one nonzero loop at every vertex.

**Theorem 2.** For disjoint globally stamped equation shards A and D, even with interleaved stamps,

    C(A ∪ D) = C(C(A) ∪ C(D)).

Every locally discarded edge has an earlier local path. It cannot enter the global forest. Prefix connectivity survives deletion because the retained local joining edges already connect its ends at its stamp. Hence the same global forest is selected. Consider the first bad global chord e in any final component. The preceding edges in that final component admit a common potential.

If e joins locally it survives. Otherwise its earlier local path must give exactly the same difference as the global tree path, by the common potential. It is therefore locally bad. No earlier local bad chord can exist in that local final component, which lies inside the global one. Thus e survives too.

Replaying retained edges in the identical forest preserves its residual and cannot create an earlier bad chord. This proves equality of the actual stamped certificates. By induction the reduction is associative and commutative on disjoint inputs with fixed stamps. Restamping after permutation can change provenance.

**Continuation lemma.** From an empty ledger, restore the final live writes, C(E), and if necessary one skip at the high-water stamp, in stamp order. This reproduces every live row and handle, the forest, its component witnesses and the clock. All future legal suffixes therefore have identical answers by induction. `checkpoint` emits at most `nr+n+1` records.

It scans the table and sorts the selected records, costing O((nr+n) log(nr+n)) in the worst case. `fold` sorts the input summaries and scans them, costing O(m log m + m log n + n) for m input records. Checkpointing is separate from online updates.

Guarded drops preclude blindly combining independently emptied mutable snapshots. Shard one writes B and shard two drops B. Shard two alone looks empty, yet forgetting its drop resurrects B. Route each mutable key in source order to one owner, or retain its ordered operations. A stamp is a pointer to provenance.

Recovering the exact text, overwritten facts, rejected hypotheses or arbitrary time travel requires external history. Even `put(B), put(C)` and `put(D), put(C)` produce the same final row and stamp. An unlimited binary history of length T needs at least T bits for exact replay.

## 4. Cancel the observer on cycles

**Theorem 3.** For each edge e and lane `i ∈ {1,…,5}` assume a measurement

    y[e,i] = d[e] + a[e] i + b[e] i² + g_i(v) − g_i(u) + ε[e,i]  in F.

The functions g are arbitrary vertex offsets fixed across the relevant stream for each lane. For every tested fundamental cycle assume the signed aggregate of ε is nonzero in at most one lane. A single faulty physical lane over the whole stream suffices. The receiver need not know its index. The condition is on the cycle, stronger than one arbitrary fault on each edge.

On a tree edge, store the five measured differences. For a chord subtract the five signed forest path sums from its samples. This annihilates every g, even when its dependence on i is arbitrary. The result is a quadratic evaluated at five positions with at most one error. Its intercept is exactly the true cycle residual. Among the ten triples of positions at least one is clean.

Interpolate each triple and accept a polynomial agreeing in at least four places. Two candidates would agree in at least three places, so their difference of degree at most two vanishes identically. If none passes, reject the packet before changing state. The finite field keeps the calculation exact. With g absent, `decode` also works on an individual edge under the one-error premise.

`CycleObserver` inserts zero on each tree edge of its normalized graph and the recovered residual on each chord. These are the physical labels minus the coboundary of the integrated true tree potential. Theorem 1 now gives exactly the physical contradiction decisions and witness stamps. Five offsets share the same forest topology.

Work remains O(log n) per event with constant-size interpolation. Open-path values are unidentifiable in this model. On a single arc, label 1 with all end offsets −1 gives the same all-zero probes as label 0 with zero offsets.

**Corollary.** In `probe_fold.py` keep the original five probes on the edges selected by C, including the witness. When re-merging, recompute the tree and subtract paths again. Under the cycle premise at **every reduction node**, Theorems 2 and 3 give exactly the selection made on the full clean input, with at most n raw records per output summary.

A global single faulty lane suffices for every merge tree. Locally normalized labels alone are insufficient. Two shards each holding one parallel edge, of values 0 and 1 respectively, each normalize to zero. Merging those zeros hides the conflict. Raw probes preserve it. The receiver must share a common set of lane-specific vertex gauges on overlapping shards.

The streaming merge of p sorted parts uses O(n+p) working records including its heap, and O(m(log p + log n) + n log n) work including final sorting for p,n ≥ 2.

**Sharp failures.** At positions 1 through 5, `(0,0,2,6,0)` is two errors from zero and one from `(i−1)(i−2)`. A one-error decoder must return intercept 2. Unconditional loud failure on two errors is impossible here. Even if each edge has only one faulty lane, two parallel zero edges with errors −2 on lane 3 and +6 on lane 4 respectively create the same false residual.

For arbitrary unstructured noise, different signals can produce identical observations. No denoising of unrestricted attention activations or white noise is claimed.

## 5. What attention has to retain

**Theorem 4.** Each of three late-query families requires at least m accessible bits across a query-independent prefix boundary. Write a binary vector x of length m.

* For current facts, write `1−xᵢ` then `xᵢ` to key i. Allow an arbitrarily long common suffix on other keys.
* For a join, use distinct `aᵢ→bᵢ` followed by `bᵢ→t[xᵢ]` under a second relation. Fixed additional links can precede the pair.
* For consistency, use disjoint paths `aᵢ→bᵢ→cᵢ` with labels `xᵢ,0`. The late suffix adds `cᵢ→aᵢ` with label zero and asks whether that component conflicts.

Each suffix i reveals `xᵢ`. If any two prefixes collide in surviving state, query a differing coordinate. Thus at least `2^m` states are necessary. With B bits, at most `min(1,2^(B−m))` of uniform prefixes can be answered correctly on **all** suffixes. Storing m bits attains the bound for exact binary retrieval. Count every available key, value, cache, side channel and external record.

For H linear-attention heads with r features and v value coordinates each, p bits per accumulator, including r normalization accumulators per head and b other bits, `pHr(v+1)+b < m` rules out exactness. Growing elapsed time at fixed live width by itself gives no such bound.

**Theorem 5.** Even with an unrestricted encoder z, suppose all m suffix decisions are the signs of `A z(x)+c` with fixed A,c, positive meaning one. Then `rank A ≥ m`. There are finitely many inputs, so subtracting a sufficiently small positive constant from all scores makes ties strictly negative and preserves every decision. If rank is smaller, take nonzero w with `wᵀA=0`.

Choose x to match the signs of w on its support and then complement x. The two inner products with w have opposite strict signs but must equal the same constant. Contradiction. Rank m suffices via signed bits. A positive normalizer can be cleared if the resulting decision numerator is affine in the same summary.

This is a wall for a **fixed affine decision map**. Low rank of pre-softmax scores does not imply that property. On m unique keys, base-two logits `−C(i−j)²` have rank at most three by expansion. For `C = ⌈log₂ m⌉+1` the entire off-key weight is less than half the matching weight. Signed values recover any requested bit by sign.

A full cache with an exact key mask and latest-position tie rule also handles overwrites and can chain reads. Adaptive decoding, rescanning or a growing cache invalidate an unrestricted attention impossibility claim.

## 6. Executable checks and controls

Run from this directory with standard Python. No external weights, data downloads or third-party modules are needed.

```sh
for source in graph_det_layer.py verify_graph_det_layer.py probe_fold.py fabric_trace.py
do
    python3 -I -B "$source"
    python3 -I -O -B "$source"
    python3 -I -B -W error "$source"
done
```

The primary verifier makes **469,103 checks**, counting predicates, including 12 invalid-input rejections. It enumerates all 4,096 length-four lists from eight signed edges against a traversal oracle, and all 2,401 length-four edit tapes from seven events with every one-event continuation. A balanced 65,536-vertex forest reaches depth 16 and a final false chord.

All 32 five-bit vectors survive all three query families. All 128 strict paths of lengths one to four pass. Rotating first-hop destinations preserves the destination multiset and breaks **128 of 128**. The probe extension checks 625 four-edge tapes under interleaved reduction and one 65,536-edge burst. Its 1,572,864 wire bytes compact to 768 certificate bytes with first bad stamp 32,772.

**Matched needle pair.** For each N, two streams differ only in the bit x written at key 0 and its complement at key 4. All other events overwrite keys 1 to 3 with zero. The request is the latest value of key 0. Each reader receives the same canonical stream. The graph checks every immediately written slot as well. The fixed table and full-cache controls match its final answer.

The three restricted observations below use the best possible decoder for this balanced pair, scoring one hit if indistinguishable and two otherwise.

| Events per stream | Graph | Fixed table | Masked cache | Rounded pool | Four buckets | Last 32 events |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 2 | 2 | 2 | 2 | 1 | 1 |
| 8,192 | 2 | 2 | 2 | 1 | 1 | 1 |
| 16,384 | 2 | 2 | 2 | 1 | 1 | 1 |
| 32,768 | 2 | 2 | 2 | 1 | 1 | 1 |
| 65,536 | 2 | 2 | 2 | 1 | 1 | 1 |

A base-two score gap of four gives match weight 16 and other weights 1. The exact pooled output is `(1+15x)/(N+15)`. Round to the nearest multiple of 1/256 with ties up. Both map to zero once `N+15 > 8192`, first at N = 8,178. The verifier checks both sides of that threshold.

The four-feature additive reader sums values by key modulo four, so the complementary pair always contributes one in the same bucket. The raw suffix loses both early records. These comparisons match information at input. They do not match execution cost.

This is a logical collision test on two constructed streams at each size, with no measured language accuracy or statistical significance implied.

## 7. Packed kernel contract

These are design bytes for a fixed-capacity implementation. Python lists, arbitrary-size integers, optional input tapes, model memory and allocator overhead are outside the packed arena. No device allocation was measured.

**Transport.** Little-endian `<IIII>` occupies 16 bytes per canonical event. Words are stamp, u, v and `(op << 30) | arg`. Stamps range from 1 through 2³²−1. Use `1 ≤ n ≤ 2³²−1` and `1 ≤ r ≤ 2³⁰`. Reject invalid operands, out-of-order stamps and wraparound before updating. A new stamp epoch requires a coordinated reset or wider source handles.

| op | arg | v | Effect |
|---|---|---|---|
| 0 | relation | destination | replace row |
| 1 | relation | expected object or all ones | guarded or unconditional removal |
| 2 | residue below 65521 | endpoint | add equation |
| 3 | zero | zero, with u zero | advance clock only |

For raw equation probes use a separate stream of `<III5H2x>`, 24 bytes with stamp, endpoints, five residues and two zero padding bytes. Each stream has its own declared format. At E canonical events per T tokens the traffic is `16E/T` bytes per token, exactly 16 at one event per token. An archived tape costs 16E bytes. A 65,536-event canonical tape is 1,048,576 bytes.

The needle snapshot has five live keys and takes 80 bytes. Do not count an unbounded external offset table as free memory.

**Global layout.** Round nr and n up to multiples of 32 called S and V respectively. Reject capacities exceeding device memory or checked 64-bit byte addressing. Start on a 128-byte boundary. Reserve 128 bytes for n, r, clock, forest count, status and padding. Lay out the following unsigned 32-bit planes consecutively, in row order within each plane.

| First byte | Plane lengths | Contents |
|---|---|---|
| 128 | 2 × S | destination, stamp at `u*r+rel`, stamp zero means empty |
| 128+8S | 3 × V | parent, root size, potential offset |
| 128+8S+12V | 4 × V | earliest bad record by root, stamp zero means none |
| 128+8S+28V | 4 × V | original forest records by acceptance index |

For a plane of length L and field f counted from zero in its group, tile j lane i starts at `base + 4(fL+32j+i)`. Mask padding lanes. Initialize parents to self, sizes to one and other fields to zero. The canonical arena is **128+8S+44V bytes**. At n=32, r=1 this is 1,792 bytes at every horizon from 4,096 through 65,536 events. The mutable planes alone use 256 bytes.

At n=65,536, r=1 the arena is 3,408,000 bytes. The raw probe variant can share parents and sizes, use five offset planes instead of one and widen both record groups to six words each. This adds 32V bytes. In this variant the normalized tree potential is implicitly zero. Retain the raw witness under the same stamp.

**Schedule.** One 32-lane block owns one sequence. Stage two 32-record canonical tiles in shared SRAM (1,024 bytes) and one 32-answer tile (512 bytes). Each answer has status, payload, source stamp and completed-hop count. Use status 0 for success, 1 for missing or disconnected, 2 for conflict and 3 for invalid input, zeroing unused words.

Emit full traces to a separate bounded output ring, stalling before overwrite. For raw probes the two input tiles take 1,536 bytes. State lives in global memory, scratch above excludes registers and optional trace output. A lane loads each record, then a block barrier precedes a single ordered commit loop.

For each commit the owner reads parent chains, computes the shift, writes records and publishes the clock last. No concurrent readers during mutation. A block barrier releases same-snapshot queries, one per lane, then another precedes the next commit. Stop on malformed input. Parallelism comes from independent sequences, read batches and disjoint summary reductions. Hot keys serialize.

No atomic race decides order.

Reduce field sums and differences after each operation. Use unsigned 64-bit intermediates for products and add the modulus before subtraction. Interpolation uses a fixed table of inverses of 1 through 4 modulo 65521. Avoid low-precision neural accumulation in the state path. For raw shards retain observed labels until the next tree has been chosen.

Query hardware and reference must agree on every stamp and conflict before performance comparisons.

## 8. Transport counterexample

For [collective schedules](https://github.com/Moissanite-Labs/kernels/issues/113) and [fabric evaluation](https://github.com/siliconcordat/loom/issues/15), `fabric_trace.py` supplies a synthetic owner-routing trace.

It regenerates the [pinned directed adjacency](https://github.com/Foundation-0/math0/blob/2cdcd754/studies/cayley-degree-diameter-and-cages-wave2/results/interconnects/d_3_6.json) from three permutations and checks its digest. Compare generalized Kautz arcs `u → (−3u−i) mod 432` for i=1,2,3. Each fabric has 432 ranks and three outgoing arcs per rank. No reverse link is implicit.

Four records per origin arrive at slot zero. For origin s and wave w the owner is `(37s+53w+11) mod 432`. In the skew case force waves 1 through 3 to rank zero. All keys are distinct. Route by ascending-neighbor shortest paths either directly or via rank zero. Both schedules deliver the same 27,648 payload bytes.

Each directed arc sends one 16-byte packet per slot, with a FIFO of 1,728 records and packet-index tie breaks. Every arc can accept the entire burst, so there is no backpressure cycle. While packets remain in transit a nonempty queue advances at least one hop on finite routes. Percentiles use nearest ranks and include local zero-slot delivery.

| Fabric | Traffic | Route | Arc bytes | Peak arc bytes | Peak FIFO | p50 | p99 | Last slot |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Cayley | uniform | direct | 137152 | 240 | 7 | 8 | 14 | 18 |
| Kautz | uniform | direct | 136896 | 256 | 9 | 8 | 15 | 17 |
| Cayley | uniform | relay | 273152 | 12160 | 368 | 330 | 747 | 764 |
| Kautz | uniform | relay | 273152 | 16384 | 648 | 424 | 1012 | 1028 |
| Cayley | skew | direct | 136592 | 7312 | 276 | 146 | 440 | 457 |
| Kautz | skew | direct | 138096 | 12304 | 486 | 175 | 752 | 769 |
| Cayley | skew | relay | 170720 | 9664 | 368 | 287 | 587 | 604 |
| Kautz | skew | relay | 172016 | 16384 | 648 | 376 | 1007 | 1024 |

Use `--detail` for each directed load, origin, key, payload, arrival and path. Uniform direct delivery reduces peak arc load by 16 bytes on Cayley but finishes one slot later. This example isolates transport of independent records. It excludes placement, headers, acknowledgments, finite injection bandwidth, receiver work, energy and fault rerouting.

Full collective suites and calibrated chiplet and rack models remain open. Require at least 10% modeled critical-path or energy reduction on two representative matched-budget workloads without material tail regression before advancing.

## 9. Failure cases and next experiment

* A positive statement and its denial can emit the same candidate triple. A deterministic reader given only that triple must take the same action on both. Even a perfect prefix classifier cannot distinguish two worlds with the same observed prefix and different referents for “she”. Preserve alternatives or abstain.

* An old deletion of B after replacement by C is harmless with the object guard. A sequence B, C, B followed by a deletion meant for the first B still matches. Check the source stamp at the authorizer for version-sensitive deletes. Two simultaneous objects for one key also require a richer schema.

* Field equality differs from integer equality. A loop labelled 65521 becomes zero. Even individually small labels can sum to a nonzero multiple of the modulus. Use different arithmetic when integer consistency is required.

* A closed walk need not be an injective embedding. Alternating on a two-vertex edge produces a length-four closed walk but no four-vertex cycle. For arbitrary-width queries encode each host neighbor under its own relation slot and allow the pattern to quantify over those slots. An injective copy of a variable-size clique then decides CLIQUE.

   The single-path and additive operators give no general polynomial bound for this extension.

**Next gate.** At short context first cross actual versus annotated operands with locked versus annotated actions on the same 32 slots. Count annotated cells only as ceilings. Hold splits and compute fixed across ordinary versus span-aware input, dense versus graph-conditioned attention and fixed versus reconfigurable execution.

Include the same extractor with graph access, raw token and span pooling, recurrence, scrambled topology, fixed tape and full cache. Use at least five paired seeds for learned arms. Score strict chains, first broken hop, current-fact recall, false updates, stale deletions, true corrections, negation, quoted and ambiguous pairs, abstention and coverage.

Count parser, encoder, routing, cache and graph in setup, prefill, decode, peak allocation and energy per correct answer. Stop at 16K if end-to-end gains fail, if refusal alone explains the gain or if closed-gate logits change. Long symbolic streams do not clear that gate.
