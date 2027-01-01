# Independent audit of non-erasing combinators and reversible graph rewriting

## Evidence and independence

`verify_nonerasing_ski_graph_independent.py` is a standalone standard-library program. Its inputs are generated internally. It uses no peer implementation, generated fixtures, shared helper modules, files, or random samples.

The two verifiers share a mathematical contract and a wire format. The independent reducer, graph engine and original test suite passed before source review of the other verifier. After comparison I added a second scoring convention to the noisy-readout test.

The syntax oracle scans a postfix tape. A stack tracks subterm boundaries and the
arguments of each application spine. A rewrite substitutes argument substrings into
a stencil at a half-open interval. The machine instead rewires addresses in an array
of 20-byte strings. The tape identifies a test site via a postorder walk. It supplies
neither a replacement subtree nor a reverse path to the machine.

## Exhaustive finite domain

For each basis `BI` plus the indicated subset of `KWC`, enumerate every ordered binary tree of one through four leaves over the basis and two data symbols. With alphabet size `m` this gives `m + m² + 2m³ + 5m⁴` trees. Count each basis separately.

Test every legal site, including proper prefixes of oversaturated applications. For the last three columns choose the **first postorder redex**, omit normal forms, and retain only the resulting term. The bit width refers to that finite map alone.

| KWC | Trees | Sites | Reducible trees | Largest fiber | Bits |
|---|---:|---:|---:|---:|---:|
| 000 | 1428 | 756 | 660 | 6 | 3 |
| 001 | 3405 | 1580 | 1430 | 6 | 3 |
| 010 | 3405 | 1980 | 1755 | 6 | 3 |
| 011 | 6954 | 3606 | 3282 | 7 | 3 |
| 100 | 3405 | 1980 | 1755 | 26 | 5 |
| 101 | 6954 | 3606 | 3282 | 37 | 6 |
| 110 | 6954 | 4290 | 3858 | 37 | 6 |
| 111 | 12747 | 7112 | 6524 | 50 | 6 |

All 24,910 contractions over 45,252 basis-indexed trees match the tape oracle. For each contraction the checker serializes the target, loads it in a fresh arena, undoes it, compares all bytes with the source, and replays to the identical target.

The header includes length, root and stack top. Cells include tokens, frames, detached data and padding. Initial address layouts alternate between preorder and reversed preorder. Full scans for verification are outside the local step cost.

## Attacks on the claims

### Separation and termination

* The three local statistics count absent slots, excess copies and inversions of first appearances of formal argument indices. Counting all inverted pairs agrees on every legal stencil. The tests recover all eight profiles and check a shortest **nonempty** trace witness by initial leaf count for each profile.

  For example, `C W x K → W K x → K x x → x` needs four leaves. A smaller input cannot expose `C` even later, since any enabled `W` below four leaves copies only a singleton. The all-zero profile also allows an empty trace on a single leaf.

* A flattened variable word is unsafe as an exchange detector. `W f (x y)` yields `f (x y) (x y)`. More strongly, set `t = K (K I x) y`. In a basis without `C`, `W f t → f t t → f (K I y) t → f (K I y) (K I x)` changes `fxy` to `fyx` with the initial multiplicities restored. This rules out endpoint-only reconstruction of the event ledger.

* Each linear contraction removes two tree nodes. Nested identities attain the bound. For `t₀ = x` and `tₙ₊₁ = W f tₙ` the innermost schedule takes `n` steps from `4n+1` to `4·2ⁿ−3` nodes, checked through `n = 12`. `W W W` rewrites to itself. `K x (W W W)` permits both a one-step normal form and a self-loop. No test infers termination, unique histories or confluence from a bounded run.

### Inversion and information

* `I (x y)`, `(I x) y` and `x (I y)` each have one redex and all yield `x y`. The projected example costs two bits at worst. Even with a fixed root, hiding the rule merges `I (x (y z))` and `B x y z`. The two sites in `I (I x)` give the same visible term from the **same** source. The full records distinguish them.

* A 160-bit frame occupies a reused cell. Allocation can be zero while retained information is nonzero. The inverse operates on reachable images with intact records. It has no obligation to invert corrupted snapshots. Under the fixed-word model, linear rollback touches boundedly many cells. Search, unbounded proposals, subtree copies, dormancy sweeps and whole-arena comparison have separate costs.

* Directed schedules include all 25 ordered pairs of primitive rules nested in the final argument, in both orders, with zero, one or two residuals. They cover contracting just one copy, then restoring both, internal stale ports after `K`, capacity refusal before mutation, and 32 successive `W W W` steps. Visible repetition can coexist with growing history. Clone addresses must be fresh.

* For a nonempty finite deterministic domain, rank each source within the fiber of its retained observation. A fiber of size `m` requires `(m−1).bit_length()` fixed-width bits by counting labels, and its ranks fit. Take the maximum for one common width.

  The checker constructs decoders for all 288 endomaps on labeled sets of sizes one through four and for explicit term families. Retaining the erased argument reduces the tested `K` fibers to singletons. No efficient general-purpose ranking algorithm or distributional entropy identity follows.

* Stepwise maxima can overcharge. Merge `0,1` into `u`, send `2,3` separately to `v,w`, then merge only `v,w`. Each local width is one bit and the composite also needs just one. Hidden controls must be included in the source if recovery requires them.

### Proposal gate

For `B a b c` use the same 27 equiprobable readout triples with and without the gate. Unguarded loss and duplication each have mass `7/9`. The theory's first-appearance inversion has mass `14/27`, the union `26/27` and the intersection `1/3`. As a sensitivity check, counting every inverted pair gives inversion mass `17/27` and intersection `4/9`.

Exactly `010`, `020` and `121` (zero-based slots) change classification, all already invalid for loss and duplication.

The guarded path accepts just the correct triple. Rejected states and accepted-then-undone states match the source byte for byte. The tests also flip each of the 256 bits of one valid offer per linear rule, check malformed words and lengths, and distinguish equal labels at different addresses. All 768 single-bit mutations fail.

Preserving the slot word alone would approve `(a b) c` in place of `a (b c)`.
The gate checks the complete wiring against a trusted site and instruction.
A wrong trusted instruction or a false premise can still produce a legal transition.
**NO_FORCED_LINK** applies to semantic truth, actual model behavior, hardware
performance, physical heat and energy. The probabilities describe the specified
finite channel only.

## Proof review and false-bedrock sieve

The four challenges in `RECURSIVE_WHY_PEEL_NONERASING_SKI_GRAPH.md` survive
the following checks against `NONERASING_SKI_REVERSIBLE_GRAPH_THEORY.md`.

| Sieve | Falsified shortcut | Surviving claim |
|---|---|---|
| T1 | Absence of a token alone settles macro expressibility | Opaque slot laws give trace support. Origin counts and the finite-probe argument separately exclude the missing closed macros. |
| T2 | Non-erasure enforces descent | The head charge gives descent without copying. The loop and growth schedules test two different failure modes. |
| T3 | Conserved data make a history unnecessary | The inverse recovers the instruction and the full prestate on its image. Coarser observations require their own fiber calculation. |
| T4 | Count equality decides semantic correctness | The bounded comparison checks exact wiring under trusted control. Rejection can persist forever. |

The delicate step in the exchange proof is closure under application. In the theory's notation, let `a = (∅,★)`, `F = {({a},★)}` and `X = {a}`. Then `F X = {★}` but applying the level-one truncation of `F` to the level-zero truncation of `X` gives the empty set. A low-level answer can need a higher-level witness. The proof uses the increasing union of products instead.

Each finite output level stabilizes, and inclusion and truncation preserve goodness. For the proposed exchange macro, `M I` would act strictly or constantly. Taking its first argument empty and second argument `K I` rules out strictness. Varying the first argument with second argument `I` rules out constancy. The proof avoids any normalization or confluence premise.

The primary source uses nested pairs and recursive path replacement. It tests site discovery, distinct images, all five packet types, 560 further transitions, 378 linear substitutions and 48 four-hop walks. The independent gate tests the linear packet language. Its graph engine also executes and reverses `K` and `W`.

The two implementations agree on the counts in the first three columns of the finite-domain table and on both readout conventions. For the preorder example `B a b c` the poststate has header `(7,1,3)`, application children `(5,2)` and `(6,7)`, and frame `(5,4,0,0,0)` in cell 3. This identifies the retained `B` token at address 4 without relying on term equality.

## Reproduction record

For each source, run `python3` with the three flag sequences `-I -B`, `-I -O -B`, and `-I -B -W error`. I compared raw stdout within each group of three. All six runs exited zero with **0 B stderr**. Each group's stdout was byte-identical.

No bytecode files or cache directories were present (`PYCACHE=0`). Syntax-tree inspection found no assertion statements, floating or complex literals, conversion calls to those types, or true-division operations.

| Source | Stdout bytes per mode | SHA-256 of stdout |
|---|---:|---|
| `verify_nonerasing_ski_graph.py` | 775 | `6972fd6e23de0cd49f6bc2003dace1630e8c3718ddfdbe31487074554da7c3b0` |
| `verify_nonerasing_ski_graph_independent.py` | 655 | `19c11dd390ed581e3cf4b3efc861f90ac0ea4e994f8c250c473142bf854d397a` |

The reports differ in coverage and wording. For file integrity, run
`sha256sum -c SHA256SUMS.txt` against all other shipped artifacts. The manifest
is generated after this audit and excludes itself.
