# Three operators for exact state in long-context inference

**Decision.** Keep a causal reader, an isolated transport path and a typed state machine. A reader proposes a write. A validator gives the write a unique stamp. The state machine answers a specified family of future queries. Transport preserves the operands needed to compute or check those answers. A closed output gate preserves the original computation. Opening it requires a separate quality test.

**Status** · `SYMBOLIC_ALGORITHMIC_REFERENCE` · `NO_PROMOTION` for learned extraction, device performance and benchmark improvement. Numerical leaderboard values below are reference observations. Packed sizes describe specified layouts.

**Principal results.** A 65,536-event path needs 3,759 reserved bits in the blocked boundary-query design (§3). The same claim would fail for arbitrary exact history queries (§5). A 64-word A 64-word base with full split correction costs at least 1,232 bits against 1,024 raw (§4). The full-forward target remains 13.720738563260682 ms. Of 84 attempts, 62 passed but missed the time cutoff, 21 produced no time and one tied the anchor (§6).

## 1. What can cross each boundary

Let $x_{\le t}$ be the token prefix, $h_t$ the frozen residual, $z$ the graph state, $c$ borrowed storage and $y$ a separate result register. Fix the admissible suffixes and the exact answers they can request. Two prefixes are equivalent if every such continuation yields the same answers, including observable provenance. An exact summary may merge only equivalent prefixes. Otherwise the distinguishing suffix is a counterexample. This criterion also suffices in principle, since a decoder can use a representative of each class.

| Boundary | Data and operation | Acceptance test |
|---|---|---|
| $P_{\rm sem}\to G_{\rm det}$ | A prefix produces proposals. A resolver emits an authorized, in-range stamped event or an explicit skip. | Preserve the source handle, causal order and original tokens. A crash cannot authorize a write. |
| $G_{\rm det}\to P_{\rm sem}$ | Read a snapshot by typed key, relation sequence or equation endpoints. Return status, payload and optional trace. | Missing and conflicting answers have distinct tags. Follow the sequential fallback on abstention. |
| $P_{\rm sem}\to U_{\rm cat}$ | Copy discrete control bits or lift a read-only function into a ring translation $(x,y)\mapsto(x,y+f(x))$. | Retain or reproduce $x$ until uncomputation. Legality of a translation says nothing about semantic accuracy. |
| $U_{\rm cat}\to P_{\rm sem}$ | Deliver a separately decoded feature $\Delta$ through an explicit gate. | When closed, return the original object before side evaluation. When open, measure both utility and disruption. |
| $G_{\rm det}\to U_{\rm cat}$ | Supply immutable labels or an ordered replay stream, with the modulus, topology and query declared. | The same input and ordering must be available for any inverse sweep. Charge storage or recomputation. |
| $U_{\rm cat}\to G_{\rm det}$ | Deliver a checked residue or syndrome, after decoding under a stated channel model. | Validate before commit. Return all borrowed bits and reject malformed encodings. An ambiguous observation cannot certify a fact. |

The three roles describe information contracts. They need no particular physical partition. A wide enough array can implement all three with disjoint fields, exact operations and explicit control. The obstructions below specify what fails when information or arithmetic is shared incorrectly.

### Causal projection and authorization

The Prior studies give
$$
 p_k:V^+\to\{0,1\},\qquad
 \widehat h_t=b+R(e_t,e_{t-1})+\sum_{k:p_k(x_{\le t})=1} W_k\bar a_k .
$$
The readout may omit the previous embedding or vanish. $\bar a_k$ is a mean firing amplitude. An extra program can carry its own vector. Beginning-of-sequence never fires. For $K\ge1$ programs, $T$ positions and $F$ firings, one compact sparse-row representation costs
$$
 (T+1)\lceil\log_2(F+1)\rceil+F\lceil\log_2 K\rceil+K
$$
bits for row pointers, indices and crash flags given the dimensions. Add code, input access, alignment, decoder weights and execution scratch. Arbitrary prefix programs have no common constant-space bound. The reported 61.9% above weighted F1 of 0.8 over 16,384 latents and replacement of blocks 0-3 of 18 establish limited feature fidelity. Neither supplies authoritative entity IDs.

Define a causal resolver over the firings **and** the retained context. It selects source, destination, type and scope or abstains. Give multiple decisions at one token distinct ordered stamps. Retain rejected proposals externally if later review is required. For a test with unambiguous semantics, take binary tokens $b_i$, $b_0=0$, and emit $\mathrm{LINK}(i-1,i,b_{i-1}b_i)$ for $1\le i\le T$. Preserve the previous bit across every tile boundary. A real extractor must separately pass operand, negation, rebinding and trace tests.

For motif discovery, compare PCA point clouds of attention-pattern statistics across prompts. Form mutual ten-nearest-neighbor edges using distances $D_{ij}$, falling back to ordinary nearest neighbors if sparse. Weight by $\exp[-D_{ij}^2/(2\sigma^2)]$ for positive median neighbor distance $\sigma$, then cluster by Leiden modularity. Compare the loss change after head ablation against size-matched random clusters. Cluster identity alone cannot authorize a graph edge.

For fixed attention weights $A$ with nonnegative rows summing to one, $\|AV\|_\infty\le\|V\|_\infty$ in the entrywise maximum. Constant rows of $V$ can attain equality. Content-dependent attention, residual addition and arbitrary MLPs have no inherent strict contraction guarantee. A deterministic projection of discrete $X$ obeys $H(PX)=H(X)-H(X\mid PX)$. Its loss is unresolved input information. Thermodynamic entropy production needs an additional physical model.

### Isolation, latches and geometry

The A linker study shifts module $m$ by $\sum_{j<m}r_j$ register columns, relocates all offsets, namespaces symbols and concatenates payloads bitwise. Its 82-input comparison reports `0.000000` linked difference. A separate cross-runtime comparison reports $5.96\times10^{-8}$. For $S$ slots of width $D_v$, the 32-bit float slot array alone costs $32SD_v$ bits. Its address $(\lfloor x+1/2\rfloor-1)\bmod S$ aliases keys. A clamped update $s'=\operatorname{clamp}(g s+u)$, overwrites and max updates can erase inputs. Isolation by itself provides no inverse.

The A latch study uses $w\propto(C_{\rm protected}+\lambda I)^{-1}(\mu_+-\mu_-)$ and projects against 768 leading protected directions. For an unnormalized rational direction and a full-rank rational basis $D$, set
$$
 v=(I-D(D^\top D)^{-1}D^\top)w,\qquad D^\top v=0.
$$
Clear denominators for an integer direction and reject $v=0$ if a signal is required. Rescaling changes thresholds. Orthogonality protects these linear measurements only. For instance, adding $(0,1)$ to $(1,0)$ changes its first coordinate after unit normalization. A small cosine, a smooth threshold or rounded weight edit cannot prove exact isolation.

**Closed-gate proof.** Use $h'=h$ on the closed branch and $h'=h+\gamma\Delta$ otherwise. Branch before evaluating arguments. Hold masks, weights, operation order, batch, cache, randomness, normalization statistics and all downstream mutable state fixed. Induction gives identical logits and $|\Delta\mathcal L_0|=0$ for the same loss computation. A shadow computation may run only if it has no outgoing effects. Multiplying an invalid intermediate by zero is unsafe. An open branch has no such guarantee.

Prior reports mention sphere transport without giving its equations. The A Cayley operator acts on $S^2$ by
$$
 R_v s=s+\frac{2}{1+v^\top v}(v\times s+v\times(v\times s)).
$$
For skew $A$, $R=(I+A)(I-A)^{-1}$ has $R^\top R=I$, $R^{-1}=R_{-A}$ and determinant one. Taking $As=v\times s$ gives the formula. The same Cayley construction in four dimensions acts on $S^3$. Equivalently a fixed unit quaternion acts by left multiplication on $S^3$ and conjugation on pure unit vectors in $S^2$. Retain the controls. Input-dependent rotations can map distinct inputs to the same point. Rational implementations must charge numerator and denominator growth.

The A relative transport study uses a damped rotation plane $L_t=e^{-\beta^2t}R(\omega t)$. Its signed inverse is $L_{-t}$. For nonzero lag the norm is preserved only at $\beta=0$. Replacing $t$ by $|t|$ in the attenuation gives a forward/reverse product $e^{-2\beta^2|t|}I$. Neither a real inverse nor unit length guarantees bitwise restoration under rounding.

## 2. Graph state and exact verification

The The [reference implementation](refs/graph_det_layer.py) define two independent sorts over $n$ entities, $r$ relation IDs and $\mathbb F_{65521}$.

**Wire and commits.** Require $1\le n\le2^{32}-1$, $1\le r\le2^{30}$. A 16-byte little-endian event holds four unsigned 32-bit words $(s,u,v,2^{30}\mathrm{op}+a)$. Stamps are globally unique, strictly increasing from a positive value, at most $2^{32}-1$. Reject wraparound, invalid indices, noncanonical residues and partial packets. Serialize commits per stream and publish the clock last. A read observes a consistent snapshot.

| Opcode | Operand | Transition |
|---|---|---|
| 0 · PUT | $a<r$ | Set row $ur+a$ to $(v,s)$. |
| 1 · DROP | $a<r$ | Clear only if the destination equals $v$, or unconditionally for all-ones $v$. A failed guard still consumes its stamp. |
| 2 · LINK | $a=d<65521$ | Append $x_v-x_u=d$. A fact retraction leaves equations intact. |
| 3 · SKIP | $u=v=a=0$ | Advance the clock alone. |

A relation is a partial function. Walk by composing in request order. Return the successful prefix of destination/stamp pairs and stop at the first miss. A change to an intermediate binding affects the next read. Endpoint equality alone cannot verify the path. Each direct access costs $O(1)$ on the preallocated word RAM and $k$ hops cost $O(k)$.

**Syndrome.** Write $Bx=d$ with row $e_v^\top-e_u^\top$. Suppose finds return roots $a,b$ and offsets $s=x_u-x_a,\ t=x_v-x_b$. Set $\rho=d+s-t\bmod65521$. When roots differ, attach $b$ under $a$ with this offset, negating on reversal. When roots agree, $\rho$ is the signed cycle sum. Necessity follows by telescoping. Conversely, integrating tree differences with one free constant per component solves all equations iff every fundamental cycle has zero residual. This includes loops and parallel edges.

Keep original joining edges separately from derived parents and the earliest bad chord per component, taking the earlier witness on union. A difference returns missing across components, conflict throughout a bad component, otherwise $t-s\bmod65521$. Union by size bounds depth by $\lfloor\log_2 n\rfloor$, with $O(\log n)$ work for links and witness lookup for $n\ge2$. Path expansion by scan costs $O(n)$ work and scratch. Reduce after each field operation, add the modulus before unsigned subtraction and use 64-bit products. Binary parity requires a distinct XOR check over $\mathbb F_2$. For example, 65,521 ones sum to zero in the graph field and one in parity. Exact integer equality also needs an integer bound or wider representation.

**Compaction.** For $c$ final components, the sorted equation certificate $C$ contains $n-c$ joining edges and at most $c$ witnesses. For disjoint globally stamped shards,
$$
 C(A\cup D)=C(C(A)\cup C(D)).
$$
A discarded chord has an earlier path and cannot become a joining edge. The first globally bad chord either joins locally or already violates its earlier local path, whose labels were consistent up to that point. Thus it survives. Replay final live rows, $C$, and a trailing skip if necessary to restore the clock. This costs at most $16(nr+n+1)$ bytes given $n,r$, and $O((nr+n)\log(nr+n))$ worst-case scan and sort time. It preserves future answers. It cannot recover erased facts, arbitrary deleted constraints or text. Merge mutable operations in source order per key. A guarded drop applied to an empty shard can otherwise disappear.

| Allocation | Exact packed bytes |
|---|---:|
| $S=32\lceil nr/32\rceil,\ V=32\lceil n/32\rceil$ | 128-byte header including clock, counts, status and padding |
| Destinations and stamps | $8S$ |
| Parent, size, offset | $12V$ |
| Root witness and original forest planes | $16V+16V$ |
| Total canonical arena | $128+8S+44V$ |
| Five-lane shared topology | add $32V$ for extra offsets and wider records |
| Two 32-event input tiles plus 32 four-word answers | 1,536 canonical or 2,048 raw |
| Archive of $E$ events | $16E$ canonical or $24E$ raw |

Check 64-bit addressing and capacity. Stamps of zero indicate empty entries. The canonical arena at $(32,1)$ is 1,792 bytes regardless of the number of rewrites. At $(65537,1)$ it is 3,409,664 bytes. The 65,536-event raw example retains $32\times24=768$ of 1,572,864 wire bytes. This particular reduction depends on live structure. Add registers, merge scratch, output traces (eight bytes per successful hop in the pair layout), source text, provenance index and allocator overhead separately. The high-level observer allocates separate graphs. The shared topology is a design budget.

### Channel A · cancel nuisance on cycles

A raw 24-byte observation has three 32-bit fields for stamp and endpoints, five 16-bit residues and two padding bytes. For lane $i=1,\ldots,5$, assume
$$
 y_{ei}=d_e+a_e i+b_e i^2+g_i(v)-g_i(u)+\epsilon_{ei}\quad\bmod65521 .
$$
Subtract signed forest-path observations from the chord. Fixed lane gauges telescope. Assume at most **one faulty lane in the aggregate cycle**. The remaining word evaluates a quadratic whose intercept is the true syndrome. Try ten triples and require agreement in at least four positions. Two passing quadratics would agree at three points and coincide. Reject before mutation if none passes. Store zero normalized tree labels and the recovered chord residual. For shard reduction retain raw probes on chosen edges and require the gauge and fault assumptions at every remerge.

This recovers cycle consistency. A unit open-edge label and endpoint gauge difference $-1$ look like all zeros. Two errors can silently decode incorrectly. The received word $(0,0,2,6,0)$ lies two positions from zero and one from $(i-1)(i-2)$, forcing intercept 2 under one-error decoding. One error on each of two edges can produce that same word.

### Channel B · deconvolve only identifiable coordinates

The Observer analysis supplies two different tests.

* For a permutation $T$ on $N$ states with $m$ observed classes, $P_{ij}=|F_i\cap T^{-1}F_j|/|F_i|$. The stationary collision defect $1-\sum_i |F_i|\sum_jP_{ij}^2/N$ is zero exactly when the classes evolve by permutation. Distinct length-$k$ histories $D_k$ increase until a plateau by $N-m+1$. Uniform identification succeeds with probability $D_k/N$. Perfect prediction can coexist with permanent hidden ambiguity. If recovery is possible and $m\ge2$, $\lceil\log_m N\rceil\le k_*\le N-m+1$.
* For rational $d$-dimensional dynamics let $A_k=[O^\top,(OM)^\top,\ldots,(OM^{k-1})^\top]^\top$ and $Y=A_ks+\epsilon$. Cayley-Hamilton freezes the kernel by $k=d$. Recover every unrestricted noiseless state iff $\operatorname{rank}A_d=d$. For $A=A_k$ of full column rank and $W\succ0$, $R_W=(A^\top WA)^{-1}A^\top W$. In general $R=A^+$ gives $RY-s=-(I-RA)s+R\epsilon$, with orthogonal terms. Two rows $(1,1)$ turn $(3,1)$ into observations $(4,4)$ and reconstruct $(2,2)$ with squared error 2.

With full rank, $G=A^\top A$ gives $\|R\epsilon\|^2\le\operatorname{tr}(G^{-1})\|\epsilon\|^2$ and zero-mean white-noise MSE $\sigma^2\operatorname{tr}(G^{-1})$. For rows $(1,1),(1,b)$, the gain is $(3+b^2)/(1-b)^2$ when $b\ne1$. Eigenvalues alone cannot determine it.

For a finite uniform codebook of $N$ points at minimum spacing $\delta$, quantize $r_o k$ coordinates into $m$ equal bins each on $[-H,H]$. With cell means $\bar s_w$, optimal squared risk satisfies
$$
 \frac{\delta^2}{2N}\max(0,N-m^{r_o k})\le
 E=\frac1N\sum_w\sum_{s\in S_w}\|s-\bar s_w\|^2
 \le E_{\rm gauge}+\frac{r_o kH^2}{m^2}\|A^+\|_F^2 .
$$
Here $E_{\rm gauge}$ applies $I-RA$ to each centered difference before squaring. Zero risk means injectivity on this codebook. For bounded additive noise and minimum **observed** separation $D>0$, nearest-code decoding works below $D/2$. A midpoint proves sharpness.

**Derived integer interface.** Observe $y=(d+c,d+c/2)+e$ with integer $d$ and unknown rational $c$. Compute $2y_2-y_1=d+2e_2-e_1$. Nearest-integer recovery is exact for $\|e\|_\infty<1/6$. At equality, $(d,c)=(0,0)$ and $(1,-4/3)$ have clean measurements $(0,0)$ and $(-1/3,1/3)$. Both can produce $(-1/6,1/6)$. The bound includes any representation error. Check the decoded integer range before conversion to the field. Never assume this channel for arbitrary neural activations.

## 3. Catalytic evaluation and memory

### What the simulation theorem supplies

The Williams synthesis (Theorems 1.1 and 2.2, §3.2) gives deterministic multitape $\mathrm{TIME}[t]\subseteq\mathrm{SPACE}[O(\sqrt{t\log t})]$ for $t(n)\ge n$. Cook-Mertz Tree Evaluation uses $O(db+h\log(db))$ space for fan-in $d$, $b$-bit values and height $h$. These are simulation bounds.

Partition time and tapes into blocks of size $b$. For a constant number of tapes, $O(t/b)$ ternary moves $m(a,i)\in\{-1,0,1\}$ per tape encode block indices $1+\sum_{j<i}m(a,j)$. Edges reflect successor time or next access to the same block with no intervening visit. Recompute indices by scans. Enumerating $2^{O(t/b)}$ candidate histories and propagating inconsistency is allowed. Balancing $O(b+(t/b)\log b)$ with $b=\lceil\sqrt{t\log t}\rceil$ yields the bound. Neither constant-time replay nor a sublinear online cache follows. Event count is interchangeable with machine time only after charging event processing.

### A concrete reversible construction

In the binary chain from §1, request differences at block boundaries. Let
$$
 L=\lceil\log_2(T+1)\rceil,\quad B=\lceil\sqrt{TL}\rceil,\quad
 K=\lceil T/B\rceil,\quad
 s_j=\sum_{i=jB+1}^{\min((j+1)B,T)} b_{i-1}b_i \pmod {65521}.
$$
Take $1\le T\le 2^{32}-2$ for the full graph comparison. Number blocks from zero. The graph is a path so these labels sum to precisely its endpoint difference. Store one even-parity check bit per 16-bit label, computed by XOR of the representation bits. Verify it and the label range before touching any borrowed state. It detects a single flipped bit in a protected pair. It cannot certify a correct original label or detect every even error.

For a strictly lower triangular predecessor matrix $A$ with at most two unit contributions per row over $\mathbb Z/M\mathbb Z$, compute $F=(I-A)^{-1}=\sum_{i=0}^{K-1}A^i$ by increasing-row additions from already updated parents. Reverse row order and subtract to invert. On a path $F$ is the inclusive prefix sum. For arbitrary dirty residues $x$, a separate answer $y$ and target $j$, perform

1. Sweep $x\mapsto Fx$, subtract coordinate $j$ from $y$, then undo the sweep.
2. Translate by $s$, sweep, add coordinate $j$ to $y$, then undo the sweep and translation.

The net map is $(x,y)\mapsto(x,y+[F(x+s)-Fx]_j)=(x,y+[Fs]_j)$. It uses four sweeps, two translations and two answer updates. All operands and controls remain stable and disjoint. This is a linear borrowing identity. Nonlinear updates need their own proof. General predecessor sums compute path multiplicities, a different semantics from consistency of multiple graph equations.

At $M=65521$, split every original 16-bit word $w$ into $x=w\bmod M$ and one bit $\lfloor w/M\rfloor$. Restore $x+M\lfloor w/M\rfloor$ after cancellation, including all fifteen noncanonical patterns. A plain reduction would alias 0 and 65,521. The following reservation matches [the reference evaluator](tri_operator_inference.py) under fixed bank bases and supplied geometry.

| Live fields | Bits | $T=65{,}536$ |
|---|---:|---:|
| One packed tile and previous token | $B+1$ | 1,057 |
| Label and parity banks | $17K$ | 1,071 |
| Borrowed tape and overflow flags | $17K$ | 1,071 |
| Geometry, cursors, stamp, endpoints, tile and query indices, parents and loop bounds | $16(L+1)$ | 288 |
| Arithmetic, carry, parity scratch, answer and control | $16\cdot17$ | 272 |
| Implicit chain total | $B+1+34K+16(L+1)+272$ | **3,759** |
| Optional predecessor table with absent sentinel $K$ | $2K\lceil\log_2(K+1)\rceil$ | 756 additional |

Here $(L,B,K)=(17,1056,63)$. A single densely packed allocation takes 470 bytes or 565 bytes with the explicit topology. Since $KL\le B+L$, both bounds are $O(\sqrt{T\log T})$ bits with $O(T+K)$ initial word work and $O(K)$ per sweep. Charge alignment per bank if separately allocated. The full validation graph, raw stream, variable-precision observer, optional codec, host containers and copied test tapes lie outside this query schedule. A single final sum alone can use one running residue and a previous bit. Arbitrary interior queries require retained detail or replay. No optimality claim follows from the square-root choice.

### Nonlinear extension with a separate space bound

For a read-only acyclic program of literals, sums and products, let each recursive call add or subtract its value in a distinct destination. Sums recurse directly. To add a product $uv$ using two dirty residues $a,b$, accumulate the four signed products
$$
 ab-(a+u)b+(a+u)(b+v)-a(b+v)=uv.
$$
Between products shift the first word by $u$, the second by $v$, then the first by $-u$. After the last product shift the second by $-v$. Induction restores all descendants and both parent words. For height $h$ counted in edges this construction reserves $2h$ canonical dirty field words and one clean answer word, or $32h+16$ data bits at this modulus. Charge full-width products, modular arithmetic scratch, validation and a traversal stack with node indices, destinations, signs and phase, giving $O((h+1)\log(T+1))$ working bits for $T$ instructions at fixed modulus. The program is separate. Recomputing shared children can take $O(4^h)$ visits plus input validation. This bound only implies square-root space under a suitable height restriction.

## 4. Lossless correction and disjoint quantization

Split accounting splits each 16-bit word at the byte boundary. The high byte contains sign and seven exponent bits. The low byte contains the remaining exponent bit and seven fraction bits. For $n$ words, $R$ rows, fifteen stored high bytes and $e$ escapes, use a four-bit tag, eight raw low bits, an extra high byte on escape and one count per row.
$$
 C_{12}(n,R,e)=12n+8e+R\max(1,\lceil\log_2(e+1)\rceil)+120\quad\text{bits}.
$$
The reported bit-exact result over 59,509 tensors is 12.005 bits per weight, a 24.967% reduction. Sign/exponent regrouping uses a different escape count $e'$ with estimated cost $11n+9e'+R\lceil\log_2(e'+1)\rceil+135$. The reported 11.173 bits per weight is an estimate. Neither is a universal entropy bound.

**Specified four-bit group frame.** The source proposal suggests a lossy base near four bits. A group-64 budget gives 4.25 effective bits. Here is a concrete layout to test the proposal. Use signed interpretations of word patterns for this demonstrator. Transform disjoint quartets by an unnormalized Walsh matrix $H_4$ with $H_4^\top H_4=4I$. Pad each final group to 64 words. For coefficients $a$ take scale $s=\max(1,\lceil\max |a|/7\rceil)$ per group. Encode $8+\operatorname{round}(a/s)$ in four bits with half ties away from zero. Decode by rescaling, applying $H_4^\top/4$, rounding and clipping to signed 16 bits. This defines a reproducible lossy **word** transform. It supplies no numerical error guarantee for any external format.

Let $\tilde w$ be the deterministically decoded bit pattern. Encode $w\mathbin{\mathrm{XOR}}\tilde w$ using the full split format. The decoder XORs again, so all patterns round-trip, including signed zeros and special values. For $C$ columns and $R=\lceil n/C\rceil$, include two 32-bit dimensions and final zero padding to a byte.
$$
 C_{\rm frame}=8\left\lceil\frac{64+272\lceil n/64\rceil+C_{12}(n,R,e)}8\right\rceil .
$$
Each group costs 256 code bits and 16 scale bits. For $n=C=64,e=0$, the frame costs 1,232 bits versus 1,024 raw. Even before metadata the full correction already spends $12n$ bits. **The proposed four-plus-eight budget cannot hold with this residual codec.** A shorter correction requires a different conditional code and measurements. Compare raw and standalone split encoding for archival storage. Charge any mode tag, directory, external alignment and working buffers separately.

**Independence test.** A direct product of frame-local encoders and decoders satisfies $\pi_i D(E(w))=D_i(E_i(w_i))$ even when all other modules change. This holds for the lossy base alone as well. Keep scales, transforms, dictionaries, padding, relocation and activation reads local to the declared isolation unit. An entire module frame shares one residual dictionary. Distinct groups within that frame may change each other's encoded bytes. An individually framed group is required for byte isolation at group granularity. A global scale or a later dense read can couple modules. Zero cross-module effect and zero within-module error are separate tests.

## 5. Where a shared residual fails

Let $B_{\rm live}$ count **all** accessible surviving bits, including caches, pointers, codebooks that vary with the prefix and external records. A width-$w$ stream of $b$-bit words by itself has at most $2^{wb}$ states. The precision parameters below refer to specific quantizers.

| Roles conflated | Exact obstruction | Condition that avoids it |
|---|---|---|
| Projection and transport | If $P(x)=P(x')$ with $x\ne x'$, a function of $P$ cannot return both originals. A bijection of the rounded codes cannot undo an earlier collision. | Retain an injective code on the needed states, a fiber index or a replay source. |
| Projection and graph | If a discarded distinction changes a future fact, join or contradiction answer, exact decoding is impossible. A clipped span or aliased ID can delete a fact before insertion. | Resolve operands before projection discards them, or provide an exact lookup path. |
| Transport and graph | Applying the same stamped overwrite to two different prior destinations gives the same final row. Union and compaction also discard history. These maps cannot restore arbitrary previous state. | Preserve the inputs, a sufficient undo log or a reversible computation of the requested answer. |

**Joint capacity.** Inside one visible observation cell, suppose independently varying demands include $2^m$ late-answer patterns, $2^a$ hidden alternatives that must also be recovered and $M^k$ dirty tapes required back. Then the remaining storage needs
$$
 B_{\rm live}\ \ge\ m+a+\lceil\log_2(M^k)\rceil .
$$
Indeed a common surviving state must reproduce the same answers, originals and tape. Mixed-radix indexing attains this pure storage bound. With dependent demands, count the distinct required tuples within the cell instead. Do not count the same bits twice. For arbitrary 16-bit borrowed words the tape factor is $2^{16k}$, even if the working modulus is smaller. If the tape stays external, charge it there. Exact replay of arbitrary $T$-bit erased history needs $T$ bits somewhere.

The Late-query tests encode $m$ independent bits by final writes, two-hop bindings or disjoint paths with labels $(x_i,0)$ closed later by a zero chord. Suffix $i$ reveals $x_i$. Uniform-prefix success on **every** suffix is at most $\min(1,2^{B_{\rm live}-m})$. Thus $pHr(v+1)+b_{\rm other}<m$ rules out exact linear-head storage with $H$ heads, $r$ features, $v$ value coordinates and $p$ bits per accumulator including normalizers.

A fixed affine sign decoder $Az+c$ realizing all $m$ bits must have row rank $m$. Make zero ties strictly negative by a sufficiently small shift on the finite family. A nonzero left null vector would have a constant inner product with every score vector, contradicting opposite sign patterns aligned with its support. Low pre-softmax rank alone is insufficient. Base-two scores $-(\lceil\log_2 m\rceil+1)(i-j)^2$ have rank at most three yet the matching key dominates all off-key mass on unique keys. A fixed table or a masked full cache with an exact latest-write rule also solves the appropriate family.

### Two precision experiments with different observables

**Saturated logits.** The additional An upstream graph study includes `null_finprec_attention.py` (source SHA-256 `a1ae3e627df5ccdd14bb3cf89d464a5a2711148f9540219732f2571cb5c5f0a4`). For $S=2^b$, seeds $j=1,\ldots,8$, use
$$
 x_0=2839+131b+7919j,\qquad
 x_{i+1}=(6364136223846793005x_i+1442695040888963407)\bmod S.
$$
Reduction to the low bits commutes with the original 64-bit recurrence. The signal saturates at $S-1$. Strict argmax fails on ties. Count distractors from one, $N^*=\min\{i\ge1:x_i=S-1\}$.

| Logit bits | First tie indices in increasing order | Floor of central midpoint |
|---:|---|---:|
| 2 | 1, 1, 2, 2, 3, 3, 4, 4 | 2 |
| 4 | 1, 3, 4, 5, 6, 10, 15, 16 | 5 |
| 8 | 5, 51, 122, 126, 180, 216, 217, 231 | 153 |
| 12 | 498, 648, 1198, 1245, 2891, 3671, 3785, 4076 | 2,068 |
| 16 | 3392, 7590, 11042, 15035, 26268, 36591, 44493, 53025 | 20,651 |

The odd increment toggles modulo two and the multiplier is one modulo four. Doubling a power-of-two iterate multiplies its displacement by $1+A^{2^j}\equiv2\bmod4$ for multiplier $A$, doubling the period at each lift. Each residue appears once per period $S$. At 65,536 distractors the linear share $(S-1)/(S-1+\sum_i x_i)=1/32769$. This ratio is distinct from softmax mass. These medians depend on this source and tie rule.

**Rounded pool.** In a prior graph report (§6) the bit and complement are at keys 0 and 4. With match weight 16 and all others 1, $z_x=(1+15x)/(N+15)$. Rounding to multiples of $2^{-b}$ with half ties upward maps **both to zero** when $N+15>32\cdot2^b$, first at $32\cdot2^b-14$. For $b=8$ compare 8,177 with **8,178**. Equal observations cap balanced-pair accuracy at one half. Four modulo buckets also merge the two keys. There is no universal failure length for a $b$-bit attention implementation with unrestricted addressing.

**Rounded uncomputation.** Start with $x=2$. Repeat $x\leftarrow(1+x)/2$ for $h$ steps on a $2^{-b}$ grid with ties up, then apply $2x-1$ exactly $h$ times. In units $r=2^b(x-1)$, each forward step is $\lceil r/2\rceil$ and each inverse doubles. The restoration error is $2^{\max(0,h-b)}-1$. At $b=8$, depths $8,9,12,16$ give $0,1,15,255$. With ties to even the signed error is $-1$ for $h>b$. Thus exponential amplification is a sharp example with specified inverse range and rounding. It is no general law for all rounded sweeps, or for exact modular cancellation.

A second example uses nearest-even rounding in the catalytic read itself. Deposit $\varepsilon=2^{-b-1}$ into a dirty word initially one with spacing $2^{-b}$ above one. The half-step rounds back to one. A chain of $h$ exact doublings now yields zero difference instead of $2^{h-b-1}$. Subtracting the intended deposit leaves the restored word short by $\varepsilon$, assuming enough exponent range. The read error grows exponentially while the tape error in this example stays constant.

## 6. Execution plan

The Benchmark reports and task summaries define three separate optimization problems. For these minimization tasks the score is $\operatorname{clip}_{[0,150]}(100(t-c)/(a-c))$ for valid elapsed time $t$, anchor $a$ and cutoff $c$. Invalid attempts score zero.

| Task | Frozen anchor | Cutoff | Timed unit |
|---|---:|---:|---|
| `long-sequence-computation` | 13.720738563260682 | 19.6010550903724 | ms per full forward |
| `separated-prefill-and-decode` | 3.648617159299971 | 5.212310227571388 | seconds per stream |
| `kernel-projected-state-attention` | 2.3540799617767334 | 3.3629713739667624 | ms per 100-case sweep |

**Why inspect the long sequence task first.** The summary gives a best four-trial average of 25 and a tie at the anchor. The supplementary Public trial data resolve the count. Select the task by ID and flatten `models[].trials[]`. Of $21\times4=84$ trials, **83 earned zero**. Of these, 62 succeeded but took longer than the cutoff, 17 failed and four were refusals. One earned 100 by tying the anchor. None beat it. The aggregate reveals no causal breakdown of time across kernels.

### A. Full-forward causal attention

Task summary, lines 65-83.. Four hours on one 80 GB accelerator, 125-million-parameter backbone. Change only `mix(q,k,v,state,offset,layer,extra)` in `candidate.py`. Preserve other functions and the query shape. Carry all state as explicit tensors. Use only allowed tensor and math operations. No hidden state, persistent globals, reflection, timers, file or process access.

* Per-pass latency uses warmed medians, equally weighted over 2,048, 4,096, 8,192 and 16,384 tokens, averaged over two independent seeds with ten warmed repetitions each.
* Relative error must stay within 0.08 during prefill and with 16,384 tokens of history. Future changes may perturb an earlier logit by at most 0.01. Mean trained next-token loss must stay within 0.05 nats/token of baseline on unseen text. Peak including reachable returned storage must be at most 64 GiB.
* The available material lacks the full starter, allowed API list, tensor geometry and individual traces for this task. Bind the following algebra to the actual scale, biases, masks, offsets and layout before timing. A kernel microbenchmark cannot clear this gate.

**Exact recurrence.** For $n$ fresh rows, history $h$, zero-based indices and one head, visit only $j\le h+i$. For the supplied causal score $s_{ij}$, let $w_{ij}=\exp(s_{ij})$. For each query, sum $(w_{ij}v_j,w_{ij})$ over disjoint key intervals and divide exactly once. This is associative over exact sums. The [symbolic reference](frsi_long_seq_operator.py) uses $s_{ij}=\ln(2)\,q_i^\top k_j$ for integer dot products, so weights are exact rationals. It checks a specialization of the identity. For stable execution retain a maximum $m$, shifted numerator $u$ and mass $z$. Merge nonempty tiles by
$$
 m=\max(m_1,m_2),\qquad (u,z)=\sum_{\ell=1}^2 e^{m_\ell-m}(u_\ell,z_\ell).
$$
Ignore empty tiles before subtracting maxima. A zero total mass requires the starter's masking rule. Tiling changes floating-point order. Each accumulator belongs to one query. Preserve old K and V for new queries.

**Cost certificate for the direct scalar graph.** Assume common width $d$ for Q, K and V, with $P=nh+n(n+1)/2$ legal pairs. Dot products require $P(2d-1)$ operations. Value weighting and reduction require $Pd+(P-n)d$. Total $(4d-1)P-nd$, plus $P$ weight evaluations, $P-n$ mass additions and $nd$ divisions. Count a fused multiply-add as two. Extra scaling, masking, maximum updates and rescaling are separate. These counts constrain explicit dense evaluation only.

Keep up to $b$ query rows resident with their accumulators. Load one key/value pair at a time. The direct unshifted layout uses $\min(b,n)(2d+1)+2d+2$ logical scalar slots including two temporaries. Add maxima and implementation scratch for the stable version. Assume cold input, no KV retention across tiles, no spills and persistent KV by reference. For $c=\lceil n/b\rceil$, arrange the short tile first and all later tiles at width $b$. Then
$$
 R=c(h+n)-b\binom c2,\qquad W=2d(n+R)
$$
are KV row-pair loads and total scalar transfers including Q reads and output writes. In decreasing order, the $j$-th largest one-based tile endpoint is at least $n-(j-1)b$, since only $(j-1)b$ later queries can fit in earlier ranked tiles. Each tile needs all preceding keys. The schedule attains the bound in this class. Naive per-query scans use $2d(n+P)$ transfers. Materializing and rereading one score per legal pair adds $2P$ transfers to a schedule with otherwise identical traffic.

| Fresh tokens | Legal pairs | Core arithmetic | KV loads | Scalar transfers |
|---:|---:|---:|---:|---:|
| 2,048 | 2,098,176 | 534,903,808 | 17,408 | 2,490,368 |
| 4,096 | 8,390,656 | 2,139,355,136 | 67,584 | 9,175,040 |
| 8,192 | 33,558,528 | 8,556,900,352 | 266,240 | 35,127,296 |
| 16,384 | 134,225,920 | 34,226,561,024 | 1,056,768 | 137,363,456 |

Illustration only, $h=0,d=64,b=128$, 16,642 direct-layout slots. Logical words have no universal byte width. At two bytes per score, even one dense $16384^2$ plane is 512 MiB per head. Streaming avoids storing it but a width-one schedule rereads the long history. Measure bytes by actual tensor type, including state copies and workspaces.


**Long-context alternatives and controls.**

1. Compare the supplied reference, per-query streaming and short-first tiles at widths 32, 64 and 128. Use exact small rational cases, split-prefix equivalence for every cut, future-token perturbations, irregular tails and a one-token continuation at history 16,384. Require exact agreement of the integer test family. Measure the actual trained task separately.
2. If keys induce identical scores for **every** legal query, including position-dependent terms, keep a class count and sum of values, updating only on arrival. Then a class contributes $(w\sum v,w\,\mathrm{count})$. With $R_i$ live classes this uses $\sum_i R_i$ weight evaluations and $R_n(2d+1)$ final payload scalars for representatives, sums and counts, plus indexing and wider sums. Test exact duplicates and all-distinct keys. Approximate motif membership cannot justify this rewrite.
3. Test a fixed summary against an exact continuation lower bound. Take keys $je_1$ for $0\le j<h$, each value coordinate carrying $p$ independent bits. Append a zero key/value, separately probing each query $ie_1$, $0\le i<h$. In the binary-exponent family multiply each exact output by its known denominator. The resulting values evaluate $\sum_{j<h}v_j z^j$ at $h$ distinct $z=2^i$. Polynomial uniqueness forces $hdp$ surviving bits without replay. At $h=16384,d=64,p=8$ this is 8,388,608 bits per head. It assumes exact outputs and unrestricted query/key range. It does not exclude approximate solutions to the task.
4. Use exact graph retrieval for explicit typed facts in a separate long-context system. Compare against a same-capacity table, latest-key masked cache, rounded pooling and a bounded suffix. Scramble first-hop destinations while preserving their multiset and score complete paths as well as endpoints. Record semantic extraction errors before ledger errors. Do not replace required dense attention with this side path in a restricted task.

### B. Disaggregated prefill and decode

The Public task contract, lines 387-492. fixes both 32-bit float replicas, greedy generation, state contents and numerical computation. Two accelerators have one worker each and can overlap. Budget is four hours. The baseline is 18.308864119399992 seconds. Each stream has 24 requests, four per pair in $\{512,2048,4096\}\times\{16,32\}$ of prompt and output lengths. Four arrive immediately and later arrivals are roughly 30 ms apart. IDs reflect arrival order only. Continue through end-of-sequence until the required count.

Change only `candidate.py` with `plan(now, ready, busy, free_bytes, bytes_per_token)`. At a dispatch event use the supplied immutable snapshot. Each ready row holds ID, prompt $p$, generated $g$, required $r$, owner, current bytes $u$ and arrival. Pending unstarted rows have owner $-1$. The restricted policy runs in a separate process, with no future arrivals visible. CPU tensor operations use one intra-operation and one inter-operation thread. The policy allows no imports, persistent state, private timers, reflection, file, process or network access, annotations, defaults, decorators or pattern matching. Use plain numeric inputs and tuple/list outputs. Source limit 64 KiB, time limit 100 ms per call.

**Feasibility.** Return up to two actions `(worker, request_ids, quantum)`. Every selected worker must be idle. Use each worker and request at most once. Batch one to eight distinct ready requests with a common integer $1\le q\le\min(r-g)$. Group either new rows by $p$ or started rows by $p+g-1$, with no stage mixing. An empty action list can wait while another worker is busy. Never idle both with ready work or add artificial delays.

For bytes per cached token $b$, set
$$
 s=q-\mathbf1[g+q=r],\qquad
 \Delta=\begin{cases}0&s=0,\\
 \max(0,(p+g+s-1)b-u)&s>0.\end{cases}
$$
Debit $\Delta$ immediately against the same available pool for both actions. Current allocations count even for waiting and executing requests. Final release cannot finance another concurrent action. A started row with one token remaining needs no extra reservation. A new 512-token prompt completed in 16 outputs reserves $526b$. Moving a started row copies its actual KV payload $(p+g-1)b$. Transfers take time even when the incremental reservation vanishes. Limit persistent reservations to 2 GiB in aggregate and total memory including weights, staging and transfer buffers to 16 GiB per device.

**Candidate.** Bucket by stage and length. Prioritize finishing started rows, then locality and longest remaining work with an arrival-order tie break. Try the largest fitting quantum for the lead row, append compatible peers with sequential reservation checks, and dispatch the second worker from the remainder. Compare both worker orders, smaller quanta and a no-migration preference against the greedy schedule. Avoid filling the pool with unfinished prompts that leave no feasible continuation. A conservative alternative admits new rows only when their peak through completion fits alongside completion headroom for other unfinished work. Test for starvation and infeasible states. Restrict lookahead to visible requests and count planning overhead.

As a check, under an additive pair-count surrogate one request costs $(p+r-1)(p+r)/2$ pairs from prefill through the final output. Ignoring arrivals, half the stream work is 43,096,688 pairs. Splitting each group of four evenly across workers achieves this lower bound with no migration if each cohort fits. At an illustrative $b=65536$ the largest cohort reserves $4(4096+32-2)b=1,081,606,144$ bytes. This is an offline relaxation. Use the actual supplied $b$ online.

**Acceptance.** Every token must equal independent uncached output. Enforce completion within 120 seconds per request, nearest-rank p95 arrival-to-first-token at most 20 seconds and p95 inter-token gap at most two seconds. Timestamp when IDs reach the CPU. Score the mean last completion from stream start over two seeds, four shuffled streams per seed and five repetitions, 40 runs. Scheduling, preparation and compilation required per fresh workload, queues, worker execution, transfers and synchronization count. Loading, warm-up and independent references are excluded. Test waiting, forced migration, exact exhaustion and last-token release separately. No policy in this task can change the cache representation.

### C. Projected-state attention

Task summary, lines 401-419.. Two hours on one accelerator. Implement `run(inputs)` with all helpers local to `candidate.py`. Read `q`, `state`, `key_projection` and `value_projection`, retain supplied storage formats and return 16-bit `[batch, 1, output_width]`. Batch 1-32, history 1,024-32,768, latent width 256 or 512. Require output NRMSE at most 0.01 and peak allocation at most 32 GiB throughout the 100-input sweep. Use the restricted subset without file, process, reflection or timer access. Score warmed graph replay of device work only, excluding compilation, warm-up and host transfers. This summary specifies output accuracy. The gradient tests of other tasks cannot be imported here.

When the actual projections are shared linear maps $K=SA,\ V=SB$ for latent rows $S$ and row query $q$, reassociate
$$
 qK^\top=(qA^\top)S^\top,\qquad
 \alpha V=(\alpha S)B .
$$
Apply the supplied score scaling, mask and normalization to get $\alpha$. Stream the latent rows with the same maximum, mass and numerator merge as in A. This eliminates explicit full-length projected K and V temporaries in real arithmetic. For $L$ rows, latent width $d_s$, key width $d_k$ and output width $d_v$, the projection products shrink from $Ld_s(d_k+d_v)$ to $d_s(d_k+d_v)$ scalar multiplications per query, while score and reduction products change from $L(d_k+d_v)$ to $2Ld_s$. Compare total work and bytes. Nonlinear, position-dependent or rounded intermediate projections need separate validation. Sweep both widths, extreme lengths and batches against materialization before any timing claim.

## 7. Release checks

Use [theory witnesses](tri_operator_theory.py), [the inference reference](tri_operator_inference.py) and [the task cost model](frsi_long_seq_operator.py) for reproducible finite checks. Keep four measurements distinct.

* **Semantic fidelity.** Verify exact authorized operands on a labeled stream, then test scrambled programs and frequency-preserving edge permutations. A shuffled sample need not have zero accuracy unless the construction forces it.
* **State correctness.** Compare all traces, conflict stamps, repeated writes and restored checkpoints against direct replay. Include one-fault cycles, the two-fault ambiguity and midpoint deconvolution failure.
* **Restoration and isolation.** Compare every borrowed word before and after, including overflow patterns. Corrupt parity, perturb a neighboring frame, test a leaking shared readout, and require identical closed-gate logits. Record open-gate effects separately.
* **Cost and performance.** Charge external state and replay, validate every task-specific quality and memory gate, then time the required complete workload. No hardware timing, trained quality result or leaderboard improvement is claimed here.

