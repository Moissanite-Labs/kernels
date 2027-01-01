# Conservation, rollback and checked proposals for weak combinatory graphs

## Results and scope

| Question | Exact answer |
|---|---|
| Which structural operations are available? | The eight extensions of `BI` by subsets of `K,W,C` have different trace laws. Each omitted operation is also impossible as a closed weak macro. |
| What terminates? | Every reduction without `W` terminates. Linear steps remove exactly two tree nodes. With `W` there are both exponential normal outputs and cycles. |
| What is reversible? | A scheduled linear contraction is injective given its position and rule. The packed graph recovers even a dynamically chosen site, reusing one cell for 160 retained bits. Visible terms alone can merge. |
| What is the least additional storage? | A fixed-width label for an observation with \(m\) possible originals needs exactly \(\lceil\log_2 m\rceil\) bits. The distribution determines conditional entropy separately. |
| What can a gate guarantee? | Every committed transition satisfies a trusted local specification under arbitrary proposals. This gives an invariant guarantee, with no guarantee of progress or semantic truth. |

**NO_FORCED_LINK.** The results concern finite terms, mathematical machine states and a specified finite proposal distribution. There is no inference to a real model's behavior, a chip's energy, physical dissipation or speed.

## 1. The conservation cube

### Terms and observables

A term is a finite ordered full binary tree. Its leaves are data symbols (free variables) or enabled primitive tokens. Application associates left. At any binary path, including a proper prefix of an oversaturated application, replace exactly one instance of the following left side.

There is no extensionality, implicit sharing, η-rule, or reduction under a binder. A trace records its initial term and the ordered choices of sites. Arguments are arbitrary terms.

| Rule | Contractum | Output argument ports, numbered from 1 | \((E,D,P)\) |
|---|---|---|---|
| `I x` | `x` | 1 | 000 |
| `B f g x` | `f (g x)` | 1 2 3 | 000 |
| `C f g x` | `f x g` | 1 3 2 | 001 |
| `W f x` | `f x x` | 1 2 2 | 010 |
| `K f x` | `f` | 1 | 100 |

For \(n\) current argument **occurrences**, write \(s\) for the output list of ports, treating each argument as one opaque block. Delete repeats after their first appearance to form \(d\). Define

\[
 E=n-|d|,\qquad D=|s|-|d|,\qquad
 P=\#\{(i,j):i<j,\ d_i>d_j\}.
\]

These exact integers count discarded ports, extra copies and exchanges among first surviving blocks. They are measured before identifying equal values. Counting all strict inversions of \(s\) gives the same answers on the five rules.

Sum the three coordinates over the trace. For a prohibited operation its sum is conserved at zero, even when other operations are unrestricted. Equivalently one can carry an integer budget, subtract each event and conserve remaining budget plus cumulative expenditure.

Write \(M(t)\) for the vector of counts of **all** leaves by symbol, \(V(t)\) for its data restriction, \(L(t)\) for total leaves, \(A(t)\) for applications and \(N(t)\) for nodes. An induction joining two trees gives \(A=L-1\) and \(N=2L-1\).

At step \(i\) let \(h_i\) be the fired token, \(U_i=M(x)\) for the copied argument of `W` and zero otherwise, \(R_i=M(x)\) for the discarded argument of `K` and zero otherwise. Then

\[
 M(t_j)+\sum_{i<j}(e_{h_i}+R_i)
       =M(t_0)+\sum_{i<j}U_i. \tag{1}
\]

**Proof.** Reading the ports gives each input argument exactly its multiplicity in \(s\), removes the head and leaves the enclosing context untouched. Add the one-step identities. This proves (1) also for blocks containing other redexes. A stronger word identity splices the concatenated argument words in port order into the unchanged prefix and suffix.

Thus `BI` preserves the data word, `BCI` preserves the data multiset, absence of `K` makes every data count nondecreasing, and absence of `W` makes it nonincreasing. Origin labels on initial data occurrences give the same inequalities per origin.

Every current data occurrence has exactly one origin. Without `K` this map onto original occurrences is surjective, without `W` it is injective, and in the linear case it is bijective. Fresh `x` in `K f x` or `W f x` witnesses the converse of each respective inequality.

In particular \(L(t_j)+j+\sum |R_i|=L(t_0)+\sum |U_i|\) with vector sizes taken in the counting norm. For linear traces \(L+j\) and \(N+2j\) are constant. Leaf parity **flips** each step, while odd node parity alone holds for every tree. In the additive class \(kA+\sum_a w_a M_a\), all unconditional equalities can be read off exactly, over the integers or modulo any positive modulus.

Put \(v_a=w_a+k\), which absorbs \(A=L-1\) up to a constant. Linear rules require and suffice for zero \(v\) on their heads. If `W` or `K` is enabled, use the singleton argument `I` with \(v_I=0\) to force the corresponding head weight zero.

Then use every possible singleton as its last argument to force **all** \(v_a=0\). Thus arbitrary data weights survive in the linear case, and only constants survive with either nonlinear primitive. This classification concerns unaugmented additive equalities. The event laws and the augmented balance (1) are stronger.

### Theorem 1a. Completeness, strict separation and simultaneous minima

The bit order is `K W C`. The basis contains `B,I` and exactly the primitives indicated by 1. The trace vectors attainable, allowing all input terms in that basis, are precisely the nonnegative integer vectors supported on those bits. The table gives a shortest **nonempty** trace realizing the support, with the fewest possible initial leaves as well. The middle column specifies every fired rule in order.

| Bits | Basis | Input | Steps | Result | Initial leaves | Exact laws on all traces |
|---|---|---|---|---|---:|---|
| 000 | BI | `I x` | I | `x` | 2 | \(E=D=P=0\) |
| 001 | BIC | `C f x y` | C | `f y x` | 4 | \(E=D=0\) |
| 010 | BIW | `W f x` | W | `f x x` | 3 | \(E=P=0\) |
| 011 | BIWC | `W C x y` | W,C | `x y x` | 4 | \(E=0\) |
| 100 | BIK | `K x y` | K | `x` | 3 | \(D=P=0\) |
| 101 | BIKC | `C K x y` | C,K | `y` | 4 | \(D=0\) |
| 110 | BIKW | `W K x` | W,K | `x` | 3 | \(P=0\) |
| 111 | BIKWC | `W (C K) x` | W,C,K | `x` | 4 | no forced zero |

**Proof.** The rule table gives necessity. For sufficiency put any requested numbers of isolated redexes `K a b`, `W a b` and `C a b c` as successive arguments of a fresh inert variable. Contract each once in its context. This generates every allowed vector and separates each pair of corners by a coordinate where they differ. For the zero vector use `I x`.

Each firing increments at most one coordinate by one. The displayed traces attain this step lower bound subject to nonemptiness. In row 011 the first redex is the prefix `W C x`. In row 111 the intermediates are `C K x x` and `K x x`. The two copies are distinct current ports. An alternative with visibly unequal exchanged arguments is `C W x K → W K x → K x x → x`.

No contraction fits on fewer than two leaves. With at most two leaves only `I` can contract and shrinks. With at most three, `C` cannot fire, `W` can only duplicate a single leaf, and other enabled contractions shrink. This size class is closed, so even a delayed `C` needs at least four initial leaves. These bounds prove all leaf minima. Allowing an empty trace lowers the 000 minimum to one leaf.

**Why exchanges need provenance.** Without `C`, `W f (x y) → f (x y) (x y)` already creates a flattened inversion. Even endpoint multiplicities plus order can mislead. Put `t = K (K I x) y`. Without `C` one has

`W f t → f t t → f (K I y) t → f (K I y) (K I x)`.

The first copy contracted its inner `K`, the second its outer `K`. The data word changes from `fxy` to `fyx`. Conversely `W K x → K x x → x` hides loss and duplication in the data counts. The cube counts structural events, independently of endpoint cancellation.

### Theorem 1b. Even closed macros cannot supply a missing axis

Say a closed term implements a primitive if, applied to distinct fresh variables, it reduces in finitely many weak steps to the primitive's stated contractum. This entails every instance by substitution.

In the absence of `K` the data inequality forbids its implementation. In the absence of `W` the opposite inequality forbids its implementation. The case of `C`, even with **both** other axes, needs a separate proof because of the preceding counterexample.

**Finite probes for exchange.** Use a distinguished atom \(\star\), disjoint from ordered pairs. Set \(E_0=\{\star\}\), \(E_{n+1}=E_0\cup(\mathcal P(E_n)\times E_n)\). These are nested finite sets. Use sets of probes from \(E_\infty=\bigcup_n E_n\) to describe all levels at once. Define application and abstraction by

\[
 F X=\{t:\exists\,U\subseteq X,\ (U,t)\in F\},\qquad
 \Lambda h=\{(U,t): U\subseteq E_\infty\text{ finite},\ t\in h(U)\}.
\]

Every pair uses a finite \(U\). For a monotone map with finite support for each output membership, \((\Lambda h)X=h(X)\). Indeed any member is witnessed by some finite \(U\subseteq X\), and the converse follows by monotonicity. Variables, constants, application and nested abstraction have this property in the free parameters.

For application take supports for the witnessing pair and the finitely many required arguments, then union them.

For abstraction, test the body at the given finite \(U\). Thus interpreting `B,I,W,K` by successive abstractions of their right sides validates each equation, hence every contextual reduction. This is a proof by finite witnesses at arbitrary levels, with no assumption of normalization or of a single finite universal algebra.

Call a map **strict** if it sends the empty set to the empty set. Put \(G_0=\mathcal P(E_0)\). A set \(F\subseteq E_{n+1}\) belongs to \(G_{n+1}\) when its action on \(\mathcal P(E_n)\) is strict or constant, and it sends \(G_n\) into \(G_n\).

1. Inclusion and truncation preserve goodness between adjacent levels. For \(G_0\) upwards the action is empty, and downwards the condition is vacuous. Suppose both results hold between levels \(n-1,n\). For \(F\in G_n\), \(FX=F(X\cap E_{n-1})\), giving the upward result by truncating inputs and including outputs.

   For \(F\in G_{n+1}\) and \(X\subseteq E_{n-1}\), \((F\cap E_n)X=(FX)\cap E_{n-1}\). Include good inputs and truncate outputs to obtain the downward result. These identities preserve strictness or constancy on the required domains.

2. Call \(F\) good when all \(F\cap E_n\) are in \(G_n\). Every good \(F\) acts globally strictly or constantly. If \(F\varnothing\ne\varnothing\), a witness occurs at some finite level. At every sufficiently large level \(n+1\) the action must then be constant. Apply the truncation to \(X\cap E_n\) and take the increasing union over \(n\). Every witness is finite, hence \(FX=F\varnothing\).

3. Good sets are closed under increasing unions of sequences since each finite level stabilizes. For good \(F,X\), the products \((F\cap E_{n+1})(X\cap E_n)\) are in \(G_n\), hence good by part 1. Their union is \(FX\).

   Conversely if a finitely supported monotone map \(h\) as above is strict or constant and sends good inputs to good outputs, then \(\Lambda h\) is good. On \(X\subseteq E_n\) its level \(n+1\) action is \(h(X)\cap E_n\), and \(X\in G_n\) is globally good by part 1.

4. `I` is good by the identity map. For `K` the inner map is constant and the outer map \(f\mapsto\Lambda x.f\) is strict. For `B`, given good \(f,g\), the map \(x\mapsto f(gx)\) is a composition of strict-or-constant maps and preserves goodness. With \(f\) fixed, \(g\mapsto\Lambda x.f(gx)\) is strict if \(f\) is strict and constant if \(f\) is constant.

   The outer map in \(f\) is strict. For `W`, \(x\mapsto (fx)x\) preserves goodness. It is strict if \(f\) is strict. If \(f\) acts constantly with value \(r=f\varnothing\), it is the action of the good set \(r\), hence strict or constant. The outer map in \(f\) is strict. Apply part 3 from inside out in each case.

Every closed `BIKW` term therefore denotes a good set. If such an \(M\) implemented `C`, then \(F=M\,I\) would be good and \((F Y) Z=Z Y\) for all \(Y,Z\). Taking \(Y=\varnothing,\ Z=K\,I\) gives the nonempty identity interpretation, so \(F\) is not strict.

Taking \(Z=I\) recovers \(Y\), distinguishing \(\varnothing\) and \(\{\star\}\), so \(F\) is not constant. This contradicts part 2. The macro claim follows for every subbasis. It does not require the trace statistic to be a function of endpoints.

### Theorem 1c. Descent and growth

In `BCI` every \(j\)-step prefix satisfies \(L_j=L_0-j,\ N_j=N_0-2j\), and the primitive count drops by exactly \(j\). Thus **all** strategies terminate after at most the minimum of \(L_0-1\) and the initial primitive count. The maximum size is the input size.

Nested identities on a datum attain both length bounds. The affine extension with `K` still terminates, since a `K` step loses \(1+L(x)\) leaves including the head and at least one primitive. These claims follow directly from (1).

With `W` the exact increment is \(L(x)-1\). Since at least two leaves lie outside \(x\), \(L'\le 2L-3\) on a copy step. By induction on all steps, \(L_j\le 3+2^j\max(L_0-3,0)\). For distinct data `f,x` put \(t_0=x,\ t_{n+1}=W\,f\,t_n\). Reduce the inner term first. Its normal output \(u_n\) gives \(u_{n+1}=f\,u_n\,u_n\), normal since `f` is inert.

This is exactly \(n\) steps at index \(n\), from \(2n+1\) leaves to \(2^{n+1}-1\) leaves with \(2^n\) copies of `x`. This is tree size. A shared representation can have different costs. Finally `W W W → W W W` and `K x (W W W)` admits either an infinite inner schedule or immediate normalization. Non-erasure alone gives no termination theorem.


## 2. A reversible graph machine and the exact cost of forgetting

### Machine representation

Use a word machine with unsigned 32-bit addresses. The logical snapshot is a big-endian header of three words \((n,\text{root},\text{top})\) and \(n\) cells of five such words each. Addresses are \(1,\ldots,n\), \(n\leq\text{capacity}\leq2^{32}-1\).

Capacity is a fixed machine parameter. Zero means null. Unused fields are canonically zero. Initial allocation is preorder with top zero. An alternative initial labeling must be fixed or included in what is to be recovered.

| Tag | Meaning | Nonpadding fields following the tag |
|---|---|---|
| 1 | application | left, right |
| 2, 3 | data, primitive token | symbol code |
| 4 | retained pair for `K` | head address, discarded root |
| 5, 6, 7, 8, 9 | frames for `B,I,C,W,K` respectively | auxiliary word, parent, side, previous top |
| 17, 18, 19 | dormant application, datum, token | original fields |

Thus every frame is exactly \(5\cdot32=160\) bits. The executable uses single-character symbol codes. Active application edges form an ordered tree, a special case of a directed graph. Two copies have disjoint cells. Tokens of past contractions may be unreachable. Every tag-1 cell is live.

A port is either `(0,0)` for the root or a live application address with side 0 (left) or 1 (right). Let \(e\) denote the chosen port and \(e\gets a\) its redirection to address \(a\). A deterministic controller supplies a port per step, or fixes a schedule. The local instruction does not search the tree.

In the table `p=(h,f)` means the application at address `p` points to the token at `h` and the argument at `f`. Other letters in pointer positions also denote **addresses**.

On each row inspect the exact old spine and token, perform the displayed active writes and replace the indicated cell with the frame. Its parent and side are the original port, and its previous top is the old stack head. Set top to the frame address. No other writes are allowed.

| Rule | Old spine at the port | Changes besides pushing | Frame address, auxiliary |
|---|---|---|---|
| I | `p=(h,x)` | \(e\gets x\) | `p,h` |
| B | `r=(q,x), q=(p,g), p=(h,f)` | `r=(f,q), q=(g,x)` | `p,h` |
| C | same shape as B | `r=(q,g), q=(f,x)` | `p,h` |
| W | `r=(p,x), p=(h,f)` | append fresh preorder clone `x'` of `x`, write `p=(f,x), r=(p,x')` | `h`, old \(n\) |
| K | `r=(p,x), p=(h,f)` | make `x` dormant, set `p=stash(h,x)`, \(e\gets f\) | `r,p` |

The token cell `h` keeps its bytes except in the `W` row. Dormancy adds 16 to each tag in the discarded active subtree, preventing an old internal address from impersonating a live application. A failed clone allocation discards its tentative suffix before returning failure and has made no earlier writes to the old arena. We assume ordinary machine resources for all other operations.

### Theorem 2a. Trace bijection and local inverse

For every legal finite trace fitting capacity, graph execution at the corresponding ports decodes to that trace. With the fixed initial encoding this is a bijection between **site-labeled traces** (including the source) and their reachable final snapshots with intact stacks.

The bijection restricts to any fixed deterministic selection policy. Here reachable means obtained by committed forward steps from an empty history. Rejected proposals and elapsed time are outside the trace.

**Proof of simulation.** Induct on steps. The tree property gives one port per path and a unique path for each live port. Inspecting at most three applications and the terminal token, rejecting a fourth application, recognizes exactly the local rule.

The displayed writes keep all linear arguments once, copy a disjoint whole subtree for `W`, or withdraw precisely the discarded subtree for `K`. They therefore decode to the syntax rule and preserve the live-tree and tag conditions. Sites inside one fresh copy cannot modify its twin.

**Inverse.** Read top, the frame and the current target of its saved port. Perform the following operations, then restore the saved previous top.

* **I.** The target is `x`. The frame address is `p` and auxiliary is `h`. Restore `p=(h,x)` and redirect the port to `p`.

* **B and C.** The target is `r`. For `B` read `(f,q)` at `r` and `(g,x)` at `q`. For `C` read `(q,g)` at `r` and `(f,x)` at `q`. With the frame address `p` and auxiliary `h` write `p=(h,f), q=(p,g), r=(q,x)`.

* **W.** Read `p` from the left edge of `r` and `(f,x)` from `p`. Restore the `W` token at the frame address `h`, write `p=(h,f), r=(p,x)` and remove the suffix beyond the saved length.

* **K.** The frame address is `r`, auxiliary is `p`, and the port now supplies `f`. Read `(h,x)` from the stash, subtract 16 throughout the dormant subtree, restore `p=(h,f), r=(p,x)` and redirect the port to `r`.

For each row substitution of the forward writes into the inverse recovers every overwritten word, including padding. The inverse also returns the original port and opcode. Later steps may have consumed a saved parent, changed a child or created frames inside a clone. Last-in first-out undo restores each earlier poststate before consulting its frame.

In particular the removed suffix belongs exactly to the undone clone. This proves the left inverse for a state and chosen port. On the reachable image, replay at the recovered port gives the identical poststate by determinism.

Repeated popping recovers the initial bytes and all ports, which can be converted to paths in the recovered prestates. This proves both directions. No inverse is claimed for arbitrary malformed bytes or for the visible tree alone.

**Costs.** Linear instructions and their inverses read or write a bounded number of words, hence take \(O(1)\) time given the port or top. They allocate **zero additional arena cells**. The fixed header already exists, and the released application holds the entire frame. The frame is real retained history.

The illustrative `K,W` extensions can take time linear in the discarded or copied subtree in the word arena, including cleanup. `W` needs fresh space. Search, construction, path conversion, full-state comparisons, memory management by the host language and scheduling have separate costs.

**Cleanup.** If a result must survive reversal, reserve a clean output register large enough for a fixed injective encoding of the desired output. Compute, XOR that encoding into the register, then undo the steps in reverse. XOR is its own inverse with the same control.

The result is the original state with empty scratch history and a copy of the output. Output space and copying time are charged. A veto simply omits the output copy. Throwing away the stack and source without uncomputing has no such guarantee.

### Theorem 2b. Tight undo width and entropy for any finite computation

Fix a horizon \(T\) and a nonempty finite set \(X\) of distinguishable originals to be recovered. Include in an original any private choices that must also be recovered. Fix public side information or include it in the retained observation.

A deterministic computation and observation define \(F:X\to Y\). If a choice is random, fix the randomness as side information or enlarge the source to make the map deterministic. For \(y\in F(X)\) put \(m_y=|F^{-1}(y)|\).

\[
 b(y)=\lceil\log_2 m_y\rceil,\qquad
 b_*=\max_{y\in F(X)} b(y).
\]

These are the exact additional widths when the length may depend only on the observation, and when one common width is required, respectively. For positive integers the formula is `(m_y - 1).bit_length()`.

**Proof.** To recover the original, labels on a common fiber must be distinct. At width \(b\) there are \(2^b\) labels. Conversely impose any fixed enumeration of \(X\), store the zero-based rank within each fiber, and decode using the observation and that rank.

A finite table implements the construction, with no claim of efficient online ranking. The width counts every source of distinguishing information beyond the declared observation. A source-dependent uncharged length would change the model. For an unbounded family with unbounded fiber sizes there is no uniform finite width.

For a prior on originals of full support, the minimum **conditional Shannon entropy** of a deterministic lossless undo label given the observation is

\[
 H(X\mid F(X))=\sum_x p_x\log_2\frac{\sum_{v:F(v)=F(x)}p_v}{p_x}.
\]

Indeed within each fiber the label is an injective relabeling and preserves the conditional probabilities. Extra randomization cannot lower the entropy because the label and observation must determine the original. For integer masses \(a_x>0\) of total \(d\), compute this exactly as \(d^{-1}\log_2\prod_x (d_{F(x)}/a_x)^{a_x}\) with \(d_y=\sum_{v:F(v)=y}a_v\).

The product is rational. On one three-element fiber with masses \(2,1,1\) it is \(64\), giving \(3/2\) bits versus two fixed bits. A uniform fiber has entropy \(\log_2 m_y\). Priors with impossible inputs can be restricted to their support for entropy, while a rollback guarantee on all originals still counts the whole fiber. No expected single-use code length is equated to entropy.

**Consequences and sharp failures.**

* With a public path and rule, `I` wraps the output again in `I`, `B` uniquely parses `f (g x)`, and `C` uniquely parses `f x g`. These are partial bijections on the specified site and its image. `W` uniquely parses `f x x` on its image as well.

  Reverse a public sequence of these instructions to obtain **zero extra history bits** for the term map. Recovering an arbitrary physical layout may require additional information. For the full machine with its embedded stack the observation is already injective, so the minimum **additional** label is again zero.

* Without the site, `I (a b)`, `(I a) b` and `a (I b)` each have exactly one redex and all yield `a b`. This three-source domain needs two bits even for a deterministic scheduler. Without the opcode, `I (a (b c))` and `B a b c` merge at a fixed root. Even a known source `I (I a)` admits two histories with the same visible target. An unqualified zero-bit statement for linear reduction is false.

* At a known `K` site, for a fixed surviving context and argument, precisely \(m\) possible discarded arguments give a fiber of size \(m\) when nothing else distinguishes them. Retaining that argument or fixing it publicly can make \(m=1\). Likewise merging two distinguishable originals into one observation costs exactly one bit on that fiber. Copying or non-erasure alone gives no universal width.

* For three nested root erasures `K (K (K z a) b) c` with independent ternary choices, three separately sized labels take \(2+2+2=6\) bits. The joint fiber has 27 elements and needs five. Even products of maximum fiber sizes may overcount. Map \(0,1\mapsto u,\ 2\mapsto v,\ 3\mapsto w\), then merge only \(v,w\).

  The largest composite fiber has size two, not four. Always use the observation of the actual composite for a final rollback guarantee. For rollback at every prefix apply the theorem to each prefix, with whatever public information is then available.

**Logical loss and Landauer scope.** For a committed reversible step the full successor determines the predecessor and chosen instruction. For any prior the conditional uncertainty lost on that transition is exactly zero bits. This is the sense in which the logical Landauer information count is zero per step.

Clocking, initialization, erasing a rejected proposal stream, resetting memory, discarding side information and physical implementation are separate questions. **NO_FORCED_LINK** for heat, hardware energy and actual model inference.


## 3. Checked deterministic work inside an arbitrary proposal process

### Theorem 3. Zero committed violations of the specified invariant

Start from a well-formed machine state and a trusted program that fixes the next port, allowed basis and rule. The rule must match the inspected spine. Only a controller can write state, and inspection and commit are atomic with respect to other writers. An untrusted source may depend on the entire past. It submits a bounded packet, with no ability to edit the program, tables, frame or heap.

For the term layer the packet contains eight unsigned words

\[
 (\text{opcode},\text{parent},\text{side},\text{new target},
    r_L,r_R,q_L,q_R).
\]

Use the frame opcodes. For `B,C` the final four words describe the new children of `r,q` in the machine table. For `I,K` they are zero. The target is the surviving argument. For `W` the last pair describes `p` instead of `q`, and the four words are `(p,n+1,f,x)`. The clone is built by the controller. Proposals cannot supply its contents. In the default linear policy `K,W` are disabled.

**Gate.** Reject a malformed fixed-width frame, an invalid port, an unauthorized or mismatched rule, or any difference from the complete canonical packet recomputed from the current neighborhood. Never dereference an offered replacement address. Commit only the trusted transition. For a nonlinear command, an unavailable clone allocation also vetoes the transaction with the original snapshot restored.

**Proof.** The comparison reads boundedly many words and recognizes at most three spine applications. It decides the local structural test in \(O(1)\) in the stated word model. Its cost is independent of lengths of the opaque subtrees. A wrong loss, copy, exchange, operand identity or edge pattern differs in at least one required field or lies outside the packet language.

For example a wrong association `(a b) c` can preserve the exact word `a b c` while differing from `a (b c)`. Equality of counts alone would miss it. An accepted packet gives the exact transition by Theorem 2a, hence all balances of Theorem 1. A rejected packet leaves the protected state unchanged.

Induction on attempts proves that the committed subsequence is a legal program prefix and gives **zero invariant violations for every proposal stream**. Consequently any probability distribution on such streams also gives violation probability zero. There is no independence hypothesis.

The bound concerns the veto of a wrong local proposal before commit. The `W,K` execution costs, capacity checks involving a subtree, framing an arbitrary external byte stream, computing an entire program, validating an untrusted initial heap, and checking an arbitrary replacement graph are outside that bound.

The gate may reject forever. It cannot certify the truth of a premise, the choice of program or the absence of errors in the trusted implementation. A valid but unintended program can preserve every invariant.

### Compiling structured examples

* **Binding and substitution.** For a term \(M\) with one occurrence of \(x\), define \([x]x=I\). If the occurrence is in \(Q\), set \([x](P\,Q)=B\,P\,([x]Q)\). If in \(P\), set \([x](P\,Q)=C\,([x]P)\,Q\). Then \(([x]M)\,U\to^* M[x:=U]\) for arbitrary \(U\).

  Induction first contracts the root and recurses on the right child in the `B` case or the left in the `C` case. The base is `I U → U`. The program uses exactly the path depth of the occurrence plus one steps and does not reduce the supplied value. This gives an explicit gated substitution schedule.

* **Permutation.** `C` exchanges two arguments of a function. More generally apply the preceding construction successively to abstract distinct formals in reverse input order from \(f\,x_{\pi(1)}\ldots x_{\pi(k)}\).

  Each other formal still occurs once. Supplying the inputs in order realizes any specified permutation by successive substitutions, using arguments fresh for the remaining formal names or first renaming those formals.

* **Other multiplicities.** To bind a missing variable requires weakening in this scheme, via `K M`. For \(m\ge2\) occurrences, rename one to \(a\) and the others to \(b\), both fresh, forming \(M'\). Use \(W\,([a]([b]M'))\). Applied to \(U\), this supplies \(U\) twice.

  The inner abstraction has multiplicity \(m-1\) and preserves the single \(a\), so induction and the linear case prove substitution. The construction uses `W` only where copying is authorized. Blindly using linear counters for such an instruction would reject valid work.

* **Multi-hop traversal.** Add immutable typed adjacency cells for a finite graph of bounded out-degree and a separate vertex tape, initially the start vertex. For a trusted edge label \(j\) the only allowed extension is the table entry \(A[v,j]\) from the last vertex.

  A fixed-width proposal is compared to that entry, then appended to reserved space on agreement. Undefined edges or no space veto. Induction gives the prescribed walk. Popping a vertex reverses a hop even for many-to-one edges, because the predecessor remains.

  The term ledger is unchanged on this product component, and valid consecutive tape entries are its own invariant. Each hop costs \(O(1)\) with direct indexing, a length-\(k\) path costs \(O(k)\) time and uses \(k\) further vertex slots. The example does not charge this tape to the free space of a linear term.

### Matched finite negative control

Use `B a b c` with distinct data addresses indexed \(0,1,2\). An unconstrained categorical attention toy has three identical uniform rows, each independently selecting one input with replacement. The 27 equally weighted triples fill the same three output slots of the `B` shape in both arms.

The ungated arm reads the proposed output occurrences directly, allowing repeated addresses. The gated arm compares the same proposed wiring to `a (b c)`. The ungated arm is a readout experiment, with no assumption that invalid graphs are safe to mutate.

| Event | Ungated probability | Gated probability of committing a violation |
|---|---:|---:|
| Some input omitted | \(7/9\) | 0 |
| Some input duplicated | \(7/9\) | 0 |
| First-occurrence exchange | \(14/27\) | 0 |
| All three together | \(1/3\) | 0 |
| Any of the three | \(26/27\) | 0 |

Only six permutations avoid omissions and duplicates. Five of the six have an exchange. Of the 18 triples using exactly two distinct inputs, three choices of pair each have three orders starting with the larger input.

This adds nine exchanges, all simultaneous with loss and copying. A concrete triple is `(2,0,0)`. The three constant triples have no exchange. The gate accepts exactly `(0,1,2)` with mass \(1/27\). Rejections and successful-then-reversed commits both restore the input bytes.

For comparison, scoring **every** strict inverted pair instead of retaining first occurrences changes only the exchange predicate on `010,020,121`. It gives \(17/27\) for exchange and \(4/9\) for the intersection. The other rates are unchanged. Neither convention is a claim about a deployed attention mechanism. **NO_FORCED_LINK** for real-model hallucination rates and physical computing costs.

## 4. Reproduction and limits of the finite checks

Run `python3 -I -B verify_nonerasing_ski_graph.py` and `python3 -I -B verify_nonerasing_ski_graph_independent.py`. Each has its own implementation. The checksum file covers the two sources and the prose artifacts, excluding itself.

* For every basis, enumerate the full ordered syntax through four leaves over that basis and two data symbols. An alphabet of size \(m\) gives \(m+m^2+2m^3+5m^4\) terms. Counting each basis separately yields 45,252 inputs and 24,910 legal contractions.

  The primary checker compares all sites, balances, target trees, distinct images per basis, recovered commands, exact bytes and replay. It perturbs each packet field at every tested site.

* Eight larger or specially selected seeds branch through depth four for 560 further transitions. Other primary checks exercise a 16-step cycle, allocation failure after a partial clone, a stale internal address, the size family through index ten, 378 compiled substitutions, 48 four-hop walks, fiber coding and the exact 27-outcome control.

* The independent audit reports its own test domains. These bounded computations test the implementations. The unbounded statements follow from the proofs, including the arbitrary-level exchange separation.
