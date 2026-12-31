# What an exact inference path must preserve

**SYMBOLIC_ALGORITHMIC_REFERENCE · NO_PROMOTION**

Take two binary prefixes, 0001 and 0010. Both have zero adjacent pairs of ones. The frozen projection replaces each coordinate pair by two copies of half its average. Its Euclidean operator norm is exactly one half. Both prefixes yield $(0,0,1/4,1/4)$. Append a one and the first count becomes one while the second stays zero. A single carry bit preserves the distinction that even an exactly computed projection lost.

We tested a binary reader that writes exact path equations alongside this frozen projection. On a 65,536-event test stream it agreed with the full graph at all 63 retained boundaries, including the final residue 29,788. Across all binary inputs, those boundary queries require exactly **629 bits of persistent answer data**. The specified working layout reserves **3,759 bits** and returns every borrowed word. A separate channel recovers the result for all allowed errors below a sharp radius of $1/6$. The two-layer archive expanded the input even with zero escapes. A tiled attention schedule minimizes key and value reads in a restricted direct-evaluation model.

The [interface specification](TRI_OPERATOR_RELATIONAL_SPEC.md) and its [conditions and storage addendum](TRI_OPERATOR_RELATIONAL_ADDENDUM.md) define the contracts. The [independent audit](TRI_OPERATOR_INDEPENDENT_AUDIT.md) found counterexamples when a diagnostic writes to shared state, a retained row changes, a frame is corrupted or a sensor clips. The results below incorporate those limits. Learned extraction, open-gate quality, device performance and benchmark eligibility remain unmeasured.

## 1. Joint precision, memory and information bound

**Theorem 1.** Fix a query-independent prefix boundary. Two inputs belong to the same answer class if all admissible continuations require identical outputs, including any required provenance and tape restoration. Within a fiber of the visible rounded observation, let there be $D$ answer classes. Exact recovery without replay requires at least $\lceil\log_2 D\rceil$ further accessible bits. A class index attains this as a storage bound with a decoder given the observation and the class table.

Indeed, identical surviving states force identical behavior on every continuation. Each collision across classes gives a distinguishing question. With $B$ extra bits and uniform classes, the fraction correct on **every** continuation is at most $\min(1,2^B/D)$. Under the same distribution the unresolved entropy before those bits is $\log_2 D$. After those bits, conditional entropy is at least $\max(0,\log_2 D-B)$ because they convey at most $B$ bits of information. The count concerns uncertainty about the input.

For $m$ independent final binary writes, ask for any specified coordinate after a common suffix. Distinct vectors differ somewhere. If the same observation also hides $a$ independent bits required back and $k$ independent initial dirty residues modulo $M$, then
$$
D=2^{m+a}M^k,\qquad B\ge m+a+\lceil k\log_2 M\rceil .
$$
This product needs a Cartesian family. Shared information must be counted once. At $(m,a,M,k)=(5,2,3,3)$, [the exact enumeration](tri_operator_theory.py) packs 3,456 classes into 12 bits. With 11 bits the all-questions success ceiling is $16/27$. A residual of $n$ words of $b$ total bits each can supply at most $nb$ extra bits, with fewer available when the observation fixes some fields. A single word with fewer than $D$ possible encodings in the observed cell must fail. A larger array of floating-point words can encode discrete fields exactly when its representation and operations preserve them. The necessary condition is to **preserve every required distinction and keep the borrowed operations reversible**. A single physical array can meet that condition.

### Precision at the reader

The strict retrieval experiment uses $S=2^b$ logit codes, a saturated key of score $S-1$ and ties counted as misses. For seeds $j=1,\ldots,8$, set
$$
 x_0=(2839+131b+7919j)\bmod S,\quad
 x_{i+1}=(6364136223846793005x_i+1442695040888963407)\bmod S .
$$
The first one-based noise index hitting $S-1$ is $N^*(b,j)$. It counts distractors, excluding the key. The multiplier is one modulo four and the increment is odd. The first displacement is odd. Doubling an iterate multiplies its displacement by one plus an appropriate power of the multiplier, exactly twice an odd integer. Thus the period doubles on each lift and equals $S$. Every cycle contains every code. At 65,536 distractors the **linear** signal share is $1/32769$ for each tested width.

| Logit bits | Earliest tie | Midpoint of central two | Published floor | Latest tie |
|---:|---:|---:|---:|---:|
| 2 | 1 | 5/2 | 2 | 4 |
| 4 | 1 | 11/2 | 5 | 16 |
| 8 | 5 | 153 | 153 | 231 |
| 12 | 498 | 2,068 | 2,068 | 4,076 |
| 16 | 3,392 | 41,303/2 | 20,651 | 53,025 |

In the complementary pool experiment, the two outputs are $(1+15x)/(N+15)$ for $x=0,1$. Round to the nearest multiple of $2^{-b}$, ties upward. At $N+15>32\cdot2^b$ both round to zero. At the preceding integer the larger one rounds to one grid step. For $b\ge1$ the smaller value is one sixteenth of the larger. Earlier, either the smaller rounds to zero and the larger to at least one step, or the smaller is at least half a step and their separation is at least seven and a half steps. The first collision is $32\cdot 2^b-14$, or 8,178 at eight fractional bits. Exact masking with a growing cache evades both experiments. Logit width, fractional width and total accessible bits are different budgets.

### Projection and bounded recovery

Let $Y=As+e$ and $R=A^+$. The reconstruction error splits orthogonally into $-(I-RA)s+Re$, since the first term lies in the kernel and the second in its orthogonal complement. Two identical rows $(1,1)$ turn $(3,1)$ and $(2,2)$ into the same observation. Minimum-norm reconstruction of the former loses squared distance two even without noise. With rows $(1,1),(1,r)$, $r\ne1$, squaring and summing the inverse entries gives $(3+r^2)/(1-r)^2$, the white-noise mean-square gain at unit covariance. The observer analysis gives the general inverse. The uniform-bin risk bound in §2 of the specification requires **no clipping**. Clipping the two equiprobable values 2 and 4 into the same bin of a two-bin sensor on $[-1,1]$ gives risk 1, exceeding the in-range bound $1/4$. The addendum derives a bound using the actual range in each occupied cell.

For the engine, transmit a canonical integer residue $d$ with an arbitrary rational nuisance $c$. The observations are $y=(d+c,d+c/2)+e$. Subtraction gives $2y_2-y_1=d+2e_2-e_1$, hence absolute error at most $3\|e\|_\infty$. Nearest integer recovers $d$ below $1/6$. At equality the same pair $(-1/6,1/6)$ can arise from $(d,c)=(0,0)$ or $(1,-4/3)$. Rejecting ties avoids certifying either one. Errors $(-1/5,1/5)$ turn zero into one. The strict radius is sharp for **every decoder**, even with unlimited arithmetic. The guarantee assumes a known channel and includes representation error.

### Rounding inside a catalytic read

Start a borrowed word at two. Apply $(1+x)/2$ with $b$ fractional bits on $[1,2]$ and half ties upward. Then apply $2x-1$ exactly in reverse. In units of $2^{-b}$ above one, the forward map is $r\mapsto\lceil r/2\rceil$ from $2^b$. After $b$ steps it sticks at one. The restoration error at depth $h$ is
$$
 2^{\max(0,h-b)}-1 .
$$
The tests use $h\le 2b$, where the reverse values are exactly representable with sufficient exponent range. For $h>b$, nearest-even instead sends the offset $r$ to zero at the tie. The word remains one and the signed restoration error is minus one.

A separate nearest-even example shows exponential **answer** error. Take a linear sweep with two copies of the previous parent at each of $h$ levels and zeros elsewhere. Its last coordinate multiplies the first by $2^h$. Deposit $\epsilon=2^{-b-1}$ into a borrowed one. The half-ulp deposit rounds to one. The computed difference vanishes instead of returning $2^h\epsilon$. Subtracting the exact deposit leaves $1-\epsilon$, a representable value below one. At $(b,h)=(8,16)$ the answer error is 128 and tape damage is $1/512$. The example assumes adequate exponent range. Rounding can therefore destroy both obligations, while other inputs and isometric transports can have zero amplification.

## 2. Separation and zero shock

**Theorem 2.** Assume exact authorization, stable inputs, isolated register banks, reversible ring operations, intact frames and the channel bound above. The result uses the outgoing isolation rule of the [specification](TRI_OPERATOR_RELATIONAL_SPEC.md#L43). When called, the side path returns the exact boundary answer and restores every bit of its borrowed tape. When the entire side path is disabled, the frozen computation has zero loss change on the same input with the same downstream state.

1. The binary prefix predicate fires precisely on a suffix of two ones. For token $b_i$ with $b_0=0$, emit a stamped LINK from $i-1$ to $i$ with label $b_{i-1}b_i$. In [Graph](refs/graph_det_layer.py) with $T+1$ vertices and one relation, these equations telescope modulo 65,521. Carry the preceding bit across tile boundaries. A sum can wrap. The all-ones stream of length 65,536 returns 14.
2. Sum each tile into $s_j$ and retain one parity bit per tile sum. A single flipped bit in the pair is detectable. A wrong authorized label with correct parity can survive. A lower triangular predecessor matrix $A$ with zero diagonal gives $F=(I-A)^{-1}$ by increasing-row additions. Subtract in decreasing order to invert. For a path, $Fs$ is the vector of boundary differences. With more parents it counts additive path contributions, a separate recurrence from testing graph consistency.
3. Split each dirty word $w=x+65521q$ into a residue and a one-bit overflow flag. Sweep, subtract the selected coordinate of $Fx$ from the answer and undo. Translate by $s$, sweep, add the coordinate of $F(x+s)$, undo and subtract $s$. Linearity leaves $(Fs)_j$ while the original $x$ and flag restore all 65,536 possible words. Four sweeps and two translations cost linear work in the number of blocks at bounded fan-in.
4. Decode the channel, pass the symbol through the lossless frame and deliver it to a separate latch. Integer Gram-Schmidt removes each protected direction $u$ via $v\leftarrow (u^\top u)v-(u^\top v)u$, reducing common factors. Subsequent orthogonal steps preserve previous zeros. Reject a zero direction. This protects specified linear measurements on the open path.
5. Place the entire computation behind the callback of `latch`. Its closed branch returns the original object without invoking that callback. Hold masks, normalization, cache, operation order, random draws and weights fixed. Induct over unchanged downstream functions to obtain identical logits and $|\Delta\mathcal L_0|=0$ for the same loss. The `inference` diagnostic evaluates both arms and can reject a midpoint before returning. It needs private scratch. In the closed-gate control, a diagnostic write through an alias to the first coordinate changes squared loss by three. The same write in isolated storage changes loss by zero. Orthogonality alone cannot protect a nonlinear readout.

### How much information do the boundary queries retain?

**Corollary.** Fix the 65,536-token geometry, allow every binary input, and request only the 63 differences from vertex zero to tile ends after the stream closes. Assume a fixed-size summary, no replay and no other prefix-dependent information. The minimum summary width is 629 bits.

There are 62 tiles of width 1,056 and one of width 64. Consecutive differences of the answers modulo 65,521 give the tile counts. Each count is smaller than the modulus, even when the cumulative sum wraps. Thus different count vectors give different answer classes. A tile of width $w$ has at most $w+1$ counts. Conversely, for any $0\le r\le w-2$, fill the tile with $w-r-1$ zeros followed by $r+1$ ones. The initial zero cuts the dependence on the previous tile. The count is exactly $r$. Independent choices and mixed-radix packing therefore give
$$
 2^{628}<1055^{62}\cdot63\ \le D\le\ 1057^{62}\cdot65 <2^{629}.
$$
The strict outer inequalities can be checked with integer powers. The upper encoding uses radix $w+1$ at each tile. The decoder extracts the counts and sums them to recover every answer. This is the storage optimum for the answers alone. Dirty tape, fault detection, query scratch and the cost of packing are separate obligations.

The [independent count](TRI_OPERATOR_INDEPENDENT_AUDIT.md#L17) tracks how many count prefixes allow the final token to be only zero, only one or either. Starting at $(a,b,c)=(1,0,0)$, update by $(a,b,c)\leftarrow(b,a+b+c,(w-1)(a+b)+wc)$ for each tile. The final sum $D=a+b+c$ confirms the same width. The choice of permitted questions determines how much the summary can discard.

| Queries after 65,536 events | Minimum bits without replay | Distinctions retained |
|---|---:|---|
| Endpoint alone | 16 | All 65,521 residues occur |
| 63 tile ends | 629 | Exact vector of tile counts |
| Every position | 53,174 | The leading zero edge and every subsequent edge, with substring 101 forbidden |

**Fault protection.** For incoming bit $x$, placing $r+1-x$ ones before zeros realizes any count $0\le r<w$. This improves the lower bound to $D\ge1056^{62}\cdot64$. Since $639D>2^{638}$, the disjoint radius-one balls needed for single-error correction cannot fit in 638 bits. The [addendum](TRI_OPERATOR_RELATIONAL_ADDENDUM.md) gives matching constructions and proves the minima of 630 bits to detect a flip, 639 to correct one and **640 to correct one and reject two**. On the all-ones stream the extended code corrected all 640 single flips and rejected all 204,480 pairs. By linearity the syndrome of an error is independent of the payload. This 80-byte code protects a completed answer summary. The working evaluator uses local parity.

**Matched controls.** Take the equally likely inputs 11010100 and 00101011. At $T=8$ the first tile ends at six. Both streams contain four ones and exactly one occurrence each of 11 and 00. The true boundary vectors are $(1,1)$ and $(0,1)$. Substituting the predicate “ends in 00” on genuine two-token suffixes exchanges them. Swapping the labels at positions two and eight does the same. Each error preserves the label histogram and final answer yet misses both first-boundary queries. Any decoder seeing just the final sum gets at most one of the two first-boundary answers right. This example separates correct arithmetic from correct extraction and causal placement.

### Working space and recomputation

Put $L=\lceil\log_2(T+1)\rceil$, $B=\lceil\sqrt{TL}\rceil$ and $K=\lceil T/B\rceil$. With supplied geometry and fixed bank bases, [the evaluator](tri_operator_inference.py) reserves the following bits.

| Field | Reservation | At 65,536 |
|---|---:|---:|
| Reusable event tile and previous bit | $B+1$ | 1,057 |
| Labels and parity | $17K$ | 1,071 |
| Dirty tape and overflow | $17K$ | 1,071 |
| Geometry, input cursors, stamp, endpoints, parent indices, target, loop bounds | $16(L+1)$ | 288 |
| Control, parity scratch, arithmetic and answer | $16\cdot17$ | 272 |
| **Implicit path** | $B+1+34K+16(L+1)+272$ | **3,759** |
| Optional two parents per block, sentinel $K$ | $2K\lceil\log_2(K+1)\rceil$ | 756 extra |

Indeed $KL\le B+L\le2B$. Even with the optional table the packed space is $O(\sqrt{T\log(T+1)})$. At 65,536 events the two layouts reserve 3,759 and 4,515 bits. Index widths grow with $T$ in the asymptotic family. The executable graph uses unsigned 32-bit identifiers and limits this comparison to $T\le 2^{32}-2$. The path may have depth $T$. Initial evaluation takes $O(T+K)$ word operations. Later boundary reads cost $O(K)$ each. Keeping all binary edge labels uses $T$ bits. That baseline also supports arbitrary interior queries. A single final sum can use just a running residue and the previous bit. The square-root schedule proves sufficiency for the blocked family. Other schedules can use less space. Full graph validation, test copies, read-only inputs, host object overhead, codec buffers and unbounded rational channel arithmetic are separate. The bit count describes a packed layout. No process memory measurement enters the calculation.

For **nonlinear** arithmetic DAGs, the engine also translates a destination by a sum or product of two child values. For product $uv$, borrow arbitrary canonical residues $a,b$ and traverse the four corners
$$
 ab-(a+u)b+(a+u)(b+v)-a(b+v)=uv .
$$
Each move recursively adds or subtracts a child. The last move returns $b$. Induction restores every deeper register. At depth $h$ this uses $2h$ dirty field words, one clean answer and $O((h+1)\log(T+1))$ stack bits with read-only instructions and fixed-width products. The height check recomputes subtrees too. Including validation of $T$ instructions, the time bound is $O(T+4^h)$. This gives the same space order when $h=O(\sqrt{T/\log(T+1)})$. The Python demonstration uses shallow recursion.

The multitape simulation theorem bounds space in terms of charged machine time $t$. It balances a block of length $b$ against $O((t/b)\log b)$ control bits and permits recomputation. It applies with $t=O(T)$ only after establishing that simulation cost. The finite differences here specialize Cook-Mertz catalytic borrowing. They do not implement the general tree evaluation theorem or compress arbitrary online answers. With $T$ independent late-query bits, Theorem 1 already requires $T$ accessible bits.

## 3. Independent blocks and a lossless correction

A four-bit group transform motivates a budget of 4.25 bits per full group element. We specify a local word transform at that rate. Interpret input patterns as signed 16-bit integers, zero-pad to groups of 64 and apply the unnormalized four-point Walsh transform to each quartet. Since $H^\top H=4I$, the inverse is $H^\top/4$. For coefficients $a$, use the group scale $\max(1,\lceil\max |a|/7\rceil)$. Round scaled coefficients to nearest with ties away from zero, store four-bit codes with bias eight and a 16-bit scale. The decoder rounds after inversion and clips to the signed range. This defines a lossy base on word patterns. It offers no numerical fidelity guarantee for any external format.

An independent frame per module implements a direct product. For any change to module $j$, every module $i\ne j$ reads the same codes, scale, dictionary and input slice. Its decoded dot product is unchanged. This proves zero cross-block interference when each block owns an independent frame and all reads stay within that block. In 16 pairings of four modules both frame and lossy activation checks agreed. A single scale straddling modules changes the first reconstructed word from 102 to zero in the control. A dictionary shared across groups permits changes to encoded bytes within that frame. Use one frame per group for byte isolation.

For decoded base $\tilde w$, the residual $w\mathbin{\mathrm{XOR}}\tilde w$ permits exact restoration by a second XOR. The split residual codec retains the low byte and uses a four-bit tag for the high byte. Store the 15 most frequent high bytes, breaking ties by ascending byte, and use tag 15 with eight more bits for an escape. For $n$ words in $R$ rows and $e$ escapes, the frame length in bits is
$$
 8\left\lceil\frac{64+272\lceil n/64\rceil+12n+8e+R\max(1,\lceil\log_2(e+1)\rceil)+120}{8}\right\rceil .
$$
The first 64 bits store length and columns. The decoder infers the escape-count width from the tags and verifies row counts and terminal padding. The frame needs intact bytes and known boundaries. On 64 zero words, flipping the high bit of byte 57 (zero-based) silently changes word zero to eight. Charge any directory and integrity checks separately. Pairing the base with this full correction **cannot deliver twelve bits per word**. Scales and codes cost at least $17n/4$ bits. Adding $12n$ residual bits already exceeds the raw $16n$ bits before the other fields. A shorter conditional code would need separate evidence.

| Words, 32 columns | Escapes | Wire bits | Raw bits |
|---|---:|---:|---:|
| 64 zeros | 0 | 1,232 | 1,024 |
| 1,024 permuted patterns | 330 | 19,752 | 16,384 |
| All 65,536 patterns in ascending order | 0 | 1,067,192 | 1,048,576 |

## 4. Causal attention under a data transfer budget

The long-sequence task description times full forward passes at four lengths with equal weighting. The public trial data gives 83 zero rewards in 84 trials. Of those, 62 completed beyond the cutoff, 17 failed and four were refusals. The remaining trial tied the frozen 13.720738563260682 ms anchor. Those counts cannot identify why a given run was slow.

**Direct schedule.** For one head and each fresh query $i$, accumulate a numerator and mass
$$
 (u_i,z_i)=\sum_{j\le H+i} (w_{ij}v_j,w_{ij}),\qquad o_i=u_i/z_i ,
$$
with zero-based indices and $H$ previous keys. These pairs add over disjoint key intervals, so no score matrix is needed. [The executable](frsi_long_seq_operator.py) tests $w_{ij}=2^{q_i^\top k_j}$ for integer queries and keys. It compares against an integer-rescaled direct row, including continuations after every small split and a 16,384-token history. This is a rational specialization of the positive-weight identity. A numerical implementation must also account for the actual scale, mask, running maxima and rescaling.

**Structure that removes work.** All equal keys in a prefix have the same weight for a fixed query in this kernel. Accumulate their multiplicity and value sum before scoring. For $R_i$ distinct keys through row $i$, only $\sum_i R_i$ weights are required, plus grouping and storage. The 13-row example takes 63 evaluations. Unique keys restore all 91. Position-dependent scores may invalidate grouping.

**Lower bounds.** For $n$ fresh rows of common width $d$, there are $P=nH+n(n+1)/2$ legal pairs. The declared direct scalar computation requires $P(2d-1)$ dot-product operations and $Pd+(P-n)d$ weighted-sum operations, or $(4d-1)P-nd$ core FLOPs counting fused multiply-add as two. Add $P$ weight evaluations, $P-n$ mass additions and $nd$ divisions. This counts the unshifted graph and excludes indexing, score scaling and stabilization.

Keep up to $b$ queries, numerators and masses simultaneously resident, plus one key, one value and two scalar temporaries. That layout requires and suffices with $\min(n,b)(2d+1)+2d+2$ logical SRAM slots. Assume cold, separate query, key and value arrays, no KV retained in SRAM across query tiles, no spills and returned KV held by reference. For $C=\lceil n/b\rceil$, order tile maxima from largest down. The $j$-th maximum in one-based indexing must be at least $n-(j-1)b$. Otherwise the larger groups cannot contain all later rows. Each group must read its entire causal prefix. Thus
$$
 R_{\rm KV}\ge C(H+n)-b\binom C2,\qquad
 W\ge 2d(n+R_{\rm KV}).
$$
The second count includes all query reads and output writes. A short first tile followed by full tiles attains equality. For arbitrary ordering with atomic query and key rows and $S$ slots, assign each required pair to the later load at its first meeting. At most $\lfloor S/d\rfloor-1$ opposite rows can be present then. Therefore query and key loads number at least $\max(2n+H,\lceil P/(\lfloor S/d\rfloor-1)\rceil)$. Add $2n+H$ compulsory value and output rows. This weaker bound also permits reuse across tiles.

**Ownership matters.** Keep the referenced key and value rows immutable or exclusively owned and stable through their last use. Overwriting the inner rows in a retained pair changed a continuation from 1 to 40/3 in the audit. The transfer counts omit Python validation scans and tuple reference copies. A private copy of fresh key and value rows requires another $2nd$ payload slots and writes. A separate copy pass also reads $2nd$ words. Count reachable backing storage against the memory limit.

| Fresh tokens | Legal pairs | Core FLOPs | Single-query transfers | Tiled transfers |
|---:|---:|---:|---:|---:|
| 2,048 | 2,098,176 | 534,903,808 | 268,828,672 | 2,490,368 |
| 4,096 | 8,390,656 | 2,139,355,136 | 1,074,528,256 | 9,175,040 |
| 8,192 | 33,558,528 | 8,556,900,352 | 4,296,540,160 | 35,127,296 |
| 16,384 | 134,225,920 | 34,226,561,024 | 17,183,014,912 | 137,363,456 |

Here $H=0,d=64,b=128$ are illustrative, with 16,642 slots. Transfers count logical scalar words per head. At 16,384 tokens, tiling saves 17,045,651,456 transfers while evaluating the same 134,225,920 causal pairs. Materializing and rereading each legal score adds $2P$ transfers at otherwise equal traffic. At length 16,384 the atomic-row lower bound is 35,264,960 words. For fixed $s$-byte words and an available time $\tau$, a schedule requiring $W$ words requires bandwidth at least $sW/\tau$. Rational values in the tests have variable width. No device bandwidth is inferred.

**What an exact streaming alternative must remember.** Fix keys $j e_1$ for $0\le j<H$, each value coordinate carrying $p$ independent bits. Probe the saved state with a single continuation of zero key and value and query $i e_1$ for each $0\le i<H$. Clearing the known denominator evaluates each value polynomial of degree below $H$ at $H$ distinct points $2^i$. The root bound distinguishes every pair of histories. Thus exact continuation with these probes and no rereading requires at least $Hdp$ bits. This argument permits unbounded logits. It gives no lower bound for the allowed approximation error.

A row-at-a-time scan avoids score storage but rereads KV. A larger query tile amortizes reads at the cost of simultaneous state. Grouping helps only with exact repetition. None of these arguments certifies the task's 0.08 relative-error gate, 0.01 future-logit bound, 0.05 nats per token loss tolerance, 64 GiB peak or measured latency. The executable is a mathematical reference outside the submission runtime.

### Separate prefill and decode

For the two-worker task, let a row have prompt length $p$, generated count $g$, target $r$, current reservation $u$ and $b$ bytes per token. For quantum $q$, set $s=q-\mathbf1[g+q=r]$. The additional reservation is zero if $s=0$, otherwise $\max(0,(p+g+s-1)b-u)$. Debit both workers from the same 2 GiB pool before any completion. Migration of an existing row copies $(p+g-1)b$ bytes even if its reservation is unchanged. The separate device limit is 16 GiB including weights and temporary storage.

The candidate prioritizes started work, locality and remaining work. It selects the largest feasible quantum for the first request, then admits up to seven more requests at the same stage with matching prompt or cache length. It does this once for each idle worker, debiting the shared pool after each admission. The verifier independently walks retained token counts through each action and tests waiting, release, forced transfer and mixed stages. A greedy dispatch can leave insufficient headroom later. No universal feasibility or deadline guarantee is claimed.

As an offline relaxation, one request costs $\binom{p+r}{2}$ causal pairs. Ignoring arrivals and assuming additive work, half of the 24-request total is a lower bound per busiest worker. Split every four-request cohort evenly to attain 43,096,688 pairs with zero migration. At an illustrative 65,536 bytes per token the largest cohort reserves 1,081,606,144 bytes. The benchmark also charges preparation, scheduling, transfers and synchronization, requires identical output tokens and limits completion to 120 seconds, p95 first-token delay to 20 seconds and p95 gaps to two seconds. No such timings were measured.

## 5. Independent verification and reproduction

The [standalone oracle](verify_tri_operator_independent.py) uses no project imports. The [differential driver](check_tri_operator_differential.py) compares it with the three reference programs and the [graph implementation](refs/graph_det_layer.py). The [recursive analysis](RECURSIVE_WHY_PEEL_TRI_OPERATOR.md) gives the four levels of review and executable matched controls.

| Independent check | Result |
|---|---|
| Dirty storage | All 65,536 single words restored. All 876 path reads, 3,072 linear DAG reads and 100 nonlinear circuits agreed. |
| Local parity and cycle measurements | All 1,071 single flips rejected. All 405 one-lane faults corrected. Two faults can pass silently. |
| Observer | 692 interior recoveries, three ambiguous ties rejected and twelve substitutions beyond the radius. |
| Isolation and codec | Zero isolated loss change, three with aliasing. Twelve intact frames matched byte for byte. |
| Attention and dispatch | All set partitions through nine queries, 567 cost settings, 132 splits, 1,992 quantum budgets and 2,400 synthetic dispatch snapshots passed. |

Run the five core scripts directly from the directory containing this report. Each script runs under `-I -B`, `-I -O -B` and `-I -B -W error`. All runs must exit successfully, match stdout byte for byte per script, produce empty stderr and leave no bytecode caches.

```sh
python3 -I -B tri_operator_theory.py
python3 -I -B tri_operator_inference.py
python3 -I -B frsi_long_seq_operator.py
python3 -I -B verify_tri_operator_independent.py
python3 -I -B check_tri_operator_differential.py
python3 -I -B refs/graph_det_layer.py
```

The standalone oracle (`verify_tri_operator_independent.py`) uses no project imports and also runs alone in an otherwise empty directory. The differential driver (`check_tri_operator_differential.py`) loads each namespace separately and compares public results. File integrity is checked with `sha256sum -c SHA256SUMS.txt`.
