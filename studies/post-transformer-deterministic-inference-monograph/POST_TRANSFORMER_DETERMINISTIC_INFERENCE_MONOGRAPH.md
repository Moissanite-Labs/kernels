# The deterministic reversible-contraction inference envelope

## How much history must a contracting stack retain?

*Post-transformer inference, 2026*

**Abstract.** Consider a graph-routed inference system which publishes a rounded value from a new channel and must be able to undo the transaction. Attenuation helps stability but can make distinct inputs publish the same value. We derive an exact feasibility interval for a family of simultaneous depth updates.

The lower endpoint comes from the number of histories behind one observable answer and the payload of a binary error-correcting code. The upper endpoints come from the local one-way expansion and from two discounted energy inequalities over every depth. A reduction to a polynomial of degree at most four decides a prescribed transient allowance.

For an explicit 640-bit service, rollback requires a coupling of at least $1/3$, strict local stability requires less than $3/4$, and a particular uniform one-step margin allows at most $13/56$. Allowing a bounded transient restores feasibility at the same exponential rate. All claims concern specified operators and observations.

**Keywords.** Deterministic inference, graph routing, reversible computation, error correction, Stein equations, non-normal dynamics, Cayley transform.

## 1. What is retained?

A transaction has three stages. First a checked graph query selects a public route. Next a frozen linear stack runs for $k$ ticks. Finally the system publishes a bin and stores a protected record from which the exact original can be recovered. A rejected transfer publishes nothing. The external output of the old system and this internal checkpoint are separate registers.

The question is about **recovering a finite source from retained information**. A strict contraction such as multiplication by $1/2$ is injective in exact arithmetic. A reversible permutation of a finite set cannot strictly shrink all distances between distinct states, since iterating eventually returns each pair to its starting point.

We therefore place the contraction on the numerical state and count the cost of reversing its specified observation on the finite source. We never ask the protected history itself to contract.

### 1.1 Route and fault contract

Use strictly ordered, unique source stamps. A live typed key has one destination and a source stamp. Read successive keys from the same authorised snapshot, recording each handle. A missing key stops the walk. A separate consistency query may veto the transaction. A fixed public table maps the checked trace to the parameters below.

For example, two destinations can select two different incoming couplings. Never infer a typed destination from a numerical potential. Addressing, control, the authorised input, local arithmetic, the snapshot and the commit decision are trusted. Hold them fixed during undo, or account for the information needed to restore them.

For the optional consistency veto use signed cycles over the field of order $65521$ [G, §§2, 4, 7]. A probe on $e=(u,v)$ in lane $i=1,\ldots,5$ has form

$$
 d_e+a_e i+b_e i^2+g_i(v)-g_i(u)+\epsilon_{ei}.
$$

Each vertex offset is fixed for its lane across the relevant edges. Subtract the signed tree path from the chord **before** correction. Require at most one nonzero aggregate fault lane on each tested cycle. The offsets telescope, leaving five samples of a quadratic with at most one error. Interpolate triples and accept four agreements.

A clean triple exists and two passing quadratics coincide at three points, hence everywhere. The intercept is exactly the signed cycle residual. Zero residuals on every fundamental cycle suffice for consistency by integrating the tree from a root. This gives a veto, with no recovery of absolute open-path labels. There is no promise to detect two bad lanes.

Reduce residues after each operation, order commits by stamp and keep all tentative effects private.

A separate binary service for single-error correction and double-error detection (SECDED) accepts arbitrary $p$-bit payloads in $n\ge4$ bits. It must correct any single substituted bit and reject every pair of distinct substitutions. Each transfer starts from a fresh canonical word, with at most two errors. Check privately before use and veto on rejection. A retry needs a good copy.

Recovery is required on accepted transfers. A double fault can deny availability. Raw fault patterns, discarded scratch and failed proposals are outside the source. Correcting a received word can itself erase information [H, §1].

### 1.2 One route, one declared observation

Condition on a successful route and all other public controls. The distinguishable originals are pairs

$$
 (j,\ell),\qquad 0\le j<N,\quad 0\le\ell<M,\qquad N,M\ge1.
$$

Here $j$ is an integer amplitude and $\ell$ indexes otherwise indistinguishable graph or term histories available at encoding. All pairs are possible. Replaying from the pair and fixed controls determines the required state. No surviving cache, timing channel, old output, proposal tape or private choice further distinguishes these pairs beyond the observation specified below.

If one does, include it in the observation and count its actual fibres. For several routes retain the route and take the largest required width over them.

Let $L$ be the number of layers. For $L\ge1$ let $N_L e_i=e_{i+1}$ for $i<L$ and $N_L e_L=0$. Put

$$
 A=\begin{pmatrix}r_o&0\\ S&r_n\end{pmatrix},\qquad
 T_L=(I_L\otimes A+bN_L\otimes I_2)\otimes R. \tag{1}
$$

Here $r_o,r_n,b,S\ge0$ denote old retention, new retention, interlayer coupling and incoming shear. Each of the $2L$ channels has width $d\ge1$. The **same** orthogonal $d$ by $d$ matrix $R$ acts on both channels and every link at each tick. It may be the identity. The step is simultaneous, the metric Euclidean, and all coefficients are frozen for the dwell.

The diagonal layer block is $A\otimes R$. Define a Cayley adapter with fixed $d$ by $f$ frame $V$, $V^\top V=I_f$, and a $d$ by $f$ matrix $U$ by

$$
 H=UV^\top-VU^\top,\quad R=(I-H)(I+H)^{-1}.
$$

Inject $j$ along $e_1\otimes e_o\otimes e$ with $e$ a fixed unit coordinate vector. After $k\ge0$ ticks take the new channel in layer $h+1$, $0\le h<L$, project on $R^k e$ and **floor once**. Call the resulting integer $y$. Save $y$ and public information, plus a fixed-width undo label. Discard the remaining numerical state.

A $g$-bit field in the binary payload holds the prescribed metadata, which may include $y$ when sized for it. Any part of the observation outside the page must be independently reliable. For a bin in an unsigned $t$-bit subfield require $\lfloor\beta(N-1)\rfloor<2^t$ throughout the proposed design range, where $\beta$ is the gain defined below.

This is a fixed field interface with unrestricted binary payload service, including unused field patterns. No free variable length is available.

## 2. Master theorem

**The deterministic reversible-contraction inference envelope.** Fix a rate $0<a<1$. A route must satisfy three requirements.

1. Every published route and bin agrees with clean execution under §1.1, and the protected page permits exact rollback of §1.2.

2. The bare birth block has strict one-step Euclidean gain below one. The new channel has no outgoing path to the old computation at birth.

3. The full family admits $\|T_L^m\|_2\le K a^m$ for a finite $K$ independent of $L\ge1$ and $m\ge0$. Optionally prescribe a common normalised two-sided Stein budget $C\ge1$ as in (6).

The claim is existence of an encoding and inverse for the declared service. For any specified checkpoint $(h,k)$ these requirements hold **if and only if** the following tests pass under the stated interface. The depth test ranges over all $L$, including depths at which the specified checkpoint is absent. The rollback test applies where $L>h$.

Set $\Delta_0=0$ and $\Delta_t=\sum_{i=0}^{t-1}r_o^i r_n^{t-1-i}$ for $t\ge1$, with zeroth powers one. Define

$$
 F_{kh}=\begin{cases}\binom{k}{h} b^h\Delta_{k-h}& k>h,\\0&k\le h,\end{cases}
 \qquad \beta=S F_{kh},\qquad
 W=n-1-\lceil\log_2 n\rceil-g .
$$

**Recovery.** Require $W\ge0$ and

$$
 M\,B(\beta)\le 2^W,\qquad
 B(\beta)=
 \begin{cases}N&\beta=0,\\
 \min\{N,\lceil 1/\beta\rceil\}&\beta>0 .
 \end{cases} \tag{2}
$$

**Birth.** Require

$$
 r_o,r_n<1,\qquad S^2<(1-r_o^2)(1-r_n^2). \tag{3}
$$

**Depth.** Write $u=(r_o+b)/a$, $v=(r_n+b)/a$, $s=S/a$. Require

$$
 \max(u,v)\le1,\qquad \big[(u,v)\ne(1,1)\ \text{or}\ s=0\big]. \tag{4}
$$

For a prescribed $C$, set $w=1-q$, $A_q=1-qu^2$, $B_q=1-qv^2$, $D_q=1-quv$. Additionally require on $0<q<1$

$$
 \Phi_C(q)=D_q^2(CA_q-w)(CB_q-w)
       -q w s^2\{C(1-q^2u^2v^2)-w\}\ \ge0 . \tag{5}
$$

Rational discounts suffice. For algebraic inputs the latter test is finite, by checking endpoints and all real stationary points in the interval of this polynomial of degree at most four. A constant needs just one evaluation.

**Explicit design interval.** Let $D=\lfloor 2^W/M\rfloor$ for $W\ge0$. If $D=0$, recovery is impossible. If $D\ge N$ there is no recovery floor on $S$. For $1\le D<N$ we need $F_{kh}>0$. Exactly the interval

$$
 \boxed{\quad \frac1{D F_{kh}}\le S<
       \sqrt{(1-r_o^2)(1-r_n^2)}\quad}
$$

survives recovery and birth for strict retentions within the declared metadata range. Intersect with (4) and, if requested, (5). Each inequality (5) is a closed upper constraint on $S^2$ because $1-q^2u^2v^2\ge 1-q^2>w$. In particular the smallest permitted shear decides existence. At $C=1$ the additional constraint has the simple form

$$
 a^2 S^2\le \big(a^2-(r_o+b)^2\big)\big(a^2-(r_n+b)^2\big).
$$

The binary budget thus sets an actual lower endpoint on the very parameter limited by both norm tests. The interval is specific to the read map in §1.2.

## 3. Proof

### 3.1 The matrix actually traversed

For real $x$, $\|(I+H)x\|^2=\|x\|^2+\|Hx\|^2$. Invertibility follows, and transposition with commutation of $I\pm H$ gives $R^\top R=I$. Put $X=[U,V]$, $Y=[V,-U]$. Then $H=XY^\top$ and

$$
 R=2\left[I-X(I_{2f}+Y^\top X)^{-1}Y^\top\right]-I.
$$

If the small matrix kills $z$, multiply by $X$ to obtain $(I+H)Xz=0$, hence $Xz=0$ and $z=0$. Multiplication verifies the inverse even for dependent columns [F, Theorem 1]. This provides a rational Woodbury evaluation. At $U=0$, $R=I$. Differentiating $R=2(I+H)^{-1}-I$ there gives $-2\,dH$. For incoming matrix adjoint $G$ the gradient in $U$ is $-2(G-G^\top)V$ by the Frobenius pairing.

An unchanged output permits either zero or nonzero slope.

All factors in (1) on the feature axis separate exactly. Each power contains just $R^m$ there. Within the other factor the shift and diagonal commute, so the block at offset $h\le k$ is $\binom{k}{h} b^h A^{k-h}\otimes R^k$. The lower left entry of $A^t$ is $S\Delta_t$ by multiplication [E, §2]. It vanishes for $t=0$. Larger offsets than $k$ receive nothing.

Projection therefore gives exactly $\beta j$ and $y=\lfloor\beta j\rfloor$. An unrotated read vector, independently rotated links, or intermediate rounding can change this formula.

**A sufficient integer width.** For rational deployments take a common denominator $p_0\ge1$ of the already evaluated $T_L$ and $R$. Let $B_0$ bound $p_0$ and the maximum absolute row sums of both integer matrices $p_0T_L,p_0R$. Propagate the input and the unit read axis separately with these matrices. At tick $i$ their entries are bounded in magnitude by $(N-1)B_0^i$ and $B_0^i$.

The bounds also hold for each partial dot product forming an entry, by summing absolute values. The final projection numerator is bounded by $d\max(1,N-1) B_0^{2k}$ and its denominator is $p_0^{2k}$. Choose signed arithmetic covering both bounds, including all operands. Exact floor division then implements the specified bin.

This is a sufficient workspace bound for the recurrence and projection only. Forming coefficients, addressing arrays and storing history have separate costs.

### 3.2 From a bin to a protected inverse

For $\beta>0$ every bin corresponds to a half-open interval of length $1/\beta$ on the input line. It contains at most $\lceil1/\beta\rceil$ integers. The first bin attains the truncated bound on $0,\ldots,N-1$. If $\beta=0$ there is just one bin. Each amplitude has $M$ possible histories. Consequently the largest fibre has size $M B(\beta)$.

A common undo field needs exactly $\lceil\log_2(M B(\beta))\rceil$ bits by injectivity within a fibre [R, Theorem 2b]. Here one can implement the rank directly. For a valid bin let $j_0=\lceil y/\beta\rceil$ when $\beta>0$ and zero otherwise. Store $M(j-j_0)+\ell$ and recover by quotient and remainder. Reject inconsistent ranges. Replay then recovers the required state.

In a general computation use the actual composite fibre, even if individual steps have larger products of local multiplicities.

For binary single correction with double rejection, distinct codewords need distance at least four. Distance at most two confounds clean or singly corrupted words. At distance three a double coincides with a single from the other word. Puncture one coordinate. The remaining radius-one balls have size $n$ and are disjoint, giving $2^p n\le2^{n-1}$. Thus $p\le n-1-\lceil\log_2 n\rceil$.

For equality use $c=\lceil\log_2 n\rceil$ syndrome bits. Take distinct columns $1,\ldots,n-1$ in $c$ bits, with powers of two reserved as checks. Append column zero for overall even parity. Set checks to cancel the data XOR and set overall parity last. Even parity with zero syndrome accepts, even with nonzero rejects.

Odd parity corrects the named bit including column zero, rejecting absent columns. Distinct columns prove every required case. This generalises the 640-bit construction [H, §1] and spends exactly $c+1$ bits. Subtracting $g$ proves (2). The field constraint matters to the converse. A custom code for a restricted joint alphabet would require its own packing argument.

The graph proof in §1.1 and this decoding reproduce all public parameters on accepted transfers. Induction over ordered reads and commits gives the same output as fault-free execution. One can make a controlled read reversible by XOR into an answer register and undoing scratch with unchanged controls.

For a provisional overwrite save the displaced data and address or their sufficient rank before publishing. Undo a sequence in reverse order with its required controls. These actions carry a storage charge. The conclusion about rollback is for the specified observation and original, with no claim that a many-to-one channel decoder is a permutation.

### 3.3 Strict birth and the old output

The lower right pivot of $I-A^\top A$ is $1-r_n^2$. Eliminating it leaves $1-r_o^2-S^2/(1-r_n^2)$. Positive definiteness is exactly (3), including necessity of strict diagonal bounds [H, §3.2], [E, §4]. Tensoring by the orthogonal factor does not change singular values. Equality for strict retentions gives norm one. The triangular zero persists through the interlayer links and all powers.

To infer unchanged **external** output, compare to the identical old map including $b,R$, with the new read contribution closed, matching normalisation, arithmetic, clock, graph inputs and all side effects, including veto behaviour. Then projection commutes with each transition and induction proves equality [H, §3.1]. The internal checkpoint does not open the old readout.

### 3.4 The two discounted energies

For $Z=T_L/a$ require positive definite solutions for every rational $0<q<1$ with a **single** $C$ over all discounts and depths,

$$
 \begin{aligned}
 P&=I+qZ^\top PZ,& (1-q)P&\preceq CI,\\
 Q&=I+qZQZ^\top,& (1-q)Q&\preceq CI .
 \end{aligned} \tag{6}
$$

Uniform power boundedness of $Z$ with constant $K$ gives the solutions by summing $q^j(Z^j)^\top Z^j$ and $q^j Z^j(Z^j)^\top$, with $C=K^2$. Iterating a difference of solutions proves uniqueness. Conversely iteration and positivity bound each partial sum by the respective solution. For unit $x,y$ split $\langle Z^m x,y\rangle$ at each $j=0,\ldots,m$.

Apply Cauchy-Schwarz to the lists $q^{j/2}Z^j x$ and $q^{(m-j)/2}(Z^\top)^{m-j}y$. Then

$$
 (m+1)q^{m/2}|\langle Z^m x,y\rangle|\le C/(1-q).
$$

For $m\ge1$ take $q=m/(m+1)$. Since $(1+1/m)^m<4$, $K=2C$ suffices, also at $m=0$ [D, §1.2]. These bounds on the constants need not be sharp. A prescribed $C$ is a budget on the two forms themselves.

### 3.5 Eliminating depth exactly

Define $J=(A+bI_2)/a=\left(\begin{smallmatrix}u&0\\s&v\end{smallmatrix}\right)$. For a vector split by channels let $\xi$ be the pair of Euclidean norms of its old and new arrays across layers and features. The channel norms after one scaled step are at most $J\xi$ componentwise, by the triangle inequality, nonnegative coefficients, orthogonality and the norm bound one on the truncated shift.

For the transpose use $J^\top$. Iteration bounds every power and each finite discounted energy by the corresponding two-dimensional expression.

These bounds are sharp in the supremum over depths. Load every layer with the same two-vector $z$ times one unit feature, divided by $\sqrt L$. At step $m$ all except the first $m$ layers give $J^m z$ times the rotated feature with the same normalisation. For the transpose the last $m$ layers are exceptional.

Let $L$ tend to infinity for a fixed power, or for a fixed finite sum of powers, and then increase the truncation of the positive sums. It follows that

$$
 \sup_L\|Z^m\|=\|J^m\|,\qquad
 \sup_L\|P_L(q)\|=\|P_J(q)\|,\qquad
 \sup_L\|Q_L(q)\|=\|Q_J(q)\|
$$

when the series converge. For the upper energy bounds maximise over $\xi$ of norm one. For the lower bounds $z$ can be any unit vector. This argument also tests uniform finite partial sums without assuming convergence.

The diagonal entries of $J^m$ are $u^m,v^m$. The off-diagonal is $s(u^m-v^m)/(u-v)$ for unequal retentions, or $s m u^{m-1}$ for equal retentions at positive $m$. This proves (4) for a fixed route, including the exceptional linear growth. At $u=v=0$ interpret the first step separately. A finite menu admits the maximum of its constants.

For an infinite menu require a common $C$ in (5) or a separate uniform power estimate. Pointwise (4) alone then need not suffice.

To price a specific $C$, solve (6) for $J$. Dropping subscripts on $A_q,B_q,D_q$ only in the following display gives

$$
 P_J=
 \begin{pmatrix}
 1/A+q s^2(1+quv)/(A B D)&q s v/(B D)\\
 q s v/(B D)&1/B
 \end{pmatrix},
\quad
 \operatorname{tr}P_J=\frac{A+B+q s^2(1+quv)/D}{A B},
\quad
 \det P_J=\frac{1+q s^2/D^2}{A B}.
$$

Substitution verifies the entries. Interchange $u,v$ and reverse the coordinates to get $Q_J$. Both have the same trace and determinant. Thus each defect $CI-wP_J$ or $CI-wQ_J$ has determinant $\Phi_C/(A_q B_q D_q^2)$. The denominators are positive. For $P_J$ the lower diagonal of the defect is $C-w/B_q\ge0$. If it is positive, the determinant test suffices.

If it vanishes, $C=v=1$ and (5) forces $s=0$, leaving two nonnegative diagonal entries. Equal eigenvalues as multisets give the same decision for $Q_J$. This proves (5), with continuity extending rational discounts to all interior points.

Finally $C=1$ is equivalent to $\|J\|\le1$. Sufficiency follows by the series, necessity by $(1-q)(I+qJ^\top J)\preceq I$ as $q$ decreases to zero. Apply the closed two-dimensional defect test to obtain the stated bound, including a zero pivot where the shear must vanish.

Combining this with the integer equivalence $\lceil1/\beta\rceil\le D$ exactly when $\beta\ge1/D$ for positive $\beta,D$ completes the proof. $\square$

## 4. A finite window for recovery

If $1\le D<N$ and (6) holds, recovery requires

$$
 1/D\le \beta\le\|T_L^k\|\le 2C a^k.
$$

Thus sufficiently long dwells lose the ability to recover at the given width. For $r_o,r_n\in(0,1)$ and $S b^h>0$ one can say precisely where this happens. For $k\ge h+1$ the ratio of successive positive gains is

$$
 \frac{\beta_{k+1}}{\beta_k}
 =\frac{k+1}{k+1-h}\frac{\Delta_{k-h+1}}{\Delta_{k-h}}.
$$

Here $\beta_k=S F_{kh}$. The first factor is nonincreasing. The second decreases because $\Delta_t^2-\Delta_{t-1}\Delta_{t+1}=(r_o r_n)^{t-1}$ for $t\ge1$, by expanding the geometric sum or using the equal-root formula. Gains tend to zero. Hence the admissible dwells form a finite contiguous integer interval, possibly empty.

Reaching a deeper layer can require waiting, while continued contraction can erase the resolution needed by the inverse. This extends the one-layer transfer window [E, §6] to an offset and a threshold fixed by protected storage.

**Two distinct traps.** In a quadratic one-way update one may set $r_o=1-\eta_o H_o$, $r_n=1-\eta_n H_n$, $S=\eta_n H_n B$ for positive scalar curvatures and a nonnegative teacher coefficient [H, §§3.1, 3.2]. Freezing the old rate gives $r_o=1$, so (3) fails even with zero shear. With active shear the old unit input grows in norm immediately. This is the frozen old block of Trap 1.

Trap 5 concerns the remaining time for transfer or relaxation. For example, for the difference between two scalar new states driven by the same old trajectory with unit new curvature, two remaining rates $1/8,0$ leave a factor $7/8$, while $1/2,1/2$ leave $1/4$ [H, §3.3]. The zero rate is a hold. A varying schedule needs ordered products, including any forcing from unequal old states.

The frozen-power proof makes no prediction about such a schedule.

## 5. A 640-bit experiment in exact arithmetic

Choose $g=626$ metadata bits, $n=640$, $N=16$, $M=2$, $h=1$, $k=3$, $r_o=r_n=1/2$, $b=1/4$, $a=7/8$. The metadata can include a four-bit bin and a route identifier, with all other fields independent of the hidden pair given the bin and route. The page has 629 payload bits, so $W=3$ and $D=4$. Use $V=e_1$, $U=e_2/2$ in dimension two.

The Woodbury map is $R=\left(\begin{smallmatrix}3&4\\-4&3\end{smallmatrix}\right)/5$. The decoder uses the same controls. Here $F_{31}=3/4$ and $u=v=6/7$.

| $S$ | $\beta$ | Largest fibre | Undo bits | Minimum page bits | Birth determinant | $C=1$ | $C=2$ | Fits 640 bits at $C=2$ |
|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| $1/8$ | $3/32$ | 22 | 5 | 642 | $35/64$ | yes | yes | no |
| $1/4$ | $3/16$ | 12 | 4 | 641 | $1/2$ | no | yes | no |
| $1/3$ | $1/4$ | 8 | 3 | 640 | $65/144$ | no | yes | yes |
| $1/2$ | $3/8$ | 6 | 3 | 640 | $5/16$ | no | yes | yes |

The rank budget requires $S\ge1/3$ and birth requires $S<3/4$. The unit Stein budget at the **scaled** rate permits only $S\le13/56$. It cannot meet the storage constraint. With $C=2$ every $S\in[1/3,1/2]$ works. This subinterval is certified without claiming that $1/2$ is the last feasible point. At $S=1/3$ the gains for $k=2,3,4,5$ are $1/6,1/4,1/4,5/24$.

Section 4 gives the exact recovery window $\{3,4\}$. A single bit less in the rank field raises the required shear to $2/3$ at $k=3$.

**Arithmetic for the table.** A common denominator of 120 works for all four rows. The largest absolute row sum after scaling is at most $120(1/2+1/2+1/4)(7/5)=210$. The bound in §3.1 gives $30\cdot210^6<2^{52}$. Thus 53 signed bits suffice for this three-tick arithmetic, independently of depth.

**One transaction through both interfaces.** Start with stamped typed writes $(1,0,3,1)$ and $(2,1,4,2)$ in the order (stamp, source, relation, destination). From vertex zero follow relations 3 then 4. Map the resulting trace $((1,1),(2,2))$ of destination and stamp pairs to $S=1/3$. After a write $(3,1,4,5)$ the trace $((1,1),(5,3))$ selects $S=1/2$.

Use distinct snapshot identifiers and hold the selected snapshot fixed for rollback. A separate consistency query can use a tree path with labels 9 and 17 and a chord with label 26. Its residual is zero even after correction of one aggregate faulty lane.

For $(j,\ell)=(7,1)$ the two transactions give $(y,j_0,\text{rank})=(1,4,7)$ and $(2,6,3)$ respectively. Encode the snapshot bit, bin and rank in the page. Even a single substitution in the rank field is repaired before division by two recovers the offset and history bit. The inverse uses the route selected at encoding to interpret its own bin.

These are two independent uses of the service, each with a retained snapshot.

**Certificate over all discounts.** At the largest tabulated shear substitute $q=x/(1+x)$ into (5). In ascending degree, $7^8(1+x)^4\Phi_2$ has coefficients

$$
 (5764801,\ 7294238,\ -372155,\ -440804,\ 114244).
$$

On $0\le x<4$ put $x=4t/(1+t)$ and clear $(1+t)^4$ by multiplication. On $x\ge4$ put $x=4+t$. The coefficient rows are respectively

$$
 \begin{aligned}
 &(5764801,52236156,116165182,70469644,30022281),\\
 &(30022281,12404870,5305621,1387100,114244).
 \end{aligned}
$$

Both are positive for $t\ge0$. Monotonicity in $S^2$ covers the other rows. This verifies a continuum of discounts and unbounded depth without sampling an infinite family.

## 6. Three minimal failures

Minimality is stated in the resource being tested. Use $a=7/8$, scalar features $R=1$ and one fixed accepted route. Where a rank is needed give it adequate protected space except in the first experiment. In the last two experiments take $N=2,M=1$, a reliable public bin and a four-bit page with $g=0$. Its one protected data bit can retain the entire input for every dwell.

### 6.1 Lose the only history bit

Fix $N=1$, $M=2$, $r_o=r_n=1/2$, $b=0$, $S=1/4$. The two terms $I(a\,b)$ and $(I\,a)b$ both reduce in one step to $a\,b$ by $I x\mapsto x$ with the site hidden. Here $a,b$ inside terms are data symbols. The port counts for erasure, copying and exchange are all zero. Even this corner of the conservation cube [R, §1 and Theorem 2b] leaves two originals behind the identical term and bin.

With $n=4,g=1$ the only payload bit is reserved for fixed metadata. With zero undo bits no inverse exists. One bit suffices. A singleton cannot exhibit this failure. Both analytic tests pass, even with $C=1$.

The same lost distinction has a minimal binary channel realisation. With $g=0$ and the common bin public, encode this one bit by $0000$ or $1111$. Any double is rejected. Flipping three positions of $0000$ yields $1110$, which single correction must decode as the other history. Four positions are necessary by distance four, and three flips are the first possible accepted error.

This version supplies the full rank and violates only its channel premise.

### 6.2 Break depth with the first link

Take $r_o=r_n=1/2$, $S=1/4$ and change only $b$ from $1/4$ to $1$. The birth determinant stays $1/2$ and rollback remains exact with the full rank. At $L=2$ the first old unit vector gives squared norm $1/4+1/16+1=21/16$. A single layer has no link. This is the smallest depth and first positive dwell showing this link failure. To show the **uniform** failure, at depth $L$ take $m=L-1$.

The old part of the first column has binomial coefficients weighted by retention and link strength, with absolute sum $(3/2)^m$. Its norm is at least $(3/2)^m/\sqrt L$. Thus no common $K$ works, even without the rate scaling. Every finite stack still has only eigenvalue $1/2$.

### 6.3 Cross the local ceiling while depth still settles

One layer and two scalar channels suffice. Take $b=0$, $r_o=r_n=1/2$. Raising $S$ from $1/4$ to $3/4$ makes (3) an equality. The input $(2,1)$ goes to $(1,2)$, so strictness is lost exactly there. At $S=1$ the old unit input has squared output $5/4$ with both eigenvalues unchanged. Yet $u=v=4/7<1$ and (4) holds for all depths, with finite $C$ allowed.

The scaled off-diagonal is $(S/a)m(4/7)^{m-1}$, uniformly bounded by its convergent positive series. No one-dimensional real map is non-normal or has two nonempty channel groups. This is the smallest possible birth failure of this kind.

Here the depth requirement is existence of a finite transient allowance. A common one-step bound below one on the whole map would already bound every diagonal block. It would preclude isolating the third failure.

## 7. Where observation quality enters

Exact decoding settles the stored coordinate. It says nothing about a missing residual. As a separate test [D, §§3.1, 3.2], [F, Theorem 2, conditional deconvolution], condition on an accepted graph and take a centred unit-variance residual $z$ observed as $z/2+\eta$ with centred uncorrelated noise of variance $\nu$. For a scalar reader $d$ and target $z$, the squared risk is $(1-d/2)^2+\nu d^2$.

Graph only, raw and inverse correspond to $0,1,2$. The inverse strictly beats both exactly for $\nu<1/12$. If comparing the projected **pre-floor** output with its similarly propagated target, a positive $\beta$ multiplies all risks by $\beta^2$ and makes the inverse disturbance gain $2\beta$.

A cap of $1/2$ admits the third row of §5 at equality and excludes the fourth, regardless of the risk advantage. Here the noise acts only in the observer comparison. The rollback experiment retains its exact bin. An altered binning channel needs a fresh fibre count.

**NO_FORCED_LINK.** These are conditional algebraic and discrete results. They do not establish correct learned extraction, semantic accuracy, quality at scale, training convergence, physical reversibility, energy consumption or device throughput. Exact modular arithmetic and rational matrix evaluation specify a reproducible reference.

A deployed kernel must independently satisfy the arithmetic, ordering and fault assumptions. Neither a sparse graph nor a rotation supplies this evidence.

## 8. Source guide and reproducibility

Section identifiers below refer to the supplied research notes. The offset read, binary budget interval and polynomial elimination in §§2 to 5 are derived here. The notes supply the following ingredients.

| Key | Research note | Relevant result |
|---|---|---|
| [G] | *Exact graph state for late queries and noisy cycle observations* | §§2, 4, 7 on typed walks, cycle correction and ordered commits |
| [D] | *Depth, conditional deconvolution and safe expansion* | §§1.1 to 1.3 on simultaneous steps and the two Stein forms, §§3.1 to 3.4 on observation and coding |
| [H] | *Equilibrium-Graph Hybrid Architecture* | §1 on protected transactions, §§3.1 to 3.3 on projection, strict stability and remaining time |
| [R] | *Conservation, rollback and checked proposals for weak combinatory graphs* | §1 on the three port counts and §2, Theorem 2b on finite observation fibres |
| [F] | *Rotation, equilibrium and a falsifiable conservation gate* | Theorem 1 on the Cayley chart, Woodbury identity and projected gradient, Theorem 2 on fixed metrics |
| [E] | *Expansion Non-Normal Ratchet Theory*, accompanying note to [D] | §§2, 4, 6 on exact powers, the strict ceiling and the two traps |

The [exact verifier](verify_ai_inference_monograph.py) reconstructs finite cases, the table and polynomial certificates. The [independent verifier](verify_ai_inference_monograph_independent.py) checks the results separately. The [structural review](RECURSIVE_WHY_PEEL_AI_MONOGRAPH.md) records which assumptions carry each implication.

The proofs above supply the quantifiers over arbitrary depth, real parameters and all dwells.
