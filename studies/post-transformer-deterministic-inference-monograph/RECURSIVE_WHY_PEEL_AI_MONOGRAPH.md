# Why contraction sets a price on rollback

## Structural review

The [monograph](POST_TRANSFORMER_DETERMINISTIC_INFERENCE_MONOGRAPH.md) asks when a checked route, a numerical step and an undo record can coexist. Trace the requirement backwards from a failed recovery. At each stage T1 identifies an observable, T2 changes representation, T3 changes a single premise, and T4 states the strongest conclusion left standing. Source keys follow §8 of the monograph.

## 1. Why can the same published answer need different histories?

**T1. Observable.** Both $I(a\,b)$ and $(I\,a)b$ give $a\,b$. The identity rule neither erases, copies nor exchanges an argument. Its site can still be hidden.

**T2. Representation.** Fix every surviving control, including the exact observation. Partition the originals by that observation. A rank within each fibre determines an inverse. The largest fibre determines a common width [R, Theorem 2b].

**T3. Falsification.** Keep the two terms and reveal the site. The collision disappears. Hide it again and reserve the only payload bit for unrelated metadata. The inverse fails with identical port counts.

**T4. Limit.** A rollback claim must name its original, observation and horizon. For a final observation count composite fibres. For every prefix repeat the count at that prefix. A total of local log sizes may overcharge a final inverse.

## 2. Why can a corrected graph still send the inverse to the wrong bin?

**T1. Observable.** A typed address and a cycle residual answer different questions. A clean residual can coexist with a stale destination. A corrected page can contain a valid but unauthorised command.

**T2. Representation.** Trace the ordered key and stamp sequence. In the separate consistency check, signed path subtraction cancels the lane offsets before interpolation [G, §4]. In the page, puncturing a distance-four code leaves disjoint balls of size $n$. The syndrome construction attains $n-1-\lceil\log_2 n\rceil$ unrestricted data bits [H, §1 and monograph §3.2].

**T3. Falsification.** Retain the earlier snapshot for a later write in §5. The route changes the gain from $3/8$ back to $1/4$. For $j=7$ this changes the bin from two to one. On the binary page, three changes to $0000$ can mimic a single change to $1111$. In the field code, two changed lanes can already mimic one error on a different quadratic.

**T4. Limit.** Require stable controls and fresh codewords. The field budget is on a whole tested cycle. The binary double-error guarantee is an erasure. The theorem makes no availability promise after rejection.

## 3. Why does a storage limit impose a minimum shear?

**T1. Observable.** Lowering $S$ can increase a collision count while improving every norm bound. The observed object is a single bin of a projected power.

**T2. Representation.** Select the $h$ shift positions among $k$ ticks. The remaining ticks supply the divided difference $\Delta_{k-h}$ of the retentions. The common feature rotation cancels in the transported read axis. The first bin of $\lfloor S F_{kh} j\rfloor$ attains the largest occupancy. For $1\le D=\lfloor 2^W/M\rfloor<N$ the exact recovery threshold is $D S F_{kh}\ge1$.

**T3. Falsification.** At $h=1,k=3$ keep 626 metadata bits, 640 page bits and two histories per amplitude. Changing $S=1/3$ to $1/4$ raises the peak from eight to twelve. A three-bit rank fails even with perfect channel delivery. Dropping the binomial path count also changes the predicted occupancy.

**T4. Limit.** This lower bound needs the specific observation. A retained exact amplitude, a different read axis or intermediate rounding changes the partition. No universal rate of information loss follows from norm contraction alone.

## 4. Why do two local margins leave a depth question?

**T1. Observable.** The old state can remain in the current layer while a copy also moves to its successor. A serial multiplication of isolated layer gains omits that copy.

**T2. Representation.** Apply the forward and transpose energy sums to $T_L/a$. Cutting a power at every tick controls its bilinear form [D, §1.2]. For the nonnegative band, collect channel norms to obtain a two-dimensional upper bound. Long constant profiles attain the bound for each finite truncation. Take the depth limit first.

**T3. Falsification.** Increase just $b$ to one in §6.2. The local determinant remains $1/2$. A first-step excess is evidence of one-step gain. The binomial column growing at least as $(3/2)^{L-1}/\sqrt L$ supplies the stronger failure of uniformity. At the scaled boundary $u=v=1$, inserting positive shear gives a term $ms$ at dwell $m$.

**T4. Limit.** One constant must work for both forms at every depth and discount. The quartic certificate covers a continuum by sign on two intervals. A grid alone cannot discharge that quantifier. Independent feature rotations or changing routes inside a dwell require a different composition argument.

## 5. Why can a settling stack fail on the day a channel is added?

**T1. Observable.** For $r_o=r_n=1/2$ the eigenvalues remain $1/2$ as shear increases. The input $(2,1)$ reaches unit gain at $S=3/4$.

**T2. Representation.** Eliminate the new coordinate in the Euclidean energy defect. The determinant is $(1-r_o^2)(1-r_n^2)-S^2$. Separately the common Cayley factor is orthogonal and its rank-reduced inverse is exact [F, Theorem 1]. The matrix gradient survives only through the projection $-2(G-G^\top)V$.

**T3. Falsification.** At $S=1,b=0$ a single unit input grows to squared norm $5/4$, yet the scaled off-diagonal decays like $m(4/7)^{m-1}$. Freezing the old block instead forces a unit diagonal and collapses the strict ceiling. Closing a latch while changing old normalisation can also change the old output.

**T4. Limit.** Strict local birth, matched old behaviour and exponential settling with a finite transient allowance are separate assertions. A unit bound on every scaled step would already imply the local bound and prevent this isolation.

## 6. Why can waiting longer destroy a successful inverse?

**T1. Observable.** The threshold is met at ticks three and four and missed on either side in the third row of §5.

**T2. Representation.** The gain is a product of a binomial coefficient and a two-retention divided difference. Each has nonincreasing ratios on its positive range. Their product eventually decays, making the threshold set an interval.

**T3. Falsification.** Advancing one tick from four to five reduces gain from $1/4$ to $5/24$. Separately a late schedule with rates $1/8,0$ leaves $7/8$ of a homogeneous deficit, compared with $1/4$ for two half-rate steps [H, §3.3]. In the conditional observer, improved mean risk can persist while a projected gain cap excludes the inverse.

**T4. Limit.** A frozen read window and a changing training schedule have different dynamics. Conditional risk needs its own moments. Neither follows from a correct binary page.

## Decision boundary

* **Certified results.** The fixed-field code, composite fibre rank, explicit threshold, birth determinant, depth equivalence and prescribed-budget polynomial hold under the declared hypotheses.

* **Unsupported substitutions.** Replacing a trace by an endpoint, a composite fibre by port counts, a singular value by an eigenvalue, or all discounts by a sample falls outside those results.

* **Open questions.** Learned semantics, empirical quality, energy, device speed and error rates outside the stated channels remain open. **NO_FORCED_LINK** applies to these areas.
