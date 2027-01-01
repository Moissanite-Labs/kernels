# Adversarial audit of the deterministic inference envelope

## Finding

The equivalence holds for the stated frozen, simultaneous update and the specified observation. The numerical state can lose resolution while a protected record keeps the original recoverable. The coupling is quantitative. For the 640-bit example, the stored rank requires $S\ge 1/3$ and strict birth requires $S<3/4$. The unit budget on the **scaled** dynamics imposes $S\le13/56$.

Those three demands cannot hold together. With the same rate and a two-sided budget of two, the whole interval $[1/3,1/2]$ passes. The proof does not identify $1/2$ as the greatest feasible shear.

## Source checks

All 39 entries in the five supplied manifests and all nine entries in the expansion manifest linked from the depth notes matched their checksums. The keys below follow the monograph's source guide. Line numbers refer to the research notes in those manifests.

| Source and locations | What the citation supports | Restriction checked |
|---|---|---|
| [G] §§2, 4, 7, lines 31 to 47, 77 to 99, 160 to 196 | Stamped partial functions, signed cycle sums, common lane offsets, ordered commits | A matching endpoint can hide a different trace. The error budget is on the aggregate for each tested cycle. Open paths retain gauge ambiguity. |
| [H] §1, lines 132 to 153 | The unrestricted 629-bit page, private correction, veto, fixed controls and a clean undo slot | A good source is needed for retry. A reverse read needs its controls. A decoder can discard information. |
| [R] §1 and Theorem 2b, lines 19 to 36, 154 to 178 | The identity rule uses one argument once. Maximum fibre size determines the common extra width. | The retained observation includes every usable distinction. The site can be hidden even with zero port counts. |
| [F] Theorem 1, lines 9 to 36 and 40 to 57 | Cayley rotation, reduced inverse, projected gradient and ordered composition | The frame is fixed. A matrix derivative can have zero loss pairing. A rotation interleaved with arbitrary shears need not preserve their powers. |
| [F] Theorem 2, lines 63 to 81 and 126 to 132 | Fixed metric, triangular contact, conditional risk of the scalar inverse | Transposition preserves Euclidean singular values. A favourable risk comparison does not certify the gain cap. |
| [D] §§1.1 to 1.3, lines 15 to 37 and 41 to 91 | Simultaneous layer map, frozen powers, two discounted forms, nonnegative bands | Both forms use one constant over all depths and discounts. The separate switching result needs its own hypotheses. |
| [D] §§3.1 to 3.4, lines 132 to 175 and 189 to 201 | Conditional moments, comparison with graph only and raw readings, composed gain, coding of a completed summary | A protected summary need not determine discarded history. The completed summary and the unrestricted page have different alphabets. |
| [H] §§3.1 to 3.3, lines 404 to 457, 461 to 520 and 524 to 574 | Matched old transition, detached one-way update, strict block guard and remaining relaxation | Closing the new readout also requires matched controls, clocks and vetoes. A time-dependent schedule has ordered products and may have a forcing term. |
| [E] §§2, 4, 6, lines 49 to 82, 98 to 108 and 160 to 191 | Triangular powers, exact defect, frozen old channel and late transfer | The positive transfer window needs positive retentions and shear. At zero shear the power identity follows directly by multiplication without division by shear. |

The offset projection, unrestricted length formula, joint feasibility interval, prescribed-budget polynomial and offset recovery window are derived in the monograph. The source notes supply ingredients. The derivations also passed separate checks.

## Attempts to break the equivalence

### Change the observation

For each fixed route there are $NM$ possible originals. The retained bin is reliable, either carried in a field wide enough for its range or stored separately. Metadata has no additional resolving power within a bin. A retained analogue coordinate, varying private length or readable previous output would require a new count.

The old and new arrays each have dimension $Ld$. The lower shift acts on layer indices, the triangular cell on two channels and the shared orthogonal map on features. These actions give the stated binomial expansion. Projecting onto the transported unit vector removes exactly the common feature factor. Projecting onto the original axis can produce a different bin.

For $k\le h$ the shear cannot yet reach the selected site. The same zero-gain case covers a blocked path.

For positive gain the first bin contains precisely the integers $0\le j<\min(N,1/\beta)$. No translated half-open interval of the same length contains more. Each integer represents $M$ histories. Dividing the available labels into groups of $M$ gives $D=\lfloor 2^W/M\rfloor$. If $D=0$ even one amplitude fails. If $D\ge N$ every amplitude fits. Otherwise the boundary $\beta=1/D$ is included.

When $\beta=0$, all $NM$ originals collide. Rank followed by replay proves sufficiency in each feasible case.

### Change the fault contract

The field code and the binary page have different distances. Third differences annihilate the five quadratic samples. The two resulting check rows have pairwise independent columns over the stated field. A single aggregate error is located and corrected. The packet $(0,0,2,6,0)$ lies two changes from zero and one from the samples of $(i-1)(i-2)$. Its decoded intercept is two.

There is no general double rejection for these probes.

Binary correction with double rejection forces distance four. Puncturing leaves disjoint balls of size $n$ in $n-1$ bits. The independent count of non-power-of-two columns between 1 and $n-1$ attains the resulting whole-bit bound, including at powers of two. Subtracting the reserved field is valid for the unrestricted fixed-field service. A specially compressed joint alphabet would change this optimisation.

### Change the metric or the quantifiers

For the birth block, completing the square in the new coordinate gives residual coefficient $1-r_o^2-S^2/(1-r_n^2)$ with positive pivot $1-r_n^2$. The feature rotation preserves this Euclidean calculation. For a general new block $D_n$ the corresponding inverse acts on its output space and uses $I-D_nD_n^\top$. Reversing that order can pass an expanding map.

The independent check reproduces the excess $15/112$ in [H]. No change of metric is used.

For $Z=T_L/a$, power boundedness with constant $K$ gives both discounted sums with budget $K^2$. Splitting the bilinear form for $Z^m$ at every cut and taking $q=m/(m+1)$ gives the converse bound $2C$ for positive $m$. The identity covers zero dwell. These conversions need no dimension factor.

Componentwise majorisation by the two-channel matrix $J$ uses nonnegative coefficients. For the transpose the comparison is with $J^\top$. Flat profiles of length $L$ attain each lower bound in the limit. For a sum through dwell $m$, at most $m$ boundary sites are lost at every term. Taking depth to infinity first and then increasing the truncation justifies both energy suprema.

A repeated unit retention with nonzero scaled shear creates linear growth. Distinct retentions at the boundary instead give a bounded divided difference for fixed parameters. Uniformity over infinitely many routes still needs a common bound.

Both triangular Stein equations were solved entry by entry. For the two-channel reduction the characteristic polynomials agree. With the notation of equation (5), the determinant of either budget defect multiplied by $A_q B_q D_q^2$ gives exactly $\Phi_C(q)$. All cleared factors are positive in the open discount interval. A zero lower pivot of the forward defect forces $C=v=1$ and then $s=0$.

The closed test survives contact. The small-discount limit at $C=1$ yields the unit cap on $J$. An unscaled one-step cap would give a different design interval.

### Check the numerical claims

| Shear | Gain | Maximum fibre | Rank bits | Minimum page length | Birth determinant |
|---:|---:|---:|---:|---:|---:|
| $1/8$ | $3/32$ | 22 | 5 | 642 | $35/64$ |
| $1/4$ | $3/16$ | 12 | 4 | 641 | $1/2$ |
| $1/3$ | $1/4$ | 8 | 3 | 640 | $65/144$ |
| $1/2$ | $3/8$ | 6 | 3 | 640 | $5/16$ |

The page calculation reserves 626 bits. Four bin bits suffice for every row. Exact interpolation from the forward Gram solution recovered the quartic and both transformed polynomials. Their degree bound follows from clearing the displayed determinant. Both transformed coefficient lists agree with §5 and are strictly positive, including the shared boundary value $30022281$.

This supplies a sign certificate over the full interval.

At $S=1/3$ the computed gains at dwells 2 through 5 are $1/6,1/4,1/4,5/24$. The identity $\Delta_t^2-\Delta_{t-1}\Delta_{t+1}=(r_or_n)^{t-1}$ makes successive positive gain ratios nonincreasing, giving exactly the window $\{3,4\}$. Separately, the two remaining rate products are $7/8$ and $1/4$. Neither product gives the forced response to unequal old trajectories.

The observer check integrates a centred three-point noise law against two equiprobable unit signals. The inverse ties the raw reader at variance $1/12$. Propagating the target and reading before the floor gives disturbance gain $2\beta$, equal to $1/2$ in row three and $3/4$ in row four. The deterministic rollback theorem does not cover this noisy observation.

## Minimal failures

1. **History.** The two trees in §6.1 reduce to the same application at different sites. A singleton cannot collide. One extra bit is necessary and sufficient. The cell passes even the scaled unit test. Exhausting all binary pairs up to length four after translation leaves only the complementary length-four pair at distance four. A triple substitution is the earliest accepted wrong result for that decoder.

2. **Depth.** One layer has no interlayer edge. At two layers and one tick the old projection alone has squared gain $5/4$ and the full gain squared is $21/16$. The birth determinant remains $1/2$. The entire family fails by the old-column bound $(3/2)^{L-1}/\sqrt L$. One finite excess alone would not establish this.

3. **Birth.** A one-dimensional real map is normal. With two scalar channels the vector $(2,1)$ attains equality at $S=3/4$. At $S=1$ the first unit vector expands to squared norm $5/4$. For both cases $b=0$ and the scaled off-diagonal is bounded by $S/(a-1/2)$ since $m t^{m-1}\le\sum_{i=0}^{m-1}t^i$ for $t=4/7$. Thus the depth requirement with some finite allowance survives.

   In the last two examples a protected bit for two inputs suffices regardless of the bin.

## Independent execution

The standalone verifier was written from the mathematics without importing or reading the primary implementation. It evolves feature vectors directly, groups actual outputs, solves triangular recurrences, tests symmetric matrices through characteristic coefficients and interpolates the polynomial certificates. It checks every single position and all 204,480 distinct pairs by linearity of the page syndrome.

Each mode ran with only the independent file in a fresh directory. All modes used isolated execution and disabled bytecode writing. One mode enabled optimisation, and another treated warnings as errors.

Each run returned zero, wrote 380 identical bytes to standard output, wrote zero bytes to standard error and created no cache or other file. The output SHA-256 is

~~~text
7dc23438ed8188b627ff743683cf94cb8cfdfbc8cdf21032e05d9dbb1159893b
~~~

In separate in-memory trials the checks rejected all twelve changes. These changed the rotation sign, cycle syndrome, parity bit, interlayer source, read axis, width endpoint, rounding rule, determinant weight, transpose, birth strictness, risk tie and route provenance. The finite tests complement the arguments for all depths and discounts.

**NO_FORCED_LINK.** Logical recovery depends on the specified original, observation and reliable controls. It gives no guarantee of factual accuracy, learned routing quality, physical reversibility, device performance or large-scale training behaviour.
