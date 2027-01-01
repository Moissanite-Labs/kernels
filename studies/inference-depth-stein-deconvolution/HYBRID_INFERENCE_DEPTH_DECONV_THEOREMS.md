# Depth, conditional deconvolution and safe expansion

All state spaces here are finite dimensional. We use Euclidean norms, adjoint $*$, Frobenius norm $\|\cdot\|_F$ and squared error. A strict contraction has $\|T\|_2<1$. A ceiling permits equality. The proofs allow real coefficients. The discrete tests use rational inputs, integer comparisons and exact fractions.

The analytic statements below are proved separately from the [finite regression checks](verify_inference_depth_deconv.py).

| Question | Sharp decision | Scope |
|---|---|---|
| Uniform depth and dwell gain | Both discounted Stein solutions obey the same normalized bound | Arbitrary coupled stacks, all depths and integer dwells |
| Scalar nearest-neighbor coupling | $\lvert r\rvert+\lvert b\rvert\le1$ | Uniform over all chain lengths, including the critical line |
| Symmetric lift | Gain is the planar gain to power $L-1$ | Induced tensor metric and specified link weights |
| Reverse a medium | Lower conditional risk **and** pass the downstream gain cap | Fixed estimator, target, noise law and metric |
| Perturb an update | Distance to the norm boundary inside the allowed error space | Unrestricted contraction radius $1-\sigma_{\max}$, unrestricted exact output protection usually has radius zero |

## 1. What composes across depth?

At a time step, layer $i$ keeps a state $x_i$ and updates it by

$$
 x_i^+=A_i x_i+\sum_{j<i}B_{ij}x_j,\qquad T_L=(T_{ij}),\quad T_{ii}=A_i,\ T_{ij}=B_{ij}\ (j<i).
$$

Blocks outside the chosen lower band vanish. An instantaneous triangular solve $x^+=Bx^++Dx$ is also covered by using its actual map $(I-B)^{-1}D$. A dwell $k$ of a frozen stack gives $T_L^k$, including $k=0$. The desired constant is independent of **both** $L$ and $k$. Include all admitted parameter choices in the same supremum. This is homogeneous transient gain.

A uniform settling time is a stronger demand, treated below. Forced inputs need their own transfer bound.

In the expansion blocks write $A_i=\left(\begin{smallmatrix}r_o&0\\S&r_n\end{smallmatrix}\right)$. Here $r_o=1-\alpha_o h_o,\ r_n=1-\alpha_n h_n$ can represent differential update rates in a linear relaxation model. The coupling can be active already at birth.

If each cross-layer block also has zero old-from-new component, regrouping all old coordinates first gives a block lower triangular map. Composition preserves the zero. To preserve the old output one must also keep the old map and old readout unchanged at birth. Section 4 gives the readout test. No ordering of the two rates alone certifies depth.

### 1.1 Finite Schur test

For an appended block $T=\left(\begin{smallmatrix}A&0\\ B&D\end{smallmatrix}\right)$, $A$ is the entire preceding stack and $B$ includes **all** incoming edges. For $\gamma>0$,

$$
 \|T\|_2<\gamma\quad\Longleftrightarrow\quad
 \gamma^2 I-D^*D\succ0,\qquad
 \gamma^2 I-A^*A-\gamma^2 B^*(\gamma^2 I-DD^*)^{-1} B\succ0 .
$$

Indeed eliminate the last coordinate in $\gamma^2 I-T^*T$ and use $I+D(\gamma^2 I-D^*D)^{-1}D^*=\gamma^2(\gamma^2 I-DD^*)^{-1}$. For a closed cap, test the full defect for positive semidefiniteness. A zero diagonal pivot requires its entire residual row to vanish by the two-coordinate minors. Delete that row and column, or eliminate a positive pivot and continue.

This proves the test also at contacts. Applied at $\gamma=1$ to the scalar two-block case it gives $|r_o|,|r_n|<1$ and

$$
 S^2<(1-r_o^2)(1-r_n^2).
$$

For a particular dwell apply the same test to the actual power. Its bottom-left block is $\sum_{j=0}^{k-1}D^j B A^{k-1-j}$ by induction. Ordered path sums can cancel. Strict one-step safety is sufficient for a unit ceiling at all dwells and closed one-step safety is necessary and sufficient for that ceiling. A larger constant allows transient gain.

For fixed finite $L$ with every diagonal block spectrally inside the unit disk, the full spectrum is inside by triangularity. Powers tend to zero by the finite Jordan expansion. Thus for rational inputs find a $p\ge1$ with $\|T^p\|\le1$ by the closed test. The exact maximum over all dwells occurs among $0,\ldots,p-1$ since $k=mp+j$ gives $\|T^k\|\le\|T^j\|$.

This stopping rule alone gives no depth-independent bound.

### 1.2 Theorem A · a necessary and sufficient uniform test

For every stack $T=T_L$ and every rational $0<q<1$, solve the two linear systems

$$
 P=I+qT^*PT,\qquad Q=I+qTQT^* .
$$

**Uniform boundedness** $\sup_{L,k}\|T_L^k\|<\infty$ holds iff there is one finite $C$ such that both positive definite solutions exist throughout and

$$
 (1-q)P\preceq C I,\qquad (1-q)Q\preceq C I .
$$

The same scalar works for all stack choices. These are exact tests on the coupling matrices and do not require searching for a common quadratic norm. A family with arbitrary depth dependence still carries a quantifier over $L$.

**Proof.** If all powers have norm at most $K$, geometric summation of $(T^j)^*T^j$ and $T^j(T^j)^*$ with weights $q^j$ gives the solutions with $C=K^2$. Iteration on a difference of solutions proves uniqueness. Conversely, a positive solution for all such $q$ gives $\rho(T)\le1$ by testing on an eigenvector and letting $q$ increase to one.

The solutions for each $q$ are unique since the discounted powers decay. Their partial sums through any $n$ are bounded by the solutions, by iteration and positivity. For unit vectors $x,y$, each of the $n+1$ inner products $\langle T^j x,(T^*)^{n-j}y\rangle$ equals $\langle T^n x,y\rangle$. Weight the first vector by $q^{j/2}$ and the second by $q^{(n-j)/2}$.

Cauchy-Schwarz gives

$$
 (n+1)q^{n/2}|\langle T^n x,y\rangle|\le C/(1-q).
$$

Take $q=n/(n+1)$ for $n\ge1$. The binomial bound $(1+1/n)^n\le\sum_{j=0}^n1/j!<4$ gives $\|T^n\|\le2C$. At $n=0$ the gain is one. The constants are dimension independent. This is an equivalence for boundedness, not a claim that $2C$ is the optimal gain.

**Switching, serial expansion and settling.** For a word $T_1,\ldots,T_n$ of compatible maps let $U_j=T_j\cdots T_1$ and $V_i=T_n\cdots T_{n-i+1}$, with empty products the appropriate identities. Replace $P,Q$ by $\sum_{j=0}^n q^j U_j^*U_j$ and $\sum_{i=0}^n q^i V_i V_i^*$.

For a family closed under contiguous subwords the two normalized bounds are again equivalent to uniform boundedness of all admissible products. Necessity uses bounded prefixes and suffixes. Sufficiency uses $V_{n-j}U_j=U_n$ in the same proof. This covers time-varying melting, dimension increases and inserted coupling maps.

A direct serial product of strict contractions in compatible Euclidean metrics always has norm at most their product of norms. The requested explosion with **only** such factors is impossible.

For a subword-closed family, a uniform ceiling together with gain $\le b<1$ at one common positive length $p$ gives gain $\le K b^{\lfloor k/p\rfloor}$ by grouping. Define uniform settling here to require **both** a uniform transient ceiling and uniform convergence to zero.

Uniform convergence supplies such a $p$, so settling in this sense is equivalent to a uniform exponential estimate. With a uniform one-step bound, convergence alone suffices since finite prefixes are then bounded. Without it, $T_L=L E_{21}$ padded by zeros for $L\ge2$ vanishes after two steps yet has gain $L$ at step one.

Equivalently apply the preceding boundedness test to every step divided by some fixed rational $0<a<1$. The example $T_L=(1-1/(L+1))I$ has unit ceiling and no uniform settling. For a fixed dwell target $\epsilon$ one can instead test the actual word defects against $\epsilon^2 I$.

### 1.3 Homogeneous block bands and minimal failures

Let $N_L e_j=e_{j+1}$ with the last vector sent to zero. For fixed block width and finite band set

$$
 T_L=\sum_{j=0}^d N_L^j\otimes B_j,\qquad F(z)=\sum_{j=0}^d z^j B_j .
$$

For every integer $k\ge0$,

$$
 \sup_L\|T_L^k\|=\max_{|z|=1}\|F(z)^k\|.
$$

Identify an input with the coefficients of a vector polynomial of degree below $L$. Each step multiplies by $F$ modulo $z^L$, hence no discarded coefficient can return. Integrating squared norm around the circle kills the mixed monomials and gives the coefficient energy, proving the upper bound.

For the reverse bound load slots $j=0,\ldots,L-1$ with $z^{-j}v$ for a unit vector $v$. All slots $j\ge dk$ return $z^{-j}F(z)^k v$. Let $L$ grow at fixed $k$. Real matrices have the same norm on complexification by separating real and imaginary parts.

Thus Theorem A can be run on fixed-size $F(z)$ with a single $C$ for all phases. Rational unit-circle points from $((1-t^2),2t)/(1+t^2)$ are dense. Testing those points suffices because the resulting bound on each finite power extends by continuity. Complex rational entries can be represented as real pairs.

Equivalently the test with all real phases, all $0<q<1$ and positive solutions is a fixed-size system of quantified polynomial equalities and inequalities. No finite phase grid certifies it in general.

**Scalar sharp threshold.** For $T_L=rI+bN_L$ the uniform criterion is $|r|+|b|\le1$, and uniform settling requires strict inequality. A violation already gives

$$
 \|T_L^{L-1}e_1\|_2\ \ge\ (|r|+|b|)^{L-1}/\sqrt L
$$

by the binomial column and the relation between its one- and two-norms. For any fixed $1<c<|r|+|b|$ this eventually exceeds $c^{L-1}$. For $|r|<1$ it is transient at each fixed depth.

* One link suffices. At $r=1/2,b=1$ two scalar layers are individually strict and the first column has squared length $5/4$. One scalar layer alone cannot do this.

* Even overlapping adjacent certificates fail. At $r=1/2,b=2/3$ every adjacent pair has $4/9<9/16$. At depth three $(1,1,0)$ goes to $(1/2,7/6,2/3)$ of squared norm $74/36>2$. This is minimal for the adjacent-pair failure. All eigenvalues remain $1/2$. The lower bound grows as $(7/6)^{L-1}/\sqrt L$. Replacing just $b$ by $1/2$ gives the unit ceiling.

  At depth three the normalized forward Stein matrix passes the unit cap at $q=2/3$ and fails at $q=1/3$.

* Without a uniform spectral gap there is a third possibility. $I+N_2$ has linear dwell growth. Even with strict scalar diagonal blocks, $T_L=(1-1/L)I_2+N_2$ for $L\ge2$ has peak of order $L$ by the lower entry $k(1-1/L)^{k-1}$, bounded above by $\sum_{j\ge0}(1-1/L)^j=L$ and below at $k=L$ by $L/4$. Pad with zero coordinates to depth $L$.

  Excluding exponential growth alone does not prove a constant ceiling.

**Elastic blocks.** Take fixed $A=\left(\begin{smallmatrix}r_o&0\\S&r_n\end{smallmatrix}\right)$ and $B_1=bI$. For real retentions the uniform criterion is

$$
 \max(|r_o|,|r_n|)+|b|\le1
$$

with one exclusion at equality when $r_o=r_n$ and $S\ne0$. The diagonal channels supply necessity. Distinct retentions have a fixed diagonalizing basis for every $A+bzI$. With equal retentions the extra entry is $k S(r_o+bz)^{k-1}$, bounded inside the threshold and unbounded at a maximizing phase on it. A varying eigenbasis needs a fresh uniform test.

For nonnegative retentions, constant $b\ge0$ and either sign of $S$, the **unit** ceiling is precisely $\|A+bI\|\le1$ by entrywise absolute majorization after changing the sign of one coordinate if needed, with equality of the supremum at $z=1$. For $(r_o,r_n,S)=(3/5,2/5,1/5)$ both two-layer stacks with $b=1/5$ and $1/2$ are strict. The former has a uniform unit ceiling.

The latter grows at least as $(11/10)^{L-1}/\sqrt L$ on its old channel. Birth isolation survives both choices.

## 2. Symmetric-power ceiling

Let $m=L-1\ge1$. Use the symmetric tensors of degree $m$ on the plane, with the metric inherited from the full tensor space. Write $\mathcal S_m(B)$ for the restriction of $B^{\otimes m}$. For any planar product $B$, including an ordered product of different dwell maps,

$$
 \mathcal S_m(B_2 B_1)=\mathcal S_m(B_2)\mathcal S_m(B_1),\qquad
 \|\mathcal S_m(B)\|=\|B\|^m .
$$

Tensor products preserve multiplication and the symmetric subspace. Singular value decomposition bounds the norm from above and a tensor $v^{\otimes m}$ of a maximizing right singular vector attains it. Without square roots use the sum of all distinct words with $j$ second coordinates as basis vector $j$.

Its squared length is $\binom mj$, so the exact defect at cap $K$ is $K^2 W-\mathcal S_m(B)^*W\mathcal S_m(B)$ for $W=\operatorname{diag}\binom mj$.

For a fixed base family used at all degrees, uniformity over degree and dwell is therefore exactly planar nonexpansiveness at **every** permitted dwell. A single strict gain recurs exponentially. For degree-dependent bases let $g_m$ be the supremum of planar gain over allowed dwells and products. The criterion becomes $\sup_m m\log\max(1,g_m)<\infty$.

For example $g_m=1+1/m$ stays within a constant after lifting. The identity does not apply to arbitrary link weights or to the unweighted norm in the word-sum basis.

### Arithmetic rates and the adjacent comparison

Use upper triangular notation in this subsection, equivalent to reversing the coordinate order. Let $a_j=a+jd$ for $0\le j\le m$, $a,d>0$, $c=a_m$, and time $t>0$. Put

$$
 U=I+(s/\sqrt m)E_{12},\quad D=\operatorname{diag}(u,v)
 =\operatorname{diag}(e^{-at/m},e^{-ct/m}),\qquad B=U^{-1}DUD .
$$

The lifted damping entries are $u^{m-j}v^j=e^{-a_jt}$. In the orthonormal basis the lifted shear is the exponential of a strictly upper bidiagonal generator with links $s w_j$, $w_j^2=(j+1)(m-j)/m$. Indeed differentiate the tensor action, replacing one second coordinate by the first, then normalize by the two binomial lengths.

Exponentiating follows by commuting the actions on different factors. This normalization fixes the outermost links at $s$. For $m>2$ a constant-link exponential generally differs.

At fixed time the planar diagonal is $(u^2,v^2)$ and the off-diagonal is $(s/\sqrt m)v(u-v)$. Thus the full lift is nonexpansive iff

$$
 s^2\le m\,\frac{(1-u^4)(1-v^4)}{v^2(u-v)^2}.
$$

For ascending rates $p<q$ the analogous planar ratio at $u=e^{-pt},v=e^{-qt}$ has infimum $16pq/(q-p)^2$. To see this, write the ratio as $e^{(q-p)t}\sinh(2pt)\sinh(2qt)/\sinh^2((q-p)t/2)$. Its log derivative equals $q-p+f(2p)+f(2q)-2f((q-p)/2)$ with $f(x)=x\coth(xt)$.

This function is increasing and convex for $x>0$ since $\sinh(xt)\cosh(xt)>xt$ and $f''(x)=2t(xt\coth(xt)-1)/\sinh^2(xt)>0$. The infimum follows by the limit at zero. Hence the continuous all-time thresholds satisfy

$$
 S_L^2=\frac{16ac}{m d^2},\qquad
 S_{\rm adj}^2=\min_{0\le j<m}\frac{16a_j a_{j+1}}{d^2 w_j^2},\qquad
 \frac{S_L^2}{S_{\rm adj}^2}=\max_j
 \frac{a}{a_j}\frac{m-j}{m}\frac{(j+1)c}{m a_{j+1}} .
$$

Every factor is at most one, and their product is strictly below one for $m>1$ since $m a_{j+1}-(j+1)c=(m-j-1)a$. The adjacent tests use the same links and their two-coordinate damping pairs. At $(64,81,98)$ the ceilings are $224/17$ and $288/17$, recovering $7/9$. For integer dwells take the infimum on the actual sample set.

Changing the rate order can move the worst dwell away from zero.

## 3. Schur-Wiener-graph deconvolution

### 3.1 Information available to the observer

At event $t$ let $g_t$ be an exact graph record, $x_t$ the finite-dimensional signal and $y_t=Hx_t+\eta_t$ the observation. The effective $H=H_{\rm det} M H_{\rm src}$ can include source encoding, a medium with shear and dispersion, and a detector. A complex phase is a two-real-coordinate rotation.

All the following comparisons condition on an accepted graph state $g$ with supplied moments, suppressing $t$. If graph decoding rejects, abstain from the graph-dependent calculation. A specified fallback has its own risk.

Let $\mu_g=E[x\mid g]$, $s=x-\mu_g$, $z=y-E[y\mid g]$. For centered, conditionally uncorrelated signal and corruption, $z=Hs+\eta$ after centering the noise. Put $\Sigma=E[ss^*\mid g]$, $N=E[\eta\eta^*\mid g]$. Fix the target map $D$ independently of the detector. Compare affine estimates

$$
 \widehat{Dx}=D\mu_g+Kz .
$$

All candidates get the same graph information. Graph only uses $K=0$. A declared raw decoder uses $K_0$, often $I$ on a matched lane. A proposed inverse uses $K_1$, for example $D\widehat H^{-1}$ if square and invertible. In the noiseless case some linear inverse for the target exists iff $\ker H\subseteq\ker D$ on the signal subspace.

Necessity follows from a collision and sufficiency by defining $Hs\mapsto Ds$ on the range and extending. One may restrict to the span of conditional signal variations.

### 3.2 Theorem B · exact comparison and a hard gain cap

Use $V=E[zz^*\mid g]$, $C=E[Ds z^*\mid g]$ and $G=D\Sigma D^*$. In the uncorrelated model $V=H\Sigma H^*+N$, $C=D\Sigma H^*$. The conditional error covariance and risk are

$$
 E_K=G-KC^*-CK^*+KVK^*,\qquad R_K=\operatorname{tr}E_K .
$$

A Wiener map solves $K_*V=C$. When $V$ is singular, $v\in\ker V$ implies $v^*z=0$ almost surely, hence $Cv=0$. The equations remain consistent. Use rational elimination with free entries chosen consistently. Completing the square gives

$$
 E_K=G-K_*C^*+(K-K_*)V(K-K_*)^* .
$$

The difference $G-K_*C^*$ is the positive semidefinite Schur complement on the supported observation space, being the error covariance at $K_*$. This proves optimality among these affine maps, also for correlated noise if the actual cross moments are used. Different solutions agree almost surely. They can have different worst-case gains off support.

Fix a channel error set $\{\eta=Bw:\|w\|\le1\}$ and allowable output error $\Gamma\ge0$. The set may bound additional disturbances or the support of the centered corruption. For a per-unit sensitivity take $B=I$. **Strictly lower conditional mean squared error than every specified competitor $J$ and compliance with the hard cap** are together equivalent to

$$
 \boxed{\ \operatorname{tr}\!\left((J-K_*)V(J-K_*)^*-(K_1-K_*)V(K_1-K_*)^*\right)>0
 \quad\text{for every }J,\qquad
 \Gamma^2 I-B^*K_1^* K_1 B\succeq0\ } .
$$

The first inequalities subtract risks. The second is the quadratic form test for the worst allowed additive perturbation. Use rational data and squared caps for exact decisions. For a box one can instead check its vertices by convexity of squared norm.

If policy requires no more amplification than raw **for each perturbation**, use $B^*(J^*J-K_1^*K_1)B\succeq0$ for that comparator. Lower average risk alone gives neither guarantee. If the uncapped Wiener choice fails, another candidate must pass both tests. No claim of capped optimality follows from the unconstrained solution.

To certify a subsequent stack put its actual read map $P$ on the left of $D,K_1,J$ and check the resulting inequalities. For all allowed dwells require the cap throughout. A depth ceiling $K_{\rm depth}$ gives the sufficient bound $K_{\rm depth}\|K_1 B\|$.

Pre-token, attention and weight implementations of **fixed linear maps** agree only when their composed maps agree on the specified domain. A weight change producing $P K_1$ can implement that product. Moving the inverse past a noncommuting map, a data-dependent attention rule or a tokenizer needs a separate proof.

With estimated $\widehat H$, evaluate the risk at the true $H$ using the implemented candidate. If the centering used is $\widehat y_g$ instead of the true observation mean, add $\|K(E[y\mid g]-\widehat y_g)\|^2$ for an otherwise correct target mean. For a finite uncertainty list require the comparisons for each possibility.

For a polytope of $H$ with fixed moments and a fixed estimator, its worst risk is attained at a vertex by convexity of the squared affine error. A **difference** of two risks need not be convex. A bounded channel alone specifies no probability law or mean squared error crossover.

### 3.3 Sharp SNR and condition-number thresholds

Let $\Sigma=\sigma_s^2\Sigma_0$, $N=\sigma_\eta^2N_0$, $\sigma_\eta^2>0$, fixed shapes and conditionally uncorrelated centered errors. Define $\theta=\sigma_s^2/\sigma_\eta^2$, the input variance ratio in this normalization. For fixed maps put

$$
 a_K=\operatorname{tr}((KH-D)\Sigma_0(KH-D)^*),\qquad
 b_K=\operatorname{tr}(K N_0 K^*) .
$$

By expansion $R_K/\sigma_\eta^2=\theta a_K+b_K$. The exact half-line for a win over $J$ is

$$
 \theta(a_J-a_{K_1})>b_{K_1}-b_J .
$$

A negative coefficient reverses the threshold when dividing. Zero leaves a pure noise comparison. Ties give no strict win. An SNR-dependent Wiener map must be evaluated at the specified SNR. For a population of graph states, average the conditional risks with their probabilities for an average-risk decision. A pointwise guarantee needs the comparison in each state.

**Isotropic residual example.** Let $D=I$, $\Sigma_0=N_0=I$, $H=M=\left(\begin{smallmatrix}1&0\\s&1\end{smallmatrix}\right)$ with $s\ne0$ and $K_0=I$. With $\kappa=\sigma_{\max}(M)/\sigma_{\min}(M)$, determinant one gives $\sigma_{\max}^2=\kappa$, $\sigma_{\min}^2=1/\kappa$ and $\kappa+1/\kappa=2+s^2$. Per unit noise variance,

| Estimator | Residual risk |
|---|---|
| Raw | $2+\theta s^2$ |
| Inverse | $2+s^2$ |
| Graph conditional mean alone | $2\theta$ |

Thus inversion beats raw iff $\theta>1$ and beats graph alone iff $\theta>(\kappa+1/\kappa)/2$. Its per-unit sensitivity is $\sqrt{\kappa}$, so include $\kappa\le\Gamma^2$. At $s=3/2$ these are the two thresholds $1,17/8$ and cap $\Gamma\ge2$. In the interval between them inversion improves on raw and **loses to the graph baseline**.

At fixed $\theta<1$ the excess over raw is $(1-\theta)s^2$. It grows without bound as $|s|$ increases. With $s=0$ inverse and raw always tie. At $s=3/2$ the Wiener estimate strictly improves on inversion at finite $\theta\ge0$, since $K=M^{-1}$ fails $KV=C$ when $N=I$.

**Why the crossover is conditional.** Left multiplication by the rotation $\left(\begin{smallmatrix}3&-4\\4&3\end{smallmatrix}\right)/5$ leaves both singular values fixed. For $s=3/2$ it changes $\|H-I\|_F^2$ from $9/4$ to $25/4$, so the raw tie moves to $9/25$. At $\theta=1/2$ the decisions are opposite. Also $H=I/100$ has condition number one and inverse gain $100$.

If a shear fitted at $3/2$ is really $1/2$, at $\theta=4$ the fitted inverse has risk $33/4$ and raw has risk $3$ whereas on the fitted medium the corresponding risks are $17/4$ and $11$. Neither conditioning alone nor a nominal estimate fixes the answer.

### 3.4 The discrete part of the theorem

Store exact stamped path increments modulo $p=65521$. A write appends the next authorized event and advances its clock. With that event and clock retained, truncation at the matching stamp undoes the write. This does not reconstruct discarded history from a compressed summary. For a strictly lower triangular predecessor matrix $A$, let $F=(I-A)^{-1}$ modulo $p$.

Increasing-row additions implement $F$ and decreasing-row subtractions undo it. For an immutable label vector $s$ and borrowed residues $x$, subtract $[Fx]_j$ from a separate answer register and undo the sweep. Translate by $s$, add $[F(x+s)]_j$ after the second forward sweep, then undo sweep and translation. The net permutation is

$$
 (x,y)\longmapsto(x,y+[Fs]_j).
$$

Linearity cancels the borrowed value. Negating $s$ inverts the read. Keep the quotient bit in $w=p f+x$ for every borrowed 16-bit word, rejoining at rest only. Disjoint registers, stable controls and exact modular arithmetic ensure scratch restoration and an answer-independent scratch trace.

For the boundary instance take 65,536 binary events, with initial preceding bit zero and an increment for each pair of successive ones, carrying the preceding bit across tiles. Pack counts for 62 tiles of width 1,056 and one of width 64 in radices $w+1$. The code protects this **completed** summary. The upper count $1057^{62}\cdot65<2^{629}$ gives 629 data bits.

Conversely, given incoming bit $x$ and desired count $0\le r<w$, place $r+1-x$ ones then zeros. The count is $r$ and the next tile can use the resulting carry. Adjacent differences of the boundary answers recover all counts since widths are below $p$. Thus there are at least $D_0=1056^{62}\cdot64$ distinguishable vectors.

Since $639D_0>2^{638}$, radius-one balls exclude length 638 for single correction. Correcting one and rejecting every double requires distance at least four, since distance three makes the two obligations conflict. Puncturing one coordinate would retain distance three, giving a lower bound of 640.

Use ten-bit check columns $1,\ldots,639$ with the powers of two reserved for checks. Set their bits to zero the XOR syndrome and append overall even parity with column zero. Odd parity identifies a single flip by its column, including zero. Reject an unavailable column. Even parity with nonzero syndrome rejects every pair since the columns are distinct.

Reject invalid payload ranges before use. The syndrome is independent of the transmitted codeword for a given error pattern. The verifier decodes all single and double corruptions of one codeword and reads every boundary with borrowed overflow words. Re-encoding a wrong label or an error outside the fault model has no such semantic guarantee.

Error correction itself is many-to-one. Reversibility applies to the controlled read and retained update, not to a decoder that erases the received word.

**Coupled decision.** Suppose an accepted graph answers $q$ exactly and the full target is $(q,s_1,s_2)$, with the shear acting only on the last two coordinates. Copying $q$ removes its risk identically. If that coordinate is also observed with independent unit-variance noise, replacing the unfiltered reading saves exactly one unit of expected squared error.

In the all-ones instance the endpoint is $65535\bmod65521=14$, even after a corrected bit. A different authorized payload can give 13 with valid parity. The residual decision uses §3.3. No continuous estimator can strictly improve zero error on a known fact.

When two flips are rejected the answer is unavailable, so there is no universal SNR at which parity becomes a sensor for a missing variable.

## 4. Exact arithmetic, factorization and perturbation

### 4.1 Where error can enter

For an exact bilinear scheme

$$
 XY=\sum_\ell u_\ell(X)v_\ell(Y)W_\ell
$$

it suffices to check every matrix-unit pair, by bilinearity. Equality gives zero operator error. The verifier checks a seven-product identity on 16 basis pairs in dimension two and its ordered block version on 256 pairs in dimension four. This does not give a rounding-error bound. Bilinear rank counts products and differs from the rank of a fitted matrix.

For a fixed deployment let $A+E$ be the actual realized linear update. If $A=UV$ and the implemented factors are $U+F,V+G$, then $E=FV+UG+FG$. Use this exact residual, including any truncation residual if $UV\ne A$. For entrywise nearest rounding on $h$ free entries of spacing $d$, $\|E\|_F^2\le hd^2/4$ absent clipping.

This bound is sufficient when strictly within the relevant radius. Input-dependent rounding that does not realize a fixed matrix requires a separate error model.

### 4.2 Theorem C · sharp simultaneous radius

Start with a strict contraction and zero shock at birth. For protected inputs $X$ and output map $W$ the first-step change due to the matrix error is $WEX$. For all inputs take $X=I$. If a separate readout also changes, test the actual change $(W+\Delta W)(A+E)X-WAX$ including the cross term.

Projection onto old coordinates with $X$ embedding only new inputs tests the old-from-new zero. Protecting the whole old output for all inputs with that projection fixes the whole old row block. A closed, side-effect-free output gate can instead make the tested change identically zero on its new path.

Define $\delta^*$ as the largest radius of an **open** Frobenius ball of allowed errors on which strict contraction and exact zero shock both hold. Let $\mathcal V$ be the allowed linear space of errors. If $E\mapsto WEX$ is nonzero on $\mathcal V$, then $\delta^*=0$ by scaling any violating direction.

Even a rank-one leak $\epsilon E_{12}$ breaks the old-from-new zero at arbitrarily small positive $\epsilon$. The lower triangular mask alone permits $\epsilon E_{11}$, which changes an old input. In an unrestricted ball contraction alone has radius

$$
 \delta_{\rm norm}=1-\sigma_{\max}(A).
$$

Indeed $\|E\|_2\le\|E\|_F$, and for a leading singular pair $Av=\sigma u$ the rank-one error $(1-\sigma)uv^*$ attains contact. Any larger positive multiple crosses the boundary. This is also the joint radius if shock is independently disabled and all matrix errors are allowed. For $A=\left(\begin{smallmatrix}r_1&0\\S&r_2\end{smallmatrix}\right)$,

$$
 t=r_1^2+r_2^2+S^2,\qquad
 \sigma_{\max}^2=\frac{t+\sqrt{t^2-4r_1^2r_2^2}}2 .
$$

These follow from trace and determinant of $A^*A$. Rational data need not give a rational radius. For $0<d\le1$ the open ball of radius $d$ is safe for contraction iff $(1-d)^2 I-A^*A\succeq0$. A specific error on or beyond the radius still needs a direction-specific test.

**Masked errors.** If $\mathcal V\subseteq\ker(E\mapsto WEX)$, let $\Pi$ be Frobenius-orthogonal projection onto $\mathcal V$. In real coordinates the sharp joint answer in every dimension is

$$
 \boxed{\quad \delta^*=\inf_{\|u\|=\|v\|=1,\ \Pi(uv^*)\ne0}
 \frac{1-u^*Av}{\|\Pi(uv^*)\|_F} .\quad}
$$

The empty infimum is infinite. For each unit pair the forbidden half-space is $u^*(A+E)v\ge1$. Its distance in the allowed space follows from Cauchy-Schwarz, attained in the projected direction. The union of these half-spaces is the norm-unsafe set. The numerator is bounded away from zero, so when finite the infimum is attained by compactness away from vanishing projections.

For a rational subspace the projector is rational by solving the basis Gram system. Testing $d\le\delta^*$ is equivalently the polynomial inequality $(1-u^*Av)^2\ge d^2\|\Pi(uv^*)\|_F^2$ for every unit pair. This is a quantified exact condition, with no claim of a simple radical formula for arbitrary masks.

For a non-linear restriction such as rank at most one, projecting onto a linear span may enlarge the allowed set. The full-space rank-one witness still makes the unmasked norm bound sharp.

**Explicit planar versions.** For the full lower-triangular mask the distance squared equals

$$
 \min_{|x|,|y|\le1}
 \left((x-r_1)^2+(y-r_2)^2+
 (\sqrt{(1-x^2)(1-y^2)}-|S|)^2\right).
$$

This follows by taking the nearest sign on the exact closed unit-norm boundary from §1.1, including $|x|=1$ or $|y|=1$. For a frozen old row set $x=r_1$. For incoming-link error alone also fix $y=r_2$, obtaining

$$
 \delta_S=\sqrt{(1-r_1^2)(1-r_2^2)}-|S|.
$$

These radii have different operational meanings. The full lower mask preserves the zero block, and the last two also fix the complete old output.

**Solving the frozen-row minimum.** Write $c=1-r_1^2$, $D=\operatorname{diag}(1/c,1)$ and $b=(S,r_2)^*$. The safe row region is $b^*Db<1$. Find $0<\lambda\le c$ and $z$ satisfying

$$
 (I-\lambda D)z=b,\qquad z^*Dz=1 .
$$

Then $\delta^*=\|z-b\|$. Indeed every other boundary row $z+h$ has $2h^*Dz=-h^*Dh$, so

$$
 \|z+h-b\|^2=\|z-b\|^2+h^*(I-\lambda D)h\ge\|z-b\|^2 .
$$

For $0\le\lambda<c$ substitute $z_i=b_i/(1-\lambda D_{ii})$. The scalar $z^*Dz$ starts below one and increases strictly unless $b=0$. If it reaches one there, the root is unique and clearing positive denominators gives a polynomial of degree at most four. Otherwise the components of $b$ on the largest eigenspace of $D$ must vanish, since a nonzero component would diverge.

At $\lambda=c$ solve on the remaining eigenspace and add a component in the kernel of $I-cD$ to bring the quadratic form to one. This includes $b=0$ and possible nonunique contacts. For instance with $r_1=4/5$ and $b=(0,64/125)^*$ two nearest rows are $(\pm9/25,4/5)^*$, both at squared distance $3321/15625$. The singular endpoint cannot be discarded.

### 4.3 Exact contacts and matched overshoots

1. **Full error space.** For $r_1=r_2=3/5,S=7/20$, $u=(3,4)^*/5$ and $v=(4,3)^*/5$ give $Av=(4/5)u$, $A^*u=(4/5)v$ and the other singular value is $9/20$. The radius is $1/5$. Its attaining direction $uv^*$ has nonzero upper-right entry, so it cannot establish sharpness in the lower mask.

2. **Frozen old row.** Put $a=3/4$, $c=1-a^2=7/16$. The boundary new row $z=(c,a)$ lies on $x^2+cy^2=c$. Center the row at $z-\lambda(1,a)$, $0<\lambda<c$. It lies strictly inside by substitution. For another boundary row $z+h$, expansion gives

$$
 \|h+\lambda(1,a)\|^2=(5\lambda/4)^2+(1-\lambda/c)h_1^2+(1-\lambda)h_2^2 .
$$

Thus the nearest row is $z$, the sharp distance is $5\lambda/4$, and the error has rank one. With $\lambda=1/16$ the center is $(3/8,45/64)$ and the radius is $5/64$. With $\lambda=2^{-20}$ the same proof gives an arbitrarily scalable small-error test. Moving outward beyond contact makes the defect determinant $\det(I-A^*A)$ negative for the perturbed update.

3. **Full lower mask.** Write $B=\left(\begin{smallmatrix}a&0\\c&a\end{smallmatrix}\right)$, $N=\left(\begin{smallmatrix}a&0\\1&a\end{smallmatrix}\right)$ with $a=4/7,c=1-a^2$. Center at $B-\lambda N$ for $0<\lambda<c/3$. Put $f(x,y,s)=s^2-(1-x^2)(1-y^2)$. In masked coordinates $\nabla f(B)=2cN$, and on $|x|,|y|\le1$ the Hessian has norm at most six by its absolute row sums.

   Thus the center has $f<0$ by Taylor expansion, and any boundary displacement $h$ satisfies $2c\langle N,h\rangle\ge-3\|h\|_F^2$. Consequently

$$
 \|h+\lambda N\|_F^2\ge\lambda^2\|N\|_F^2+(1-3\lambda/c)\|h\|_F^2.
$$

The radius is $9\lambda/7$, or $9/224$ at $\lambda=1/32$. The directional derivative at contact is positive. This attaining error has rank two.

4. **Incoming only.** At $(r_1,r_2,S)=(4/5,3/5,47/100)$ the ceiling is $12/25$, hence the joint radius is $1/100$. Rounding just $S$ to tenths produces $1/2$, an indefinite defect with unchanged old row.

The verifier tests each listed direction at distance $\delta^*-2^{-40}$, at contact, and at $\delta^*+2^{-40}$ using the corresponding contraction or masked radius. The exact contacts are semidefinite. The overshoots have negative determinant.

### 4.4 Symplectic obstruction and a compatible alternative

Let $J_4=\left(\begin{smallmatrix}0&I_2\\-I_2&0\end{smallmatrix}\right)$. Exact symplecticity $A^*J_4 A=J_4$ forces $|\det A|=1$ by determinants. A strict contraction has all singular values below one and determinant magnitude below one. There is **no feasible center** satisfying both.

Even without contraction no positive unrestricted ball preserves symplectic equality, as a scalar rescaling shows. Errors preserving a fixed symplectic or conformal identity must satisfy

$$
 E^*J_4 A+A^*J_4 E+E^*J_4 E=0 .
$$

For an explicit compatible **conformal** update take $U=\left(\begin{smallmatrix}I&0\\K&I\end{smallmatrix}\right)$ with $K=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$ and $A=U/2$. Direct multiplication gives $A^*J_4 A=J_4/4$. Orthogonally diagonalizing $K$ yields two scalar lower shears with retentions $1/2$ and links $\pm1/2$, both strict.

A tiny nonsymmetric lower-left block error preserves strictness and the old row while breaking the conformal identity. A symmetric change there preserves the identity exactly, and still needs the norm test.

## Verification and limits

The independent [audit](INF_DEPTH_DECONV_ADVERSARIAL_AUDIT.md) and [sieve](RECURSIVE_WHY_PEEL_INF_DEPTH_DECONV.md) separate proof, executable witnesses and excluded claims.

**NO_FORCED_LINK.** These results do not establish learned signal extraction, availability of an accurate medium estimate, nonlinear model quality, GPU speed, memory traffic, latency, perplexity or any advantage on an inference workload. Those require separate measurements.
