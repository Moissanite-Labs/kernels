# Adversarial audit of depth, deconvolution and expansion

The [independent verifier](verify_inference_depth_deconv_independent.py) tests the [theorems](HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md) using integers and exact fractions. It imports only standard arithmetic and iteration libraries. It neither calls the other verifier nor reads its code, data or output.

The two implementations share mathematical specifications and published test inputs. The independent algorithms use all principal minors, reverse-index Stein recurrences, explicit binary tensor orbits, finite probability spaces, orthogonal projection and a folded syndrome decoder. Finite runs test consequences of the proofs.

They cannot establish a supremum over every dimension, phase or probability law.

## 1. Lower triangular depth

**Smallest counterexamples.** Write $N_L e_j=e_{j+1}$ with $N_L e_L=0$. Two scalar retentions $1/2$ with an added link of one already send $e_1$ to squared norm $5/4$. For the stronger requirement that *each adjacent pair* contract, take

$$
T_L=\tfrac12 I+\tfrac23 N_L.
$$

The two-coordinate defect has first diagonal entry $11/36$ and determinant $17/144$, both positive. At $L=3$, $x=(1,1,1/2)$ gives $T_3x=(1/2,7/6,11/12)$ and squared energy $324/144\to353/144$. Depth three is minimal under the pair requirement. The alternative $(1,1,0)$ gives $2\to74/36$. These are coupled updates.

A serial product of strict Euclidean contractions alone cannot have this behavior by submultiplicativity.

For a direct lower bound, start every slot at one. After $t<L$ steps, the last $L-t$ slots each equal $(7/6)^t$ by induction. The squared gain is at least $(1-t/L)(7/6)^{2t}$. Take $t=\lfloor L/2\rfloor$ for exponential transient growth despite eigenvalues $1/2$. Replacing $2/3$ by $1/2$ gives a unit ceiling by the triangle inequality.

At any fixed $t$ the same input approaches unit gain with depth, excluding a uniform decay time. At fixed depth, finding a nonexpansive power bounds the search by the preceding powers, including the identity.

**Block and word tests.** Full defect minors agree with eliminating a trailing block when its pivot is positive. A zero pivot requires a zero residual row. For varying dimensions, the ten contiguous subwords of a $2\to3\to3\to2\to1$ sequence verify both the reversed suffix order and the weighted split inequality. The uniform term in the theorem is essential.

$L E_{21}$ padded with zeros has zero powers from time two on but unbounded first gain. The revised settling statement explicitly requires a ceiling and tail decay, or a uniform one-step bound alongside decay. This closes the short-time counterexample.

**Two Stein bounds.** Reverse substitution gives the infinite discounted forms for triangular matrices. A finite sum plus its exact tail checks each result in both directions. For the depth-three trap a unit normalized forward cap passes at $q=2/3$ and fails at $1/3$. For the Jordan block with diagonal and link one the first normalized diagonal at $q=1-1/k$ is $1+(k-1)(2k-1)$.

Existence at each discount does not give uniformity.

There is also an obstruction to dropping the transpose test. Define $a(j)=2^{\lfloor\log_8 j\rfloor}$ for $1\le j\le L$ and

$$
T e_1=0,\qquad T e_j=\frac{a(j)}{a(j-1)}e_{j-1}\quad (j>1).
$$

Reverse coordinates for a lower shift. All forward energy forms are diagonal. The first $h$ squared gains from $e_j$, counting the initial unit gain, average at most 28. For $h\le j/2$ each is at most four. Otherwise, writing $m=\lfloor\log_8 j\rfloor$, the sum even over the whole orbit is at most $4^m\sum_{i=0}^m 7\cdot8^i/4^i<14\cdot 8^m\le14j$.

Summation by parts makes the normalized discounted sum a convex combination of these averages with weights $h(1-q)^2 q^{h-1}$. Yet for $L=2\cdot8^m$ the gain from $e_L$ at $L-1$ is $2^m$. The transpose orbit from $e_1$ has squared gain $a(t+1)^2$. At $q=1-1/L$ its last half contributes at least $4^m/8$ since $q^{L-1}>1/4$. Both directions in the split proof matter.

**Phases, schedules and lifts.** The band polynomial $3(1-z^2)/4$ vanishes at both real endpoints and has modulus $3/2$ at $i$. The real pattern $(1,0,-1,0,1,0)$ already exhibits gain. Conversely a symbol with only entry $(1,2)=2$ squares to zero despite one-step gain. Alternating the two link signs in the scalar trap gives a two-step norm at most $1/4+4/9=25/36$.

Absolute path sums can lose cancellation. For the block with retentions $3/5,2/5$ and incoming link $1/5$, the inter-layer choices $I/5$ and $I/2$ separate a unit ceiling from growth on the isolated old path.

Enumerating binary words reproduces the induced metric $W_{jj}=\binom mj$ and the tensor norm raised to degree $m$. In degree two the base $(15/16)\left(\begin{smallmatrix}3/5&4/5\\0&0\end{smallmatrix}\right)$ passes the weighted strict test and fails the unweighted one. The verifier recovers the normalized adjacent links up to degree eight.

The continuous ascending thresholds $224/17,288/17$ yield $7/9$ for rates $(64,81,98)$ under the stated normalization. An arbitrary band, a different sampling set or a metric change needs its own analysis.

## 2. Medium noise and graph information

**Minimal residual lane.** Conditional on an accepted graph, let $x=g+s$ with a uniform sign $s$. Center the observation to $z=as+\eta$ with $0<a<1$. Independently set $\eta=\pm1$ with probability $v/2$ each, zero otherwise. The three estimates add $z/a,z,0$ respectively to $g$. Their risks are

$$
 R_{\rm inv}=v/a^2,\qquad R_{\rm raw}=(1-a)^2+v,\qquad R_g=1 .
$$

The inverse beats raw exactly for $v<a^2(1-a)/(1+a)$ and beats graph alone exactly for $v<a^2$. For $a=1/4$ the ties are $3/80$ and $1/16$. At $v=1/2$ the risks are **$8,17/16,1$**. As $a$ decreases to zero only the inverse risk diverges. At $a=1/4$ and $v=1/2$ the scalar Wiener risk is $8/9$.

The six observations separate the two signs, so a nonlinear decoder can attain zero loss. Affine optimality must retain its stated scope.

**Shear.** The graph output feeds the conditional mean. Independent finite laws with signal variance $\theta$ per axis and unit noise variance give inverse, raw and graph-only residual risks $17/4,\ 2+9\theta/4,\ 2\theta$ at shear $3/2$. The verifier tests each tie $1,17/8$ and offsets $\pm2^{-20}$.

Rotating on the left by the stated rational rotation moves the raw tie to $9/25$ without changing either singular value. The inverse has unit-input noise gain two. Appending a shear of $-2$ violates that cap. Orthogonalizing sensor columns recovers the Wiener risk $\theta/(1+4\theta)+4\theta/(4+\theta)$ and the exact excess-risk identity.

Duplicating a noiseless first coordinate shows nonunique optimum filters and an unrecoverable second sign.

**Additional falsifications.**

* With $H=\operatorname{diag}(1,1/4)$ and unit signal covariance, swap the two noise variances $15/64,1/64$. Both experiments have observed trace SNR $17/4$, condition number four, raw risk $13/16$ and graph risk two. Inverse risk moves from $31/64$ to $241/64$. The direction of the noise can reverse both choices.

* Selecting independent signs on $s+\eta=0$ keeps both means zero but induces cross moment $-1$. The half-gain filter has risk one instead of the unconditioned $1/2$. Use accepted-state moments. Miscentering the shear observation by $(2,-1)$ adds 20 to inverse risk.

* With unit signal variance and noise variance $1/4$, a fixed half-gain decoder beats identity at both endpoints of $H\in[1/8,2]$ and loses by $7/48$ at $2/3$. Vertex bounds on individual risks cannot simply be subtracted.

**Graph fault contract.** The mixed-radix upper bound is $1057^{62}\cdot65<2^{629}$. The realizable subset of size at least $1056^{62}\cdot64$ violates the length-638 single-error sphere bound. Distance four is necessary to correct one and reject two, hence puncturing forces at least 640 bits.

The oracle puts overall parity at coordinate zero and folds the padded word by halves, recovering a syndrome bit from the upper parity at each fold. For one nonzero summary it corrected all 640 single flips and rejected all 204,480 pairs. Syndrome linearity carries these fault results to each codeword.

Flipping coordinates $0,1,2$ of the zero codeword makes the decoder flip coordinate 3 and silently return a valid final count of one. Re-encoding a wrong label also passes parity.

The independent parallel prefix implementation borrows 63 words, carries quotient bits outside the arithmetic, reverses the gates, restores every word and checks answer-independent intermediate writes. A double fault returns before the sweep.

The corrected all-ones endpoint is 14, and substituting it for a noisy coordinate saves exactly one unit of risk on the signed-noise experiment. These guarantees apply to completed boundary answers and the specified read. Rejection is abstention. No valid codeword by itself certifies semantic truth, the missing continuous residual, or unprotected working memory.

## 3. Exact perturbation and rounding

**Which radius?** The sharp unrestricted contraction radius is $1-\sigma_{\max}(A)$. The unit outer product of a leading singular pair attains contact. For $r_1=r_2=3/5,S=7/20$ the margin is $1/5$. That perturbation changes the forbidden upper-right entry. If an allowed direction has $WEX\ne0$, scaling it proves that the joint radius for exact shock protection is zero.

An arbitrarily small upper-right leak changes a new input, while a change in the old diagonal alters the old output even with the zero entry intact. The projector formula applies to a fixed linear error space inside the kernel. In each structural example the independent verifier also projects a contact singular pair and checks its distance and direction.

**A tiny rank-one attack that fixes the old output.** Let $D=\operatorname{diag}(289/225,1)$,

$$
 z=(168/221,\ 33/65)^\top,\quad n=(952,\ 495)^\top/1073,\quad
 e=2^{-20},\quad \epsilon=2^{-40}.
$$

Use the matrices

$$
 A=\begin{pmatrix}8/17&0\\ z_1-en_1&z_2-en_2\end{pmatrix},
 \qquad
 \Delta A=(e+\epsilon)\begin{pmatrix}0&0\\952/1073&495/1073\end{pmatrix}.
$$

For a new row $b^\top$ the defect determinant is $(225/289)(1-b^\top D b)$. We have $z^\top D z=1$, $Dz=(1073/975)n$ and $\|n\|=1$. For any other boundary row $z+w$,

$$
 \|w+en\|^2=e^2+w^\top(I-eD/\|Dz\|)w .
$$

The residual matrix is positive definite, so the exact frozen-row distance is $e$. At perturbation size $e-\epsilon$ the defect is positive definite. At $e$ it is singular positive semidefinite. At $e+\epsilon$ the new row is $z+\epsilon n$, so the determinant is strictly negative. This is a genuinely indefinite two-dimensional defect with unchanged old output for every input.

A scalar cannot have an indefinite defect.

**Matched margin tests.** For the other frozen-row example the sharp distance is $5/64$. The singular multiplier endpoint also matters. With retention $4/5$ and new row $(0,64/125)$, both $(\pm9/25,4/5)$ are closest with squared distance $3321/15625$. The full lower mask has a different contact.

For $r=4/7$, $s=1-r^2$ and displacements $(p,q,h)$ from $(r,r,s)$, the exact remainder after subtracting the linear term in the negative defect determinant is

$$
 s(p^2+q^2)+h^2-(2r+p)(2r+q)pq .
$$

Its upper bound on the boundary is $3(p^2+q^2+h^2)$ by $|2r+p|,|2r+q|\le2$. This independently certifies the stated separation at $\lambda=1/32$ and radius $9/224$. The attaining perturbation there has rank two.

**Quantization and algebraic structure.** The incoming-only margin at $(4/5,3/5,47/100)$ is $1/100$, and nearest tenths cross it. As a separate attack, nearest eighths take $(47/64,47/64,29/64)$ to $(3/4,3/4,1/2)$. The squared Frobenius error $11/4096$ lies within the grid budget but changes strict contraction to an indefinite defect.

An entrywise error budget only gives a guarantee after comparison with the appropriate radius.

Signed coefficient matching verifies all 64 scalar multiplication coefficients in the seven-term scheme. Deleting any one term breaks an identity. Regrouping the tensor product verifies all 4,096 coefficients for dimension four.

In a factor perturbation, changing both copies of $\operatorname{diag}(3/4,1/2)$ by $\operatorname{diag}(13/50,0)$ makes the linear estimate strict and the actual product expansive through the mixed term. Formal exact multiplication gives no deployment error bound. No unproved exponent declaration is needed.

An undamped symplectic map has determinant magnitude one, precluding strict contraction. The conformal example survives a symmetric lower-left change and loses its form under a nonsymmetric change even though both perturbed maps still contract. The norm cap, the protected output and the conserved form require separate checks.

## 4. Sieve and release checks

I checked all five sections of the [T1-T4 sieve](RECURSIVE_WHY_PEEL_INF_DEPTH_DECONV.md) against the proofs and executable controls.

| Question | T1 identifies | T2 changes representation | T3 tries to break the claim | T4 limits the result |
|---|---|---|---|---|
| Depth | Coupled step and serial product | Binomial paths and two Stein forms | Adjacent pairs, discounts and short spikes | Uniform quantifiers and settling |
| Lift | Symmetric tensor orbit | Binomial metric | Link below, on and above contact | Specified weights and dwell set |
| Observer | Conditional target | Schur risk and gain defect | Phase, bias, noise shape and ties | Declared affine competitors and cap |
| Graph | Stored boundary facts | Modular cancellation and syndrome | Every single and pair, triple and semantic failure | Trusted labels and fault budget |
| Expansion | Error space and readout | Projected support and ellipse | Leakage, contact, overshoot and rounding | Exact mask and separate form constraint |

**Reproduction.** I ran each standalone script with `-I -B`, `-I -O -B` and `-I -B -W error`. All six runs exited zero, with **0 B stderr** and **PYCACHE=0**. Byte comparisons within each set of three matched. The scripts intentionally report different checks.

A syntax-tree scan of both found no assertion statements, true-division operators, floating-point or complex literals, or calls to floating-point or complex constructors.

| Standalone script | Stdout bytes per run | SHA-256 of stdout |
|---|---:|---|
| [Primary](verify_inference_depth_deconv.py) | 395 | `657e5d4c3204c4067e444a4e55419e7aef36b95632fd11230444a735bf8f92b7` |
| [Independent](verify_inference_depth_deconv_independent.py) | 680 | `4edb00ccbd9995f5e42193fa29273e856002e8d344923c901f97e966c2cfe7f2` |

The [release manifest](SHA256SUMS.txt) records file hashes separately from these output hashes. Verify it after freezing this audit to avoid a self-referential digest.

**NO_FORCED_LINK.** These exact statements establish conditional properties of specified operators, error laws and stored answers. They provide no measurement of language-model perplexity, extraction quality, wall-clock latency, throughput or device memory use.
