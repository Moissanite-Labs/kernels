# Mathematical Appendix

The $S^3$ dynamics, rate schedules and ridge fit below describe three distinct mechanisms. Their guarantees have different assumptions. All algebraic examples in **verify_exact_math.py** use integers and fractions only. The file imports no experimental code or measurements.

## 1. Polar extension and task loss

Equip $M_C=(S^d)^C$, $d=2$ or $3$, with the sum of the sphere metrics. Append $C'-C$ copies of the north pole $p$ to both the current and previous states. The differential sends $u$ to $(u,0)$, preserving inner products exactly. A width-averaged metric would instead shrink squared lengths by $r=C/C'$.

For a factored vocabulary table $E=UV$ of inner width $k$, let $P$ be a row of $C'-C$ concatenated poles. Increasing the inner width by one gives

$$
[U\ \mathbf 1]\begin{pmatrix}V&0\\0&P\end{pmatrix}
=[E\ \mathbf 1 P].
$$

The appended poles are identical for every token, including outliers. Without this extra column, exact constant output at a nonzero pole coordinate would require $\mathbf 1$ to be in the column space of $U$. The GPU model directly broadcasts the pole at initialization. The independent checker also tests the factored construction.

Write $x=s-p$, $v=s-s_{\rm prev}$. For a gate with fixed prefix of size $j$ use

$$
T_j=C^{-1}\sum_{i\le j}\|x_i\|^2,\quad
V_j^2=C^{-1}\sum_{i\le j}\|v_i\|^2,\quad
h_j=a_jT_j+b_jV_j^2-\theta_j .
$$

Silent appended columns give $T'_j=rT_j$ and $V'_j=\sqrt r V_j$. Thus $(a',b',\theta')=(a/r,b/r,\theta)$ gives $h'_j-h_j=0$ in $\mathbb Q$ on rational states. The experiment uses $a_j=3C/(5j)$, $b_j=2C/(5j)$ and $\theta_j=1/10$. The identity continues to hold when appended columns become active because each inherited prefix excludes later additions. Unmasked pooling would let active channels leak into inherited gates.

For a gate **linear in RMS**, the coefficient must instead be $b/\sqrt r$. Nonzero rational $b$ gives an irrational gain for $r=3/4$ and $2/3$. Its sign and squared magnitude $b^2/r$ are exact rational data. With $\sqrt{V^2+\epsilon}$ one must also scale $\epsilon'=r\epsilon$. For a fixed positive floor, matching derivatives with respect to $V^2$ at zero would require $b'=b/r$ while matching the leading term at infinity requires $b'=b/\sqrt r$. Changing the threshold cannot fix that conflict.

Keep the inherited embedding, input weights and biases. Set

$$
W'_o=\begin{pmatrix}W_o&0\\B&D\end{pmatrix},\qquad
W'_{\rm in}=\binom{W_{\rm in}}{U},\qquad
R'=[R\ \ 0].
$$

$B,U$ can have ordinary initialization scale. The old part of $q=\tanh(W_{\rm in}e+W_ox)$ is unchanged. In every inherited channel, both the pulse and the argument of $\operatorname{unit}(p+x/5+\sigma(h_j)q)$ are identical. Induction on the two-state recurrence proves identical old trajectories for every finite iteration count, assuming each normalization is defined. Thus task logits and task cross-entropy agree exactly before the first update. The auxiliary all-channel velocity penalty can change. The state embedding is isometric even though the learned weight matrix need not be orthogonal.

The independent trajectory test uses the rational sphere chart $(2z,1-\|z\|^2)/(1+\|z\|^2)$ and a rational pulse to exercise the same induction without evaluating transcendental functions. It checks exact zero differences and rejects leaks through each of the pooled gate, recurrent matrix and readout. Floating-point shock is measured separately.

### First step

Let $z_i$ be the newborn readout features and $e_i$ the per-example logit gradient. For a batch of size $m$,

$$
G=\nabla_{R_{\rm new}}\mathcal L=m^{-1}\sum_i e_i z_i^\top .
$$

If $\|e_i\|\le E$ and passive inputs imply $\|z_i\|\le L\epsilon$, then $\|G\|_F\le EL\epsilon$. The feature estimate follows by finite-step Lipschitz continuity around the pole, away from singular normalization. The initially zero old-from-new recurrent block also sees these small features. For one active example $\|G\|_F=\|e\|\|z\|$. For a batch, if some unit $u,w$ have $m^{-1}\sum_i(u^\top e_i)(w^\top z_i)\ge\delta>0$, then $\|G\|_F\ge\delta$, independently of $\epsilon$. This lower bound transfers to the whole newborn gradient.

A passive scalar model $\tfrac12(r_0+w z(t))^2$ with $z(0)=0$ has a stationary point at the origin with Hessian determinant $-[r_0 z'(0)]^2$. Active $z$ opens the readout gradient immediately if $r_0\ne0$. A universal lower bound fails for opposite errors on identical features. Incoming task gradients can still be zero until an outgoing path opens.

## 2. The clock and the spectrum

Let $H=T-b$ be time remaining at birth $b$, and $\eta_*$ the peak. Direct integration gives

$$
\begin{aligned}
\eta_g(t)&=\tfrac12\eta_*(1+\cos(\pi t/T)),&
\Phi_g&=\tfrac{\eta_*}{2}\left(H-\tfrac{T}{\pi}\sin(\pi H/T)\right),\\
\eta_n(t)&=\eta_*\cos\left(\frac{\pi(t-b)}{2H}\right),&
\Phi_n&=2\eta_* H/\pi .
\end{aligned}
$$

The late global tail is $\eta_*\pi^2 H^3/(12T^2)+O(\eta_*H^5/T^4)$. The reset restores exposure proportional to $H$. At halfway the ratio is $4/(\pi-2)\in(3.50,3.51)$. The exact checker bounds $\pi$ using the tangent identity $\pi=16\arctan(1/5)-4\arctan(1/239)$ and alternating rational partial sums. The angles are in the principal branch. A linear warmup of duration $w$ followed by a compressed birth cosine would give $\eta_*[w/2+2(H-w)/\pi]$.

When a later birth reclassifies a cohort as old at time $b+\Delta$, its fresh integral stops at $2\eta_* H\sin(\pi\Delta/(2H))/\pi$. Step-based training depends on the **sum of realized rates** and optimizer state. A wall-time integral directly models continuous flow or updates weighted by elapsed time. Faster throughput, repeated births, and adaptive moments can each break a prediction based on the integral alone.

### Conditional stability and percolation

For a positive scalar curvature $d$, gradient flow error decays as $\exp(-d\Phi)$ and plain discrete descent multiplies errors by $\prod_k(1-d\eta_k)$. To express sufficient coupled conditions, use old displacement $x$ from its settled point and newborn error $y$. In a local quadratic model let

$$
\binom{x^+}{y^+}=\binom{x}{y}-
\begin{pmatrix}uI&0\\0&vI\end{pmatrix}
\left[
\begin{pmatrix} A & B\\ B^\top & D\end{pmatrix}\binom{x}{y}
-\binom{f_k}{g_k}
\right].
$$

The rate for an old group is $u=\alpha_{\rm old}\eta_* /(1+\rho K_g)$ with $\rho=7/20$. For $K_g=I_1(E)/I_0(E)$ and $E\ge0$, the integral representation as an average of $\cos\theta$ under weight $\exp(E\cos\theta)$ gives $0\le K_g<1$ by pairing opposite cosines. The melt scales this statistic in the rate denominator. It does not by itself bound curvature. Here $v$ is the fresh step. For the residual penalty $\lambda_{\rm eq}\|Jx\|^2$, $A=A_0+2\lambda_{\rm eq}J^\top J$. For a joint residual use the full Jacobian and include its cross and newborn blocks in $B,D$.

For one coupled pair of modes $(A,D,B)=(a,d,c)$ and positive fixed rates, the rate-scaled Hessian is similar to a symmetric matrix with eigenvalues

$$
\lambda_\pm=\frac{ua+vd\pm\sqrt{(ua-vd)^2+4uvc^2}}2 .
$$

Strict contraction in the rate-weighted norm is equivalent to $0<\lambda_-\le\lambda_+<2$. Equivalently $a,d>0$, $ad>c^2$, $ua,vd<2$ and $(2-ua)(2-vd)>uvc^2$. A zero final rate freezes one mode.

A stronger condition works for varying rates. Assume $aI\preceq A\preceq A_*I$, $dI\preceq D\preceq D_*I$, $\|B\|\le c$, $\|f_k\|\le F$, $\|g_k\|\le G$ uniformly through the boost and after it. Require

$$
a,d>0,\quad ad>c^2,\quad
0\le\frac{\alpha_{\rm old}\eta_* A_*}{1+\rho K_g}\le1,\qquad
0\le v_kD_*\le1 .
$$

For multiple group rates, apply this argument in coordinates scaled by a fixed positive block preconditioner within each phase, with curvature and norm bounds transformed accordingly. Suppose $\|y_0\|\le Y$, $x_0=0$, $X=(cY+F)/a$ and $h=(cX+G)/d<Y$. Then

$$
\|x^+\|\le (1-ua)\|x\|+u(cY+F),\qquad
\|y^+\|\le (1-vd)\|y\|+v(cX+G).
$$

Induction preserves $\|x\|\le X,\ \|y\|\le Y$. The old linearized equilibrium residual is bounded by $\|J\|X$. For a joint residual add $\|J_n\|Y$ and any baseline offset. Iteration gives

$$
\|y_m\|\le h+(Y-h)\prod_{k<m}(1-dv_k)
\le h+(Y-h)e^{-d\sum_{k<m}v_k}.
$$

Thus a tolerance $h<\tau<Y$ is guaranteed once $\sum v_k\ge d^{-1}\log((Y-h)/(\tau-h))$ and the residual bound meets its target. The flow analogue replaces the sum with $\Phi$. A separate link to fixed-point stability requires the state update $F_s$ to be a contraction with constant $\beta<1$ in the relevant state norm. If $\|F_s(s)-s\|\le\delta$, summing successive differences gives $\|F_s^{2K}(s)-F_s^K(s)\|\le\beta^K(1-\beta^K)\delta/(1-\beta)$.

**Exact witness.** Take $A_0=7/10$, $J=1$, $\lambda_{\rm eq}=3/20$, $a=d=1$, $c=1/16$, $F=G=0$, $y_0=Y=1$, $\tau=1/16$. Then $X=1/16$, $h=1/256$, and the required exposure is $\log17<3$. With $T=20$, $b=10$, $\eta_*=1/2$, the reset integral exceeds 3 and the global tail is below 1. In this scalar flow $x\le0,y\ge0$ is invariant, so the global case has $y(T)\ge e^{-\Phi_g}>1/3$. The verifier additionally tests discrete rational schedules with $u=1/4$ using the conservative stiffness bound $K_g=1$ and $\alpha_{\rm old}=27/40$. These are illustrative parameters. No curvature, residual contraction or classification-margin assumption is certified for the neural runs. No choice of just $(\alpha_{\rm old},\rho,\lambda_{\rm eq})$ guarantees accuracy on arbitrary data.

## 3. Salience width and effective degrees of freedom

For independent zero-mean sample noise with covariance $\sigma^2 I_D$, the sample mean over $N$ pairs has expected squared norm $D\sigma^2/N$. A fixed norm signal divided by this RMS noise therefore scales as $\sqrt{N/D}$. This estimate depends on the noise assumption and leaves recall undetermined.

For $n$ labeled records, rows of $X$ are the $3D+2$ salience features. Minimize $\|Xq-y\|^2/n+\lambda\|q\|^2$. Let $\Sigma=X^\top X/n$ and $K=XX^\top/n$. The normal equations give $q=X^\top(K+\lambda I)^{-1}y/n$. The fitted labels are $K(K+\lambda I)^{-1}y$. The two Gram matrices share all positive eigenvalues $s_i$, so

$$
\mathrm{df}_{\rm eff}=\operatorname{tr}[\Sigma(\Sigma+\lambda I)^{-1}]
=\sum_{i=1}^{r}\frac{s_i}{s_i+\lambda}.
$$

If $K_D=(D/D_0)K_{D_0}$, choosing $\lambda_D=(D/D_0)\lambda_0$ cancels the scale in the entire smoother. Exact duplication of columns realizes this condition. Fixed $\lambda>0$ instead increases every nonzero spectral response. New independent directions or two unscaled auxiliary features can violate proportionality. For $K=\operatorname{diag}(1,0)$ widening to $I_2$ and $\lambda=1$ doubling to 2, the trace changes from $1/2$ to $2/3$.

**Exact alternative.** Normalize each nonzero row to unit length and solve for a common target $0<\nu<r$ at every width. The trace is continuous and strictly decreasing from $r$ to 0 because its derivative is $-\sum_i s_i/(s_i+\lambda)^2$. Thus the unique root enforces exact trace invariance. The campaign uses $n=64$, $\nu=16$ and a finite-precision bisection. At $\lambda=\operatorname{tr}K$ the trace is at most 1, giving a valid upper bracket. At $K=\operatorname{diag}(1,2)$ and $\nu=1$ the root is $\sqrt{2}$, so rational bisection certifies an interval rather than exact equality. For an exact rational alternative whiten the positive singular subspace to obtain a rank-$r$ projector kernel $P$. Since $P^2=P$, its trace response is $r/(1+\lambda)$ and $\lambda=r/\nu-1$ suffices. This projector example is a separate algebraic check.

Trace matching controls only the training salience smoother. Even equal traces allow different eigenvectors, held-out similarities, retrieval margins and channel-gate fits. The ridge argument neither certifies the InfoNCE optimization nor implies width-invariant recall.

### Why a fixed trace can hurt retrieval

For query $u$, correct record $i$ and a competing record $j$, let $c_{ui}$ be gated cosine and $s_i=x_i^\top q$ be salience. With the registered scoring constants, the correct record must win every comparison

$$
s_i-s_j>\frac{c_{uj}-c_{ui}}{0.16}
$$

for a unique top score. This follows by subtracting the two logits. For any test row the contribution of a training eigendirection $e_\ell$ with eigenvalue $s_\ell(K)$ to its salience is

$$
\frac{(x_i^\top X^\top e_\ell)(e_\ell^\top y)}
{n(s_\ell(K)+\lambda)} .
$$

At fixed cosine, shrinking all salience differences can lose a comparison when the incorrect record already has a cosine advantage. A trace target does not fix either inner product in the numerator. Moreover, changing the ridge fit also changes the gate learned by InfoNCE. This is a possible mechanism, with no causal attribution to a particular source of error in the measured runs.
