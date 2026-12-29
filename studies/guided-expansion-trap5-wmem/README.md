# Guided Capacity Expansion: Late Birth and Salience Under Fixed Training Time

**Neither proposed cure cleared its gate.** Resetting newborn learning rates raised final-cohort exposure 4.13× but improved mean loss by only 0.00177 bits per byte over global cosine. Both schedules achieved perfect length-32 accuracy after adding four heads. Fixed regularization performed best at width 1024, where the reported large collapse did not recur.

| Gate | Verdict | Decisive evidence |
| --- | --- | --- |
| Gate 1 | PASS | 18 births. Max shock 3.44e-07 bpb, max norm error 1.79e-07, minimum gradient ratio 742.7×. |
| Gate 2 | KILL | 2/3 wins. Mean gap closed 1.70%. Arm 3 minus scratch +0.10258 bpb. |
| Gate 3 | KILL | L32 means for +4 fresh, +4 tail, +2 fresh were 100.000%, 100.000%, 2.531%. |
| Gate 4 | KILL | D1024 versus fixed, linear -11.46 pp and spherical -29.43 pp. |
| Gate 5 | PASS | 57 NVML traces. Peak board sample 895.2 MiB. Post-exit 2 MiB. Both verifiers passed R4. |

The [sealed plan](PREREGISTRATION.json) fixed all 57 runs before training, including durations, code hashes and thresholds. Its [SHA-256](PREREGISTRATION.sha256) is `e84129dc3db6277a406365633d4eb29ec2c422ab1b2a96b3e854f5a3541a7c9b`. All means weight seeds 101, 202 and 303 equally. There were no outcome-driven reruns. This is a local seal without independent timestamping.

**Law 4 scope.** N0 for the algebra and for these local experiments. No N1 priority claim. The oracles are exact rational identities and witnesses, sampled GPU outcomes, and held-out task anchors. Three seeds support descriptive comparisons only. Fixed clock fractions stand in for saturation triggers. These compact models measure proposed mechanisms and cannot establish performance on the original larger training runs.

## What the mathematics guarantees

The [derivations](math_notes.md) and [independent rational checker](verify_exact_math.py) separate the hypotheses from the conclusions.

**Isolation.** On the product of spheres with the sum metric, append poles $p$ to the state and zeros to tangent vectors. This preserves inner products. A factored embedding can append a constant column to $U$ and a polar row to $V$, giving $[U\ \mathbf1]\operatorname{diag}(V,P)=[UV\ \mathbf1P]$. Keep old input rows, add full-scale incoming rows, and use

$$W_o'=\begin{pmatrix}W_o&0\\ B&D\end{pmatrix},\qquad R'=[R\ \ 0].$$

With $r=C/C'$, silent channels dilute mean tension by $r$ and velocity RMS by $\sqrt r$. A linear RMS gate needs $b'=b/\sqrt r$, usually irrational here. A fixed positive floor inside the root also prevents universal compensation by a threshold shift. The live pulse uses $aT+bV^2-\theta$, so $(a',b',\theta')=(a/r,b/r,\theta)$ gives **exactly zero** preactivation difference in rational arithmetic. Inherited gates pool only their original prefixes. This prevents new active states from altering old trajectories even indirectly. Induction then gives identical old logits and task loss before an update. The all-channel equilibrium penalty may change.

**Wake-up.** With logit gradients $e_i$ and newborn features $z_i$, the new readout gradient is $G=m^{-1}\sum_i e_i z_i^\top$. Passive $O(\epsilon)$ features give $O(\epsilon)$ gradients for bounded errors. An active batch with $u^\top Gv\ge\delta>0$ for unit $u,v$ has $\|G\|_F\ge\delta$. Opposite errors on identical features can cancel. Incoming task gradients can remain zero until outgoing weights move. Gate 1 measures the entire added block, including the outgoing weights.

**Exposure.** For birth time $b$, horizon $H=T-b$, peak $\eta_*$ and global $\eta_g=\eta_*(1+\cos(\pi t/T))/2$,

$$\Phi_g=\frac{\eta_*}{2}\left(H-\frac{T}{\pi}\sin\frac{\pi H}{T}\right),\qquad
\Phi_n=\int_b^T\eta_*\cos\frac{\pi(t-b)}{2H}\,dt=\frac{2\eta_*H}{\pi}.$$

The global tail is cubic in small $H$ and the reset is linear. At halfway the ratio is $4/(\pi-2)\in(3.50,3.51)$. A second birth ends the first cohort's fresh schedule early.

**Stability.** In a local two-mode quadratic, set $u=\alpha_{old}\eta_* /(1+\rho K_g)$, $K_g=I_1(E_g)/I_0(E_g)$, $\rho=0.35$, and let $v$ be the newborn step. With old curvature $a=a_0+2\lambda_{eq}J^2$, new curvature $d$ and coupling $c$, fixed positive steps contract in the rate-weighted norm exactly when

$$a,d>0,\quad ad>c^2,\quad ua,vd<2,\quad (2-ua)(2-vd)>uvc^2.$$

With uniform positive lower curvatures $a,d$, coupling bounded by $c$, no forcing and monotone steps bounded by reciprocal upper curvatures, an initially settled old mode has residual at most $\|J\|X$ for $X=cY/a$ and initial newborn error at most $Y$. Set $h=cX/d$. A tolerance $h<\tau<Y$ follows from $\sum v_k\ge d^{-1}\log((Y-h)/(\tau-h))$. The appendix treats forcing and joint residuals. The neural runs do not certify these curvature bounds or a classification margin. Exposure by itself guarantees neither percolation nor a particular validation score.

**Width.** Isotropic noise gives RMS error $\sigma\sqrt{D/N}$ for a mean over $N$ pairs. For linear ridge $K=XX^\top/n$ and $\Sigma=X^\top X/n$,

$$\mathrm{df}=\operatorname{tr}\big[\Sigma(\Sigma+\lambda I)^{-1}\big]=\sum_{s_i>0}\frac{s_i(K)}{s_i(K)+\lambda}.$$

If $K_D=(D/D_0)K_{D_0}$, scaling $\lambda$ by $D/D_0$ cancels the factor exactly. Widening from $\operatorname{diag}(1,0)$ to $I_2$ while doubling $\lambda=1$ to 2 changes df from $1/2$ to $2/3$. After spherical normalization, a unique positive ridge parameter gives any target strictly between zero and rank by strict monotonicity. This equalizes a trace, leaving retrieval margins unconstrained.

## A. Next-byte prediction

Each arm received 24 s per seed. The local rclone manual supplied bytes 0 through 1,999,999 for training. Validation used 512 separate 72-byte blocks starting every 1,000 bytes at offset 2,100,000. The 32,768 targets share no training positions. Phrases can recur. A 256-token embedding of dimension 32 feeds eight ordered bytes to coupled $S^3$ channels. With $x=s-p$ the damped update is

$$x^+=\operatorname{unit}(p+0.2x+\sigma(aT+bV^2-\theta)\tanh(W_{in}e+W_ox))-p.$$

Arm 0 starts at 96 channels. Arms 1 to 3 grow 48 to 64 to 96 at 30% and 55% of the clock. Arm 1 freezes inherited weights. Arms 2 and 3 melt inherited stiffness and boost the mean squared displacement penalty from 0.05 to 1.2 for 8% of the clock per birth. Arm 2 uses global cosine. Arm 3 resets newborns, with old base rate 0.35 of peak before stiffness damping. AdamW preserves inherited moments. Each expansion and paired birth probe consumes time. The passive comparison scales incoming rows by 0.001. All arms count 2,048 targets per step.

| Arm | Steps | bpb | 2K bpb | Drift | fp | AUROC | Kick | W | tok/J | Wh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 5371 | 1.98157 | 3.07542 | 1.09385 | 0.32624 | 0.99054 | 0.53765 | 78.11 | 5,868 | 0.5208 |
| 1 | 5512 | 2.14857 | 2.88938 | 0.74081 | 0.24666 | 0.98889 | 0.32809 | 71.99 | 6,507 | 0.4800 |
| 2 | 6079 | 2.08592 | 2.84381 | 0.75789 | 0.22302 | 0.98971 | 0.32305 | 74.56 | 6,945 | 0.4972 |
| 3 | 5695 | 2.08415 | 2.99304 | 0.90889 | 0.22906 | 0.98970 | 0.37916 | 73.27 | 6,604 | 0.4885 |

Gate 1 required shock below 0.00001 bpb, absolute norm error at most 0.00001 and an active-to-passive gradient ratio above 10 at every birth. All 18 passed.

Mean final-cohort step sums rose from 1.069 to 4.415. Gate 2 requires 3/3 improvements over Arm 2 and either mean loss at most scratch or at least 80% closure of a positive gap plus lower doubled-iteration drift and higher OOD AUROC than scratch. Arm 3 lost to Arm 2 on seed 101. Scratch beat Arm 3 on every seed. Arm 3 improved drift against scratch, but AUROC fell and the loss gap persisted. Arm 3 also had worse drift than Arm 2 on all seeds. It changes both inherited and fresh rates, so these comparisons cannot isolate their individual effects.

Here $K=3$, fp is RMS final channel displacement, and drift is absolute bpb change at $2K$. Kick is the distance ratio after three more iterations following a normalized position kick of 0.1 along the first coordinate. Smaller is better. AUROC compares clean and corrupted block surprise after reversing the final three context bytes. It measures local corruption detection, with no semantic contradiction claim. Ση last is the realized sum of per-step rates for the last cohort, or the full schedule for scratch. MiB measures peak tensor allocation.

| Seed | Arm | Steps | bpb | 2K bpb | Drift | fp | AUROC | Kick | Ση last | MiB | W | tok/J | Wh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0 | 5669 | 1.98697 | 3.15081 | 1.16384 | 0.32714 | 0.99037 | 0.56294 | 8.513 | 99.5 | 77.39 | 6,251 | 0.5160 |
| 101 | 1 | 5958 | 2.14487 | 2.92538 | 0.78052 | 0.24924 | 0.98906 | 0.32204 | 1.095 | 103.5 | 73.83 | 6,886 | 0.4922 |
| 101 | 2 | 6772 | 2.08401 | 2.92605 | 0.84204 | 0.22664 | 0.99001 | 0.32965 | 1.124 | 103.5 | 76.77 | 7,527 | 0.5118 |
| 101 | 3 | 6525 | 2.08821 | 3.06634 | 0.97813 | 0.23576 | 0.99002 | 0.38193 | 4.782 | 103.5 | 76.46 | 7,282 | 0.5097 |
| 202 | 0 | 5072 | 1.97994 | 2.96519 | 0.98525 | 0.32275 | 0.99072 | 0.55381 | 7.746 | 99.5 | 78.27 | 5,529 | 0.5218 |
| 202 | 1 | 6076 | 2.12098 | 2.81642 | 0.69544 | 0.24470 | 0.98928 | 0.36776 | 1.106 | 103.5 | 74.91 | 6,921 | 0.4995 |
| 202 | 2 | 6015 | 2.07792 | 2.81465 | 0.73673 | 0.22206 | 0.98975 | 0.34170 | 1.117 | 103.5 | 74.45 | 6,893 | 0.4964 |
| 202 | 3 | 5964 | 2.07459 | 2.91790 | 0.84331 | 0.22645 | 0.98990 | 0.42456 | 4.738 | 103.5 | 74.22 | 6,857 | 0.4948 |
| 303 | 0 | 5371 | 1.97779 | 3.11025 | 1.13246 | 0.32882 | 0.99054 | 0.49621 | 8.085 | 99.5 | 78.67 | 5,826 | 0.5245 |
| 303 | 1 | 4503 | 2.17986 | 2.92633 | 0.74647 | 0.24605 | 0.98833 | 0.29447 | 0.897 | 103.5 | 67.24 | 5,714 | 0.4483 |
| 303 | 2 | 5450 | 2.09584 | 2.79074 | 0.69490 | 0.22034 | 0.98937 | 0.29778 | 0.966 | 103.5 | 72.47 | 6,416 | 0.4832 |
| 303 | 3 | 4596 | 2.08966 | 2.99488 | 0.90522 | 0.22497 | 0.98917 | 0.33100 | 3.725 | 103.5 | 69.14 | 5,671 | 0.4611 |

## B. Exact product matches on $S_4\times\mathbb Z_2$

Six input generators act as signed permutations $(-I_4)^z\operatorname{diag}(R,1)$ for proper cube rotations $R$. A fixed seeded orthogonal mixing matrix couples learned, unconstrained $4\times4$ heads. The targets lie in $SO(4)$. The fitted transitions need not. Two heads grow to four or six at 3 s in a 6 s run. Scratch uses the corresponding final width from the start. Length-six supervision mixes 75% teacher-forced and 25% free-running prefix matrix loss. SGD steps scale by elapsed time, capped at 10 ms. The nominal fresh exposure was chosen for a 100-fold decay in the teacher-only linear model. Ση last here includes the integration time factor.

The classifier multiplies its own transitions and decodes only the final state. Each accuracy uses 4,096 random words per length and seed with exact integer labels. Gate 3 requires mean L32 accuracy ≥95% for +4 fresh, <50% for +4 tail and <40% for +2 fresh. The tail also reached 100% on all three seeds. At L128 the +4 tail averaged 98.93% and the +4 reset 100%. That secondary difference does not meet the preregistered L32 contrast.

| Added | Arm | L16 % | L32 % | L64 % | L128 % |
| --- | --- | --- | --- | --- | --- |
| +2 | 0 | 4.769 | 2.498 | 2.035 | 2.230 |
| +2 | 2 | 4.964 | 2.401 | 2.148 | 2.132 |
| +2 | 3 | 4.810 | 2.531 | 1.961 | 2.173 |
| +4 | 0 | 100.000 | 100.000 | 100.000 | 100.000 |
| +4 | 2 | 100.000 | 100.000 | 100.000 | 98.926 |
| +4 | 3 | 100.000 | 100.000 | 100.000 | 100.000 |

| Seed | Added | Arm | Steps | Ση last | L16 % | L32 % | L64 % | L128 % | W | tok/J | Wh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | +2 | 0 | 3044 | 9.648 | 4.688 | 2.734 | 1.855 | 2.075 | 41.88 | 37,217 | 0.0698 |
| 101 | +2 | 2 | 2850 | 1.749 | 4.126 | 2.319 | 1.733 | 2.148 | 46.34 | 31,484 | 0.0772 |
| 101 | +2 | 3 | 2738 | 6.140 | 4.736 | 2.808 | 1.733 | 2.026 | 38.84 | 36,084 | 0.0647 |
| 101 | +4 | 0 | 3285 | 9.648 | 100.000 | 100.000 | 100.000 | 100.000 | 46.96 | 35,806 | 0.0783 |
| 101 | +4 | 2 | 2967 | 1.751 | 100.000 | 100.000 | 100.000 | 99.097 | 44.03 | 34,491 | 0.0734 |
| 101 | +4 | 3 | 3092 | 6.143 | 100.000 | 100.000 | 100.000 | 100.000 | 46.21 | 34,245 | 0.0770 |
| 202 | +2 | 0 | 3112 | 9.648 | 6.519 | 2.710 | 2.271 | 2.466 | 44.73 | 35,619 | 0.0746 |
| 202 | +2 | 2 | 3130 | 1.752 | 7.227 | 2.954 | 2.490 | 2.368 | 45.40 | 35,293 | 0.0757 |
| 202 | +2 | 3 | 2977 | 6.142 | 6.543 | 2.686 | 2.222 | 2.417 | 41.61 | 36,624 | 0.0694 |
| 202 | +4 | 0 | 3471 | 9.648 | 100.000 | 100.000 | 100.000 | 100.000 | 45.73 | 38,858 | 0.0762 |
| 202 | +4 | 2 | 3234 | 1.753 | 100.000 | 100.000 | 100.000 | 98.901 | 46.13 | 35,892 | 0.0769 |
| 202 | +4 | 3 | 2928 | 6.140 | 100.000 | 100.000 | 100.000 | 100.000 | 40.22 | 37,266 | 0.0670 |
| 303 | +2 | 0 | 2999 | 9.648 | 3.101 | 2.051 | 1.978 | 2.148 | 40.92 | 37,516 | 0.0682 |
| 303 | +2 | 2 | 3062 | 1.753 | 3.540 | 1.929 | 2.222 | 1.880 | 43.70 | 35,876 | 0.0728 |
| 303 | +2 | 3 | 3568 | 6.139 | 3.149 | 2.100 | 1.929 | 2.075 | 46.16 | 39,567 | 0.0770 |
| 303 | +4 | 0 | 4474 | 9.647 | 100.000 | 100.000 | 100.000 | 100.000 | 52.66 | 43,498 | 0.0878 |
| 303 | +4 | 2 | 4736 | 1.753 | 100.000 | 100.000 | 100.000 | 98.779 | 53.62 | 45,219 | 0.0894 |
| 303 | +4 | 3 | 4669 | 6.141 | 100.000 | 100.000 | 100.000 | 100.000 | 53.60 | 44,599 | 0.0893 |

The six target matrices have rank six when flattened and stacked. Four routed heads cannot fit all six matrices exactly. This does not impose a specific classification ceiling. Prefix supervision and this basis limit what the experiment says about percolation in other architectures. See [group design](notes_b.md).

## C. External memory

Each fit receives 3 s. The local English grammar supplies 32 training queries, each with current and stale records. Salience uses $3D+2$ features and a double-precision ridge fit on the corresponding 64 labeled rows. With salience held fixed, a sigmoid channel gate learns via InfoNCE plus 0.2 times positive cosine distance. Fixed and linear penalties are $0.04$ and $0.04D/256$. The df method normalizes rows and bisects to target 16 within $10^{-9}$. This trace applies to the salience stage alone.

The encoder has a supplied synonym lexicon, structured slots, 64 status dimensions and increasing nuisance dimensions. Para measures exact top-1 berth recall for 128 unseen owner-item combinations in a 256-record conflict bank. The 32 separate literal needles each have a single correct record among 1,024, 2,048 or 4,096 shuffled eight-token records. These are external searches over pre-encoded records. See [memory design](notes_c.md).

| D | Fit | df | Train % | Para % | 8K % | 16K % | 32K % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | fixed | 40.444 | 100.00 | 95.05 | 100.00 | 97.92 | 97.92 |
| 256 | linear | 40.444 | 100.00 | 95.57 | 100.00 | 97.92 | 97.92 |
| 256 | df | 16.000 | 100.00 | 78.65 | 89.58 | 88.54 | 85.42 |
| 512 | fixed | 47.912 | 100.00 | 94.79 | 100.00 | 100.00 | 98.96 |
| 512 | linear | 39.308 | 100.00 | 91.93 | 97.92 | 97.92 | 96.88 |
| 512 | df | 16.000 | 100.00 | 69.79 | 89.58 | 88.54 | 86.46 |
| 1024 | fixed | 53.966 | 100.00 | 91.93 | 100.00 | 100.00 | 100.00 |
| 1024 | linear | 38.480 | 100.00 | 80.47 | 97.92 | 95.83 | 91.67 |
| 1024 | df | 16.000 | 100.00 | 62.50 | 76.04 | 68.75 | 59.38 |

Gate 4 requires one method at D1024 with ≥90% mean paraphrase recall, ≥15 percentage points above fixed and perfect needles at all lengths on every seed. Fixed recall fell only from 95.05% to 91.93%, leaving at most 8.07 points of possible gain. Both candidates also fell below 90% and missed needles. The trace target held numerically. Fixing the trace leaves the relative scale of cosine and salience free to change, as shown in the appendix.

At D256 fixed and linear use identical penalties. Their slight recall difference comes from two additional correct answers in the shorter linear run on seed 303. This illustrates sensitivity to the update count under fixed time.

| D | Seed | Fit | Steps | λ | df | Para % | 8K % | 16K % | 32K % | W | tok/J | Wh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 101 | fixed | 2824 | 0.04000 | 40.507 | 96.88 | 100.00 | 100.00 | 100.00 | 26.37 | 27,415 | 0.0220 |
| 256 | 101 | linear | 3176 | 0.04000 | 40.507 | 96.88 | 100.00 | 100.00 | 100.00 | 22.34 | 36,399 | 0.0186 |
| 256 | 101 | df | 3256 | 0.04039 | 16.000 | 90.62 | 93.75 | 93.75 | 93.75 | 22.36 | 37,252 | 0.0187 |
| 256 | 202 | fixed | 2144 | 0.04000 | 40.483 | 96.88 | 100.00 | 93.75 | 93.75 | 21.62 | 25,376 | 0.0180 |
| 256 | 202 | linear | 2068 | 0.04000 | 40.483 | 96.88 | 100.00 | 93.75 | 93.75 | 21.95 | 24,116 | 0.0183 |
| 256 | 202 | df | 2068 | 0.04007 | 16.000 | 83.59 | 81.25 | 78.12 | 75.00 | 21.57 | 24,523 | 0.0180 |
| 256 | 303 | fixed | 1960 | 0.04000 | 40.341 | 91.41 | 100.00 | 100.00 | 100.00 | 21.53 | 23,298 | 0.0180 |
| 256 | 303 | linear | 1844 | 0.04000 | 40.341 | 92.97 | 100.00 | 100.00 | 100.00 | 21.51 | 21,921 | 0.0180 |
| 256 | 303 | df | 2088 | 0.04026 | 16.000 | 61.72 | 93.75 | 93.75 | 87.50 | 21.95 | 24,356 | 0.0183 |
| 512 | 101 | fixed | 3120 | 0.04000 | 48.058 | 96.09 | 100.00 | 100.00 | 100.00 | 22.82 | 34,978 | 0.0190 |
| 512 | 101 | linear | 3048 | 0.08000 | 39.437 | 93.75 | 100.00 | 100.00 | 100.00 | 22.70 | 34,361 | 0.0189 |
| 512 | 101 | df | 3240 | 0.04086 | 16.000 | 79.69 | 90.62 | 90.62 | 87.50 | 22.87 | 36,242 | 0.0191 |
| 512 | 202 | fixed | 2072 | 0.04000 | 47.898 | 96.88 | 100.00 | 100.00 | 96.88 | 22.17 | 23,919 | 0.0185 |
| 512 | 202 | linear | 2032 | 0.08000 | 39.328 | 93.75 | 93.75 | 93.75 | 90.62 | 22.13 | 23,502 | 0.0185 |
| 512 | 202 | df | 2104 | 0.04028 | 16.000 | 78.12 | 87.50 | 84.38 | 81.25 | 22.05 | 24,427 | 0.0184 |
| 512 | 303 | fixed | 2040 | 0.04000 | 47.782 | 91.41 | 100.00 | 100.00 | 100.00 | 21.91 | 23,833 | 0.0183 |
| 512 | 303 | linear | 2004 | 0.08000 | 39.160 | 88.28 | 100.00 | 100.00 | 100.00 | 22.03 | 23,270 | 0.0184 |
| 512 | 303 | df | 2132 | 0.04047 | 16.000 | 51.56 | 90.62 | 90.62 | 90.62 | 22.08 | 24,704 | 0.0184 |
| 1024 | 101 | fixed | 2404 | 0.04000 | 54.139 | 95.31 | 100.00 | 100.00 | 100.00 | 23.54 | 26,143 | 0.0196 |
| 1024 | 101 | linear | 2248 | 0.16000 | 38.674 | 90.62 | 96.88 | 96.88 | 96.88 | 23.15 | 24,820 | 0.0193 |
| 1024 | 101 | df | 3212 | 0.04078 | 16.000 | 76.56 | 90.62 | 84.38 | 81.25 | 23.58 | 34,855 | 0.0197 |
| 1024 | 202 | fixed | 2112 | 0.04000 | 53.888 | 94.53 | 100.00 | 100.00 | 100.00 | 22.75 | 23,746 | 0.0190 |
| 1024 | 202 | linear | 2172 | 0.16000 | 38.408 | 83.59 | 96.88 | 96.88 | 84.38 | 23.03 | 24,141 | 0.0192 |
| 1024 | 202 | df | 2144 | 0.04023 | 16.000 | 67.19 | 75.00 | 71.88 | 62.50 | 23.01 | 23,809 | 0.0192 |
| 1024 | 303 | fixed | 1976 | 0.04000 | 53.871 | 85.94 | 100.00 | 100.00 | 100.00 | 22.71 | 22,272 | 0.0189 |
| 1024 | 303 | linear | 2112 | 0.16000 | 38.358 | 67.19 | 100.00 | 93.75 | 93.75 | 22.73 | 23,753 | 0.0190 |
| 1024 | 303 | df | 2032 | 0.04026 | 16.000 | 43.75 | 62.50 | 50.00 | 34.38 | 22.88 | 22,730 | 0.0191 |

## Measurement and audit

Gate 5 required positive telemetry for each trial, at least two samples per second, duration within 0% to +1% of target, all memory peaks below 5,632 MiB, a clean exit below 50 MiB, zero allocation at cleanup, zero OOMs, a process under 900 s and R4 verification with adversarial checks.

NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB), driver 615.78.08, PyTorch 2.15.0+cu132, CUDA 13.2. The 57 synchronized training windows totaled 477.113 s and 7.8323 Wh. Process time through cleanup was 490.20 s. Largest overshoot was 0.207% against the 1% limit. Peak allocated / reserved / sampled board memory was 280.85 / 368.00 / 895.19 MiB. Allocator fraction 0.70, 0 OOMs, 0 live allocated bytes at cleanup. Pre/post process `nvidia-smi` reported 2 / 2 MiB. The guard returned 0.

NVML supplied 9,596 timestamped board power samples in timed windows, nominally every 50 ms plus endpoints. The trapezoidal integral uses actual sample spacing. W is mean board power, Wh is window energy, and tok/J counts training tokens per joule. A counts predicted bytes, B counts input symbols, and C counts source-token equivalents for reused features. Compare efficiency only within a regime. Setup, evaluation and cleanup are excluded from energy. Board readings include idle draw, firmware smoothing and possible spill across short windows. They omit host energy. The board peak is sampled, while allocator peaks are high-water marks. Short-run timing and thermal variation affect steps. Matched time does not imply identical training samples.

[Energy including J/token](results/nvml_energy.csv) | [A and B data](results/arms.csv) | [Memory data](results/wmem_scaling.csv) | [Raw traces](results/raw/) | [Summary](results/summary.json) | [R4 evidence](R4.txt) 

Both verification scripts produced identical stdout and empty stderr in all three modes. The independent audit integrates recorded powers using fractions, reconstructs decisions from counts and raw metrics, and rejects malformed or mutated evidence. These checks cover arithmetic and record consistency. They cannot independently authenticate sensor provenance or certify the learned models globally.
