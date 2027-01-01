# RoPE commutant gauge folds: exact bounds, a zero-cost table gauge, and hybrid MLA conditioning

This study packages exact algebra for attention score conditioning under rotary
position embeddings (RoPE). It states which weight folds preserve every score,
proves sharp lower bounds on the conditioning they can reach, and gives a
precomputed per-position table gauge that escapes the weight-fold barrier at
zero extra arithmetic per score. Two CPU verifiers check every claim; no GPU
work is claimed.

## The three-tier commutant dichotomy

| Tier | Head type | Legal zero-cost fold | Sharp floor of $\kappa_F = \|QG\|_F\,\|KG^{-T}\|_F / \|S\|_F$ |
| --- | --- | --- | --- |
| 1 | NoPE or MLA latent | full $GL(d)$ | $\|QK^T\|_* / \|S\|_F$ (nuclear norm of the fixed product) |
| 2 | RoPE, distinct frequencies | $(\mathbb{R}_{>0} \times SO(2))^{d/2}$ per plane | $\sum_m \|Q_m\|_F \|K_m\|_F / \|S\|_F$ |
| 3 | fold rejected or illegal | none | key centring plus certified routing, $O(Nd)$ |

Tier 2 is the exact commutant. With pairwise distinct, non-aliased frequencies
each rotary plane has eigenvalues $e^{\pm i\theta_m}$, so a commuting operator
preserves every eigenline.

Reality pairs the two scalars by conjugation, leaving one positive scale times
one rotation per plane. A full $GL(d)$ fold before RoPE is an equivariance
break, not a gauge: recorded score relative error $1.001$ against
$3.2 \times 10^{-16}$ for a legal similitude fold.

## Sharp fixed-score lower bound

For a fixed nonzero score matrix $S$, every legal rotary block leaves
within-plane singular value ratios unchanged, and Cauchy-Schwarz across blocks
gives the infimum

$$\inf_G \|QG\|_F \|KG^{-T}\|_F = \|Q_0 K_0^T\|_* + \sum_m \|Q_m\|_F \|K_m\|_F,$$

attained by balancing each plane with $r_m^2 = \|K_m\|_F / \|Q_m\|_F$ and, on
the unrotated block, by a thin-SVD split.

The nuclear term must be taken on the fixed product $QK^T$. The transposed
product $Q^T K$ is a different quantity: the witness $Q = e_1$, $K = e_2$ as
two-by-one matrices gives $0$ against $1$, and an earlier bench computed
exactly that wrong product.

Thin QR gives the correct smaller calculation $\|R_Q R_K^T\|_*$ by orthogonal
invariance, checked against direct SVD on random pairs.

## The intraplane-axis barrier

On one plane take $Q = \mathrm{diag}(\lambda, 1/\lambda)$, $K = Q^{-T}$. Every
commutant gauge $G = r\,\mathrm{Rot}(\phi)$ leaves
$\kappa_F = (\lambda^2 + \lambda^{-2})/\sqrt{2}$ unchanged; at $\lambda = 50$
that is $1767.767236$ with spread below $10^{-12}$ over random gauges.

The illegal opposite-axis balance reaches $\sqrt{2}$ but fails the commutator
test and changes the rotated scores. Recorded benchmark (seed 482): static
$3970.550 \to 3963.658$ under the best similitude, rotated $10.437094 \to
10.418979$.

Weight-only folds cannot repair intraplane skew; RoPE mixes the axes without
moving the gauge into the commutant.

## The zero extra arithmetic table gauge

Fold $H$ through the position map by precomputing one $2 \times 2$ table per
position and plane. Column-vector convention, queries left-multiplied:

$$(H R_i q_i)^T (H^{-T} R_j k_j) = q_i^T R_i^T H^T H^{-T} R_j k_j = (R_i q_i)^T (R_j k_j),$$

because $H^T H^{-T} = I$. No commutation is needed: $H$ sits after the rotation
inside the table, so $H$ may be any invertible per-plane matrix, including
full $GL(2)$.

The row-vector convention right-multiplies instead: $q_i (R_i H)$ and
$k_j (R_j H^{-T})$. The multiplication order differs between conventions and
the wrong order breaks the identity; both orders and both failure modes are
tested in the shipped verifiers.

Arithmetic is unchanged: a general $2 \times 2$ matrix-vector product costs 4
multiplies and 2 adds, exactly the count of a rotation $(cx - sy,\; sx + cy)$.

The honest cost is memory: 8 table coefficients per position and plane (4 query
plus 4 key) against 2 ($\cos\theta, \sin\theta$) for plain RoPE. No wall-clock
speed claim is made without a GPU hardware benchmark.

What the gauge buys: per-plane $H$ can reach the per-plane nuclear floor
$\sum_m \|A_m B_m^T\|_*$ on the rotated features $A_m, B_m$, which lies below
the weight-only bound.

Recorded seed-482 ladder on the intraplane ensemble: raw $10.437094$,
weight-only similitude $10.418979$, table gauge $6.759184$, unrestricted
post-hoc $GL$ floor $6.458056$ (the last is not a fold).

## Hybrid MLA and shared GQA gauges

A hybrid head decouples: full $GL(d_0)$ on the NoPE latent block, per-plane
similitude on the rotary block. The sharp floor becomes
$(\|Q_0 K_0^T\|_* + \sum_m \|Q_m\|_F \|K_m\|_F)/\|S\|_F$.

It is attained by the thin-SVD split on the latent block plus per-plane
balancing. Recorded benchmark: $482.844160 \to 5.545411$ at score relative
error $1.3 \times 10^{-15}$.

A shared key takes one common gauge on every paired query head; the score
identity is algebraic per pair, so a single $G$ serves all heads (recorded
shared-gauge score relative error about $1.2 \times 10^{-10}$).

## QK-Norm: the editable-gain grouping optimum

With RMS normalisation followed by editable diagonal gains $D_q, D_k$, a target
gauge $G$ folds exactly when $G^T D_q^2 G$ and $G^{-1} D_k^2 G^{-T}$ are both
diagonal.

Writing $A = |D_q|$, the query condition forces $G = A^{-1} O T$ with $O$
orthogonal and $T$ positive diagonal, and the key condition forces
$O^T (D_q D_k)^2 O$ diagonal, so $O$ may mix only coordinates with equal
$|\gamma_{q,i} \gamma_{k,i}|$.

The sharp infimum is then

$$\Big(\sum_g \|Q_g K_g^T\|_* + \sum_m \|Q_m\|_F \|K_m\|_F\Big) / \|S\|_F,$$

with one nuclear term per equal-product group $g$. Exact witness: post-gain
$Q = [[1,1],[0,1]]$, $K = Q^{-T}$ with gain products $1$ and $2$ gives
constrained column sum $2$ against the unrestricted nuclear floor $\sqrt{2}$;
distinct products permit only scaled permutations.

Recorded placement tests: a $GL$ fold before RMS changes the exact softmax
(L1 $0.720$), an orthogonal fold before RMS does not (L1 $2.7 \times 10^{-16}$),
and a diagonal absorbed into the post-norm gain is exact
(L1 $1.3 \times 10^{-16}$) but moved the BF16 top-1 flip rate
$0.03125 \to 0.05208$ on that draw.

## Bridge to certified routing

When a fold is rejected or illegal, the fallback is arithmetic, not algebra.
Key centring subtracts one common vector $c$ from every key: each row score
shifts by $q_i \cdot c / \sqrt{d}$, so softmax and argmax are exact and the
cost is $O(Nd)$.

A certified top-1 router encloses each score in an interval $[L_{ij}, U_{ij}]$
and certifies winner $t$ exactly when $L_{it} > \max_{j \neq t} U_{ij}$.
Unresolved rows take a two-limb repair ($q \approx q_0 + q_1$,
$k \approx k_0 + k_1$, three products) with the omitted low-low term enclosed
by $\|q_1\| \|k_1\|$.

Issue #123 tracks the certified RNS and Schur kernels and issue #124 the
exact-mantissa attention study; this package supplies the algebraic gate that
decides when those paths fire.

## Files

| File | Role |
| --- | --- |
| `verify_rope_commutant_gauge.py` | R4 verifier: commutant, bounds, barrier, table gauge in both conventions, hybrid MLA, GQA, QK-Norm grouping |
| `independent_oracle_rope_commutant.py` | zero-shared-code oracle: nullspace commutant test, nuclear floor, table ladder, hybrid, grouping, BF16/FP16 router |
| `SHA256SUMS.txt` | checksums over the files above and this README |

## Reproduce

Python 3.10 or later with NumPy, CPU only. Run from this directory:

```sh
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS.txt
python3 -I -B verify_rope_commutant_gauge.py
python3 -I -B independent_oracle_rope_commutant.py
```

Each script also runs under `-I -O -B` and `-I -B -W error` with byte-identical
stdout, zero stderr and exit code 0. Every check reports through a counter and
the exit code equals the failure count.

## Verification summary

Shipped verifier (seed 20260101), 40 of 40 checks pass: table gauge score
relative error $5.2 \times 10^{-16}$ (column) and $4.3 \times 10^{-16}$ (row).

Its conditioning ladder reads raw $60.826649$, weight-only $60.768650$, table
$3.311004$, full $GL$ floor $3.221794$; hybrid MLA $521.554172 \to 4.002941$
matching the decoupled bound to $10^{-16}$.

Independent oracle (seed 977311), 32 of 32 checks pass: commutant nullspace
dimension equals $d$ with plane-block-diagonal basis; table invariance
$3.5 \times 10^{-16}$; hybrid $28.263330 \to 2.273074$.

BF16 top-1 flip $0.2422 \to 0.0000$ under centring with router fraction
$0.1641$ and certified rows agreeing with the reference on 107 of 128 rows;
FP16 $0.0781 \to 0.0000$.

## Scope and limits

CPU-only verification on fixed seeds; no GPU work, no wall-clock or energy
claims. Recorded benchmark numbers come from a fixed seed-482 replay and are
quoted with that provenance; the shipped scripts re-verify the same identities
on fresh seeds and print their own ladders.

The table gauge trades 8 against 2 coefficients of table memory per position
and plane for its larger gauge group; the arithmetic per score is unchanged.
The router interval uses the simple $(2u + u^2)\|q_i\|\|k_j\|/\sqrt{d}$ form,
validated elementwise on each draw, and the two-limb repair omits the low-low
product, which is enclosed separately.
