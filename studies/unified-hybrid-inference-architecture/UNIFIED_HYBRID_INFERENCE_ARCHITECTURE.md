# A guarded recurrent state with reversible boundary queries

**Result.** A single causal component can feed a quantized graph answer back
into a switched non-normal state, change the graph's routing on a threshold,
and activate an extra state lane without changing any old outputs or protected
answers. The construction below realizes this for 65,536 binary events.

A completed record of **80 bytes** is optimal for its 63 path queries with
single-error correction and double-error rejection.

| Question | Exact answer | Scope |
|---|---|---|
| Can switching amplify bounded perturbations without limit? | Theorem 1 gives a finite product criterion and a separate test for actual state caps. | Legal words, common coordinates, explicit disturbance model |
| How long can a finite recurrent memory retain a fact? | Theorem 2 gives a sharp separation bound under a resolution hypothesis. Rounding alone allows permanent fixed points. | Declared decoder, suffix and precision |
| Can width grow with an active incoming signal and zero shock? | Theorem 3 gives a projection identity and a matrix Schur complement. | Old computation and all its control inputs preserved |
| Can the full symplectic lift strictly contract? | No. Its volume constraint forbids it. | Keep the conjugate variables outside the contracting recurrence or certify a modified map. |

**NO_FORCED_LINK.** These are algebraic results and an executable integer
reference. Throughput, wall time, memory traffic, learned operand accuracy,
training improvements and perplexity remain unmeasured. The proposed device
contract is in §8. The [verifier](verify_unified_hybrid_inference.py) has no
data or package dependencies beyond the standard library.

## 1. State, clocks and trust boundary

Use the unambiguous causal task $b_0=0$, $b_i\in\{0,1\}$. At event $i$ the
resolver authorizes exactly the stamped edge
$\mathrm{LINK}(i-1,i,b_{i-1}b_i)$. Let $p=65521$. Boundary $j$ asks for the
sum of edge labels through tile $j$ modulo $p$, equivalently the difference of
path potentials at that endpoint and vertex zero.

The widths are $(1056)^{\times62},64$. The continuous state is real-valued at
discrete ticks. The reference takes one tick per **tile**, with the event
accumulator running inside each tick. There are 63 ticks. On individual events
before a boundary the recurrent state holds.

Stability per tick need only be rescaled by the bounded interval between
ticks.

**Index convention.** Use the boundary addendum's $T$ binary events plus
the fixed sentinel $b_0$, hence $T$ edges and an inclusive end stamp.
The graph layer's alternative $T$-vertex example uses $T-1$ edges and a
strict end filter. Adapt by supplying the extra sentinel vertex and
reading through stamp $i$ with exclusive limit $i+1$. On all ones,
dropping the final edge changes the last residue from 14 to 13.

The semantic reader proposes, the deterministic graph validates, and the
reversible evaluator translates a separate answer register. Authority and
order come from the input port. A missing, ambiguous, late or malformed
proposal cannot commit. A probabilistic reader needs its own operand tests.

Above this component a closed feature latch returns the original object before
evaluating the side expression. Shadow writes, random streams, caches and
normalization statistics must be isolated. An open latch needs its own quality
test.

### The coupled step

Write $g=(j,b,W,Y,T)$ for completed tile count, last bit, record, two
canonical answer registers and borrowed tape. $W$ encodes 63 count digits,
with zero padding for future tiles. For fixed input port
$u=(j+1,b_{\rm in},\text{tile})$, use the following transaction on $(x,g)$.

1. Validate the port, clock, carry, state ranges and record. Correct into a
   private copy. Reject a detected double error without releasing data. Check
   digit feasibility, compatibility of the completed prefix with the carry, and
   the unused zero tail.

2. Freeze $h=1[x_0+x_1\ge0]$ on the old state. Form the true edge count $d$
   including the crossing edge. Add $d$ to the vacant digit and re-encode. Retain
   the port and $h$ through the inverse if undo is required.

3. Use the reversible read in §5 to add the new prefix $A$ to $Y_0$ modulo $p$.
   The exposed answer is the modular difference from the old $Y_0$, taken before
   a conditional swap of the two registers by $h$. Let $Y'$ denote the routed
   pair. Check tape restoration.

4. Set $s=2(Y'_0\bmod2)-1$ and $z=2((Y'_0+Y'_1)\bmod2)-1$. Compute
   $x'=Q(M(s)x+f(s,z))$ with the checks below. Publish all fields together,
   including the new last bit and clock. On any veto the input image remains
   unchanged and the status has no answer. Rejection is an explicit halt or
   retry, never a silently consumed event.

This defines $H$ with one direction of the loop using a pre-step observation.
There is no instantaneous fixed-point equation. A general branch may also
choose a dwell or another certified block. It must pass the **joint** test
on the matrix actually used. A disagreeing nominal policy and rounded gate
veto the candidate if both guarantees are requested.

For fixed controls, the logical graph operation has a left inverse. Unswap,
undo the read on the updated digits, subtract $d$ in the tile radix, restore
the retained incoming bit and decrement the clock. This is a bijection between
the legal input set and its image.

Vacant-cell addition extends to a permutation on the full product of digit
rings. The fixed-clock evaluation and swap are permutations on their register
spaces. An ordinary overwritten carry, a corrected physical error pattern and
a rounded continuous state cannot in general be recovered from the output.

No inverse of the entire hybrid system is assumed. Reversing many writes
requires retained ports or replay and control witnesses, charged separately.

## 2. Theorem 1 - switching, transient gain and hard caps

Three safety properties answer different questions. The following tests give
necessary and sufficient conditions for each with its own quantifiers.

### 2.1 Robust bounded gain under legal switching

Let $\mathcal L$ be a factor-closed language of legal matrix words in common
coordinates, with bounded one-step norms. Include all contiguous segments of
runs permitted by the graph, thresholds, dwell policy and recalibration. Allow
arbitrarily long operation when asking an infinite-horizon question.

For a single finite stream one can simply test its finite prefixes. Write
$\Phi(i,j)=M_i\cdots M_{j+1}$ and $a_n=\sup_{\mathcal
L,\,|w|=n}\|\Phi(n,0)\|_2$, with $a_0=1$ and an empty positive-length supremum
taken as zero.

The following are equivalent.

* A single $K\ge1$ bounds every state on every such word for
  $\|x_0\|\le1$ and **arbitrary independent** additive disturbances
  $\|d_i\|\le1$ in $x_i=M_i x_{i-1}+d_i$. The word is fixed during this test.
* There exists $m\ge1$ with $a_m<1$.
* All legal homogeneous products decay uniformly exponentially.

**Proof.** With a bounded response, $v_i=\Phi(i,0)v$ has norm at most $K$ for
every unit $v$. Start from zero and choose $d_i=v_i/K$. At step $n$ the state
is $n v_n/K$ by composition, so $a_n\le K^2/n$. Choose $m>K^2$. Conversely,
split any word into length-$m$ blocks and a remainder.

With $\alpha=a_m$ and $D=\max_{0\le j<m} a_j$ this gives $a_n\le
D\alpha^{\lfloor n/m\rfloor}$. The bound also covers finite extinction when
$\alpha=0$. Exponential decay gives a summable tail. In particular,

$$
\|x_n\|\le D\alpha^{\lfloor n/m\rfloor}\|x_0\|
       + \frac{mD}{1-\alpha}\sup_i\|d_i\|.
$$

For a finite menu and given $m$, test each legal product by
$I-\Phi^\top\Phi\succ0$. Searching for $m$ has no claimed termination bound on
unsafe inputs. A superset of legal words yields a sufficient certificate for
the actual language. Taking all words is safe but may reject a safe schedule.

Bounded quantization residuals count as disturbances. If errors can change a
branch, the language must contain those changed words as well. Necessity here
uses the independent disturbance quantifier. A particular forcing might avoid
the growing subspace, even identically.

### 2.2 Strict absence of one-step homogeneous growth

Require a strict uniform decrease on every nonzero vector of every offered
branch. In a finite menu this holds **iff** every full complement $P-M^\top P
M$ is positive definite in the same prescribed $P\succ0$. This follows by the
quadratic form and compactness of the unit sphere, then the finite maximum.

For transition-dependent metrics test $P_g-M^\top P_{g'}M\succ0$ on each edge,
with uniform equivalence to the reference metric and uniform slack. Metric
changes can still allow transient Euclidean gain. Use $P=I$ for the Euclidean
contract.

For $M=((a,b),(c,d))$, let
$P_1=1-a^2-c^2$, $P_2=1-b^2-d^2$, $H=ab+cd$.
The exact gate is $P_1,P_2,\Delta>0$, where

$$
\Delta=P_1P_2-H^2
=1-a^2-b^2-c^2-d^2+(ad-bc)^2.
$$

All three nonnegative give the weak test. Equality gives no strict margin. For
higher dimensions use full symmetric elimination with positive pivots. A
positive determinant alone accepts $2I$. A finite strict Euclidean menu
implies §2.1 with $m=1$.

With a common general metric and contraction factor $q<1$ in that metric,
$\|\Phi_n\|_2\le\sqrt{\kappa_2(P)}q^n$ by the two extreme eigenvalue bounds.
Choose a sufficiently large $m$ for Euclidean contraction. A nilpotent matrix
disproves the converse to the one-step test.

An infinite family of individually strict gates also needs uniform control.
With $x_0=0$, $x_t=t x_{t-1}/(t+1)+1$ gives $t(t+3)/(2(t+1))$.

### 2.3 Exact safety on the realized hybrid

Let $\mathcal S$ encode valid records, tape and address invariants, the
permitted states and caps. Let $\mathcal R_0$ be the initial set. Iterate
$\mathcal R_{i+1}=\mathcal R_i\cup H(\mathcal R_i,U)$ including all allowed
inputs, fault outcomes and enabled transitions.

Treat an unexpected reject, bad answer, budget violation or forbidden
intermediate write as a distinguished bad state. An expected double rejection
is a terminal safe status only if there is no publication.

Then **all runs are safe iff** the union stays in $\mathcal S$, equivalently
iff some inductive subset of $\mathcal S$ contains $\mathcal R_0$. Induction
proves sufficiency and the reachable union itself proves necessity. Finite
words and fixed-width registers give a finite closure algorithm.

This test includes correlated triggers and the actual quantizer.

A useful exact specialization avoids state enumeration. To make a declared box
invariant for **every** point in it, intersect it with the feasible branch
cells. For affine updates on nonempty bounded polyhedral cells, check each
closed output inequality at every vertex of the cell closure.

Linear support and convex energy attain their maxima there. Continuity handles
excluded faces for weak inequalities. Treat tie cells by the actual
comparator. For a finite lattice take the hull of the actual cell points or
enumerate. A monotone componentwise rounder can be applied to the scalar
extrema on a closed box.

For a full symmetric box $|x_i|\le l_i$ with independent input intervals
$|f_i|\le d_i$ the sharp unrounded test is

$$
\sum_j |M_{ij}|l_j+d_i\le l_i\quad\text{for every row}.
$$

Sign choices attain each extremum. Replacing a correlated policy by independent
signs can make this test conservative for reachability. Check channel amplitude
and energy separately. $B<C$ alone has no stability content and even compares
different physical quantities without normalization.

### 2.4 Minimal switched counterexample

Let $U=((0,2),(0,0))$, $M_0=U$, $M_1=U^\top$. A graph bit $g$ selects $M_g$
and adds $e_{g+1}/4$ in one-based vector notation. Toggle $g$ when the old
coordinate sum is positive. Start with $g=0,x=e_2/2$. Every toggle is a
permutation. Both fixed matrices square to zero, yet
$M_1M_0=\operatorname{diag}(0,4)$.

The active amplitude follows $t'=2t+1/4$, so $t_k=(3\cdot2^k-1)/4$. It crosses
the energy cap 2 at step 2 despite an injection of norm $1/4$. Freeze the
toggle alone and the amplitude is $5/4$, then $1/4$ forever. Each separate
mode even contracts in its own metric, $\operatorname{diag}(1,8)$ for $U$ and
the reverse for its transpose.

This is minimal in dimension and mode count for an unbounded switching example
with a finite Schur menu and bounded forcing. In dimension one the largest
absolute multiplier is below one. A single fixed Schur matrix has summable
powers by its Jordan form. A single graph bit suffices for two modes.

No bounded additive summary can produce this runaway behind a uniform common
contraction. Thresholds can still spoil agreement between nearby runs, since
they are discontinuous.

## 3. A certified instance and the limits of the other controllers

### 3.1 Active feedback, routing and growth

Take the old two coordinates $x_0,x_1$ and an initially dormant $x_2=0$.
The reference uses $x=(1/8,-1/4,0)$ initially, both registers zero, and an
empty padded record. Let $\lambda=1023/1024$, $c=s/64$ and $e=0$ until
21 completed tiles, then $e=1/64$. The map is

$$
M=\begin{pmatrix}\lambda&0&0\\c&1/2&0\\e&0&1/2\end{pmatrix},
\qquad f=(s/1024,z/4,0)^\top.
$$

The first row realizes an unstable plant $5x_0/4$ with feedback
$u_f=-257x_0/1024+s/1024$. On the box $l=(1,3/4,1/4)$ this gives
$|u_f|\le129/512=B$. The three output bounds before rounding are
$1,41/64,9/64$. The grid has step $1/1024$, nearest with half ties away from
zero. The box faces are on the grid, so it remains invariant.

Each coordinate error is at most $1/2048$. The energy stays $\le13/8<2=C$ at
every tick. In particular the reference satisfies $B<C$.

Eliminating the two secondary coordinates gives the exact joint inequality

$$
c^2+e^2 < (1-\lambda^2)(1-1/4).
$$

In units of $1/1024^2$, the two active couplings cost $512$ against
$3\cdot2047/4$. This also covers the matched nulls $c=0$ or $e=0$.
The finite switched menu therefore passes §2.2 before state rounding.
Rounding contributes the bounded residual above. Both directions of the
loop remain active, and the graph facts are independent of the routing.

The direct diagonal control uses $c=e=0$ and a second input $z/2$.
A sustained $s=1$ holds $x_0=1$ exactly in the rational model.
With no refresh a unit pulse decays as $\lambda^k$, still above $3/5$
at 512. Removing feedback on that pulse breaches $C$ at step 2.
Alternating references can remain within budget and miss the target by
at least $1/4$ at 512. These are distinct retention tests.

### 3.2 Schur feedback in a different metric

The alternative controller
$L=((5/4,1),(-g,1/4))$ with input $(c_f,1)d$ is Schur precisely when
$3/16<g<11/16$ by testing the characteristic polynomial at $1,-1$
and the determinant. At $g=1/2$ put

$$
T=\begin{pmatrix}1/2&1\\1/2&0\end{pmatrix},\quad
P=T^\top T,\qquad
TLT^{-1}=\begin{pmatrix}3/4&-1/2\\1/2&3/4\end{pmatrix}.
$$

Thus $L^\top P L=(13/16)P$. Its raw Euclidean defect has determinant
$-311/256$. Alternating $L$ with $L^\top$, each stable in its own metric,
introduces the expanding product $L^\top L$. Store the transformed state
throughout, transform the forcing and triggers as well, or certify every
conversion in the full product.

With $c_f=-1/2$, $\ell=(1/2,1/4)$ and $v=(x,y)$, $\ell(v'-v)=(5/16)y$ by
substitution. The input norm squared in $P$ and the dual norm squared of
$\ell$ are both $5/8$. From rest with $|d|\le1$, $\sqrt{13/16}<10/11$ gives
energy at most $605/8$ and by telescoping
$|\sum_{j=m}^{n-1}y_j|\le2\cdot11(5/8)/(5/16)=44$. This uses its own budget.

It cannot be inserted unchanged into the $C=2$ instance. For $c_f=0$ the DC
gain $-4/5$ improves in magnitude on $4/3$, yet the squared gain at the
quarter frequency is $656/585>1>16/17$ from $(\xi-5/4)/((\xi-5/4)(\xi-1/4)+g)$
at $\xi=i$. DC attenuation does not certify a uniformly attenuating port.

### 3.3 Two dwell schedules and the symplectic obstruction

For $U=((1,4/3),(0,1))$, $v=99/100$, $D=\operatorname{diag}(v^9,v)$,
let $z=v^{2k}$, $k\ge1$. Direct multiplication gives the two-pass block
$R_k=(U^{-1}D^kU)D^k=((z^9,(4/3)(z^5-z)),(0,z))$. In reversed rate
order its diagonal is $(z,z^9)$ and its shear is $(4/3)(z^5-z^9)$.
For an upper triangle the determinant test reduces to
$(1-a^2)(1-d^2)-b^2$. The verifier evaluates all signs through 31.

| Order | Strict contraction | Expansive |
|---|---|---|
| $v^9,v$ | 1-3 and every $k\ge18$ | 4-17 |
| $v,v^9$ | every positive integer | none |

For $k\ge32$, the respective squared Frobenius bounds
$z^{18}+(25/9)z^2$ and $z^2+z^{18}+(16/9)z^{10}$ are below one already at
$z=v^{64}$. When $\Delta<0$ and $P_1>0$, the vector $(H/P_1,1)$ has input
minus output energy $\Delta/P_1<0$. All eigenvalues still have magnitude
below one. Dwell inside the window permits expansion. Repeated use of one
fixed Schur block still decays asymptotically.

A separate **one-pass** family is $R=((r,4(r-t)),(0,t))$ for
$r=(3/4)^k,t=(1/4)^k$. Its expansive window is 1-4, with squared gain $65/16$
on $e_2$ at 1. Check 5 directly and use $\|R\|_F^2\le18(9/16)^k<1$ for
$k\ge6$.

For $J_4=((0,I),(-I,0))$ in block notation, the cotangent lift
$S=\operatorname{diag}(R,R^{-\top})$ satisfies $S^\top J_4S=J_4$ by
multiplication. The last coordinate direction grows by $4^k$.

More generally $|\det S|=1$ contradicts strict contraction in any fixed
positive metric, since every singular value of the conjugated map would be
below one. A valid use is a finite diagnostic or a restriction to the
invariant zero-dual subspace with no dual forcing.

A damped full map must be certified afresh and loses exact symplecticity. The
ABI uses the contracting primal state only.

## 4. Theorem 2 - information and retention

### 4.1 What contraction can prove

For an initial pair of states of distance at most $D_0$, assume a common
suffix shrinks their distance to at most $D_0 r^L$ with $0<r<1$.
For an unrounded affine recurrence with the same inputs, coefficients
and bias on the suffix, subtract the two recurrences. Submultiplicativity
gives this bound whenever every linear factor has norm at most $r$.
If distinct recoverable answers require separation $\delta>0$, then

$$
L\le \left\lfloor\frac{\log(D_0/\delta)}{\log(1/r)}\right\rfloor
$$

whenever the pair is distinguishable. This follows directly from $\delta\le
D_0r^L$. If this distance bound holds for all pairs in an initial region of
diameter $D_0$, disjoint open balls of radius $\delta/2$ about state
representatives of distinct answers fit in a ball of radius $D_0r^L+\delta/2$
about one representative.

The number is at most $(1+2D_0r^L/\delta)^d$ in dimension $d$, also at most
$2^{B_{\rm live}}$ for finite storage. The pair bound is attainable along a
contracting scalar ray with exact evolution and the prescribed resolution. For
a scalar $b$-bit grid with $D_0/\delta=2^b-1$ the horizon is $O(b/\log(1/r))$.

On the pair $0,2^b-1$, integer floor halving retains distinction through $b-1$
steps and loses it at $b$, attaining the bound for this pair. The floor
operation need not contract all neighboring pairs.

**The linear factor need not contract the rounded pair.** With
round-to-nearest after each step, $Q(3x/4)$ fixes grid units 0 and 1 forever
despite the strict linear norm. Even infinite-precision decay can retain a
sign if there is no noise margin.

In general with per-state error $\epsilon$ the distance bound becomes
$D_0r^L+2\epsilon(1-r^L)/(1-r)$. The residual floor may exceed a grid spacing.
There is no unconditional forgetting theorem or task-independent separation
between finite recurrent architectures.

A fixed unguarded shear need not fail numerically either. For
$A=((9/10,0),(S,9/10))$, the impulse on $e_1$ transfers $Sk(9/10)^{k-1}$. At
$S=1$ it reaches $387420489/100000000$ at 9. At $S=33$ it exceeds the positive
signed-byte limit 127 first at 9 and is below one at 100. This is a range test
on the exact trajectory.

A different rounding policy can change the failure tick. At fixed nonzero $S$,
setting $r=1-1/n$ and $k=n\ge2$ gives arbitrarily large transfer since
$(1-1/n)^{n-1}\ge 1/3$ by the binomial series bound
$(1+1/(n-1))^{n-1}\le\sum_{j\ge0}1/j!\le3$. An actual exponential switching
failure is in §2.4.

### 4.2 Sharp count for the declared path interface

A deterministic summary may merge two histories iff they agree on every
permitted future answer, including any observable status or provenance.
Necessity uses a distinguishing query. Sufficiency uses a representative of
each equivalence class.

With $N$ completed answer classes this costs $\lceil\log_2 N\rceil$ bits, and
success on the entire query family under a uniform class prior is at most
$\min(1,2^{B_{\rm live}}/N)$. Count every accessible side channel. Independent
demands multiply the class count. Arbitrary exact binary replay alone needs
65,536 bits.

Here the decoder sees only a fixed-length record, fixed geometry and a
query after ingestion. Consecutive differences modulo $p$ recover ordinary
tile counts because $w<p$. For any incoming bit $b$, a count $0\le d<w$
is realized by $d+1-b$ ones then zeros. Carry the actual exit bit. Hence

$$
639\cdot2^{628}<2^{638}<639\cdot1056^{62}\cdot64,\qquad
1056^{62}\cdot64\le N\le1057^{62}\cdot65<2^{629}.
$$

Mixed-radix accumulation $q\gets(w+1)q+d$ and reverse division attain
629 bits. To recognize **exactly** the possible count vectors, maintain a
set of possible last bits, starting with $\{0\}$. Apply the following
transition to each possible entry and take the union.

| Count in width $w\ge2$ | Entry 0 | Entry 1 |
|---|---|---|
| $0$ through $w-2$ | both exits | both exits |
| $w-1$ | 1 | 0 |
| $w$ | impossible | 1 |

For the first row, an initial run followed by zeros realizes exit 0. For exit
1 use zeros then $d+1$ ones with at least one leading zero. At the top two
counts, a single interior zero between ones would lose two edges. The only
ways to lose just one are a zero entry followed by all ones or a final zero
after uninterrupted ones.

This proves the table. An empty set, leftover quotient or nonzero future digit
rejects. The verifier propagates the number of prefixes in each nonempty
subset state using each count once, avoiding multiplicity from distinct bit
streams.

For comparison the endpoint alone needs 16 bits. A run of $r+1$ ones then
zeros realizes every $0\le r<p$. Allowing all positions needs **53,174 bits**.
First differences recover the edge string, whose first bit is zero and whose
remaining bits avoid `101`. The outer ones force the middle edge.

Conversely set $c_1=c_{65537}=0$ and $b_i=c_i\lor c_{i+1}$. Avoidance ensures
$b_{i-1}b_i=c_i$. Starting at $(u,v,w)=(1,0,0)$ update $(u+w,u+v,v)$ for the
suffix states empty, `1` and `10` for 65,535 bits. The sum lies strictly
between $2^{53173}$ and $2^{53174}$. Lexicographic rank attains this storage
bound.

### 4.3 Sharp substitution budgets

Assume a reliable decoder, known length, substitutions only in the stored
record, and at most two distinct flipped positions between verified reads.
The decoder must return every clean answer and report a double error without
returning an answer. The lower bounds also apply to nonlinear codes.

| Service | Minimum bits | Lower bound | Construction |
|---|---:|---|---|
| Intact | 629 | Count above | Mixed radix |
| Detect one | 630 | Puncturing one coordinate must preserve distinctness | Even parity |
| Correct one | 639 | At length 638, disjoint radius-one balls require $639N\le2^{638}$, impossible even after padding a shorter code | Ten syndrome bits |
| Correct one and reject two | 640 | Distance at least four, then puncture one coordinate to retain distance three | Add overall parity |

At distance three a word one flip from the first codeword can be two from the
second. This proves the last necessity. Number bits from zero, low bit first.
Columns at bits 0-9 are $1,2,4,\ldots,512$. Data bits 10-638 have the
remaining positive nonpowers of two through 639 in increasing order. Bit 639
has column zero.

Choose the ten check bits to zero the XOR of all set-bit columns and bit 639
for overall even parity.

* Even parity and zero syndrome admit a clean word.
* Odd parity identifies a single error by column, including zero. Reject
  an unused column. Flip in private storage and validate the decoded rank.
* Even parity and nonzero syndrome reject. Two distinct columns always
  XOR to a nonzero value.

The error syndrome and parity depend only on the XOR difference. All 640
singles and $\binom{640}{2}=204480$ pairs are exercised on the wrapping
all-ones path. The final answer is $65535\bmod65521=14$. Three flips at 0, 1
and 10 of the zero word masquerade as a parity-bit flip and decode to last
count 1.

An authorized but semantically wrong payload can be a valid codeword. Scratch,
carry, metadata, frames, model weights, addresses, routing and decoder logic
require their own integrity assumptions. Check length before interpretation
and scrub a corrected record at commit.

Thus retrieval error on each declared clean or singly corrupted query is
**zero** at every boundary, including the last. A detected pair costs an
erasure. No recovery or availability promise is made on that event.
This separates the exact protected interface from a fading state below its
resolution limit, or any decoder with fewer than the necessary bits.

## 5. Clean computation, shells and storage accounting

### Reversible prefix evaluation

Put the validated counts in $d$ and let $F$ be inclusive prefix addition
over $\mathbb Z/p\mathbb Z$. For every borrowed 16-bit word $w$, split
$r=w\bmod p$, $o=\lfloor w/p\rfloor$. Keep the overflow flag unchanged.
On the residues a forward sweep adds row $i-1$ into row $i$ for
$i=1,\ldots,62$. Undo by descending subtractions. The answer is separate.

1. Apply $F$, subtract its target entry from the answer, then apply $F^{-1}$.
2. Translate by $d$, apply $F$, add its target entry, apply $F^{-1}$, undo
   the translation.

The net answer addition is $[F(r+d)-Fr]_j=[Fd]_j$ by linearity. Every slot is
restored including the 15 patterns with $w\ge p$. With $-d$ the same circuit
inverts the translation. All controls must stay fixed and the target of each
addition must be distinct from its source. Rejoin only at rest and reject any
$r+po>65535$.

Plain reduction aliases 0 with 65521. The test compares all 374 residue writes
for two different answers. Two swaps with live data can restore the endpoints
while leaking a different intermediate value. Endpoint equality alone misses
this.

At fixed old $x,u$, a family of permutations $G_i$ selected on disjoint cells
$C_i$ of the graph domain composes to a permutation **iff** the images
$G_i(C_i)$ partition that domain. Each restriction is injective. The image
condition is exactly uniqueness and coverage.

Selecting identity on bit 0 and toggle on bit 1 collapses both to zero.
Freezing a selector independent of the changing graph operand avoids the
collision here.

### Shell addressing and the two storage profiles

For a stamped edge at $i$, define $d=65536-i$ relative to the fixed end of the
stream. For $d>0$ use $(s,o)=(\lfloor\log_2 d\rfloor,d-2^s)$ with $2^s$ slots
in row $s$. Reconstruction $2^s+o$ proves injectivity. Reserve the head
$(16,0)$ for $d=0$. At a causal read require $i$ no larger than the committed
stamp.

This fixed-origin table avoids moving entries. A query expressed as a current
lag must first recover the exact stamp. A shell alone collapses 65,535
positive distances to 16 keys. Cyclically rotating offsets changes 65,534 of
the 65,536 records. No hash-only lookup is authorized.

The shell profile retains all edges and a 32-bit clock. Each little-endian row
is four unsigned 32-bit words $(i,i-1,i,2^{31}+b_{i-1}b_i)$. Require the exact
next stamp, valid path operands and vacancy. On undo require a matching last
row, clear it and decrement the clock. Stamp zero marks vacancy.

A one-write undo witness is 128+32 bits under these bounds. The full table
costs **1,048,576 bytes** plus the clock. The reference checks append,
retrieval and inverse on the mixed stream.

On the all-ones stream it also compares all committed boundaries against the
shell data and rolls back 1,056 staged rows at a simulated birth veto before
retry. The full table is optional for boundary-only queries.

If enabled together, stage the tile's rows privately or in a reserved
unpublished suffix, restore vacancies on abort and publish the clock last. No
future row may become visible to the reader.

| Quantity | Amount at 65,536 events | Meaning |
|---|---:|---|
| Protected completed record | 640 bits | Query-only persistent data |
| Original blocked working schedule | 3,759 bits | $1057+17(63)+17(63)+288+272$, including local parity, implicit predecessors |
| Extra explicit predecessors in that schedule | 756 bits | Two 6-bit entries per row |
| Scratch with overflow flags in flight | $17(63)=1071$ bits | Included once where that schedule is used |
| Single-answer endpoint audit | $16(63)+16=1024$ bits | One tape snapshot and one answer, separate from a full write trace |
| Proposed recurrent state image | 96 bytes | Includes the 80-byte record, see §8 |

The 3,759-bit schedule uses $B=\lceil\sqrt{T\lceil\log_2(T+1)\rceil}\rceil$
and $K=\lceil T/B\rceil$, hence $O(\sqrt{T\log T})$ bits with supplied
geometry. It does not include the proposed wire buffers. At fixed geometry the
stream needs bounded reusable space, no prefix-length allocator and no hidden
replay for queries.

Generalizing the horizon increases storage. The shell profile costs linear
space. A single prefix sweep costs $O(K)$, and record conversion costs
additional limb passes. The exact rational proof calculations and test logs
are outside the device memory model.

## 6. Theorem 3 - zero shock and the exact expansion bound

### 6.1 Projection through a hybrid transaction

Write the expanded linear part as
$L=\left(\begin{smallmatrix}A&0\\S&D\end{smallmatrix}\right)$ on old and new
coordinates. Let $\pi$ keep the old state and the **entire** graph, including
tape, output registers and status. Let $\iota$ initialize new coordinates and
preserve the old image.

Use identical old arithmetic, forcing, rounding, thresholds, address logic,
normalization, latch, clocks and side effects. Match all old acceptance
decisions and prove that any extra guard always passes on legal old runs. At
birth preserve the old readout $Y_+(\iota v)=Y(v)$, for instance by a closed
new-output gate.

Then $|\Delta y_0|=0$ exactly.

For every step where these conditions persist, $\pi H_+(v,u)=H(\pi v,u)$.
Indeed the upper block ignores the new coordinate, all graph operands and
controls agree, and the new component cannot veto a previously valid step.

Induction gives identical old outputs, triggers, count digits, encoded bits,
tape and rejection behavior, also under identical declared faults. This
commutation and output equality are necessary and sufficient on reachable
states for equality of those projected traces for every suffix, by considering
a single next step.

The structural conditions above implement the equalities. One-way matrix zeros
by themselves cannot protect a shared mean or a trigger that reads the new
lane. At $(128,-129,0)$ an average changes from $-1/2$ to $-1/3$ in grid
units. With new value 2 even the sign of the sum changes.

A later recalibration of $A$ can change the old trajectory. For a protected
prefix require exact equality of the old decisions or run the old policy on an
isolated copy. For a threshold at $\theta$, a score change bounded by $\eta$
preserves the branch whenever the old distance exceeds $\eta$.

At a tie or inside the uncertainty interval compare actual branch bits or
reject. Even with changed routing, path semantics survive if authorization,
digits and verification are independent of it. This is weaker than identical
control traces.

### 6.2 Sharp full-matrix condition

For real finite blocks, strict Euclidean contraction of $L$ is equivalent to

$$
I-D^\top D\succ0,\qquad
I-A^\top A-S^\top(I-DD^\top)^{-1}S\succ0.
$$

Indeed the lower-right block of $I-L^\top L$ is $I-D^\top D$, the off-diagonal
is $-S^\top D$, and the upper-left is $I-A^\top A-S^\top S$. Complete the
square in the new vector and use $I+D(I-D^\top
D)^{-1}D^\top=(I-DD^\top)^{-1}$. This also proves why the orientation of the
second defect matters for non-normal $D$.

Equivalently require both diagonal blocks strict and
$\|(I-DD^\top)^{-1/2}S(I-A^\top A)^{-1/2}\|_2<1$. Elimination needs no square
roots.

For scalars this becomes precisely

$$
|r_o|<1,\quad |r_n|<1,\qquad S^2<(1-r_o^2)(1-r_n^2).
$$

The determinant equals the right side minus $S^2$. Under strict diagonal
hypotheses equality gives a unit singular value. A frozen $r_o=1$ fails
strictness even at $S=0$. For fixed upper bounds $r_o,r_n$ on diagonal norms,
the inequality with $\|S\|_2^2$ is sufficient and worst-case sharp by aligned
scalar directions.

It can be too restrictive for known blocks. Take
$A=D=\operatorname{diag}(3/4,0)$ and $S=\operatorname{diag}(0,1/2)$. The full
norm is $3/4$ even though $1/4>(7/16)^2$.

In contrast, uniform asymptotic stability of a fixed-direction switched
triangle needs less. If both diagonal norms are at most $r<1$ and every
coupling norm at most $s$, a length-$k$ product has norm at most
$r^k+ksr^{k-1}$ for $k\ge1$ by summing over the unique old-to-new crossing.
Use the empty product at $k=1$.

This decays and is summable. A one-step violation can break a cap or trigger
without causing asymptotic divergence.

### 6.3 Differential recalibration and two different windows

For the fixed scalar triangle the lower-left coefficient of $L^k$ is

$$
b_k=S\sum_{i=0}^{k-1}r_o^i r_n^{k-1-i}
=S\frac{r_o^k-r_n^k}{r_o-r_n}
$$

for distinct rates, and $Sk r^{k-1}$ for equal rates, $k\ge1$. The sum follows
by induction and $b_0=0$. For $0<r_o,r_n<1,S>0$, the sequence is unimodal. For
unequal rates set $a=\max(r_o,r_n)$ and $t=\min(r_o,r_n)/a<1$. Then
$b_{k+1}/b_k=a(1+(1-t)t^k/(1-t^k))$ decreases to $a$. At equal rates use
$r(1+1/k)$.

Thus the threshold set $b_k\ge\tau>0$ is a contiguous finite window or empty.
A rollout ending before the window misses activation.

Holding $S\ne0$ and $r_n\in(0,1)$ fixed, $\sum_{k=1}^K b_k^2$ increases
strictly in positive $r_o$ for $K\ge2$ by the nonnegative powers in the sum.
Safe $r_o>r_n$ exist iff $S^2<(1-r_n^2)^2$. With $t,\rho>0$ and a stipulated
affine rate map $r_o=1-\alpha t,\ r_n=1-\rho t$, $\alpha=\rho(1-r_o)/(1-r_n)$.

This is a conditional schedule calculation. Exchanging the rates leaves $b_k$
unchanged. Varying rates across steps requires actual ordered products.

For $r_n=3/5,S=12/25$ the sharp positive limit is $r_o<4/5$. Under the affine
map the infimum of the safe ratio is $\rho/2$, excluded. Moving $r_o$ from
$3/5$ to $7/10$ keeps the gate strict, with new determinant $12/125$. At
threshold $3/5$ the wake window changes from empty to $[2,3]$.

In particular $b_2$ changes from $72/125$ to $78/125$. If the trigger sets the
reverse dwell in §3.3 to $3+1[b_2\ge3/5]$, it selects an expansive step. Guard
both choices or block this branch. The transfer window and the unsafe dwell
window refer to different operators.

Even the phase ordering matters. For $U=((1,0),(S/r_o,1))$ and
$D_r=\operatorname{diag}(r_o,r_n)$, $UD_r=L$, but
$(U^{-1}D_r^k U)D_r^k$ has lower-left entry
$-r_o^{k-1}(r_o-r_n)b_k$. This follows by multiplication and can vanish at
equal rates even with a nonzero true transfer.

## 7. Destructive-interference audit

Each mask keeps the same input, carry rule, answer semantics, port widths and
feedback plant.

The four factors are **C** for protected transport versus the plain 629-bit
rank, **D** for switched shear versus $c=0$, **G** for reversible routed
evaluation versus the direct prefix with routing disabled, and **E** for
active growth versus the dormant lane.

To isolate the read algorithm from routing, a second oracle computes the
direct answer **with the identical swap**. The reference stream has $b_i=1$
exactly when $i\bmod5\in\{0,1,3\}$, so the prefix is $\lfloor(i-1)/5\rfloor$
for $i\ge1$. This supplies a third check independent of the sweeps.

With the second sign taken from $Y'_1$ alone, an initially even second
register can stay fixed and no swap occurs on this stream. The two-register
parity rule in §1 gives 42 swaps in 63 ticks on the same initial state and
stream. Both trajectories pass the energy checks.

All 16 masks run all 63 boundaries. Every mask must match the scalar oracle.
Toggling C on intact data must preserve the full decoded trace. Toggling E
must preserve the entire old trace including the graph. D and G must each
change the full run's old trajectory somewhere.

At every protected input, inject a single error and then a pair on separate
copies. Admit only exact recovery or the required unpublished rejection.

| Factors | Attack or confound | Exact veto or control |
|---|---|---|
| C D | Clipping 2 and 4 to 1 merges the threshold at 3. Conditional mean 3 has squared risk 1. | Validate the observation range or recheck the branch on the unclipped source. Keep graph operands in the exact port. |
| C G | A scratch operation toggles bit 639. A later flip of bit 0 now rejects. | Separate parity and tape. Require all-word restoration and two-answer trace independence. |
| C E | A changed stride or shared mutable scale reinterprets the old record. | Pin the 80 bytes, field offsets, decoder and clock. Require identical old images on equal inputs. |
| D G | Two nilpotent modes become the alternating ratchet of §2.4. Self-selected bit permutations can also collide. | Joint product guard and frozen control or the image-partition test. |
| D E | With $c=e=1/32$, each isolated coupling passes. The combined cost is $2048>3\cdot2047/4$ in scaled units. | The full arrow gate rejects. The vector $(48,1,1)$ gains energy. |
| G E | A new coordinate enters a threshold even with zero upper-right weights. | Project old triggers and compare all graph actions, including vetoes. |
| C D G | An error steers a branch before correction. | Decode first. Mutation of either state or answer on a bad word kills the run. |
| C D E | A common quantizer removes strict slack. $4095/4096$ rounds to 1 at the deployed scale. | Recertify stored coefficients and require old quantization unchanged. |
| C G E | A new lane borrows the answer or its check bits and restores them later. | Disjoint storage throughout, independent inverse and intermediate trace checks. |
| D G E | A rate change switches the wake trigger and dwell in §6.3. | Compare the trigger, then gate the selected block and the composed step. |
| C D G E | A corrected summary, swap and expansion interact in one transaction. | Require exact reference state, protected image, output and inverse on every tick, including the birth tick. |

### Other minimal controls

* **Rounding a dwell can reverse either decision.** Quantize the §3.3 reverse
  block to nearest. At $k=3$, entries $(19,-9,0,30)/32$ give $32^4\Delta=-732$.
  At $k=4$, $(62,-43,0,118)/128$ give $128^4\Delta=554384$. The first loses a
  nominal certificate. The second passes a stored-coefficient test while
  violating the nominal dwell policy.

  Even a rounded state of zero can come from a negative score. Tie handling and
  branch guards belong in the contract.

* **Global reversibility does not imply a clean loan.** On $(x,b,h,l)$ the clean
  circuit toggles $l$ by $x$, $b$ by the resulting $l$, then $l$ by $x$ again.
  It computes the intended XOR when $l=0$ and always restores the word.

  Toggling $b$ by $x$ and $l$ by $h$ is still an involution with correct target
  but changes 8 of 16 loans, including $(0,0,1,0)\mapsto(0,0,1,1)$. Rounding
  inside a reversible sweep is separately unsafe. Starting at $2^b$ grid units,
  $h$ ceiling halvings then $h$ doublings give an error $2^{\max(0,h-b)}-1$ in
  real units.

* **Optional passive input map.** Fix the interior Laplacian
  $L_{II}=((36,-12),(-12,48))$ with determinant 1584 and contacts $C_p$. The
  interior transfer is $T=L_{II}^{-1}C_p$, while the boundary
  Dirichlet-to-Neumann map is $S_b=L_{BB}-C_p^\top T$. Equal contact columns
  $((6,6),(8,8))$ force rank one.

  With $((5,1),(2,7))$, $T=((2,1),(1,2))/12$ and $S_b=((6,-3/4),(-3/4,27/4))$.
  Steering to $(1,0)$ needs voltages $(8,-4)$, currents $(51,-33)$ and power 540
  by both the Schur form and edge dissipation. Full rank grants no free
  amplitude or power budget. Scale or veto this port before using it as a
  forcing.

  No physical hardware correspondence is assumed.

The table states tests for the named interfaces. It gives no blanket
guarantee against arbitrary software faults, undeclared writes or a changed
channel model.

## 8. Proposed integer kernel ABI and falsification protocol

The arithmetic and ordered dispatch interfaces are proposals for future
integration. No existing symbol, device result or repository change is
implied.

### 8.1 One stream transaction

Use little-endian, 16-byte aligned buffers. The logical signature is
`tick(before96, port144, tape128, candidate96, report16, mask_u32)`. Use
separate nonoverlapping regions, one owner per stream. Batch over independent
streams. Serialize a stream's boundary ticks.

The verifier's `wire_tick(before, port, mask, tape_image)` returns the
published image and report. The default test tape may be replaced by arbitrary
16-bit words.

| Buffer | Byte offsets | Fields |
|---|---|---|
| before, candidate | 0-79 | 20 unsigned 32-bit words, bit 0 at the low bit of byte 0. With C off, rank at bit 0 and upper 11 bits zero. |
| | 80, 82, 84 | Three signed 16-bit state numerators $X_0,X_1,X_2$, common scale $D=1024$ |
| | 86, 88 | Two unsigned 16-bit canonical registers |
| | 90, 91, 92-95 | Carry byte in $\{0,1\}$, completed tile count byte 0-63, zero reserved word |
| port | 0, 4 | Unsigned 32-bit next tile ordinal 1-63 and incoming carry |
| | 8-139, 140-143 | 33 unsigned 32-bit words of input bits, earliest in the low bit, unused high bits zero, final reserved word zero |
| tape | 0-125, 126-127 | 63 unsigned 16-bit borrowed words and two zero padding bytes |
| report | 0, 4, 8, 12 | Unsigned 32-bit status, prefix, swap bit, corrected flag. Success status 0. Rejection status 1 and three `0xffffffff` sentinels. |

Mask bits 0 through 3 select C, D, G, E respectively. Production profile 15
fixes all four. Reject unknown bits, wrong sizes, padding, overlap,
out-of-range fields, stale ordinals and bad records. The host validates buffer
geometry and ownership before launch. Hold the mask fixed for a stream.

A dormant new numerator must remain zero up to activation and throughout an
E-off run. The device validates values before use. All writes to the new image
stay private until success. On any veto publish the error report only and
leave the old image and tape intact. Do not mix bytes across commits.

Use a completed kernel boundary or a release/acquire publication protocol
before the next consumer.

The test starts at §3.1 with tape word $i$ equal to $65535-13i$ for
$i=0,\ldots,62$. With ordinal 1 the trigger is zero. The high byte of the
initial second coordinate is `0xff`. An independent assembly of each expected
image checks all 112,896 state and report bytes over 1,008 transactions.

The full profile adds 63 alternate-tape and single-error checks each plus 441
malformed or double-error no-write cases. The optional shell arena in §5 is a
separate extension.

The five core buffers occupy $96+144+128+96+16=480$ bytes per in-flight
stream, excluding the mask argument, internal workspace, synchronization and
any optional arena.

### 8.2 Logical register layout and operations

* **Graph.** Stage the 20 code limbs in unsigned 32-bit registers or private
  memory. Compute syndrome from ten fixed 640-bit masks by parity of bit counts,
  and overall parity independently. A table indexed by the 10-bit syndrome can
  hold the bit number or an invalid sentinel. Validate the corrected rank.

  Use 20 little-endian limbs for quotient or rank, 63 unsigned 16-bit digits, 63
  unsigned 16-bit residues and a 64-bit overflow mask. The limb array can reuse
  the staged code after validation. For radix $w+1\le1057$ a multiply plus carry
  or a remainder concatenated with the next limb is below $2^{43}$. Use unsigned
  64-bit intermediates.

  Process high limb first on division and low first on multiplication. A full
  conversion takes $63\cdot20$ limb iterations per direction. Form the tile
  count by popcount of the tile AND its one-bit left shift with carry in bit
  zero, propagating across words. Recheck the code against the intended digits
  before release.

  A fresh protected output must already have zero syndrome and even parity. A
  merely correctable candidate consumes the next read's fault budget and must be
  rejected or rebuilt.

* **Scratch.** On the path use 4 sweeps of 62 updates, two 63-slot translations
  and two answer operations, exactly 376 modular additions or subtractions. Use
  32-bit intermediates, one correction by $p$ after each canonical add or
  subtract, no floating reductions. Read operands before writes. No intermediate
  answer goes into a tape slot.

  The conditional swap is `m=(y0 XOR y1) AND (0u-h)`, then XOR each target with
  `m`. It costs three XORs, one subtraction and one AND on widened unsigned
  registers. Inverse order starts with the same swap. Use a separate tape
  comparison at rest. A serial reference implementation can assign one thread
  per stream.

  Parallel scans must preserve the same ordered modular map and isolation, with
  a separate trace contract if the schedule changes.

* **Continuous registers.** Load three signed coordinates, two sign registers
  $s,z$, the swap bit and signed coefficient numerators. Freeze old $X$ until
  all products have been formed. For the current arrow use $a=1023,d=512,c=16s$
  or zero, $e=16$ or zero as in §3.1. Compute raw numerators $(aX_0+Ds,\
  cX_0+dX_1+256Dz,\ eX_0+dX_2)$.

  Divide each by $D$ once using
  $\operatorname{sign}(n)\lfloor(|n|+512)/1024\rfloor$. Check
  $|-257X_0+Ds|\le258D$, the input and output box $(1024,768,256)$ and $\sum
  (X'_i)^2\le2D^2$. The reference raw values fit signed 32 bits. Widen before
  squaring.

* **General two-coordinate gate.** For signed numerators $a,b,c,d$ require
  absolute values $\le2D$ and widen first. With $R=D^2$ fixed, compute
  $P=R-a^2-c^2$, $Q=R-b^2-d^2$, $H=ab+cd$. Require $P>0,Q>0,PQ-H^2>0$.

  Straight-line cost is eight integer multiplies, six adds or subtracts, three
  comparisons and two logical ANDs with range checks separate. The counts are
  arithmetic operations, with zero floating-point operations. $|P|,|Q|\le7R$,
  $|H|\le8R$, so $|PQ-H^2|\le113R^2<2^{47}$. Signed 64-bit evaluation suffices.

* **Full arrow gate.** For equal secondary diagonal $d$, form $P=R-a^2,Q=R-d^2$
  and require $P,Q>0$ and $PQ>R(c^2+e^2)$. This takes six multiplies including
  the scale multiply, three adds or subtracts, three comparisons and two ANDs.
  The same input limits give $|PQ|\le9R^2$ and $R(c^2+e^2)\le8R^2$.

  For wider or unrelated blocks, require a separate exact certificate tied to
  the actual coefficients, order, scales and all couplings. Unsupported shapes,
  overflows or missing certificates reject. Do not fall back to independent
  diagonal checks.

### 8.3 Acceptance before benchmarking

1. Freeze the reference inputs, masks, quantizer, code order and output manifest.
   Test the 16 masks, scalar oracle, all singles and pairs, every shell address,
   both orderings of the dwell family, the joint coupling clash, wrong-sign
   feedback, dirty loan, changed threshold, clipping and malformed records.

   Run the optional shell profile only against equally provisioned controls.

2. **Zero tolerance.** One wrong output byte, missed or spurious veto, bad
   correction, released double error, unauthorized tape change, out-of-range
   access, unexpected branch or nonzero old-output difference blocks release.
   Every diagnostic null must exhibit its stated effect. A closed latch that
   evaluates the poison callback also fails.

3. For future timing, keep batch, stream order, clock policy, code format,
   initialization, buffers and transfer scope fixed within each paired contrast.
   Include a direct prefix with identical route and codec, a dormant lane with
   the same allocation, and a no-shear arm.

   Report device-only and end-to-end times separately, including coding,
   validation, restore, transfers and commit in the latter. Record warmups,
   repetitions, dispersion, compiler, allocation, spills and device conditions.
   No speed or quality threshold follows from the algebra.

   Any claim of improvement requires a separate paired measurement and a declared
   workload.

## 9. Input and verification map

Source identifiers below are basenames with the first 12 hexadecimal
digits of the bytes' SHA-256 digests at inspection. The verifier recomputes
the algebra independently of those files.

| Input | Digest prefix | Material used |
|---|---|---|
| `TRI_OPERATOR_RELATIONAL_SPEC.md` | `daaa59862372` | §§1-5, typed edges, isolation, borrowing, finite precision |
| `TRI_OPERATOR_RELATIONAL_ADDENDUM.md` | `2a47a35860ea` | Query families, fault budgets, frame assumptions |
| `REOPEN_FEEDBACK_BANDPASS_DESIGN.md` | `3b3b57881908` | Modules 1-3, two metrics, dwell and lift |
| `REOPEN_PASSIVE_DTN_GATES_DESIGN.md` | `eec378a49850` | §§1 and 4, passive contacts and clean gates |
| `INFERENCE_RATCHET_GUARD_SPEC.md` | `29fef39573e7` | §§2-5, strict gate, reverse dwell and direct feedback |
| `GRAPH_SCRATCH_LAYER_SPEC.md` | `0af56e64d81f` | §§1-5, restoration, addressing and transfer |
| `EXPANSION_NON_NORMAL_RATCHET_THEORY.md` | `1078d9176633` | §§1-8, true powers, ceiling and conditional rate comparison |

The infinite-horizon statements use the proofs and tail inequalities above.
Finite differential tests check formulas and concrete witnesses. The
[peel](RECURSIVE_WHY_PEEL_UNIFIED_INFERENCE.md) records the rejected stronger
claims and the [receipt](UNIFIED_INFERENCE_RECEIPT.md) records reproducibility.
