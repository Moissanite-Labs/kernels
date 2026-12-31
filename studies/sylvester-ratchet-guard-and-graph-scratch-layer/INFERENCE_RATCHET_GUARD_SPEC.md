# Non-Normal State-Space Ratchet Guard and Controlled Feedback

## 1. Scope and fail-closed contract

This specification covers real rational `2 x 2` state blocks, finite block-triangular compositions of those blocks, uniform diagonal damping in a fixed real `2 x 2` transport basis, and the exact feedback prototype below. `state_ratchet_guard.py` is the executable certificate.

The runtime safety predicate is **strict Euclidean norm contraction**, not spectral radius alone:

```text
||M||_2 < 1  <=>  I - M^T M is positive definite.
```

Every acceptance decision is fail-closed. A singular basis, a nonpositive certificate scalar, an unbounded feedback channel, or an energy-cap violation rejects the update. These are finite exact-algebra results; they are not measurements of hardware latency, memory traffic, perplexity, or model quality.

## 2. Three-scalar exact Sylvester gate

For

```text
M = [ a  b ]
    [ c  d ],
```

define

```text
p     = 1 - a^2 - c^2
q     = 1 - b^2 - d^2
delta = 1 - (a^2 + b^2 + c^2 + d^2) + (ad - bc)^2.
```

Then

```text
I - M^T M = [ p       -(ab+cd) ]
            [ -(ab+cd)       q ],
```

and `delta = det(I - M^T M)`. The exact necessary-and-sufficient strict gate is:

```text
p > 0  and  q > 0  and  delta > 0.
```

All three quantities are evaluated with integer or rational arithmetic. For a non-strict non-expansiveness certificate, the corresponding predicate is `p >= 0`, `q >= 0`, and `delta >= 0`; the two predicates must not be conflated.

For a real `2 x 2` block, the exact Jury test used as a **diagnostic null** is

```text
rho(M) < 1  <=>  |det M| < 1  and  |tr M| < 1 + det M.
```

It is not a substitute for the Sylvester gate. The nilpotent block `M = [[0,2],[0,0]]` has `rho(M) = 0` but exact gain `4` on `(0,1)`. Eigenvalue clipping leaves this block unchanged and therefore cannot repair the violation.

### Block-triangular SSMs

For `M = [[A,B],[0,D]]`, safety of `A` and `D` separately is insufficient: the coupling `B` can make the full map expansive. The verifier forms the **full** matrix `I - M^T M` and applies an exact no-pivot `LDL^T` positive-definiteness test. It never accepts a block-triangular map from diagonal-block checks alone.

The executable witness uses contractive diagonal blocks and coupling `beta I`:

- `beta = 1/4`: both diagonal blocks and the full composition pass.
- `beta = 2`: both diagonal blocks still pass, the full gate rejects, and the third coordinate vector has exact output energy greater than its input energy.

The specialized `2 x 2` predicate is also cross-checked against the generic full-matrix test on all `625` blocks whose entries come from `{-1,-1/2,0,1/2,1}`.

## 3. Non-normal composition and the bandpass dwell paradox

For an invertible basis `U` and diagonal `D`, the guarded composition is

```text
M = (U^-1 D U) D.
```

Use the shear basis and damping parameters

```text
U = [ 1  s ]       v = 99/100       r = v^9       t = v       s = 4/3.
    [ 0  1 ]
```

For the two-pass dwell chain `M_k = (U^-1 D^k U) D^k`, direct exact simplification gives

```text
M_k = [ r^(2k)       s(r^k-t^k)t^k ]
      [   0               t^(2k)   ].
```

The verifier proves all of the following:

| Dwell range | Spectral-radius test | Exact Sylvester/norm result |
| --- | --- | --- |
| `k = 1..3` | `rho(M_k) < 1` | strict contraction |
| `k = 4..17` | `rho(M_k) < 1` | **expansive; exact gain witness above `1`** |
| `k = 18..31` | `rho(M_k) < 1` | strict contraction |
| `k >= 32` | `rho(M_k) < 1` | strict contraction by the exact tail bound below |

Thus the complete exact classification is safe at `k <= 3`, expansive at `4 <= k <= 17`, and safe again at `k >= 18`. Every diagonal eigenvalue already has magnitude below `1`, so eigenvalue clipping is the identity on these blocks and leaves the expansive interval unchanged. No norm-safety claim is made for the single-pass chain or for a monotone auxiliary metric: a single-pass block can expand in Euclidean norm even when that auxiliary metric decreases.

For each `4 <= k <= 17`, the script constructs a rational expansive witness rather than relying on an approximate singular value. With `p > 0`, `delta < 0`, and `h = ab+cd`, the vector `(h/p,1)` satisfies

```text
v^T (I-M^T M) v = delta/p < 0,
```

which proves `||Mv||_2^2 > ||v||_2^2` exactly.

### Infinite reverse-chain tail

For `k >= 32`, put `z = v^(2k)`, so `0 < z <= v^64` and

```text
M_k = [ z^9   s(z^5-z) ]
      [  0       z     ].
```

Since `s^2 = 16/9`,

```text
p     = 1-z^18 > 0,
q     >= 1-(25/9)z^2,
delta >= 1-z^18-(25/9)z^2.
```

Using `z^2 <= v^128` and `z^18 <= v^1152`, the script checks the three resulting constant rational bounds are strictly positive. Finite checks through `k = 31` plus this bound cover every integer `k >= 18`.

### Matched forward null

Swapping the damping order to `r = v`, `t = v^9` gives

```text
M_k = [ z       s(z^5-z^9) ]
      [ 0           z^9    ],       z = v^(2k).
```

The forward chain passes exact strict-contraction checks for `k = 1..31`. For `k >= 32`,

```text
p     >= 1-z^2,
q     >= 1-z^18-(16/9)z^10,
delta >= 1-z^2-z^18-(16/9)z^10.
```

The bounds at `z^2 <= v^128`, `z^18 <= v^1152`, and `z^10 <= v^640` are exactly positive, so the matched forward null is safe for every `k >= 1`.

## 4. Uniform-diagonal safe-basis certificate

Let

```text
U = [ a  b ]       Delta = ad-bc != 0       D = diag(x,y)
    [ c  d ],                         0 <= x,y <= 1.
```

For the two-pass transport map `M(D) = (U^-1 D U)D`, encode the stated real `2 x 2` uniform-diagonal certificate as the conjunction

```text
a^2(c^2+d^2)/Delta^2 <= 1,
d^2(a^2+b^2)/Delta^2 <= 1,
-2 <= bc/Delta <= 0.
```

This is a **non-strict uniform non-expansiveness** certificate over the stated nonnegative damping square. A runtime requiring strict contraction must additionally impose an exact positive margin; boundary cases such as `U = I`, `D = I` are intentionally accepted only by the non-strict certificate.

The first two scalars are exactly the squared gains at the endpoint schedules:

```text
D = diag(1,0):  ||M(D)e_1||_2^2 = a^2(c^2+d^2)/Delta^2,
D = diag(0,1):  ||M(D)e_2||_2^2 = d^2(a^2+b^2)/Delta^2.
```

Consequently those two endpoint inequalities are necessary for uniform safety. The implementation evaluates the full conjunction; the endpoint checks alone are insufficient.

Exact witnesses:

- `U = [[2,1],[-1,1]]` is non-normal and passes with scalars `8/9`, `5/9`, and `-1/3`.
- The dwell shear `U = [[1,4/3],[0,1]]` is rejected because its second scalar is `25/9 > 1`.
- Every certified basis with entries in `{-2,-1,0,1,2}` is regression-checked on all `25` schedules in `{0,1/4,1/2,3/4,1}^2`. This grid is a regression test; the universal claim comes from the certificate, not from grid sampling.

## 5. Controlled unstable-mode feedback with `B < C`

The exact plant has an open unstable lane `a > 1` and a second bounded lane:

```text
x_(n+1) = a x_n + u_n,
y_(n+1) = q y_n + (1-q) z_n,
u_n     = -g x_n + (1-lambda)s_n.
```

The guarded parameters are

```text
a = 5/4       lambda = 1023/1024       q = 1/2
g = a-lambda = 257/1024       1-lambda = 1/1024.
```

Therefore the closed target lane is `x_(n+1) = lambda x_n + (1-lambda)s_n`, with closed matrix `diag(lambda,q)`. It passes both the exact Jury and strict Sylvester tests; the open matrix `diag(a,q)` fails both.

For `|x| <= 1` and `|s| <= 1`, the feedback channel obeys

```text
|u_n| <= B = g+(1-lambda) = 129/512.
```

The global Lyapunov energy and cap are

```text
E_n = x_n^2+y_n^2       C = 2       B < C.
```

The verifier checks the channel and energy inequalities at every step, not only at the endpoints.

### Retention and matched nulls

1. **Persistent reference:** `x_0 = 1`, `s_n = 1`, and `z_n = 0` give `x_n = 1`, `y_n = 0`, and `E_n = 1` exactly for every `n = 64..512`. The actual feedback is constantly `-1/4`, strictly inside the channel bound.
2. **One-shot target:** with zero subsequent input, `x_L = lambda^L`. Exact rational comparison proves `x_L > 3/5` for every `L = 64..512`, with `E_L <= 1 < C`.
3. **Matched scrambled input:** odd steps use `s_n = 1`, even steps use `s_n = -1`, and `z_n = s_n/2`. The invariants `|x_n| <= 1`, `|y_n| <= 1/2`, `|u_n| <= B`, and `E_n <= 5/4 < C` hold at every step. Nevertheless the target error satisfies `|x_64-1| > 1/100` and `|x_512-1| >= 1/4`; bounded energy alone does not preserve the target.
4. **Unguarded null:** removing only `-g x_n` from the one-shot target gives `x_L = a^L`. The same cap `C` is first violated at `L = 2` and remains violated at `L = 64`.

The persistent-reference and one-shot claims are distinct. In particular, no claim says that an arbitrary one-shot impulse remains at constant amplitude under a strictly contracting autonomous map.

## 6. Production blueprint

1. **Certify each continuous block:** evaluate `p`, `q`, and `delta` exactly from the rationalized block. Reject on any nonpositive scalar. Do not substitute eigenvalue magnitude, eigenvalue clipping, or spectral radius.
2. **Certify the full composition:** for block-triangular or recurrent-attention compositions, form the full complement `I-M^T M`; diagonal-block certificates are only diagnostics.
3. **Certify adapter and quantized transports:** before deploying a fixed basis `U`, evaluate the three uniform-basis scalars. Use the non-strict certificate only where boundary non-expansiveness is acceptable; otherwise add an exact strict margin.
4. **Monitor controlled feedback:** enforce `|u_n| <= B` and `E_n <= C` on every update. The feedback gain is part of the closed-loop certificate, not an unbounded residual side channel.
5. **Bound discrete-layer handoff:** any residual injected into a discrete graph or scratch layer must be included in the same exact energy accounting. Continuous certification does not by itself certify a discrete addressing rule.
6. **Fail closed:** singular matrices, scaling overflow in an integer implementation, missing certificates, and cap violations all reject the update.

## 7. Verification receipt and limits

`state_ratchet_guard.py` uses only the Python standard library, exact `int`/`Fraction` arithmetic, explicit checked failures, and no binary floating-point calculations. It reports:

```text
checks=22060
transcript_sha256=989cb91ce89f0351d42670c48ebc67e09e0ef50628a1fee5fed681b4de13e117
PASS
```

The three invocation modes `-I -B`, `-I -O -B`, and `-I -B -W error` produced byte-identical stdout with SHA-256

```text
6fc7b8bf96ba8452e57eb4b0513a5a1d544f4d96f7ec7066e61992e3d9750efb
```

Each mode produced `0` bytes on stderr and no bytecode cache. The proof scope is the exact finite algebra and the explicitly stated infinite rational tail bounds. There is **no forced link** from these certificates to unmeasured GPU wall-clock, memory, perplexity, or downstream task-performance claims.
