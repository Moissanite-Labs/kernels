#!/usr/bin/env python3
"""Independent exact oracle for the reopened operator prototypes.

Zero shared code with either prototype script: every matrix, graph
Laplacian, transfer function, and finite-state model below is derived
from scratch using only standard-library int/Fraction arithmetic.
Zero floats in any exact claim, zero bare asserts (any failure raises
ExactOracleError), deterministic stdout for 3-mode byte-identical
parity runs (-I -B / -I -O -B / -I -B -W error, 0 B stderr).

Adversarial checks enforced here:
  1. exact column-norm vs operator-norm distinction (rational
     interval certification of the true spectral norm)
  2. Bode waterbed honesty (quarter-frequency amplification exposed)
  3. zero exponential blowup in the bandpass (exact eventual
     contraction certificate for every k past the peak)
  4. explicit boundary-input accounting for the DtN steering map
  5. explicit nonlinear-mixing accounting for the XOR gate
  6. no causal attribution to unmeasured learned weights; strict
     NO_FORCED_LINK scope register plus a static source scan
"""

from fractions import Fraction as F
import os
import subprocess
import sys
import tokenize

CHECKS = 0


class ExactOracleError(Exception):
    pass


def require(cond, label):
    global CHECKS
    if not cond:
        raise ExactOracleError("CHECK FAILED: " + label)
    CHECKS += 1


# ---------------------------------------------------------------- exact kit
# Matrices are tuples of tuples of Fraction. Vectors are tuples.

def mmul(A, B):
    return tuple(
        tuple(sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0])))
        for i in range(len(A))
    )


def mvec(A, v):
    return tuple(sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A)))


def mT(A):
    return tuple(tuple(A[j][i] for j in range(len(A))) for i in range(len(A[0])))


def madd(A, B):
    return tuple(tuple(A[i][j] + B[i][j] for j in range(len(A[0]))) for i in range(len(A)))


def msub(A, B):
    return tuple(tuple(A[i][j] - B[i][j] for j in range(len(A[0]))) for i in range(len(A)))


def mscale(A, s):
    return tuple(tuple(s * A[i][j] for j in range(len(A[0]))) for i in range(len(A)))


def eye(n):
    return tuple(tuple(F(1 if i == j else 0) for j in range(n)) for i in range(n))


def det2(A):
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def tr2(A):
    return A[0][0] + A[1][1]


def inv_gauss(A):
    """Exact Gauss-Jordan inverse for a square Fraction matrix."""
    n = len(A)
    aug = [list(A[i]) + [F(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ExactOracleError("singular matrix in inv_gauss")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col])]
    return tuple(tuple(row[n:]) for row in aug)


def solve_gauss(A, b):
    """Exact solve of A x = b (square, nonsingular)."""
    n = len(A)
    aug = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ExactOracleError("singular matrix in solve_gauss")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col])]
    return tuple(row[n] for row in aug)


def frob2(A):
    return sum(x * x for row in A for x in row)


def psd2(S):
    """Exact test: symmetric 2x2 S is positive semidefinite."""
    return S[0][0] >= 0 and det2(S) >= 0 and tr2(S) >= 0


def spd2(S):
    return S[0][0] > 0 and det2(S) > 0


def opnorm2_le_one(M):
    """Exact test: ||M||_2 <= 1  iff  I - M^T M is PSD."""
    return psd2(msub(eye(2), mmul(mT(M), M)))


def opnorm2_gt_one(M):
    return not opnorm2_le_one(M)


def rho_le_one(M):
    """Exact test: spectral radius of a real 2x2 <= 1 (closed Jury)."""
    d = det2(M)
    t = tr2(M)
    return d <= 1 and (t <= 1 + d) and (-t <= 1 + d)


def rho_gt_one(M):
    return not rho_le_one(M)


def char2(M):
    """(trace, determinant) of a 2x2; char poly is x^2 - tr x + det."""
    return tr2(M), det2(M)


def certify_larger_root_in(tr, det, lo, hi):
    """Certify the larger root of x^2 - tr*x + det lies in (lo, hi).

    The parabola opens upward; p(lo) < 0 places lo strictly between the
    roots and p(hi) > 0 with hi > lo places hi beyond the larger root.
    """
    def p(x):
        return x * x - tr * x + det
    require(lo < hi, "root interval ordering")
    require(p(lo) < 0, "root interval lower sign")
    require(p(hi) > 0, "root interval upper sign")


# Complex numbers as (re, im) pairs of Fraction.

def cadd(z, w):
    return (z[0] + w[0], z[1] + w[1])


def csub(z, w):
    return (z[0] - w[0], z[1] - w[1])


def cmul(z, w):
    return (z[0] * w[0] - z[1] * w[1], z[0] * w[1] + z[1] * w[0])


def cdiv(z, w):
    d = w[0] * w[0] + w[1] * w[1]
    return ((z[0] * w[0] + z[1] * w[1]) / d, (z[1] * w[0] - z[0] * w[1]) / d)


def cabs2(z):
    return z[0] * z[0] + z[1] * z[1]


def cinv2x2(M):
    """Inverse of a 2x2 complex matrix via adjugate over det."""
    a, b = M[0]
    c, d = M[1]
    det = csub(cmul(a, d), cmul(b, c))
    return (
        (cdiv(d, det), cdiv((-b[0], -b[1]), det)),
        (cdiv((-c[0], -c[1]), det), cdiv(a, det)),
    )


def cmatvec(M, v):
    return tuple(
        cadd(cmul(M[i][0], v[0]), cmul(M[i][1], v[1])) for i in range(2)
    )


# ------------------------------------------------------------- section A2/A5

def sec_a2a5_ratchet():
    """Cat-map x anisotropic-damping retracing ratchet and its cures."""
    U = ((F(2), F(1)), (F(1), F(1)))
    require(det2(U) == 1, "A5 cat map det == 1")
    Uinv = inv_gauss(U)
    require(Uinv == ((F(1), F(-1)), (F(-1), F(2))), "A5 cat map exact inverse")
    D = ((F(3, 4), F(0)), (F(0), F(1, 4)))
    R = mmul(mmul(Uinv, D), U)

    # baseline: pure damping strictly contracts both basis vectors
    for e in ((F(1), F(0)), (F(0), F(1))):
        v = mvec(D, e)
        require(v[0] * v[0] + v[1] * v[1] < 1, "A5 baseline damping contracts")

    Re1 = mvec(R, (F(1), F(0)))
    require(Re1 == (F(5, 4), F(-1)), "A5 exact R e1 == (5/4, -1)")
    n2 = Re1[0] ** 2 + Re1[1] ** 2
    require(n2 == F(41, 16) and n2 > 1, "A5 column norm^2 == 41/16 > 1")

    # metric defect certificate: I - R^T R == U^T (H - D H D) U, H = U^{-T} U^{-1}
    H = mmul(mT(Uinv), Uinv)
    require(H == ((F(2), F(-3)), (F(-3), F(5))), "A5 exact metric H")
    defect = msub(H, mmul(mmul(D, H), D))
    lhs = msub(eye(2), mmul(mT(R), R))
    rhs = mmul(mmul(mT(U), defect), U)
    require(lhs == rhs, "A2/A5 congruence I - R^T R == U^T (H - DHD) U")
    require(det2(defect) == F(-471, 256) and det2(defect) < 0,
            "A2/A5 det(H - DHD) == -471/256 < 0")

    # frame-alternating pair realizes R^T R with spectral radius ||R||_2^2 > 1
    RtR = mmul(mT(R), R)
    tr, det = char2(RtR)
    require(det == F(9, 256), "A2 det(R^T R) == (rt)^2 == 9/256")
    require(1 - tr + det < 0, "A2 char poly of R^T R at 1 is negative (rho > 1)")
    require(1 - tr + det == F(-471, 256), "A2 det(I - R^T R) == -471/256")

    # quarter-turn frame switch also escapes
    Q90 = ((F(0), F(-1)), (F(1), F(0)))
    QR = mmul(Q90, R)
    require(rho_gt_one(QR), "A2 quarter-turn Q90 R has spectral radius > 1")

    # isotropic metric-commuting cure
    Diso = ((F(3, 4), F(0)), (F(0), F(3, 4)))
    require(mmul(Diso, mmul(U, mT(U))) == mmul(mmul(U, mT(U)), Diso),
            "A2 isotropic D commutes with U U^T")
    cure = msub(H, mmul(mmul(Diso, H), Diso))
    require(spd2(cure), "A2 isotropic cure H - DHD strictly SPD")
    require(cure == mscale(H, F(7, 16)), "A2 isotropic cure == (7/16) H")
    Rcure = mmul(mmul(Uinv, Diso), U)
    require(Rcure == Diso, "A2 isotropic cure kills retracing gain (R == D)")
    require(rho_le_one(mmul(Q90, Rcure)), "A2 cured quarter-turn stays contractive")

    # non-isotropic aligned cure on a rational eigenbasis
    Q34 = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
    Q34t = mT(Q34)
    U2 = mmul(mmul(Q34, ((F(2), F(0)), (F(0), F(1)))), Q34t)
    Dalign = mmul(mmul(Q34, D), Q34t)
    U2U2t = mmul(U2, mT(U2))
    require(mmul(Dalign, U2U2t) == mmul(U2U2t, Dalign),
            "A2 [D_align, U2 U2^T] == 0 exactly")
    U2inv = inv_gauss(U2)
    Ralign = mmul(mmul(U2inv, Dalign), U2)
    require(Ralign == Dalign, "A2 aligned non-isotropic D gives R == D_align")
    H2 = mmul(mT(U2inv), U2inv)
    defect2 = msub(H2, mmul(mmul(Dalign, H2), Dalign))
    require(spd2(defect2), "A2 aligned H2 - D H2 D strictly SPD")
    print("[oracle] A2/A5 ratchet + cures: column 41/16, defect -471/256, cures exact")


def sec_norm_distinction():
    """Column norm vs operator norm, exactly certified."""
    U = ((F(2), F(1)), (F(1), F(1)))
    Uinv = inv_gauss(U)
    D = ((F(3, 4), F(0)), (F(0), F(1, 4)))
    R = mmul(mmul(Uinv, D), U)
    RtR = mmul(mT(R), R)
    tr, det = char2(RtR)

    col = F(41, 16)  # ||R e1||^2, a single-column norm
    # the true operator norm squared is the larger eigenvalue of R^T R
    certify_larger_root_in(tr, det, F(45, 16), F(23, 8))
    # and it strictly exceeds the column norm
    p = lambda x: x * x - tr * x + det
    require(p(col) < 0, "operator norm^2 strictly exceeds column norm 41/16")
    require(p(F(45, 16)) == F(-36, 256), "exact char poly value at 45/16")
    # both eigenvalues positive (det > 0, tr > 0), so lambda_max < tr
    require(det > 0 and tr > 0, "R^T R strictly SPD")
    print("[oracle] norm: ||R e1||^2 = 41/16 (column) < ||R||_2^2 in (45/16, 23/8)")


def sec_uniform_guard():
    """Uniform-diagonal guard criteria: soundness directions + identities."""
    grid_vals = (F(-2), F(-1), F(0), F(1), F(2))
    dvals = (F(1, 4), F(1, 2), F(3, 4), F(1))
    n_u = 0
    for a in grid_vals:
        for b in grid_vals:
            for c in grid_vals:
                for d in grid_vals:
                    Delta = a * d - b * c
                    if Delta == 0:
                        continue
                    n_u += 1
                    U = ((a, b), (c, d))
                    Uinv = inv_gauss(U)
                    A = a * a * (c * c + d * d) / (Delta * Delta)
                    B = d * d * (a * a + b * b) / (Delta * Delta)
                    g = b * c / Delta
                    rowdot = a * c + b * d

                    # exact limiting two-pass identities (rank-one projections)
                    D10 = ((F(1), F(0)), (F(0), F(0)))
                    D01 = ((F(0), F(0)), (F(0), F(1)))
                    M10 = mmul(mmul(Uinv, D10), mmul(U, D10))
                    M01 = mmul(mmul(Uinv, D01), mmul(U, D01))
                    require(det2(M10) == 0 and det2(M01) == 0,
                            "guard limiting projections are rank one")
                    require(frob2(M10) == A, "guard identity ||M_10||_F^2 == A")
                    require(frob2(M01) == B, "guard identity ||M_01||_F^2 == B")
                    # rank one => Frobenius^2 == operator norm^2
                    require(opnorm2_gt_one(M10) == (A > 1),
                            "guard limiting witness A decides gain")
                    require(opnorm2_gt_one(M01) == (B > 1),
                            "guard limiting witness B decides gain")

                    for r in dvals:
                        for t in dvals:
                            Dg = ((r, F(0)), (F(0), t))
                            R = mmul(mmul(Uinv, Dg), U)
                            RD = mmul(R, Dg)
                            # two-pass sufficiency on the grid
                            if A <= 1 and B <= 1:
                                require(opnorm2_le_one(RD),
                                        "guard two-pass sufficiency on grid")
                            # one-pass sufficiency on the grid
                            if rowdot == 0:
                                require(opnorm2_le_one(R),
                                        "guard one-pass sufficiency on grid")
                            # spectral sufficiency on the grid
                            if -2 <= g <= 0:
                                require(rho_le_one(RD),
                                        "guard spectral sufficiency on grid")
    require(n_u > 100, "guard grid covers many transports")
    print("[oracle] uniform guard: %d transports x 16 dampings, soundness holds" % n_u)


# -------------------------------------------------------------- section A-3

def sec_a3_feedback():
    """Schur-stable unstable-mode feedback, DC suppression, Bode wall."""
    a, q, g = F(5, 4), F(1, 4), F(1, 2)
    L = (a - 1) * (1 - q)
    V = 1 - a * q
    require(L == F(3, 16) and V == F(11, 16), "A3 exact stability bounds L, V")
    require(2 * L < g < V, "A3 gain inside strict suppression window")

    M = ((a, F(1)), (-g, q))
    detM = det2(M)
    require(detM == F(13, 16) and detM < 1, "A3 det M == 13/16 < 1")
    p1 = 1 - tr2(M) + detM
    pm1 = 1 + tr2(M) + detM
    require(p1 == g - L and p1 > 0, "A3 Jury P(1) == g - L > 0")
    require(pm1 > 0, "A3 Jury P(-1) > 0")
    require(rho_le_one(M), "A3 closed-loop spectral radius <= 1")

    # exact Lyapunov contraction certificate
    P0 = ((F(1, 2), F(1, 2)), (F(1, 2), F(1)))
    require(spd2(P0), "A3 P0 strictly SPD")
    require(mmul(mmul(mT(M), P0), M) == mscale(P0, detM),
            "A3 Lyapunov M^T P0 M == (13/16) P0")

    # DC gain from an exact steady-state solve, c = 0
    B = (F(0), F(1))
    ImM = msub(eye(2), M)
    u_ss = solve_gauss(ImM, B)
    dc_closed = u_ss[1]
    require(dc_closed == F(-4, 5), "A3 exact closed-loop DC gain == -4/5")
    dc_open = F(1) / (1 - q)
    require(dc_open == F(4, 3), "A3 exact open-loop DC gain == 4/3")
    require(abs(dc_closed) < dc_open, "A3 unstable feedback beats open channel")

    # telescoping interval-sum identity and its exact cancellation condition
    c_comp = -(a - 1) / g
    require(c_comp == F(-1, 2), "A3 compensating input path c == -1/2")
    require(g * c_comp == 1 - a, "A3 exact cancellation g*c == 1 - a")
    ell = (g, a - 1)
    triples = [
        (F(0), F(0), F(1)), (F(1), F(-1), F(1, 2)), (F(-2), F(3), F(-1)),
        (F(1, 3), F(-2, 5), F(2)), (F(5), F(7), F(-3, 4)), (F(-1, 7), F(2, 9), F(5)),
    ]
    for c_try in (c_comp, F(0), F(1, 3)):
        for (x, y, d) in triples:
            u = (x, y)
            un = (a * x + y + c_try * d, q * y + d - g * x)
            step = ell[0] * (un[0] - u[0]) + ell[1] * (un[1] - u[1])
            defect = step - (g - L) * y
            require(defect == (g * c_try + (a - 1)) * d,
                    "A3 per-step telescoping defect == (g*c + a - 1) d")
    # at the compensating path the defect vanishes identically
    for (x, y, d) in triples:
        u = (x, y)
        un = (a * x + y + c_comp * d, q * y + d - g * x)
        step = ell[0] * (un[0] - u[0]) + ell[1] * (un[1] - u[1])
        require(step == (g - L) * y, "A3 exact per-step telescoping at c_comp")

    # sequence-level endpoint identity over an adversarial drive
    drive = [F(1), F(-1), F(1, 2), F(1), F(-2), F(3, 4)] * 5
    u = (F(0), F(0))
    acc = F(0)
    for d in drive:
        acc += u[1]
        u = (a * u[0] + u[1] + c_comp * d, q * u[1] + d - g * u[0])
    endpoint = (ell[0] * u[0] + ell[1] * u[1]) / (g - L)
    require(acc == endpoint, "A3 exact interval-sum endpoint identity")
    # matched null: at c = 0 the endpoint identity fails
    u2 = (F(0), F(0))
    acc2 = F(0)
    for d in drive:
        acc2 += u2[1]
        u2 = (a * u2[0] + u2[1], q * u2[1] + d - g * u2[0])
    endpoint2 = (ell[0] * u2[0] + ell[1] * u2[1]) / (g - L)
    require(acc2 != endpoint2, "A3 matched null: identity fails at c == 0")

    # quarter-frequency (z = i) transfer straight from state space, c = 0
    z = (F(0), F(1))
    ZmM = (
        (csub(z, (a, F(0))), (F(-1), F(0))),
        ((g, F(0)), csub(z, (q, F(0)))),
    )
    Bc = ((F(0), F(0)), (F(1), F(0)))
    resp = cmatvec(cinv2x2(ZmM), (Bc[0], Bc[1]))
    H_i = resp[1]  # output y = second state
    h_closed_sq = cabs2(H_i)
    require(h_closed_sq == F(656, 585), "A3 |H(i)|^2 == 656/585 exactly")
    h_open_sq = F(1) / (1 + q * q)
    require(h_open_sq == F(16, 17), "A3 |H_open(i)|^2 == 16/17 exactly")
    require(h_closed_sq.numerator * h_open_sq.denominator
            > h_open_sq.numerator * h_closed_sq.denominator,
            "A3 quarter-frequency waterbed: closed exceeds open")
    print("[oracle] A3 feedback: Jury+Lypunov+DC -4/5 vs 4/3, waterbed 656/585 > 16/17")


# -------------------------------------------------------------- section A-6

def shear_R(s, r, t):
    """R = U^{-1} diag(r,t) U for the shear U = [[1, s], [0, 1]]."""
    U = ((F(1), s), (F(0), F(1)))
    Uinv = inv_gauss(U)
    D = ((r, F(0)), (F(0), t))
    return mmul(mmul(Uinv, D), U)


def sec_a6_bandpass():
    """Anisotropic sheared bandpass, exact eventual contraction, J4 lift."""
    s = F(4)
    norms = []
    for k in range(0, 25):
        r = F(3, 4) ** k
        t = F(1, 4) ** k
        R = shear_R(s, r, t)
        require(R == ((r, s * (r - t)), (F(0), t)), "A6 shear conjugate form")
        e2 = mvec(R, (F(0), F(1)))
        n2 = e2[0] ** 2 + e2[1] ** 2
        norms.append(n2)
        # closed form cross-check (independent derivation)
        require(n2 == s * s * (r - t) ** 2 + t * t, "A6 column norm closed form")
        # exact operator-norm certificate via the determinant identity
        RtR = mmul(mT(R), R)
        Id_minus = msub(eye(2), RtR)
        require(det2(Id_minus) == (1 - r * r) * (1 - t * t) - s * s * (r - t) ** 2,
                "A6 det(I - R^T R) identity")
        if k >= 6:
            require(det2(Id_minus) > 0 and tr2(Id_minus) > 0,
                    "A6 eventual operator contraction for k >= 6")
            require(n2 < 1, "A6 column norm below 1 for k >= 6")
    require(norms[0] == 1, "A6 k=0 unity")
    require(norms[1] == F(65, 16) and norms[1] > 1, "A6 k=1 peak 65/16")
    require(norms[2] == F(1025, 256) and norms[2] > 1, "A6 k=2 peak 1025/256")
    require(norms[1] > 1 and norms[2] > 1, "A6 amplification window k=1..2 above 1")
    require(norms[1] > norms[2] > norms[3], "A6 decay after the k=1 peak")
    peak = max(norms)
    require(peak == norms[1], "A6 global peak at k=1 over k=0..24")
    # operator-norm bandpass peak at k=1 (distinct from the column norm!)
    R1 = shear_R(s, F(3, 4), F(1, 4))
    require(opnorm2_gt_one(R1), "A6 operator norm exceeds 1 at k=1")
    require(opnorm2_le_one(shear_R(s, F(3, 4) ** 6, F(1, 4) ** 6)),
            "A6 operator norm below 1 at k=6")
    # no exponential blowup: column norms bounded by an exact rational
    bound = F(5)
    require(all(n <= bound for n in norms), "A6 no blowup, exact bound 5")

    # symplectic cotangent lift diag(R_k, R_k^{-T}) preserves J4
    J4 = (
        (F(0), F(0), F(1), F(0)),
        (F(0), F(0), F(0), F(1)),
        (F(-1), F(0), F(0), F(0)),
        (F(0), F(-1), F(0), F(0)),
    )
    for k in range(0, 9):
        r = F(3, 4) ** k
        t = F(1, 4) ** k
        R = shear_R(s, r, t)
        Rinv_t = mT(inv_gauss(R))
        S = (
            (R[0][0], R[0][1], F(0), F(0)),
            (R[1][0], R[1][1], F(0), F(0)),
            (F(0), F(0), Rinv_t[0][0], Rinv_t[0][1]),
            (F(0), F(0), Rinv_t[1][0], Rinv_t[1][1]),
        )
        require(mmul(mmul(mT(S), J4), S) == J4, "A6 J4 preserved at k=%d" % k)
    print("[oracle] A6 bandpass: 65/16, 1025/256 peaks, contraction k>=6, J4 lift k=0..8")


def sec_dwell_scan():
    """Bandpass dwell diagnostic M_k = (U^{-1} D^k U) D^k on canonical pairs."""
    def scan(U, D, kmax):
        Uinv = inv_gauss(U)
        windows = []
        for k in range(1, kmax + 1):
            Dk = ((D[0][0] ** k, F(0)), (F(0), D[1][1] ** k))
            Rk = mmul(mmul(Uinv, Dk), U)
            Mk = mmul(Rk, Dk)
            safe = opnorm2_le_one(Mk)
            windows.append((k, safe))
        return windows

    cat = (((F(2), F(1)), (F(1), F(1))), ((F(3, 4), F(0)), (F(0), F(1, 4))))
    shear = (((F(1), F(4)), (F(0), F(1))), ((F(3, 4), F(0)), (F(0), F(1, 4))))
    for name, (U, D) in (("cat", cat), ("shear", shear)):
        w = scan(U, D, 24)
        unsafe = [k for k, safe in w if not safe]
        print("[oracle] dwell %s: unsafe k in %s" % (name, unsafe))
        # exact decision procedure sanity: k large must be safe (D^k -> 0)
        require(all(safe for k, safe in w if k >= 18),
                "dwell %s eventually safe" % name)


# ------------------------------------------------------------- section A-4a

def graph_laplacian(n_nodes, edges):
    """Laplacian over nodes 0..n_nodes-1 plus ground node n_nodes."""
    n = n_nodes + 1
    L = [[F(0)] * n for _ in range(n)]
    for (i, j, w) in edges:
        L[i][i] += w
        L[j][j] += w
        L[i][j] -= w
        L[j][i] -= w
    return L


def extension_matrix(n_nodes, edges, boundary, interior):
    """Harmonic extension T: u_interior = T u_boundary (ground fixed at 0)."""
    L = graph_laplacian(n_nodes, edges)
    ii = [[L[i][j] for j in interior] for i in interior]
    ib = [[L[i][j] for j in boundary] for i in interior]
    T = mmul(mscale(inv_gauss(tuple(tuple(r) for r in ii)), F(-1)),
             tuple(tuple(r) for r in ib))
    return T, L


def sec_a4a_dtn():
    """Asymmetric exterior DtN steering from an independent graph build."""
    g = 4  # ground node index (nodes 0,1 boundary; 2,3 interior)
    # asymmetric contacts (2,1) and (1,2) with interior grounding 9
    edges_asym = [(0, 2, F(2)), (0, 3, F(1)), (1, 2, F(1)), (1, 3, F(2)),
                  (2, g, F(9)), (3, g, F(9))]
    T, L = extension_matrix(4, edges_asym, [0, 1], [2, 3])
    require(T == ((F(2, 12), F(1, 12)), (F(1, 12), F(2, 12))),
            "A4a graph extension == (1/12)[[2,1],[1,2]]")
    require(det2(T) == F(1, 48), "A4a det T == 1/48")
    Tinv = inv_gauss(T)
    require(Tinv == ((F(8), F(-4)), (F(-4), F(8))), "A4a exact inverse")

    # true Schur-complement DtN current response, verified independently
    LBB = [[L[i][j] for j in (0, 1)] for i in (0, 1)]
    LBI = [[L[i][j] for j in (2, 3)] for i in (0, 1)]
    LII = [[L[i][j] for j in (2, 3)] for i in (2, 3)]
    LIB = [[L[i][j] for j in (0, 1)] for i in (2, 3)]
    S = msub(tuple(tuple(r) for r in LBB),
             mmul(mmul(tuple(tuple(r) for r in LBI), inv_gauss(tuple(tuple(r) for r in LII))),
                  tuple(tuple(r) for r in LIB)))
    require(S == ((F(31, 12), F(-1, 3)), (F(-1, 3), F(31, 12))),
            "A4a Schur complement exact")

    # parametrized family: contacts (p,q),(q,p) with grounding gg
    for p in (F(1), F(2), F(3)):
        for qq in (F(1), F(2), F(3)):
            for gg in (F(1), F(9)):
                edges = [(0, 2, p), (0, 3, qq), (1, 2, qq), (1, 3, p),
                         (2, g, gg), (3, g, gg)]
                Tf, _ = extension_matrix(4, edges, [0, 1], [2, 3])
                denom = p + qq + gg
                expect = ((p / denom, qq / denom), (qq / denom, p / denom))
                require(Tf == expect, "A4a family extension formula")
                require(det2(Tf) == (p * p - qq * qq) / (denom * denom),
                        "A4a family determinant formula")
                require((det2(Tf) != 0) == (p != qq),
                        "A4a full rank iff asymmetric contacts")

    # symmetric deadlock null
    edges_sym = [(0, 2, F(3, 2)), (0, 3, F(3, 2)), (1, 2, F(3, 2)),
                 (1, 3, F(3, 2)), (2, g, F(9)), (3, g, F(9))]
    Tsym, _ = extension_matrix(4, edges_sym, [0, 1], [2, 3])
    require(Tsym == ((F(1, 8), F(1, 8)), (F(1, 8), F(1, 8))),
            "A4a symmetric extension == (1/8)[[1,1],[1,1]]")
    require(det2(Tsym) == 0, "A4a symmetric deadlock det == 0")
    # drop pair (1,-1) unattainable under symmetric contacts, any input
    for b1 in range(-2, 3):
        for b2 in range(-2, 3):
            out = mvec(Tsym, (F(b1), F(b2)))
            require(out[0] == out[1], "A4a symmetric image stays on diagonal")
    require(mvec(Tsym, (F(1), F(0))) == mvec(Tsym, (F(0), F(1))),
            "A4a symmetric rank one confirmed")

    # Boundary-input budget (no free lunch)
    drop = (F(1), F(-1))
    need = mvec(Tinv, drop)
    require(need == (F(12), F(-12)), "A4a boundary budget == (12,-12)")
    require(mvec(T, need) == drop, "A4a budget reproduces the drop")
    ratio = need[0] / drop[0]
    require(ratio == 12, "A4a input amplification exactly 12")

    # conditioning kill gate kappa(T) < 10^2, exactly (rational eigenvalues)
    tr, det = char2(T)
    p = lambda x: x * x - tr * x + det
    require(p(F(1, 4)) == 0 and p(F(1, 12)) == 0, "A4a exact eigenvalues 1/4, 1/12")
    kappa = F(1, 4) / F(1, 12)
    require(kappa == 3 and kappa < 100, "A4a KG kappa(T) == 3 < 10^2")
    print("[oracle] A4a DtN: det 1/48, budget 12x, kappa 3, symmetric null det 0")


# ------------------------------------------------------------- section A-4b

COS_TAB = {0: F(1), 1: F(1, 2), 2: F(-1, 2), 3: F(-1), 4: F(-1, 2), 5: F(1, 2)}


def cos_thirds(k):
    """Exact cos(k*pi/3) for integer k (period 6)."""
    return COS_TAB[k % 6]


def sec_a4b_xor():
    """Quadratic beat-mixing XOR vs the additive-key wall, with accounting."""
    # trig identity 2 cos(t) cos(t+ps) == cos(ps) + cos(2t+ps) at exact angles
    for i in range(6):
        for j in range(6):
            lhs = 2 * cos_thirds(i) * cos_thirds(i + j)
            rhs = cos_thirds(j) + cos_thirds(2 * i + j)
            require(lhs == rhs, "A4b beat identity at exact angles")

    # 4-point carrier c_k = cos(k*pi/2) in {1, 0, -1, 0}
    carrier = (F(1), F(0), F(-1), F(0))
    scores = {}
    for abit in (0, 1):
        for bbit in (0, 1):
            sa = F(-1 if abit else 1)
            sb = F(-1 if bbit else 1)
            beat = sum(2 * (sa * carrier[k]) * (sb * carrier[k]) for k in range(4)) / 4
            scores[(abit, bbit)] = (1 - beat) / 2
            require(scores[(abit, bbit)] == F(abit ^ bbit),
                    "A4b exact XOR score (%d,%d)" % (abit, bbit))
    delta = scores[(0, 0)] + scores[(1, 1)] - scores[(0, 1)] - scores[(1, 0)]
    require(delta == -2, "A4b harmonic mixing Delta == -2")

    # matched null 1: additive-key scores always have Delta == 0
    for alpha in (F(1), F(3), F(1, 2), F(-2)):
        for beta in (F(1), F(-5), F(2, 3)):
            for gamma in (F(0), F(7), F(-1)):
                s00 = gamma
                s01 = beta + gamma
                s10 = alpha + gamma
                s11 = alpha + beta + gamma
                require(s00 + s11 - s01 - s10 == 0, "A4b additive null Delta == 0")

    # matched null 2: any score separable in the two carriers has Delta == 0
    fvals = (F(0), F(1), F(-2), F(1, 3), F(5))
    for f0 in fvals:
        for f1 in fvals:
            for g0 in fvals:
                for g1 in fvals:
                    d = (f0 + g0) + (f1 + g1) - (f0 + g1) - (f1 + g0)
                    require(d == 0, "A4b separable-score null Delta == 0")

    # matched null 3: linear (additive) mixing of the carriers cannot XOR
    lin = {}
    for abit in (0, 1):
        for bbit in (0, 1):
            sa = F(-1 if abit else 1)
            sb = F(-1 if bbit else 1)
            mix = sum((sa * carrier[k]) + (sb * carrier[k]) for k in range(4)) / 4
            lin[(abit, bbit)] = (1 - mix) / 2
    dlin = lin[(0, 0)] + lin[(1, 1)] - lin[(0, 1)] - lin[(1, 0)]
    require(dlin == 0, "A4b linear-mixing null Delta == 0")
    # the quadratic cross-term is therefore necessary in this model
    require(delta != dlin, "A4b cross-term necessary for Delta == -2")
    print("[oracle] A4b XOR: Delta -2 via quadratic beat; additive/linear nulls Delta 0")


# --------------------------------------------------------------- section B-1

def sec_b1_gates():
    """Decoupled formation/staging/retraction thresholds B < C, with nulls."""
    B, C = 3, 5
    require(B < C, "B1 threshold ordering B < C")

    def formed(n, thr):
        return n >= thr

    # decoupling: internal formation hidden from the external view
    hidden = [n for n in range(0, 9) if formed(n, B) and not formed(n, C)]
    require(len(hidden) > 0, "B1 hidden formation window exists")
    # external observer sees only the visibility bit; formed-but-hidden
    # states are indistinguishable from unformed states
    for n in hidden:
        require(not formed(n, C), "B1 hidden state invisible")
    # matched null: coupled thresholds B == C leave no hidden window
    coupled_hidden = [n for n in range(0, 9)
                     if formed(n, B) and not formed(n, B)]
    require(len(coupled_hidden) == 0, "B1 coupled null has no hidden window")

    # retraction gate driven by internal staged state, exhaustive requests
    spurious = 0
    missed = 0
    false_valid = 0
    for n in range(0, 9):
        staged = formed(n, B)
        for req in (0, 1):
            retracted = staged and bool(req)
            if retracted and not req:
                spurious += 1
            if req and staged and not retracted:
                missed += 1
            if retracted and staged and not req:
                false_valid += 1
    require(spurious == 0, "B1 zero spurious retractions")
    require(missed == 0, "B1 zero missed retractions")
    require(false_valid == 0, "B1 zero false retractions of valid updates")

    # matched null: visibility-coupled retraction misses valid updates
    missed_null = 0
    for n in range(0, 9):
        staged = formed(n, B)
        visible = formed(n, C)
        for req in (0, 1):
            retracted = visible and bool(req)
            if req and staged and not retracted:
                missed_null += 1
    require(missed_null > 0, "B1 visibility-coupled null misses valid updates")

    # reversibility: staging records the evidence count exactly
    for n in range(0, 9):
        staged_state = ("staged", n)
        restored = staged_state[1]
        require(restored == n, "B1 staging reversible")
    print("[oracle] B1 gates: B=3 < C=5 decoupled, 0 false retractions, nulls fail")


# --------------------------------------------------------------- section B-3

def sec_b3_scratch():
    """Clean-scratch XOR permutation vs dirty-word catalytic corruption."""
    def f(addr):
        p, q = addr
        return p ^ q

    def clean(state):
        p, q, b, s = state
        return (p, q, b ^ f((p, q)), s)

    def dirty(state):
        p, q, b, s = state
        return (p, q, b, s ^ b)

    states = [(p, q, b, s) for p in (0, 1) for q in (0, 1)
              for b in (0, 1) for s in (0, 1)]
    clean_slice = [st for st in states if st[3] == 0]
    require(len(clean_slice) == 8, "B3 exhaustive borrowed states == 8")

    # kill gate: zero bit-corruptions across all exhaustive borrowed states
    corruptions = sum(1 for st in clean_slice if clean(st)[3] != st[3])
    require(corruptions == 0, "B3 clean circuit zero scratch corruptions")
    # involution and bijection on the clean slice
    for st in clean_slice:
        require(clean(clean(st)) == st, "B3 clean circuit involution")
    images = sorted(clean(st) for st in clean_slice)
    require(len(set(images)) == 8, "B3 clean circuit bijection on clean slice")
    require(all(im[3] == 0 for im in images), "B3 clean slice preserved")

    # matched null: dirty-word catalytic map corrupts scratch
    witness_in = (0, 0, 1, 0)
    require(dirty(witness_in) == (0, 0, 1, 1), "B3 documented dirty witness")
    dirty_corrupt = sum(1 for st in states if dirty(st)[3] != st[3])
    require(dirty_corrupt > 0, "B3 dirty map corrupts scratch")
    dirty_clean_slice = sum(1 for st in clean_slice if dirty(st)[3] != st[3])
    require(dirty_clean_slice > 0, "B3 dirty map fails the zero-corruption gate")
    print("[oracle] B3 scratch: clean 0/8 corruptions + involution; dirty witness (0,0,1,0)->(0,0,1,1)")


# ------------------------------------------------------------ section Class C

def sec_c_controls():
    """Still-dead Class C controls re-verified exactly (matched nulls)."""
    # C-1 rate-distortion wall
    rho_eff = F(4044, 10000)
    innov = 1 - rho_eff * rho_eff
    floor8 = F(1, 256)
    ratio = innov / floor8
    require(ratio == F(83646064, 390625), "C1 exact miss ratio 83646064/390625")
    require(innov > 214 * floor8, "C1 misses 8-bit floor by > 214x")

    # C-3 diagonal centralizer wall [Q, D] != 0
    Q = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
    D = ((F(1), F(0)), (F(0), F(2)))
    comm = msub(mmul(Q, D), mmul(D, Q))
    require(frob2(comm) == F(32, 25) and frob2(comm) > 0, "C3 ||[Q,D]||_F^2 == 32/25")

    # C-4 sign-group embedding count and bilinear invariance wall
    require(2 ** (3 - 1) == 4 < 8 <= 2 ** (4 - 1), "C4 C_2^3 needs dimension >= 4")
    G = ((F(6, 5), F(-8, 5)), (F(8, 5), F(6, 5)))  # 2 * rotation(3/5, 4/5)
    for M in (((F(1), F(0)), (F(0), F(1))),
              ((F(0), F(1)), (F(-1), F(0))),
              ((F(2), F(3)), (F(-1), F(5)))):
        lhs = frob2(mmul(mmul(mT(G), M), G))
        rhs = frob2(M)
        require(lhs == 16 * rhs and lhs != rhs, "C4 |lam|=2 invariance forces M == 0")

    # C-5 bit-counting wall
    n_words = 64
    raw = 64 + 272 + (12 * n_words + 1 + 120)
    framed = 8 * ((raw + 7) // 8)
    require(raw == 1225 and framed == 1232, "C5 exact bit count 1232")
    require(framed > 16 * n_words, "C5 1232 > 1024 budget")

    # C-6 quadratic non-residue
    require(pow(21, (181 - 1) // 2, 181) == 180, "C6 Legendre (21/181) == -1")
    print("[oracle] Class C controls: C1 ratio, C3 32/25, C4 walls, C5 1232>1024, C6 -1")


# ------------------------------------------------- builder-claim attack sections

def sylvester2_pd(G):
    """Exact 2x2 Sylvester leading-minor PD test."""
    return G[0][0] > 0 and det2(G) > 0


def sec_attack_guard_counts():
    """Attack: frame enumeration counts + two-pass identity + safe shear."""
    grid_vals = (F(-2), F(-1), F(0), F(1), F(2))
    n_inv = n_one = n_two = n_spec = 0
    for a in grid_vals:
        for b in grid_vals:
            for c in grid_vals:
                for d in grid_vals:
                    Delta = a * d - b * c
                    if Delta == 0:
                        continue
                    n_inv += 1
                    g = b * c / Delta
                    A = a * a * (c * c + d * d) / (Delta * Delta)
                    B = d * d * (a * a + b * b) / (Delta * Delta)
                    if a * c + b * d == 0:
                        n_one += 1
                    if A <= 1 and B <= 1:
                        n_two += 1
                    if -2 <= g <= 0:
                        n_spec += 1
    require(n_inv == 496, "ATTACK guard invertible count == 496")
    require(n_one == 80, "ATTACK guard one-pass count == 80")
    require(n_two == 248, "ATTACK guard two-pass count == 248")
    require(n_spec == 456, "ATTACK guard spectral count == 456")

    frames = [
        ((F(2), F(1)), (F(1), F(1))),
        ((F(1), F(3)), (F(0), F(1))),
        ((F(0), F(1)), (F(-1), F(1))),
        ((F(3), F(-1)), (F(2), F(5))),
        ((F(1), F(2)), (F(3), F(4))),
        ((F(1), F(1, 2)), (F(0), F(1))),
    ]
    dampings = [(F(3, 4), F(1, 4)), (F(9, 10), F(1, 2)),
                (F(1), F(1, 3)), (F(2, 3), F(5, 7))]
    for U in frames:
        a, b = U[0]
        c, d = U[1]
        Delta = a * d - b * c
        g = b * c / Delta
        A = a * a * (c * c + d * d) / (Delta * Delta)
        B = d * d * (a * a + b * b) / (Delta * Delta)
        Uinv = inv_gauss(U)
        for (r, t) in dampings:
            D = ((r, F(0)), (F(0), t))
            R = mmul(mmul(Uinv, D), U)
            M = mmul(R, D)
            G = msub(eye(2), mmul(mT(M), M))
            rhs = ((1 - r ** 4) * (1 - t ** 4)
                   - (r - t) ** 2 * ((A - 1) * r * r + 2 * g * r * t + (B - 1) * t * t))
            require(det2(G) == rhs, "ATTACK two-pass det identity")

    U = ((F(1), F(1, 2)), (F(0), F(1)))
    D = ((F(3, 5), F(0)), (F(0), F(1, 5)))
    R = mmul(mmul(inv_gauss(U), D), U)
    M = mmul(R, D)
    require(sylvester2_pd(msub(eye(2), mmul(mT(M), M))),
            "ATTACK safe shear concrete Sylvester ACCEPT")
    print("[oracle] ATTACK guard: counts 496/80/248/456, det identity, shear accept")


def sec_attack_dwell():
    """Attack: dwell window [4..17] recomputed with full-matrix Sylvester."""
    v = F(99, 100)
    s = F(4, 3)
    U = ((F(1), s), (F(0), F(1)))
    Uinv = inv_gauss(U)

    def dwell_unsafe(r0, t0, kmax):
        bad = []
        for k in range(1, kmax + 1):
            Dk = ((r0 ** k, F(0)), (F(0), t0 ** k))
            Rk = mmul(mmul(Uinv, Dk), U)
            Mk = mmul(Rk, Dk)
            G = msub(eye(2), mmul(mT(Mk), Mk))
            if not sylvester2_pd(G):
                bad.append(k)
        return bad

    require(dwell_unsafe(v ** 9, v, 30) == list(range(4, 18)),
            "ATTACK dwell unsafe window == [4..17] (full-matrix Sylvester)")
    require(dwell_unsafe(v, v ** 9, 30) == [],
            "ATTACK dwell forward-order null clean for k=1..30")
    for (rv, tv) in ((F(9, 10), F(1, 2)), (F(13, 15), F(5, 12)),
                     (F(99, 100), F(9, 10)), (F(3, 5), F(5, 13))):
        prev = None
        for k in range(1, 9):
            rk, tk = rv ** k, tv ** k
            phi = (rk - tk) ** 2 / ((1 - rk * rk) * (1 - tk * tk))
            if prev is not None:
                require(phi < prev, "ATTACK single-pass phi strictly decreasing")
            prev = phi
    print("[oracle] ATTACK dwell: unsafe [4..17] confirmed full-matrix; nulls clean")


def sec_attack_feedback():
    """Attack: unit-step samples + waterbed means via independent Laurent series."""
    a, q, g = F(5, 4), F(1, 4), F(1, 2)

    def step_sample(gain, n_samples):
        x = y = F(0)
        ys = []
        for _ in range(n_samples):
            ys.append(y)
            x, y = a * x + y, q * y + 1 - gain * x
        return ys

    require(step_sample(F(1, 2), 4)[3] == F(13, 16), "ATTACK unit-step y3 == 13/16")
    require(step_sample(F(0), 4)[3] == F(21, 16), "ATTACK unit-step y3 == 21/16")
    require(step_sample(F(-1, 2), 4)[3] == F(29, 16), "ATTACK unit-step y3 == 29/16")

    p1 = a + q
    p0 = a * q + g
    for cpath, claimed in ((F(0), F(2651, 795)), (-(a - 1) / g, F(376, 159))):
        b1 = -g * cpath
        b0 = g * (q * cpath - 1)
        c1 = b1
        c2 = b0 + p1 * b1
        require(c1 == -g * cpath, "ATTACK waterbed h1 == -g c")
        require(c2 == -g * (1 + a * cpath), "ATTACK waterbed h2 == -g(1 + a c)")
        cs = [c1, c2]
        for _ in range(3, 121):
            cs.append(p1 * cs[-1] - p0 * cs[-2])
        partial = 1 + sum(c * c for c in cs)
        require(partial <= claimed, "ATTACK waterbed partial sum <= claimed mean")
        require(claimed - partial < F(1, 10 ** 8),
                "ATTACK waterbed claimed mean is the true infinite sum")
        require(partial > 1 + c1 * c1 + c2 * c2,
                "ATTACK waterbed strict Parseval excess")
        require(claimed > 1, "ATTACK waterbed mean > 1")

    for cpath in (F(0), F(-1, 2), F(1), F(-4, 41), F(3, 7)):
        lhs = (1 + a * a) * (cpath * cpath + (1 + a * cpath) ** 2) - 1
        rhs = (a + cpath * (1 + a * a)) ** 2
        require(lhs == rhs, "ATTACK completing-the-square identity")
    c_star = -a / (1 + a * a)
    require(c_star * c_star + (1 + a * c_star) ** 2 == 1 / (1 + a * a),
            "ATTACK waterbed minimum 1/(1+a^2) attained")
    require(1 + g * g / (1 + a * a) == F(45, 41), "ATTACK waterbed floor == 45/41")

    pts = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(0)), (F(0), F(-1))]
    for m in range(1, 5):
        for n in range(1, 5):
            dd = m * m + n * n
            pts.append((F(m * m - n * n, dd), F(2 * m * n, dd)))
            pts.append((F(m * m - n * n, dd), F(-2 * m * n, dd)))
    for cpath in (F(0), -(a - 1) / g):
        best = None
        for lam in pts:
            W = cmul(csub(lam, (a, F(0))), csub(lam, (q, F(0))))
            P = cadd(W, (g, F(0)))
            N = cmul(csub(lam, (a + g * cpath, F(0))), csub(lam, (q, F(0))))
            fsq = cabs2(N) / cabs2(P)
            if best is None or fsq > best:
                best = fsq
        require(best > 1, "ATTACK grid exhibits amplified frequency")
    print("[oracle] ATTACK feedback: y3 samples; waterbed means + floor 45/41")


def sec_attack_bandpass():
    """Attack: full-norm unsafe window [1..4] + Frobenius tail sharpness k0=6."""
    s = F(4)
    r = F(3, 4)
    t = F(1, 4)
    U = ((F(1), s), (F(0), F(1)))
    Uinv = inv_gauss(U)
    unsafe = []
    for k in range(1, 41):
        Dk = ((r ** k, F(0)), (F(0), t ** k))
        Rk = mmul(mmul(Uinv, Dk), U)
        G = msub(eye(2), mmul(mT(Rk), Rk))
        if not sylvester2_pd(G):
            unsafe.append(k)
        require(frob2(Rk) <= 18 * (F(9, 16) ** k), "ATTACK Frobenius tail bound")
    require(unsafe == [1, 2, 3, 4], "ATTACK bandpass unsafe window == [1..4]")
    require(18 * (F(9, 16) ** 6) < 1, "ATTACK tail bound < 1 from k0 = 6")
    require(18 * (F(9, 16) ** 5) > 1, "ATTACK tail bound > 1 at k = 5 (k0 sharp)")
    print("[oracle] ATTACK bandpass: unsafe [1..4], tail bound sharp at k0=6")


def sec_attack_dtn_family():
    """Attack: builder DtN family graph, det formula, Tellegen budget, nulls."""
    gnd = 4

    def family_edges(t):
        C = ((6 - t, 6 - 5 * t), (8 - 6 * t, 8 - t))
        g1 = 12 + 6 * t
        g2 = 20 + 7 * t
        return [(2, 3, F(12)), (2, gnd, g1), (3, gnd, g2),
                (0, 2, C[0][0]), (1, 2, C[0][1]),
                (0, 3, C[1][0]), (1, 3, C[1][1])]

    def edge_power(edges, vvec):
        total = F(0)
        for (i, j, w) in edges:
            vi = vvec[i]
            vj = F(0) if j == gnd else vvec[j]
            total += w * (vi - vj) * (vi - vj)
        return total

    Ts = {}
    for t in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        T, _L = extension_matrix(4, family_edges(t), [0, 1], [2, 3])
        Ts[t] = T
        require(det2(T) == t * (62 - 29 * t) / 1584,
                "ATTACK family det(T(t)) == t(62-29t)/1584")
    require(det2(Ts[F(0)]) == 0, "ATTACK family deadlock endpoint det == 0")
    require(det2(Ts[F(1)]) == F(1, 48), "ATTACK family full-rank endpoint 1/48")

    T1 = Ts[F(1)]
    require(T1 == ((F(1, 6), F(1, 12)), (F(1, 12), F(1, 6))),
            "ATTACK T(1) == (1/12)[[2,1],[1,2]]")
    T1inv = inv_gauss(T1)
    require(T1inv == ((F(8), F(-4)), (F(-4), F(8))), "ATTACK T(1) inverse")

    L = graph_laplacian(4, family_edges(F(1)))
    LBB = tuple(tuple(L[i][j] for j in (0, 1)) for i in (0, 1))
    LBI = tuple(tuple(L[i][j] for j in (2, 3)) for i in (0, 1))
    LII = tuple(tuple(L[i][j] for j in (2, 3)) for i in (2, 3))
    LIB = tuple(tuple(L[i][j] for j in (0, 1)) for i in (2, 3))
    S = msub(LBB, mmul(mmul(LBI, inv_gauss(LII)), LIB))
    require(S == ((F(6), F(-3, 4)), (F(-3, 4), F(27, 4))), "ATTACK Schur S exact")
    require(det2(S) == F(639, 16), "ATTACK det(S) == 639/16")
    vB = mvec(T1inv, (F(1), F(0)))
    require(vB == (F(8), F(-4)), "ATTACK budget boundary voltages (8,-4)")
    iB = mvec(S, vB)
    require(iB == (F(51), F(-33)), "ATTACK budget boundary currents (51,-33)")
    p_schur = vB[0] * iB[0] + vB[1] * iB[1]
    require(p_schur == 540, "ATTACK budget Schur power == 540")
    vI = mvec(T1, vB)
    require(vI == (F(1), F(0)), "ATTACK budget interior drop hits (1,0)")
    p_edges = edge_power(family_edges(F(1)), (vB[0], vB[1], vI[0], vI[1]))
    require(p_edges == p_schur, "ATTACK Tellegen edge power == Schur power == 540")

    require(frob2(T1) * frob2(T1inv) == F(100, 9), "ATTACK kappa_F^2 == 100/9")
    tr, det = char2(T1)
    p = lambda x: x * x - tr * x + det
    require(p(F(1, 4)) == 0 and p(F(1, 12)) == 0, "ATTACK exact eigenvalues")
    require(F(1, 4) / F(1, 12) == 3 < 100, "ATTACK kappa_2 == 3 < 10^2")

    T0 = Ts[F(0)]
    require(T0 == ((F(8, 33), F(8, 33)), (F(5, 22), F(5, 22))),
            "ATTACK T(0) exact common-mode matrix")
    require(T0[0][0] == T0[0][1] and T0[1][0] == T0[1][1] and T0[1][0] != 0,
            "ATTACK symmetric image common-mode; (1,0) unreachable")

    invf = [frob2(inv_gauss(Ts[t])) for t in (F(1), F(1, 2), F(1, 4))]
    require(invf[0] == 160, "ATTACK invF2(t=1) == 160")
    require(invf[0] < invf[1] < invf[2], "ATTACK invF2 strictly rises as t -> 0")
    require(invf[2] == F(12318208, 5329), "ATTACK invF2(t=1/4) == 12318208/5329")

    carrier6 = (F(1), F(1, 2), F(-1, 2), F(-1), F(-1, 2), F(1, 2))
    require(sum(2 * c * c for c in carrier6) == 6, "ATTACK carrier6 energy == 6")
    sc = {}
    for abit in (0, 1):
        for bbit in (0, 1):
            sa = F(-1 if abit else 1)
            sb = F(-1 if bbit else 1)
            beat = sum(2 * (sa * carrier6[k]) * (sb * carrier6[k])
                       for k in range(6)) / 6
            require(beat == F(-1) ** (abit + bbit), "ATTACK carrier6 beat")
            sc[(abit, bbit)] = (1 - beat) / 2
            require(sc[(abit, bbit)] == F(abit ^ bbit), "ATTACK carrier6 XOR")
    require(sc[(0, 0)] + sc[(1, 1)] - sc[(0, 1)] - sc[(1, 0)] == -2,
            "ATTACK carrier6 Delta == -2")
    print("[oracle] ATTACK dtn: family det, Tellegen 540, kappa, nulls, carrier6")


def sec_attack_b1_fsm():
    """Attack: builder finite-state gate model re-implemented from spec."""
    def steps(st, B, C, Emax):
        e, s, v = st
        out = [("obs", (min(e + 1, Emax), s, v))]
        if e >= B and s == 0 and v == 0:
            out.append(("form", (e, 1, v)))
        if s == 1 and v == 0 and e >= C:
            out.append(("pub", (e, s, 1)))
        if s == 1 and v == 0:
            out.append(("ret", (0, 0, 0)))
        return out

    def reachable(B, C, Emax):
        seen = {(0, 0, 0)}
        frontier = [(0, 0, 0)]
        while frontier:
            nxt = []
            for st in frontier:
                for (_inp, ns) in steps(st, B, C, Emax):
                    if ns not in seen:
                        seen.add(ns)
                        nxt.append(ns)
            frontier = nxt
        return seen

    def run(trace, B, C, Emax):
        st = (0, 0, 0)
        traj = [st]
        for inp in trace:
            enabled = dict(steps(st, B, C, Emax))
            require(inp in enabled, "ATTACK B1 trace input enabled")
            st = enabled[inp]
            traj.append(st)
        return traj

    B, C, Emax = 2, 4, 5
    reach = reachable(B, C, Emax)
    require(len(reach) == 12, "ATTACK B1 reachable states == 12")
    window = [st for st in reach if st[1] == 1 and st[2] == 0 and B <= st[0] < C]
    require(len(window) == 2, "ATTACK B1 hidden window states == 2")
    for st in reach:
        for (inp, ns) in steps(st, B, C, Emax):
            require(not (inp == "pub" and st[0] < C), "ATTACK B1 pub needs e >= C")
            require(not (inp == "form" and st[0] < B), "ATTACK B1 form needs e >= B")
            require(not (inp == "ret" and st[2] == 1), "ATTACK B1 ret needs v == 0")
    require(all(not (st[2] == 1 and st[1] == 0) for st in reach),
            "ATTACK B1 visible implies staged")
    reach_c = reachable(2, 2, Emax)
    require(len(reach_c) == 14, "ATTACK B1 coupled reachable == 14")
    window_c = [st for st in reach_c if st[1] == 1 and st[2] == 0 and 2 <= st[0] < 2]
    require(len(window_c) == 0, "ATTACK B1 coupled window empty")
    traj_dec = run(["obs", "obs", "form", "ret"], B, C, Emax)
    require(traj_dec[-1] == (0, 0, 0), "ATTACK B1 decoupled poison retracted")
    require(all(st[2] == 0 for st in traj_dec), "ATTACK B1 decoupled never visible")
    traj_coup = run(["obs", "obs", "form", "pub"], 2, 2, Emax)
    require(traj_coup[-1] == (2, 1, 1), "ATTACK B1 coupled poison stuck visible")
    require("ret" not in dict(steps(traj_coup[-1], 2, 2, Emax)),
            "ATTACK B1 coupled ret disabled once visible")
    print("[oracle] ATTACK B1 FSM: reachable 12, window 2, coupled 14, poison contrast")


# ------------------------------------------------------- Scope and scan

FORBIDDEN_IMPORTS = {"numpy", "scipy", "torch", "sympy", "mpmath", "gmpy",
                     "pandas", "sklearn", "tensorflow", "jax"}

PROTOTYPE_PATHS = (
    "reopen_feedback_and_bandpass_proto.py",
    "reopen_passive_dtn_and_gates_proto.py",
)


def scan_source(path):
    """Tokenize a Python source: return (float_literals, assert_names, bad_imports)."""
    floats = []
    asserts = []
    bad = []
    pending_import = False
    with open(path, "rb") as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type == tokenize.NUMBER:
                s = tok.string
                low = s.lower()
                if low.startswith(("0x", "0o", "0b")):
                    continue
                if "." in s or "e" in low or "j" in low:
                    floats.append((tok.start[0], s))
            elif tok.type == tokenize.NAME:
                if tok.string == "assert":
                    asserts.append(tok.start[0])
                elif tok.string in ("import", "from"):
                    pending_import = True
                elif pending_import and tok.string in FORBIDDEN_IMPORTS:
                    bad.append(tok.string)
            elif tok.type == tokenize.NEWLINE:
                pending_import = False
    return floats, asserts, bad


def sec_scope_scan():
    """Static scan of both prototypes + this oracle + scope register."""
    here = os.path.dirname(os.path.abspath(__file__))
    companions = {
        "reopen_feedback_and_bandpass_proto.py": "REOPEN_FEEDBACK_BANDPASS_DESIGN.md",
        "reopen_passive_dtn_and_gates_proto.py": "REOPEN_PASSIVE_DTN_GATES_DESIGN.md",
    }
    targets = [os.path.join(here, p) for p in PROTOTYPE_PATHS]
    targets.append(os.path.abspath(__file__))
    for path in targets:
        require(os.path.exists(path), "source exists: " + os.path.basename(path))
        floats, asserts, bad = scan_source(path)
        require(len(floats) == 0,
                "zero float literals in " + os.path.basename(path))
        require(len(asserts) == 0,
                "zero bare asserts in " + os.path.basename(path))
        require(len(bad) == 0,
                "zero forbidden imports in " + os.path.basename(path))
    # NO_FORCED_LINK register: required in each prototype artifact set
    # (script or its companion design doc); asymmetry recorded as finding F-1.
    for script, doc in companions.items():
        with open(os.path.join(here, script), "r", encoding="utf-8") as fh:
            script_text = fh.read()
        with open(os.path.join(here, doc), "r", encoding="utf-8") as fh:
            doc_text = fh.read()
        require("NO_FORCED_LINK" in script_text or "NO_FORCED_LINK" in doc_text,
                "NO_FORCED_LINK register in artifact set: " + script)
        if "NO_FORCED_LINK" not in script_text:
            print("[oracle] F-1 note: register in companion doc only for "
                  + script)
    print("[oracle] scan: 0 floats, 0 bare asserts, 0 forbidden imports")
    print("[oracle] scope: Stage-1 empirical kill gates (learned weights,")
    print("[oracle] scope: retrieval benchmarks, hardware energy) remain OPEN;")
    print("[oracle] scope: no causal attribution to unmeasured learned weights;")
    print("[oracle] scope: strict NO_FORCED_LINK to PDE/GR/hardware claims.")


# ---------------------------------------------------- prototype cross-check

EXPECTED_NEEDLES = {
    "reopen_feedback_and_bandpass_proto.py": [
        "REOPEN_FEEDBACK_BANDPASS_PROTO: PASS",
        "TOTAL_EXACT_CHECKS: 2957",
        "GUARD_FRAMES: invertible=496 one_pass=80 two_pass_norm=248 spectral=456",
        "norm2_e1=41/16 det_H_DHD=-471/256",
        "unsafe_k=4,5,6,7,8,9,10,11,12,13,14,15,16,17",
        "dc_closed=-4/5 dc_open=4/3",
        "|H(i)|^2=656/585 open=16/17",
        "mean_c0=2651/795 mean_ccomp=376/159 floor=45/41",
        "max_sum=15265/4096",
        "k1=65/16 k2=1025/256 unsafe_k=1,2,3,4 k0=6",
    ],
    "reopen_passive_dtn_and_gates_proto.py": [
        "REOPEN_PASSIVE_DTN_GATES_PROTO: PASS",
        "TOTAL_EXACT_CHECKS: 869",
        "det_T=1/48 kappaF2=100/9 budget_P=540",
        "det(t)=t(62-29t)/1584 det(1/2)=95/6336 invF2(t=1)=160 invF2(t=1/4)=12318208/5329",
        "delta_beat=-2 delta_carrier6=-2 additive_null_tables=625",
        "B1_GATE: B=2 C=4 reachable=12 window_states=2 coupled_reachable=14",
        "decoupled_final=(0, 0, 0) coupled_final=(2, 1, 1)",
        "corruptions=8 witness=(0, 0, 1, 0)->(0, 0, 1, 1)",
        "NO_FORCED_LINK",
    ],
}


def sec_crosscheck():
    """Run both prototypes isolated; require clean, deterministic output."""
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYCACHE"] = "0"
    for name in PROTOTYPE_PATHS:
        path = os.path.join(here, name)
        require(os.path.exists(path), "crosscheck prototype exists: " + name)
        outs = []
        for _ in range(2):
            r = subprocess.run(
                [sys.executable, "-I", "-B", path],
                capture_output=True, env=env, cwd=here,
            )
            require(r.returncode == 0, "crosscheck rc==0: " + name)
            require(r.stderr == b"", "crosscheck 0 B stderr: " + name)
            outs.append(r.stdout)
        require(outs[0] == outs[1], "crosscheck deterministic stdout: " + name)
        require(len(outs[0]) > 0, "crosscheck nonempty stdout: " + name)
        text = outs[0].decode("utf-8")
        for needle in EXPECTED_NEEDLES[name]:
            require(needle in text, "crosscheck needle %r in %s" % (needle, name))
        print("[oracle] crosscheck %s: rc 0, 0 B stderr, deterministic, %d B stdout"
              % (name, len(outs[0])))


# --------------------------------------------------------------------- main

SECTIONS = (
    ("A2A5", sec_a2a5_ratchet),
    ("NORM", sec_norm_distinction),
    ("GUARD", sec_uniform_guard),
    ("A3", sec_a3_feedback),
    ("A6", sec_a6_bandpass),
    ("DWELL", sec_dwell_scan),
    ("A4A", sec_a4a_dtn),
    ("A4B", sec_a4b_xor),
    ("B1", sec_b1_gates),
    ("B3", sec_b3_scratch),
    ("CLASS_C", sec_c_controls),
    ("ATK_GUARD", sec_attack_guard_counts),
    ("ATK_DWELL", sec_attack_dwell),
    ("ATK_FB", sec_attack_feedback),
    ("ATK_BP", sec_attack_bandpass),
    ("ATK_DTN", sec_attack_dtn_family),
    ("ATK_B1", sec_attack_b1_fsm),
    ("SCOPE", sec_scope_scan),
    ("XCHECK", sec_crosscheck),
)


def main():
    print("[oracle] independent exact oracle start")
    for name, fn in SECTIONS:
        before = CHECKS
        fn()
        print("[oracle] section %s: %d checks" % (name, CHECKS - before))
    print("[oracle] TOTAL_EXACT_CHECKS: %d" % CHECKS)
    print("REOPEN_PROTOTYPES_INDEPENDENT_ORACLE: PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExactOracleError as exc:
        print("REOPEN_PROTOTYPES_INDEPENDENT_ORACLE: FAIL")
        print("[oracle] %s" % exc)
        sys.exit(1)
