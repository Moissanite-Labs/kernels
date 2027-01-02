"""Exact rational verification of the chunkwise WY-Cayley block identity.

TRACK B: attributed re-certification of the classical compact WY
representation for products of Householder matrices due to Bischof and
Van Loan (1987), "The WY Representation for Products of Householder
Matrices", SIAM J. Sci. Stat. Comput. 8(1), s2-s13, and Schreiber and Van
Loan (1989), "A Storage-Efficient WY Representation for Products of
Householder Transformations", SIAM J. Sci. Stat. Comput. 10(1), 53-57,
specialized to exact rational Cayley/Householder block products. Zero
priority or novelty claims are made.

One claim only: exact rational verification of the chunkwise WY-Cayley
orthogonal/Householder product identity. For rank-2 skew generators
J_t = U_t V_t^T with Cayley factors Q_t = (I - J_t)^-1 (I + J_t), any
chunk of C factors composes exactly over the rationals as

    Q_C ... Q_1 = I + 2 U M^-1 V^T,

where U = [U_1 ... U_C] and V = [V_1 ... V_C] are d x 2C and M is the
2C x 2C block-lower-triangular matrix with diagonal blocks
I_2 - V_t^T U_t and strictly lower blocks -2 V_i^T U_j for i > j. The
classical Householder compact WY product H_1 H_2 ... H_C = I - Y T Y^T
with upper triangular T is verified in the same exact arithmetic. All
computation uses fractions.Fraction only: no floats, no bare asserts.
Deterministic fixed inputs; falsification traps confirm that corrupted
variants of the identity do not hold.
"""

from fractions import Fraction
import sys


def fdiv(a, b):
    fa = a if isinstance(a, Fraction) else Fraction(a)
    fb = b if isinstance(b, Fraction) else Fraction(b)
    if fb == 0:
        raise ZeroDivisionError("exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def frac_str(x):
    fx = x if isinstance(x, Fraction) else Fraction(x)
    if fx.denominator != 1:
        return str(fx.numerator) + "/" + str(fx.denominator)
    return str(fx.numerator)


def dot_vec(a, b):
    s = Fraction(0)
    for x, y in zip(a, b):
        s = s + x * y
    return s


def mat_mul(A, B):
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = []
    for i in range(m):
        row = []
        ai = A[i]
        for j in range(n):
            s = Fraction(0)
            for t in range(k):
                s = s + ai[t] * B[t][j]
            row.append(s)
        out.append(row)
    return out


def mat_T(A):
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_eye(n):
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_vec(A, x):
    return [dot_vec(row, x) for row in A]


def mat_inv(A):
    n = len(A)
    M = [A[i][:] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for c in range(n):
        pv = None
        for r in range(c, n):
            if M[r][c] != 0:
                pv = r
                break
        if pv is None:
            raise ValueError("singular matrix in exact rational inversion")
        if pv != c:
            M[c], M[pv] = M[pv], M[c]
        inv_p = fdiv(Fraction(1), M[c][c])
        M[c] = [x * inv_p for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                fac = M[r][c]
                M[r] = [M[r][j] - fac * M[c][j] for j in range(2 * n)]
    return [row[n:] for row in M]


def mat_det(A):
    n = len(A)
    M = [row[:] for row in A]
    det = Fraction(1)
    for c in range(n):
        pv = None
        for r in range(c, n):
            if M[r][c] != 0:
                pv = r
                break
        if pv is None:
            return Fraction(0)
        if pv != c:
            M[c], M[pv] = M[pv], M[c]
            det = -det
        det = det * M[c][c]
        inv_p = fdiv(Fraction(1), M[c][c])
        for r in range(c + 1, n):
            if M[r][c] != 0:
                fac = M[r][c] * inv_p
                for j in range(c, n):
                    M[r][j] = M[r][j] - fac * M[c][j]
    return det


def require(cond, label):
    if not cond:
        raise RuntimeError("check failed: " + label)


# ---------------------------------------------------------------------------
# Cayley steps and the chunkwise block WY factorization
# ---------------------------------------------------------------------------

def cayley_step_direct(u, v):
    """Q_t = (I - J_t)^-1 (I + J_t) with J_t = u v^T - v u^T = U V^T,
    U = [u, v], V = [v, -u]. Returns (Q_t, U, V, J_t)."""
    d = len(u)
    U = [[u[i], v[i]] for i in range(d)]
    V = [[v[i], -u[i]] for i in range(d)]
    J = mat_mul(U, mat_T(V))
    I_d = mat_eye(d)
    ImJ = [[I_d[i][j] - J[i][j] for j in range(d)] for i in range(d)]
    IpJ = [[I_d[i][j] + J[i][j] for j in range(d)] for i in range(d)]
    Q = mat_mul(mat_inv(ImJ), IpJ)
    return Q, U, V, J


def build_wy_chunk(Us, Vs, d, off_diag_factor=Fraction(2)):
    """I_d + 2 U M^-1 V^T with M the 2C x 2C block-lower-triangular matrix:
    diagonal block (t,t) = I_2 - V_t^T U_t, strictly lower block (i,j),
    i > j, = -off_diag_factor * V_i^T U_j."""
    C = len(Us)
    U_all = [[] for _ in range(d)]
    V_all = [[] for _ in range(d)]
    for t in range(C):
        for i in range(d):
            U_all[i].extend(Us[t][i])
            V_all[i].extend(Vs[t][i])
    M = [[Fraction(0)] * (2 * C) for _ in range(2 * C)]
    diag_dets = []
    for i in range(C):
        for j in range(i + 1):
            vtu = mat_mul(mat_T(Vs[i]), Us[j])
            for a in range(2):
                for b in range(2):
                    if i == j:
                        M[2 * i + a][2 * j + b] = (Fraction(1) if a == b else Fraction(0)) - vtu[a][b]
                    else:
                        M[2 * i + a][2 * j + b] = -off_diag_factor * vtu[a][b]
        mt = [[M[2 * i + a][2 * i + b] for b in range(2)] for a in range(2)]
        diag_dets.append(mt[0][0] * mt[1][1] - mt[0][1] * mt[1][0])
    Minv = mat_inv(M)
    R = mat_mul(U_all, mat_mul(Minv, mat_T(V_all)))
    I_d = mat_eye(d)
    Q_wy = [[I_d[i][j] + 2 * R[i][j] for j in range(d)] for i in range(d)]
    return Q_wy, diag_dets, M


# ---------------------------------------------------------------------------
# Classical Householder compact WY product H_C ... H_1 = I - Y T Y^T
# ---------------------------------------------------------------------------

def householder_step(v):
    d = len(v)
    vv = dot_vec(v, v)
    if vv == 0:
        raise ValueError("zero Householder vector")
    tau = fdiv(Fraction(2), vv)
    I_d = mat_eye(d)
    H = [[I_d[i][j] - tau * v[i] * v[j] for j in range(d)] for i in range(d)]
    return H, tau


def householder_wy(vectors):
    """Compact WY factorization of the ordered product H_1 H_2 ... H_C.
    Returns (Y, T, Q_wy, Q_direct, taus). Y is d x C with columns the
    Householder vectors, T is C x C upper triangular, Q_wy = I - Y T Y^T.
    Recursion: P_{k+1} = P_k H_{k+1} with P_k = I - Y_k T_k Y_k^T gives
    T_{k+1} = [[T_k, -tau * T_k Y_k^T v], [0, tau]]."""
    d = len(vectors[0])
    C = len(vectors)
    Y = [[Fraction(0)] * C for _ in range(d)]
    T = [[Fraction(0)] * C for _ in range(C)]
    Q_direct = mat_eye(d)
    taus = []
    for k in range(C):
        v = vectors[k]
        H, tau = householder_step(v)
        Q_direct = mat_mul(Q_direct, H)
        taus.append(tau)
        for i in range(d):
            Y[i][k] = v[i]
        # Y^T v for the existing k columns
        Ytv = [Fraction(0)] * k
        for j in range(k):
            s = Fraction(0)
            for i in range(d):
                s = s + Y[i][j] * v[i]
            Ytv[j] = s
        # w = T Y^T v (length k)
        w = [Fraction(0)] * k
        for a in range(k):
            s = Fraction(0)
            for b in range(k):
                s = s + T[a][b] * Ytv[b]
            w[a] = s
        for a in range(k):
            T[a][k] = -tau * w[a]
        T[k][k] = tau
    YT = mat_mul(Y, T)
    YTYt = mat_mul(YT, mat_T(Y))
    I_d = mat_eye(d)
    Q_wy = [[I_d[i][j] - YTYt[i][j] for j in range(d)] for i in range(d)]
    return Y, T, Q_wy, Q_direct, taus


# ---------------------------------------------------------------------------
# Deterministic test data
# ---------------------------------------------------------------------------

SO_CASES = [
    ("SO5_C4", 5, [
        ([1, 2, -1, 0, 3], [2, -1, 1, 2, 0]),
        ([0, 1, 3, -2, 1], [-1, 0, 2, 1, -2]),
        ([2, -1, 0, 1, -1], [1, 3, -2, 0, 1]),
        ([-1, 1, 1, 2, 0], [0, -2, 1, 1, 3]),
    ]),
    ("SO6_C5", 6, [
        ([1, 0, -1, 2, 1, -1], [0, 2, 1, -1, 0, 1]),
        ([2, -1, 0, 1, -2, 1], [1, 1, 2, 0, -1, 0]),
        ([-1, 2, 1, 0, 1, 2], [2, 0, -1, 1, 2, -1]),
        ([0, 1, -2, 1, 0, 1], [-1, 2, 0, 1, 1, -2]),
        ([1, -1, 1, -1, 2, 0], [0, 1, 1, 2, -1, 1]),
    ]),
]

HH_CASES = [
    ("HH5_C4", [[1, 2, -1, 0, 3], [0, 1, 3, -2, 1], [2, -1, 0, 1, -1], [-1, 1, 1, 2, 0]]),
    ("HH4_C3", [[1, 0, 2, -1], [2, 1, -1, 0], [0, -1, 1, 2]]),
]


def as_frac_vec(ints):
    return [Fraction(x) for x in ints]


# ---------------------------------------------------------------------------
# Self-tests with hand-computed exact known answers
# ---------------------------------------------------------------------------

def self_test_so2_known_answer():
    # d = 2, u = (1, 0), v = (0, 1): J = [[0, 1], [-1, 0]], det(I - J) = 2,
    # Q = (I - J)^-1 (I + J) = [[0, 1], [-1, 0]] exactly.
    u = as_frac_vec([1, 0])
    v = as_frac_vec([0, 1])
    Q, U, V, J = cayley_step_direct(u, v)
    expected = [[Fraction(0), Fraction(1)], [Fraction(-1), Fraction(0)]]
    require(Q == expected, "SO(2) Cayley known answer Q = [[0, 1], [-1, 0]]")
    I2 = mat_eye(2)
    ImJ = [[I2[i][j] - J[i][j] for j in range(2)] for i in range(2)]
    require(mat_det(ImJ) == Fraction(2), "SO(2) det(I - J) = 2")
    require(mat_det(Q) == Fraction(1), "SO(2) det(Q) = 1")
    require(mat_mul(mat_T(Q), Q) == I2, "SO(2) Q orthogonal")
    # Single-chunk C = 1: the WY chunk formula reduces to the direct step.
    Q_wy, diag_dets, M = build_wy_chunk([U], [V], 2)
    require(Q_wy == Q, "C = 1 chunk WY equals direct Cayley step")
    require(diag_dets == [Fraction(2)], "C = 1 diagonal block determinant = 2")


def self_test_householder_known_answer():
    # v = (1, 2, 2), v^T v = 9, tau = 2/9, H = I - (2/9) v v^T.
    v = as_frac_vec([1, 2, 2])
    H, tau = householder_step(v)
    require(tau == Fraction(2, 9), "Householder tau = 2/9")
    n9 = Fraction(9)
    expected = [
        [Fraction(7, 9), Fraction(-4, 9), Fraction(-4, 9)],
        [Fraction(-4, 9), Fraction(1, 9), Fraction(-8, 9)],
        [Fraction(-4, 9), Fraction(-8, 9), Fraction(1, 9)],
    ]
    require(H == expected, "Householder known answer for v = (1, 2, 2)")
    require(mat_vec(H, v) == [-x for x in v], "Householder maps v to -v")
    require(mat_det(H) == Fraction(-1), "Householder det = -1")
    require(mat_mul(mat_T(H), H) == mat_eye(3), "Householder orthogonal")
    # Single-reflector WY: H = I - Y T Y^T with Y = v, T = [tau].
    Y, T, Q_wy, Q_direct, taus = householder_wy([v])
    require(Q_wy == H and Q_direct == H, "single reflector WY equals direct H")
    require(T == [[Fraction(2, 9)]], "single reflector T = [2/9]")
    require(n9 == Fraction(9), "exact denominator bookkeeping")


# ---------------------------------------------------------------------------
# Main identity checks
# ---------------------------------------------------------------------------

def check_so_chunk_identity(label, d, pairs):
    Us, Vs = [], []
    Q_prod = mat_eye(d)
    expected_dets = []
    det_formula_ok = True
    for ui, vi in pairs:
        u = as_frac_vec(ui)
        v = as_frac_vec(vi)
        Q_t, U, V, J = cayley_step_direct(u, v)
        Us.append(U)
        Vs.append(V)
        Q_prod = mat_mul(Q_t, Q_prod)
        I_d = mat_eye(d)
        ImJ = [[I_d[i][j] - J[i][j] for j in range(d)] for i in range(d)]
        uu = dot_vec(u, u)
        vv = dot_vec(v, v)
        uv = dot_vec(u, v)
        expected = Fraction(1) + uu * vv - uv * uv
        if mat_det(ImJ) != expected:
            det_formula_ok = False
        expected_dets.append(expected)
    Q_wy, diag_dets, M = build_wy_chunk(Us, Vs, d)
    C = len(pairs)
    strict_upper_zero = all(
        M[2 * i + a][2 * j + b] == 0
        for i in range(C) for j in range(i + 1, C)
        for a in range(2) for b in range(2)
    )
    require(Q_wy == Q_prod, label + ": chunkwise WY equals direct product Q_C ... Q_1")
    require(mat_mul(mat_T(Q_wy), Q_wy) == mat_eye(d), label + ": chunk product orthogonal")
    require(mat_det(Q_wy) == Fraction(1), label + ": chunk product det = 1")
    require(strict_upper_zero, label + ": M is block lower triangular")
    require(diag_dets == expected_dets, label + ": diagonal block dets match 1 + uu*vv - uv^2")
    require(all(x >= 1 for x in diag_dets), label + ": diagonal block dets >= 1")
    require(det_formula_ok, label + ": per-step det(I - J_t) = 1 + uu*vv - uv^2")
    return {
        "label": label, "d": d, "C": C,
        "diag_dets": [frac_str(x) for x in diag_dets],
    }


def check_householder_wy(label, int_vectors):
    vectors = [as_frac_vec(x) for x in int_vectors]
    d = len(vectors[0])
    C = len(vectors)
    Y, T, Q_wy, Q_direct, taus = householder_wy(vectors)
    require(Q_wy == Q_direct, label + ": compact WY I - Y T Y^T equals direct product H_1 ... H_C")
    upper_triangular = all(T[i][j] == 0 for i in range(C) for j in range(C) if i > j)
    require(upper_triangular, label + ": T is upper triangular")
    require(mat_mul(mat_T(Q_wy), Q_wy) == mat_eye(d), label + ": WY product orthogonal")
    det_target = Fraction(-1) if C % 2 == 1 else Fraction(1)
    require(mat_det(Q_wy) == det_target, label + ": det of product = (-1)^C")
    for k in range(C):
        H_k, tau_k = householder_step(vectors[k])
        require(taus[k] == tau_k, label + ": tau values consistent")
        require(mat_det(H_k) == Fraction(-1), label + ": each reflector det = -1")
    return {"label": label, "d": d, "C": C, "taus": [frac_str(t) for t in taus]}


# ---------------------------------------------------------------------------
# Falsification traps: corrupted variants must NOT satisfy the identity
# ---------------------------------------------------------------------------

def run_falsification_traps():
    traps = []

    # Trap 1: dropping the factor 2 in the strictly lower blocks of M.
    label, d, pairs = SO_CASES[0]
    Us, Vs = [], []
    Q_prod = mat_eye(d)
    for ui, vi in pairs:
        u = as_frac_vec(ui)
        v = as_frac_vec(vi)
        Q_t, U, V, J = cayley_step_direct(u, v)
        Us.append(U)
        Vs.append(V)
        Q_prod = mat_mul(Q_t, Q_prod)
    Q_wrong, _, _ = build_wy_chunk(Us, Vs, d, off_diag_factor=Fraction(1))
    require(Q_wrong != Q_prod, "trap 1: factor-1 off-diagonal variant must differ from direct product")
    traps.append("trap 1: off-diagonal factor 1 variant rejected")

    # Trap 2: reversed (non-abelian) product order Q_1 ... Q_C.
    Q_rev = mat_eye(d)
    for t in range(len(pairs)):
        Q_rev = mat_mul(Q_rev, cayley_step_direct(as_frac_vec(pairs[t][0]), as_frac_vec(pairs[t][1]))[0])
    Q_wy, _, _ = build_wy_chunk(Us, Vs, d)
    require(Q_rev != Q_wy, "trap 2: reversed product order must differ from chunk WY product")
    traps.append("trap 2: reversed product order variant rejected")

    # Trap 3: Householder WY with diagonal T only (dropping the coupling
    # blocks of T) must not reproduce the direct product for C >= 2.
    vectors = [as_frac_vec(x) for x in HH_CASES[0][1]]
    Y, T, Q_wy, Q_direct, taus = householder_wy(vectors)
    C = len(vectors)
    T_diag = [[Fraction(0)] * C for _ in range(C)]
    for k in range(C):
        T_diag[k][k] = taus[k]
    YTD = mat_mul(Y, T_diag)
    YTYDt = mat_mul(YTD, mat_T(Y))
    I_d = mat_eye(len(vectors[0]))
    Q_diag = [[I_d[i][j] - YTYDt[i][j] for j in range(len(vectors[0]))] for i in range(len(vectors[0]))]
    require(Q_diag != Q_direct, "trap 3: diagonal-T variant must differ from direct Householder product")
    traps.append("trap 3: diagonal-T Householder variant rejected")

    # Trap 4: a non-skew generator J = u v^T + v u^T (V = [v, u]) yields a
    # Cayley factor that is not orthogonal.
    u = as_frac_vec([1, 2, -1, 0, 3])
    v = as_frac_vec([2, -1, 1, 2, 0])
    d = 5
    U = [[u[i], v[i]] for i in range(d)]
    V_ns = [[v[i], u[i]] for i in range(d)]
    J = mat_mul(U, mat_T(V_ns))
    I_d = mat_eye(d)
    ImJ = [[I_d[i][j] - J[i][j] for j in range(d)] for i in range(d)]
    IpJ = [[I_d[i][j] + J[i][j] for j in range(d)] for i in range(d)]
    Q_ns = mat_mul(mat_inv(ImJ), IpJ)
    require(mat_mul(mat_T(Q_ns), Q_ns) != I_d, "trap 4: non-skew generator must not give an orthogonal Cayley factor")
    traps.append("trap 4: non-skew generator variant rejected")

    # Trap 5: wrong-sign determinant formula 1 + uu*vv + uv^2 must not
    # match det(I - J_t) on the test data.
    mismatch_found = False
    for label, d, pairs in SO_CASES:
        for ui, vi in pairs:
            u = as_frac_vec(ui)
            v = as_frac_vec(vi)
            Q_t, U, V, J = cayley_step_direct(u, v)
            I_d = mat_eye(d)
            ImJ = [[I_d[i][j] - J[i][j] for j in range(d)] for i in range(d)]
            uu = dot_vec(u, u)
            vv = dot_vec(v, v)
            uv = dot_vec(u, v)
            if mat_det(ImJ) != Fraction(1) + uu * vv + uv * uv:
                mismatch_found = True
    require(mismatch_found, "trap 5: wrong-sign determinant formula must fail somewhere on the test data")
    traps.append("trap 5: wrong-sign determinant formula rejected")

    return traps


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    reports = []
    self_test_so2_known_answer()
    reports.append("self-test: SO(2) Cayley known answer")
    self_test_householder_known_answer()
    reports.append("self-test: Householder known answer v = (1, 2, 2)")
    for label, d, pairs in SO_CASES:
        reports.append(check_so_chunk_identity(label, d, pairs))
    for label, vectors in HH_CASES:
        reports.append(check_householder_wy(label, vectors))
    traps = run_falsification_traps()

    for item in reports:
        if isinstance(item, str):
            print("PASS " + item)
        else:
            print("PASS " + item["label"] + " identity (d = " + str(item["d"]) + ", C = " + str(item["C"]) + ")")
    for t in traps:
        print("PASS " + t)
    n_identity = len(reports)
    print("ALL CHECKS PASSED: " + str(n_identity) + " identity/self-test groups, " + str(len(traps)) + " falsification traps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
