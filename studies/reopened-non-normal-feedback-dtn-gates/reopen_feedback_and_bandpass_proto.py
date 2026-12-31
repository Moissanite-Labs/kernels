#!/usr/bin/env python3
"""Exact-Q operator prototype for three reopened Class-A mechanisms.

Module 1 (GUARD): metric-safe non-normal layer guard. For a rational 2x2
transport U = [[a,b],[c,d]] with Delta = ad - bc != 0, exact int/Fraction
arithmetic certifies BOTH
  (i) uniform-diagonal stability: with g = bc/Delta,
      A = a^2(c^2+d^2)/Delta^2, B = d^2(a^2+b^2)/Delta^2, the conditions
      A <= 1, B <= 1 and -2 <= g <= 0 hold iff for EVERY diagonal damping
      D = diag(r,t) with 0 < r,t <= 1 the two-pass operator M = R D
      (R = U^-1 D U) satisfies ||M||_2 <= 1 and rho(M) <= 1; the one-pass
      uniform norm condition is ac + bd = 0; and
  (ii) frame-switched Sylvester safety: for a concrete deployed M the exact
      leading-minor test I - M^T M > 0, which by max_{Q in SO(2)} rho(QM)
      = ||M||_2 certifies rho(QM) < 1 for every frame switch Q.
It also runs the bandpass dwell-time diagnostic M_k = (U^-1 D^k U) D^k and a
stabilization filter (metric-aligned damping cures).

Module 2 (FEEDBACK): Schur-stable unstable-mode feedback controller
  x' = a x + y + c d,  y' = q y + d - g x,  a > 1,
certifying internal stability L < g < V, strict DC disturbance rejection
2L < g < V at c = 0, exact interval cancellation g c = 1 - a, an exact
Lyapunov contraction metric, and an exact Bode waterbed / quarter-frequency
peak monitor (honest L^inf cost exposure).

Module 3 (BANDPASS): anisotropic sheared-damping bandpass R_k = U^-1 D^k U
with exact finite-horizon transient gain (amplification at small k,
guaranteed contraction for k >= k0, zero exponential blowup) and the exact
symplectic cotangent lift diag(R_k, R_k^-T) preserving J_4.

Pure standard library: int and Fraction only. Zero floats, zero bare
asserts, deterministic output, no external state.
"""

from fractions import Fraction
import sys

CHECKS = 0
NULLS = 0


def check(condition, label, is_null=False):
    global CHECKS, NULLS
    if not condition:
        raise RuntimeError("CHECK FAILED: " + label)
    CHECKS += 1
    if is_null:
        NULLS += 1


# ---------------------------------------------------------------------------
# Exact matrix helpers (lists of lists of Fraction)
# ---------------------------------------------------------------------------

def eye(n):
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_mul(A, B):
    rows = len(A)
    cols = len(B[0])
    inner = len(B)
    return [[sum(A[i][k] * B[k][j] for k in range(inner)) for j in range(cols)]
            for i in range(rows)]


def mat_T(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(s, A):
    return [[s * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def tr2(M):
    return M[0][0] + M[1][1]


def inv2(M):
    d = det2(M)
    return [[M[1][1] / d, -M[0][1] / d], [-M[1][0] / d, M[0][0] / d]]


def mat_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def vec_norm2(v):
    return sum(x * x for x in v)


def mat_pow(A, n):
    size = len(A)
    res = eye(size)
    base = A
    e = n
    while e > 0:
        if e & 1:
            res = mat_mul(res, base)
        base = mat_mul(base, base)
        e >>= 1
    return res


def det_exact(M):
    """Exact determinant via fraction-free Bareiss algorithm."""
    n = len(M)
    A = [row[:] for row in M]
    sign = 1
    prev = Fraction(1)
    for k in range(n - 1):
        if A[k][k] == 0:
            pivot = None
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    pivot = i
                    break
            if pivot is None:
                return Fraction(0)
            A[k], A[pivot] = A[pivot], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) / prev
        prev = A[k][k]
    return sign * A[n - 1][n - 1]


def sylvester_pd(M):
    """Exact symmetric positive-definite test via leading principal minors."""
    n = len(M)
    for k in range(1, n + 1):
        minor = [row[:k] for row in M[:k]]
        if det_exact(minor) <= 0:
            return False
    return True


def spectral_radius_le_one_2x2(M):
    """Exact 2x2 test: rho(M) <= 1 iff det <= 1 and |tr| <= 1 + det."""
    d = det2(M)
    if d > 1:
        return False
    return abs(tr2(M)) <= 1 + d


# ---------------------------------------------------------------------------
# Gaussian rationals for exact unit-circle (Bode) monitors: z = (re, im)
# ---------------------------------------------------------------------------

def gadd(z, w):
    return (z[0] + w[0], z[1] + w[1])


def gsub(z, w):
    return (z[0] - w[0], z[1] - w[1])


def gmul(z, w):
    return (z[0] * w[0] - z[1] * w[1], z[0] * w[1] + z[1] * w[0])


def gnorm2(z):
    return z[0] * z[0] + z[1] * z[1]


def pythagorean_points(limit):
    """Exact rational points on the unit circle from Pythagorean pairs."""
    pts = [(Fraction(1), Fraction(0)), (Fraction(-1), Fraction(0)),
           (Fraction(0), Fraction(1)), (Fraction(0), Fraction(-1))]
    for m in range(1, limit + 1):
        for n in range(1, limit + 1):
            d = m * m + n * n
            pts.append((Fraction(m * m - n * n, d), Fraction(2 * m * n, d)))
            pts.append((Fraction(m * m - n * n, d), Fraction(-2 * m * n, d)))
    return pts


def rotation_grid(limit):
    """Exact rational rotations Q in SO(2, Q) from Pythagorean pairs."""
    rots = []
    for m in range(1, limit + 1):
        for n in range(1, limit + 1):
            d = m * m + n * n
            rots.append([[Fraction(m * m - n * n, d), Fraction(-2 * m * n, d)],
                         [Fraction(2 * m * n, d), Fraction(m * m - n * n, d)]])
    return rots


# ---------------------------------------------------------------------------
# Module 1: metric-safe non-normal layer guard (uniform-diagonal + Sylvester)
# ---------------------------------------------------------------------------

def uniform_diagonal_cert(U):
    """Exact uniform-diagonal certificate for transport U = [[a,b],[c,d]].

    Returns (Delta, g, A, B, one_pass_ok, two_pass_norm_ok, spectral_ok).
    one_pass_ok     : ac + bd == 0       (||R||_2 <= 1 for every diagonal D)
    two_pass_norm_ok: A <= 1 and B <= 1   (||R D||_2 <= 1 for every such D)
    spectral_ok     : -2 <= g <= 0        (rho(R D) <= 1 for every such D)
    """
    a, b = U[0][0], U[0][1]
    c, d = U[1][0], U[1][1]
    Delta = a * d - b * c
    check(Delta != 0, "GUARD transport must be invertible")
    g = b * c / Delta
    A = a * a * (c * c + d * d) / (Delta * Delta)
    B = d * d * (a * a + b * b) / (Delta * Delta)
    one_pass_ok = (a * c + b * d == 0)
    two_pass_norm_ok = (A <= 1 and B <= 1)
    spectral_ok = (-2 <= g <= 0)
    return Delta, g, A, B, one_pass_ok, two_pass_norm_ok, spectral_ok


def two_pass_det_identity(U, r, t):
    """Verify det(I - M^T M) = (1-r^4)(1-t^4) - (r-t)^2((A-1)r^2 + 2g r t + (B-1)t^2)
    for M = R D, R = U^-1 D U, D = diag(r,t), in exact arithmetic."""
    Delta, g, A, B, _, _, _ = uniform_diagonal_cert(U)
    D = [[r, Fraction(0)], [Fraction(0), t]]
    R = mat_mul(mat_mul(inv2(U), D), U)
    M = mat_mul(R, D)
    G = mat_sub(eye(2), mat_mul(mat_T(M), M))
    lhs = det2(G)
    rhs = ((1 - r ** 4) * (1 - t ** 4)
           - (r - t) ** 2 * ((A - 1) * r * r + 2 * g * r * t + (B - 1) * t * t))
    return lhs == rhs, lhs


def module_guard():
    out = {}

    # --- 1a. Exhaustive exact enumeration over integer frames -------------
    # All invertible U with entries in {-2..2}: classify the three uniform
    # properties and count them (matched enumeration control).
    count_inv = 0
    count_one = 0
    count_two = 0
    count_spec = 0
    for a in range(-2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                for d in range(-2, 3):
                    U = [[Fraction(a), Fraction(b)], [Fraction(c), Fraction(d)]]
                    if a * d - b * c == 0:
                        continue
                    count_inv += 1
                    _, _, _, _, one_ok, two_ok, spec_ok = uniform_diagonal_cert(U)
                    if one_ok:
                        count_one += 1
                    if two_ok:
                        count_two += 1
                    if spec_ok:
                        count_spec += 1
    check(count_inv == 496, "GUARD 496 invertible integer frames in {-2..2}^4")
    check(count_one == 80, "GUARD one-pass uniform count == 80")
    check(count_two == 248, "GUARD two-pass uniform norm count == 248")
    check(count_spec == 456, "GUARD uniform spectral count == 456")
    out["frames"] = (count_inv, count_one, count_two, count_spec)

    # --- 1b. Two-pass determinant identity on a frame x damping grid ------
    frames = [
        [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(1)]],
        [[Fraction(1), Fraction(3)], [Fraction(0), Fraction(1)]],
        [[Fraction(0), Fraction(1)], [Fraction(-1), Fraction(1)]],
        [[Fraction(3), Fraction(-1)], [Fraction(2), Fraction(5)]],
        [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(4)]],
        [[Fraction(1), Fraction(1, 2)], [Fraction(0), Fraction(1)]],
    ]
    dampings = [(Fraction(3, 4), Fraction(1, 4)), (Fraction(9, 10), Fraction(1, 2)),
                (Fraction(1), Fraction(1, 3)), (Fraction(2, 3), Fraction(5, 7))]
    for U in frames:
        for (r, t) in dampings:
            ok, _ = two_pass_det_identity(U, r, t)
            check(ok, "GUARD two-pass det identity holds exactly")

    # --- 1c. Cat-map witness (A-2/A-5): non-normal transport amplifies ----
    M_cat = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(1)]]
    check(det2(M_cat) == 1, "GUARD cat map det == 1")
    M_cat_inv = inv2(M_cat)
    check(M_cat_inv == [[Fraction(1), Fraction(-1)], [Fraction(-1), Fraction(2)]],
          "GUARD cat map exact inverse")
    D_aniso = [[Fraction(3, 4), Fraction(0)], [Fraction(0), Fraction(1, 4)]]
    R_cat = mat_mul(mat_mul(M_cat_inv, D_aniso), M_cat)
    # pure damping baseline contracts every basis vector
    for e in ([Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]):
        check(vec_norm2(mat_vec(D_aniso, e)) < 1, "GUARD baseline damping contracts")
    re1 = mat_vec(R_cat, [Fraction(1), Fraction(0)])
    check(re1 == [Fraction(5, 4), Fraction(-1)], "GUARD exact R e1 == (5/4, -1)")
    norm2_re1 = vec_norm2(re1)
    check(norm2_re1 == Fraction(41, 16) and norm2_re1 > 1,
          "GUARD ||R e1||^2 == 41/16 > 1 (non-normal amplification)")
    # exact metric-defect congruence I - R^T R = U^T (H - D H D) U
    H = mat_mul(mat_T(M_cat_inv), M_cat_inv)
    check(H == [[Fraction(2), Fraction(-3)], [Fraction(-3), Fraction(5)]],
          "GUARD exact H = U^-T U^-1")
    defect_inner = mat_sub(H, mat_mul(mat_mul(D_aniso, H), D_aniso))
    lhs = mat_sub(eye(2), mat_mul(mat_T(R_cat), R_cat))
    rhs = mat_mul(mat_mul(mat_T(M_cat), defect_inner), M_cat)
    check(lhs == rhs, "GUARD exact congruence I - R^T R == U^T (H - DHD) U")
    det_defect = det2(defect_inner)
    check(det_defect == Fraction(-471, 256) and det_defect < 0,
          "GUARD det(H - DHD) == -471/256 < 0")
    # alternating transports give R^T R with spectral radius > 1
    RTR = mat_mul(mat_T(R_cat), R_cat)
    check(det2(RTR) == Fraction(9, 256), "GUARD det(R^T R) == (rt)^2 == 9/256")
    check(1 - tr2(RTR) + det2(RTR) < 0,
          "GUARD alternating R^T R has rho > 1 (char poly negative at 1)")
    # quarter-turn frame switch also achieves rho > 1
    Q90 = [[Fraction(0), Fraction(-1)], [Fraction(1), Fraction(0)]]
    QR = mat_mul(Q90, R_cat)
    check(abs(tr2(QR)) > 1 + det2(QR), "GUARD quarter-turn Q90 R has rho > 1")
    # uniform-diagonal certificate REJECTS the cat-map transport
    Delta, g, A, B, one_ok, two_ok, spec_ok = uniform_diagonal_cert(M_cat)
    check(Delta == 1 and g == 1 and A == 8 and B == 5, "GUARD cat-map cert values")
    check(not one_ok and not two_ok and not spec_ok,
          "GUARD cat-map transport fails all uniform-diagonal conditions")
    # concrete Sylvester test REJECTS the deployed two-pass matrix
    M_two = mat_mul(R_cat, D_aniso)
    G_two = mat_sub(eye(2), mat_mul(mat_T(M_two), M_two))
    check(not sylvester_pd(G_two), "GUARD Sylvester REJECTS cat-map two-pass M")
    # frame-switch grid exhibits rho(QM) > 1 for the unsafe M
    rots = rotation_grid(6)
    bad = 0
    for Q in rots:
        QM = mat_mul(Q, R_cat)
        if not spectral_radius_le_one_2x2(QM):
            bad += 1
    check(bad > 0, "GUARD unsafe M: some grid frame switch has rho(QM) > 1")
    out["catmap"] = (norm2_re1, det_defect, bad, len(rots))

    # --- 1d. Stabilization filter: metric-aligned damping cures -----------
    # (i) isotropic damping commutes with everything: R = D_iso exactly
    D_iso = [[Fraction(3, 4), Fraction(0)], [Fraction(0), Fraction(3, 4)]]
    comm_iso = mat_sub(mat_mul(D_iso, mat_mul(M_cat, mat_T(M_cat))),
                       mat_mul(mat_mul(M_cat, mat_T(M_cat)), D_iso))
    check(comm_iso == [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]],
          "GUARD [D_iso, U U^T] == 0")
    cure_inner = mat_sub(H, mat_mul(mat_mul(D_iso, H), D_iso))
    check(cure_inner == mat_scale(Fraction(7, 16), H),
          "GUARD cured defect H - DHD == (7/16) H")
    check(sylvester_pd(cure_inner), "GUARD cured defect strictly PD")
    R_cure = mat_mul(mat_mul(M_cat_inv, D_iso), M_cat)
    check(R_cure == D_iso, "GUARD isotropic cure gives R == D_iso (zero excess gain)")
    QR_cure = mat_mul(Q90, R_cure)
    check(spectral_radius_le_one_2x2(QR_cure) and abs(tr2(QR_cure)) < 1 + det2(QR_cure),
          "GUARD cured quarter-turn stays strictly contractive")
    G_cure = mat_sub(eye(2), mat_mul(mat_T(R_cure), R_cure))
    check(sylvester_pd(G_cure), "GUARD Sylvester ACCEPTS cured R")
    # (ii) non-isotropic aligned cure: D aligned with eigenbasis of U U^T
    Q34 = [[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]]
    Q34T = mat_T(Q34)
    U2 = mat_mul(mat_mul(Q34, [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(1)]]), Q34T)
    D_align = mat_mul(mat_mul(Q34, D_aniso), Q34T)
    U2U2T = mat_mul(U2, mat_T(U2))
    check(mat_mul(D_align, U2U2T) == mat_mul(U2U2T, D_align),
          "GUARD [D_align, U2 U2^T] == 0")
    U2_inv = inv2(U2)
    R_align = mat_mul(mat_mul(U2_inv, D_align), U2)
    check(R_align == D_align, "GUARD aligned cure gives R == D_align")
    H2 = mat_mul(mat_T(U2_inv), U2_inv)
    defect_align = mat_sub(H2, mat_mul(mat_mul(D_align, H2), D_align))
    check(sylvester_pd(defect_align), "GUARD aligned defect H2 - D H2 D strictly PD")
    G_align = mat_sub(eye(2), mat_mul(mat_T(R_align), R_align))
    check(sylvester_pd(G_align), "GUARD Sylvester ACCEPTS aligned cure")
    # frame-switch grid confirms cured operators stay safe under all switches
    for Q in rots:
        check(spectral_radius_le_one_2x2(mat_mul(Q, R_cure)),
              "GUARD cured R safe under every grid frame switch")
        check(spectral_radius_le_one_2x2(mat_mul(Q, R_align)),
              "GUARD aligned R safe under every grid frame switch")
    out["cure"] = "ACCEPT"

    # --- 1e. Independent certificates: safe shear passes concrete test ----
    # A nonzero upper shear has g = 0 but B > 1: uniform two-pass FAILS while
    # the concrete Sylvester test at a specific damping can still PASS.
    U_shear = [[Fraction(1), Fraction(1, 2)], [Fraction(0), Fraction(1)]]
    _, g_s, A_s, B_s, one_s, two_s, spec_s = uniform_diagonal_cert(U_shear)
    check(g_s == 0 and A_s == 1 and B_s == Fraction(5, 4),
          "GUARD shear s=1/2 cert values (g=0, A=1, B=5/4)")
    check(spec_s and not two_s and not one_s,
          "GUARD shear: spectral uniform OK, norm uniforms FAIL")
    r_s, t_s = Fraction(3, 5), Fraction(1, 5)
    D_s = [[r_s, Fraction(0)], [Fraction(0), t_s]]
    R_s = mat_mul(mat_mul(inv2(U_shear), D_s), U_shear)
    M_s = mat_mul(R_s, D_s)
    G_s = mat_sub(eye(2), mat_mul(mat_T(M_s), M_s))
    check(sylvester_pd(G_s), "GUARD concrete Sylvester ACCEPTS safe shear two-pass")
    for Q in rots:
        check(spectral_radius_le_one_2x2(mat_mul(Q, M_s)),
              "GUARD safe shear two-pass safe under every grid frame switch")

    # --- 1f. Bandpass dwell-time diagnostic -------------------------------
    # M_k = (U^-1 D^k U) D^k at v = 99/100, D = diag(v^9, v), shear s = 4/3.
    v = Fraction(99, 100)
    s_dw = Fraction(4, 3)
    U_dw = [[Fraction(1), s_dw], [Fraction(0), Fraction(1)]]
    U_dw_inv = inv2(U_dw)
    r_dw = v ** 9   # reversed rates: r < t
    t_dw = v

    def dwell_margin(k, rr, tt, ss):
        rk, tk = rr ** k, tt ** k
        A_k = rk * rk
        C_k = tk * tk
        B_k = ss * (rk - tk) * tk
        return (1 - A_k * A_k) * (1 - C_k * C_k) - B_k * B_k

    unsafe = [k for k in range(1, 31) if dwell_margin(k, r_dw, t_dw, s_dw) < 0]
    check(unsafe == list(range(4, 18)),
          "GUARD dwell unsafe window == [4..17] (safe 1..3, unsafe 4..17, safe >=18)")
    # cross-check the closed-form margin against the full matrix Sylvester test
    D_dw = [[r_dw, Fraction(0)], [Fraction(0), t_dw]]
    for k, expect_pd in ((1, True), (3, True), (4, False), (10, False),
                         (17, False), (18, True), (30, True)):
        Dk = mat_pow(D_dw, k)
        Mk = mat_mul(mat_mul(mat_mul(U_dw_inv, Dk), U_dw), Dk)
        Gk = mat_sub(eye(2), mat_mul(mat_T(Mk), Mk))
        check(det2(Gk) == dwell_margin(k, r_dw, t_dw, s_dw),
              "GUARD dwell Sylvester det matches closed form at k=%d" % k)
        check(sylvester_pd(Gk) == expect_pd,
              "GUARD dwell Sylvester PD classification at k=%d" % k)
    # matched null: forward rate order (r = v > t = v^9) never amplifies
    for k in range(1, 31):
        check(dwell_margin(k, v, v ** 9, s_dw) > 0,
              "GUARD NULL forward-order dwell never amplifies at k=%d" % k,
              is_null=True)
    # single-pass retrace R^k = U^-1 D^k U has monotone safe dwell:
    # phi(k) = (r^k - t^k)^2 / ((1 - r^2k)(1 - t^2k)) strictly decreasing
    for (rv, tv) in ((Fraction(9, 10), Fraction(1, 2)),
                     (Fraction(13, 15), Fraction(5, 12)),
                     (Fraction(99, 100), Fraction(9, 10)),
                     (Fraction(3, 5), Fraction(5, 13))):
        prev = None
        for k in range(1, 9):
            rk, tk = rv ** k, tv ** k
            phi = (rk - tk) ** 2 / ((1 - rk * rk) * (1 - tk * tk))
            if prev is not None:
                check(phi < prev, "GUARD single-pass phi(k) strictly decreasing")
            prev = phi
    out["dwell_unsafe"] = unsafe
    return out


# ---------------------------------------------------------------------------
# Module 2: Schur-stable unstable-mode feedback controller (a > 1)
# ---------------------------------------------------------------------------

def module_feedback():
    out = {}
    a = Fraction(5, 4)   # unstable mode, a > 1
    q = Fraction(1, 4)   # stable target mode, 0 <= q < 1
    g = Fraction(1, 2)   # feedback gain
    c = Fraction(0)      # direct input path (DC test)
    L = (a - 1) * (1 - q)
    V = 1 - a * q
    check(L == Fraction(3, 16) and V == Fraction(11, 16), "FB exact L, V bounds")
    check(a + q < 2, "FB stability interval nonempty iff a + q < 2")
    check(L < g < V, "FB internal stability window L < g < V")
    check(2 * L < g < V, "FB strict DC suppression window 2L < g < V")

    M = [[a, Fraction(1)], [-g, q]]
    # Jury / Schur test on P(lam) = (lam - a)(lam - q) + g
    p_at_1 = 1 - (a + q) + (a * q + g)
    p_at_m1 = 1 + (a + q) + (a * q + g)
    det_m = det2(M)
    check(p_at_1 == g - L and p_at_1 > 0, "FB P(1) == g - L > 0")
    check(p_at_m1 > 0, "FB P(-1) > 0")
    check(det_m == Fraction(13, 16) and det_m < 1, "FB det M == aq + g == 13/16 < 1")

    # DC disturbance rejection at c = 0: solve (I - M)(x,y)^T = (0,d)^T
    dc_closed = -(a - 1) / (g - L)
    dc_open = Fraction(1) / (1 - q)
    check(dc_closed == Fraction(-4, 5) and dc_open == Fraction(4, 3),
          "FB exact DC gains -4/5 (closed) vs 4/3 (open)")
    check(abs(dc_closed) < dc_open, "FB unstable feedback beats open channel at DC")
    # improvement threshold: |y/d| < open iff 2L < g (exact cross-multiplication)
    check((a - 1) * (1 - q) < (g - L) * 1 and 2 * L < g,
          "FB DC improvement iff 2L < g")

    # unit step from rest: y_3 for g in {1/2, 0, -1/2}
    def simulate(gain, cpath, dseq):
        x = Fraction(0)
        y = Fraction(0)
        ys = []
        xs = []
        for d in dseq:
            xs.append(x)
            ys.append(y)
            x, y = a * x + y + cpath * d, q * y + d - gain * x
        xs.append(x)
        ys.append(y)
        return xs, ys

    unit = [Fraction(1)] * 60
    for gain, expect in ((Fraction(1, 2), Fraction(13, 16)),
                         (Fraction(0), Fraction(21, 16)),
                         (Fraction(-1, 2), Fraction(29, 16))):
        _, ys = simulate(gain, Fraction(0), unit)
        check(ys[3] == expect, "FB unit-step y_3 == %s for g=%s" % (expect, gain))
    # matched null: wrong-sign gain destabilizes (P(1) < 0, root > 1, blowup)
    g_bad = Fraction(-1, 2)
    check(1 - (a + q) + (a * q + g_bad) < 0, "FB NULL negative g gives P(1) < 0")
    xs_bad, ys_bad = simulate(g_bad, Fraction(0), unit)
    check(abs(xs_bad[20]) > 100 * abs(xs_bad[10]),
          "FB NULL negative g: hidden mode grows geometrically (t=10..20)",
          is_null=True)
    check(abs(xs_bad[40]) > 100 * abs(xs_bad[20]),
          "FB NULL negative g: hidden mode keeps growing (t=20..40)",
          is_null=True)
    check(abs(ys_bad[40]) > 1000, "FB NULL negative g: output explodes", is_null=True)

    # exact Lyapunov contraction certificate
    P0 = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1)]]
    check(P0[0][0] > 0 and det2(P0) > 0, "FB P0 strictly SPD (leading minors)")
    lhs = mat_mul(mat_mul(mat_T(M), P0), M)
    rhs = mat_scale(Fraction(13, 16), P0)
    check(lhs == rhs, "FB exact Lyapunov M^T P0 M == (13/16) P0")
    check(Fraction(13, 16) < Fraction(100, 121),
          "FB contraction factor sqrt(13/16) < 10/11 (squared compare)")

    # exact interval cancellation: c = -(a-1)/g  <=>  g c = 1 - a
    c_comp = -(a - 1) / g
    check(c_comp == Fraction(-1, 2), "FB compensating input path c == -1/2")
    check(g * c_comp == 1 - a, "FB exact interval cancellation g c == 1 - a")
    ell = [g, a - 1]
    b_vec = [c_comp, Fraction(1)]
    bP0b = sum(b_vec[i] * P0[i][j] * b_vec[j] for i in range(2) for j in range(2))
    check(bP0b == Fraction(5, 8), "FB b^T P0 b == 5/8")
    P0_inv = inv2(P0)
    elP = sum(ell[i] * P0_inv[i][j] * ell[j] for i in range(2) for j in range(2))
    check(elP == Fraction(5, 8), "FB ell P0^-1 ell^T == 5/8")

    # telescoping identity on an adversarial bounded disturbance sequence
    d_seq = [Fraction(1), Fraction(1), Fraction(-1), Fraction(1, 2),
             Fraction(1), Fraction(1)] * 10
    states = [[Fraction(0), Fraction(0)]]
    ys_run = []
    u = [Fraction(0), Fraction(0)]
    for d in d_seq:
        ys_run.append(u[1])
        # identity: ell.(u_{n+1} - u_n) == (g - L) y_n + (g c + a - 1) d_n
        u_next = [a * u[0] + u[1] + c_comp * d, q * u[1] + d - g * u[0]]
        lhs_id = ell[0] * (u_next[0] - u[0]) + ell[1] * (u_next[1] - u[1])
        rhs_id = (g - L) * u[1] + (g * c_comp + a - 1) * d
        check(lhs_id == rhs_id, "FB telescoping one-step identity")
        check(g * c_comp + a - 1 == 0, "FB d-coefficient vanishes at g c == 1 - a")
        u = u_next
        states.append(list(u))
    n_steps = len(d_seq)
    max_sum = Fraction(0)
    max_norm2 = Fraction(0)
    for st in states:
        v2 = sum(st[i] * P0[i][j] * st[j] for i in range(2) for j in range(2))
        if v2 > max_norm2:
            max_norm2 = v2
    check(max_norm2 <= Fraction(605, 8),
          "FB metric bound ||u_n||^2_P0 <= 121 * 5/8 = 605/8 on adversarial run")
    for m in range(0, n_steps):
        for n in range(m + 1, n_steps + 1):
            s = sum(ys_run[m:n])
            rhs_sum = (ell[0] * (states[n][0] - states[m][0])
                       + ell[1] * (states[n][1] - states[m][1])) / (g - L)
            check(s == rhs_sum, "FB exact interval-sum telescoping m=%d n=%d" % (m, n))
            if abs(s) > max_sum:
                max_sum = abs(s)
    check(max_sum <= 44, "FB all interval sums bounded by 44 on adversarial run")
    out["max_interval_sum"] = max_sum

    # matched null: open loop (g = 0) unit-step sums grow without bound
    xs_o, ys_o = simulate(Fraction(0), Fraction(0), unit)
    open_sum = sum(ys_o[:60])
    check(open_sum > 60, "FB NULL open-loop unit-step sums grow ~4n/3", is_null=True)
    # matched null: wrong input path (c = 0) leaves a nonzero limiting output,
    # so no horizon-independent interval bound exists
    xs_c, ys_c = simulate(g, Fraction(0), [Fraction(1)] * 200)
    check(g * 0 + a - 1 != 0, "FB NULL c=0 leaves d-coefficient a-1 != 0")
    steady_y = -(a - 1) / (g - L)
    check(abs(ys_c[199] - steady_y) < Fraction(1, 100),
          "FB NULL c=0 unit step converges to nonzero -4/5")
    check(abs(sum(ys_c[:200])) > 100,
          "FB NULL c=0 interval sums grow linearly (no uniform bound)", is_null=True)

    # --- Bode waterbed / quarter-frequency peak monitor -------------------
    # closed transfer (c = 0): H(lam) = (lam - a) / ((lam - a)(lam - q) + g)
    # open channel:              H_o(lam) = 1 / (lam - q)
    def H_closed_sq(lam, gain, cpath):
        W = gmul(gsub(lam, (a, Fraction(0))), gsub(lam, (q, Fraction(0))))
        P = gadd(W, (gain, Fraction(0)))
        num = gsub(lam, (a + gain * cpath, Fraction(0)))
        return gnorm2(num) / gnorm2(P), W

    def H_open_sq(lam):
        return Fraction(1) / gnorm2(gsub(lam, (q, Fraction(0))))

    pts = pythagorean_points(5)
    for lam in pts:
        hc, W = H_closed_sq(lam, g, Fraction(0))
        ho = H_open_sq(lam)
        # exact equivalence: closed beats open iff g + 2 Re((lam-a)(lam-q)) < 0
        check((hc > ho) == (g + 2 * W[0] < 0),
              "FB frequency-test equivalence on unit-circle grid point")
    # quarter-frequency point lam = i (period-4 input)
    lam_i = (Fraction(0), Fraction(1))
    hc_i, _ = H_closed_sq(lam_i, g, Fraction(0))
    ho_i = H_open_sq(lam_i)
    check(hc_i == Fraction(656, 585), "FB quarter-frequency |H(i)|^2 == 656/585")
    check(ho_i == Fraction(16, 17), "FB open quarter-frequency |H_o(i)|^2 == 16/17")
    check(656 * 17 > 585 * 16, "FB 656/585 > 16/17 (cross-multiplied)")
    check(hc_i > 1, "FB quarter-frequency absolute amplification |H(i)|^2 > 1")
    # DC and Nyquist monitors attenuate (consistency with dc_closed = -4/5)
    hc_1, _ = H_closed_sq((Fraction(1), Fraction(0)), g, Fraction(0))
    check(hc_1 == Fraction(16, 25) and hc_1 == dc_closed * dc_closed,
          "FB DC monitor |H(1)|^2 == 16/25 == (4/5)^2 < 1")
    hc_m1, _ = H_closed_sq((Fraction(-1), Fraction(0)), g, Fraction(0))
    check(hc_m1 < 1, "FB Nyquist monitor |H(-1)|^2 < 1")

    # waterbed lower bound for ANY input path c, exact via Lyapunov mean-square
    # F(lam) = closed/open = (lam - a - g c)(lam - q) / P(lam) = 1 + (b1 lam + b0)/P
    # Laurent coefficients h1 = -g c, h2 = -g(1 + a c); mean |F|^2 = 1 + sum h_k^2
    # computed exactly from the 2x2 Lyapunov equation X = A^T X A + e1 e1^T.
    def waterbed_mean_sq(cpath):
        p1 = a + q
        p0 = a * q + g
        b1 = -g * cpath
        b0 = g * (q * cpath - 1)
        denom = (1 - p1 * p1 - p0 * p0) + 2 * p1 * p1 * p0 / (1 + p0)
        x11 = 1 / denom
        x12 = -p0 * p1 * x11 / (1 + p0)
        x22 = p0 * p0 * x11
        X = [[x11, x12], [x12, x22]]
        w = [b1, -b0 / p0]
        val = sum(w[i] * X[i][j] * w[j] for i in range(2) for j in range(2))
        h1 = b1
        h2 = b0 + p1 * b1
        return 1 + val, h1, h2

    for cpath in (Fraction(0), c_comp, Fraction(1, 3), Fraction(1)):
        mean_sq, h1, h2 = waterbed_mean_sq(cpath)
        check(h1 == -g * cpath, "FB waterbed Laurent h1 == -g c")
        check(h2 == -g * (1 + a * cpath), "FB waterbed Laurent h2 == -g(1 + a c)")
        lb = 1 + g * g * (cpath * cpath + (1 + a * cpath) ** 2)
        check(mean_sq >= 1 + h1 * h1 + h2 * h2,
              "FB waterbed mean-square >= 1 + h1^2 + h2^2 (Parseval)")
        check(mean_sq >= lb, "FB waterbed mean-square >= 1 + g^2(c^2+(1+ac)^2)")
        check(mean_sq > 1, "FB waterbed: some frequency is always amplified")
        # direct series cross-check (partial sum <= exact mean)
        p1 = a + q
        p0 = a * q + g
        hs = [h1, h2]
        for _ in range(3, 120):
            hs.append(p1 * hs[-1] - p0 * hs[-2])
        direct = 1 + sum(h * h for h in hs)
        check(direct <= mean_sq, "FB waterbed series partial sum <= exact mean")
    # completing the square: c^2 + (1+ac)^2 >= 1/(1+a^2), equality at c = -a/(1+a^2)
    for cpath in (Fraction(0), c_comp, Fraction(1), Fraction(-4, 41), Fraction(3, 7)):
        lhs_sq = cpath * cpath + (1 + a * cpath) ** 2
        rhs_sq = (1 + a * a) * (cpath + a / (1 + a * a)) ** 2 + 1 / (1 + a * a)
        check(lhs_sq == rhs_sq, "FB completing-the-square identity in c")
    c_star = -a / (1 + a * a)
    check(c_star * c_star + (1 + a * c_star) ** 2 == 1 / (1 + a * a),
          "FB waterbed minimum 1/(1+a^2) attained at c = -a/(1+a^2)")
    wb_floor = 1 + g * g / (1 + a * a)
    check(wb_floor == Fraction(45, 41) and wb_floor > 1,
          "FB universal waterbed floor 1 + g^2/(1+a^2) == 45/41 > 1")
    # exhibit actual amplified frequencies on the exact unit-circle grid
    for cpath in (Fraction(0), c_comp):
        best = None
        best_lam = None
        for lam in pts:
            W = gmul(gsub(lam, (a, Fraction(0))), gsub(lam, (q, Fraction(0))))
            P = gadd(W, (g, Fraction(0)))
            num = gmul(gsub(lam, (a + g * cpath, Fraction(0))),
                       gsub(lam, (q, Fraction(0))))
            fsq = gnorm2(num) / gnorm2(P)
            if best is None or fsq > best:
                best = fsq
                best_lam = lam
        check(best > 1, "FB grid exhibits amplified frequency for c=%s" % cpath)
        if cpath == c_comp:
            out["waterbed_peak_ccomp"] = (best, best_lam)
        else:
            out["waterbed_peak_c0"] = (best, best_lam)
    mean_c0, _, _ = waterbed_mean_sq(Fraction(0))
    mean_cc, _, _ = waterbed_mean_sq(c_comp)
    out["waterbed_means"] = (mean_c0, mean_cc)
    out["dc"] = (dc_closed, dc_open)
    out["qfreq"] = (hc_i, ho_i)
    return out


# ---------------------------------------------------------------------------
# Module 3: anisotropic sheared-damping bandpass + symplectic J_4 lift
# ---------------------------------------------------------------------------

def module_bandpass():
    out = {}
    s = Fraction(4)
    U = [[Fraction(1), s], [Fraction(0), Fraction(1)]]
    U_inv = inv2(U)
    r = Fraction(3, 4)
    t = Fraction(1, 4)
    e2 = [Fraction(0), Fraction(1)]

    # exact finite-horizon transient gain on the e2 readout, k = 0..12
    norms_sq = []
    R_mats = []
    for k in range(0, 13):
        Dk = [[r ** k, Fraction(0)], [Fraction(0), t ** k]]
        Rk = mat_mul(mat_mul(U_inv, Dk), U)
        R_mats.append(Rk)
        norms_sq.append(vec_norm2(mat_vec(Rk, e2)))
    check(norms_sq[0] == 1, "BP k=0 exact unity")
    check(norms_sq[1] == Fraction(65, 16) and norms_sq[1] > 1,
          "BP k=1 bandpass peak 65/16 > 1")
    check(norms_sq[2] == Fraction(1025, 256) and norms_sq[2] > 1,
          "BP k=2 sustained bandpass 1025/256 > 1")
    check(norms_sq[1] >= max(norms_sq), "BP e2 readout peaks at k=1")
    check(all(norms_sq[k] < 1 for k in range(5, 13)),
          "BP e2 readout below 1 for k >= 5")

    # full operator-norm classification via exact margin det(I - R_k^T R_k)
    # R_k = [[r^k, s(r^k - t^k)], [0, t^k]] is upper triangular, so
    # det(I - R_k^T R_k) = (1 - r^2k)(1 - t^2k) - s^2 (r^k - t^k)^2
    def bp_margin(k):
        rk, tk = r ** k, t ** k
        return (1 - rk * rk) * (1 - tk * tk) - s * s * (rk - tk) ** 2

    unsafe = [k for k in range(1, 41) if bp_margin(k) < 0]
    check(unsafe == [1, 2, 3, 4], "BP full-norm unsafe window == [1..4]")
    def bp_R(k):
        rk, tk = r ** k, t ** k
        return mat_mul(mat_mul(U_inv, [[rk, Fraction(0)], [Fraction(0), tk]]), U)

    for k in (1, 4, 5, 6, 40):
        Rk = bp_R(k)
        Gk = mat_sub(eye(2), mat_mul(mat_T(Rk), Rk))
        check(det2(Gk) == bp_margin(k), "BP margin matches full matrix at k=%d" % k)
        check(sylvester_pd(Gk) == (bp_margin(k) > 0),
              "BP Sylvester classification at k=%d" % k)
    # guaranteed contraction for k >= k0 = 6 via exact Frobenius tail bound:
    # ||R_k||_F^2 = r^2k + s^2(r^k - t^k)^2 + t^2k <= (2 + s^2) r^2k = 18 (9/16)^k
    for k in range(0, 41):
        rk, tk = r ** k, t ** k
        frob2 = rk * rk + s * s * (rk - tk) ** 2 + tk * tk
        check(frob2 <= 18 * (Fraction(9, 16) ** k),
              "BP Frobenius tail bound holds at k=%d" % k)
    check(18 * (Fraction(9, 16) ** 6) < 1, "BP tail bound < 1 from k0 = 6 on")
    check(18 * (Fraction(9, 16) ** 5) > 1, "BP tail bound exceeds 1 at k = 5 (k0 sharp)")
    # zero exponential blowup: the bound decays like (3/4)^k, not e^{+ad}
    check(18 * (Fraction(9, 16) ** 40) * 10 ** 8 < 1,
          "BP zero blowup: gain bound < 10^-8 by k = 40")
    for k in range(6, 41):
        Rk = bp_R(k)
        Gk = mat_sub(eye(2), mat_mul(mat_T(Rk), Rk))
        check(sylvester_pd(Gk), "BP guaranteed contraction (Sylvester PD) at k=%d" % k)
    out["unsafe"] = unsafe
    out["k0"] = 6

    # exact symplectic cotangent lift S_k = diag(R_k, R_k^-T) preserves J_4
    J4 = [[Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
          [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
          [Fraction(-1), Fraction(0), Fraction(0), Fraction(0)],
          [Fraction(0), Fraction(-1), Fraction(0), Fraction(0)]]
    for k in range(0, 9):
        Rk = R_mats[k]
        R_inv_t = mat_T(inv2(Rk))
        S4 = [[Rk[0][0], Rk[0][1], Fraction(0), Fraction(0)],
              [Rk[1][0], Rk[1][1], Fraction(0), Fraction(0)],
              [Fraction(0), Fraction(0), R_inv_t[0][0], R_inv_t[0][1]],
              [Fraction(0), Fraction(0), R_inv_t[1][0], R_inv_t[1][1]]]
        check(mat_mul(mat_mul(mat_T(S4), J4), S4) == J4,
              "BP symplectic cotangent lift preserves J_4 at k=%d" % k)
        check(det_exact(S4) == 1, "BP lift is volume preserving (det == 1) at k=%d" % k)
        # honest boundary: the bare damped R_k alone is NOT symplectic (k >= 1)
        if k >= 1:
            check(det2(Rk) == (r * t) ** k and det2(Rk) < 1,
                  "BP bare damped R_k has det < 1 (not itself symplectic) at k=%d" % k)

    # matched null (Class C wall): no nonzero bilinear form is invariant under
    # a dilation-rotation with |lam| != 1: ||G^T M G||_F^2 = lam^4 ||M||_F^2
    lam = Fraction(2)
    Q34 = [[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]]
    G_dil = mat_scale(lam, Q34)
    for M_test in ([[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
                   [[Fraction(0), Fraction(1)], [Fraction(-1), Fraction(0)]],
                   [[Fraction(2), Fraction(3)], [Fraction(-1), Fraction(5)]]):
        lhs_f = sum(x * x for row in mat_mul(mat_mul(mat_T(G_dil), M_test), G_dil)
                    for x in row)
        rhs_f = sum(x * x for row in M_test for x in row)
        check(lhs_f == (lam ** 4) * rhs_f and lhs_f != rhs_f,
              "BP NULL bilinear invariance impossible for |lam| != 1", is_null=True)
    out["k1"] = norms_sq[1]
    out["k2"] = norms_sq[2]
    return out


# ---------------------------------------------------------------------------

def main():
    guard = module_guard()
    fb = module_feedback()
    bp = module_bandpass()

    print("REOPEN_FEEDBACK_BANDPASS_PROTO: PASS")
    print("TOTAL_EXACT_CHECKS: %d" % CHECKS)
    print("MATCHED_NULL_CHECKS: %d" % NULLS)
    fi, fo, ft, fs = guard["frames"]
    print("GUARD_FRAMES: invertible=%d one_pass=%d two_pass_norm=%d spectral=%d"
          % (fi, fo, ft, fs))
    n2e1, ddef, bad, nrots = guard["catmap"]
    print("GUARD_CATMAP: norm2_e1=%s det_H_DHD=%s unsafe_switches=%d/%d cure=%s"
          % (n2e1, ddef, bad, nrots, guard["cure"]))
    print("GUARD_DWELL: unsafe_k=%s forward_null=clean single_pass=monotone"
          % ",".join(str(k) for k in guard["dwell_unsafe"]))
    dc_c, dc_o = fb["dc"]
    hq, ho = fb["qfreq"]
    print("FEEDBACK_DC: L=3/16 V=11/16 g=1/2 dc_closed=%s dc_open=%s step_y3=13/16,21/16,29/16"
          % (dc_c, dc_o))
    print("FEEDBACK_QFREQ: |H(i)|^2=%s open=%s" % (hq, ho))
    m0, mc = fb["waterbed_means"]
    print("FEEDBACK_WATERBED: mean_c0=%s mean_ccomp=%s floor=45/41 peak_c0=%s peak_ccomp=%s"
          % (m0, mc, fb["waterbed_peak_c0"][0], fb["waterbed_peak_ccomp"][0]))
    print("FEEDBACK_INTERVAL: c=-1/2 gc=1-a=-1/4 max_sum=%s bound=44 lyapunov=13/16"
          % fb["max_interval_sum"])
    print("BANDPASS: k1=%s k2=%s unsafe_k=%s k0=%d j4=preserved det_S=1"
          % (bp["k1"], bp["k2"], ",".join(str(k) for k in bp["unsafe"]), bp["k0"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
