"""Exact rational prototype and obstruction benchmark for reopened passive-chip
mechanisms (audit classes A-4a, A-4b, B-1, B-3).

Contents
--------
A-4a  Asymmetric exterior Dirichlet-to-Neumann (DtN) contact coupling on an
      exact finite-graph Laplacian: Schur-complement transfer matrix T with
      det(T) = 1/48 (full rank) contrasted against symmetric contact
      deadlocks det(T) = 0, a parametrized family det(T(t)) = t(62-29t)/1584,
      exact condition-number bound, and explicit boundary-input power budget
      (no free lunch).
A-4b  Harmonic quadratic beat-mixing XOR gate: exact trigonometric-identity
      realization of nonlinear XOR (Delta = -2) via 2 cos(t1) cos(t2),
      contrasted against the linear-additive reciprocity wall (Delta = 0 for
      every additive readout, verified exhaustively). NO_FORCED_LINK: the
      mixer is a nonlinear (bilinear) element; no claim is made that passive
      LINEAR media realize XOR.
B-1   Decoupled formation-staging-retraction gate: exact finite-state model
      separating internal formation threshold B from external visibility
      threshold C (B < C), exhaustive reachable-state verification, matched
      coupled-gate (B = C) null, and exact poison-trace contrast.
B-3   Clean-scratch reversible permutation circuit (x, b, 0) -> (x, b^f(x), 0)
      verified exhaustively (bijection, involution, scratch restored on all
      inputs), contrasted against dirty-word catalytic corruption witness
      (0,0,1,0) -> (0,0,1,1).

Discipline: pure standard-library int/Fraction arithmetic, zero floats in
exact claims, zero bare asserts (explicit check() raises RuntimeError),
deterministic byte-identical output under -I -B, -I -O -B, -I -B -W error.
"""

from fractions import Fraction
import sys

CHECKS = 0


def check(condition, label):
    global CHECKS
    if not condition:
        raise RuntimeError("CHECK FAILED: " + label)
    CHECKS += 1


# ---------------------------------------------------------------------------
# Exact linear algebra over Fraction
# ---------------------------------------------------------------------------

def mat_mul(a, b):
    rows = len(a)
    cols = len(b[0])
    inner = len(b)
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def mat_vec(a, v):
    return [sum(a[i][j] * v[j] for j in range(len(v))) for i in range(len(a))]


def det2(a):
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def inv2(a):
    d = det2(a)
    check(d != 0, "inv2 requires nonzero determinant")
    return [
        [a[1][1] / d, -a[0][1] / d],
        [-a[1][0] / d, a[0][0] / d],
    ]


def frobenius_sq(a):
    return sum(x * x for row in a for x in row)


def rank_exact(rows):
    """Exact rank of a list of Fraction row vectors via Gaussian elimination."""
    m = [list(r) for r in rows]
    ncols = len(m[0]) if m else 0
    rank = 0
    for col in range(ncols):
        pivot = None
        for r in range(rank, len(m)):
            if m[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        pv = m[rank][col]
        m[rank] = [x / pv for x in m[rank]]
        for r in range(len(m)):
            if r != rank and m[r][col] != 0:
                factor = m[r][col]
                m[r] = [m[r][c] - factor * m[rank][c] for c in range(ncols)]
        rank += 1
        if rank == len(m):
            break
    return rank


# ---------------------------------------------------------------------------
# Finite-graph Laplacian and Schur-complement DtN map
# ---------------------------------------------------------------------------
# Node order: 0 = B1, 1 = B2 (boundary ports), 2 = I1, 3 = I2 (interior).
# Edges are (i, j, conductance); j = -1 denotes a conductance to ground.

def build_laplacian(n, edges):
    L = [[Fraction(0)] * n for _ in range(n)]
    for (i, j, c) in edges:
        c = Fraction(c)
        check(c > 0, "edge conductance must be positive")
        L[i][i] += c
        if j >= 0:
            L[j][j] += c
            L[i][j] -= c
            L[j][i] -= c
    return L


def dtn_blocks(edges):
    """Return (T, S, det_LII) for the 2-boundary / 2-interior graph.

    T = -L_II^{-1} L_IB  maps boundary voltages to interior voltages
        (interior nodes carry no external current injection).
    S = L_BB - L_BI L_II^{-1} L_IB  is the boundary DtN Schur complement
        (boundary currents induced by boundary voltages).
    """
    L = build_laplacian(4, edges)
    LBB = [[L[0][0], L[0][1]], [L[1][0], L[1][1]]]
    LBI = [[L[0][2], L[0][3]], [L[1][2], L[1][3]]]
    LIB = [[L[2][0], L[2][1]], [L[3][0], L[3][1]]]
    LII = [[L[2][2], L[2][3]], [L[3][2], L[3][3]]]
    dII = det2(LII)
    check(dII > 0, "interior block positive definite (grounded Laplacian minor)")
    LIIinv = inv2(LII)
    T = mat_mul(LIIinv, [[-x for x in row] for row in LIB])
    S = [
        [
            LBB[i][j]
            - sum(LBI[i][k] * LIIinv[k][l] * LIB[l][j] for k in range(2) for l in range(2))
            for j in range(2)
        ]
        for i in range(2)
    ]
    return T, S, dII, L


def edge_power(edges, v):
    """Total dissipated power sum_edges c*(v_i - v_j)^2 (ground = 0)."""
    total = Fraction(0)
    for (i, j, c) in edges:
        vi = v[i]
        vj = Fraction(0) if j < 0 else v[j]
        total += Fraction(c) * (vi - vj) * (vi - vj)
    return total


# ---------------------------------------------------------------------------
# A-4a: asymmetric exterior DtN contact coupling
# ---------------------------------------------------------------------------

def family_edges(t):
    """Parametrized contact family interpolating symmetric deadlock (t=0)
    to the full-rank asymmetric placement (t=1).

    Interior edge I1-I2 conductance 12; interior totals held fixed at
    A = 36 (I1) and D = 48 (I2) by adjusting grounds g1(t) = 12+6t,
    g2(t) = 20+7t. Contact matrix C(t) = [[6-t, 6-5t], [8-6t, 8-t]]
    (rows I1,I2; cols B1,B2). At t=0 columns are equal (B1<->B2 swap
    symmetry) giving det(T) = 0; at t=1, C = [[5,1],[2,7]].
    """
    t = Fraction(t)
    C = [[6 - t, 6 - 5 * t], [8 - 6 * t, 8 - t]]
    g1 = 12 + 6 * t
    g2 = 20 + 7 * t
    edges = [
        (2, 3, Fraction(12)),
        (2, -1, g1),
        (3, -1, g2),
        (0, 2, C[0][0]),
        (1, 2, C[0][1]),
        (0, 3, C[1][0]),
        (1, 3, C[1][1]),
    ]
    return edges


def test_a4a_dtn():
    # --- Full-rank asymmetric placement (t = 1) ---
    edges_asym = family_edges(Fraction(1))
    T, S, dII, L = dtn_blocks(edges_asym)
    check(dII == 1584, "A4a det(L_II) == 1584")
    check(T == [[Fraction(1, 6), Fraction(1, 12)],
                [Fraction(1, 12), Fraction(1, 6)]], "A4a T == (1/12)[[2,1],[1,2]]")
    check(det2(T) == Fraction(1, 48), "A4a det(T) == 1/48 (full rank)")
    Tinv = inv2(T)
    check(Tinv == [[Fraction(8), Fraction(-4)],
                   [Fraction(-4), Fraction(8)]], "A4a T^{-1} == [[8,-4],[-4,8]]")
    check(mat_mul(T, Tinv) == [[Fraction(1), Fraction(0)],
                               [Fraction(0), Fraction(1)]], "A4a T T^{-1} == I")

    # DtN Schur complement: symmetric, positive definite.
    check(S[0][1] == S[1][0], "A4a DtN map S symmetric (reciprocity of L)")
    check(det2(S) == Fraction(639, 16) and det2(S) > 0, "A4a det(S) == 639/16 > 0")
    check(S[0][0] > 0 and S[1][1] > 0, "A4a S positive diagonal")

    # Exact condition-number bound: kappa_2(T) <= kappa_F(T), and
    # kappa_F(T)^2 = ||T||_F^2 * ||T^{-1}||_F^2 = (5/72)*160 = 100/9 < 10^4,
    # so kappa_2(T) < 100 (kill gate kappa(T) < 10^2 holds exactly).
    kappa_f_sq = frobenius_sq(T) * frobenius_sq(Tinv)
    check(frobenius_sq(T) == Fraction(5, 72), "A4a ||T||_F^2 == 5/72")
    check(frobenius_sq(Tinv) == 160, "A4a ||T^{-1}||_F^2 == 160")
    check(kappa_f_sq == Fraction(100, 9), "A4a kappa_F(T)^2 == 100/9")
    check(kappa_f_sq < 10000, "A4a kappa_F(T)^2 < 10^4 => kappa_2(T) < 100")

    # --- Boundary-input budget (no free lunch) ---
    # Steering the interior to the unit drop v_I* = (1, 0) requires boundary
    # voltages v_B = T^{-1} v_I* = (8, -4); the induced boundary currents are
    # i_B = S v_B and the injected power P = v_B . i_B must equal the total
    # edge dissipation (Tellegen/quadratic-form identity), computed two
    # independent exact ways.
    target = [Fraction(1), Fraction(0)]
    vB = mat_vec(Tinv, target)
    check(vB == [Fraction(8), Fraction(-4)], "A4a budget v_B == (8,-4)")
    vI = mat_vec(T, vB)
    check(vI == target, "A4a budget interior drop hits target (1,0)")
    iB = mat_vec(S, vB)
    check(iB == [Fraction(51), Fraction(-33)], "A4a budget i_B == (51,-33)")
    p_schur = vB[0] * iB[0] + vB[1] * iB[1]
    p_edges = edge_power(edges_asym, vB + vI)
    check(p_schur == 540, "A4a budget P_schur == 540")
    check(p_edges == p_schur, "A4a budget edge-sum power == Schur power == 540")

    # --- Symmetric deadlock null (t = 0): det(T) = 0, rank 1 ---
    edges_sym = family_edges(Fraction(0))
    Tsym, Ssym, _, _ = dtn_blocks(edges_sym)
    check(det2(Tsym) == 0, "A4a NULL symmetric det(T) == 0")
    check(Tsym[0][0] == Tsym[0][1] and Tsym[1][0] == Tsym[1][1],
          "A4a NULL symmetric T has equal columns (common-mode only)")
    check(rank_exact(Tsym) == 1, "A4a NULL symmetric rank(T) == 1")
    check(Tsym == [[Fraction(8, 33), Fraction(8, 33)],
                   [Fraction(5, 22), Fraction(5, 22)]], "A4a NULL T_sym exact")
    # Independent steering of I1 alone is impossible: (1,0) not in col(T_sym).
    aug = [Tsym[0] + [Fraction(1)], Tsym[1] + [Fraction(0)]]
    check(rank_exact(aug) == 2 > rank_exact(Tsym),
          "A4a NULL target (1,0) unreachable under symmetric contacts")

    # --- Parametrized family: det(T(t)) = t(62 - 29t)/1584 ---
    ts = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    dets = []
    for t in ts:
        e = family_edges(t)
        Tt, _, _, _ = dtn_blocks(e)
        d = det2(Tt)
        check(d == t * (62 - 29 * t) / 1584, f"A4a family det(T({t})) formula")
        dets.append(d)
    check(dets[0] == 0, "A4a family det(T(0)) == 0 (deadlock endpoint)")
    check(dets[-1] == Fraction(1, 48), "A4a family det(T(1)) == 1/48")
    check(all(d > 0 for d in dets[1:]), "A4a family full rank for all t in (0,1]")

    # No-free-lunch divergence: as t -> 0+ the boundary voltage cost of
    # independent steering diverges exactly.
    inv_f_sq = []
    steer_sq = []
    for t in [Fraction(1), Fraction(1, 2), Fraction(1, 4)]:
        Tt, _, _, _ = dtn_blocks(family_edges(t))
        Ti = inv2(Tt)
        inv_f_sq.append(frobenius_sq(Ti))
        col = mat_vec(Ti, target)
        steer_sq.append(col[0] * col[0] + col[1] * col[1])
    check(inv_f_sq[0] == 160, "A4a divergence ||T(1)^{-1}||_F^2 == 160")
    check(inv_f_sq[0] < inv_f_sq[1] < inv_f_sq[2],
          "A4a divergence ||T(t)^{-1}||_F^2 strictly rises as t -> 0")
    check(steer_sq[0] == 80, "A4a divergence ||T(1)^{-1} e1||^2 == 80")
    check(steer_sq[0] < steer_sq[1] < steer_sq[2],
          "A4a divergence steering cost ||T(t)^{-1} e1||^2 strictly rises as t -> 0")

    return {
        "det_T": det2(T),
        "kappa_f_sq": kappa_f_sq,
        "budget_P": p_schur,
        "det_sym": det2(Tsym),
        "det_t_half": dets[2],
        "invF2_t1": inv_f_sq[0],
        "invF2_tquarter": inv_f_sq[2],
    }


# ---------------------------------------------------------------------------
# A-4b: harmonic quadratic beat-mixing XOR vs linear-additive wall
# ---------------------------------------------------------------------------

def cos_pi_multiple(n):
    """Exact cos(n*pi/2) for integer n: cycle (1, 0, -1, 0)."""
    r = n % 4
    if r == 0:
        return Fraction(1)
    if r == 1:
        return Fraction(0)
    if r == 2:
        return Fraction(-1)
    return Fraction(0)


def test_a4b_xor():
    # --- Linear-additive reciprocity wall (matched NULL) ---
    # Any readout additive in the two key bits, S(a,b) = A(a) + B(b) with
    # ARBITRARY rational tables A, B, has Delta = S00 + S11 - S01 - S10 = 0.
    # Verified exhaustively over all tables with entries in a 5-value set
    # (5^4 = 625 tables), plus targeted rational tables.
    vals = [Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-3, 7)]
    tables_checked = 0
    for a0 in vals:
        for a1 in vals:
            for b0 in vals:
                for b1 in vals:
                    s00 = a0 + b0
                    s01 = a0 + b1
                    s10 = a1 + b0
                    s11 = a1 + b1
                    check(s00 + s11 - s01 - s10 == 0,
                          "A4b NULL additive wall Delta == 0 (exhaustive)")
                    tables_checked += 1
    check(tables_checked == 625, "A4b NULL exhaustive additive tables == 625")

    # --- Quadratic beat mixing: 2 cos(t1) cos(t2) = cos(t1-t2) + cos(t1+t2) ---
    # Fast carrier sampled at theta_k = k*pi/2 (k = 0..3), phase-coded by bits:
    # t1 = (k + 2a)*pi/2, t2 = (k + 2b)*pi/2. All cosines are exact rationals.
    # Pointwise exact verification of the product-to-sum identity (16 cases).
    for k in range(4):
        for a in (0, 1):
            for b in (0, 1):
                t1 = cos_pi_multiple(k + 2 * a)
                t2 = cos_pi_multiple(k + 2 * b)
                lhs = 2 * t1 * t2
                diff = cos_pi_multiple(2 * (a - b))       # cos((a-b)*pi)
                summ = cos_pi_multiple(2 * (k + a + b))    # cos((k+a+b)*pi)
                check(lhs == diff + summ,
                      f"A4b trig identity 2cos cos = cos+cos at k={k},a={a},b={b}")

    # Carrier c_k = cos(k*pi/2) = (1, 0, -1, 0); phase-coded carriers
    # u_a(k) = (-1)^a c_k, v_b(k) = (-1)^b c_k.
    carrier4 = [cos_pi_multiple(k) for k in range(4)]
    check(carrier4 == [Fraction(1), Fraction(0), Fraction(-1), Fraction(0)],
          "A4b carrier4 == (1,0,-1,0)")

    def beat_score(carrier, a, b):
        n = len(carrier)
        sa = Fraction(-1) if a else Fraction(1)
        sb = Fraction(-1) if b else Fraction(1)
        return Fraction(
            sum(2 * (sa * carrier[k]) * (sb * carrier[k]) for k in range(n)), n
        )

    # Fast (sum-frequency) term averages to zero over the period:
    # (1/4) sum_k cos((k+a+b)*pi) = (1/4) sum_k (-1)^(k+a+b) = 0.
    for a in (0, 1):
        for b in (0, 1):
            fast = Fraction(
                sum(cos_pi_multiple(2 * (k + a + b)) for k in range(4)), 4
            )
            check(fast == 0, f"A4b fast term averages to 0 (a={a},b={b})")

    # Slow DC beat: B(a,b) = (-1)^(a+b); readout S = (1 - B)/2 = a XOR b.
    scores = {}
    for a in (0, 1):
        for b in (0, 1):
            B = beat_score(carrier4, a, b)
            check(B == Fraction(-1) ** (a + b), f"A4b beat B({a},{b}) == (-1)^(a+b)")
            s = (Fraction(1) - B) / 2
            scores[(a, b)] = s
            check(s == (a ^ b), f"A4b exact XOR readout ({a},{b})")
    delta_beat = scores[(0, 0)] + scores[(1, 1)] - scores[(0, 1)] - scores[(1, 0)]
    check(delta_beat == -2, "A4b quadratic mixing Delta == -2 (wall broken)")
    check(delta_beat != 0, "A4b beat score is NOT additive (Delta != 0)")

    # Second carrier family member: 6-point carrier cos(k*pi/3) with exact
    # values (1, 1/2, -1/2, -1, -1/2, 1/2); sum of 2c^2 over period = 6,
    # so the beat average is again exactly (-1)^(a+b) and XOR is exact.
    carrier6 = [Fraction(1), Fraction(1, 2), Fraction(-1, 2),
                Fraction(-1), Fraction(-1, 2), Fraction(1, 2)]
    check(sum(2 * c * c for c in carrier6) == 6, "A4b carrier6 energy == 6")
    scores6 = {}
    for a in (0, 1):
        for b in (0, 1):
            B6 = beat_score(carrier6, a, b)
            check(B6 == Fraction(-1) ** (a + b), f"A4b carrier6 beat ({a},{b})")
            s6 = (Fraction(1) - B6) / 2
            scores6[(a, b)] = s6
            check(s6 == (a ^ b), f"A4b carrier6 exact XOR ({a},{b})")
    delta6 = scores6[(0, 0)] + scores6[(1, 1)] - scores6[(0, 1)] - scores6[(1, 0)]
    check(delta6 == -2, "A4b carrier6 Delta == -2")

    return {
        "delta_beat": delta_beat,
        "delta6": delta6,
        "additive_tables": tables_checked,
    }


# ---------------------------------------------------------------------------
# B-1: decoupled formation-staging-retraction gate (exact finite-state model)
# ---------------------------------------------------------------------------
# State: (e, s, v) with e = internal evidence counter (0..Emax),
# s = staged (internally formed) flag, v = externally visible flag.
# Thresholds: formation at e >= B (internal only), visibility at e >= C
# with C > B (external only). Retraction fires only on staged-but-hidden
# updates (v == 0) and resets (s, e) -> (0, 0).

def fsm_transitions(state, B, C, Emax):
    """All (input, next_state) pairs enabled at `state`."""
    e, s, v = state
    out = []
    # obs: observe one unit of evidence (capped)
    out.append(("obs", (min(e + 1, Emax), s, v)))
    # form: internal formation (no external effect)
    if e >= B and s == 0 and v == 0:
        out.append(("form", (e, 1, v)))
    # pub: external visibility (requires strictly more evidence than formation)
    if s == 1 and v == 0 and e >= C:
        out.append(("pub", (e, s, 1)))
    # ret: delayed retraction of a staged-but-hidden update only
    if s == 1 and v == 0:
        out.append(("ret", (0, 0, 0)))
    return out


def reachable_states(B, C, Emax):
    """Exact fixpoint enumeration of all reachable states from (0,0,0)."""
    seen = {(0, 0, 0)}
    frontier = [(0, 0, 0)]
    while frontier:
        nxt = []
        for st in frontier:
            for (_, ns) in fsm_transitions(st, B, C, Emax):
                if ns not in seen:
                    seen.add(ns)
                    nxt.append(ns)
        frontier = nxt
    return seen


def simulate(trace, B, C, Emax):
    """Deterministic simulation; returns list of states after each input.
    Raises RuntimeError if an input is not enabled (guard violation)."""
    st = (0, 0, 0)
    states = [st]
    for inp in trace:
        enabled = dict(fsm_transitions(st, B, C, Emax))
        if inp not in enabled:
            raise RuntimeError(f"B1 trace input {inp} not enabled at {st}")
        st = enabled[inp]
        states.append(st)
    return states


def test_b1_gate():
    B, C, Emax = 2, 4, 5
    check(B < C, "B1 formation threshold strictly below visibility threshold")

    reach = reachable_states(B, C, Emax)
    # Enumerate every transition firing over the reachable set.
    firings = []
    for st in sorted(reach):
        for (inp, ns) in fsm_transitions(st, B, C, Emax):
            firings.append((st, inp, ns))

    # (I1) visibility never fires below C
    check(all(not (inp == "pub" and st[0] < C) for (st, inp, ns) in firings),
          "B1 I1: pub never fires with e < C")
    # (I2) formation never fires below B
    check(all(not (inp == "form" and st[0] < B) for (st, inp, ns) in firings),
          "B1 I2: form never fires with e < B")
    # (I3) decoupling witness: formation fires inside the hidden window
    #      B <= e < C with v == 0 before and after
    witness_form = [
        (st, ns) for (st, inp, ns) in firings
        if inp == "form" and B <= st[0] < C and st[2] == 0 and ns[2] == 0
    ]
    check(len(witness_form) > 0, "B1 I3: formation inside hidden window exists")
    # (I4) staging window nonempty: reachable states with s=1, v=0, B <= e < C
    window = [st for st in reach if st[1] == 1 and st[2] == 0 and B <= st[0] < C]
    check(len(window) > 0, "B1 I4: staging window states reachable")
    # (I5) throughout the window pub is disabled and ret is enabled
    for st in window:
        enabled = dict(fsm_transitions(st, B, C, Emax))
        check("pub" not in enabled, f"B1 I5: pub disabled in window at {st}")
        check("ret" in enabled, f"B1 I5: ret enabled in window at {st}")
    # (I6) zero false retractions: ret never fires from a visible state
    check(all(not (inp == "ret" and st[2] == 1) for (st, inp, ns) in firings),
          "B1 I6: ret never fires when v == 1 (0 false retractions)")
    # (I7) visible implies staged
    check(all(not (st[2] == 1 and st[1] == 0) for st in reach),
          "B1 I7: v == 1 implies s == 1")

    # --- Matched NULL: coupled gate B' = C' = 2 has an empty window ---
    Bp = Cp = 2
    reach_c = reachable_states(Bp, Cp, Emax)
    firings_c = []
    for st in sorted(reach_c):
        for (inp, ns) in fsm_transitions(st, Bp, Cp, Emax):
            firings_c.append((st, inp, ns))
    window_c = [st for st in reach_c if st[1] == 1 and st[2] == 0 and Bp <= st[0] < Cp]
    check(len(window_c) == 0, "B1 NULL coupled gate window [B',C') is empty")
    # ...and there are reachable staged-hidden states where pub IS enabled
    # (formation and publication eligibility coincide):
    coincident = [
        st for st in reach_c
        if st[1] == 1 and st[2] == 0 and "pub" in dict(fsm_transitions(st, Bp, Cp, Emax))
    ]
    check(len(coincident) > 0, "B1 NULL coupled gate: pub enabled immediately after form")

    # --- Exact poison-trace contrast ---
    # Decoupled gate: poison forms at e = 2 (>= B) but is retracted while
    # still hidden (e < C); it never becomes visible.
    trace_dec = ["obs", "obs", "form", "ret"]
    states_dec = simulate(trace_dec, B, C, Emax)
    check(states_dec[-1] == (0, 0, 0), "B1 poison decoupled final state == (0,0,0)")
    check(all(st[2] == 0 for st in states_dec),
          "B1 poison decoupled: never externally visible at any step")
    check(states_dec[2] == (2, 0, 0) and states_dec[3] == (2, 1, 0),
          "B1 poison decoupled: formed hidden at (2,1,0)")

    # Coupled gate: the same poison is published immediately (e = 2 >= C' = 2)
    # and can no longer be retracted (ret guard v == 0 fails).
    trace_coup = ["obs", "obs", "form", "pub"]
    states_coup = simulate(trace_coup, Bp, Cp, Emax)
    check(states_coup[-1] == (2, 1, 1), "B1 poison coupled final state == (2,1,1)")
    check(states_coup[3] == (2, 1, 0), "B1 poison coupled: formed hidden at (2,1,0)")
    check(states_coup[4][2] == 1, "B1 poison coupled: visible immediately after form")
    enabled_after = dict(fsm_transitions(states_coup[-1], Bp, Cp, Emax))
    check("ret" not in enabled_after, "B1 poison coupled: ret disabled once visible")

    return {
        "reach": len(reach),
        "window": len(window),
        "reach_coupled": len(reach_c),
        "dec_final": states_dec[-1],
        "coup_final": states_coup[-1],
    }


# ---------------------------------------------------------------------------
# B-3: clean-scratch reversible permutation vs dirty-word catalytic corruption
# ---------------------------------------------------------------------------

def test_b3_circuits():
    # --- Clean-scratch XOR permutation circuit on 3 bits (x, b, c) ---
    # For each of the 4 functions f: {0,1} -> {0,1}, the circuit
    #   U_f ; CNOT(c->b) ; U_f     with U_f: c -> c ^ f(x)
    # nets to (x, b, c) -> (x, b ^ c ^ f(x), c): an involution that
    # realizes (x, b, 0) -> (x, b ^ f(x), 0) on the clean subspace and
    # restores the scratch bit c on ALL 8 inputs.
    funcs = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (f(0), f(1))
    all_states3 = [(x, b, c) for x in (0, 1) for b in (0, 1) for c in (0, 1)]

    def u_f(st, f):
        x, b, c = st
        return (x, b, c ^ f[x])

    def cnot_c_to_b(st):
        x, b, c = st
        return (x, b ^ c, c)

    def clean_net(st, f):
        return u_f(cnot_c_to_b(u_f(st, f)), f)

    for f in funcs:
        # each step is a bijection on all 8 states
        for step in (lambda st: u_f(st, f), cnot_c_to_b, lambda st: u_f(st, f)):
            outs = [step(st) for st in all_states3]
            check(len(set(outs)) == 8, "B3 clean step is a bijection (8 states)")
        outs = [clean_net(st, f) for st in all_states3]
        check(len(set(outs)) == 8, "B3 clean net is a permutation of 8 states")
        # involution: applying twice is the identity
        check(all(clean_net(clean_net(st, f), f) == st for st in all_states3),
              "B3 clean net is an involution")
        # scratch restored on ALL inputs (not only clean ones)
        check(all(clean_net(st, f)[2] == st[2] for st in all_states3),
              "B3 clean scratch restored on all 8 inputs")
        # exact XOR on the clean subspace
        for x in (0, 1):
            for b in (0, 1):
                out = clean_net((x, b, 0), f)
                check(out == (x, b ^ f[x], 0),
                      f"B3 clean (x,b,0)->(x,b^f(x),0) exact f={f} x={x} b={b}")
        # the spec map on the clean subspace is itself a bijection
        spec_outs = [(x, b ^ f[x], 0) for x in (0, 1) for b in (0, 1)]
        check(len(set(spec_outs)) == 4, "B3 clean spec map bijective on clean subspace")

    # --- Same-width 4-bit comparison: (x, b, w1, w0), borrowed word w ---
    all_states4 = [
        (x, b, w1, w0)
        for x in (0, 1) for b in (0, 1) for w1 in (0, 1) for w0 in (0, 1)
    ]

    # Clean-4: use w0 as scratch WITH restoration (f(x) = x):
    # net (x, b, w1, w0) -> (x, b ^ w0 ^ x, w1, w0).
    def clean4(st):
        x, b, w1, w0 = st
        c1 = w0 ^ x            # U_f: compute f(x) into scratch
        b2 = b ^ c1            # CNOT(scratch -> b)
        c3 = c1 ^ x            # U_f: uncompute, scratch restored
        return (x, b2, w1, c3)

    outs = [clean4(st) for st in all_states4]
    check(len(set(outs)) == 16, "B3 clean4 is a permutation of 16 states")
    check(all(clean4(st)[2:] == st[2:] for st in all_states4),
          "B3 clean4 borrowed word preserved on ALL 16 inputs (0 corruptions)")
    check(all(clean4((x, b, w1, 0)) == (x, b ^ x, w1, 0)
              for x in (0, 1) for b in (0, 1) for w1 in (0, 1)),
          "B3 clean4 exact XOR whenever scratch w0 == 0")
    clean4_corrupt = sum(1 for st in all_states4 if clean4(st)[2:] != st[2:])
    check(clean4_corrupt == 0, "B3 clean4 corruption count == 0")

    # Dirty-4 (catalytic, no restoration): CNOT(x->b) then CNOT(w1->w0),
    # i.e. the lender's word is used as workspace and not returned.
    def dirty4(st):
        x, b, w1, w0 = st
        return (x, b ^ x, w1, w0 ^ w1)

    outs = [dirty4(st) for st in all_states4]
    check(len(set(outs)) == 16, "B3 dirty4 is globally a permutation (reversible)")
    # required corruption witness
    check(dirty4((0, 0, 1, 0)) == (0, 0, 1, 1),
          "B3 dirty witness (0,0,1,0) -> (0,0,1,1) exact")
    dirty4_corrupt = sum(1 for st in all_states4 if dirty4(st)[2:] != st[2:])
    check(dirty4_corrupt == 8, "B3 dirty4 corruption count == 8 (> 0)")
    check(dirty4_corrupt > clean4_corrupt,
          "B3 matched null: dirty corruptions (8) > clean corruptions (0)")
    # the dirty circuit still computes b ^ x correctly everywhere: the
    # corruption is specifically in the borrowed word, not the target bit
    check(all(dirty4(st)[1] == st[1] ^ st[0] for st in all_states4),
          "B3 dirty4 target bit b^x correct on all 16 (corruption is in w)")
    # and the dirty map does not preserve the borrowed word
    check(any(dirty4(st)[2:] != st[2:] for st in all_states4),
          "B3 dirty4 does not preserve borrowed word")

    return {
        "clean_corrupt": clean4_corrupt,
        "dirty_corrupt": dirty4_corrupt,
        "witness": ((0, 0, 1, 0), dirty4((0, 0, 1, 0))),
    }


# ---------------------------------------------------------------------------

def main():
    r_a4a = test_a4a_dtn()
    r_a4b = test_a4b_xor()
    r_b1 = test_b1_gate()
    r_b3 = test_b3_circuits()

    print("REOPEN_PASSIVE_DTN_GATES_PROTO: PASS")
    print(f"TOTAL_EXACT_CHECKS: {CHECKS}")
    print(
        "A4A_DTN_ASYMM: det_T={det} kappaF2={k} budget_P={p}".format(
            det=r_a4a["det_T"], k=r_a4a["kappa_f_sq"], p=r_a4a["budget_P"]
        )
    )
    print(
        "A4A_DTN_SYM_NULL: det_T={d} rank=1 common_mode_only=true".format(
            d=r_a4a["det_sym"]
        )
    )
    print(
        "A4A_FAMILY: det(t)=t(62-29t)/1584 det(1/2)={dh} "
        "invF2(t=1)={i1} invF2(t=1/4)={iq}".format(
            dh=r_a4a["det_t_half"], i1=r_a4a["invF2_t1"], iq=r_a4a["invF2_tquarter"]
        )
    )
    print(
        "A4B_XOR: delta_beat={d} delta_carrier6={d6} additive_null_tables={n}".format(
            d=r_a4b["delta_beat"], d6=r_a4b["delta6"], n=r_a4b["additive_tables"]
        )
    )
    print(
        "B1_GATE: B=2 C=4 reachable={r} window_states={w} "
        "coupled_reachable={rc} false_retractions=0".format(
            r=r_b1["reach"], w=r_b1["window"], rc=r_b1["reach_coupled"]
        )
    )
    print(
        "B1_POISON: decoupled_final={d} coupled_final={c}".format(
            d=r_b1["dec_final"], c=r_b1["coup_final"]
        )
    )
    print(
        "B3_CLEAN: corruptions={c} permutation=true involution=true "
        "xor_exact=true".format(c=r_b3["clean_corrupt"])
    )
    print(
        "B3_DIRTY_NULL: corruptions={c} witness={w0}->{w1}".format(
            c=r_b3["dirty_corrupt"], w0=r_b3["witness"][0], w1=r_b3["witness"][1]
        )
    )
    print(
        "NO_FORCED_LINK: beat mixer is a nonlinear (bilinear) element; "
        "passive LINEAR media proven Delta=0 (625/625 additive tables); "
        "no hardware/energy claim is made or implied"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
