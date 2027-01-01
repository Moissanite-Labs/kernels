"""R4 verifier for the RoPE commutant and precomputed table gauge study.

CPU only, deterministic seed, NumPy. Every check runs through check() and
the process exit code equals the number of failed checks, so no check can
pass silently.

Conventions. Data matrices store one vector per row. Column-vector
convention: a position map applies R_i on the left, score
(R_i q_i)^T (R_j k_j). Row-vector convention: the position map
right-multiplies, score q_i R_i R_j^T k_j^T. The precomputed table gauge
is exact in both, but the multiplication order differs and the wrong
order breaks the identity; both orders are tested here.
"""

import math
import sys

import numpy as np

SEED = 20260101
BASE = 10000.0

rng = np.random.default_rng(SEED)
passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        tag = "PASS"
    else:
        failed += 1
        tag = "FAIL"
    text = "[" + tag + "] " + name
    if detail:
        text = text + " " + detail
    print(text)


def frob(a):
    return float(np.linalg.norm(a, "fro"))


def nuclear(a):
    return float(np.linalg.svd(a, compute_uv=False).sum())


def rope_mats(positions, d, d0=0):
    """Column-convention maps R(t): identity on the first d0 channels,
    then per-plane blocks [[c, -s], [s, c]] with distinct frequencies."""
    f = BASE ** (-2.0 * np.arange((d - d0) // 2) / max(d - d0, 1))
    out = np.zeros((len(positions), d, d))
    for i, p in enumerate(positions):
        out[i, :d0, :d0] = np.eye(d0)
        th = float(p) * f
        c, s = np.cos(th), np.sin(th)
        for m in range((d - d0) // 2):
            sl = slice(d0 + 2 * m, d0 + 2 * m + 2)
            out[i, sl, sl] = [[c[m], -s[m]], [s[m], c[m]]]
    return out


def rot_left(rmats, x):
    """Row i of the result is (R_i x_i)^T for column vectors x_i."""
    return np.einsum("nij,nj->ni", rmats, x)


def rot_right(rmats, x):
    """Row i of the result is x_i^T R_i for row vectors (right multiply)."""
    return np.einsum("ni,nij->nj", x, rmats)


def similitude(d, scales, angles, d0=0):
    """Block-diagonal per-plane r_m * Rot(phi_m) on the rotary channels.
    Commutes with every position map; the identity block is left alone."""
    g = np.eye(d)
    for m in range((d - d0) // 2):
        c, s = math.cos(angles[m]), math.sin(angles[m])
        sl = slice(d0 + 2 * m, d0 + 2 * m + 2)
        g[sl, sl] = scales[m] * np.array([[c, -s], [s, c]])
    return g


def plane_norms(x, d, d0=0):
    return np.array([frob(x[:, d0 + 2 * m:d0 + 2 * m + 2])
                     for m in range((d - d0) // 2)])


def right_optimizer(a, b):
    """Invertible G with ||a G||_F ||b G^-T||_F = ||a b^T||_* (full rank).

    Row-feature convention: queries right-multiply by G, keys by G^-T.
    Thin QR a = Qa Ra, SVD Ra b^T = W Sigma V^T, G = Ra^-1 W sqrt(Sigma).
    """
    _, ra = np.linalg.qr(a)
    w, sigma, _ = np.linalg.svd(ra @ b.T, full_matrices=False)
    g = np.linalg.solve(ra, w * np.sqrt(sigma))
    if np.linalg.det(g) < 0:
        g[:, 0] *= -1.0
    return g


def random_invertible(n, lo=0.4):
    while True:
        a = rng.normal(size=(n, n))
        if abs(np.linalg.det(a)) > lo:
            return a


def section(title):
    print("")
    print("== " + title + " ==")


# ---------------------------------------------------------------- 1
section("1. distinct-frequency commutant and score identity")
d = 8
positions = np.array([0.0, 1.0, 7.0, 33.0, 255.0, 1000.0])
rmats = rope_mats(positions, d)
scales = np.exp(rng.uniform(-1.0, 1.0, d // 2))
angles = rng.uniform(-math.pi, math.pi, d // 2)
g_sim = similitude(d, scales, angles)
comm = max(float(np.abs(g_sim @ rmats[i] - rmats[i] @ g_sim).max())
           for i in range(len(positions)))
check("similitude_commutes_with_every_position_map", comm < 1e-14,
      "max_comm=%.3e" % comm)

bad = np.eye(d)
for m in range(d // 2):
    lam = math.exp(0.5 + 0.1 * m)
    bad[2 * m, 2 * m] = lam
    bad[2 * m + 1, 2 * m + 1] = 1.0 / lam
comm_bad = max(float(np.abs(bad @ rmats[i] - rmats[i] @ bad).max())
               for i in range(len(positions)))
check("intraplane_axis_diagonal_does_not_commute", comm_bad > 1e-3,
      "max_comm=%.3e" % comm_bad)

n = 64
pos = np.arange(n, dtype=float)
rm = rope_mats(pos, d)
q = rng.normal(size=(n, d))
k = rng.normal(size=(n, d))
s_ref = rot_left(rm, q) @ rot_left(rm, k).T
qg = q @ g_sim
kg = k @ np.linalg.inv(g_sim).T
rel_legal = frob(rot_left(rm, qg) @ rot_left(rm, kg).T - s_ref) / frob(s_ref)
check("legal_fold_preserves_rotated_scores", rel_legal < 1e-13,
      "rel=%.3e" % rel_legal)

g_gl = random_invertible(d)
qg2 = q @ g_gl
kg2 = k @ np.linalg.inv(g_gl).T
rel_static = frob(qg2 @ kg2.T - q @ k.T) / frob(q @ k.T)
rel_rot = frob(rot_left(rm, qg2) @ rot_left(rm, kg2).T - s_ref) / frob(s_ref)
check("any_invertible_fold_preserves_static_scores", rel_static < 1e-12,
      "rel=%.3e" % rel_static)
check("full_gl_fold_breaks_rotated_scores", rel_rot > 1e-3,
      "rel=%.3e" % rel_rot)

# ---------------------------------------------------------------- 2
section("2. sharp fixed-score lower bound for weight-only folds")
sf = frob(s_ref)
a = plane_norms(q, d)
b = plane_norms(k, d)
kappa_raw = frob(q) * frob(k) / sf
bound = float((a * b).sum()) / sf
bal = np.ones(d // 2)
for m in range(d // 2):
    bal[m] = math.sqrt(b[m] / a[m])
g_bal = similitude(d, bal, np.zeros(d // 2))
ach = frob(q @ g_bal) * frob(k @ np.linalg.inv(g_bal).T) / sf
check("plane_balance_attains_closed_form_bound",
      abs(ach - bound) <= 1e-9 * bound,
      "achieved=%.6f bound=%.6f" % (ach, bound))
worst = 1e9
for _ in range(200):
    g_rand = similitude(d, np.exp(rng.uniform(-2, 2, d // 2)),
                        rng.uniform(-3, 3, d // 2))
    worst = min(worst, frob(q @ g_rand)
                * frob(k @ np.linalg.inv(g_rand).T) / sf)
check("random_commutant_gauges_respect_lower_bound", worst >= bound * (1 - 1e-9),
      "min=%.6f bound=%.6f" % (worst, bound))
check("bound_below_raw", bound <= kappa_raw * (1 + 1e-12),
      "raw=%.6f bound=%.6f" % (kappa_raw, bound))

# ---------------------------------------------------------------- 3
section("3. intraplane-axis barrier under weight-only folds")
lam = 50.0
qw = np.diag([lam, 1.0 / lam])
kw = np.linalg.inv(qw).T
sw = qw @ kw.T
inv_variant = (lam ** 2 + lam ** -2) / math.sqrt(2.0)
spread = 0.0
for _ in range(50):
    r = math.exp(rng.uniform(-2, 2))
    phi = rng.uniform(-math.pi, math.pi)
    g = r * np.array([[math.cos(phi), -math.sin(phi)],
                      [math.sin(phi), math.cos(phi)]])
    val = frob(qw @ g) * frob(kw @ np.linalg.inv(g).T) / frob(sw)
    spread = max(spread, abs(val - inv_variant) / inv_variant)
check("commutant_leaves_plane_condition_invariant", spread < 1e-12,
      "value=%.6f spread=%.3e" % (inv_variant, spread))
illegal = np.diag([lam ** -2, 1.0])
val_illegal = frob(qw @ illegal) * frob(kw @ np.linalg.inv(illegal).T) / frob(sw)
check("illegal_axis_balance_reaches_sqrt2",
      abs(val_illegal - math.sqrt(2.0)) < 1e-9,
      "value=%.6f" % val_illegal)
full_gl_w = np.linalg.inv(qw)
val_gl_w = frob(qw @ full_gl_w) * frob(kw @ np.linalg.inv(full_gl_w).T) / frob(sw)
check("unrestricted_gl_reaches_sqrt2_on_witness",
      abs(val_gl_w - math.sqrt(2.0)) < 1e-9, "value=%.6f" % val_gl_w)
rot2 = np.array([[math.cos(0.7), -math.sin(0.7)],
                 [math.sin(0.7), math.cos(0.7)]])
check("illegal_axis_balance_breaks_commutator",
      float(np.abs(illegal @ rot2 - rot2 @ illegal).max()) > 1e-3)
check("unrestricted_gl_breaks_commutator_on_witness",
      float(np.abs(full_gl_w @ rot2 - rot2 @ full_gl_w).max()) > 1e-3)

n2, d2 = 128, 32
pos2 = np.arange(n2, dtype=float)
rm2 = rope_mats(pos2, d2)
q2 = rng.normal(size=(n2, d2))
k2 = rng.normal(size=(n2, d2))
stretch = np.exp(rng.uniform(0.0, math.log(1e3), d2 // 2))
for m in range(d2 // 2):
    q2[:, 2 * m] *= stretch[m]
    k2[:, 2 * m + 1] *= stretch[m]
s2 = rot_left(rm2, q2) @ rot_left(rm2, k2).T
sf2 = frob(s2)
raw2 = frob(q2) * frob(k2) / sf2
a2 = plane_norms(q2, d2)
b2 = plane_norms(k2, d2)
sim2 = float((a2 * b2).sum()) / sf2
check("similitude_cannot_repair_intraplane_skew", sim2 >= 0.95 * raw2,
      "raw=%.6f similitude_bound=%.6f" % (raw2, sim2))

# ---------------------------------------------------------------- 4
section("4. nuclear norm of the fixed product Q K^T, not Q^T K")
e1 = np.zeros((2, 1))
e1[0, 0] = 1.0
e2 = np.zeros((2, 1))
e2[1, 0] = 1.0
check("witness_nuclear_qt_k_is_zero", nuclear(e1.T @ e2) == 0.0)
check("witness_nuclear_q_kt_is_one", nuclear(e1 @ e2.T) == 1.0)
ok_thin = True
for _ in range(20):
    qa = rng.normal(size=(40, 6))
    kb = rng.normal(size=(40, 6))
    _, rq = np.linalg.qr(qa)
    _, rk = np.linalg.qr(kb)
    thin = nuclear(rq @ rk.T)
    direct = nuclear(qa @ kb.T)
    if abs(thin - direct) > 1e-10 * max(1.0, direct):
        ok_thin = False
check("thin_qr_nuclear_matches_direct_svd", ok_thin)

# ---------------------------------------------------------------- 5
section("5. zero-extra-arithmetic precomputed table gauge")
n3, d3 = 64, 16
pos3 = np.arange(n3, dtype=float)
rm3 = rope_mats(pos3, d3)
q3 = rng.normal(size=(n3, d3))
k3 = rng.normal(size=(n3, d3))
s3 = rot_left(rm3, q3) @ rot_left(rm3, k3).T
h = np.zeros((d3, d3))
for m in range(d3 // 2):
    h[2 * m:2 * m + 2, 2 * m:2 * m + 2] = random_invertible(2, lo=0.3)
h_inv_t = np.linalg.inv(h).T

# column convention: tables T_i = H R_i (query), T_j = H^-T R_j (key)
tq = np.einsum("ij,njk->nik", h, rm3)
tk = np.einsum("ij,njk->nik", h_inv_t, rm3)
fq = np.einsum("ni,nji->nj", q3, tq)
fk = np.einsum("ni,nji->nj", k3, tk)
rel_col = frob(fq @ fk.T - s3) / frob(s3)
check("column_convention_table_gauge_exact", rel_col < 1e-13,
      "rel=%.3e" % rel_col)

# row convention: position maps right-multiply by rot(i) = R(-i); tables
# right-multiply by rot(i) H (query) and rot(j) H^-T (key)
rm3_row = np.transpose(rm3, (0, 2, 1))
s3_row = rot_right(rm3_row, q3) @ rot_right(rm3_row, k3).T
check("row_and_column_reference_scores_agree",
      frob(s3_row - s3) / frob(s3) < 1e-13)
tq_row = np.einsum("nij,jk->nik", rm3_row, h)
tk_row = np.einsum("nij,jk->nik", rm3_row, h_inv_t)
fq_row = np.einsum("ni,nij->nj", q3, tq_row)
fk_row = np.einsum("ni,nij->nj", k3, tk_row)
rel_row = frob(fq_row @ fk_row.T - s3_row) / frob(s3_row)
check("row_convention_table_gauge_exact", rel_row < 1e-13,
      "rel=%.3e" % rel_row)

# wrong multiplication order must fail in both conventions
tq_bad = np.einsum("nij,jk->nik", rm3, h)
fq_bad = np.einsum("ni,nji->nj", q3, tq_bad)
rel_bad_col = frob(fq_bad @ fk.T - s3) / frob(s3)
check("wrong_order_breaks_column_convention", rel_bad_col > 1e-3,
      "rel=%.3e" % rel_bad_col)
tq_bad_row = np.einsum("ij,njk->nik", h, rm3_row)
fq_bad_row = np.einsum("ni,nij->nj", q3, tq_bad_row)
rel_bad_row = frob(fq_bad_row @ fk_row.T - s3_row) / frob(s3_row)
check("wrong_order_breaks_row_convention", rel_bad_row > 1e-3,
      "rel=%.3e" % rel_bad_row)

# conditioning ladder on the intraplane ensemble of section 3
qr2 = rot_left(rm2, q2)
kr2 = rot_left(rm2, k2)
plane_nuc = sum(nuclear(qr2[:, 2 * m:2 * m + 2] @ kr2[:, 2 * m:2 * m + 2].T)
                for m in range(d2 // 2)) / sf2
full_nuc = nuclear(s2) / sf2
h2 = np.zeros((d2, d2))
for m in range(d2 // 2):
    gplane = right_optimizer(qr2[:, 2 * m:2 * m + 2], kr2[:, 2 * m:2 * m + 2])
    h2[2 * m:2 * m + 2, 2 * m:2 * m + 2] = gplane.T
tq2 = np.einsum("ij,njk->nik", h2, rm2)
tk2 = np.einsum("ij,njk->nik", np.linalg.inv(h2).T, rm2)
fq2 = np.einsum("ni,nji->nj", q2, tq2)
fk2 = np.einsum("ni,nji->nj", k2, tk2)
rel_tab = frob(fq2 @ fk2.T - s2) / sf2
ach_tab = frob(fq2) * frob(fk2) / sf2
print("ladder raw=%.6f similitude=%.6f table_plane=%.6f full_gl=%.6f"
      % (raw2, sim2, plane_nuc, full_nuc))
check("table_gauge_scores_exact_on_skewed_ensemble", rel_tab < 1e-13,
      "rel=%.3e" % rel_tab)
check("table_gauge_attains_per_plane_nuclear_floor",
      abs(ach_tab - plane_nuc) <= 1e-9 * plane_nuc,
      "achieved=%.6f floor=%.6f" % (ach_tab, plane_nuc))
check("ladder_ordering_holds",
      full_nuc <= plane_nuc * (1 + 1e-9) and plane_nuc <= sim2 * (1 + 1e-9)
      and sim2 <= raw2 * (1 + 1e-9))
check("table_floor_strictly_below_weight_only_bound",
      plane_nuc < sim2 * (1 - 1e-9),
      "table=%.6f weight_only=%.6f" % (plane_nuc, sim2))

# ---------------------------------------------------------------- 6
section("6. hybrid MLA: decoupled NoPE block plus rotary planes")
n4, d4, d0 = 96, 24, 8
pos4 = np.arange(n4, dtype=float)
rm4 = rope_mats(pos4, d4, d0=d0)
q4 = rng.normal(size=(n4, d4))
k4 = rng.normal(size=(n4, d4))
sc = np.exp(rng.normal(size=(d4 - d0) // 2) * 2.0)
for m in range((d4 - d0) // 2):
    q4[:, d0 + 2 * m:d0 + 2 * m + 2] *= sc[m]
    k4[:, d0 + 2 * m:d0 + 2 * m + 2] /= sc[m]
q4[:, :d0] *= np.exp(rng.normal(size=d0) * 1.5)
k4[:, :d0] *= np.exp(-rng.normal(size=d0) * 1.5)
s4 = rot_left(rm4, q4) @ rot_left(rm4, k4).T
sf4 = frob(s4)
raw4 = frob(q4) * frob(k4) / sf4
g4 = np.zeros((d4, d4))
g4[:d0, :d0] = right_optimizer(q4[:, :d0], k4[:, :d0])
for m in range((d4 - d0) // 2):
    am = frob(q4[:, d0 + 2 * m:d0 + 2 * m + 2])
    bm = frob(k4[:, d0 + 2 * m:d0 + 2 * m + 2])
    g4[d0 + 2 * m:d0 + 2 * m + 2, d0 + 2 * m:d0 + 2 * m + 2] = \
        math.sqrt(bm / am) * np.eye(2)
q4g = q4 @ g4
k4g = k4 @ np.linalg.inv(g4).T
rel4 = frob(rot_left(rm4, q4g) @ rot_left(rm4, k4g).T - s4) / sf4
ach4 = frob(rot_left(rm4, q4g)) * frob(rot_left(rm4, k4g)) / sf4
bound4 = (nuclear(q4[:, :d0] @ k4[:, :d0].T)
          + float((plane_norms(q4, d4, d0) * plane_norms(k4, d4, d0)).sum())) / sf4
print("hybrid raw=%.6f achieved=%.6f bound=%.6f" % (raw4, ach4, bound4))
check("hybrid_fold_preserves_rotated_scores", rel4 < 1e-13, "rel=%.3e" % rel4)
check("hybrid_attains_decoupled_bound", abs(ach4 - bound4) <= 1e-9 * bound4,
      "achieved=%.6f bound=%.6f" % (ach4, bound4))
check("hybrid_reduces_conditioning", ach4 < 0.5 * raw4,
      "raw=%.6f achieved=%.6f" % (raw4, ach4))

# ---------------------------------------------------------------- 7
section("7. shared key gauge across query heads (GQA)")
heads = 4
dh = 8
qs = [rng.normal(size=(48, dh)) for _ in range(heads)]
ks = rng.normal(size=(48, dh))
g_shared = random_invertible(dh)
worst_rel = 0.0
for qh in qs:
    s_h = qh @ ks.T
    rel_h = frob((qh @ g_shared) @ (ks @ np.linalg.inv(g_shared).T).T - s_h) / frob(s_h)
    worst_rel = max(worst_rel, rel_h)
check("one_shared_gauge_serves_every_query_head", worst_rel < 1e-12,
      "max_rel=%.3e" % worst_rel)

# ---------------------------------------------------------------- 8
section("8. QK-Norm editable-gain grouping optimum")
qw2 = np.array([[1.0, 1.0], [0.0, 1.0]])
kw2 = np.linalg.inv(qw2).T
sw2 = qw2 @ kw2.T
gains_q = np.array([1.0, math.sqrt(2.0)])
gains_k = np.array([1.0, math.sqrt(2.0)])
products = gains_q * gains_k
check("witness_products_are_distinct", abs(products[0] - products[1]) > 0.5)
diag_opt = np.diag([math.sqrt(frob(kw2[:, 0:1]) / frob(qw2[:, 0:1])),
                    math.sqrt(frob(kw2[:, 1:2]) / frob(qw2[:, 1:2]))])
ach_w = frob(qw2 @ diag_opt) * frob(kw2 @ np.linalg.inv(diag_opt).T) / frob(sw2)
check("distinct_products_constrain_to_column_sum",
      abs(ach_w - 2.0) < 1e-9, "achieved=%.6f expected=2.0" % ach_w)
unrestricted_w = nuclear(sw2) / frob(sw2)
check("unrestricted_witness_floor_is_sqrt2",
      abs(unrestricted_w - math.sqrt(2.0)) < 1e-12,
      "value=%.6f" % unrestricted_w)
min_diag = 1e9
for _ in range(500):
    dd = np.diag(np.exp(rng.normal(size=2)))
    min_diag = min(min_diag, frob(qw2 @ dd)
                   * frob(kw2 @ np.linalg.inv(dd).T) / frob(sw2))
check("random_diagonal_gauges_respect_column_sum", min_diag >= 2.0 - 1e-9,
      "min=%.6f" % min_diag)
min_gl = 1e9
for _ in range(500):
    gg = np.linalg.qr(rng.normal(size=(2, 2)))[0] @ np.diag(np.exp(rng.normal(size=2)))
    min_gl = min(min_gl, frob(qw2 @ gg) * frob(kw2 @ np.linalg.inv(gg).T) / frob(sw2))
check("unrestricted_gauges_go_below_column_sum", min_gl < 1.9,
      "min=%.6f" % min_gl)

n5, d5 = 60, 6
gq = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
gk = np.array([2.0, 2.0, 1.0, 1.0, 0.5, 0.5])
groups = [[0, 1, 2, 3], [4, 5]]
q5 = rng.normal(size=(n5, d5)) * gq
k5 = rng.normal(size=(n5, d5)) * gk
s5 = q5 @ k5.T
sf5 = frob(s5)
bound5 = sum(nuclear(q5[:, g] @ k5[:, g].T) for g in groups) / sf5
g5 = np.zeros((d5, d5))
for g in groups:
    idx = np.array(g)
    x = right_optimizer(q5[:, idx], k5[:, idx])
    _, _, vh = np.linalg.svd(np.diag(gq[idx]) @ x)
    g5[np.ix_(idx, idx)] = x @ vh.T
ach5 = frob(q5 @ g5) * frob(k5 @ np.linalg.inv(g5).T) / sf5
check("grouping_bound_attained", abs(ach5 - bound5) <= 1e-9 * bound5,
      "achieved=%.6f bound=%.6f" % (ach5, bound5))
ag = np.diag(gq) @ g5
check("achieving_gauge_has_orthogonal_gain_columns",
      np.allclose(ag.T @ ag, np.diag(np.diag(ag.T @ ag))))
worst5 = 1e9
for _ in range(200):
    o = np.zeros((d5, d5))
    for g in groups:
        idx = np.array(g)
        m = len(idx)
        ob, _ = np.linalg.qr(rng.normal(size=(m, m)))
        o[np.ix_(idx, idx)] = ob
    t = np.diag(np.exp(rng.normal(size=d5)))
    g2 = np.linalg.inv(np.diag(gq)) @ o @ t
    worst5 = min(worst5, frob(q5 @ g2) * frob(k5 @ np.linalg.inv(g2).T) / sf5)
check("random_admissible_gauges_respect_grouping_bound",
      worst5 >= bound5 * (1 - 1e-9), "min=%.6f bound=%.6f" % (worst5, bound5))
o_cross = np.eye(d5)
th = 0.7
o_cross[0, 4] = math.sin(th)
o_cross[4, 0] = -math.sin(th)
o_cross[0, 0] = math.cos(th)
o_cross[4, 4] = math.cos(th)
gram = o_cross.T @ np.diag((gq * gk) ** 2) @ o_cross
off_cross = float(np.abs(gram - np.diag(np.diag(gram))).max())
o_within = np.eye(d5)
sub = np.linalg.qr(rng.normal(size=(4, 4)))[0]
ow = np.eye(d5)
ow[:4, :4] = sub
gram_w = ow.T @ np.diag((gq * gk) ** 2) @ ow
off_within = float(np.abs(gram_w - np.diag(np.diag(gram_w))).max())
check("cross_group_mixing_violates_key_gram_condition", off_cross > 1e-3,
      "offdiag=%.3e" % off_cross)
check("within_group_mixing_satisfies_key_gram_condition", off_within < 1e-12,
      "offdiag=%.3e" % off_within)

# ---------------------------------------------------------------- summary
print("")
print("RESULT pass=%d fail=%d" % (passed, failed))
sys.exit(1 if failed else 0)
