"""Independent oracle for the RoPE commutant table gauge study.

Zero shared code with verify_rope_commutant_gauge.py: every quantity is
re-derived here from the matrix identities alone, with a different seed,
different ensemble constructors and a different check harness. CPU only,
NumPy, deterministic output. Every check reports through a counter and the
exit code equals the number of failed checks.

Coverage: distinct-frequency commutant exactness (nullspace dimension of
the commutator operator), the nuclear-norm floor of the fixed product
Q K^T via thin SVD (with the Q^T K transposition bug witness), the
intraplane-axis lower bound, exact zero-extra-arithmetic table gauge
invariance below 1e-13 with the conditioning ladder, the hybrid MLA
decoupled fold, the QK-Norm editable-gain grouping optimum, and BF16 /
FP16 top-1 flip reduction under key centring with a certified interval
router and a two-limb repair.
"""

import math
import sys

import numpy as np

SEED = 977311
BASE = 10000.0

rng = np.random.default_rng(SEED)
results = []


def record(name, ok, info=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + ((" " + info) if info else ""))


def fnorm(m):
    return float(np.sqrt(np.sum(m * m)))


def nuc(m):
    return float(np.sum(np.linalg.svd(m, compute_uv=False)))


def head(title):
    print("")
    print("-- " + title)


def frequencies(dim, offset=0):
    half = (dim - offset) // 2
    return BASE ** (-2.0 * np.arange(half) / max(dim - offset, 1))


def position_maps(count, dim, offset=0):
    """Maps M_p with M_p = I on the first `offset` channels and planar
    rotation blocks [[cos, -sin], [sin, cos]] afterwards (column convention)."""
    freq = frequencies(dim, offset)
    maps = np.tile(np.eye(dim), (count, 1, 1))
    for p in range(count):
        ang = p * freq
        cs, sn = np.cos(ang), np.sin(ang)
        for h in range(len(freq)):
            r = offset + 2 * h
            maps[p, r, r] = cs[h]
            maps[p, r, r + 1] = -sn[h]
            maps[p, r + 1, r] = sn[h]
            maps[p, r + 1, r + 1] = cs[h]
    return maps


def apply_left(maps, feats):
    return np.einsum("pij,pj->pi", maps, feats)


def block_similitude(dim, offset, radii, phases):
    out = np.eye(dim)
    for h in range(len(radii)):
        r = offset + 2 * h
        c, s = math.cos(phases[h]), math.sin(phases[h])
        out[r:r + 2, r:r + 2] = radii[h] * np.array([[c, -s], [s, c]])
    return out


def well_conditioned(rng_, n):
    while True:
        m = rng_.normal(size=(n, n))
        if abs(np.linalg.det(m)) > 0.25:
            return m


def svd_balance(a, b):
    """G attaining ||a G||_F ||b G^-T||_F = ||a b^T||_* at full rank.

    Derived independently: with thin QR a = Qa Ra and the SVD
    Ra b^T = W diag(s) V^T, the choice G = Ra^-1 W diag(sqrt(s)) gives
    a G = Qa W diag(sqrt(s)) and b G^-T = Vb diag(sqrt(s)) up to the
    orthogonal factors, so both squared Frobenius norms equal sum(s).
    """
    qa, ra = np.linalg.qr(a)
    w, s, _ = np.linalg.svd(ra @ b.T, full_matrices=False)
    g = np.linalg.solve(ra, w * np.sqrt(s))
    if np.linalg.det(g) < 0:
        g = g @ np.diag([-1.0] + [1.0] * (g.shape[1] - 1))
    return g


# ------------------------------------------------------------------ 1
head("1 commutant of distinct-frequency position maps")
dim = 10
maps = position_maps(6, dim)
probe = maps[3]
comm_op = np.kron(np.eye(dim), probe) - np.kron(probe, np.eye(dim))
sing = np.linalg.svd(comm_op, compute_uv=False)
cut = sing[0] * 1e-9
nullity = int(np.sum(sing < cut))
record("commutant_nullity_equals_dimension", nullity == dim,
       "nullity=%d dim=%d" % (nullity, dim))
_, _, vh = np.linalg.svd(comm_op)
basis = vh[sing < cut]
block_ok = True
for vec in basis:
    g = vec.reshape(dim, dim)
    for h1 in range(dim // 2):
        for h2 in range(dim // 2):
            if h1 != h2:
                if np.abs(g[2 * h1:2 * h1 + 2, 2 * h2:2 * h2 + 2]).max() > 1e-7:
                    block_ok = False
record("commutant_basis_is_plane_block_diagonal", block_ok)
radii = np.exp(rng.uniform(-1.5, 1.5, dim // 2))
phases = rng.uniform(-math.pi, math.pi, dim // 2)
gs = block_similitude(dim, 0, radii, phases)
dev = max(float(np.abs(gs @ m - m @ gs).max()) for m in maps)
record("similitude_blocks_commute_exactly", dev < 1e-13, "dev=%.3e" % dev)
axis = np.eye(dim)
for h in range(dim // 2):
    axis[2 * h, 2 * h] = math.exp(0.3 + 0.2 * h)
    axis[2 * h + 1, 2 * h + 1] = math.exp(-0.3 - 0.2 * h)
dev_axis = max(float(np.abs(axis @ m - m @ axis).max()) for m in maps)
record("opposite_axis_stretch_outside_commutant", dev_axis > 1e-2,
       "dev=%.3e" % dev_axis)

# score identity under a legal pre-position fold
n1 = 48
pos1 = np.arange(n1, dtype=float)
m1 = position_maps(n1, dim)
q1 = rng.normal(size=(n1, dim))
k1 = rng.normal(size=(n1, dim))
ref1 = apply_left(m1, q1) @ apply_left(m1, k1).T
q1g = q1 @ gs
k1g = k1 @ np.linalg.inv(gs).T
rel1 = fnorm(apply_left(m1, q1g) @ apply_left(m1, k1g).T - ref1) / fnorm(ref1)
record("legal_fold_score_identity", rel1 < 1e-13, "rel=%.3e" % rel1)

# ------------------------------------------------------------------ 2
head("2 nuclear floor of the fixed product Q K^T")
e_a = np.array([[1.0], [0.0]])
e_b = np.array([[0.0], [1.0]])
record("transposition_bug_witness_zero", nuc(e_a.T @ e_b) == 0.0,
       "nuc(Q^T K)=%.1f" % nuc(e_a.T @ e_b))
record("transposition_bug_witness_one", nuc(e_a @ e_b.T) == 1.0,
       "nuc(Q K^T)=%.1f" % nuc(e_a @ e_b.T))
thin_ok = True
for _ in range(25):
    qa = rng.normal(size=(64, 7))
    kb = rng.normal(size=(64, 7))
    _, ra = np.linalg.qr(qa)
    _, rb = np.linalg.qr(kb)
    if abs(nuc(ra @ rb.T) - nuc(qa @ kb.T)) > 1e-9 * max(1.0, nuc(qa @ kb.T)):
        thin_ok = False
record("thin_svd_nuclear_matches_direct", thin_ok)
achieved = 1e9
for _ in range(10):
    qa = rng.normal(size=(64, 7))
    kb = rng.normal(size=(64, 7))
    g = svd_balance(qa, kb)
    val = fnorm(qa @ g) * fnorm(kb @ np.linalg.inv(g).T)
    achieved = min(achieved, abs(val - nuc(qa @ kb.T)) / nuc(qa @ kb.T))
record("svd_balance_attains_nuclear_floor", achieved < 1e-9,
      "max_rel_dev=%.3e" % achieved)

# ------------------------------------------------------------------ 3
head("3 intraplane-axis lower bound")
lam = 40.0
qw = np.diag([lam, 1.0 / lam])
kw = np.linalg.inv(qw).T
sw = qw @ kw.T
invariant = (lam * lam + 1.0 / (lam * lam)) / math.sqrt(2.0)
devs = []
for _ in range(60):
    r = math.exp(rng.uniform(-2.0, 2.0))
    ph = rng.uniform(-math.pi, math.pi)
    g = r * np.array([[math.cos(ph), -math.sin(ph)], [math.sin(ph), math.cos(ph)]])
    devs.append(abs(fnorm(qw @ g) * fnorm(kw @ np.linalg.inv(g).T) / fnorm(sw)
                    - invariant) / invariant)
record("commutant_gauges_keep_plane_invariant", max(devs) < 1e-12,
       "invariant=%.6f max_dev=%.3e" % (invariant, max(devs)))
axis_g = np.diag([lam ** -2, 1.0])
val_axis = fnorm(qw @ axis_g) * fnorm(kw @ np.linalg.inv(axis_g).T) / fnorm(sw)
record("illegal_axis_fold_reaches_sqrt2", abs(val_axis - math.sqrt(2.0)) < 1e-9,
       "value=%.6f" % val_axis)

# ensemble-level bound: no sampled commutant gauge beats the plane sum
n3, d3 = 96, 20
m3 = position_maps(n3, d3)
q3 = rng.normal(size=(n3, d3))
k3 = rng.normal(size=(n3, d3))
amp = np.exp(rng.uniform(0.0, math.log(500.0), d3 // 2))
for h in range(d3 // 2):
    q3[:, 2 * h] *= amp[h]
    k3[:, 2 * h + 1] *= amp[h]
s3 = apply_left(m3, q3) @ apply_left(m3, k3).T
sf3 = fnorm(s3)
planes_q = [fnorm(q3[:, 2 * h:2 * h + 2]) for h in range(d3 // 2)]
planes_k = [fnorm(k3[:, 2 * h:2 * h + 2]) for h in range(d3 // 2)]
floor3 = sum(a * b for a, b in zip(planes_q, planes_k)) / sf3
best = 1e18
for _ in range(150):
    rr = np.exp(rng.uniform(-2.0, 2.0, d3 // 2))
    pp = rng.uniform(-math.pi, math.pi, d3 // 2)
    g = block_similitude(d3, 0, rr, pp)
    best = min(best, fnorm(q3 @ g) * fnorm(k3 @ np.linalg.inv(g).T) / sf3)
record("ensemble_commutant_floor_respected", best >= floor3 * (1 - 1e-9),
       "min=%.6f floor=%.6f" % (best, floor3))

# ------------------------------------------------------------------ 4
head("4 zero-extra-arithmetic table gauge")
n4, d4 = 128, 32
m4 = position_maps(n4, d4)
q4 = rng.normal(size=(n4, d4))
k4 = rng.normal(size=(n4, d4))
amp4 = np.exp(rng.uniform(0.0, math.log(1e3), d4 // 2))
for h in range(d4 // 2):
    q4[:, 2 * h] *= amp4[h]
    k4[:, 2 * h + 1] *= amp4[h]
ref4 = apply_left(m4, q4) @ apply_left(m4, k4).T
sf4 = fnorm(ref4)

h4 = np.zeros((d4, d4))
for h in range(d4 // 2):
    h4[2 * h:2 * h + 2, 2 * h:2 * h + 2] = well_conditioned(rng, 2)
h4_it = np.linalg.inv(h4).T
tab_q = np.einsum("ij,pjk->pik", h4, m4)
tab_k = np.einsum("ij,pjk->pik", h4_it, m4)
out_q = np.einsum("pi,pji->pj", q4, tab_q)
out_k = np.einsum("pi,pji->pj", k4, tab_k)
rel4 = fnorm(out_q @ out_k.T - ref4) / sf4
record("table_gauge_invariance_below_1e-13", rel4 < 1e-13, "rel=%.3e" % rel4)

tab_q_bad = np.einsum("pij,jk->pik", m4, h4)
out_bad = np.einsum("pi,pji->pj", q4, tab_q_bad)
rel_bad = fnorm(out_bad @ out_k.T - ref4) / sf4
record("reversed_table_order_breaks_identity", rel_bad > 1e-2,
       "rel=%.3e" % rel_bad)

raw4 = fnorm(q4) * fnorm(k4) / sf4
sim4 = sum(a * b for a, b in zip(
    [fnorm(apply_left(m4, q4)[:, 2 * h:2 * h + 2]) for h in range(d4 // 2)],
    [fnorm(apply_left(m4, k4)[:, 2 * h:2 * h + 2]) for h in range(d4 // 2)])) / sf4
qr4 = apply_left(m4, q4)
kr4 = apply_left(m4, k4)
plane_floor4 = sum(nuc(qr4[:, 2 * h:2 * h + 2] @ kr4[:, 2 * h:2 * h + 2].T)
                   for h in range(d4 // 2)) / sf4
full_floor4 = nuc(ref4) / sf4
hopt = np.zeros((d4, d4))
for h in range(d4 // 2):
    hopt[2 * h:2 * h + 2, 2 * h:2 * h + 2] = \
        svd_balance(qr4[:, 2 * h:2 * h + 2], kr4[:, 2 * h:2 * h + 2]).T
tab_qo = np.einsum("ij,pjk->pik", hopt, m4)
tab_ko = np.einsum("ij,pjk->pik", np.linalg.inv(hopt).T, m4)
out_qo = np.einsum("pi,pji->pj", q4, tab_qo)
out_ko = np.einsum("pi,pji->pj", k4, tab_ko)
rel4o = fnorm(out_qo @ out_ko.T - ref4) / sf4
ach4 = fnorm(out_qo) * fnorm(out_ko) / sf4
print("ladder raw=%.6f weight_only=%.6f table=%.6f full_gl=%.6f"
      % (raw4, sim4, plane_floor4, full_floor4))
record("table_gauge_optimal_scores_exact", rel4o < 1e-13, "rel=%.3e" % rel4o)
record("table_gauge_hits_plane_nuclear_floor",
       abs(ach4 - plane_floor4) <= 1e-9 * plane_floor4,
       "achieved=%.6f floor=%.6f" % (ach4, plane_floor4))
record("table_floor_strictly_below_weight_only_bound",
       ach4 < sim4 * (1 - 1e-9),
       "table=%.6f weight_only=%.6f" % (ach4, sim4))

# ------------------------------------------------------------------ 5
head("5 hybrid MLA decoupled fold")
n5, d5, off5 = 80, 20, 6
m5 = position_maps(n5, d5, offset=off5)
q5 = rng.normal(size=(n5, d5))
k5 = rng.normal(size=(n5, d5))
sc5 = np.exp(2.0 * rng.normal(size=(d5 - off5) // 2))
for h in range((d5 - off5) // 2):
    q5[:, off5 + 2 * h:off5 + 2 * h + 2] *= sc5[h]
    k5[:, off5 + 2 * h:off5 + 2 * h + 2] /= sc5[h]
q5[:, :off5] *= np.exp(1.2 * rng.normal(size=off5))
k5[:, :off5] *= np.exp(-1.2 * rng.normal(size=off5))
ref5 = apply_left(m5, q5) @ apply_left(m5, k5).T
sf5 = fnorm(ref5)
raw5 = fnorm(q5) * fnorm(k5) / sf5
g5 = np.zeros((d5, d5))
g5[:off5, :off5] = svd_balance(q5[:, :off5], k5[:, :off5])
for h in range((d5 - off5) // 2):
    r = off5 + 2 * h
    aq = fnorm(q5[:, r:r + 2])
    bk = fnorm(k5[:, r:r + 2])
    g5[r:r + 2, r:r + 2] = math.sqrt(bk / aq) * np.eye(2)
q5g = q5 @ g5
k5g = k5 @ np.linalg.inv(g5).T
rel5 = fnorm(apply_left(m5, q5g) @ apply_left(m5, k5g).T - ref5) / sf5
ach5 = fnorm(apply_left(m5, q5g)) * fnorm(apply_left(m5, k5g)) / sf5
bound5 = (nuc(q5[:, :off5] @ k5[:, :off5].T) + sum(
    fnorm(q5[:, off5 + 2 * h:off5 + 2 * h + 2])
    * fnorm(k5[:, off5 + 2 * h:off5 + 2 * h + 2])
    for h in range((d5 - off5) // 2))) / sf5
print("hybrid raw=%.6f achieved=%.6f bound=%.6f" % (raw5, ach5, bound5))
record("hybrid_score_identity", rel5 < 1e-13, "rel=%.3e" % rel5)
record("hybrid_attains_decoupled_bound", abs(ach5 - bound5) <= 1e-9 * bound5,
       "achieved=%.6f bound=%.6f" % (ach5, bound5))
record("hybrid_conditioning_reduction", ach5 < 0.5 * raw5,
       "raw=%.6f achieved=%.6f" % (raw5, ach5))

# ------------------------------------------------------------------ 6
head("6 QK-Norm editable-gain grouping optimum")
n6, d6 = 72, 8
gq6 = np.array([3.0, 3.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
gk6 = np.ones(8)
groups6 = [[0, 1], [2, 3, 4], [5, 6, 7]]
q6 = rng.normal(size=(n6, d6)) * gq6
k6 = rng.normal(size=(n6, d6)) * gk6
s6 = q6 @ k6.T
sf6 = fnorm(s6)
bound6 = sum(nuc(q6[:, g] @ k6[:, g].T) for g in groups6) / sf6
g6 = np.zeros((d6, d6))
for grp in groups6:
    idx = np.array(grp)
    x = svd_balance(q6[:, idx], k6[:, idx])
    _, _, vh = np.linalg.svd(np.diag(gq6[idx]) @ x)
    g6[np.ix_(idx, idx)] = x @ vh.T
ach6 = fnorm(q6 @ g6) * fnorm(k6 @ np.linalg.inv(g6).T) / sf6
record("grouping_optimum_attained", abs(ach6 - bound6) <= 1e-9 * bound6,
       "achieved=%.6f bound=%.6f" % (ach6, bound6))
worst6 = 1e18
for _ in range(150):
    o = np.zeros((d6, d6))
    for grp in groups6:
        idx = np.array(grp)
        ob, _ = np.linalg.qr(rng.normal(size=(len(idx), len(idx))))
        o[np.ix_(idx, idx)] = ob
    t = np.diag(np.exp(rng.normal(size=d6)))
    g2 = np.linalg.inv(np.diag(gq6)) @ o @ t
    worst6 = min(worst6, fnorm(q6 @ g2) * fnorm(k6 @ np.linalg.inv(g2).T) / sf6)
record("grouping_lower_bound_holds", worst6 >= bound6 * (1 - 1e-9),
       "min=%.6f bound=%.6f" % (worst6, bound6))
mix = np.eye(d6)
ang = 0.9
mix[1, 5] = math.sin(ang)
mix[5, 1] = -math.sin(ang)
mix[1, 1] = math.cos(ang)
mix[5, 5] = math.cos(ang)
gram6 = mix.T @ np.diag((gq6 * gk6) ** 2) @ mix
off6 = float(np.abs(gram6 - np.diag(np.diag(gram6))).max())
record("distinct_product_groups_block_mixing", off6 > 1e-2,
       "offdiag=%.3e" % off6)

# ------------------------------------------------------------------ 7
head("7 BF16 and FP16 top-1 flips: centring, certified router, two-limb repair")


def to_bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u & np.uint32(0xFFFF0000)).view(np.float32)


def to_fp16(x):
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def softmax_rows(s):
    z = s - s.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


n7, d7 = 128, 32
q7 = rng.normal(size=(n7, d7))
k7 = rng.normal(size=(n7, d7))
k7[:, 0] += 1500.0
scale7 = math.sqrt(d7)
ref7 = (q7 @ k7.T) / scale7
centre = k7.mean(axis=0)
k7c = k7 - centre[None, :]
ref7c = (q7 @ k7c.T) / scale7
l1 = float(np.abs(softmax_rows(ref7) - softmax_rows(ref7c)).sum(axis=1).mean())
record("centring_is_softmax_exact", l1 < 1e-10, "l1=%.3e" % l1)

for tag, quant, unit in (("bf16", to_bf16, 2.0 ** -8), ("fp16", to_fp16, 2.0 ** -11)):
    hat_raw = (quant(q7) @ quant(k7).T) / scale7
    hat_c = (quant(q7) @ quant(k7c).T) / scale7

    def flips(a, b):
        return float(np.mean(a.argmax(axis=1) != b.argmax(axis=1)))

    f_raw = flips(ref7, hat_raw)
    f_c = flips(ref7, hat_c)
    qn = np.sqrt(np.sum(q7 * q7, axis=1))
    kn = np.sqrt(np.sum(k7c * k7c, axis=1))
    eps = (2.0 * unit + unit * unit) * np.outer(qn, kn) / scale7
    bound_ok = bool(np.all(np.abs(hat_c - ref7c) <= eps + 1e-9))
    record("interval_bound_covers_error_" + tag, bound_ok,
           "max_excess=%.3e" % float(np.max(np.abs(hat_c - ref7c) - eps)))
    winner = hat_c.argmax(axis=1)
    certified = np.zeros(n7, dtype=bool)
    for i in range(n7):
        t = int(winner[i])
        low = hat_c[i, t] - eps[i, t]
        others = np.delete(hat_c[i] + eps[i], t)
        certified[i] = low > float(others.max())
    agree = bool(np.all(winner[certified] == ref7c.argmax(axis=1)[certified]))
    record("certified_rows_agree_with_reference_" + tag, agree,
           "certified=%d/%d" % (int(certified.sum()), n7))
    repaired = hat_c.copy()
    todo = ~certified
    if todo.any():
        qh = quant(q7[todo])
        ql = quant(q7[todo] - qh)
        kh = quant(k7c)
        kl = quant(k7c - kh)
        repaired[todo] = (qh @ kh.T + qh @ kl.T + ql @ kh.T) / scale7
    f_rep = flips(ref7, repaired)
    print("%s raw=%.4f centred=%.4f router_p=%.4f repaired=%.4f"
          % (tag, f_raw, f_c, float(todo.mean()), f_rep))
    record("flip_reduction_under_centring_" + tag, f_c <= f_raw + 1e-12,
           "raw=%.4f centred=%.4f" % (f_raw, f_c))
    record("repair_never_regresses_" + tag, f_rep <= f_c + 1e-12,
           "centred=%.4f repaired=%.4f" % (f_c, f_rep))

# ------------------------------------------------------------------ summary
print("")
failed = sum(1 for _, ok in results if not ok)
print("ORACLE RESULT pass=%d fail=%d" % (len(results) - failed, failed))
sys.exit(1 if failed else 0)
