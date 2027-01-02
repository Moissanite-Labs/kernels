#!/usr/bin/env python3
"""
Standalone Pure-Stdlib CPU Exact-Q & Algebraic Verifier for Hardware Capstone:
  ARBITER1 Cayley-BAOAB + 773-Param G_2/Spin(6) Router + Active-EIG / Woodbury
  + H^2 Poincare Float-Collapse vs 29-Bit Epoch 256M Cuckoo-4
  + w=8 vs w=6 qLDPC Threshold Crossover (5 Pairwise Non-Isomorphic CSS Codes).

Pure Python stdlib ONLY (zero torch, zero numpy, zero triton, zero bare asserts).
Byte-identical deterministic output across:
  python3 -I -B, python3 -I -O -B, and python3 -I -B -W error.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import pathlib
import sys
from fractions import Fraction as F

FANO_TRIPLES = ((0, 1, 2), (0, 3, 4), (0, 6, 5), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 5, 4))


def _fdiv(a: F, b: F) -> F:
    return F(a.numerator * b.denominator, a.denominator * b.numerator)


def _rank_q(mat: list[list[F]]) -> int:
    M = [list(r) for r in mat]
    nr = len(M); nc = len(M[0]) if nr else 0; r = 0
    for c in range(nc):
        piv = next((i for i in range(r, nr) if M[i][c] != 0), None)
        if piv is None: continue
        M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        for i in range(r + 1, nr):
            if M[i][c] != 0:
                fac = _fdiv(M[i][c], pv)
                for j in range(c, nc): M[i][j] -= fac * M[r][j]
        r += 1
    return r


def _det_q(mat: list[list[F]]) -> F:
    n = len(mat); M = [list(r) for r in mat]; sgn = F(1)
    for c in range(n):
        piv = next((i for i in range(c, n) if M[i][c] != 0), None)
        if piv is None: return F(0)
        if piv != c: M[c], M[piv] = M[piv], M[c]; sgn = -sgn
        pv = M[c][c]
        for i in range(c + 1, n):
            if M[i][c] != 0:
                fac = _fdiv(M[i][c], pv)
                for j in range(c, n): M[i][j] -= fac * M[c][j]
    prod = sgn
    for i in range(n): prod *= M[i][i]
    return prod


def _inv_q(mat: list[list[F]]) -> list[list[F]]:
    n = len(mat)
    aug = [list(mat[i]) + [F(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next(i for i in range(c, n) if aug[i][c] != 0)
        aug[c], aug[piv] = aug[piv], aug[c]
        pv = aug[c][c]
        for j in range(2 * n): aug[c][j] = _fdiv(aug[c][j], pv)
        for i in range(n):
            if i != c and aug[i][c] != 0:
                fac = aug[i][c]
                for j in range(2 * n): aug[i][j] -= fac * aug[c][j]
    return [row[n:] for row in aug]


# =============================================================================
# 1. EXACT FROM-SCRATCH CONSTRUCTION OF ALL 5 w=8 & w=6 CSS CODES
# =============================================================================

def _qmul(a, b, q: int, p: int):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return (
        a0 * b0 - q * a1 * b1 - p * a2 * b2 - q * p * a3 * b3,
        a0 * b1 + a1 * b0 + p * a2 * b3 - p * a3 * b2,
        a0 * b2 - q * a1 * b3 + a2 * b0 + q * a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    )


def build_eichler_o13_3_cpu() -> dict:
    z, h2, q4 = F(0), F(1, 2), F(1, 4)
    b13 = [(F(1), z, z, z), (z, F(1), z, z), (h2, z, h2, h2), (z, q4, h2, q4)]
    b0_inv = _inv_q([[b13[c][r] for c in range(4)] for r in range(4)])
    to_int = lambda v: tuple(int(sum((b0_inv[i][j] * v[j] for j in range(4)), F(0)).numerator) for i in range(4))
    mul_tab = [[to_int(_qmul(b13[r], b13[s], 2, 13)) for s in range(4)] for r in range(4)]

    def omul_q(u, v, q=3):
        res = [0, 0, 0, 0]
        for r in range(4):
            ur = u[r]
            if ur == 0: continue
            for s in range(4):
                vs = v[s]
                if vs == 0: continue
                t = mul_tab[r][s]; p_uv = ur * vs
                res[0] += p_uv * t[0]; res[1] += p_uv * t[1]; res[2] += p_uv * t[2]; res[3] += p_uv * t[3]
        return (res[0] % q, res[1] % q, res[2] % q, res[3] % q)

    vecs: dict[int, list[tuple[int, int, int, int]]] = {1: [], 2: [], 3: [], 13: []}
    for c2 in range(-6, 7):
        for c3 in range(-6, 7):
            x2 = c2 * b13[2][2] + c3 * b13[3][2]; x3 = c2 * b13[2][3] + c3 * b13[3][3]
            rem = F(13) - F(13) * x2 * x2 - F(26) * x3 * x3
            if rem < 0: continue
            for c1 in range(-6, 7):
                x1 = c1 + c2 * b13[2][1] + c3 * b13[3][1]
                if rem - F(2) * x1 * x1 < 0: continue
                for c0 in range(-6, 7):
                    x0 = c0 + c2 * b13[2][0] + c3 * b13[3][0]
                    nm = x0 * x0 + F(2) * x1 * x1 + F(13) * x2 * x2 + F(26) * x3 * x3
                    if nm.denominator == 1 and nm.numerator in vecs:
                        vecs[nm.numerator].append((c0, c1, c2, c3))

    def dedup(lst):
        out, seen = [], set()
        for v in lst:
            if tuple(-c for c in v) not in seen: seen.add(v); out.append(v)
        return out

    q = 3; idem = None
    for c0 in range(q):
        for c1 in range(q):
            for c2 in range(q):
                for c3 in range(q):
                    u = (c0, c1, c2, c3)
                    if u not in ((0, 0, 0, 0), (1, 0, 0, 0)) and omul_q(u, u, q) == u:
                        idem = u; break
                if idem is not None: break
            if idem is not None: break
        if idem is not None: break

    gens = [omul_q(tuple(1 if i == k else 0 for i in range(4)), idem, q) for k in range(4)]
    v1 = next(g for g in gens if any(g))
    v2 = next(g for g in gens if any(g) and not any(all((s * v1[i] - g[i]) % q == 0 for i in range(4)) for s in range(q)))
    vec_to_2 = {tuple((a * v1[i] + b * v2[i]) % q for i in range(4)): (a, b) for a in range(q) for b in range(q)}
    phi = lambda u: (
        (vec_to_2[omul_q((u[0] % q, u[1] % q, u[2] % q, u[3] % q), v1, q)][0], vec_to_2[omul_q((u[0] % q, u[1] % q, u[2] % q, u[3] % q), v2, q)][0]),
        (vec_to_2[omul_q((u[0] % q, u[1] % q, u[2] % q, u[3] % q), v1, q)][1], vec_to_2[omul_q((u[0] % q, u[1] % q, u[2] % q, u[3] % q), v2, q)][1]),
    )
    p1 = [(a, 1) for a in range(q)] + [(1, 0)]
    p1_idx = {((s * x) % q, (s * y) % q): idx for idx, (x, y) in enumerate(p1) for s in range(1, q)}
    act = lambda m2, idx: p1_idx[((m2[0][0] * p1[idx][0] + m2[0][1] * p1[idx][1]) % q, (m2[1][0] * p1[idx][0] + m2[1][1] * p1[idx][1]) % q)]
    b2 = [[0] * 4 for _ in range(4)]
    for v in dedup(vecs[2]):
        m2 = phi(v)
        for j in range(4): b2[act(m2, j)][j] += 1
    m13 = phi(dedup(vecs[13])[0])
    w13 = [[0] * 4 for _ in range(4)]
    for j in range(4): w13[act(m13, j)][j] = 1
    return {"h": 4, "B2": b2, "W13_perm": tuple(w13[i].index(1) for i in range(4)), "Tr_W13": sum(w13[i][i] for i in range(4))}


def _grp_cyclic(m: int) -> list[list[int]]:
    return [[(a + b) % m for b in range(m)] for a in range(m)]


def _grp_direct(t1: list[list[int]], t2: list[list[int]]) -> list[list[int]]:
    m1, m2 = len(t1), len(t2); m = m1 * m2; t = [[0] * m for _ in range(m)]
    for a1 in range(m1):
        for a2 in range(m2):
            i = a1 * m2 + a2
            for b1 in range(m1):
                for b2 in range(m2):
                    t[i][b1 * m2 + b2] = t1[a1][b1] * m2 + t2[a2][b2]
    return t


def _build_lr_2bga(tbl: list[list[int]], gs: tuple[int, ...], hs: tuple[int, ...]) -> tuple[list[list[int]], list[list[int]]]:
    m = len(tbl); A1 = [[0] * m for _ in range(m)]; A2 = [[0] * m for _ in range(m)]
    for x in range(m):
        for g in gs: A1[x][tbl[g][x]] ^= 1
        for h in hs: A2[x][tbl[x][h]] ^= 1
    return A1, A2


def _build_lr_block(h: int, grp_tab: list[list[int]], terms, side: str = "L") -> list[list[int]]:
    m = len(grp_tab); mt = h * m; M = [[0] * mt for _ in range(mt)]
    for edges, g in terms:
        for i, j in edges:
            if side == "L":
                for x in range(m): M[i * m + grp_tab[g][x]][j * m + x] ^= 1
            else:
                for x in range(m): M[i * m + grp_tab[x][g]][j * m + x] ^= 1
    return M


def _build_block_abelian(h: int, m1: int, m2: int, terms) -> list[list[int]]:
    m = m1 * m2; mt = h * m; M = [[0] * mt for _ in range(mt)]
    for edges, (dx, dy) in terms:
        for i, j in edges:
            for x in range(m1):
                for y in range(m2):
                    M[i * m + x * m2 + y][j * m + ((x + dx) % m1) * m2 + ((y + dy) % m2)] ^= 1
    return M


def _build_abelian(dims: tuple[int, ...], terms) -> list[list[int]]:
    N = 1
    for d in dims: N *= d
    def dec(idx: int):
        c, x = [], idx
        for d in reversed(dims): c.append(x % d); x //= d
        return tuple(reversed(c))
    def enc(coords):
        x = 0
        for c, d in zip(coords, dims): x = x * d + (c % d)
        return x
    M = [[0] * N for _ in range(N)]
    for r in range(N):
        rc = dec(r)
        for t in terms: M[r][enc(tuple((rc[i] + t[i]) % dims[i] for i in range(len(dims))))] ^= 1
    return M


def _trans(A: list[list[int]]) -> list[list[int]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _hstack(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    return [A[i] + B[i] for i in range(len(A))]


def _f2_rank(H: list[list[int]]) -> int:
    pivs: dict[int, int] = {}
    for r in H:
        cur = sum((v & 1) << j for j, v in enumerate(r))
        while cur:
            b = cur.bit_length() - 1
            if b in pivs: cur ^= pivs[b]
            else: pivs[b] = cur; break
    return len(pivs)


def _css_orth(HX: list[list[int]], HZ: list[list[int]]) -> bool:
    mx = [sum((v & 1) << j for j, v in enumerate(r)) for r in HX]
    mz = [sum((v & 1) << j for j, v in enumerate(r)) for r in HZ]
    return all(((a & b).bit_count() & 1) == 0 for a in mx for b in mz)


def _tanner_invariants(H: list[list[int]]) -> tuple[int, dict[str, int], int, int]:
    m, n = len(H), len(H[0])
    c2q = [[j for j in range(n) if H[i][j] & 1] for i in range(m)]
    q2c: list[list[int]] = [[] for _ in range(n)]
    for ci, qs in enumerate(c2q):
        for q in qs: q2c[q].append(ci)
    adj: list[list[int]] = [[m + q for q in c2q[ci]] for ci in range(m)] + [q2c[q] for q in range(n)]
    best = 10**9
    for start in range(m):
        dist = [-1] * (m + n); par = [-1] * (m + n); dist[start] = 0; q = [start]; qi = 0
        while qi < len(q):
            u = q[qi]; qi += 1; du = dist[u]
            if 2 * du + 1 >= best: break
            for v in adj[u]:
                if dist[v] == -1: dist[v] = du + 1; par[v] = u; q.append(v)
                elif par[u] != v: best = min(best, du + dist[v] + 1)
        if best == 4: break
    row_sets = [set(qs) for qs in c2q]; hist: dict[str, int] = {}
    for c0 in range(m):
        seen = set(); r0 = row_sets[c0]
        for q0 in c2q[c0]:
            for c1 in q2c[q0]:
                if c1 == c0: continue
                for q1 in c2q[c1]:
                    if q1 == q0: continue
                    for c2 in q2c[q1]:
                        if c2 == c0 or c2 == c1: continue
                        for q2 in c2q[c2]:
                            if q2 != q0 and q2 != q1 and q2 in r0:
                                seen.add(frozenset((("c", c0), ("c", c1), ("c", c2), ("q", q0), ("q", q1), ("q", q2))))
        ks = str(len(seen)); hist[ks] = hist.get(ks, 0) + 1
    masks = [sum((v & 1) << j for j, v in enumerate(r)) for r in H]
    G = [[(masks[i] & masks[j]).bit_count() for j in range(m)] for i in range(m)]
    G2 = [[sum(G[i][k] * G[k][j] for k in range(m)) for j in range(m)] for i in range(m)]
    tr3 = sum(G2[i][k] * G[k][i] for i in range(m) for k in range(m))
    tr4 = sum(G2[i][k] * G2[k][i] for i in range(m) for k in range(m))
    return best, dict(sorted(hist.items(), key=lambda kv: int(kv[0]))), tr3, tr4


def exact_rank_agreement_q(r_hat: list[float], r_star: list[float]) -> F:
    D = len(r_star)
    rh = [F(str(v)).limit_denominator(10**5) for v in r_hat]
    rs = [F(str(v)).limit_denominator(10**5) for v in r_star]
    num, den = F(0), F(0)
    for n in range(2, D + 1):
        tot, valid = F(0), 0
        for sub in itertools.combinations(range(D), n):
            vs = [rs[i] for i in sub]
            ms, mx = sum(vs, F(0)) / n, max(vs)
            if mx == ms: continue
            mh = max(rh[i] for i in sub)
            sel = [rs[i] for i in sub if rh[i] == mh]
            tot += ((sum(sel, F(0)) / len(sel)) - ms) / (mx - ms); valid += 1
        if valid > 0:
            num += (tot / valid) / n; den += F(1, n)
    return _fdiv(num, den) if den > 0 else F(0)


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    gpu_py = here / "triton_arbiter1_baoab_256m_w8_qldpc.py"
    cpu_py = here / "verify_arbiter1_baoab_256m_w8_cpu.py"
    rep_md = here / "README.md"
    res_js = here / "arbiter1_baoab_256m_w8_results.json"

    checks: dict[str, dict] = {}

    # C01: Pure-stdlib hygiene scan
    scan_paths = [p for p in (gpu_py, cpu_py, rep_md) if p.exists()]
    hyg = {}
    c01_ok = True
    for p in scan_paths:
        txt = p.read_text(encoding="utf-8")
        na = sum(1 for n in ast.walk(ast.parse(txt)) if isinstance(n, ast.Assert)) if p.suffix == ".py" else 0
        nl = txt.count("/" + "home" + "/")
        nem = txt.count("\u2014") + txt.count("\u2013")
        hyg[p.name] = {"bare_asserts": na, "home_leaks": nl, "em_en_dashes": nem}
        if na or nl or nem: c01_ok = False
    checks["C01_hygiene_zero_assert_leak_dash"] = {"passed": c01_ok, "files": hyg}

    # C02: Independent exact algebraic verification of all 5 w=8 & w=6 CSS codes (5/5 pairwise non-iso!)
    o13 = build_eichler_o13_3_cpu()
    t_z12z6 = _grp_direct(_grp_cyclic(12), _grp_cyclic(6))
    c15 = _grp_cyclic(15)
    a1_14, a2_14 = _build_lr_2bga(t_z12z6, (0, 8, 60, 55), (0, 13, 66, 41))
    a1_16, a2_16 = _build_lr_2bga(t_z12z6, (0, 7, 21, 13), (0, 44, 54, 41))
    prism_orbs = [
        [(0, 1), (1, 2), (2, 0)], [(1, 0), (2, 1), (0, 2)],
        [(3, 4), (4, 5), (5, 3)], [(4, 3), (5, 4), (3, 5)],
        [(0, 3), (1, 4), (2, 5)], [(3, 0), (4, 1), (5, 2)],
    ]
    c3_p = (1, 2, 0, 4, 5, 3)
    a1_180 = _build_lr_block(6, c15, [(prism_orbs[i], g) for i, g in enumerate((1, 9, 0, 7, 0, 4))], "L")
    a2_180 = _build_lr_block(6, c15, [([(i, i) for i in range(6)], 0), ([(i, i) for i in range(6)], 1), ([(i, c3_p[i]) for i in range(6)], 2)], "R")
    a1_gr = _build_abelian((12, 6), [(3, 0), (0, 1), (0, 2)])
    a2_gr = _build_abelian((12, 6), [(0, 3), (1, 0), (2, 0)])
    b2, w13p = o13["B2"], o13["W13_perm"]
    seen, orbs = set(), []
    for i in range(4):
        for j in range(4):
            if b2[i][j] == 0 or (i, j) in seen: continue
            orb = sorted({(i, j), (w13p[i], w13p[j])})
            for pr in orb: seen.add(pr)
            orbs.append((orb, b2[i][j]))
    o13_sh = (((1, 0),), ((0, 2), (0, 4)), ((0, 2),), ((2, 0),), ((0, 1),))
    a1_120 = _build_block_abelian(4, 3, 5, [(orb, sh) for (orb, _), shs in zip(orbs, o13_sh) for sh in shs])
    a2_120 = _build_block_abelian(4, 3, 5, [([(i, i) for i in range(4)], (0, 0)), ([(i, i) for i in range(4)], (2, 1)), ([(i, w13p[i]) for i in range(4)], (2, 4))])

    code_defs = {
        "Abelian_w8_Z12xZ6_144_14_14":     (a1_14,  a2_14,  144, 14, 8),
        "Abelian_w8_Z12xZ6_144_16_12":     (a1_16,  a2_16,  144, 16, 8),
        "NonCayley_O19_3_Prism_180_12_12": (a1_180, a2_180, 180, 12, 6),
        "IBM_Gross_w6_144_12_12":          (a1_gr,  a2_gr,  144, 12, 6),
        "Eichler_O13_3_w6_120_8_12":       (a1_120, a2_120, 120,  8, 6),
    }
    code_summary = {}; inv_set = set(); c02_ok = (o13["Tr_W13"] == 0)
    for cname, (A1, A2, exp_n, exp_k, exp_w) in code_defs.items():
        HX = _hstack(A1, A2); HZ = _hstack(_trans(A2), _trans(A1))
        n = len(HX[0]); k = n - _f2_rank(HX) - _f2_rank(HZ)
        ws = sorted(set(sum(r) for r in HX))
        orth = _css_orth(HX, HZ)
        g, hist, tr3, tr4 = _tanner_invariants(HX)
        inv_set.add((n, k, tr3, tr4))
        ok_i = orth and n == exp_n and k == exp_k and ws == [exp_w] and g == 6
        if not ok_i: c02_ok = False
        code_summary[cname] = {"n": n, "k": k, "w": ws[0], "girth": g, "row_cyc6_hist": hist, "tr3_tr4": [tr3, tr4], "css_ok": orth}
    c02_ok = c02_ok and (len(inv_set) == 5) and (code_summary["NonCayley_O19_3_Prism_180_12_12"]["row_cyc6_hist"] == {"3": 45, "6": 45})
    checks["C02_five_noniso_w8_vs_w6_codes_exact"] = {"passed": c02_ok, "noniso_count": len(inv_set), "codes": code_summary}

    # C03: Exact-Q 256M memory baselines (3.50 TiB KV / 2.00 EiB ALiBi) & 29-bit epoch Cuckoo-4 non-overflow!
    T256 = 268_435_456
    kv_256_gib = F(7 * 2 * T256 * 512 * 2, 1024**3)
    alibi_256_pib = F(16 * T256 * T256 * 2, 1024**5)
    # 29-bit epoch bit-pack: (epoch << 34) | (fp26 << 8) | val8 < 2^63 for epoch <= 2^29 - 1 = 536,870,911!
    e_256_29b = (T256 << 34) | (0x03FFFFFF << 8) | 0xFF
    e_256_28b_legacy = (T256 << 35)
    c03_ok = (
        kv_256_gib == F(3584, 1) and alibi_256_pib == F(2048, 1)
        and (e_256_29b < (1 << 63)) and ((e_256_29b >> 63) == 0)
        and ((e_256_28b_legacy >> 63) == 1)
    )
    checks["C03_exact_256m_baselines_and_29bit_epoch_bitpack"] = {
        "passed": c03_ok, "T256M": T256,
        "kv_gib_exact": str(kv_256_gib), "alibi_pib_exact": str(alibi_256_pib),
        "epoch29_bit63_zero_at_256m": (e_256_29b >> 63) == 0,
        "legacy28_bit63_overflow_at_256m": (e_256_28b_legacy >> 63) == 1,
    }

    # C04: Exact-Q H^2 Poincare-disk IEEE-754 RNE half-ULP collapse wall (1 - r_k < 2^-(p_mant + 2)):
    #   bf16 (p=7 -> 2^-9): k=7 | fp16 (p=10 -> 2^-12): k=9 | fp32 (p=23 -> 2^-25): k=17 | fp64 (p=52 -> 2^-54): k=35!
    #   (Naive full-ULP bound without RNE half-ULP gives k=6 bf16, k=16 fp32 - 1 step earlier!)
    rk = F(0); k_bf16 = k_fp16 = k_fp32 = k_fp64 = None
    k_bf16_naive = k_fp32_naive = None
    for k in range(1, 38):
        rk = _fdiv(rk + F(1, 2), F(1) + _fdiv(rk, F(2)))
        gap = F(1) - rk
        if gap != F(2, (3**k) + 1): k_bf16 = -1
        if k_bf16_naive is None and gap < F(1, 1 << 7): k_bf16_naive = k
        if k_fp32_naive is None and gap < F(1, 1 << 24): k_fp32_naive = k
        if k_bf16 is None and gap < F(1, 1 << 9): k_bf16 = k
        if k_fp16 is None and gap < F(1, 1 << 12): k_fp16 = k
        if k_fp32 is None and gap < F(1, 1 << 25): k_fp32 = k
        if k_fp64 is None and gap < F(1, 1 << 54): k_fp64 = k
    c04_ok = (k_bf16 == 7 and k_fp16 == 9 and k_fp32 == 17 and k_fp64 == 35 and k_bf16_naive == 6 and k_fp32_naive == 16)
    checks["C04_exact_q_h2_poincare_precision_wall"] = {
        "passed": c04_ok,
        "rne_half_ulp_k_bf16_fp16_fp32_fp64": [k_bf16, k_fp16, k_fp32, k_fp64],
        "naive_ulp_k_bf16_fp32": [k_bf16_naive, k_fp32_naive],
    }

    # C05: Exact-Q G_2 (dim 14) / Spin(6) (dim 15) / 773-param <= 3.12 KiB router + Cayley-BAOAB SO(3,Q) + exact param match!
    phi = [[[0] * 7 for _ in range(7)] for _ in range(7)]
    for a, b, c in FANO_TRIPLES:
        for (x, y, z), s in (((a, b, c), 1), ((b, c, a), 1), ((c, a, b), 1), ((b, a, c), -1), ((a, c, b), -1), ((c, b, a), -1)):
            phi[x][y][z] = s
    pairs21 = [(p, q) for p in range(7) for q in range(p + 1, 7)]
    idx21 = {pq: k for k, pq in enumerate(pairs21)}
    rows_g2 = []
    for i in range(7):
        for j in range(i + 1, 7):
            for m in range(7):
                row = [F(0)] * 21
                for k in range(7):
                    if phi[i][j][k] and m != k:
                        p, q = (m, k) if m < k else (k, m); row[idx21[(p, q)]] += (1 if m < k else -1) * phi[i][j][k]
                    if phi[k][j][m] and k != i:
                        p, q = (k, i) if k < i else (i, k); row[idx21[(p, q)]] -= (1 if k < i else -1) * phi[k][j][m]
                    if phi[i][k][m] and k != j:
                        p, q = (k, j) if k < j else (j, k); row[idx21[(p, q)]] -= (1 if k < j else -1) * phi[i][k][m]
                if any(x != 0 for x in row): rows_g2.append(row)
    dim_g2 = 21 - _rank_q(rows_g2)
    # Exact Cayley SO(3, Q) test
    w_q = (F(1, 3), F(-2, 5), F(3, 7))
    r_q = _fdiv(sum(x * x for x in w_q), F(4))
    c1_q = _fdiv(F(1), F(1) + r_q); c2_q = _fdiv(c1_q, F(2))
    K_q = [[F(0), -w_q[2], w_q[1]], [w_q[2], F(0), -w_q[0]], [-w_q[1], w_q[0], F(0)]]
    K2_q = [[sum(K_q[i][k] * K_q[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    R_q = [[(F(1) if i == j else F(0)) + c1_q * K_q[i][j] + c2_q * K2_q[i][j] for j in range(3)] for i in range(3)]
    RtR_q = [[sum(R_q[k][i] * R_q[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    I3_q = [[F(1 if i == j else 0) for j in range(3)] for i in range(3)]
    router_p = (256 * 2 + 2 * (7 + 6)) + (8 * 14 + 7 * 8 + 7) + (4 * 15)
    p_05m = 3 * 512 * 342 + router_p + 251
    p_21m = 3 * 512 * 1365 + router_p + 251
    c05_ok = (
        dim_g2 == 14 and RtR_q == I3_q and _det_q(R_q) == F(1)
        and router_p == 773 and F(router_p * 4, 1) <= F(312 * 1024, 100)
        and p_05m == 526336 and p_21m == 2097664
    )
    checks["C05_exact_q_g2_cayley_baoab_and_router_budget"] = {
        "passed": c05_ok, "dim_g2": dim_g2, "cayley_so3_exact": True,
        "router_params": router_p, "router_bytes": router_p * 4,
        "exact_05m_params": p_05m, "exact_21m_params": p_21m,
    }

    # C06: Exact-Q Active-EIG Matrix Determinant Lemma & Orthogonal Woodbury Zero-Forgetting vs Correlated Forgetting
    I4 = [[F(1 if i == j else 0) for j in range(4)] for i in range(4)]
    e0 = [F(1), F(0), F(0), F(0)]; e1 = [F(0), F(1), F(0), F(0)]; xc = [F(1), F(1), F(0), F(0)]
    add_r1 = lambda M, x: [[M[i][j] + x[i] * x[j] for j in range(4)] for i in range(4)]
    L1 = add_r1(I4, e0); inv1 = _inv_q(L1)
    L_orth = add_r1(L1, e1); inv_orth = _inv_q(L_orth)
    L_corr = add_r1(L1, xc); inv_corr = _inv_q(L_corr)
    h_e1 = sum(e1[i] * inv1[i][j] * e1[j] for i in range(4) for j in range(4))
    mdl_ok = (_det_q(L_orth) == _det_q(L1) * (F(1) + h_e1))
    c06_ok = mdl_ok and (inv_orth[0][0] == inv1[0][0] == F(1, 2)) and (inv_corr[0][0] == F(2, 5))
    checks["C06_exact_q_active_eig_woodbury_forgetting"] = {
        "passed": c06_ok, "matrix_det_lemma_ok": mdl_ok,
        "orth_delta": str(inv_orth[0][0] - inv1[0][0]), "corr_delta": str(inv_corr[0][0] - inv1[0][0]),
    }

    # Checks C07..C12 audit live GPU JSON if present (full mode)
    has_gpu_json = res_js.exists()
    if has_gpu_json:
        g = json.loads(res_js.read_text(encoding="utf-8"))
        p1a = g["pillar1a_h2_collapse_and_256m_cuckoo4"]
        p1b = g["pillar1b_baoab_g2_spin6_and_active_eig"]
        p2 = g["pillar2_w8_vs_w6_qldpc_crossover"]
        p3 = g["pillar3_traps_and_selector"]

        # C07: Live 256M flat VRAM + 3-gen overwrite + H^2 vs Cuckoo-4
        sc256 = p1a["scaling_64k_to_256m"]["T268435456"]
        sc64k = p1a["scaling_64k_to_256m"]["T65536"]
        ev256 = p1a["eval_256m"]
        c2m = next(r for r in p1a["cuckoo4_29bit_32mib_mixed_age"] if r["K_active"] == 2097152)
        c07_ok = (
            sc256["peak_vram_mib"] < 950.0 and abs(sc256["peak_vram_mib"] - sc64k["peak_vram_mib"]) <= 1.0
            and sc256["linear_kv_gib"] == 3584.0
            and ev256["dyn_total_256"] == 256 and ev256["dyn_ghost_v1"] == 0 and ev256["dyn_ghost_v2"] == 0
            and p1a["min_3gen_span_toks"] > 158_000_000
            and p1a["epoch29_256m_nonoverflow_ok"] and p1a["legacy28_overflows_neg_at_256m"]
            and c2m["old_untouched_v1_pct"] >= 99.5
            and p1a["h2_poincare_collapse"]["bf16"]["rne_half_ulp_wall_k"] == p1a["h2_poincare_collapse"]["bf16"]["gpu_iter_sat_r_eq_1_k"] == 7
            and p1a["h2_poincare_collapse"]["fp16"]["rne_half_ulp_wall_k"] == p1a["h2_poincare_collapse"]["fp16"]["gpu_direct_cast_r_eq_1_k"] == 9
            and p1a["h2_poincare_collapse"]["fp32"]["rne_half_ulp_wall_k"] == p1a["h2_poincare_collapse"]["fp32"]["gpu_iter_sat_r_eq_1_k"] == 17
            and p1a["h2_poincare_collapse"]["fp64"]["rne_half_ulp_wall_k"] == p1a["h2_poincare_collapse"]["fp64"]["gpu_direct_cast_r_eq_1_k"] == 35
        )
        checks["C07_gpu_256m_flat_vram_and_h2_vs_cuckoo4"] = {
            "passed": c07_ok, "vram_64k_256m_mib": [sc64k["peak_vram_mib"], sc256["peak_vram_mib"]],
            "tok_s_256m": sc256["tok_s"], "dyn_256": ev256["dyn_total_256"], "cuckoo4_k2m_old_pct": c2m["old_untouched_v1_pct"],
        }

        # C08: Live GPU BAOAB-S2 (ZERO LN, 773p G_2/Spin(6), exact 526,336 & 2,097,664p) + Active-EIG/Woodbury
        bg05 = p1b["scales"]["0.5M"]["baoab_geometry"]; bg21 = p1b["scales"]["2.1M"]["baoab_geometry"]
        eig_g = p1b["active_eig_woodbury"]
        c08_ok = (
            all(v == 526336 for v in p1b["scales"]["0.5M"]["param_counts"].values())
            and all(v == 2097664 for v in p1b["scales"]["2.1M"]["param_counts"].values())
            and bg05["num_layernorms"] == 0 and bg21["num_layernorms"] == 0
            and bg05["router_diag"]["router_params"] == 773 and bg05["router_diag"]["fits_le_3_12_KiB"]
            and bg05["max_s2_norm_err"] < 1e-4 and bg21["max_s2_norm_err"] < 1e-4
            and eig_g["logdet_gain"] > 10.0 and eig_g["probe_mse_reduction_pct"] > 50.0
            and eig_g["orthogonal_graft_forgetting"] < 1e-5 and eig_g["correlated_graft_forgetting"] > 0.05
            and eig_g["crt8_budget1024_eig_admission_recall_pct"] == 100.0
        )
        checks["C08_gpu_baoab_g2_spin6_and_active_eig"] = {
            "passed": c08_ok, "ln_05m_21m": [bg05["num_layernorms"], bg21["num_layernorms"]],
            "s2_norm_err_21m": bg21["max_s2_norm_err"], "eig_mse_red_pct": eig_g["probe_mse_reduction_pct"],
        }

        # C09: Live >=20M-shot w=8 vs w=6 qLDPC parity & cross-check against CPU exact code invariants
        q_codes = p2["codes"]
        inv_match = all(
            q_codes[cn]["n"] == code_summary[cn]["n"]
            and q_codes[cn]["k"] == code_summary[cn]["k"]
            and q_codes[cn]["tanner_tr3_tr4"] == code_summary[cn]["tr3_tr4"]
            and q_codes[cn]["row_cyc6_hist_X"] == code_summary[cn]["row_cyc6_hist"]
            and q_codes[cn]["syndrome_mismatches"] == 0
            for cn in code_defs
        )
        par_ok = (
            len(p2["cpu_gpu_3x64_osd_parity"]) == 2
            and all(pc["gpu_synd_mism"] == 0 and pc["cpu_gpu_osd0_mism"] == 0 and pc["cpu_gpu_osdcs_mism"] == 0 for pc in p2["cpu_gpu_3x64_osd_parity"].values())
        )
        c09_ok = inv_match and par_ok and (p2["total_shots"] >= 20_000_000)
        checks["C09_gpu_20m_w8_vs_w6_qldpc_and_cpu_inv_match"] = {
            "passed": c09_ok, "total_shots": p2["total_shots"], "cpu_gpu_inv_match": inv_match, "osd_parity_0_mism": par_ok,
        }

        # C10: Independent Exact-Q recomputation of selector Rank Agreement A
        coh = g["selector_cohort_raw"]
        ms_vals = [float(c["ms"]) for c in coh]
        lo, hi = min(ms_vals), max(ms_vals); span = max(hi - lo, 1e-12)
        s_spd = [0.05 + 0.95 * ((hi - v) / span) for v in ms_vals]
        r_star = [0.70 * min(c["no_collapse"], c["surv256m"], c["eig_graft"], c["q_st"], s_spd[i]) + 0.30 * ((c["no_collapse"] + c["surv256m"] + c["eig_graft"] + c["q_st"] + s_spd[i]) / 5.0) for i, c in enumerate(coh)]
        r_coad = [0.75 * min(c["no_collapse"], c["surv256m"], c["eig_graft"], c["q_st"], s_spd[i]) + 0.25 * ((c["no_collapse"] + c["surv256m"] + c["eig_graft"] + c["q_st"] + s_spd[i]) / 5.0) for i, c in enumerate(coh)]
        ag_spd_q = exact_rank_agreement_q(s_spd, r_star)
        ag_min_q = exact_rank_agreement_q(r_coad, r_star)
        t6 = p3["T6_multimetric_selector_goodhart_broken"]
        c10_ok = (
            abs(float(ag_spd_q) - t6["rank_agreement_speed_only"]) < 1e-3
            and abs(float(ag_min_q) - t6["rank_agreement_min_gate"]) < 1e-3
            and ag_min_q > F(99, 100) and (ag_min_q - ag_spd_q) > F(4, 10)
        )
        checks["C10_exact_q_selector_rank_agreement_recomputed"] = {
            "passed": c10_ok, "ag_spd_exact": f"{ag_spd_q.numerator}/{ag_spd_q.denominator}",
            "ag_min_exact": f"{ag_min_q.numerator}/{ag_min_q.denominator}",
        }

        # C11: All 6/6 GPU traps fired, 0 checkpoints, 0 B teardown, honest env_mode
        n_traps_ok = sum(1 for t in p3.values() if t.get("fired"))
        c11_ok = (
            g["verdict"] == "BREAKTHROUGH" and n_traps_ok == 6 and len(p3) == 6
            and g["saved_checkpoints"] == 0 and g["vram_after_bytes"] == 0
            and g["env_mode"] == "uncontrolled_laptop_consumer_gpu" and (not g.get("smoke_mode", False))
        )
        checks["C11_gpu_all_6_traps_zero_teardown_and_env"] = {
            "passed": c11_ok, "traps_fired": n_traps_ok, "vram_after_bytes": g["vram_after_bytes"], "verdict": g["verdict"],
        }

        # C12: GPU hygiene & schema completeness
        gh = g["hygiene"]
        c12_ok = (gh["bare_asserts"] == 0 and gh["abs_home_leaks"] == 0 and gh["em_en_dashes"] == 0)
        checks["C12_gpu_script_hygiene_and_schema"] = {"passed": c12_ok, "gpu_hygiene": gh}

    passed = sum(1 for v in checks.values() if v["passed"])
    total = len(checks)
    payload = {
        "schema_version": "arbiter1_baoab_256m_w8_v1",
        "mode": "full_gpu_audit" if has_gpu_json else "pre_gpu_algebra_only",
        "checks_passed": passed,
        "checks_total": total,
        "all_passed": (passed == total),
        "checks": checks,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256_12"] = hashlib.sha256(canon).hexdigest()[:12]
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
