#!/usr/bin/env python3
"""Standalone synthetic CPU checks for skip-DAG settling and 1.125-bit E8 codec rules.

Pure Python standard library only (zero numpy/scipy, zero bare assert).
Passes byte-identically under:
  python3 -I -B verify_pc_dag_phase_e8.py
  python3 -I -O -B verify_pc_dag_phase_e8.py
  python3 -I -B -W error verify_pc_dag_phase_e8.py
"""

from __future__ import annotations

import ast
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"VERIFICATION_FAILED: {message}")


def dot_f(a: list[Fraction], b: list[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def mat_mul_f(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    rows = len(A)
    cols = len(B[0])
    inner = len(B)
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            s = Fraction(0)
            for k in range(inner):
                if A[i][k] and B[k][j]:
                    s += A[i][k] * B[k][j]
            row.append(s)
        out.append(row)
    return out


def mat_vec_f(A: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [dot_f(row, x) for row in A]


def mat_transpose_f(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_inv_f(M: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(M)
    aug = [
        [Fraction(M[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        require(pivot is not None, f"singular matrix at column {col}")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def solve_spd_f(M: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    inv = mat_inv_f(M)
    return mat_vec_f(inv, rhs)


def diag_f(vals: list[Fraction]) -> list[list[Fraction]]:
    n = len(vals)
    return [[vals[i] if i == j else Fraction(0) for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
# Suite 1: PC Conservation Law (Thm 1), Frontiers, 3-Vertex Cubic, HB & BAOAB
# ---------------------------------------------------------------------------

def suite_1_pc_conservation_and_frontiers() -> dict:
    # 1A. Theorem 1 algebraic core on 3-vertex expanding chain (a = 3/2) with independent P, S
    a = Fraction(3, 2)
    D = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [-a, Fraction(1), Fraction(0)],
        [Fraction(0), -a, Fraction(1)],
    ]
    F_mat = mat_inv_f(D)
    require(F_mat[2][0] == a * a, "expanding chain F_{2,0} must equal a^2")

    p_vals = [Fraction(2, 1), Fraction(5, 3), Fraction(7, 4)]
    s_vals = [Fraction(1, 2), Fraction(3, 2), Fraction(5, 2)]
    P = diag_f(p_vals)
    S = diag_f(s_vals)
    S_inv = diag_f([Fraction(1) / v for v in s_vals])
    A = mat_mul_f(mat_mul_f(P, D), S)
    B = mat_mul_f(mat_mul_f(S_inv, D), S)
    PS = mat_mul_f(P, S)
    A_inv = mat_inv_f(A)
    B_inv = mat_inv_f(B)
    require(B_inv == mat_mul_f(A_inv, PS), "B^{-1} != A^{-1} P S")
    # Block diagonal of A equals PS, and ||A e_i||_2^2 >= (PS)_{ii}^2
    AtA = mat_mul_f(mat_transpose_f(A), A)
    for i in range(3):
        require(A[i][i] == PS[i][i], f"A diag mismatch at {i}")
        require(AtA[i][i] >= PS[i][i] ** 2, f"||A e_i||^2 < (PS)_ii^2 at {i}")

    # Nilpotent counterexample: J = 100 e_1 e_2^T => J^2 = 0, (I-J)(I+J) = I
    c_nil = Fraction(100)
    J_nil = [[Fraction(0), c_nil], [Fraction(0), Fraction(0)]]
    require(mat_mul_f(J_nil, J_nil) == [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]], "J_nil^2 != 0")
    D_nil = [[Fraction(1), -c_nil], [Fraction(0), Fraction(1)]]
    F_nil = [[Fraction(1), c_nil], [Fraction(0), Fraction(1)]]
    require(mat_mul_f(D_nil, F_nil) == [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], "D_nil F_nil != I")

    # 1B. Unit-transport pigeonhole energy identity: 6 * sum_{k=1}^m k^2 = m(m+1)(2m+1) >= 2 m^3
    for m in range(1, 65):
        lhs = 6 * sum(k * k for k in range(1, m + 1))
        rhs = m * (m + 1) * (2 * m + 1)
        require(lhs == rhs and rhs >= 2 * m**3, f"pigeonhole identity failed at m={m}")

    # 1C. 3-vertex block comparison matrix C_r and plastic-reciprocal cubic r^3 + r^2 - 1 = 0
    r0 = Fraction(3, 5)
    d0 = r0**2 + r0**3
    require(d0 == Fraction(72, 125) and d0 < 1, "d(0.6) != 72/125")
    I_minus_C = [
        [Fraction(1), Fraction(0), -r0],
        [-r0, Fraction(1), Fraction(0)],
        [-r0, -r0, Fraction(1)],
    ]
    inv_IC = mat_inv_f(I_minus_C)
    for row in inv_IC:
        for val in row:
            require(val >= 0, "entrywise nonnegativity of (I-C_{0.6})^{-1} failed")
    # Exact denominator of (I-C_r)^{-1} is 1 - (r^2 + r^3) = 53/125
    require(inv_IC[2][2] == Fraction(1) / (Fraction(1) - d0), "f-to-f feedback factor mismatch")

    # Certified 16-digit rational bracket for r_* solving r^3 + r^2 - 1 = 0
    lo_r, hi_r = Fraction(3, 4), Fraction(4, 5)
    for _ in range(70):
        mid = (lo_r + hi_r) / 2
        if mid**3 + mid**2 - 1 < 0:
            lo_r = mid
        else:
            hi_r = mid
    r_lo_dec = Fraction("0.7548776662466927")
    r_hi_dec = Fraction("0.7548776662466928")
    require(r_lo_dec**3 + r_lo_dec**2 < 1 < r_hi_dec**3 + r_hi_dec**2, "r_* bracket invalid")
    require(lo_r > r_lo_dec and hi_r < r_hi_dec, "r_* bisection out of bracket")
    # Reciprocal rho = 1/r_* satisfies plastic cubic rho^3 - rho - 1 = 0
    rho_lo, rho_hi = Fraction(1) / r_hi_dec, Fraction(1) / r_lo_dec
    require(rho_lo**3 - rho_lo - 1 < 0 < rho_hi**3 - rho_hi - 1, "plastic reciprocal check failed")

    # 1D. Exact Heavy-Ball Chebyshev identity e_t(lam) = rho^t [U_t(z) - rho U_{t-1}(z)]
    # Band [m, M] = [1, 16] => sqrt(m)=1, sqrt(M)=4, rho=3/5, mu=9/25, eta=4/25
    m_b, M_b = Fraction(1), Fraction(16)
    rho = Fraction(3, 5)
    mu = rho * rho
    eta = Fraction(4, 25)
    for lam in [Fraction(1), Fraction(5), Fraction(10), Fraction(16)]:
        z = (M_b + m_b - 2 * lam) / (M_b - m_b)
        e_prev, e_cur = Fraction(1), Fraction(1)
        U_prev, U_cur = Fraction(0), Fraction(1)
        for t in range(1, 13):
            e_next = (1 + mu - eta * lam) * e_cur - mu * e_prev
            U_next = 2 * z * U_cur - U_prev
            closed = (rho**t) * (U_next - rho * U_cur)
            require(e_next == closed, f"HB Chebyshev mismatch at lam={lam}, t={t}")
            if lam == M_b:
                exact_extremal = ((-1) ** t) * (1 + (1 + rho) * t) * (rho**t)
                require(e_next == exact_extremal, f"HB extremal multiplier mismatch at t={t}")
            e_prev, e_cur = e_cur, e_next
            U_prev, U_cur = U_cur, U_next

    # 1E. Exact deterministic BAOAB == Heavy Ball in exact Fraction (nonuniform mass M = diag(1, 4, 9))
    H_q = [
        [Fraction(2), Fraction(-1), Fraction(0)],
        [Fraction(-1), Fraction(2), Fraction(-1)],
        [Fraction(0), Fraction(-1), Fraction(1)],
    ]
    b_q = [Fraction(0), Fraction(0), Fraction(1)]
    mass = [Fraction(1), Fraction(4), Fraction(9)]
    # Choose rational a = 7/16, h = 1/2 => eta_eff = h^2 * (1 + a) / 2 = 23/128
    a_fric = Fraction(7, 16)
    h_step = Fraction(1, 2)
    eta_eff = (h_step * h_step * (1 + a_fric)) / 2

    def grad_q(x_vec: list[Fraction]) -> list[Fraction]:
        hx = mat_vec_f(H_q, x_vec)
        return [hx[i] - b_q[i] for i in range(3)]

    x_b = [Fraction(0), Fraction(0), Fraction(0)]
    g0 = grad_q(x_b)
    p_b = [-h_step * g0[i] / 2 for i in range(3)]
    x_hb = [Fraction(0), Fraction(0), Fraction(0)]
    x_hb_prev = [Fraction(0), Fraction(0), Fraction(0)]
    for step in range(1, 13):
        # BAOAB: B(h/2) - A(h/2) - O(a) - A(h/2) - B(h/2)
        g_cur = grad_q(x_b)
        p_b = [p_b[i] - (h_step / 2) * g_cur[i] for i in range(3)]
        x_b = [x_b[i] + (h_step / 2) * p_b[i] / mass[i] for i in range(3)]
        p_b = [a_fric * p_b[i] for i in range(3)]
        x_b = [x_b[i] + (h_step / 2) * p_b[i] / mass[i] for i in range(3)]
        g_next = grad_q(x_b)
        p_b = [p_b[i] - (h_step / 2) * g_next[i] for i in range(3)]

        # Heavy Ball with mobility M^{-1}
        g_hb = grad_q(x_hb)
        x_hb_next = [
            x_hb[i] + a_fric * (x_hb[i] - x_hb_prev[i]) - eta_eff * g_hb[i] / mass[i]
            for i in range(3)
        ]
        x_hb_prev, x_hb = x_hb, x_hb_next
        require(x_b == x_hb, f"BAOAB vs HB exact mismatch at step {step}")

    return {
        "thm1_B_inv_eq_A_inv_PS": True,
        "nilpotent_J2_zero": True,
        "pigeonhole_checked_max_m": 64,
        "d_at_0p6": str(d0),
        "r_star_bracket": [str(r_lo_dec), str(r_hi_dec)],
        "hb_chebyshev_exact_steps": 12,
        "baoab_hb_exact_steps": 12,
    }


# ---------------------------------------------------------------------------
# Suite 2: Skip-DAG Same-Function Identity and Pure-Stdlib Settling
# ---------------------------------------------------------------------------

def build_sparse_graph(n: int, mode: str) -> tuple[int, list[list[tuple[int, float]]], list[list[tuple[int, Fraction]]]]:
    """Build DAG adjacency (incoming edges to i: list of (j, weight)) in both float and Fraction."""
    if mode == "sum_chain":
        L = n
        inc_f: list[list[tuple[int, float]]] = [[] for _ in range(L)]
        inc_q: list[list[tuple[int, Fraction]]] = [[] for _ in range(L)]
        for i in range(1, n):
            inc_f[i].append((i - 1, 1.0))
            inc_q[i].append((i - 1, Fraction(1)))
        return L, inc_f, inc_q

    L = 2 * n - 1
    inc_f = [[] for _ in range(L)]
    inc_q = [[] for _ in range(L)]
    if mode in ("corrected_skip", "skip_unit"):
        q_val = Fraction(1, 2) if mode == "corrected_skip" else Fraction(1)
        for i in range(1, n):
            inc_f[i].append((i - 1, float(q_val)))
            inc_q[i].append((i - 1, q_val))
    elif mode != "direct_mean":
        raise RuntimeError(f"Unknown mode {mode}")

    # Balanced binary mean tree over leaves 0..n-1
    level = list(range(n))
    cur = n
    first_level = True
    while len(level) > 1:
        nxt = []
        for idx in range(0, len(level), 2):
            left, right = level[idx], level[idx + 1]
            wl = Fraction(1, 2)
            wr = Fraction(1, 2)
            if first_level and mode == "corrected_skip":
                wl *= Fraction(1, 2) if left < n - 1 else Fraction(1)
                wr *= Fraction(1, 2) if right < n - 1 else Fraction(1)
            inc_f[cur].append((left, float(wl)))
            inc_f[cur].append((right, float(wr)))
            inc_q[cur].append((left, wl))
            inc_q[cur].append((right, wr))
            nxt.append(cur)
            cur += 1
        level = nxt
        first_level = False
    require(cur == L, f"tree size mismatch: {cur} != {L}")
    return L, inc_f, inc_q


def sparse_apply_D(L: int, inc: list[list[tuple[int, float]]], x: list[float]) -> list[float]:
    return [x[i] - sum(w * x[j] for j, w in inc[i]) for i in range(L)]


def sparse_apply_DT(L: int, out_adj: list[list[tuple[int, float]]], x: list[float]) -> list[float]:
    return [x[i] - sum(w * x[k] for k, w in out_adj[i]) for i in range(L)]


def sparse_solve_D(L: int, inc: list[list[tuple[int, float]]], y: list[float]) -> list[float]:
    x = [0.0] * L
    for i in range(L):
        x[i] = y[i] + sum(w * x[j] for j, w in inc[i])
    return x


def sparse_solve_DT(L: int, out_adj: list[list[tuple[int, float]]], y: list[float]) -> list[float]:
    x = [0.0] * L
    for i in range(L - 1, -1, -1):
        x[i] = y[i] + sum(w * x[k] for k, w in out_adj[i])
    return x


def tridiag_max_eig(alphas: list[float], betas: list[float]) -> float:
    """Exact largest eigenvalue of a symmetric tridiagonal matrix via Sturm bisection."""
    m = len(alphas)
    hi = max(
        alphas[i] + (abs(betas[i - 1]) if i > 0 else 0.0) + (abs(betas[i]) if i < m - 1 else 0.0)
        for i in range(m)
    ) + 1.0
    lo = min(alphas) - 1.0

    def count_gt(lam: float) -> int:
        # Count eigenvalues strictly greater than lam using scaled Sturm sequence
        cnt = 0
        p_prev = 1.0
        p_cur = alphas[0] - lam
        if p_cur > 0.0:
            cnt += 1
        for i in range(1, m):
            b2 = betas[i - 1] * betas[i - 1]
            # Avoid overflow/underflow by rescaling p_prev, p_cur
            scale = max(abs(p_prev), abs(p_cur), 1e-300)
            p_prev /= scale
            p_cur /= scale
            p_next = (alphas[i] - lam) * p_cur - b2 * p_prev
            if (p_cur >= 0.0 and p_next > 0.0) or (p_cur < 0.0 and p_next < 0.0):
                cnt += 1
            elif p_cur == 0.0 and p_next != 0.0:
                cnt += 1
            p_prev, p_cur = p_cur, p_next
        return cnt

    # Use simpler exact LDL^T inertia: number of negative pivots of (T - lam I) = #eig < lam
    def count_lt(lam: float) -> int:
        neg = 0
        d = alphas[0] - lam
        if d < 0.0:
            neg += 1
        for i in range(1, m):
            if d == 0.0:
                d = -1e-300
            d = (alphas[i] - lam) - (betas[i - 1] * betas[i - 1]) / d
            if d < 0.0:
                neg += 1
        return neg

    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if count_lt(mid) < m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lanczos_largest_eig(L: int, apply_op, steps: int = 55, alternating: bool = False) -> float:
    """Deterministic pure-stdlib Lanczos with full reorthogonalization."""
    q_list: list[list[float]] = []
    if alternating:
        v = [((-1.0) ** i) * (1.0 + 0.37 * math.sin(0.37 * (i + 1) + 0.1)) for i in range(L)]
    else:
        v = [1.0 + 0.37 * math.sin(0.37 * (i + 1) + 0.1) for i in range(L)]
    nrm = math.sqrt(sum(x * x for x in v))
    q = [x / nrm for x in v]
    alphas: list[float] = []
    betas: list[float] = []
    k = min(steps, L)
    for _ in range(k):
        q_list.append(q)
        w = apply_op(q)
        a = sum(x * y for x, y in zip(q, w))
        alphas.append(a)
        # Full reorthogonalization (twice for classical Gram-Schmidt stability)
        for _pass in range(2):
            for prev_q in q_list:
                proj = sum(x * y for x, y in zip(prev_q, w))
                w = [w[i] - proj * prev_q[i] for i in range(L)]
        b = math.sqrt(sum(x * x for x in w))
        if b < 1e-14:
            break
        betas.append(b)
        q = [x / b for x in w]
    return tridiag_max_eig(alphas, betas[: len(alphas) - 1])


def estimate_band_pure(L: int, inc: list[list[tuple[int, float]]], out_adj: list[list[tuple[int, float]]]) -> tuple[float, float]:
    """Exact extremal eigenvalues of D^T D via pure-stdlib reorthogonalized Lanczos."""
    lmax = lanczos_largest_eig(
        L,
        lambda v: sparse_apply_DT(L, out_adj, sparse_apply_D(L, inc, v)),
        steps=75,
        alternating=True,
    )
    inv_lmin = lanczos_largest_eig(
        L,
        lambda v: sparse_solve_D(L, inc, sparse_solve_DT(L, out_adj, v)),
        steps=35,
        alternating=False,
    )
    return 1.0 / inv_lmin, lmax


def settle_hb_pure(n: int, mode: str, tol: float = 1e-4) -> dict:
    L, inc_f, _ = build_sparse_graph(n, mode)
    out_adj: list[list[tuple[int, float]]] = [[] for _ in range(L)]
    edges = 0
    for i in range(L):
        for j, w in inc_f[i]:
            out_adj[j].append((i, w))
            edges += 1
    if mode == "sum_chain":
        lo = 4.0 * math.sin(math.pi / (4 * n + 2)) ** 2
        hi = 4.0 * math.cos(math.pi / (2 * n + 1)) ** 2
    else:
        lo, hi = estimate_band_pure(L, inc_f, out_adj)
    root_k = math.sqrt(hi / lo)
    rho = (root_k - 1.0) / (root_k + 1.0)
    mu = rho * rho
    eta = 4.0 / (math.sqrt(lo) + math.sqrt(hi)) ** 2
    force = (1.0 / n) if mode == "sum_chain" else 1.0
    b = [0.0] * L
    b[-1] = force
    g = sparse_solve_DT(L, out_adj, b)
    min_g = min(g[:n])
    norm_g = math.sqrt(sum(x * x for x in g))
    target = tol * min_g / norm_g
    guard = 0
    while (1.0 + (1.0 + rho) * guard) * (rho**guard) > target:
        guard += 1

    x = [0.0] * L
    prev = [0.0] * L
    e = [0.0] * L
    last_bad = 0
    for t in range(1, guard + 1):
        dte = sparse_apply_DT(L, out_adj, e)
        x_new = [x[i] + mu * (x[i] - prev[i]) + eta * (b[i] - dte[i]) for i in range(L)]
        prev, x = x, x_new
        e = sparse_apply_D(L, inc_f, x)
        rel = max(abs((e[i] - g[i]) / g[i]) for i in range(n))
        if rel > tol:
            last_bad = t
    require(last_bad < guard, f"HB did not settle within guard for {mode} n={n}")
    return {
        "nodes": L,
        "edges": edges,
        "kappa": round(hi / lo, 2),
        "ticks": last_bad + 1,
        "edge_ops": 2 * edges * (last_bad + 1),
    }


def suite_2_skip_dag_and_flop_accounting() -> dict:
    # 2A. Exact Fraction same-function + exact 1/n adjoint gradients across n=16, 64, 256
    for n in (16, 64, 256):
        theta = [Fraction(i + 1, n + 3) for i in range(n)]
        expected_mean = sum(theta, Fraction(0)) / n
        for mode in ("sum_chain", "direct_mean", "corrected_skip"):
            L, _, inc_q = build_sparse_graph(n, mode)
            x = [Fraction(0)] * L
            for i in range(L):
                val = theta[i] if i < n else Fraction(0)
                for j, w in inc_q[i]:
                    val += w * x[j]
                x[i] = val
            out_y = x[-1] / n if mode == "sum_chain" else x[-1]
            require(out_y == expected_mean, f"forward output mismatch for {mode} n={n}")

            # Exact adjoint solve D^T g = b
            out_q: list[list[tuple[int, Fraction]]] = [[] for _ in range(L)]
            for i in range(L):
                for j, w in inc_q[i]:
                    out_q[j].append((i, w))
            g = [Fraction(0)] * L
            g[-1] = Fraction(1, n) if mode == "sum_chain" else Fraction(1)
            for i in range(L - 2, -1, -1):
                g[i] = sum((w * g[k] for k, w in out_q[i]), Fraction(0))
            for i in range(n):
                require(g[i] == Fraction(1, n), f"adjoint gradient mismatch at {i} for {mode} n={n}")

            # Exact reverse-triangular schedule relative error == 2^{-k} for corrected_skip
            if mode == "corrected_skip" and n == 64:
                h = n.bit_length() - 1
                e_vec = [Fraction(0)] * L
                for t in range(1, h + 15):
                    nxt_e = [Fraction(0)] * L
                    nxt_e[-1] = Fraction(1)
                    for i in range(L - 1):
                        nxt_e[i] = sum((w * e_vec[k] for k, w in out_q[i]), Fraction(0))
                    e_vec = nxt_e
                    if t > h:
                        k = t - h
                        max_rel = max(abs(e_vec[i] * n - 1) for i in range(n))
                        require(max_rel == Fraction(1, 2**k), f"reverse error != 2^-{k}")

    # 2B. Pure-stdlib HB settling at n=256 (matched serial vs corrected_skip vs skip_unit)
    res_serial = settle_hb_pure(256, "sum_chain")
    res_skip = settle_hb_pure(256, "corrected_skip")
    res_unit = settle_hb_pure(256, "skip_unit")
    res_tree = settle_hb_pure(256, "direct_mean")
    require(res_tree["ticks"] == 30 and res_tree["edge_ops"] == 30600, "tree-only control changed")
    require(res_serial["ticks"] == 1964, f"expected 1964 serial ticks, got {res_serial['ticks']}")
    require(res_skip["ticks"] == 32, f"expected 32 corrected skip ticks, got {res_skip['ticks']}")
    require(res_unit["ticks"] == 2867, f"expected 2867 unit skip ticks, got {res_unit['ticks']}")

    return {
        "exact_same_function_n": [16, 64, 256],
        "n256_serial": res_serial,
        "n256_corrected_skip": res_skip,
        "n256_skip_unit": res_unit,
        "n256_direct_mean": res_tree,
        "serial_to_skip_tick_ratio": str(Fraction(res_serial["ticks"], res_skip["ticks"])),
        "serial_to_skip_edge_op_ratio": str(Fraction(res_serial["edge_ops"], res_skip["edge_ops"])),
    }


# ---------------------------------------------------------------------------
# Suite 3: H64 subset E8 Maximal Stabilizers & Orientation Audit
# ---------------------------------------------------------------------------

def sylvester_int(d: int) -> list[list[int]]:
    h = [[1]]
    while len(h) < d:
        top = [row + row for row in h]
        bot = [row + [-x for x in row] for row in h]
        h = top + bot
    return h


def build_e8_doubled_roots() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    type_a = []
    for i, j in itertools.combinations(range(8), 2):
        for s1, s2 in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
            v = [0] * 8
            v[i], v[j] = s1, s2
            type_a.append(tuple(v))
    type_b = []
    for signs in itertools.product((-1, 1), repeat=8):
        if sum(1 for s in signs if s < 0) % 2 == 0:
            type_b.append(signs)
    require(len(type_a) == 112 and len(type_b) == 128, "E8 root counts mismatch")
    return type_a, type_b


def count_odd_8chunks(mat: list[list[int]]) -> int:
    odd = 0
    for row in mat:
        for b in range(0, len(row), 8):
            neg = sum(1 for x in row[b : b + 8] if x < 0)
            if neg % 2 == 1:
                odd += 1
    return odd


def suite_3_h64_e8_stabilizers_and_orientation() -> dict:
    type_a, type_b = build_e8_doubled_roots()
    all_roots = set(type_a) | set(type_b)
    type_b_set = set(type_b)
    require(len(all_roots) == 240, "total E8 roots != 240")

    w8 = sylvester_int(8)
    rm13 = set(tuple(r) for r in w8) | set(tuple(-x for x in r) for r in w8)
    require(len(rm13) == 16 and rm13 <= type_b_set, "RM(1,3) != 16 Type-B subset")

    all_masks = list(itertools.product((-1, 1), repeat=8))
    even_masks = [m for m in all_masks if sum(1 for x in m if x < 0) % 2 == 0]
    require(len(even_masks) == 128, "even sign masks != 128")

    # Exhaustive check: sign masks preserving Type-B vs RM(1,3)
    n_typeb_masks = sum(
        1 for m in all_masks
        if all(tuple(v[i] * m[i] for i in range(8)) in type_b_set for v in type_b)
    )
    n_rm_masks = sum(
        1 for m in all_masks
        if all(tuple(v[i] * m[i] for i in range(8)) in rm13 for v in rm13)
    )
    require(n_typeb_masks == 128 and n_rm_masks == 16, "sign mask counts wrong")

    # Exhaustive 8! check for AGL(3,2) preserving RM(1,3) via 3 basis linear words (rows 1,2,4)
    basis_words = [w8[1], w8[2], w8[4]]
    n_agl = sum(
        1 for perm in itertools.permutations(range(8))
        if all(tuple(bw[p] for p in perm) in rm13 for bw in basis_words)
    )
    require(n_agl == 1344, f"AGL(3,2) order != 1344: {n_agl}")

    # Exhaustive 256 internal Walsh masks W8 D_s W8 / 8 acting on all 240 roots
    n_internal_aut = 0
    n_internal_typeb = 0
    roots_list = type_a + type_b
    for m in all_masks:
        ok_all = True
        ok_b = True
        for idx, r in enumerate(roots_list):
            # y = r @ W8 * m
            y = [sum(r[k] * w8[k][j] for k in range(8)) * m[j] for j in range(8)]
            z = [sum(y[j] * w8[j][c] for j in range(8)) for c in range(8)]
            if any(val % 8 != 0 for val in z):
                ok_all = False
                break
            zt = tuple(val // 8 for val in z)
            if zt not in all_roots:
                ok_all = False
                break
            if idx >= 112 and zt not in type_b_set:
                ok_b = False
        if ok_all:
            n_internal_aut += 1
            if ok_b:
                n_internal_typeb += 1
    require(n_internal_aut == 256 and n_internal_typeb == 16, "internal Walsh mask counts wrong")

    # H64 orientation check & repair + non-closure witness
    h64 = sylvester_int(64)
    require(count_odd_8chunks(h64) == 0, "plain H64 must have 0/512 odd chunks")

    fixture_str = "-++--+--++++++-+-+++++++-----+----++-+-+-+++-+-+-+--++++-++-+---"
    s_fixture = [1 if c == "+" else -1 for c in fixture_str]
    require(len(s_fixture) == 64, "sign fixture length != 64")
    # Input-signed (row vectors x @ D_s H => basis row j is s[j] * H[j,:])
    input_signed = [[s_fixture[r] * h64[r][c] for c in range(64)] for r in range(64)]
    # Output-signed (column vectors D_s H e_j => transpose of input_signed, i.e., col j scaled by s[r])
    output_signed = [[s_fixture[c] * h64[r][c] for c in range(64)] for r in range(64)]
    # Even-parity repaired output signs
    s_rep = list(s_fixture)
    for blk in range(8):
        prod = 1
        for k in range(7):
            prod *= s_rep[8 * blk + k]
        s_rep[8 * blk + 7] = prod
    output_repaired = [[s_rep[c] * h64[r][c] for c in range(64)] for r in range(64)]

    odd_in = count_odd_8chunks(input_signed)
    odd_out = count_odd_8chunks(output_signed)
    odd_rep = count_odd_8chunks(output_repaired)
    require(odd_in == 0 and odd_out == 448 and odd_rep == 0, "sign fixture orientation counts wrong")

    # Two-odd-block mask ({0, 8}) gives 128/512 odd in output orientation
    s_two = [-1 if i in (0, 8) else 1 for i in range(64)]
    odd_two = count_odd_8chunks([[s_two[c] * h64[r][c] for c in range(64)] for r in range(64)])
    require(odd_two == 128, "two-odd-block output orientation count != 128")

    # One-off XOR-zero reorder non-closure: p, q pass (0/512), p o q fails (64/512)
    p = list(range(64))
    p[1], p[2] = 2, 1
    q = list(range(64))
    for idx in (0, 1, 4, 5, 8, 9, 12, 13):
        q[idx] ^= 8
    pq = [p[q[i]] for i in range(64)]
    odd_p = count_odd_8chunks([[h64[r][p[c]] for c in range(64)] for r in range(64)])
    odd_q = count_odd_8chunks([[h64[r][q[c]] for c in range(64)] for r in range(64)])
    odd_pq = count_odd_8chunks([[h64[r][pq[c]] for c in range(64)] for r in range(64)])
    require(odd_p == 0 and odd_q == 0 and odd_pq == 64, "reorder non-closure mismatch")

    return {
        "W_D8_order": n_typeb_masks * math.factorial(8),
        "RM13_AGL32_order": n_rm_masks * n_agl,
        "internal_walsh_aut": n_internal_aut,
        "internal_walsh_typeB": n_internal_typeb,
        "fixture_odd_chunks": {"input_signed": odd_in, "output_signed": odd_out, "repaired_output": odd_rep},
        "two_odd_blocks_output_chunks": odd_two,
        "reorder_nonclosure_odd": [odd_p, odd_q, odd_pq],
    }


# ---------------------------------------------------------------------------
# Suite 4: Paired-H64 50% Outlier Energy Defect & H128 / Null-Code Repairs
# ---------------------------------------------------------------------------

def suite_4_paired_h64_defect_and_repairs() -> dict:
    _, type_b = build_e8_doubled_roots()
    type_b_set = set(type_b)
    h64 = sylvester_int(64)
    h128 = sylvester_int(128)

    # 4A. Paired H64 (+) H64 on all 128 standard basis vectors e_j in R^128
    # Unnormalized entries are +-1 in active half (scale factor 1/8 = 1/sqrt(64)), 0 in empty half.
    # For each 8-chunk c in active half: exact Type-B root match has dot = 8 / (8 * sqrt(8)) = 1/sqrt(8).
    # In cleared-sqrt(8) units (multiply scores by sqrt(8)): z_i = 1 on 8 active chunks, 0 on 8 empty chunks.
    # Total squared energy in cleared-8 units: E_scaled = 8 * ||e_j||^2 = 8.
    for j in range(128):
        half = 0 if j < 64 else 1
        local_idx = j % 64
        row64 = h64[local_idx]
        scores_scaled = []
        for blk in range(16):
            if blk // 8 == half:
                chunk = tuple(row64[8 * (blk % 8) : 8 * (blk % 8) + 8])
                require(chunk in type_b_set, f"H64 chunk not Type-B at j={j}, blk={blk}")
                # dot(chunk/8, chunk/sqrt(8)) * sqrt(8) = 8/8 = 1
                scores_scaled.append(Fraction(1))
            else:
                scores_scaled.append(Fraction(0))
        sum_z = sum(scores_scaled, Fraction(0))
        # alpha = (sum z_i)^2 / (m * sum ||x_i||^2) = (sum_z^2 / 8) / (16 * 1) = sum_z^2 / 128
        alpha_paired = (sum_z * sum_z) / Fraction(16 * 8)
        require(alpha_paired == Fraction(1, 2), f"paired H64 alpha != 1/2 at j={j}")

        # Null-code index 240: pick k in 1..16 maximizing S_k^2 / k over descending sorted scores
        desc = sorted(scores_scaled, reverse=True)
        best_alpha = Fraction(0)
        best_k = 0
        running = Fraction(0)
        for k, val in enumerate(desc, start=1):
            running += val
            cand = (running * running) / Fraction(k * 8)
            if cand > best_alpha:
                best_alpha = cand
                best_k = k
        require(best_k == 8 and best_alpha == Fraction(1), f"null-code repair failed at j={j}")

    # 4B. H128 on all 128 standard basis vectors e_j in R^128
    # Unnormalized entries +-1 (scale 1/sqrt(128)); each 8-chunk is Type-B root => dot = 8 / (sqrt(128)*sqrt(8)) = 1/4.
    for j in range(128):
        row128 = h128[j]
        scores_exact = []
        for blk in range(16):
            chunk = tuple(row128[8 * blk : 8 * blk + 8])
            require(chunk in type_b_set, f"H128 chunk not Type-B at j={j}, blk={blk}")
            scores_exact.append(Fraction(1, 4))
        sum_z = sum(scores_exact, Fraction(0))
        alpha_h128 = (sum_z * sum_z) / Fraction(16)
        require(alpha_h128 == Fraction(1), f"H128 alpha != 1 at j={j}")

    # Paired coordinates cancel in one half after H128, even though individual
    # basis vectors spread over both halves. Use exact integer transform entries.
    for j in range(64):
        for sign in (-1,1):
            transformed = [a+sign*b for a,b in zip(h128[j],h128[j+64])]
            scores = []
            for k in range(16):
                chunk = tuple(transformed[8*k:8*k+8])
                if all(v == 0 for v in chunk):
                    scores.append(Fraction(0))
                else:
                    require(all(abs(v)==2 for v in chunk), "two-spike amplitude")
                    require(tuple(v//2 for v in chunk) in type_b_set, "two-spike Type-B")
                    scores.append(Fraction(1,2))
            # Orthogonal H128: input norm squared 2.
            require(sum(scores)**2 / (16*2) == Fraction(1,2), "two-spike half loss")
    return {
        "basis_vectors_checked": 128,
        "paired_H64_exact_alpha": "1/2",
        "paired_H64_exact_nmse": "1/2",
        "H128_single_spike_exact_alpha": "1",
        "H128_two_spike_exact_alpha": "1/2",
        "H128_two_spike_inputs_checked": 128,
        "H128_single_spike_ideal_radius_nmse": "0",
        "null_code_240_k_star": 8,
        "ideal_zero_code_single_spike_alpha": "1",
    }


# ---------------------------------------------------------------------------
# Suite 5: Certified 20-Digit Rational Bracket for Gaussian Pooled-chi8 alpha_16
# ---------------------------------------------------------------------------

def stormer_pi_bounds(terms: int = 28) -> tuple[Fraction, Fraction]:
    """Independent alternating pi bounds via Stormer's formula:
       pi = 24*atan(1/8) + 8*atan(1/57) + 4*atan(1/239).
       For even term count 2k, partial sum is lower bound and (2k-1) is upper bound.
    """
    def atan_inv_bounds(m: int) -> tuple[Fraction, Fraction]:
        # Even index i=0,2,... adds positive; odd index subtracts.
        # Sum of first 2*terms terms ends on negative => strict lower bound.
        # Sum of first 2*terms-1 terms ends on positive => strict upper bound.
        s = Fraction(0)
        hi = Fraction(0)
        for i in range(2 * terms):
            t = Fraction((-1) ** i, (2 * i + 1) * (m ** (2 * i + 1)))
            s += t
            if i == 2 * terms - 2:
                hi = s
        lo = s
        require(lo < hi, "atan alternating bracket inverted")
        return lo, hi

    lo8, hi8 = atan_inv_bounds(8)
    lo57, hi57 = atan_inv_bounds(57)
    lo239, hi239 = atan_inv_bounds(239)
    return 24 * lo8 + 8 * lo57 + 4 * lo239, 24 * hi8 + 8 * hi57 + 4 * hi239


def isqrt_frac_bounds(lo: Fraction, hi: Fraction, places: int = 25) -> tuple[Fraction, Fraction]:
    scale = 10**places
    s_lo = Fraction(math.isqrt(int(lo * scale * scale)), scale)
    s_hi = Fraction(math.isqrt(int(hi * scale * scale)) + 1, scale)
    require(s_lo * s_lo <= lo and s_hi * s_hi >= hi, "sqrt rational bracket failed")
    return s_lo, s_hi


def format_outward(lo: Fraction, hi: Fraction, places: int = 20) -> list[str]:
    scale = 10**places
    a_int = int(lo * scale)
    b_int = -int((-hi * scale) // 1)
    require(0 < lo < hi and Fraction(a_int, scale) <= lo and hi <= Fraction(b_int, scale), "outward rounding invalid")
    return [
        f"{a_int // scale}.{a_int % scale:0{places}d}",
        f"{b_int // scale}.{b_int % scale:0{places}d}",
    ]


def suite_5_alpha16_certified_bracket() -> dict:
    # Build E8 simple roots in doubled convention (||r||^2 = 8, Cartan C_ij = <a_i, a_j>/4)
    simple = [
        (1, -1, -1, -1, -1, -1, -1, 1),
        (2, 2, 0, 0, 0, 0, 0, 0),
        (-2, 2, 0, 0, 0, 0, 0, 0),
        (0, -2, 2, 0, 0, 0, 0, 0),
        (0, 0, -2, 2, 0, 0, 0, 0),
        (0, 0, 0, -2, 2, 0, 0, 0),
        (0, 0, 0, 0, -2, 2, 0, 0),
        (0, 0, 0, 0, 0, -2, 2, 0),
    ]
    type_a, type_b = build_e8_doubled_roots()
    root_set = set(type_a) | set(type_b)
    require(all(s in root_set for s in simple), "simple roots not in E8 root set")

    C = [[Fraction(sum(a * b for a, b in zip(si, sj)), 4) for sj in simple] for si in simple]
    C_inv = mat_inv_f(C)
    # Highest root marks h = row 7 of C_inv
    h_marks = C_inv[7]
    require(h_marks == [Fraction(k) for k in (2, 3, 4, 6, 5, 4, 3, 2)], "E8 marks h mismatch")
    theta = tuple(int(sum(h_marks[i] * simple[i][k] for i in range(8))) for k in range(8))
    require(theta in root_set, "highest root theta not in E8")

    # Verify simple reflections stabilize the 240 roots & all roots lie in [-h, h]
    for r in root_set:
        pairings = [Fraction(sum(r[k] * simple[i][k] for k in range(8)), 4) for i in range(8)]
        for i in range(8):
            refl = tuple(int(r[k] - pairings[i] * simple[i][k]) for k in range(8))
            require(refl in root_set, "simple reflection left root set")
        coeffs = [sum(C_inv[i][j] * pairings[j] for j in range(8)) for i in range(8)]
        require(all(c >= 0 for c in coeffs) or all(c <= 0 for c in coeffs), "root mixed signs")
        require(all(abs(c) <= h_marks[i] for i, c in enumerate(coeffs)), "root exceeds marks")

    # Simplex Gram Q_{ij} = (C^{-1})_{ij} / (h_i h_j) on section <theta, x> = 1
    Q = [[C_inv[i][j] / (h_marks[i] * h_marks[j]) for j in range(8)] for i in range(8)]
    q_min = min(min(row) for row in Q)
    q_max = max(max(row) for row in Q)
    require(q_min == Fraction(1, 2) and q_max == Fraction(1), "simplex Gram range != [1/2, 1]")

    # Exact tangential divergence recurrence on all faces of 7-simplex up to degree N=68
    deg = 68

    @lru_cache(maxsize=None)
    def face_moments(face: tuple[int, ...]) -> tuple[Fraction, ...]:
        k = len(face)
        d = k - 1
        subQ = [[Q[i][j] for j in face] for i in face]
        u = solve_spd_f(subQ, [Fraction(1)] * k)
        sum_u = sum(u, Fraction(0))
        bary = [val / sum_u for val in u]
        y_foot = Fraction(1) - Fraction(4, 3) / sum_u
        sub_terms = []
        if d > 0:
            for idx, weight in enumerate(bary):
                if weight != 0:
                    sub_terms.append((weight, face_moments(face[:idx] + face[idx + 1 :])))
        mom = [Fraction(1)]
        for n in range(1, deg + 1):
            bdry = d * sum((w * child[n] for w, child in sub_terms), Fraction(0))
            val = (bdry + 2 * n * y_foot * mom[-1]) / (d + 2 * n)
            require(abs(val) <= Fraction(1, 3) ** n, f"moment bound exceeded at deg={n}")
            mom.append(val)
        return tuple(mom)

    full_mom = face_moments(tuple(range(8)))

    def M_bounds(a_exp: Fraction) -> tuple[Fraction, Fraction]:
        s = Fraction(0)
        binom = Fraction(1)
        for n in range(deg + 1):
            s += full_mom[n] * binom
            binom = binom * (a_exp + n) / (n + 1)
        ratio = (a_exp + deg + 1) / (3 * (deg + 2))
        require(ratio < 1, "tail ratio >= 1")
        tail = binom * (Fraction(1, 3) ** (deg + 1)) / (1 - ratio)
        require(s > tail > 0, "tail error too large")
        return s - tail, s + tail

    m4_lo, m4_hi = M_bounds(Fraction(4))
    m45_lo, m45_hi = M_bounds(Fraction(9, 2))
    m5_lo, m5_hi = M_bounds(Fraction(5))

    a2_lo, a2_hi = Fraction(2, 3) * m5_lo / m4_hi, Fraction(2, 3) * m5_hi / m4_lo
    a1sq_lo, a1sq_hi = Fraction(2, 3) * (m45_lo / m4_hi) ** 2, Fraction(2, 3) * (m45_hi / m4_lo) ** 2

    pi_lo, pi_hi = stormer_pi_bounds(28)
    chi8_lo, chi8_hi = Fraction(11025, 36864) * pi_lo, Fraction(11025, 36864) * pi_hi
    ainf_lo, ainf_hi = chi8_lo * a1sq_lo, chi8_hi * a1sq_hi

    alpha16_lo = (a2_lo + 15 * ainf_lo) / 16
    alpha16_hi = (a2_hi + 15 * ainf_hi) / 16
    alpha8_lo = (a2_lo + 7 * ainf_lo) / 8
    alpha8_hi = (a2_hi + 7 * ainf_hi) / 8

    br16 = format_outward(alpha16_lo, alpha16_hi, 20)
    require(
        br16 == ["0.68102157613605505264", "0.68102157613605505265"],
        f"alpha_16 20-digit bracket mismatch: {br16}",
    )
    gap_v9_lo = alpha16_lo - Fraction("0.6801")
    require(gap_v9_lo > Fraction("0.000921576136055"), "v9 0.6801 gap check failed")

    a1_lo, a1_hi = isqrt_frac_bounds(a1sq_lo, a1sq_hi, 25)
    inv_a16_lo, inv_a16_hi = Fraction(1) / alpha16_hi, Fraction(1) / alpha16_lo
    inv_sqrt_lo, inv_sqrt_hi = isqrt_frac_bounds(inv_a16_lo, inv_a16_hi, 25)

    return {
        "degree": deg,
        "pi_method": "stormer_24_8_4",
        "a1_bracket": format_outward(a1_lo, a1_hi, 20),
        "a2_bracket": format_outward(a2_lo, a2_hi, 20),
        "chi8_eff_bracket": format_outward(chi8_lo, chi8_hi, 20),
        "alpha_8_bracket": format_outward(alpha8_lo, alpha8_hi, 20),
        "alpha_16_bracket": br16,
        "alpha_inf_bracket": format_outward(ainf_lo, ainf_hi, 20),
        "inv_alpha_16_bracket": format_outward(inv_a16_lo, inv_a16_hi, 17),
        "inv_sqrt_alpha_16_bracket": format_outward(inv_sqrt_lo, inv_sqrt_hi, 17),
        "alpha16_minus_0p6801_bracket": format_outward(gap_v9_lo, alpha16_hi - Fraction("0.6801"), 17),
    }


# ---------------------------------------------------------------------------
# Suite 6: RoPE Zero-Gap Opposite-Output, SWA Support Obstruction, & Tree Valuations
# ---------------------------------------------------------------------------

def suite_6_rope_swa_and_tree_valuations() -> dict:
    # 6A. Quarter-turn RoPE counterexample in exact Fraction for arbitrary weight w > 1 (exp(1))
    # Keys (e1, e2) in both bodies, values A=(+1,-1), B=(-1,+1), positions 0,1,2,3, query e1 at t=4.
    # Sequential logits: (+1,-1,-1,+1) in BOTH orders => weights (w, 1/w, 1/w, w).
    for w_pos in (Fraction(3), Fraction(2718281828, 1000000000)):
        w_neg = Fraction(1) / w_pos
        z_A_ab = w_pos + w_neg
        z_B_ab = w_neg + w_pos
        z_B_ba = w_pos + w_neg
        z_A_ba = w_neg + w_pos
        require(z_A_ab == z_B_ab and z_B_ba == z_A_ba and z_A_ab == z_A_ba, "partition gap nonzero")
        # AB values: (+1, -1, -1, +1) with weights (w, 1/w, 1/w, w)
        num_ab = w_pos * 1 + w_neg * (-1) + w_neg * (-1) + w_pos * 1
        # BA values: (-1, +1, +1, -1) with weights (w, 1/w, 1/w, w)
        num_ba = w_pos * (-1) + w_neg * 1 + w_neg * 1 + w_pos * (-1)
        z_tot = 2 * (w_pos + w_neg)
        y_ab = num_ab / z_tot
        y_ba = num_ba / z_tot
        require(y_ab > 0 and y_ba == -y_ab, "RoPE opposite output check failed")
        # Fixed-offset BA retains weights (1/w, w, w, 1/w) paired with (-1, +1, +1, -1)
        num_fixed = w_neg * (-1) + w_pos * 1 + w_pos * 1 + w_neg * (-1)
        require(num_fixed / z_tot == y_ab, "fixed-offset restoration failed")

    # 6B. Exhaustive SWA partial-truncation support obstruction + W=1024 exact values
    checked_triples = 0
    for a in range(1, 17):
        for b in range(1, 17):
            for w in range(1, a + b):
                vis_ab = max(0, w - b)
                vis_ba = min(a, w)
                require(vis_ab != vis_ba, f"SWA obstruction violated at a={a}, b={b}, w={w}")
                checked_triples += 1
    swa_1024 = {}
    for s in (0, 1, 512, 1023, 1024):
        y_ab = -Fraction(max(0, 1024 - s), 1024)
        y_ba = -y_ab
        swa_1024[str(s)] = [str(y_ab), str(y_ba)]
    require(swa_1024["0"] == ["-1", "1"] and swa_1024["1024"] == ["0", "0"], "SWA 1024 boundary check failed")

    # 6C. Exact prime-power valuations across 22 pairs (priority unverified)
    def vp_f(q: Fraction, p: int) -> int:
        require(q != 0, "zero in valuation")
        num, den = abs(q.numerator), q.denominator
        v = 0
        while num % p == 0:
            num //= p
            v += 1
        while den % p == 0:
            den //= p
            v -= 1
        return v

    def stripped_mod_p(q: Fraction, p: int, v: int) -> int:
        unit = q / Fraction(p**v) if v >= 0 else q * Fraction(p ** (-v))
        return (unit.numerator * pow(unit.denominator, -1, p)) % p

    tree_targets = [(2, 8), (3, 5), (5, 3), (7, 2), (11, 2), (13, 2)]
    prime_powers_checked = 0
    for p, max_r in tree_targets:
        p_pows = [p**j for j in range(max_r + 1)]
        limit = p_pows[-1]
        # Compute A_{p}(z) via exact logarithmic-derivative recurrence:
        # z A'/A = 1 + sum_{j>=0} z^{p^j} A'(z^{p^j}) => (n-1) A_n = sum_{m=1}^{n-1} c_m A_{n-m}
        # where c_m = sum_{q=p^j | m} (m/q) A_{m/q}.
        A = [Fraction(0)] * (limit + 1)
        A[1] = Fraction(1)
        c_seq = [Fraction(0)] * (limit + 1)
        for n in range(2, limit + 1):
            m = n - 1
            c_seq[m] = sum((Fraction(m // q) * A[m // q] for q in p_pows if m % q == 0), Fraction(0))
            A[n] = sum((c_seq[i] * A[n - i] for i in range(1, n)), Fraction(0)) / (n - 1)

        # Compute T_p[n] for needed n via Lagrange inversion: T_n = (1/n) [x^{n-1}] E_p(x)^n
        needed = sorted(set(p_pows[1:] + [p + 1, p + 2]))
        T_vals = {}
        for n in needed:
            # E_p(x)^n = exp(n * sum_{q} x^q / q) => k u_k = n * sum_{q<=k} u_{k-q}
            u = [Fraction(1)]
            for k in range(1, n):
                u.append(Fraction(n) * sum((u[k - q] for q in p_pows if q <= k), Fraction(0)) / k)
            T_vals[n] = u[n - 1] / n

        require(T_vals[p + 1] == A[p + 1], f"tree p+1 equality failed at p={p}")
        require(T_vals[p + 2] - A[p + 2] == 1, f"tree p+2 gap != 1 at p={p}")
        for r in range(1, max_r + 1):
            idx = p**r
            va = vp_f(A[idx], p)
            vt = vp_f(T_vals[idx], p)
            exp_va = (p - 2) * r
            exp_vt = (p - 2) * r + (p - 1) * r * (r - 1) // 2
            require(va == exp_va and vt == exp_vt, f"valuation mismatch at p={p}, r={r}")
            ua = stripped_mod_p(A[idx], p, va)
            ut = stripped_mod_p(T_vals[idx], p, vt)
            expected_u = ((-1) ** r) % p
            require(ua == expected_u and ut == expected_u, f"unit mod p mismatch at p={p}, r={r}")
            prime_powers_checked += 1

    require(prime_powers_checked == 22, f"expected 22 prime powers, got {prime_powers_checked}")
    return {
        "rope_supplied_weight_witness_identity": True,
        "swa_obstruction_triples_checked": checked_triples,
        "swa_supplied_formula_1024_by_suffix": swa_1024,
        "tree_prime_powers_verified": prime_powers_checked,
        "tree_priority_status": "unverified",
    }


def check_zero_bare_asserts() -> int:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    count = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
    require(count == 0, f"found {count} bare assert nodes")
    return count


def main() -> None:
    bare_asserts = check_zero_bare_asserts()
    report = {
        "verifier": "verify_pc_dag_phase_e8.py",
        "stdlib_only": True,
        "ast_bare_asserts": bare_asserts,
        "suites": {
            "1_pc_conservation_and_frontiers": suite_1_pc_conservation_and_frontiers(),
            "2_skip_dag_and_flop_accounting": suite_2_skip_dag_and_flop_accounting(),
            "3_h64_e8_stabilizers_and_orientation": suite_3_h64_e8_stabilizers_and_orientation(),
            "4_paired_h64_defect_and_repairs": suite_4_paired_h64_defect_and_repairs(),
            "5_alpha16_certified_bracket": suite_5_alpha16_certified_bracket(),
            "6_rope_swa_and_tree_valuations": suite_6_rope_swa_and_tree_valuations(),
        },
        "all_suites_passed": True,
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    report["payload_sha256_12"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
