#!/usr/bin/env python3
"""
Zero-shared-code independent pure-exact CPU verifier for Ampere+ (`SM_86`) certified kernels.

Completely independent implementation and mathematical verification paths from `verify_nsorbit_kernels.py`:
  - ZERO imports from `verify_nsorbit_kernels.py` or `nsorbit_certified_kernels_sm8x.py`.
  - ZERO bare `assert` statements (raises typed `IndependentAuditFailure` even under `-O`).
  - Byte-identical canonical output across `-I -B`, `-I -O -B`, `-I -B -W error`.
  - Distinct verification algorithms:
      1. Pure arbitrary-precision scaled integer (`2^G` common dyadic grid) containment verifier for GEMM
         plus first-principles RNS modulus product & CRT reconstruction cross-check.
      2. Pure scaled-integer (`2^G`) Gershgorin dominance check for every front + EXACT INTEGER
         Faddeev-LeVerrier characteristic polynomial + Cayley-Hamilton (`p(G) == 0`) + exact Descartes'
         rule of signs on `p(x)` and `p(-x)` to certify global Sylvester inertia `(n_+, n_-, n_0)`!
      3. Exact bivariate Bernstein control-point basis transformation (degree 2 in r, degree 1 in z)
         with convex-hull min/max bounds on every pruned cell + exact 2D scanline tiling verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from fractions import Fraction

TARGET_SOURCE_DIGEST = "975a6c1bd0b6abffe03e61fcf6b7a999b6915c1561ba88f05d2eb14ae652e142"


class IndependentAuditFailure(Exception):
    pass


def must(condition: bool, reason: str) -> None:
    if not condition:
        raise IndependentAuditFailure(reason)


def decode_hex_dyadic(token: str) -> tuple[int, int]:
    """Decode hex float string into exact integer dyadic pair (m, e) representing m * 2^e."""
    must(isinstance(token, str) and "p" in token.lower(), f"malformed hex float {token!r}")
    t = token.strip()
    neg = False
    if t.startswith("-"):
        neg = True
        t = t[1:]
    elif t.startswith("+"):
        t = t[1:]
    must(t.startswith(("0x", "0X")), f"missing 0x in {token!r}")
    body, exp_s = t[2:].lower().split("p", 1)
    exp = int(exp_s, 10)
    if "." in body:
        hi_s, lo_s = body.split(".", 1)
        m = int((hi_s or "0") + lo_s, 16)
        e = exp - 4 * len(lo_s)
    else:
        m = int(body, 16)
        e = exp
    if m == 0:
        return (0, 0)
    # Strip trailing zero bits for canonical dyadic normal form
    tz = (m & -m).bit_length() - 1
    m >>= tz
    e += tz
    return (-m if neg else m, e)


def dyadic_to_int(pair: tuple[int, int], grid_shift: int) -> int:
    m, e = pair
    if m == 0:
        return 0
    sh = e + grid_shift
    must(sh >= 0, f"dyadic exponent {e} finer than grid shift {grid_shift}")
    return m << sh


def decode_matrix_dyadic(mat_hex: list[list[str]]) -> list[list[tuple[int, int]]]:
    return [[decode_hex_dyadic(x) for x in row] for row in mat_hex]


def min_exp_of(mats: list[list[list[tuple[int, int]]]]) -> int:
    lo = 0
    for mat in mats:
        for row in mat:
            for m, e in row:
                if m != 0 and e < lo:
                    lo = e
    return lo


# ---------------------------------------------------------------------------
# Path 1: Pure-Integer Scaled-Grid GEMM Audit + First-Principles RNS/CRT Check
# ---------------------------------------------------------------------------

def verify_rns_plan_math(bits: int, expected_n_mod: int) -> dict[str, int]:
    moduli: list[int] = []
    prod = 1
    target = (1 << (2 * bits + 9)) + (1 << max(0, 2 * bits + 9 - 20))
    for cand in range(256, 1, -1):
        if all(math.gcd(cand, q) == 1 for q in moduli):
            moduli.append(cand)
            prod *= cand
            if prod >= target:
                break
    must(len(moduli) == expected_n_mod, f"bits={bits}: moduli count {len(moduli)} != {expected_n_mod}")
    must(sum(moduli) < (1 << 15), f"bits={bits}: sum(moduli) >= 2^15")
    must(prod >= target, f"bits={bits}: modulus product insufficient")
    return {"bits": bits, "n_mod": len(moduli), "product_bits": prod.bit_length(), "sum_moduli": sum(moduli)}


def verify_gemm_pure_int(gw: dict) -> dict:
    M, N, K = gw["shape"]
    Ad = decode_matrix_dyadic(gw["A_hi_hex"])
    Bd = decode_matrix_dyadic(gw["B_hi_hex"])
    gA = -min_exp_of([Ad])
    gB = -min_exp_of([Bd])
    Ai = [[dyadic_to_int(Ad[i][k], gA) for k in range(K)] for i in range(M)]
    Bi = [[dyadic_to_int(Bd[j][k], gB) for k in range(K)] for j in range(N)]

    # Exact integer product on grid 2^(-(gA + gB))
    gP = gA + gB
    C_int = [[sum(Ai[i][k] * Bi[j][k] for k in range(K)) for j in range(N)] for i in range(M)]

    # Independently verify RNS/CRT identity on (0,0) entry for bits=62 and bits=84
    plan62 = verify_rns_plan_math(62, int(gw["rns_bits62"]["n_mod"]))
    plan84 = verify_rns_plan_math(84, int(gw["rns_bits84"]["n_mod"]))

    # Spot-check CRT reconstruction on C_int[0][0] modulo first 18 coprime moduli
    mod18: list[int] = []
    for cand in range(256, 1, -1):
        if all(math.gcd(cand, q) == 1 for q in mod18):
            mod18.append(cand)
            if len(mod18) == plan62["n_mod"]:
                break
    P18 = 1
    for p in mod18:
        P18 *= p
    z00 = C_int[0][0]
    must(abs(z00) * 512 < P18, "C_int[0][0] outside 9-bit redundant CRT range")
    recon = 0
    for p in mod18:
        r_p = z00 % p
        cof = P18 // p
        recon = (recon + r_p * cof * pow(cof, -1, p)) % P18
    if recon * 2 >= P18:
        recon -= P18
    must(recon == z00, f"independent CRT reconstruction failed: {recon} != {z00}")

    checked_methods: dict[str, dict] = {}
    for key, has_lo in (
        ("rns_bits62", True),
        ("rns_bits84", True),
        ("two_pass_dd", True),
        ("naive_fp64_higham", False),
    ):
        blk = gw[key]
        if "fault_word" in blk:
            must(int(blk["fault_word"]) == 0, f"{key}: fault_word != 0")
        hd = decode_matrix_dyadic(blk["hi_hex"])
        ld = decode_matrix_dyadic(blk["lo_hex"]) if has_lo else [[(0, 0)] * N for _ in range(M)]
        rd = decode_matrix_dyadic(blk["rad_hex"])
        g_all = max(gP, -min_exp_of([hd, ld, rd]))
        lift_c = g_all - gP
        for i in range(M):
            for j in range(N):
                c_scaled = C_int[i][j] << lift_c
                m_scaled = dyadic_to_int(hd[i][j], g_all) + dyadic_to_int(ld[i][j], g_all)
                r_scaled = dyadic_to_int(rd[i][j], g_all)
                must(r_scaled >= 0, f"{key}: negative radius at ({i},{j})")
                must(abs(c_scaled - m_scaled) <= r_scaled, f"{key}: pure-int containment failed at ({i},{j})")
        checked_methods[key] = {"entries_verified": M * N, "common_grid_bits": g_all, "contained": True}

    return {
        "methods": checked_methods,
        "rns_plan_62": plan62,
        "rns_plan_84": plan84,
        "crt_spotcheck_exact": True,
    }


# ---------------------------------------------------------------------------
# Path 2: Pure-Int Front Dominance + Faddeev-LeVerrier + Descartes Inertia
# ---------------------------------------------------------------------------

def matmul_int(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    n = len(A)
    return [[sum(A[i][t] * B[t][j] for t in range(n)) for j in range(n)] for i in range(n)]


def faddeev_leverrier_charpoly_int(A: list[list[int]]) -> list[int]:
    """
    Exact integer Faddeev-LeVerrier returning coefficients [c_n, c_{n-1}, ..., c_0]
    of p(x) = det(x I - A) = x^n + c_{n-1} x^{n-1} + ... + c_0,
    with strict exact-divisibility check and exact Cayley-Hamilton p(A) == 0 check!
    """
    n = len(A)
    # B_1 = A, c_{n-1} = -tr(B_1)
    coeffs = [1]
    B = [row[:] for row in A]
    for step in range(1, n + 1):
        tr = sum(B[i][i] for i in range(n))
        must(tr % step == 0, f"Faddeev-LeVerrier trace not divisible by step={step}")
        ck = -(tr // step)
        coeffs.append(ck)
        if step < n:
            # B_{step+1} = A * (B_step + ck * I)
            shifted = [row[:] for row in B]
            for i in range(n):
                shifted[i][i] += ck
            B = matmul_int(A, shifted)
        else:
            # Final Cayley-Hamilton residual: B_n + c_0 I must be identically 0!
            for i in range(n):
                for j in range(n):
                    val = B[i][j] + (ck if i == j else 0)
                    must(val == 0, f"Cayley-Hamilton failed at ({i},{j}): residual={val}")
    return coeffs


def descartes_sign_changes(poly: list[int]) -> int:
    nz = [c for c in poly if c != 0]
    changes = 0
    for a, b in zip(nz, nz[1:]):
        if (a > 0 and b < 0) or (a < 0 and b > 0):
            changes += 1
    return changes


def verify_tree_schur_faddeev(tw: dict) -> dict:
    n_global = int(tw["global_n"])
    fronts = tw["fronts"]
    leaves = tw["leaf_blocks"]
    total_neg = 0

    # Pure scaled-integer Gershgorin dominance check on every front + root assembly telescoping
    child_unscaled_dyadic = []
    for idx, fr in enumerate(fronts):
        n = int(fr["n"])
        k = int(fr["k"])
        neg = set(int(c) for c in fr["neg"])
        expo = [int(e) for e in fr["expo"]]
        Mh = decode_matrix_dyadic(fr["M_orig_hi_hex"])
        Ml = decode_matrix_dyadic(fr["M_orig_lo_hex"])
        Fh = decode_matrix_dyadic(fr["F_hi_hex"])
        Fl = decode_matrix_dyadic(fr["F_lo_hex"])
        Sh = decode_matrix_dyadic(fr["S_scaled_hi_hex"])
        Sl = decode_matrix_dyadic(fr["S_scaled_lo_hex"])
        Suh = decode_matrix_dyadic(fr["S_unscaled_hi_hex"])
        Sul = decode_matrix_dyadic(fr["S_unscaled_lo_hex"])
        n2 = n - k

        # Verify S_unscaled == diag(2^expo[k:]) * S_scaled * diag(2^expo[k:]) on exact integer grid
        if n2 > 0:
            S_sc_shifted_h = [[(Sh[i][j][0], Sh[i][j][1] + expo[k + i] + expo[k + j]) for j in range(n2)] for i in range(n2)]
            S_sc_shifted_l = [[(Sl[i][j][0], Sl[i][j][1] + expo[k + i] + expo[k + j]) for j in range(n2)] for i in range(n2)]
            gS = -min_exp_of([S_sc_shifted_h, S_sc_shifted_l, Suh, Sul])
            for i in range(n2):
                for j in range(n2):
                    lhs = dyadic_to_int(Suh[i][j], gS) + dyadic_to_int(Sul[i][j], gS)
                    rhs = dyadic_to_int(S_sc_shifted_h[i][j], gS) + dyadic_to_int(S_sc_shifted_l[i][j], gS)
                    must(lhs == rhs, f"front {idx}: S_unscaled != 2^e S_scaled 2^e at ({i},{j})")

        if idx < 2:
            child_unscaled_dyadic.append((fr["ids"][k:], Suh, Sul))
        else:
            # Verify root assembly PSD dominance: (child S_unscaled + root leaf) - root M_orig >= 0 in pure int!
            root_ids = fr["ids"]
            pos_map = {gid: p for p, gid in enumerate(root_ids)}
            r_leaf = leaves[2]
            r_leaf_d = decode_matrix_dyadic(r_leaf["M_hex"])
            gAsm = -min_exp_of([Mh, Ml, r_leaf_d] + [x for _, a, b in child_unscaled_dyadic for x in (a, b)])
            D_asm = [[-(dyadic_to_int(Mh[i][j], gAsm) + dyadic_to_int(Ml[i][j], gAsm)) for j in range(n)] for i in range(n)]
            for kept_ids, ah, al in child_unscaled_dyadic:
                for a, ga in enumerate(kept_ids):
                    for b, gb in enumerate(kept_ids):
                        D_asm[pos_map[ga]][pos_map[gb]] += dyadic_to_int(ah[a][b], gAsm) + dyadic_to_int(al[a][b], gAsm)
            for a, ga in enumerate(r_leaf["ids"]):
                for b, gb in enumerate(r_leaf["ids"]):
                    D_asm[pos_map[ga]][pos_map[gb]] += dyadic_to_int(r_leaf_d[a][b], gAsm)
            for i in range(n):
                off_a = sum(abs(D_asm[i][j]) for j in range(n) if j != i)
                must(D_asm[i][i] - off_a >= 0, f"root assembly pure-int PSD dominance failed at row {i}")

        # Apply exact exponent shifts to M_orig -> M_sc
        M_sc_h = [[(Mh[i][j][0], Mh[i][j][1] - expo[i] - expo[j]) for j in range(n)] for i in range(n)]
        M_sc_l = [[(Ml[i][j][0], Ml[i][j][1] - expo[i] - expo[j]) for j in range(n)] for i in range(n)]

        gF = -min_exp_of([Fh, Fl])
        gAll = max(2 * gF, -min_exp_of([M_sc_h, M_sc_l, Sh, Sl]))
        liftF = gAll - 2 * gF

        Fi = [[dyadic_to_int(Fh[i][j], gF) + dyadic_to_int(Fl[i][j], gF) for j in range(k)] for i in range(n)]
        Si = [[dyadic_to_int(Sh[i][j], gAll) + dyadic_to_int(Sl[i][j], gAll) for j in range(n2)] for i in range(n2)]
        Mi = [[dyadic_to_int(M_sc_h[i][j], gAll) + dyadic_to_int(M_sc_l[i][j], gAll) for j in range(n)] for i in range(n)]

        D = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                p_ij = 0
                for col in range(k):
                    t = Fi[i][col] * Fi[j][col]
                    p_ij += (-t if col in neg else t)
                val = Mi[i][j] - (p_ij << liftF)
                if i >= k and j >= k:
                    val -= Si[i - k][j - k]
                D[i][j] = val

        for i in range(n):
            off = sum(abs(D[i][j]) for j in range(n) if j != i)
            margin = D[i][i] - off
            if i < k:
                must(margin > 0, f"front {idx} row {i}: pure-int pivot margin {margin} <= 0")
            else:
                must(margin >= 0, f"front {idx} row {i}: pure-int trailing margin {margin} < 0")
        total_neg += len(neg)

    must(total_neg == int(tw["total_n_neg"]), "front n_neg sum mismatch")

    # Assemble global matrix in pure integer grid & run Faddeev-LeVerrier + Descartes!
    leaf_dyadics = [(lb["ids"], decode_matrix_dyadic(lb["M_hex"])) for lb in leaves]
    gG = -min_exp_of([m for _, m in leaf_dyadics])
    G_int = [[0] * n_global for _ in range(n_global)]
    for ids, dm in leaf_dyadics:
        for a, ga in enumerate(ids):
            for b, gb in enumerate(ids):
                G_int[ga][gb] += dyadic_to_int(dm[a][b], gG)
    for i in range(n_global):
        for j in range(i + 1, n_global):
            must(G_int[i][j] == G_int[j][i], "assembled global matrix not symmetric")

    charpoly = faddeev_leverrier_charpoly_int(G_int)
    must(charpoly[-1] != 0, "global matrix has zero eigenvalue (det == 0)")
    # For real symmetric matrices, ALL eigenvalues are real -> Descartes count is EXACT!
    n_pos_descartes = descartes_sign_changes(charpoly)
    # p(-x) flips signs of odd-degree coefficients relative to leading degree n_global
    p_neg_x = [c if (deg % 2 == 0) else -c for deg, c in enumerate(reversed(charpoly))]
    p_neg_x.reverse()
    n_neg_descartes = descartes_sign_changes(p_neg_x)
    must(n_pos_descartes + n_neg_descartes == n_global,
         f"Descartes root count {n_pos_descartes}+{n_neg_descartes} != {n_global}")
    must(n_neg_descartes == total_neg,
         f"Faddeev-Descartes n_neg={n_neg_descartes} != GPU tree n_neg={total_neg}")

    return {
        "global_n": n_global,
        "global_grid_bits": gG,
        "cayley_hamilton_zero": True,
        "faddeev_descartes_inertia": [n_pos_descartes, n_neg_descartes, 0],
        "gpu_tree_total_n_neg": total_neg,
        "exact_inertia_match": True,
    }


# ---------------------------------------------------------------------------
# Path 3: Exact Bivariate Bernstein Control-Point Cell Positivity + Scanline Tile
# ---------------------------------------------------------------------------

def dyadic_to_frac(pair: tuple[int, int]) -> Fraction:
    m, e = pair
    if m == 0:
        return Fraction(0)
    return Fraction(m << e, 1) if e >= 0 else Fraction(m, 1 << (-e))


def bernstein_minmax_2d(
    c0: Fraction, cr: Fraction, cz: Fraction, cq: Fraction,
    r0: Fraction, r1: Fraction, z0: Fraction, z1: Fraction,
) -> tuple[Fraction, Fraction]:
    """
    Exact bivariate Bernstein control points on [r0, r1] x [z0, z1] (degree 2 in r, degree 1 in z):
      1   -> (1, 1, 1)
      r   -> (r0, (r0 + r1)/2, r1)
      r^2 -> (r0^2, r0*r1, r1^2)
      z   -> (z0, z1)
    By the convex hull property of Bernstein polynomials, the exact range on [r0, r1] x [z0, z1]
    is contained inside [min(control_pts), max(control_pts)]!
    """
    r_ctrl = (r0, (r0 + r1) / 2, r1)
    r2_ctrl = (r0 * r0, r0 * r1, r1 * r1)
    z_ctrl = (z0, z1)
    pts = [
        c0 + cr * r_ctrl[a] + cz * z_ctrl[b] + cq * r2_ctrl[a]
        for a in range(3)
        for b in range(2)
    ]
    return (min(pts), max(pts))


def verify_cell_prune_bernstein(cw: dict) -> dict:
    must(cw["all_certified_pos"] is True, "cell pruner did not certify full domain")
    root = [dyadic_to_frac(decode_hex_dyadic(x)) for x in cw["root_box_hex"]]
    defect = dyadic_to_frac(decode_hex_dyadic(cw["defect_margin_hex"]))
    coeffs = [[dyadic_to_frac(decode_hex_dyadic(x)) for x in row] for row in cw["coeffs_hex"]]
    cells = [[dyadic_to_frac(decode_hex_dyadic(x)) for x in row] for row in cw["cells_hex"]]

    # Independent 2D scanline tiling verification on sorted unique x-coordinates!
    xs = sorted({root[0], root[1]} | {c[0] for c in cells} | {c[1] for c in cells})
    must(xs[0] == root[0] and xs[-1] == root[1], "scanline x-span mismatch")
    for xa, xb in zip(xs[:-1], xs[1:]):
        strips = sorted((c[2], c[3]) for c in cells if c[0] <= xa and xb <= c[1])
        must(len(strips) > 0, f"uncovered vertical strip [{xa}, {xb}]")
        cur = root[2]
        for za, zb in strips:
            must(za == cur, f"gap or overlap at strip [{xa},{xb}]: expected z={cur}, got {za}")
            cur = zb
        must(cur == root[3], f"strip [{xa},{xb}] stopped at z={cur} != {root[3]}")

    # Bernstein convex-hull verification of 1x1, 2x2, 3x3 minors on every cell
    def rng_sub(a, b):
        return (a[0] - b[1], a[1] - b[0])

    def rng_add(a, b):
        return (a[0] + b[0], a[1] + b[1])

    def rng_mul(a, b):
        ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
        return (min(ps), max(ps))

    def rng_sq(a):
        if a[0] <= 0 <= a[1]:
            return (Fraction(0), max(a[0] * a[0], a[1] * a[1]))
        return (min(a[0] * a[0], a[1] * a[1]), max(a[0] * a[0], a[1] * a[1]))

    for idx, (r0, r1, z0, z1) in enumerate(cells):
        d1 = bernstein_minmax_2d(coeffs[0][0] - defect, coeffs[0][1], coeffs[0][2], coeffs[0][3], r0, r1, z0, z1)
        d2 = bernstein_minmax_2d(coeffs[1][0] - defect, coeffs[1][1], coeffs[1][2], coeffs[1][3], r0, r1, z0, z1)
        d3 = bernstein_minmax_2d(coeffs[2][0] - defect, coeffs[2][1], coeffs[2][2], coeffs[2][3], r0, r1, z0, z1)
        e12 = bernstein_minmax_2d(coeffs[3][0], coeffs[3][1], coeffs[3][2], coeffs[3][3], r0, r1, z0, z1)
        e13 = bernstein_minmax_2d(coeffs[4][0], coeffs[4][1], coeffs[4][2], coeffs[4][3], r0, r1, z0, z1)
        e23 = bernstein_minmax_2d(coeffs[5][0], coeffs[5][1], coeffs[5][2], coeffs[5][3], r0, r1, z0, z1)

        m2 = rng_sub(rng_mul(d1, d2), rng_sq(e12))
        m3 = rng_sub(
            rng_sub(
                rng_sub(
                    rng_add(rng_mul(rng_mul(d1, d2), d3), rng_mul((Fraction(2), Fraction(2)), rng_mul(rng_mul(e12, e13), e23))),
                    rng_mul(d1, rng_sq(e23)),
                ),
                rng_mul(d2, rng_sq(e13)),
            ),
            rng_mul(d3, rng_sq(e12)),
        )
        must(d1[0] > 0 and m2[0] > 0 and m3[0] > 0, f"Bernstein minor check failed at cell {idx}")

    return {
        "n_cells_verified": len(cells),
        "scanline_exact_tiling": True,
        "bernstein_minors_positive": True,
    }


def verify_source_and_controls(doc: dict, src_dir: str | None) -> dict:
    must(doc["power_methodology"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "invalid power_methodology")
    must(int(doc["nvml_telemetry"]["teardown_vram_allocated_bytes"]) == 0, "VRAM leak detected")
    must(doc["all_negative_controls_caught"] is True, "negative controls not all caught")
    controls = doc["adversarial_negative_controls"]
    must(len(controls) == 5 and all(c["caught"] is True for c in controls), "expected 5/5 caught negative controls")

    source_audit: dict[str, object] = {
        "source_153_sha256": None,
        "source_153_match": None,
        "source_153_status": "SKIPPED_NO_UPSTREAM_DIR",
    }
    if src_dir is not None:
        digests: list[str] = []
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fn in files:
                h = hashlib.sha256()
                with open(os.path.join(root, fn), "rb") as fp:
                    data = fp.read()
                h.update(data)
                digests.append(h.hexdigest())
        must(len(digests) == 153, f"expected 153 nsorbit files, got {len(digests)}")
        digests.sort()
        got = hashlib.sha256(("\n".join(digests) + "\n").encode("utf-8")).hexdigest()
        must(got == TARGET_SOURCE_DIGEST, f"source digest mismatch: {got}")
        source_audit = {
            "source_153_sha256": got,
            "source_153_match": True,
            "source_153_status": "PASS",
        }
    return {"controls_caught": 5, "vram_teardown_bytes": 0, **source_audit}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    receipt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RTX3080_SM86_BENCHMARK_RECEIPT.json")
    src_dir = None
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--receipt" and idx + 1 < len(argv):
            receipt_path = argv[idx + 1]
            idx += 2
        elif argv[idx] == "--upstream-dir" and idx + 1 < len(argv):
            src_dir = argv[idx + 1]
            idx += 2
        else:
            raise IndependentAuditFailure(f"unknown argument: {argv[idx]}")

    with open(receipt_path, "rb") as fp:
        blob = fp.read()
    doc = json.loads(blob.decode("utf-8"))

    report = {
        "verifier": "verify_nsorbit_kernels_independent_zero_shared_code",
        "receipt_sha256": hashlib.sha256(blob).hexdigest(),
        "pure_int_gemm": verify_gemm_pure_int(doc["gemm_exact_witness"]),
        "faddeev_descartes_tree": verify_tree_schur_faddeev(doc["tree_schur_inertia_witness"]),
        "bernstein_scanline_cells": verify_cell_prune_bernstein(doc["cell_prune_witness"]),
        "controls_and_source": verify_source_and_controls(doc, src_dir),
        "verdict": "PASS",
        "verdict_scope": "RECEIPT_AND_EXACT_MATH",
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
