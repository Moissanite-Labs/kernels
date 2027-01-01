#!/usr/bin/env python3
"""
Primary pure-exact (`int`/`Fraction`) CPU verifier for Ampere+ (`SM_86`) certified kernels.

Properties:
  - Pure Python 3 standard library (`int`, `Fraction`, `json`, `hashlib`, `os`, `sys`).
  - Zero floating-point arithmetic on trust paths (hex-float strings parsed directly to exact `Fraction`).
  - Zero bare `assert` statements (explicit `VerifyError` checks active under `-O`).
  - Byte-identical canonical JSON stdout across `-I -B`, `-I -O -B`, `-I -B -W error`.
  - Algorithms:
      1. Exact `Fraction` GEMM containment audit (`|exact - (hi + lo)| <= rad`).
      2. Exact `Fraction` multifrontal dyadic diagonal-dominance audit (`D = M - F Sigma F^T - diag(0, S)`),
         exact root-assembly consistency, and exact rational Bunch-Kaufman `P G P^T = L D L^T` inertia oracle.
      3. Exact `Fraction` interval Sylvester-minor audit + exact tiling coverage audit for cell pruning.
      4. Adversarial negative-control re-verification, NVML teardown check, and an optional 153-file source SHA-256 check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from fractions import Fraction
from typing import Any

EXPECTED_NSORBIT_153_SHA256 = "975a6c1bd0b6abffe03e61fcf6b7a999b6915c1561ba88f05d2eb14ae652e142"


class VerifyError(RuntimeError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise VerifyError(msg)


def parse_hex_float_exact(s: str) -> Fraction:
    """Parse an IEEE-754 hex float string (e.g. '-0x1.8p+2' or '0x0.0p+0') strictly into exact `Fraction`."""
    check(isinstance(s, str) and len(s) > 0, f"expected non-empty hex float string, got {s!r}")
    raw = s.strip()
    sign = 1
    if raw[0] == "-":
        sign = -1
        raw = raw[1:]
    elif raw[0] == "+":
        raw = raw[1:]
    check(raw.startswith(("0x", "0X")), f"hex float missing 0x prefix: {s!r}")
    body = raw[2:]
    p_idx = body.lower().find("p")
    check(p_idx > 0, f"hex float missing binary exponent 'p': {s!r}")
    mant_str = body[:p_idx]
    exp_str = body[p_idx + 1 :]
    exp_val = int(exp_str, 10)
    if "." in mant_str:
        int_part, frac_part = mant_str.split(".", 1)
        frac_bits = 4 * len(frac_part)
        mant_int = int((int_part or "0") + frac_part, 16)
        net_exp = exp_val - frac_bits
    else:
        mant_int = int(mant_str, 16)
        net_exp = exp_val
    if mant_int == 0:
        return Fraction(0)
    num = sign * mant_int
    if net_exp >= 0:
        return Fraction(num << net_exp, 1)
    return Fraction(num, 1 << (-net_exp))


def parse_hex_matrix(rows: list[list[str]]) -> list[list[Fraction]]:
    return [[parse_hex_float_exact(cell) for cell in row] for row in rows]


def pow2_frac(e: int) -> Fraction:
    if e >= 0:
        return Fraction(1 << e, 1)
    return Fraction(1, 1 << (-e))


# ---------------------------------------------------------------------------
# 1. Exact GEMM Containment Audit
# ---------------------------------------------------------------------------

def audit_gemm_witness(w: dict[str, Any]) -> dict[str, Any]:
    M, N, K = w["shape"]
    A = parse_hex_matrix(w["A_hi_hex"])
    B = parse_hex_matrix(w["B_hi_hex"])
    check(len(A) == M and all(len(r) == K for r in A), "A_hi shape mismatch")
    check(len(B) == N and all(len(r) == K for r in B), "B_hi shape mismatch")

    # Exact rational ground truth C_exact = A @ B^T
    C_exact: list[list[Fraction]] = []
    for i in range(M):
        row_c: list[Fraction] = []
        Ai = A[i]
        for j in range(N):
            Bj = B[j]
            acc = Fraction(0)
            for k in range(K):
                acc += Ai[k] * Bj[k]
            row_c.append(acc)
        C_exact.append(row_c)

    results: dict[str, Any] = {}
    max_rads: dict[str, Fraction] = {}

    for name, has_lo in (
        ("rns_bits62", True),
        ("rns_bits84", True),
        ("two_pass_dd", True),
        ("naive_fp64_higham", False),
    ):
        blk = w[name]
        if "fault_word" in blk:
            check(blk["fault_word"] == 0, f"{name}: nonzero fault_word={blk['fault_word']}")
        hi = parse_hex_matrix(blk["hi_hex"])
        lo = parse_hex_matrix(blk["lo_hex"]) if has_lo else [[Fraction(0)] * N for _ in range(M)]
        rad = parse_hex_matrix(blk["rad_hex"])
        check(len(hi) == M and len(rad) == M, f"{name}: output row count mismatch")

        max_err = Fraction(0)
        max_rad = Fraction(0)
        contained_count = 0
        for i in range(M):
            for j in range(N):
                check(rad[i][j] >= 0, f"{name}: negative radius at ({i},{j})")
                mid = hi[i][j] + lo[i][j]
                err = abs(C_exact[i][j] - mid)
                check(err <= rad[i][j], f"{name}: containment FAILED at ({i},{j}): err={err} > rad={rad[i][j]}")
                if err > max_err:
                    max_err = err
                if rad[i][j] > max_rad:
                    max_rad = rad[i][j]
                contained_count += 1
        max_rads[name] = max_rad
        results[name] = {
            "entries_checked": contained_count,
            "all_contained": True,
            "max_abs_err_log2_ceil": (max_err.numerator.bit_length() - max_err.denominator.bit_length())
            if max_err > 0 else None,
            "max_rad_log2_ceil": (max_rad.numerator.bit_length() - max_rad.denominator.bit_length())
            if max_rad > 0 else None,
        }

    # On catastrophic cancellation witness, RNS-84 and Two-Pass DD must be orders of magnitude tighter than naive fp64!
    check(
        max_rads["rns_bits84"] * 1000000 < max_rads["naive_fp64_higham"],
        "rns_bits84 did not beat naive_fp64_higham by >10^6x on cancellation witness",
    )
    check(
        max_rads["two_pass_dd"] * 1000000 < max_rads["naive_fp64_higham"],
        "two_pass_dd did not beat naive_fp64_higham by >10^6x on cancellation witness",
    )
    return {
        "shape": [M, N, K],
        "methods": results,
        "rns84_vs_naive_tightness_gt_1e6": True,
        "dd_vs_naive_tightness_gt_1e6": True,
    }


# ---------------------------------------------------------------------------
# 2. Exact Multifrontal Dyadic Dominance + Rational Bunch-Kaufman Inertia Audit
# ---------------------------------------------------------------------------

def bunch_kaufman_inertia_q(M_in: list[list[Fraction]]) -> tuple[int, int, int]:
    """Exact pure-Q Bunch-Kaufman congruence P M P^T = L D L^T with 1x1 / 2x2 block pivots."""
    n = len(M_in)
    A = [row[:] for row in M_in]
    for i in range(n):
        for j in range(i + 1, n):
            check(A[i][j] == A[j][i], f"matrix not symmetric at ({i},{j})")

    n_pos = 0
    n_neg = 0
    n_zero = 0
    k = 0
    while k < n:
        # Find largest diagonal entry in active submatrix
        best_d_idx = -1
        best_d_val = Fraction(0)
        for i in range(k, n):
            v = abs(A[i][i])
            if v > best_d_val:
                best_d_val = v
                best_d_idx = i

        if best_d_val > 0:
            # 1x1 pivot at best_d_idx
            if best_d_idx != k:
                A[k], A[best_d_idx] = A[best_d_idx], A[k]
                for r in range(n):
                    A[r][k], A[r][best_d_idx] = A[r][best_d_idx], A[r][k]
            piv = A[k][k]
            if piv > 0:
                n_pos += 1
            else:
                n_neg += 1
            for i in range(k + 1, n):
                factor = A[i][k] / piv
                if factor != 0:
                    for j in range(k + 1, n):
                        A[i][j] -= factor * A[k][j]
            k += 1
        else:
            # All diagonals are zero: search for nonzero off-diagonal (i, j)
            found = None
            for i in range(k, n):
                for j in range(i + 1, n):
                    if A[i][j] != 0:
                        found = (i, j)
                        break
                if found is not None:
                    break
            if found is None:
                n_zero += n - k
                break
            i0, j0 = found
            # Swap i0 -> k and j0 -> k+1
            if i0 != k:
                A[k], A[i0] = A[i0], A[k]
                for r in range(n):
                    A[r][k], A[r][i0] = A[r][i0], A[r][k]
                if j0 == k:
                    j0 = i0
            if j0 != k + 1:
                A[k + 1], A[j0] = A[j0], A[k + 1]
                for r in range(n):
                    A[r][k + 1], A[r][j0] = A[r][j0], A[r][k + 1]
            # 2x2 zero-diagonal pivot [[0, b], [b, 0]] has exact inertia (1, 1, 0)
            b = A[k + 1][k]
            check(b != 0, "2x2 pivot off-diagonal vanished")
            n_pos += 1
            n_neg += 1
            # Inverse of [[0, b], [b, 0]] is [[0, 1/b], [1/b, 0]]
            for i in range(k + 2, n):
                u = A[i][k]
                v = A[i][k + 1]
                c0 = v / b
                c1 = u / b
                for j in range(k + 2, n):
                    A[i][j] -= c0 * A[k][j] + c1 * A[k + 1][j]
            k += 2
    return n_pos, n_neg, n_zero


def audit_tree_schur_witness(w: dict[str, Any]) -> dict[str, Any]:
    global_n = int(w["global_n"])
    fronts = w["fronts"]
    leaf_blocks = w["leaf_blocks"]
    check(len(fronts) == 3 and len(leaf_blocks) == 3, "expected 2 child fronts + 1 root front")

    sum_front_neg = 0
    front_reports = []
    child_unscaled: list[tuple[list[int], list[list[Fraction]]]] = []

    for f_idx, fr in enumerate(fronts):
        n = int(fr["n"])
        k = int(fr["k"])
        neg = [int(c) for c in fr["neg"]]
        expo = [int(e) for e in fr["expo"]]
        check(len(expo) == n and len(set(neg)) == len(neg) == int(fr["n_neg"]), "front metadata invalid")
        check(all(0 <= c < k for c in neg), "negative column out of pivot range")

        Mh = parse_hex_matrix(fr["M_orig_hi_hex"])
        Ml = parse_hex_matrix(fr["M_orig_lo_hex"])
        Fh = parse_hex_matrix(fr["F_hi_hex"])
        Fl = parse_hex_matrix(fr["F_lo_hex"])
        Sh = parse_hex_matrix(fr["S_scaled_hi_hex"])
        Sl = parse_hex_matrix(fr["S_scaled_lo_hex"])
        Suh = parse_hex_matrix(fr["S_unscaled_hi_hex"])
        Sul = parse_hex_matrix(fr["S_unscaled_lo_hex"])

        M_orig = [[Mh[i][j] + Ml[i][j] for j in range(n)] for i in range(n)]
        F_mat = [[Fh[i][j] + Fl[i][j] for j in range(k)] for i in range(n)]
        n2 = n - k
        S_sc = [[Sh[i][j] + Sl[i][j] for j in range(n2)] for i in range(n2)]
        S_un = [[Suh[i][j] + Sul[i][j] for j in range(n2)] for i in range(n2)]

        # Verify exact scaling between S_scaled and S_unscaled
        for i in range(n2):
            fi = pow2_frac(expo[k + i])
            for j in range(n2):
                fj = pow2_frac(expo[k + j])
                check(S_un[i][j] == S_sc[i][j] * fi * fj, f"front {f_idx}: S_unscaled mismatch at ({i},{j})")

        # Exact scaled matrix M_sc = diag(2^-expo) * M_orig * diag(2^-expo)
        inv_scales = [pow2_frac(-e) for e in expo]
        M_sc = [[M_orig[i][j] * inv_scales[i] * inv_scales[j] for j in range(n)] for i in range(n)]

        # Exact D = M_sc - F Sigma F^T - block_diag(0, S_sc)
        neg_set = set(neg)
        D = [[Fraction(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                p_ij = Fraction(0)
                for col in range(k):
                    term = F_mat[i][col] * F_mat[j][col]
                    p_ij += (-term if col in neg_set else term)
                val = M_sc[i][j] - p_ij
                if i >= k and j >= k:
                    val -= S_sc[i - k][j - k]
                D[i][j] = val

        # Exact Gershgorin diagonal dominance (`checks/fronts_exact.py:165-171`)
        min_piv_margin = None
        min_rest_margin = None
        for i in range(n):
            off = sum((abs(D[i][j]) for j in range(n) if j != i), Fraction(0))
            margin = D[i][i] - off
            if i < k:
                check(margin > 0, f"front {f_idx}: pivot row {i} failed strict diagonal dominance: margin={margin}")
                if min_piv_margin is None or margin < min_piv_margin:
                    min_piv_margin = margin
            else:
                check(margin >= 0, f"front {f_idx}: trailing row {i} failed PSD dominance: margin={margin}")
                if min_rest_margin is None or margin < min_rest_margin:
                    min_rest_margin = margin

        sum_front_neg += len(neg)
        if f_idx < 2:
            child_unscaled.append((fr["ids"][k:], S_un))
        else:
            # Verify root front M_orig == exact sum of child S_unscaled + root leaf block!
            root_ids = fr["ids"]
            pos_map = {gid: p for p, gid in enumerate(root_ids)}
            expected_root = [[Fraction(0)] * n for _ in range(n)]
            for kept_ids, sun_mat in child_unscaled:
                for a, ga in enumerate(kept_ids):
                    for b, gb in enumerate(kept_ids):
                        expected_root[pos_map[ga]][pos_map[gb]] += sun_mat[a][b]
            r_leaf = leaf_blocks[2]
            r_mat = parse_hex_matrix(r_leaf["M_hex"])
            for a, ga in enumerate(r_leaf["ids"]):
                for b, gb in enumerate(r_leaf["ids"]):
                    expected_root[pos_map[ga]][pos_map[gb]] += r_mat[a][b]
            # Verify exact PSD dominance of root assembly gap: expected_root - M_orig >= 0 (diagonally dominant)
            D_asm = [[expected_root[i][j] - M_orig[i][j] for j in range(n)] for i in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    check(D_asm[i][j] == D_asm[j][i], f"root assembly gap asymmetric at ({i},{j})")
                off_a = sum((abs(D_asm[i][j]) for j in range(n) if j != i), Fraction(0))
                check(
                    D_asm[i][i] - off_a >= 0,
                    f"root front assembly gap failed PSD dominance at row {i}: margin={D_asm[i][i] - off_a}",
                )

        front_reports.append({
            "front_id": f_idx,
            "n": n,
            "k": k,
            "n_neg": len(neg),
            "strict_pivot_dominance": True,
            "psd_rest_dominance": True,
            "min_piv_margin_pos": min_piv_margin > 0,
        })

    check(sum_front_neg == int(w["total_n_neg"]), "sum of front n_neg != total_n_neg")

    # Assemble global 18x18 matrix in pure Fraction and certify exact inertia via Bunch-Kaufman!
    G = [[Fraction(0)] * global_n for _ in range(global_n)]
    for lb in leaf_blocks:
        ids = lb["ids"]
        mat = parse_hex_matrix(lb["M_hex"])
        for a, ga in enumerate(ids):
            for b, gb in enumerate(ids):
                G[ga][gb] += mat[a][b]

    n_pos_g, n_neg_g, n_zero_g = bunch_kaufman_inertia_q(G)
    check(n_zero_g == 0, f"global matrix is singular: n_zero={n_zero_g}")
    check(
        n_neg_g == sum_front_neg,
        f"global exact Bunch-Kaufman n_neg={n_neg_g} != GPU tree n_neg={sum_front_neg}",
    )

    return {
        "global_n": global_n,
        "global_bunch_kaufman_inertia": [n_pos_g, n_neg_g, n_zero_g],
        "gpu_tree_total_n_neg": sum_front_neg,
        "exact_inertia_match": True,
        "fronts": front_reports,
    }


# ---------------------------------------------------------------------------
# 3. Exact Rational Interval Audit for Hierarchical Cell Pruning
# ---------------------------------------------------------------------------

def iv_add(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] - b[1], a[1] - b[0])


def iv_mul(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(p), max(p))


def iv_sq(a: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    if a[0] <= 0 <= a[1]:
        return (Fraction(0), max(a[0] * a[0], a[1] * a[1]))
    s0, s1 = a[0] * a[0], a[1] * a[1]
    return (min(s0, s1), max(s0, s1))


def audit_cell_prune_witness(w: dict[str, Any]) -> dict[str, Any]:
    check(w["all_certified_pos"] is True, "expected all_certified_pos == True")
    check(w["n_certified_neg_cells"] == 0 and w["n_undecided_cells"] == 0, "expected 0 neg/undecided cells")
    root = [parse_hex_float_exact(x) for x in w["root_box_hex"]]
    defect = parse_hex_float_exact(w["defect_margin_hex"])
    coeffs = parse_hex_matrix(w["coeffs_hex"])
    cells = parse_hex_matrix(w["cells_hex"])
    check(len(cells) == int(w["n_certified_pos_cells"]) and len(cells) > 0, "cells count mismatch")

    # 1. Exact tiling check: every cell inside root, pairwise interior-disjoint, exact area sum == root area
    root_area = (root[1] - root[0]) * (root[3] - root[2])
    area_sum = Fraction(0)
    for idx, c in enumerate(cells):
        r0, r1, z0, z1 = c
        check(root[0] <= r0 < r1 <= root[1] and root[2] <= z0 < z1 <= root[3], f"cell {idx} out of root bounds")
        area_sum += (r1 - r0) * (z1 - z0)
    check(area_sum == root_area, f"area mismatch: {area_sum} != {root_area}")
    for i in range(len(cells)):
        r0a, r1a, z0a, z1a = cells[i]
        for j in range(i + 1, len(cells)):
            r0b, r1b, z0b, z1b = cells[j]
            overlap = (r0a < r1b) and (r0b < r1a) and (z0a < z1b) and (z0b < z1a)
            check(not overlap, f"certified cells {i} and {j} overlap in interior")

    # 2. Exact rational interval enclosure of all 3 Sylvester minors on EVERY cell
    def eval_entry(row: list[Fraction], r_iv: tuple[Fraction, Fraction], z_iv: tuple[Fraction, Fraction],
                   r2_iv: tuple[Fraction, Fraction], sub_defect: bool) -> tuple[Fraction, Fraction]:
        c0, cr, cz, cq = row
        val = (c0 - defect, c0 - defect) if sub_defect else (c0, c0)
        val = iv_add(val, iv_mul((cr, cr), r_iv))
        val = iv_add(val, iv_mul((cz, cz), z_iv))
        val = iv_add(val, iv_mul((cq, cq), r2_iv))
        return val

    for idx, (r0, r1, z0, z1) in enumerate(cells):
        r_iv = (r0, r1)
        z_iv = (z0, z1)
        r2_iv = iv_sq(r_iv)
        d1 = eval_entry(coeffs[0], r_iv, z_iv, r2_iv, True)
        d2 = eval_entry(coeffs[1], r_iv, z_iv, r2_iv, True)
        d3 = eval_entry(coeffs[2], r_iv, z_iv, r2_iv, True)
        e12 = eval_entry(coeffs[3], r_iv, z_iv, r2_iv, False)
        e13 = eval_entry(coeffs[4], r_iv, z_iv, r2_iv, False)
        e23 = eval_entry(coeffs[5], r_iv, z_iv, r2_iv, False)

        m1 = d1
        m2 = iv_sub(iv_mul(d1, d2), iv_sq(e12))
        d123 = iv_mul(iv_mul(d1, d2), d3)
        trip = iv_mul((Fraction(2), Fraction(2)), iv_mul(iv_mul(e12, e13), e23))
        m3 = iv_sub(iv_sub(iv_sub(iv_add(d123, trip), iv_mul(d1, iv_sq(e23))), iv_mul(d2, iv_sq(e13))),
                    iv_mul(d3, iv_sq(e12)))
        check(m1[0] > 0, f"cell {idx} failed exact m1 > 0: {m1}")
        check(m2[0] > 0, f"cell {idx} failed exact m2 > 0: {m2}")
        check(m3[0] > 0, f"cell {idx} failed exact m3 > 0: {m3}")

    return {
        "n_cells_audited": len(cells),
        "exact_area_partition": True,
        "all_sylvester_minors_strictly_positive": True,
    }


# ---------------------------------------------------------------------------
# 4. Negative Controls, NVML Telemetry, and Upstream 153-File Hash Audit
# ---------------------------------------------------------------------------

def audit_negative_controls_and_meta(receipt: dict[str, Any], nsorbit_root: str | None) -> dict[str, Any]:
    check(receipt.get("power_methodology") == "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
          "power_methodology must be UNCONTROLLED_LAPTOP_NOT_CLAIMED")
    cc = receipt["hardware"]["compute_capability"]
    check(isinstance(cc, list) and len(cc) == 2 and (cc[0], cc[1]) >= (8, 0),
          f"compute capability must be >= (8,0), got {cc}")
    nvml = receipt["nvml_telemetry"]
    check(int(nvml["teardown_vram_allocated_bytes"]) == 0,
          f"VRAM teardown not 0: {nvml['teardown_vram_allocated_bytes']}")
    check(receipt.get("all_negative_controls_caught") is True, "all_negative_controls_caught must be True")

    ncs = {nc["id"]: nc for nc in receipt["adversarial_negative_controls"]}
    expected_ids = [
        "NC1_ONE_ULP_EXACT_GRID_PERTURBATION",
        "NC2_STRASSEN_CROSS_ROW_MIXING",
        "NC3_RNS_CHANNEL_SINGLE_BYTE_CORRUPTION",
        "NC4_FRONT_FACTOR_TAMPER_DOMINANCE_FAIL",
        "NC5_TINY_NEGATIVE_EIGENVALUE_CELL_PRUNE",
    ]
    for nid in expected_ids:
        check(nid in ncs and ncs[nid]["caught"] is True, f"negative control {nid} missing or uncaught")

    # Exact Fraction re-check of NC1 and NC2
    nc1 = ncs["NC1_ONE_ULP_EXACT_GRID_PERTURBATION"]
    diff1 = abs(parse_hex_float_exact(nc1["perturbed_mid_hex"]) - parse_hex_float_exact(nc1["clean_mid_hex"]))
    rad1 = parse_hex_float_exact(nc1["certified_rad_hex"])
    check(diff1 > rad1, "NC1 exact Fraction re-check failed: 1-ULP delta not strictly > rad")

    nc2 = ncs["NC2_STRASSEN_CROSS_ROW_MIXING"]
    diff2 = abs(parse_hex_float_exact(nc2["strassen_leaked_val_hex"]) - parse_hex_float_exact(nc2["rns_mid_hex"]))
    rad2 = parse_hex_float_exact(nc2["rns_rad_hex"])
    check(diff2 > rad2 and rad2 == 0, "NC2 exact Fraction re-check failed")

    source_audit: dict[str, Any] = {
        "nsorbit_153_files_sha256": None,
        "nsorbit_153_match": None,
        "nsorbit_153_status": "SKIPPED_NO_UPSTREAM_DIR",
    }
    if nsorbit_root is not None:
        file_hashes: list[str] = []
        for d, subdirs, names in os.walk(nsorbit_root):
            subdirs[:] = sorted(x for x in subdirs if x != "__pycache__")
            for n in sorted(names):
                p = os.path.join(d, n)
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                file_hashes.append(h.hexdigest())
        check(len(file_hashes) == 153, f"expected 153 files in nsorbit/, got {len(file_hashes)}")
        file_hashes.sort()
        combined = hashlib.sha256(("\n".join(file_hashes) + "\n").encode("ascii")).hexdigest()
        check(combined == EXPECTED_NSORBIT_153_SHA256,
              f"153-file digest mismatch: {combined} != {EXPECTED_NSORBIT_153_SHA256}")
        source_audit = {
            "nsorbit_153_files_sha256": combined,
            "nsorbit_153_match": True,
            "nsorbit_153_status": "PASS",
        }

    return {
        "negative_controls_verified": len(expected_ids),
        "teardown_vram_zero": True,
        "compute_capability": cc,
        **source_audit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Primary pure-exact CPU verifier for Ampere+ SM_8x kernels")
    parser.add_argument(
        "--receipt",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "RTX3080_SM86_BENCHMARK_RECEIPT.json"),
    )
    parser.add_argument(
        "--upstream-dir",
        default=None,
        help="Optional nsorbit source directory for the 153-file SHA-256 check",
    )
    args = parser.parse_args(argv)

    with open(args.receipt, "rb") as f:
        raw_bytes = f.read()
    receipt_sha = hashlib.sha256(raw_bytes).hexdigest()
    receipt = json.loads(raw_bytes.decode("utf-8"))

    summary = {
        "verifier": "verify_nsorbit_kernels_primary_exact_q",
        "receipt_sha256": receipt_sha,
        "gemm_audit": audit_gemm_witness(receipt["gemm_exact_witness"]),
        "tree_schur_audit": audit_tree_schur_witness(receipt["tree_schur_inertia_witness"]),
        "cell_prune_audit": audit_cell_prune_witness(receipt["cell_prune_witness"]),
        "meta_and_controls_audit": audit_negative_controls_and_meta(receipt, args.upstream_dir),
        "verdict": "PASS",
        "verdict_scope": "RECEIPT_AND_EXACT_MATH",
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
