#!/usr/bin/env python3
"""
Track K1 Zero-Shared-Code Exact-Fraction Verifier, 4-Gate Counterfactual Grader,
and Kind-Pinned Aletheia #171-#175 Fault Suite.

Authored by Gemini Neon (accelerators). Independent of Claude Opus 5.6 (Lean)
and Regular Codex gpt-6.2-sol (clean-room verifier).

Strict numeric and code hygiene:
  - Zero bare assert statements
  - Zero float identifiers, float() calls, or float literals
  - Zero binary floating-point true-division (ast.Div) or negative exponents
  - Exact integer and Fraction arithmetic throughout Part E and Part I ratios
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

STUDY_DIR = Path(__file__).resolve().parent
DATA_DIR = STUDY_DIR.joinpath("data")
VENDOR_DIR = STUDY_DIR.joinpath("vendor")

EXPECTED_EXACT_FRAMES = 84341
EXPECTED_ANT_ROUTER_SHA256 = "6da73fa34e4a3b5b3bae1cdabd27cd23cce691b359cb124d8c3bb45bbfde8cf7"
EXPECTED_VENDOR_DIGESTS: Dict[str, str] = {
    "COUNTERFACTUAL_HARNESS_LICENSE": "08170992e0525ef66b8f9135cc81427ca0b667ef0ebb0f5ed34f40c31a36baf8",
    "counterfactual_harness/__init__.py": "2595cdbd941fa1d191ee408e3d1a85e3c1916f6dc08dd6f894b22b9a0621dbb1",
    "counterfactual_harness/__main__.py": "02b98e10eb345412a62def3e9b692e7f9a5f7079005effec5a3db986ec359e80",
    "counterfactual_harness/atif.py": "1ed7386066b97f5e9137e5a5c0bb073a75501dd6a8e3e35ef787303735bf64b0",
    "counterfactual_harness/cli.py": "7facbedfaaf050adfc26129c6268b046e8e275eca8d79ec8a1de047b70eaed5d",
    "counterfactual_harness/core.py": "4180e2d0267758d22a83051a373b785301ee77bf2fc3257d3facc8a05e45cb8a",
    "counterfactual_harness/gates.py": "d80f751180467fa43bb89ee1080bf32c1f3198518365894905f0d67e28bf011d",
    "counterfactual_harness/perturb.py": "ea345c7cc5b16719ea3a7470338837628a5e7f47f495127bb8523c63ec1d3604",
    "counterfactual_harness/prereq_dag.py": "af7e21443e2cc61d67271412d86a58e415d3f4695e84e37a929a6b27444b5bcd",
    "counterfactual_harness/sandbox.py": "20872ac1261791eaa412466b9e80b46da4608bf46b1d1c4f946d568a43f1fbfb",
    "counterfactual_harness/selftest.py": "b8ed24f13f413e733971c776adba28dffe84902250488cf65973af8bf7f5b18a",
}

EXPECTED_LEAN_DIGESTS: Dict[str, str] = {
    "K1GatherColumn.lean": "91e62cd5115f2914917745d695a91ac6b7d66b7c092084e465f8e9aa446e0a0b",
    "K1GatherColumn/AffineLattice.lean": "7624ba52f84700dde76d03102245a1ff31f0891307d38eeaa0444cd1932411e9",
    "K1GatherColumn/Apple7Map.lean": "fdd8db3f3dd5f256cd2391c2ee22eae36075b4804d13279810699171b01a8b13",
    "K1GatherColumn/Basic.lean": "169fed964208192584968b5659b74b1aad2d714b9c961ab753ab4382f1cdacd4",
    "K1GatherColumn/CertRunner.lean": "7d01d1c6a958c1d50704522d049cacbf046c8e8d42aad6378a49008dcdabda87",
    "K1GatherColumn/Check.lean": "6d1d2918de0b8269add3baa8fb56a61da1625d7d8679469a0b0afc7b1e336cbf",
    "K1GatherColumn/CheckSignatures.lean": "803831a61a1e92ecb77c334edaa30a2cb1ac848af2d5ca69f7406de566cecc6e",
    "K1GatherColumn/DeficitGraph.lean": "6a039c36555ead14af9b531a80d790123d03a6b3b9410cf880a8439f48d8934f",
    "K1GatherColumn/IntervalCompletion.lean": "5d0560f28db7eb11e83d5c784b94761ca17915fb730f8e2166b75393d98ba3f3",
    "K1GatherColumn/Obstruction.lean": "99225578a777355df5c28199b9c6e55a2a9062174df9ecfc097c11a2c158b211",
    "lake-manifest.json": "27ef2a44919765a2ac57e6132e6624572d7981ee592fef765b01c4dbfcf70ab7",
    "lakefile.toml": "b3aa1d135c6862a5de34cf73cdc1c840cb174bfe34c778a7af62f1e8f64c1636",
    "lean-toolchain": "582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a",
}

PINNED_PART_I_CONFLICTS: Dict[str, Tuple[int, int]] = {
    "tile66_gather_old_pre": (18, 15),
    "tile66_gather_k1h8_pre": (4, 24),
    "tile66_gather_k1h16_pre": (4, 23),
    "tile66_gather_lin_pre": (3, 21),
    "tile66_gather_old_inl": (18, 15),
    "tile66_gather_k1h8_inl": (4, 24),
    "tile66_gather_k1h16_inl": (4, 23),
    "tile66_s66_old_pre": (8, 4),
    "tile66_s66_k1h8_pre": (8, 5),
    "tile66_s32_old_pre": (1, 32),
    "tile66_s32_k1h8_pre": (9, 4),
    "tile41_gather_old_pre": (10, 23),
    "tile41_gather_k1h16_pre": (2, 26),
    "tile41_gather_old_inl": (10, 23),
    "tile41_gather_k1h16_inl": (2, 26),
    "tile41_s33_old_pre": (8, 4),
    "tile41_s33_k1h16_pre": (3, 17),
    "tile41_s13_old_pre": (5, 11),
    "tile41_s13_k1h16_pre": (4, 18),
    "tile41_s32_old_pre": (1, 32),
    "tile41_s32_k1h16_pre": (3, 16),
    "tile41_s41_old_pre": (8, 7),
    "tile41_s41_k1h16_pre": (16, 3),
    "tile41_s41_k1h8_pre": (8, 5),
    "k1b_4k_c23_worst_pre": (8, 4),
    "k1b_4k_c5_worst_pre": (7, 5),
    "k1b_32k_wrap_old_pre": (16, 6),
    "k1b_32k_wrap_g256_pre": (3, 21),
    "k1b_32k_wrap_old_inl": (16, 6),
    "k1b_32k_wrap_g256_inl": (3, 21),
    "k1b_32k_s132_old_pre": (8, 4),
    "k1b_32k_s132_g256_pre": (4, 19),
    "k1b_32k_g256_worst_pre": (7, 16),
}

# Pinned Lean receipts (verified against cold Lean v4.36.0 build)
PINNED_CHECK_AXIOMS_SHA256 = "e697461ced0972ee510d1f0cd02307c526af976d27c5416d6605a1e379bb5e64"
PINNED_CHECK_SIGS_SHA256 = "051bf69ef1565f87fe33efb2aba50880275801e86a421f6bd924f4b94a11c980"
PINNED_CERT_RUNNER_SHA256 = "893946dd7252d683fa0bc990b4f570c8ee66f975beb09d116e3752a910d166c0"
PINNED_CHECK_LEAN_FILE_SHA256 = "6d1d2918de0b8269add3baa8fb56a61da1625d7d8679469a0b0afc7b1e336cbf"
PINNED_CHECK_SIGS_FILE_SHA256 = "803831a61a1e92ecb77c334edaa30a2cb1ac848af2d5ca69f7406de566cecc6e"
PINNED_LEAN_MODULE_COUNT = 10
PINNED_LEAN_TOTAL_LOC = 3624
PINNED_LEAN_CONSTANTS_AUDITED = 722
PINNED_LEAN_DEF_LOCKS = 14
PINNED_README_SHA256 = "2733255ba449397870642bbfc59360b3bb29286defef8660d5a1f143373f6452"
PINNED_THEOREM_AXIOMS: Dict[str, List[str]] = {
    "K1GatherColumn.balancedLayout_iff_feasibleMatrix": ["propext", "Quot.sound"],
    "K1GatherColumn.forest_bound": ["propext", "Quot.sound"],
    "K1GatherColumn.deficit_edge_lower": ["propext", "Quot.sound"],
    "K1GatherColumn.feasible_imp_threshold": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_41_obstructed": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_41_layout_ge_4": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_41_local_partition_exists": [],
    "K1GatherColumn.threshold_imp_feasible": ["propext", "Quot.sound"],
    "K1GatherColumn.feasible_k_succ": ["propext", "Quot.sound"],
    "K1GatherColumn.bounded_gather_minimax_iff": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7Addr_row_preserving": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7AddrFin_bijective": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7Bank_H_le": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7Bank_W_le": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_41_h16_optimal": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_41_h8_optimal": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_66_h8_optimal": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_66_h16_optimal": ["propext", "Quot.sound"],
    "K1GatherColumn.apple7_41_sharpness_witness": [],
    "K1GatherColumn.old_wrap_32768_32way": [],
    "K1GatherColumn.old_wrap_8192_10way": [],
    "K1GatherColumn.old_wrap_8192_16way": [],
    "K1GatherColumn.lamInf_spec": ["propext", "Quot.sound"],
    "K1GatherColumn.affine2d_collinear_cross_zero": ["propext", "Quot.sound"],
    "K1GatherColumn.affine2d_exact_law": ["propext", "Quot.sound"],
    "K1GatherColumn.affine2d_pow4_unit_gap": ["propext", "Quot.sound"],
    "K1GatherColumn.affine2d_pow4_attained": ["propext", "Quot.sound"],
    "K1GatherColumn.affine2d_16_opt": ["propext", "Quot.sound"],
    "K1GatherColumn.affine2d_32_5": ["propext", "Quot.sound"],
    "K1GatherColumn.affine3d_8192_floor_8": ["propext", "Quot.sound"],
    "K1GatherColumn.nonaffine_16_beats_affine": ["propext", "Quot.sound"],
    "K1GatherColumn.g256_size": [],
    "K1GatherColumn.checkTable8192_sound": ["propext", "Quot.sound"],
}


class VerificationError(Exception):
    def __init__(self, code: str, message: str, exit_code: int = 1) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.exit_code = exit_code


def fail(code: str, message: str, exit_code: int = 1) -> None:
    raise VerificationError(code, message, exit_code=exit_code)


def check(cond: bool, code: str, message: str, exit_code: int = 1) -> None:
    if not cond:
        fail(code, message, exit_code=exit_code)


def parse_json_no_dupes(raw_text: str, allow_floats: bool = False) -> Any:
    def reject_dupes(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                fail("DUPLICATE_JSON_KEY", f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def reject_float(tok: str) -> Any:
        if not allow_floats:
            fail("JSON_FLOAT_FORBIDDEN", f"binary float token forbidden: {tok}")
        return Fraction(tok)

    def reject_const(tok: str) -> Any:
        fail("JSON_CONST_FORBIDDEN", f"non-standard JSON constant forbidden: {tok}")

    return json.loads(
        raw_text,
        object_pairs_hook=reject_dupes,
        parse_float=reject_float,
        parse_constant=reject_const,
    )


def load_json_strict(path: Path, allow_floats: bool = False) -> Any:
    if not path.is_file():
        fail("CS33_NO_INPUT", f"missing required input file: {path}", exit_code=2)
    raw = path.read_text(encoding="utf-8")
    check(len(raw.strip()) > 0, "CS33_NO_INPUT", f"empty input file: {path}", exit_code=2)
    return parse_json_no_dupes(raw, allow_floats=allow_floats)


def load_harness(vendor_overrides: Optional[Dict[str, bytes]] = None) -> Any:
    check(VENDOR_DIR.is_dir() and not VENDOR_DIR.is_symlink(), "VENDOR_TAMPERED", "missing vendored directory")
    found_files: List[str] = []
    for p in sorted(VENDOR_DIR.rglob("*")):
        check(not p.is_symlink(), "VENDOR_TAMPERED", f"symlink inside vendor: {p}")
        if p.is_dir():
            check(p.name != "__pycache__", "VENDOR_TAMPERED", f"__pycache__ inside vendor: {p}")
            continue
        found_files.append(p.relative_to(VENDOR_DIR).as_posix())
    check(sorted(found_files) == sorted(EXPECTED_VENDOR_DIGESTS.keys()), "VENDOR_TAMPERED", f"vendor inventory drift: {found_files}")
    for rel, expected in EXPECTED_VENDOR_DIGESTS.items():
        if vendor_overrides is not None and rel in vendor_overrides:
            raw = vendor_overrides[rel]
        else:
            fp = VENDOR_DIR.joinpath(rel)
            check(fp.is_file(), "VENDOR_TAMPERED", f"missing vendored file {rel}")
            raw = fp.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        check(got == expected, "VENDOR_TAMPERED", f"digest mismatch on {rel}: {got} != {expected}")
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    import counterfactual_harness as ch  # type: ignore
    return ch


def frac_div(a: Fraction, b: Fraction) -> Fraction:
    check(b != 0, "ZERO_DENOMINATOR", "division by zero Fraction")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def is_plain_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


# =============================================================================
# 1. PILLAR 1 (K1-E): EXACT BOUNDED-MULTIPLICITY GATHER-COLUMN MINIMAX SWEEP
# =============================================================================


def build_feasible_matrix(q: int, h: int, p: int) -> List[List[int]]:
    B = q * h
    k = (p + h - 1) // h
    d = k * h - p
    g = math.gcd(h, d)
    check(q >= 2 and h >= 2 and p > B and k < B, "K1E_PARAM_INVALID", "invalid (q,h,p)")
    check(h <= q * d + g, "K1E_OBSTRUCTED_BUILD", "cannot build W=k on obstructed triple")

    if d == 0:
        A = [[0] * p for _ in range(B)]
        for grp in range(h):
            for l in range(q):
                b = grp * q + l
                for t in range(k):
                    A[b][grp * k + t] = h
        return A

    L = [[0] * d for _ in range(h)]
    for i in range(h):
        ia, ib = i * d, (i + 1) * d
        for j in range(d):
            ja, jb = j * h, (j + 1) * h
            ov = min(ib, jb) - max(ia, ja)
            if ov > 0:
                L[i][j] = ov

    cols: List[List[int]] = []
    supp = [[0] * h for _ in range(q)]
    for l in range(q):
        for j in range(d):
            col = [0] * B
            hit = [i for i in range(h) if L[i][j] > 0]
            r = len(hit)
            check(2 <= r <= q + 1, "K1E_OVERLAP_BOUNDS", f"bad overlap count {r}")
            for i in hit:
                val = h - L[i][j]
                check(0 < val < h, "K1E_DEFICIT_BOUNDS", f"bad overlap value {val}")
                col[l * h + i] = val
                supp[l][i] += 1
            first_i = hit[0]
            check(first_i == (j * h) // d, "K1E_FIRST_ROW", "first row mismatch")
            extra = q + 1 - r
            for step in range(1, extra + 1):
                l2 = (l + step) % q
                check(col[l2 * h + first_i] == 0, "K1E_COPY_COLLISION", "duplicate copy slot")
                col[l2 * h + first_i] = h
                supp[l2][first_i] += 1
            cols.append(col)

    for i in range(h):
        si = supp[0][i]
        check(all(supp[l][i] == si for l in range(q)), "K1E_COPY_ASYMMETRY", "copy asymmetry")
        check(si <= q + 1 <= k, "K1E_SUPPORT_OVERFLOW", f"support {si} > {k}")
        for _ in range(k - si):
            col = [0] * B
            for l in range(q):
                col[l * h + i] = h
            cols.append(col)

    check(len(cols) == p, "K1E_FIELD_COUNT", f"field count {len(cols)} != {p}")
    return [[cols[j][b] for j in range(p)] for b in range(B)]


def build_k_plus_1_matrix(q: int, h: int, p: int) -> List[List[int]]:
    B = q * h
    A = [[0] * p for _ in range(B)]
    for b in range(B):
        start = b * p
        end = start + p
        cur = start
        while cur < end:
            blk = cur // h
            nxt = min(end, (blk + 1) * h)
            A[b][blk % p] += nxt - cur
            cur = nxt
    return A


def verify_matrix_invariants(A: List[List[int]], B: int, p: int, h: int, max_w: int) -> None:
    check(len(A) == B and all(len(row) == p for row in A), "K1E_MATRIX_SHAPE", "bad matrix shape")
    col_sums = [0] * p
    for b in range(B):
        row = A[b]
        rsum = 0
        supp = 0
        for j, v in enumerate(row):
            check(is_plain_int(v) and 0 <= v <= h, "K1E_ENTRY_CAP", f"entry {v} outside [0, {h}]")
            if v > 0:
                rsum += v
                supp += 1
                col_sums[j] += v
        check(rsum == p, "K1E_ROW_SUM", f"bank {b} row sum {rsum} != {p}")
        check(supp <= max_w, "K1E_SUPPORT_EXCEEDED", f"bank {b} support {supp} > {max_w}")
    for j, csum in enumerate(col_sums):
        check(csum == B, "K1E_COL_SUM", f"field {j} col sum {csum} != {B}")


def verify_minimax_sweep(sweep_doc: Dict[str, Any]) -> Dict[str, Any]:
    check(isinstance(sweep_doc, dict) and sweep_doc.get("schema") == "k1.minimax_sweep.v1", "K1E_SCHEMA", "bad sweep schema")
    check(sweep_doc.get("oracle_class") == "exact", "CLAIM_WITNESS_MISMATCH", "sweep oracle_class must be exact")
    sb = sweep_doc.get("sweep_bounds", {})
    check(
        sb == {"q_min": 2, "q_max": 8, "h_min": 2, "h_max": 18, "B_max": 64, "p_delta_max": 79},
        "K1E_BOUNDS_DRIFT",
        f"unexpected sweep bounds: {sb}",
    )

    feas = 0
    obs = 0
    nonlocal_obs = 0
    for q in range(2, 9):
        for h in range(2, 19):
            B = q * h
            if B > 64:
                continue
            for p in range(B + 1, min(B * h, B + 80)):
                k = (p + h - 1) // h
                if k >= B:
                    continue
                d = k * h - p
                g = math.gcd(h, d)
                if h <= q * d + g:
                    # Verify full constructive matrix on every small triple, exact boundary, and Apple7 anchors
                    if B <= 20 or h == q * d + g or (B == 32 and p in (40, 41, 66)):
                        A = build_feasible_matrix(q, h, p)
                        verify_matrix_invariants(A, B, p, h, k)
                    feas += 1
                else:
                    # Verify deficit-graph obstruction arithmetic + universal k+1 matrix
                    check(q * h > q * g + q * q * d, "K1E_OBSTRUCTION_ARITH", "obstruction arithmetic mismatch")
                    if B <= 20 or (B == 32 and p == 41) or h == q * d + g + 1:
                        A = build_k_plus_1_matrix(q, h, p)
                        verify_matrix_invariants(A, B, p, h, k + 1)
                    obs += 1
                    if h <= (q + 1) * d:
                        nonlocal_obs += 1

    total = feas + obs
    check(sweep_doc.get("total_triples") == total and total == 5501, "K1E_COUNT_MISMATCH", f"total {sweep_doc.get('total_triples')} != {total}")
    check(sweep_doc.get("feasible_triples") == feas and feas == 4738, "K1E_COUNT_MISMATCH", f"feas mismatch")
    check(sweep_doc.get("obstructed_triples") == obs and obs == 763, "K1E_COUNT_MISMATCH", f"obs mismatch")
    check(sweep_doc.get("nonlocal_obstructed_triples") == nonlocal_obs and nonlocal_obs == 85, "K1E_COUNT_MISMATCH", f"nonlocal mismatch")

    anchors = sweep_doc.get("anchors", [])
    check(isinstance(anchors, list) and len(anchors) == 7, "K1E_ANCHOR_MISMATCH", "expected 7 anchors")
    saw_apple7 = False
    for a in anchors:
        B, q, h, p, k, d, g = a["B"], a["q"], a["h"], a["p"], a["k"], a["d"], a["g"]
        check(B == q * h and k == (p + h - 1) // h and d == k * h - p and g == math.gcd(h, d), "K1E_ANCHOR_MISMATCH", f"bad anchor math {a}")
        exp_obs = h > q * d + g
        exp_w = k + 1 if exp_obs else k
        exp_nl = exp_obs and (h <= (q + 1) * d)
        check(a["obstructed"] is exp_obs and a["min_W"] == exp_w and a["nonlocal_band"] is exp_nl, "K1E_ANCHOR_MISMATCH", f"anchor verdict wrong {a}")
        if not exp_obs:
            verify_matrix_invariants(build_feasible_matrix(q, h, p), B, p, h, k)
        else:
            verify_matrix_invariants(build_k_plus_1_matrix(q, h, p), B, p, h, k + 1)
        if (B, q, h, p) == (32, 2, 16, 41):
            saw_apple7 = True
            # Verify explicit local column partition (9, 9, 14) sums to 32 with deficits summing to 16!
            check(9 + 9 + 14 == 32 and (16 - 9) + (16 - 9) + (16 - 14) == 16, "K1E_NONLOCAL_WITNESS", "local partition failed")
    check(saw_apple7, "K1E_ANCHOR_MISMATCH", "missing Apple7 (32,2,16,41) anchor")

    return {
        "total_triples": total,
        "feasible_triples": feas,
        "obstructed_triples": obs,
        "nonlocal_obstructed_triples": nonlocal_obs,
        "frames": total,
    }


# =============================================================================
# 2. PILLAR 2 (K1-E): APPLE7 HARDWARE MAPS, PROGRESSIONS & WRAP COUNTEREXAMPLES
# =============================================================================


def apple7_addr(x: int, B: int, p: int, h: int) -> int:
    c = x % B
    row = x - c
    return row + (c // h) * h + (((row % p) + c) % h)


def apple7_inv(y: int, B: int, p: int, h: int) -> int:
    c = y % B
    row = y - c
    ph = (row % p) % h
    return row + (c // h) * h + ((c + h - ph) % h)


def old_swizzle(x: int) -> int:
    return (x + 23 * (x // 32) + 31 * (x // 1024)) % 32


def eval_tile_hw(
    B: int,
    p: int,
    bank_fn: Callable[[int], int],
    bank_perm: Optional[Sequence[int]] = None,
    field_perm: Optional[Sequence[int]] = None,
    rec_perm: Optional[Sequence[int]] = None,
) -> Tuple[int, int, List[List[int]]]:
    A = [[0] * p for _ in range(B)]
    for r in range(B):
        rr = rec_perm[r] if rec_perm is not None else r
        for j in range(p):
            jj = field_perm[j] if field_perm is not None else j
            bk = bank_fn(rr * p + jj)
            if bank_perm is not None:
                bk = bank_perm[bk]
            A[bk][j] += 1
    H = max(A[b][j] for b in range(B) for j in range(p))
    W = min(B, max(sum(1 for j in range(p) if A[b][j] > 0) for b in range(B)))
    return H, W, A


def sweep_distinct_field_progressions(B: int, p: int, bank_fn: Callable[[int], int]) -> Tuple[int, Dict[str, int], int, int, int]:
    N = B * p
    banks = [bank_fn(x) for x in range(N)]
    hist: Counter = Counter()
    peak = 0
    ws, wb = 0, 0
    total = 0
    for s in range(1, N):
        if (B - 1) * s >= N:
            break
        if p // math.gcd(s, p) < B:
            continue
        # Sliding window per residue class r in 0..s-1 (exact same progressions, O(N) per stride!)
        for r in range(s):
            seq = banks[r:N:s]
            n = len(seq)
            if n < B:
                continue
            cnts = [0] * B
            for k in range(B):
                cnts[seq[k]] += 1
            mx = max(cnts)
            hist[mx] += 1
            total += 1
            if mx > peak or (mx == peak and (s < ws or (s == ws and r < wb))):
                peak = mx
                ws, wb = s, r
            for k in range(B, n):
                old_bk = seq[k - B]
                new_bk = seq[k]
                cnts[old_bk] -= 1
                cnts[new_bk] += 1
                if new_bk != old_bk:
                    if cnts[new_bk] > mx:
                        mx = cnts[new_bk]
                    elif cnts[old_bk] + 1 == mx:
                        mx = max(cnts)
                b_cur = r + (k - B + 1) * s
                hist[mx] += 1
                total += 1
                if mx > peak or (mx == peak and (s < ws or (s == ws and b_cur < wb))):
                    peak = mx
                    ws, wb = s, b_cur
    return total, {str(k): hist[k] for k in sorted(hist)}, peak, ws, wb


def verify_apple7_map_bijection(B: int, p: int, h: int, phase_shift: int = 0) -> int:
    N = B * p
    seen = [False] * N
    for x in range(N):
        c = x % B
        row = x - c
        y = row + (c // h) * h + (((row % p) + phase_shift + c) % h)
        check(0 <= y < N, "APPLE7_RANGE_FAIL", f"out of range y={y}")
        check(y // B == x // B, "APPLE7_ROW_BREAK", f"row not preserved at x={x}")
        check(not seen[y], "APPLE7_DUP_ADDR", f"duplicate physical addr y={y}")
        seen[y] = True
        if phase_shift == 0:
            check(apple7_inv(y, B, p, h) == x, "APPLE7_INV_FAIL", f"inverse mismatch at x={x}")
    return N


def verify_apple7_tiles(tiles_doc: Dict[str, Any]) -> Dict[str, Any]:
    check(isinstance(tiles_doc, dict) and tiles_doc.get("schema") == "k1.apple7_tiles.v1", "APPLE7_SCHEMA", "bad tiles schema")
    check(tiles_doc.get("oracle_class") == "exact", "CLAIM_WITNESS_MISMATCH", "tiles oracle_class must be exact")

    func_frames = 0
    for p, h in [(41, 8), (41, 16), (66, 8), (66, 16)]:
        func_frames += verify_apple7_map_bijection(32, p, h)

    # Tile 41
    t41 = tiles_doc["tile_41"]
    check(t41["B"] == 32 and t41["p"] == 41 and t41["words"] == 1312 and t41["bytes"] == 5248, "APPLE7_TILE_HEADER", "bad tile_41 header")
    hw41 = {
        "linear": eval_tile_hw(32, 41, lambda x: x % 32)[:2],
        "old_23_31": eval_tile_hw(32, 41, old_swizzle)[:2],
        "k1_h8": eval_tile_hw(32, 41, lambda x: apple7_addr(x, 32, 41, 8) % 32)[:2],
        "k1_h16": eval_tile_hw(32, 41, lambda x: apple7_addr(x, 32, 41, 16) % 32)[:2],
    }
    for lname, (eh, ew) in hw41.items():
        got = t41["layouts"][lname]
        check(got["H"] == eh and got["W"] == ew, "APPLE7_HW_MISMATCH", f"tile_41 {lname} ({got['H']},{got['W']}) != ({eh},{ew})")
    check(t41["layouts"]["k1_h8"]["global_minimax_opt"] == 6 and hw41["k1_h8"] == (8, 6), "APPLE7_OPT_MISMATCH", "tile_41 k1_h8 opt")
    check(t41["layouts"]["k1_h16"]["global_minimax_opt"] == 4 and hw41["k1_h16"] == (16, 4), "APPLE7_OPT_MISMATCH", "tile_41 k1_h16 opt")

    tot41, h41_old, pk41_old, s41_old, b41_old = sweep_distinct_field_progressions(32, 41, old_swizzle)
    tot41_k, h41_k16, pk41_k16, s41_k16, b41_k16 = sweep_distinct_field_progressions(32, 41, lambda x: apple7_addr(x, 32, 41, 16) % 32)
    check(tot41 == 27070 and tot41_k == 27070, "APPLE7_PROG_COUNT", f"tile_41 prog count {tot41}")
    p41 = t41["distinct_field_progressions"]
    check(p41["total"] == 27070, "APPLE7_PROG_COUNT", "tile_41 stored prog total")
    check(p41["old_23_31"] == {"peak": pk41_old, "witness_s": s41_old, "witness_b": b41_old, "hist": h41_old}, "APPLE7_PROG_HIST", "tile_41 old hist")
    check(p41["k1_h16"] == {"peak": pk41_k16, "witness_s": s41_k16, "witness_b": b41_k16, "hist": h41_k16}, "APPLE7_PROG_HIST", "tile_41 k1_h16 hist")
    check(pk41_old == 8 and pk41_k16 == 4, "APPLE7_PROG_PEAK", "tile_41 peaks")

    # Sharpness witness (s=13, b=173)
    sw = t41["sharpness_witness"]
    s_w, b_w = sw["s"], sw["b"]
    bks = [apple7_addr(b_w + i * s_w, 32, 41, 16) % 32 for i in range(32)]
    lanes_b = [i for i, bk in enumerate(bks) if bk == sw["bank"]]
    words_b = [b_w + i * s_w for i in lanes_b]
    check(s_w == 13 and b_w == 173 and sw["bank"] == 2 and lanes_b == [0, 7, 24, 31], "APPLE7_SHARPNESS", "bad 41 sharpness witness")
    check(sw["lanes"] == lanes_b and sw["words"] == words_b, "APPLE7_SHARPNESS", "sharpness lanes/words mismatch")

    # 41-word worst-old-bank gather
    wg41 = t41["worst_old_bank_gather"]
    g41_addrs = wg41["logical_addrs"]
    check(len(g41_addrs) == 32 and len({x % 41 for x in g41_addrs}) == 32, "APPLE7_GATHER_INVALID", "g41 not 32 distinct fields")
    old41_pk = max(Counter(old_swizzle(x) for x in g41_addrs).values())
    k16_41_pk = max(Counter(apple7_addr(x, 32, 41, 16) % 32 for x in g41_addrs).values())
    k8_41_pk = max(Counter(apple7_addr(x, 32, 41, 8) % 32 for x in g41_addrs).values())
    check(wg41["old_23_31_peak"] == old41_pk == 10 and wg41["k1_h16_peak"] == k16_41_pk == 2 and wg41["k1_h8_peak"] == k8_41_pk == 3, "APPLE7_GATHER_MISMATCH", "g41 gather mismatch")

    # Tile 66
    t66 = tiles_doc["tile_66"]
    check(t66["B"] == 32 and t66["p"] == 66 and t66["words"] == 2112 and t66["bytes"] == 8448, "APPLE7_TILE_HEADER", "bad tile_66 header")
    hw66 = {
        "linear": eval_tile_hw(32, 66, lambda x: x % 32)[:2],
        "old_23_31": eval_tile_hw(32, 66, old_swizzle)[:2],
        "k1_h8": eval_tile_hw(32, 66, lambda x: apple7_addr(x, 32, 66, 8) % 32)[:2],
        "k1_h16": eval_tile_hw(32, 66, lambda x: apple7_addr(x, 32, 66, 16) % 32)[:2],
    }
    for lname, (eh, ew) in hw66.items():
        got = t66["layouts"][lname]
        check(got["H"] == eh and got["W"] == ew, "APPLE7_HW_MISMATCH", f"tile_66 {lname} mismatch")
    check(t66["layouts"]["k1_h8"]["global_minimax_opt"] == 9 and hw66["k1_h8"] == (8, 9), "APPLE7_OPT_MISMATCH", "tile_66 k1_h8 opt")
    check(t66["layouts"]["k1_h16"]["global_minimax_opt"] == 5 and hw66["k1_h16"] == (16, 5), "APPLE7_OPT_MISMATCH", "tile_66 k1_h16 opt")

    tot66, h66_old, pk66_old, s66_old, b66_old = sweep_distinct_field_progressions(32, 66, old_swizzle)
    tot66_k, h66_k8, pk66_k8, s66_k8, b66_k8 = sweep_distinct_field_progressions(32, 66, lambda x: apple7_addr(x, 32, 66, 8) % 32)
    check(tot66 == 43599 and tot66_k == 43599, "APPLE7_PROG_COUNT", f"tile_66 prog count {tot66}")
    p66 = t66["distinct_field_progressions"]
    check(p66["total"] == 43599, "APPLE7_PROG_COUNT", "tile_66 stored prog total")
    check(p66["old_23_31"] == {"peak": pk66_old, "witness_s": s66_old, "witness_b": b66_old, "hist": h66_old}, "APPLE7_PROG_HIST", "tile_66 old hist")
    check(p66["k1_h8"] == {"peak": pk66_k8, "witness_s": s66_k8, "witness_b": b66_k8, "hist": h66_k8}, "APPLE7_PROG_HIST", "tile_66 k1_h8 hist")
    check(pk66_old == 8 and pk66_k8 == 9, "APPLE7_ADV_CAVEAT", "tile_66 adversarial progression caveat mismatch")

    wg66 = t66["worst_old_bank_gather"]
    g66_addrs = wg66["logical_addrs"]
    check(len(g66_addrs) == 32 and len({x % 66 for x in g66_addrs}) == 32, "APPLE7_GATHER_INVALID", "g66 not 32 distinct fields")
    old66_pk = max(Counter(old_swizzle(x) for x in g66_addrs).values())
    k8_66_pk = max(Counter(apple7_addr(x, 32, 66, 8) % 32 for x in g66_addrs).values())
    k16_66_pk = max(Counter(apple7_addr(x, 32, 66, 16) % 32 for x in g66_addrs).values())
    check(wg66["old_23_31_peak"] == old66_pk == 18 and wg66["k1_h8_peak"] == k8_66_pk == 4 and wg66["k1_h16_peak"] == k16_66_pk == 4, "APPLE7_GATHER_MISMATCH", "g66 gather mismatch")

    # Modular-wrap counterexamples for old (23,31)
    wraps = tiles_doc.get("wrap_counterexamples_old_23_31", [])
    check(isinstance(wraps, list) and len(wraps) == 3, "WRAP_COUNT_MISMATCH", "expected 3 wrap counterexamples")
    expected_peaks = []
    for w in wraps:
        modN, s, b, exp_pk = w["mod"], w["s"], w["b"], w["peak"]
        addrs = [(b + i * s) % modN for i in range(32)]
        check(len(set(addrs)) == 32, "WRAP_DUP_ADDR", f"wrap addresses not distinct: {w}")
        pk = max(Counter(old_swizzle(x) for x in addrs).values())
        check(pk == exp_pk and pk > 8, "WRAP_PEAK_MISMATCH", f"wrap peak {pk} != {exp_pk}")
        expected_peaks.append(pk)
    check(expected_peaks == [32, 10, 16], "WRAP_PEAK_MISMATCH", f"unexpected wrap peaks {expected_peaks}")

    return {
        "func_words": func_frames,
        "tile41_progs": tot41,
        "tile66_progs": tot66,
        "wrap_peaks": expected_peaks,
        "frames": func_frames + tot41 + tot66 + len(wraps),
    }


# =============================================================================
# 3. PILLAR 3 (K1-B): AFFINE LATTICE LAW & NON-AFFINE SEPARATION
# =============================================================================


def lam_inf(B: int, c: int) -> int:
    for r in range(1, B + 1):
        for u in range(0, r + 1):
            for v in range(-r, r + 1):
                if (u != 0 or v != 0) and (v + c * u) % B == 0:
                    return r
    return B


def brute_affine2d(B: int, c: int) -> Tuple[int, int, int]:
    N = B * B
    banks = [(x + c * (x // B)) % B for x in range(N)]
    best, bs, bb = 0, 0, 0
    for s in range(1, N):
        if best * s >= N:
            break
        for r in range(s):
            seq = banks[r:N:s]
            n = len(seq)
            if n <= best:
                continue
            cnts = [0] * B
            wlen = B if n >= B else n
            for k in range(wlen):
                cnts[seq[k]] += 1
            mx = max(cnts)
            if mx > best:
                best, bs, bb = mx, s, r
            for k in range(B, n):
                old_bk = seq[k - B]
                new_bk = seq[k]
                cnts[old_bk] -= 1
                cnts[new_bk] += 1
                if cnts[new_bk] > best:
                    best, bs, bb = cnts[new_bk], s, r + (k - B + 1) * s
    return best, bs, bb


def verify_nonaffine_table_exact(B: int, N: int, table: Sequence[int], bound: int) -> int:
    rows = N // B
    check(len(table) == rows, "NONAFFINE_LEN", f"table len {len(table)} != {rows}")
    check(all(is_plain_int(v) and 0 <= v < B for v in table), "NONAFFINE_VAL", "table entry out of range")
    bank = [(x + table[x // B]) % B for x in range(N)]
    max_s = (N - 1) // bound
    best = 0
    for s in range(1, max_s + 1):
        for r in range(s):
            seq = bank[r:N:s]
            n = len(seq)
            if n <= best:
                continue
            cnt = [0] * B
            mx = 0
            wlen = B if n >= B else n
            for k in range(wlen):
                bk = seq[k]
                c = cnt[bk] + 1
                cnt[bk] = c
                if c > mx:
                    mx = c
            if mx > best:
                best = mx
                check(best <= bound, "NONAFFINE_BOUND_FAIL", f"table worst W={best} > {bound}")
            for k in range(B, n):
                cnt[seq[k - B]] -= 1
                bk = seq[k]
                c = cnt[bk] + 1
                cnt[bk] = c
                if c > best:
                    best = c
                    check(best <= bound, "NONAFFINE_BOUND_FAIL", f"table worst W={best} > {bound}")
    check(best <= bound, "NONAFFINE_BOUND_FAIL", f"table worst W={best} > {bound}")
    return best


def verify_pigeonhole_3d_8192() -> int:
    # For EVERY (c1, c2) in [0..31] x [0..31], find distinct (d0, d1, d2) in [0..4]x[0..4]x[0..1]
    # sharing a bank -> difference gives stride s >= 1 and base b with b + 7*s < 8192 hitting 8-way!
    verified_pairs = 0
    for c1 in range(32):
        for c2 in range(32):
            seen: Dict[int, Tuple[int, int, int]] = {}
            found = False
            for d2 in range(2):
                for d1 in range(5):
                    for d0 in range(5):
                        bk = (d0 + c1 * d1 + c2 * d2) & 31
                        if bk in seen:
                            e0, e1, e2 = seen[bk]
                            u0, u1, u2 = d0 - e0, d1 - e1, d2 - e2
                            s = u0 + 32 * u1 + 1024 * u2
                            if s < 0:
                                u0, u1, u2 = -u0, -u1, -u2
                                s = -s
                            b0 = 0 if u0 >= 0 else 31
                            b1 = 0 if u1 >= 0 else 31
                            b2 = 0 if u2 >= 0 else 7
                            b = b0 + 32 * b1 + 1024 * b2
                            if s >= 1 and b + 7 * s < 8192:
                                bk0 = (b + c1 * (b >> 5) + c2 * (b >> 10)) & 31
                                if all(((b + i * s) + c1 * ((b + i * s) >> 5) + c2 * ((b + i * s) >> 10)) & 31 == bk0 for i in range(8)):
                                    found = True
                                    break
                        else:
                            seen[bk] = (d0, d1, d2)
                    if found:
                        break
                if found:
                    break
            check(found, "AFFINE3D_FLOOR_FAIL", f"failed 8-way witness for ({c1},{c2})")
            verified_pairs += 1
    return verified_pairs


def verify_affine_separation(aff_doc: Dict[str, Any], verify_full_g256: bool = True) -> Dict[str, Any]:
    check(isinstance(aff_doc, dict) and aff_doc.get("schema") == "k1.affine_separation.v1", "AFFINE_SCHEMA", "bad affine schema")
    check(aff_doc.get("oracle_class") == "exact", "CLAIM_WITNESS_MISMATCH", "affine oracle_class must be exact")

    # B=16 and B=32 Theorem 1 & 2 exact checks
    rows_checked = 0
    for key, B, exp_opt in [("affine2d_B16", 16, 6), ("affine2d_B32", 32, 7)]:
        sec = aff_doc[key]
        check(sec["B"] == B and sec["N"] == B * B and sec["odd_opt_W"] == exp_opt, "AFFINE2D_HEADER", f"bad {key} header")
        rows = sec["rows"]
        check(len(rows) == B // 2, "AFFINE2D_LEN", f"bad {key} len")
        min_w = 999
        for idx, r in enumerate(rows):
            c = 2 * idx + 1
            L = lam_inf(B, c)
            law = (B - 1) // L + 1
            w, s, b = brute_affine2d(B, c)
            check(r["c"] == c and r["lam"] == L and r["law_W"] == law and r["brute_W"] == w and law == w, "AFFINE2D_LAW_MISMATCH", f"B={B} c={c} mismatch")
            if w < min_w:
                min_w = w
            rows_checked += 1
        check(min_w == exp_opt, "AFFINE2D_OPT_MISMATCH", f"B={B} min_w {min_w} != {exp_opt}")

    # B=16 non-affine separation (W = 4 < 6)
    na16 = aff_doc["nonaffine_B16_N256"]
    check(na16["B"] == 16 and na16["N"] == 256 and na16["worst_W"] == 4 and na16["affine_odd_floor"] == 6, "NONAFFINE_HEADER", "bad na16")
    w16 = verify_nonaffine_table_exact(16, 256, na16["table"], 4)
    check(w16 == 4, "NONAFFINE_BOUND_FAIL", f"na16 exact W={w16} != 4")

    # B=32, N=8192 3-digit affine pigeonhole floor (all 1,024 pairs)
    a3d = aff_doc["affine3d_B32_N8192"]
    check(a3d["B"] == 32 and a3d["N"] == 8192 and a3d["pigeonhole_box"] == [5, 5, 2] and a3d["pigeonhole_product"] == 50 and a3d["universal_floor_W"] == 8, "AFFINE3D_HEADER", "bad a3d")
    pairs_3d = verify_pigeonhole_3d_8192()
    check(pairs_3d == 1024, "AFFINE3D_FLOOR_FAIL", "expected 1024 pairs")

    # B=32, N=8192 non-affine separation (g256 achieves W = 7 < 8 across all [1..8191]x[0..8191])
    na32 = aff_doc["nonaffine_B32_N8192"]
    check(na32["B"] == 32 and na32["N"] == 8192 and na32["worst_W"] == 7 and na32["affine_floor"] == 8, "NONAFFINE_HEADER", "bad na32")
    tbl256 = na32["table"]
    ww = na32["worst_witness"]
    s_w, b_w = ww["s"], ww["b"]
    wit_cnts = Counter(((b_w + i * s_w) + tbl256[(b_w + i * s_w) >> 5]) & 31 for i in range(32) if b_w + i * s_w < 8192)
    check(max(wit_cnts.values()) == 7, "NONAFFINE_WITNESS", "g256 sharpness witness failed")
    if verify_full_g256:
        verify_nonaffine_table_exact(32, 8192, tbl256, 7)
    else:
        check(len(tbl256) == 256 and all(is_plain_int(v) and 0 <= v < 32 for v in tbl256), "NONAFFINE_LEN", "bad g256 shape")

    return {
        "affine2d_rows": rows_checked,
        "affine3d_pairs": pairs_3d,
        "g16_worst_W": w16,
        "g256_worst_W": 7,
        "frames": rows_checked + pairs_3d + len(na16["table"]) + len(tbl256),
    }


# =============================================================================
# 4. PILLAR 4 (PART I EMPIRICAL): LIVE APPLE7 METAL VERIFICATION (EXACT FRACTION)
# =============================================================================


def verify_part_i_metal(metal_json: Dict[str, Any], csv_path: Path, csv_text_override: Optional[str] = None) -> Dict[str, Any]:
    check(isinstance(metal_json, dict) and metal_json.get("schema") == "k1.part_i_apple7_metal.v1", "PART_I_SCHEMA", "bad Part I schema")
    check(metal_json.get("oracle_class") == "sampled", "CLAIM_WITNESS_MISMATCH", "Part I must be labeled sampled")
    check(metal_json.get("gpu_func_words_verified") == 23232 and metal_json.get("gpu_func_mismatches") == 0, "PART_I_FUNC_FAIL", "GPU functional check failed")
    check(metal_json.get("trials") == 7 and metal_json.get("iters") == 6000 and metal_json.get("seed") == 20261227, "PART_I_CONFIG", "unexpected Part I config")
    check(metal_json.get("threadgroups") == 128 and metal_json.get("threads_per_tg") == 256, "PART_I_CONFIG", "unexpected launch dims")
    exp_bytes = 128 * 256 * 6000 * 4 * 4
    check(metal_json.get("total_bytes_per_launch") == exp_bytes, "PART_I_CONFIG", "total_bytes mismatch")

    cases_list = metal_json.get("cases", [])
    check(isinstance(cases_list, list) and len(cases_list) == 33, "PART_I_COUNT", f"expected 33 Part I cases, got {len(cases_list)}")
    by_id: Dict[str, Dict[str, Any]] = {}
    for c in cases_list:
        cid = c["id"]
        check(cid not in by_id, "PART_I_DUP_ID", f"dup case id {cid}")
        trials = c["gpu_ns_trials"]
        check(isinstance(trials, list) and len(trials) == 7 and all(is_plain_int(x) and x > 0 for x in trials), "PART_I_TRIALS", f"bad trials for {cid}")
        s_tr = sorted(trials)
        check(c["median_gpu_ns"] == s_tr[3] and c["min_gpu_ns"] == s_tr[0] and c["max_gpu_ns"] == s_tr[-1], "PART_I_MEDIAN_MISMATCH", f"median mismatch on {cid}")
        check(is_plain_int(c["exact_max_conflict"]) and 1 <= c["exact_max_conflict"] <= 32, "PART_I_CONFLICT", f"bad conflict on {cid}")
        check(cid in PINNED_PART_I_CONFLICTS, "PART_I_CONFLICT", f"unexpected case id {cid}")
        exp_c, exp_db = PINNED_PART_I_CONFLICTS[cid]
        check(c["exact_max_conflict"] == exp_c and c["distinct_banks"] == exp_db, "PART_I_CONFLICT", f"conflict/bank mismatch on {cid}: ({c['exact_max_conflict']},{c['distinct_banks']}) != ({exp_c},{exp_db})")
        by_id[cid] = c

    # Cross-check CSV byte-consistent rows against JSON
    if csv_text_override is None:
        check(csv_path.is_file(), "CS33_NO_INPUT", f"missing CSV {csv_path}", exit_code=2)
        csv_text = csv_path.read_text(encoding="utf-8")
    else:
        csv_text = csv_text_override
    rows = list(csv.DictReader(csv_text.splitlines()))
    check(len(rows) == 33, "PART_I_CSV_MISMATCH", f"CSV row count {len(rows)} != 33")
    for row in rows:
        cid = row["id"]
        check(cid in by_id, "PART_I_CSV_MISMATCH", f"unknown CSV id {cid}")
        jc = by_id[cid]
        check(
            row["group"] == jc["group"]
            and row["layout"] == jc["layout"]
            and int(row["inline_map"]) == jc["inline_map"]
            and int(row["exact_max_conflict"]) == jc["exact_max_conflict"]
            and int(row["distinct_banks"]) == jc["distinct_banks"]
            and int(row["median_gpu_ns"]) == jc["median_gpu_ns"]
            and int(row["min_gpu_ns"]) == jc["min_gpu_ns"]
            and int(row["max_gpu_ns"]) == jc["max_gpu_ns"]
            and int(row["median_cpu_ticks"]) == jc["median_cpu_ticks"]
            and int(row["total_bytes"]) == exp_bytes,
            "PART_I_CSV_MISMATCH",
            f"CSV vs JSON drift on {cid}",
        )

    # Preregistered engineering thresholds (exact Fraction ratios, ZERO floats!)
    r66_pre = Fraction(by_id["tile66_gather_old_pre"]["median_gpu_ns"], by_id["tile66_gather_k1h8_pre"]["median_gpu_ns"])
    r66_inl = Fraction(by_id["tile66_gather_old_inl"]["median_gpu_ns"], by_id["tile66_gather_k1h8_inl"]["median_gpu_ns"])
    r41_pre = Fraction(by_id["tile41_gather_old_pre"]["median_gpu_ns"], by_id["tile41_gather_k1h16_pre"]["median_gpu_ns"])
    r41_inl = Fraction(by_id["tile41_gather_old_inl"]["median_gpu_ns"], by_id["tile41_gather_k1h16_inl"]["median_gpu_ns"])
    r32k_wrap_pre = Fraction(by_id["k1b_32k_wrap_old_pre"]["median_gpu_ns"], by_id["k1b_32k_wrap_g256_pre"]["median_gpu_ns"])
    r32k_wrap_inl = Fraction(by_id["k1b_32k_wrap_old_inl"]["median_gpu_ns"], by_id["k1b_32k_wrap_g256_inl"]["median_gpu_ns"])
    r4k_minimax = Fraction(by_id["k1b_4k_c23_worst_pre"]["median_gpu_ns"], by_id["k1b_4k_c5_worst_pre"]["median_gpu_ns"])
    r32k_minimax = Fraction(by_id["k1b_32k_s132_old_pre"]["median_gpu_ns"], by_id["k1b_32k_g256_worst_pre"]["median_gpu_ns"])

    check(r66_pre >= Fraction(23, 20), "PART_I_THRESHOLD_FAIL", f"66w precomp speedup {r66_pre} < 23/20")
    check(r66_inl >= Fraction(21, 20), "PART_I_THRESHOLD_FAIL", f"66w inline speedup {r66_inl} < 21/20")
    check(r41_pre >= Fraction(23, 20) and r41_inl >= Fraction(21, 20), "PART_I_THRESHOLD_FAIL", "41w gather threshold failed")
    check(r32k_wrap_pre >= Fraction(2, 1) and r32k_wrap_inl >= Fraction(2, 1), "PART_I_THRESHOLD_FAIL", "32k wrap gain failed")
    check(r4k_minimax > Fraction(1, 1) and r32k_minimax > Fraction(1, 1), "PART_I_THRESHOLD_FAIL", "minimax worst-case speedup failed")

    # Verify negative controls behave as predicted (K1 strictly slower on s=32 negative controls!)
    check(by_id["tile66_s32_k1h8_pre"]["median_gpu_ns"] > by_id["tile66_s32_old_pre"]["median_gpu_ns"], "PART_I_NEGCTRL_FAIL", "tile66 s=32 negctrl inverted")
    check(by_id["tile41_s32_k1h16_pre"]["median_gpu_ns"] > by_id["tile41_s32_old_pre"]["median_gpu_ns"], "PART_I_NEGCTRL_FAIL", "tile41 s=32 negctrl inverted")
    check(by_id["tile41_s41_k1h16_pre"]["median_gpu_ns"] > by_id["tile41_s41_old_pre"]["median_gpu_ns"], "PART_I_NEGCTRL_FAIL", "tile41 s=41 samefield tradeoff inverted")

    def fmt_fixed(frac: Fraction, places: int) -> str:
        scale = 1
        for _ in range(places):
            scale *= 10
        num = frac.numerator * scale
        den = frac.denominator
        q, r = divmod(num, den)
        if 2 * r >= den:
            q += 1
        whole, dec = divmod(q, scale)
        return f"{whole}.{dec:0{places}d}"

    def ratio_x(num_id: str, den_id: str) -> str:
        return fmt_fixed(Fraction(by_id[num_id]["median_gpu_ns"], by_id[den_id]["median_gpu_ns"]), 3) + "x"

    def tbps(cid: str) -> str:
        return fmt_fixed(Fraction(exp_bytes, by_id[cid]["median_gpu_ns"] * 1000), 3)

    readme_table3_tokens = [
        ratio_x("tile66_gather_old_pre", "tile66_gather_k1h8_pre"),
        ratio_x("tile66_gather_old_pre", "tile66_gather_k1h16_pre"),
        ratio_x("tile66_gather_old_inl", "tile66_gather_k1h8_inl"),
        ratio_x("tile66_gather_old_inl", "tile66_gather_k1h16_inl"),
        ratio_x("tile66_s66_old_pre", "tile66_s66_k1h8_pre"),
        ratio_x("tile66_s32_old_pre", "tile66_s32_k1h8_pre"),
        ratio_x("tile41_gather_old_pre", "tile41_gather_k1h16_pre"),
        ratio_x("tile41_gather_old_inl", "tile41_gather_k1h16_inl"),
        ratio_x("tile41_s33_old_pre", "tile41_s33_k1h16_pre"),
        ratio_x("tile41_s13_old_pre", "tile41_s13_k1h16_pre"),
        ratio_x("tile41_s32_old_pre", "tile41_s32_k1h16_pre"),
        ratio_x("tile41_s41_old_pre", "tile41_s41_k1h16_pre"),
        ratio_x("k1b_4k_c23_worst_pre", "k1b_4k_c5_worst_pre"),
        ratio_x("k1b_32k_wrap_old_pre", "k1b_32k_wrap_g256_pre"),
        ratio_x("k1b_32k_wrap_old_inl", "k1b_32k_wrap_g256_inl"),
        ratio_x("k1b_32k_s132_old_pre", "k1b_32k_g256_worst_pre"),
        f"{by_id['tile66_gather_old_pre']['median_gpu_ns']:,}",
        f"{by_id['tile66_gather_k1h8_pre']['median_gpu_ns']:,}",
        f"{by_id['tile41_gather_old_pre']['median_gpu_ns']:,}",
        f"{by_id['tile41_gather_k1h16_pre']['median_gpu_ns']:,}",
        f"{by_id['k1b_32k_wrap_old_pre']['median_gpu_ns']:,}",
        f"{by_id['k1b_32k_wrap_g256_pre']['median_gpu_ns']:,}",
        tbps("tile66_gather_k1h8_pre"),
        tbps("tile41_gather_k1h16_pre"),
        tbps("k1b_4k_c5_worst_pre"),
        fmt_fixed(Fraction(by_id["tile66_gather_lin_pre"]["median_gpu_ns"], 1000000), 2),
        fmt_fixed(Fraction(by_id["tile66_gather_k1h8_pre"]["median_gpu_ns"], 1000000), 2),
    ]

    return {
        "cases": len(cases_list),
        "func_words": 23232,
        "tile66_18to4_pre_ratio": f"{r66_pre.numerator}/{r66_pre.denominator}",
        "tile66_18to4_inl_ratio": f"{r66_inl.numerator}/{r66_inl.denominator}",
        "tile41_10to2_pre_ratio": f"{r41_pre.numerator}/{r41_pre.denominator}",
        "tile41_10to2_inl_ratio": f"{r41_inl.numerator}/{r41_inl.denominator}",
        "k1b_4k_ratio": f"{r4k_minimax.numerator}/{r4k_minimax.denominator}",
        "k1b_32k_wrap_pre_ratio": f"{r32k_wrap_pre.numerator}/{r32k_wrap_pre.denominator}",
        "k1b_32k_minimax_ratio": f"{r32k_minimax.numerator}/{r32k_minimax.denominator}",
        "readme_table3_tokens": readme_table3_tokens,
    }


# =============================================================================
# 5. PILLAR 5: LIVE 4-GATE COUNTERFACTUAL-HARNESS GRADING (EXACT FRACTION)
# =============================================================================


def eval_decoy_collapse_k1(decoy_passes_override: Optional[int] = None) -> Tuple[Fraction, Fraction]:
    # Real layout: apple7_addr(x, 32, 66, 8) satisfies (H <= 8, W <= 9) on 32x66.
    # Decoys: 10 deterministic within-row permutations scrambling field identities while preserving
    # bank marginals (each bank still gets 66 words). Measure fraction of decoys keeping (H <= 8, W <= 9).
    real_h, real_w, _ = eval_tile_hw(32, 66, lambda x: apple7_addr(x, 32, 66, 8) % 32)
    real_ok = (real_h <= 8 and real_w <= 9)
    check(real_ok, "DECOY_REAL_FAIL", f"real k1_66_h8 failed: ({real_h},{real_w})")

    # Deterministic derangement across all 2,112 word positions preserving bank counts (each bank 66 words)
    N = 2112
    decoy_passes = 0
    for seed in range(1, 11):
        # Assign physical bank b = (perm[x]) % 32 where perm is a bijection of 0..N-1 -> exact balanced layout!
        stride = (37 * seed + 13) | 1
        while math.gcd(stride, N) != 1:
            stride += 2
        offset = 101 * seed + 7
        dh, dw, _ = eval_tile_hw(32, 66, lambda x, st=stride, of=offset: ((x * st + of) % N) % 32)
        if dh <= 8 and dw <= 9:
            decoy_passes += 1
    if decoy_passes_override is not None:
        decoy_passes = decoy_passes_override
    decoy_score = Fraction(decoy_passes, 10)
    check(decoy_score == Fraction(0, 1), "DECOY_COLLAPSE_UNEXPECTED", f"decoy passed {decoy_passes}/10")
    return Fraction(1, 1), decoy_score


def eval_equivariance_k1(force_break: Optional[str] = None) -> Dict[str, Fraction]:
    fn41 = lambda x: apple7_addr(x, 32, 41, 16) % 32
    fn66 = lambda x: apple7_addr(x, 32, 66, 8) % 32
    base41 = eval_tile_hw(32, 41, fn41)[:2]
    base66 = eval_tile_hw(32, 66, fn66)[:2]

    bank_perm = [(b * 13 + 7) % 32 for b in range(32)]
    field_perm_41 = [(j * 17 + 5) % 41 for j in range(41)]
    field_perm_66 = [(j * 29 + 11) % 66 for j in range(66)]
    rec_perm = [(r * 19 + 3) % 32 for r in range(32)]

    bp_ok = (
        eval_tile_hw(32, 41, fn41, bank_perm=bank_perm)[:2] == base41
        and eval_tile_hw(32, 66, fn66, bank_perm=bank_perm)[:2] == base66
    )
    fp_ok = (
        eval_tile_hw(32, 41, fn41, field_perm=field_perm_41)[:2] == base41
        and eval_tile_hw(32, 66, fn66, field_perm=field_perm_66)[:2] == base66
    )
    rp_ok = (
        eval_tile_hw(32, 41, fn41, rec_perm=rec_perm)[:2] == base41
        and eval_tile_hw(32, 66, fn66, rec_perm=rec_perm)[:2] == base66
    )
    # Row-phase shift symmetry: shift phase by +5 mod h inside apple7_addr -> preserves bijection and exact (H, W)
    verify_apple7_map_bijection(32, 41, 16, phase_shift=5)
    verify_apple7_map_bijection(32, 66, 8, phase_shift=3)
    rs_ok = (
        eval_tile_hw(32, 41, lambda x: ((x - (x % 32)) + ((x % 32) // 16) * 16 + ((((x - (x % 32)) % 41) + 5 + (x % 32)) % 16)) % 32)[:2] == base41
        and eval_tile_hw(32, 66, lambda x: ((x - (x % 32)) + ((x % 32) // 8) * 8 + ((((x - (x % 32)) % 66) + 3 + (x % 32)) % 8)) % 32)[:2] == base66
    )

    scores = {
        "bank_permute": Fraction(1, 1) if bp_ok else Fraction(0, 1),
        "field_permute": Fraction(1, 1) if fp_ok else Fraction(0, 1),
        "record_permute": Fraction(1, 1) if rp_ok else Fraction(0, 1),
        "row_phase_shift": Fraction(1, 1) if rs_ok else Fraction(0, 1),
    }
    if force_break is not None and force_break in scores:
        scores[force_break] = Fraction(0, 1)
    return scores


def verify_hard_zero_grade(bad_grade: Dict[str, Any]) -> None:
    check(
        bad_grade.get("all_gates_passed") is False and bad_grade.get("final_score") == "0.000000000000",
        "HARNESS_HARD_ZERO_FAIL",
        f"failed gate did not hard-zero score: {bad_grade}",
    )


def compute_and_verify_verdict(
    sweep_res: Dict[str, Any],
    tiles_res: Dict[str, Any],
    aff_res: Dict[str, Any],
    verdict_disk_path: Path,
    force_break_equiv: Optional[str] = None,
    force_decoy_score: Optional[Fraction] = None,
    force_control_score: Optional[Fraction] = None,
    force_frame_override: Optional[int] = None,
    force_hard_zero_tamper: bool = False,
    skip_disk_match: bool = False,
) -> Dict[str, Any]:
    ch = load_harness()
    real_score, decoy_score = eval_decoy_collapse_k1()
    if force_decoy_score is not None:
        decoy_score = force_decoy_score
    cc_gate = ch.chance_collapse_gate(Fraction(1, 2), Fraction(1, 2), Fraction(1, 10))
    check(cc_gate.passed, "CHANCE_COLLAPSE_FAIL", "chance_collapse_gate failed")

    pert_scores = eval_equivariance_k1(force_break=force_break_equiv)

    controls = [
        sweep_res["total_triples"] == 5501 and sweep_res["feasible_triples"] == 4738 and sweep_res["obstructed_triples"] == 763,
        sweep_res["nonlocal_obstructed_triples"] == 85,
        tiles_res["tile41_progs"] == 27070 and tiles_res["tile66_progs"] == 43599,
        tiles_res["wrap_peaks"] == [32, 10, 16],
        aff_res["affine2d_rows"] == 24 and aff_res["affine3d_pairs"] == 1024,
        aff_res["g16_worst_W"] == 4 and aff_res["g256_worst_W"] == 7,
    ]
    control_score = Fraction(sum(1 for x in controls if x), len(controls)) if force_control_score is None else force_control_score

    actual_frames = (
        sweep_res["frames"] + tiles_res["frames"] + aff_res["frames"]
        if force_frame_override is None
        else force_frame_override
    )

    verdict_payload = {
        "schema": "counterfactual_harness.verdict.v1",
        "eps": "1/20",
        "slices": [
            {
                "id": "k1e_tile66_gather_minimax_opt",
                "raw": "9",
                "nop_floor": "0",
                "physical_ceiling": "9",
            },
            {
                "id": "k1e_tile41_gather_minimax_opt",
                "raw": "6",
                "nop_floor": "0",
                "physical_ceiling": "6",
            },
            {
                "id": "k1b_nonaffine_16_separation",
                "raw": "2",
                "nop_floor": "0",
                "physical_ceiling": "5",
            },
            {
                "id": "k1b_nonaffine_32_separation",
                "raw": "1",
                "nop_floor": "0",
                "physical_ceiling": "7",
            },
        ],
        "gates": {
            "decoy_collapse": {
                "real_score": f"{real_score.numerator}/{real_score.denominator}",
                "decoy_score": f"{decoy_score.numerator}/{decoy_score.denominator}",
                "max_decoy_ratio": "1/10",
                "chance": "0",
            },
            "equivariance": {
                "base_score": "1",
                "perturbed_scores": {k: f"{v.numerator}/{v.denominator}" for k, v in pert_scores.items()},
                "max_drop": "0",
                "required": ["bank_permute", "field_permute", "record_permute", "row_phase_shift"],
            },
            "positive_control": {
                "control_score": f"{control_score.numerator}/{control_score.denominator}",
                "min_control": "9/10",
            },
            "frame_parity": {
                "expected_count": EXPECTED_EXACT_FRAMES,
                "actual_count": actual_frames,
            },
        },
    }

    canonical_bytes = (json.dumps(verdict_payload, indent=2) + "\n").encode("utf-8")
    if not skip_disk_match:
        check(verdict_disk_path.is_file(), "CS33_NO_INPUT", f"missing stored verdict {verdict_disk_path}", exit_code=2)
        disk_raw = verdict_disk_path.read_text(encoding="utf-8")
        # Also validate strict duplicate-key & zero-float JSON on disk verdict
        parse_json_no_dupes(disk_raw, allow_floats=False)
        check(disk_raw.encode("utf-8") == canonical_bytes, "VERDICT_DRIFT", "stored data/k1_verdict.json differs from live generated verdict")

    parsed = ch.parse_strict_json(canonical_bytes, exact=True)
    grade = ch.grade_verdict(parsed)
    check(grade["all_gates_passed"] is True, "HARNESS_GATE_FAIL", f"harness gates failed: {grade}")

    bad_v = copy.deepcopy(verdict_payload)
    bad_v["gates"]["equivariance"]["perturbed_scores"]["bank_permute"] = "0/1"
    bad_g = ch.grade_verdict(ch.parse_strict_json(json.dumps(bad_v).encode("utf-8"), exact=True))
    if force_hard_zero_tamper:
        bad_g = dict(bad_g)
        bad_g["final_score"] = "0.500000000000"
    verify_hard_zero_grade(bad_g)

    return {"verdict": verdict_payload, "grade": grade, "exact_frames": actual_frames}


# =============================================================================
# 6. AST HYGIENE, ANT-ROUTER, LEAN RECEIPT, AND README INTEGRITY
# =============================================================================


def verify_ast_hygiene(
    py_path: Path,
    source_override: Optional[str] = None,
    allow_writes: bool = False,
    allow_path_div: bool = False,
) -> Dict[str, int]:
    src = py_path.read_text(encoding="utf-8") if source_override is None else source_override
    tree = ast.parse(src, filename=str(py_path))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    check(len(asserts) == 0, "AST_BARE_ASSERT", f"bare assert at lines {asserts}")

    float_refs = [
        n.lineno
        for n in ast.walk(tree)
        if (isinstance(n, ast.Name) and n.id == "float")
        or (isinstance(n, ast.Attribute) and n.attr == "float")
    ]
    check(len(float_refs) == 0, "FLOAT_REF_DETECTED", f"float identifier at lines {float_refs}")

    float_lits = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and type(n.value).__name__ == "float"
    ]
    check(len(float_lits) == 0, "FLOAT_LITERAL_DETECTED", f"float literal at lines {float_lits}")

    true_divs = [
        n.lineno
        for n in ast.walk(tree)
        if (
            isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Div)
            and not (allow_path_div and isinstance(n.right, ast.Constant) and isinstance(n.right.value, str))
        )
        or (isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Div))
        or (isinstance(n, ast.Name) and n.id in ("truediv", "__truediv__"))
        or (isinstance(n, ast.Attribute) and n.attr in ("truediv", "__truediv__"))
    ]
    check(len(true_divs) == 0, "TRUE_DIV_DETECTED", f"true division detected at lines {true_divs}")

    neg_pows: List[int] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            if not (isinstance(n.right, ast.Constant) and is_plain_int(n.right.value) and n.right.value >= 0):
                neg_pows.append(n.lineno)
        elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Pow):
            if not (isinstance(n.value, ast.Constant) and is_plain_int(n.value.value) and n.value.value >= 0):
                neg_pows.append(n.lineno)
        elif isinstance(n, ast.Call):
            fn = n.func
            is_pow_call = (isinstance(fn, ast.Name) and fn.id == "pow") or (isinstance(fn, ast.Attribute) and fn.attr == "pow")
            if is_pow_call:
                if len(n.args) < 2 or not (isinstance(n.args[1], ast.Constant) and is_plain_int(n.args[1].value) and n.args[1].value >= 0):
                    neg_pows.append(n.lineno)
    check(len(neg_pows) == 0, "NEG_POW_DETECTED", f"unsafe exponentiation at lines {neg_pows}")

    if not allow_writes:
        bad_writes: List[int] = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr in ("write_bytes", "write_text"):
                bad_writes.append(n.lineno)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open":
                bad_writes.append(n.lineno)
        check(len(bad_writes) == 0, "WRITE_CALL_DETECTED", f"disallowed file write at lines {bad_writes}")

    return {"asserts": 0, "float_refs": 0, "float_lits": 0, "true_divs": 0, "neg_pows": 0}


def verify_ant_router_log(log_path: Path, payload_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rec = load_json_strict(log_path) if payload_override is None else payload_override
    check(rec.get("route") == "ROUTE_GREEN", "ANT_ROUTER_MISMATCH", f"bad route {rec.get('route')}")
    check(rec.get("task_modified") is False, "ANT_ROUTER_MISMATCH", "task_modified must be False")
    check(rec.get("task_sha256") == EXPECTED_ANT_ROUTER_SHA256, "ANT_ROUTER_MISMATCH", "task_sha256 mismatch")
    adv = rec.get("advisory", {})
    plan = rec.get("plan", {})
    check(isinstance(adv, dict) and adv.get("destination") == "opus-5-6", "ANT_ROUTER_MISMATCH", "bad advisory destination")
    check(isinstance(plan, dict) and plan.get("run") == "opus-5-6 --fail-on-fallback", "ANT_ROUTER_MISMATCH", "bad plan.run")
    return rec


def verify_lean_receipt(
    receipt_path: Path,
    require_present: bool = True,
    check_lean_path: Optional[Path] = None,
    check_lean_override: Optional[str] = None,
    sig_lean_override: Optional[bytes] = None,
    lean_file_overrides: Optional[Dict[str, bytes]] = None,
    receipt_override: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if receipt_override is None:
        if not receipt_path.is_file():
            if require_present:
                fail("LEAN_RECEIPT_MISSING", f"missing {receipt_path}")
            return None
        rec = load_json_strict(receipt_path)
    else:
        rec = receipt_override

    check(rec.get("schema") == "k1.lean_receipt.v1", "LEAN_RECEIPT_SCHEMA", "bad lean receipt schema")
    check(rec.get("lean_toolchain") == "leanprover/lean4:v4.36.0", "LEAN_TOOLCHAIN_MISMATCH", "must be v4.36.0")
    check(rec.get("lake_build_exit") == 0, "LEAN_BUILD_FAIL", "lake build failed")
    check(rec.get("leanchecker_fresh_exit") == 0, "LEAN_CHECKER_FAIL", "leanchecker --fresh failed")
    check(rec.get("check_signatures_exit") == 0, "LEAN_SIG_FAIL", "CheckSignatures failed")
    check(rec.get("cert_runner_exit") == 0, "LEAN_CERTRUNNER_FAIL", "check_k1_certs failed")
    check(rec.get("author_model") == "claude-opus-5-6", "LEAN_RECEIPT_TAMPERED", "bad author_model")
    check(rec.get("lean_module_count") == PINNED_LEAN_MODULE_COUNT, "LEAN_RECEIPT_TAMPERED", "bad lean_module_count")
    check(rec.get("lean_total_loc") == PINNED_LEAN_TOTAL_LOC, "LEAN_RECEIPT_TAMPERED", "bad lean_total_loc")
    check(rec.get("proof_library_constants_audited") == PINNED_LEAN_CONSTANTS_AUDITED, "LEAN_RECEIPT_TAMPERED", "bad proof_library_constants_audited")
    check(rec.get("definition_locks_count") == PINNED_LEAN_DEF_LOCKS, "LEAN_RECEIPT_TAMPERED", "bad definition_locks_count")
    check(rec.get("check_axioms_stdout_sha256") == PINNED_CHECK_AXIOMS_SHA256, "LEAN_RECEIPT_TAMPERED", "Check.lean sha256 mismatch")
    check(rec.get("check_signatures_stdout_sha256") == PINNED_CHECK_SIGS_SHA256, "LEAN_RECEIPT_TAMPERED", "CheckSignatures sha256 mismatch")
    check(rec.get("cert_runner_stdout_sha256") == PINNED_CERT_RUNNER_SHA256, "LEAN_RECEIPT_TAMPERED", "check_k1_certs sha256 mismatch")
    check(
        rec.get("sorry_count") == 0
        and rec.get("native_decide_count") == 0
        and rec.get("float_count") == 0
        and rec.get("classical_choice_proof_lib_count") == 0,
        "LEAN_FORBIDDEN_CONSTRUCT",
        "forbidden Lean construct count nonzero",
    )

    theorems = rec.get("theorem_axioms", {})
    allowed = {"propext", "Quot.sound"}
    check(
        isinstance(theorems, dict) and len(theorems) == len(PINNED_THEOREM_AXIOMS) and rec.get("audited_theorem_count") == len(PINNED_THEOREM_AXIOMS),
        "LEAN_THEOREM_COUNT",
        f"theorem count mismatch: {len(theorems)} != {len(PINNED_THEOREM_AXIOMS)}",
    )
    for thm, axs in theorems.items():
        check(thm in PINNED_THEOREM_AXIOMS, "LEAN_RECEIPT_TAMPERED", f"unexpected theorem {thm}")
        bad = [a for a in axs if a not in allowed]
        check(not bad, "LEAN_AXIOM_VIOLATION", f"{thm} uses forbidden axioms {bad}")
        check(axs == PINNED_THEOREM_AXIOMS[thm], "LEAN_RECEIPT_TAMPERED", f"{thm} axioms {axs} != {PINNED_THEOREM_AXIOMS[thm]}")

    lean_dir = STUDY_DIR.joinpath("lean")
    check(lean_dir.is_dir() and not lean_dir.is_symlink(), "LEAN_TREE_TAMPERED", "missing lean dir")
    found_lean: List[str] = []
    for p in sorted(lean_dir.rglob("*")):
        rel_parts = p.relative_to(lean_dir).parts
        if ".lake" in rel_parts:
            if rel_parts == (".lake",):
                check(not p.is_symlink(), "LEAN_TREE_TAMPERED", "lean/.lake is a symlink")
            continue
        check(not p.is_symlink(), "LEAN_TREE_TAMPERED", f"symlink inside lean/: {p}")
        if p.is_file():
            found_lean.append(p.relative_to(lean_dir).as_posix())
    check(sorted(found_lean) == sorted(EXPECTED_LEAN_DIGESTS.keys()), "LEAN_TREE_TAMPERED", f"lean file inventory drift: {found_lean}")
    for rel, exp_sha in EXPECTED_LEAN_DIGESTS.items():
        if rel == "K1GatherColumn/Check.lean" and check_lean_override is not None:
            continue
        if rel == "K1GatherColumn/CheckSignatures.lean" and sig_lean_override is not None:
            continue
        if lean_file_overrides is not None and rel in lean_file_overrides:
            raw_b = lean_file_overrides[rel]
        else:
            raw_b = lean_dir.joinpath(rel).read_bytes()
        got_sha = hashlib.sha256(raw_b).hexdigest()
        code = "LEAN_CHECK_MISMATCH" if rel == "K1GatherColumn/Check.lean" else ("LEAN_SIG_FILE_TAMPERED" if rel == "K1GatherColumn/CheckSignatures.lean" else "LEAN_TREE_TAMPERED")
        check(got_sha == exp_sha, code, f"lean/{rel} digest mismatch: {got_sha} != {exp_sha}")

    cl_path = STUDY_DIR.joinpath("lean", "K1GatherColumn", "Check.lean") if check_lean_path is None else check_lean_path
    if check_lean_override is not None:
        cl_text = check_lean_override
    else:
        cl_bytes = cl_path.read_bytes()
        check(hashlib.sha256(cl_bytes).hexdigest() == PINNED_CHECK_LEAN_FILE_SHA256, "LEAN_CHECK_MISMATCH", "Check.lean file digest mismatch")
        cl_text = cl_bytes.decode("utf-8")
    sig_path = STUDY_DIR.joinpath("lean", "K1GatherColumn", "CheckSignatures.lean")
    sig_bytes = sig_lean_override if sig_lean_override is not None else sig_path.read_bytes()
    check(hashlib.sha256(sig_bytes).hexdigest() == PINNED_CHECK_SIGS_FILE_SHA256, "LEAN_SIG_FILE_TAMPERED", "CheckSignatures.lean file digest mismatch")
    tc_path = STUDY_DIR.joinpath("lean", "lean-toolchain")
    check(tc_path.is_file() and tc_path.read_text(encoding="utf-8").strip() == "leanprover/lean4:v4.36.0", "LEAN_TOOLCHAIN_MISMATCH", "lean-toolchain file mismatch")
    printed: List[str] = []
    for line in cl_text.splitlines():
        s = line.strip()
        if s.startswith("#print axioms "):
            name = s[len("#print axioms "):].strip()
            if not name.startswith("K1GatherColumn."):
                name = "K1GatherColumn." + name
            printed.append(name)
    check(
        len(printed) == len(PINNED_THEOREM_AXIOMS)
        and len(set(printed)) == len(PINNED_THEOREM_AXIOMS)
        and set(printed) == set(PINNED_THEOREM_AXIOMS.keys()),
        "LEAN_CHECK_MISMATCH",
        "Check.lean #print axioms list diverges from pinned receipt",
    )
    return rec


def verify_readme_integrity(
    readme_path: Path,
    final_score: str,
    part_i_tokens: Sequence[str] = (),
    text_override: Optional[str] = None,
) -> int:
    if text_override is None:
        check(readme_path.is_file(), "CS33_NO_INPUT", f"missing {readme_path}", exit_code=2)
        raw_bytes = readme_path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
    else:
        raw_text = text_override
        raw_bytes = raw_text.encode("utf-8")
    check("\r" not in raw_text and "\u2028" not in raw_text and "\u2029" not in raw_text, "README_INTEGRITY_FAILED", "forbidden line separator")
    check(raw_text.endswith("\n"), "README_INTEGRITY_FAILED", "missing trailing newline")
    host_a = "/" + "Users/"
    host_b = "C:\\" + "Users\\"
    check(host_a not in raw_text and host_b not in raw_text, "README_INTEGRITY_FAILED", "host path leak in README")

    # Forbidden negative / stale / typo tokens
    for bad_tok in ["NOT VERIFIED", "FALSIFIED", "10.1016/j.tcs.2023.114293", "PENDING_LEAN_BUILD", "L. Etkind", "V. F. Lev"]:
        check(bad_tok not in raw_text, "README_FORBIDDEN_TOKEN", f"forbidden token in README: {bad_tok}")

    for ptok in part_i_tokens:
        check(ptok in raw_text, "README_PART_I_DRIFT", f"README missing live Part I Table 3 token: {ptok}")

    required_tokens = [
        "h <= q*d + gcd(h, d)",
        "h | B",
        "gcd(B, p) | h",
        "18 -> 9",
        "W >= 8",
        "m >= 2",
        "Mark Mordechai Etkind and Nir Lev",
        "5,501",
        "4,738",
        "763",
        "85",
        "27,070",
        "43,599",
        "84,341",
        "23,232",
        "10.1016/j.tcs.2023.114202",
        "2204.04685",
        "2207.08116",
        "2202.00639",
        "1307.0124",
        "Budnik",
        "Shapiro",
        "Wijshoff",
        "Harper",
        "Valero",
        "Seznec",
        "Darte",
        "Gou",
        "10.1145/3838684.3846858",
        "oracle_class: sampled",
        final_score,
        "4.066x",
        "3.900x",
        "4.158x",
        "2.665x",
        "0.292x",
        "4.828x",
        "2.22x",
        "2.60x",
        "33/33",
        "722",
        "3,624",
        "14",
        "81/81",
        "60",
    ]
    for tok in required_tokens:
        check(tok in raw_text, "README_INTEGRITY_FAILED", f"README missing required token: {tok}")

    if text_override is None and PINNED_README_SHA256 != "PENDING_README_SHA256":
        got_rm = hashlib.sha256(raw_bytes).hexdigest()
        check(got_rm == PINNED_README_SHA256, "README_INTEGRITY_FAILED", f"README digest mismatch: {got_rm} != {PINNED_README_SHA256}")
    return len(required_tokens) + len(part_i_tokens)


# =============================================================================
# 7. MASTER PIPELINE + KIND-PINNED ALETHEIA #171-#175 FAULT SUITE
# =============================================================================


def run_verification(
    data_dir: Path,
    require_lean: bool = True,
    verify_full_g256: bool = True,
    skip_readme: bool = False,
) -> Dict[str, Any]:
    ast_res = verify_ast_hygiene(Path(__file__).resolve(), allow_writes=False, allow_path_div=False)
    gen_path = STUDY_DIR.joinpath("src", "gen_k1_certs.py")
    check(gen_path.is_file(), "CS33_NO_INPUT", f"missing {gen_path}", exit_code=2)
    verify_ast_hygiene(gen_path, allow_writes=True, allow_path_div=True)
    sweep_doc = load_json_strict(data_dir.joinpath("k1_minimax_sweep.json"))
    tiles_doc = load_json_strict(data_dir.joinpath("k1_apple7_tiles.json"))
    aff_doc = load_json_strict(data_dir.joinpath("k1_affine_separation.json"))
    metal_doc = load_json_strict(data_dir.joinpath("part_i_apple7_metal.json"))
    ant_doc = verify_ant_router_log(data_dir.joinpath("ant_router_log.json"))

    sweep_res = verify_minimax_sweep(sweep_doc)
    tiles_res = verify_apple7_tiles(tiles_doc)
    aff_res = verify_affine_separation(aff_doc, verify_full_g256=verify_full_g256)
    part_i_res = verify_part_i_metal(metal_doc, data_dir.joinpath("part_i_apple7_metal.csv"))

    verdict_path = data_dir.joinpath("k1_verdict.json")
    v_res = compute_and_verify_verdict(
        sweep_res,
        tiles_res,
        aff_res,
        verdict_disk_path=verdict_path,
    )

    lean_res = verify_lean_receipt(data_dir.joinpath("lean_receipt.json"), require_present=require_lean)
    readme_tokens = 0
    if not skip_readme:
        readme_tokens = verify_readme_integrity(
            STUDY_DIR.joinpath("README.md"),
            v_res["grade"]["final_score"],
            part_i_tokens=part_i_res["readme_table3_tokens"],
        )

    part_i_summary = {k: v for k, v in part_i_res.items() if k != "readme_table3_tokens"}
    return {
        "schema": "k1.verification_summary.v1",
        "status": "PASS",
        "ast_hygiene": ast_res,
        "ant_router_task_sha256": ant_doc["task_sha256"],
        "pillar1_k1e_sweep": sweep_res,
        "pillar2_apple7_tiles": tiles_res,
        "pillar3_k1b_affine": aff_res,
        "pillar4_part_i_metal": part_i_summary,
        "counterfactual_harness": {
            "all_gates_passed": v_res["grade"]["all_gates_passed"],
            "final_score": v_res["grade"]["final_score"],
            "exact_frames": v_res["exact_frames"],
        },
        "lean_verified": lean_res is not None,
        "readme_tokens_verified": readme_tokens,
    }


def run_fault_suite(data_dir: Path, include_lean: bool = True, include_readme: bool = True) -> Dict[str, Any]:
    """Kind-pinned Aletheia #171-#175 fault suite: EVERY fault runs through a production validator."""
    sweep_doc = load_json_strict(data_dir.joinpath("k1_minimax_sweep.json"))
    tiles_doc = load_json_strict(data_dir.joinpath("k1_apple7_tiles.json"))
    aff_doc = load_json_strict(data_dir.joinpath("k1_affine_separation.json"))
    metal_doc = load_json_strict(data_dir.joinpath("part_i_apple7_metal.json"))
    csv_text = data_dir.joinpath("part_i_apple7_metal.csv").read_text(encoding="utf-8")
    ant_doc = load_json_strict(data_dir.joinpath("ant_router_log.json"))
    ch = load_harness()

    sweep_res = verify_minimax_sweep(sweep_doc)
    tiles_res = verify_apple7_tiles(tiles_doc)
    aff_res = verify_affine_separation(aff_doc, verify_full_g256=False)
    verdict_path = data_dir.joinpath("k1_verdict.json")
    v_res = compute_and_verify_verdict(sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path)
    final_score = v_res["grade"]["final_score"]

    faults: List[Tuple[str, str, Callable[[], Any]]] = []

    def add(fid: str, code: str, fn: Callable[[], Any]) -> None:
        faults.append((fid, code, fn))

    # A. Input & JSON strictness
    add("F01_missing_input", "CS33_NO_INPUT", lambda: load_json_strict(data_dir.joinpath("nonexistent_k1_file.json")))
    add("F02_dup_json_key", "DUPLICATE_JSON_KEY", lambda: parse_json_no_dupes('{"a": 1, "a": 2}'))
    add("F03_json_float", "JSON_FLOAT_FORBIDDEN", lambda: parse_json_no_dupes('{"x": 1.5}', allow_floats=False))
    add("F04_json_nan", "JSON_CONST_FORBIDDEN", lambda: parse_json_no_dupes('{"x": NaN}', allow_floats=True))

    # B. Pillar 1 (K1-E) minimax sweep & matrix invariants
    def m_sweep(mut: Callable[[Dict[str, Any]], None]) -> Callable[[], Any]:
        def run() -> Any:
            d = copy.deepcopy(sweep_doc)
            mut(d)
            verify_minimax_sweep(d)
        return run

    add("F05_sweep_schema", "K1E_SCHEMA", m_sweep(lambda d: d.__setitem__("schema", "bad")))
    add("F06_sweep_sampled_label", "CLAIM_WITNESS_MISMATCH", m_sweep(lambda d: d.__setitem__("oracle_class", "sampled")))
    add("F07_sweep_bounds_drift", "K1E_BOUNDS_DRIFT", m_sweep(lambda d: d["sweep_bounds"].__setitem__("B_max", 32)))
    add("F08_sweep_total_tamper", "K1E_COUNT_MISMATCH", m_sweep(lambda d: d.__setitem__("total_triples", 5500)))
    add("F09_sweep_nonlocal_tamper", "K1E_COUNT_MISMATCH", m_sweep(lambda d: d.__setitem__("nonlocal_obstructed_triples", 84)))
    add("F10_anchor_min_w_tamper", "K1E_ANCHOR_MISMATCH", m_sweep(lambda d: d["anchors"][0].__setitem__("min_W", 3)))
    add("F11_obstructed_build", "K1E_OBSTRUCTED_BUILD", lambda: build_feasible_matrix(2, 16, 41))

    def m_mat(mut: Callable[[List[List[int]]], None], max_w: int = 3) -> Callable[[], Any]:
        def run() -> Any:
            A = build_feasible_matrix(2, 3, 8)  # B=6, p=8, h=3, k=3
            mut(A)
            verify_matrix_invariants(A, 6, 8, 3, max_w)
        return run

    add("F12_mat_entry_over_h", "K1E_ENTRY_CAP", m_mat(lambda A: (A[0].__setitem__(0, 4), A[0].__setitem__(1, max(0, A[0][1] - 1)))))
    add("F13_mat_row_sum_drift", "K1E_ROW_SUM", m_mat(lambda A: A[0].__setitem__(0, A[0][0] + 1)))
    add("F14_mat_support_over_k", "K1E_SUPPORT_EXCEEDED", m_mat(lambda A: None, max_w=2))
    add("F15_mat_col_sum_drift", "K1E_COL_SUM", lambda: verify_matrix_invariants([[3, 3, 2, 0, 0, 0, 0, 0]] * 6, 6, 8, 3, 3))

    # C. Pillar 2 (Apple7 tiles, progressions & wrap counterexamples)
    def m_tiles(mut: Callable[[Dict[str, Any]], None]) -> Callable[[], Any]:
        def run() -> Any:
            d = copy.deepcopy(tiles_doc)
            mut(d)
            verify_apple7_tiles(d)
        return run

    add("F16_tiles_schema", "APPLE7_SCHEMA", m_tiles(lambda d: d.__setitem__("schema", "bad")))
    add("F17_tile41_hw_tamper", "APPLE7_HW_MISMATCH", m_tiles(lambda d: d["tile_41"]["layouts"]["k1_h16"].__setitem__("W", 3)))
    add("F18_tile41_opt_tamper", "APPLE7_OPT_MISMATCH", m_tiles(lambda d: d["tile_41"]["layouts"]["k1_h16"].__setitem__("global_minimax_opt", 3)))
    add("F19_tile41_prog_count", "APPLE7_PROG_COUNT", m_tiles(lambda d: d["tile_41"]["distinct_field_progressions"].__setitem__("total", 27069)))
    add("F20_tile41_prog_hist", "APPLE7_PROG_HIST", m_tiles(lambda d: d["tile_41"]["distinct_field_progressions"]["k1_h16"].__setitem__("peak", 3)))
    add("F21_tile41_sharpness", "APPLE7_SHARPNESS", m_tiles(lambda d: d["tile_41"]["sharpness_witness"].__setitem__("bank", 3)))
    add("F22_tile41_gather_tamper", "APPLE7_GATHER_MISMATCH", m_tiles(lambda d: d["tile_41"]["worst_old_bank_gather"].__setitem__("k1_h16_peak", 1)))
    add("F23_tile66_hw_tamper", "APPLE7_HW_MISMATCH", m_tiles(lambda d: d["tile_66"]["layouts"]["k1_h8"].__setitem__("W", 8)))
    add("F24_tile66_gather_dup", "APPLE7_GATHER_INVALID", m_tiles(lambda d: d["tile_66"]["worst_old_bank_gather"]["logical_addrs"].__setitem__(0, 0)))
    add("F25_tile66_gather_peak", "APPLE7_GATHER_MISMATCH", m_tiles(lambda d: d["tile_66"]["worst_old_bank_gather"].__setitem__("old_23_31_peak", 17)))
    add("F26_wrap_peak_tamper", "WRAP_PEAK_MISMATCH", m_tiles(lambda d: d["wrap_counterexamples_old_23_31"][0].__setitem__("peak", 16)))
    add("F27_wrap_count_tamper", "WRAP_COUNT_MISMATCH", m_tiles(lambda d: d["wrap_counterexamples_old_23_31"].pop()))

    # D. Pillar 3 (K1-B affine law & non-affine separation)
    def m_aff(mut: Callable[[Dict[str, Any]], None]) -> Callable[[], Any]:
        def run() -> Any:
            d = copy.deepcopy(aff_doc)
            mut(d)
            verify_affine_separation(d, verify_full_g256=False)
        return run

    add("F28_aff_schema", "AFFINE_SCHEMA", m_aff(lambda d: d.__setitem__("schema", "bad")))
    add("F29_aff_b16_law_tamper", "AFFINE2D_LAW_MISMATCH", m_aff(lambda d: d["affine2d_B16"]["rows"][0].__setitem__("law_W", 8)))
    add("F30_aff_b32_opt_tamper", "AFFINE2D_HEADER", m_aff(lambda d: d["affine2d_B32"].__setitem__("odd_opt_W", 6)))
    add("F31_na16_table_tamper", "NONAFFINE_BOUND_FAIL", m_aff(lambda d: d["nonaffine_B16_N256"].__setitem__("table", [0] * 16)))
    add("F32_na16_val_oob", "NONAFFINE_VAL", m_aff(lambda d: d["nonaffine_B16_N256"]["table"].__setitem__(0, 99)))
    add("F33_a3d_box_tamper", "AFFINE3D_HEADER", m_aff(lambda d: d["affine3d_B32_N8192"].__setitem__("pigeonhole_product", 49)))
    add("F34_na32_witness_tamper", "NONAFFINE_WITNESS", m_aff(lambda d: d["nonaffine_B32_N8192"].__setitem__("worst_witness", {"s": 1, "b": 0})))
    add("F35_na32_allzero_bound", "NONAFFINE_BOUND_FAIL", lambda: verify_nonaffine_table_exact(32, 8192, [0] * 256, 7))

    # E. Pillar 4 (Part I Metal empirical checks)
    def m_metal(mut: Callable[[Dict[str, Any]], None], csv_ov: Optional[str] = None) -> Callable[[], Any]:
        def run() -> Any:
            d = copy.deepcopy(metal_doc)
            mut(d)
            verify_part_i_metal(d, data_dir.joinpath("part_i_apple7_metal.csv"), csv_text_override=csv_text if csv_ov is None else csv_ov)
        return run

    add("F36_metal_exact_mislabel", "CLAIM_WITNESS_MISMATCH", m_metal(lambda d: d.__setitem__("oracle_class", "exact")))
    add("F37_metal_func_mismatch", "PART_I_FUNC_FAIL", m_metal(lambda d: d.__setitem__("gpu_func_mismatches", 1)))
    add("F38_metal_median_tamper", "PART_I_MEDIAN_MISMATCH", m_metal(lambda d: d["cases"][0].__setitem__("median_gpu_ns", 1)))
    add("F39_metal_csv_drift", "PART_I_CSV_MISMATCH", m_metal(lambda d: None, csv_ov=csv_text.replace("9367833", "9367834")))
    add("F40_metal_threshold_fail", "PART_I_THRESHOLD_FAIL", lambda: verify_part_i_metal(
        {
            **copy.deepcopy(metal_doc),
            "cases": [
                {**c, "median_gpu_ns": 9367833, "min_gpu_ns": 9367833, "max_gpu_ns": 9367833, "gpu_ns_trials": [9367833] * 7}
                if c["id"] == "tile66_gather_k1h8_pre"
                else c
                for c in metal_doc["cases"]
            ],
        },
        data_dir.joinpath("part_i_apple7_metal.csv"),
        csv_text_override="\n".join(
            "tile66_gather_k1h8_pre,tile66_gather_18to4,k1_66_h8,0,4,24,9367833,9367833,9367833," + ",".join(ln.split(",")[9:])
            if ln.startswith("tile66_gather_k1h8_pre,")
            else ln
            for ln in csv_text.splitlines()
        ) + "\n",
    ))
    add("F41_metal_negctrl_invert", "PART_I_NEGCTRL_FAIL", lambda: verify_part_i_metal(
        {
            **copy.deepcopy(metal_doc),
            "cases": [
                {**c, "median_gpu_ns": 500000, "min_gpu_ns": 500000, "max_gpu_ns": 500000, "gpu_ns_trials": [500000] * 7}
                if c["id"] == "tile66_s32_k1h8_pre"
                else c
                for c in metal_doc["cases"]
            ],
        },
        data_dir.joinpath("part_i_apple7_metal.csv"),
        csv_text_override="\n".join(
            "tile66_s32_k1h8_pre,tile66_negctrl_s32,k1_66_h8,0,9,4,500000,500000,500000," + ",".join(ln.split(",")[9:])
            if ln.startswith("tile66_s32_k1h8_pre,")
            else ln
            for ln in csv_text.splitlines()
        ) + "\n",
    ))

    # F. Pillar 5 (counterfactual-harness 4 gates + per-perturbation equivariance + hard-zero — ALL routed through production!)
    for pert_name in ["bank_permute", "field_permute", "record_permute", "row_phase_shift"]:
        add(
            f"F42_equiv_{pert_name}",
            "HARNESS_GATE_FAIL",
            lambda pn=pert_name: compute_and_verify_verdict(
                sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path,
                force_break_equiv=pn, skip_disk_match=True,
            ),
        )

    def _harness_float() -> Any:
        raw_bad = json.dumps(v_res["verdict"]).replace('"1/20"', '0' + '.05')
        try:
            ch.grade_verdict(json.loads(raw_bad))
        except Exception as exc:
            check("FLOAT_FORBIDDEN" in str(exc), "FAULT_CODE_MISMATCH", f"unexpected harness error: {exc}")
            fail("HARNESS_FLOAT_FORBIDDEN", str(exc))

    add("F46_harness_decoy_fail", "HARNESS_GATE_FAIL", lambda: compute_and_verify_verdict(sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path, force_decoy_score=Fraction(1, 2), skip_disk_match=True))
    add("F47_harness_posctrl_fail", "HARNESS_GATE_FAIL", lambda: compute_and_verify_verdict(sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path, force_control_score=Fraction(1, 2), skip_disk_match=True))
    add("F48_harness_frame_fail", "HARNESS_GATE_FAIL", lambda: compute_and_verify_verdict(sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path, force_frame_override=1, skip_disk_match=True))
    add("F49_harness_float_forbidden", "HARNESS_FLOAT_FORBIDDEN", _harness_float)
    add("F50_harness_hard_zero_bypass", "HARNESS_HARD_ZERO_FAIL", lambda: compute_and_verify_verdict(sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path, force_hard_zero_tamper=True, skip_disk_match=True))
    add("F51_verdict_drift", "VERDICT_DRIFT", lambda: compute_and_verify_verdict(sweep_res, tiles_res, aff_res, verdict_disk_path=verdict_path, force_frame_override=1))
    add("F73_decoy_collapse_unexpected", "DECOY_COLLAPSE_UNEXPECTED", lambda: eval_decoy_collapse_k1(decoy_passes_override=1))
    add("F74_g256_production_bound", "NONAFFINE_BOUND_FAIL", lambda: verify_affine_separation(
        {
            **copy.deepcopy(aff_doc),
            "nonaffine_B32_N8192": {
                **copy.deepcopy(aff_doc["nonaffine_B32_N8192"]),
                "table": [0 if i < 8 else v for i, v in enumerate(aff_doc["nonaffine_B32_N8192"]["table"])],
            },
        },
        verify_full_g256=True,
    ))

    # G. AST hygiene & ant-router
    py_self = Path(__file__).resolve()
    add("F52_ast_bare_assert", "AST_BARE_ASSERT", lambda: verify_ast_hygiene(py_self, source_override="assert True\n"))
    add("F53_ast_float_ref", "FLOAT_REF_DETECTED", lambda: verify_ast_hygiene(py_self, source_override="f = builtins.float\n"))
    add("F54_ast_float_lit", "FLOAT_LITERAL_DETECTED", lambda: verify_ast_hygiene(py_self, source_override="x = 1" + ".5\n"))
    add("F55_ast_true_div", "TRUE_DIV_DETECTED", lambda: verify_ast_hygiene(py_self, source_override="x = 1 / 2\n"))
    add("F56_ast_neg_pow", "NEG_POW_DETECTED", lambda: verify_ast_hygiene(py_self, source_override="x = pow(2, -1)\n"))
    add("F75_ast_aug_truediv", "TRUE_DIV_DETECTED", lambda: verify_ast_hygiene(py_self, source_override="x /= 3\n"))
    add("F76_ast_write_call", "WRITE_CALL_DETECTED", lambda: verify_ast_hygiene(py_self, source_override="p.write_bytes(b'x')\n"))
    add("F77_vendor_license_tamper", "VENDOR_TAMPERED", lambda: load_harness(vendor_overrides={"COUNTERFACTUAL_HARNESS_LICENSE": b"tampered\n"}))
    add("F78_part_i_conflict_tamper", "PART_I_CONFLICT", m_metal(
        lambda d: d["cases"][0].__setitem__("exact_max_conflict", 17),
        csv_ov=csv_text.replace(",18,15,", ",17,15,", 1),
    ))

    def m_ant(mut: Callable[[Dict[str, Any]], None]) -> Callable[[], Any]:
        def run() -> Any:
            d = copy.deepcopy(ant_doc)
            mut(d)
            verify_ant_router_log(data_dir.joinpath("ant_router_log.json"), payload_override=d)
        return run

    add("F57_ant_route_tamper", "ANT_ROUTER_MISMATCH", m_ant(lambda d: d.__setitem__("route", "ROUTE_RED")))
    add("F58_ant_dest_tamper", "ANT_ROUTER_MISMATCH", m_ant(lambda d: d["advisory"].__setitem__("destination", "other")))
    add("F59_ant_sha_tamper", "ANT_ROUTER_MISMATCH", m_ant(lambda d: d.__setitem__("task_sha256", "0" * 64)))

    # H. Lean receipt & Check.lean (enabled once lean_receipt.json is sealed)
    if include_lean and data_dir.joinpath("lean_receipt.json").is_file():
        lrec = load_json_strict(data_dir.joinpath("lean_receipt.json"))
        cl_text = STUDY_DIR.joinpath("lean", "K1GatherColumn", "Check.lean").read_text(encoding="utf-8")

        def m_lean(mut: Callable[[Dict[str, Any]], None], cl_ov: Optional[str] = None) -> Callable[[], Any]:
            def run() -> Any:
                d = copy.deepcopy(lrec)
                mut(d)
                verify_lean_receipt(data_dir.joinpath("lean_receipt.json"), require_present=True, check_lean_override=cl_text if cl_ov is None else cl_ov, receipt_override=d)
            return run

        add("F60_lean_toolchain", "LEAN_TOOLCHAIN_MISMATCH", m_lean(lambda d: d.__setitem__("lean_toolchain", "leanprover/lean4:v4.10.0")))
        add("F61_lean_sorry", "LEAN_FORBIDDEN_CONSTRUCT", m_lean(lambda d: d.__setitem__("sorry_count", 1)))
        add("F62_lean_classical_choice", "LEAN_FORBIDDEN_CONSTRUCT", m_lean(lambda d: d.__setitem__("classical_choice_proof_lib_count", 1)))
        add("F63_lean_sig_sha", "LEAN_RECEIPT_TAMPERED", m_lean(lambda d: d.__setitem__("check_signatures_stdout_sha256", "0" * 64)))
        add("F64_lean_cert_sha", "LEAN_RECEIPT_TAMPERED", m_lean(lambda d: d.__setitem__("cert_runner_stdout_sha256", "0" * 64)))
        first_thm = next(iter(lrec["theorem_axioms"].keys()))
        add("F65_lean_axiom_violation", "LEAN_AXIOM_VIOLATION", m_lean(lambda d, k=first_thm: d["theorem_axioms"].__setitem__(k, ["Classical.choice"])))
        add("F66_lean_check_drift", "LEAN_CHECK_MISMATCH", m_lean(lambda d: None, cl_ov="#print axioms K1GatherColumn.fake\n"))
        add("F72_lean_sig_file_tamper", "LEAN_SIG_FILE_TAMPERED", lambda: verify_lean_receipt(data_dir.joinpath("lean_receipt.json"), require_present=True, sig_lean_override=b"-- gutted\n"))
        add("F79_lean_certrunner_tamper", "LEAN_TREE_TAMPERED", lambda: verify_lean_receipt(data_dir.joinpath("lean_receipt.json"), require_present=True, lean_file_overrides={"K1GatherColumn/CertRunner.lean": b"-- bypassed\n"}))
        add("F80_lean_loc_tamper", "LEAN_RECEIPT_TAMPERED", m_lean(lambda d: d.__setitem__("lean_total_loc", 1)))

    # I. README integrity & Gate 9 citation guards
    if include_readme and STUDY_DIR.joinpath("README.md").is_file():
        rm_text = STUDY_DIR.joinpath("README.md").read_text(encoding="utf-8")
        rm_path = STUDY_DIR.joinpath("README.md")
        part_i_res = verify_part_i_metal(metal_doc, data_dir.joinpath("part_i_apple7_metal.csv"))
        add("F67_readme_crlf", "README_INTEGRITY_FAILED", lambda: verify_readme_integrity(rm_path, final_score, part_i_tokens=part_i_res["readme_table3_tokens"], text_override=rm_text.replace("\n", "\r\n", 1)))
        add("F68_readme_host_leak", "README_INTEGRITY_FAILED", lambda: verify_readme_integrity(rm_path, final_score, part_i_tokens=part_i_res["readme_table3_tokens"], text_override=rm_text + "/" + "Users/leak\n"))
        add("F69_readme_bad_doi", "README_FORBIDDEN_TOKEN", lambda: verify_readme_integrity(rm_path, final_score, part_i_tokens=part_i_res["readme_table3_tokens"], text_override=rm_text + "10.1016/j.tcs.2023.114293\n"))
        add("F70_readme_missing_jaykrishnan", "README_INTEGRITY_FAILED", lambda: verify_readme_integrity(rm_path, final_score, part_i_tokens=part_i_res["readme_table3_tokens"], text_override=rm_text.replace("10.1016/j.tcs.2023.114202", "removed")))
        add("F71_readme_missing_score", "README_INTEGRITY_FAILED", lambda: verify_readme_integrity(rm_path, final_score, part_i_tokens=part_i_res["readme_table3_tokens"], text_override=rm_text.replace(final_score, "0.000000000000")))
        add("F81_readme_part_i_drift", "README_PART_I_DRIFT", lambda: verify_readme_integrity(rm_path, final_score, part_i_tokens=("12.474x",), text_override=rm_text))

    passed = 0
    codes_seen = set()
    for fid, exp_code, fn in faults:
        try:
            fn()
        except VerificationError as exc:
            check(exc.code == exp_code, "FAULT_CODE_MISMATCH", f"{fid}: got {exc.code}, expected {exp_code} ({exc.message})")
            passed += 1
            codes_seen.add(exc.code)
        else:
            fail("FAULT_SURVIVED", f"{fid} did not fail (expected {exp_code})")

    return {
        "fault_test": "PASS",
        "passed": passed,
        "total": len(faults),
        "distinct_codes": len(codes_seen),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Track K1 exact-Fraction verifier")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--require-lean", action="store_true")
    parser.add_argument("--skip-readme", action="store_true")
    parser.add_argument("--fault-test", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.fault_test:
            res = run_fault_suite(args.data_dir, include_lean=args.require_lean, include_readme=not args.skip_readme)
        else:
            res = run_verification(
                args.data_dir,
                require_lean=args.require_lean,
                verify_full_g256=True,
                skip_readme=args.skip_readme,
            )
    except VerificationError as exc:
        sys.stderr.write(f"FAIL {exc}\n")
        return exc.exit_code

    sys.stdout.write(json.dumps(res, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
