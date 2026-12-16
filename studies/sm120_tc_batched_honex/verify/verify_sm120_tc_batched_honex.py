#!/usr/bin/env python3
"""Independent zero-shared-code offline verifier for the Blackwell sm_120a
batched Dual-Projection Tensor-Core MMA + GPU-resident Hone-X 24B study.

Runs cleanly under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`
with zero bare `assert` statements and zero third-party dependencies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

TARGET_4_SHAPES = ("4096x14336", "14336x4096", "8192x8192", "151936x4096")
ALL_5_SHAPES = ("4096x4096", "4096x14336", "14336x4096", "8192x8192", "151936x4096")
BATCHES = (1, 2, 4, 8, 16, 32, 64)

EXPECTED_LEAN_THEOREMS = (
    "BatchedDualProjectionHoneX.h16_symm",
    "BatchedDualProjectionHoneX.h16_orthog_self",
    "BatchedDualProjectionHoneX.h16_orthog_ne",
    "BatchedDualProjectionHoneX.batched_block_dual_proj",
    "BatchedDualProjectionHoneX.batched_dual_proj_gated_partition",
    "BatchedDualProjectionHoneX.batched_dual_proj_multi_block",
    "BatchedDualProjectionHoneX.scale_factor_commutes",
    "BatchedDualProjectionHoneX.pretransform_amortization_strict",
    "BatchedDualProjectionHoneX.exact_block_bit_widths",
    "BatchedDualProjectionHoneX.joint1b46_vs_bf16_bw_bounds",
    "BatchedDualProjectionHoneX.joint1b46_vs_plain_overhead_lt_24pct",
    "BatchedDualProjectionHoneX.exceedsRidge_mono_B",
    "BatchedDualProjectionHoneX.tc_dominates_simt_above_ridge",
    "BatchedDualProjectionHoneX.sm120_concrete_ridge_witness",
    "BatchedDualProjectionHoneX.clampInt_bounds",
    "BatchedDualProjectionHoneX.fshrInt_eq_ediv",
    "BatchedDualProjectionHoneX.honex_step_preserves_box",
    "BatchedDualProjectionHoneX.honex_hard_debt_cap_blocks_finite",
    "BatchedDualProjectionHoneX.gpu_epilogue_nonfinite_fail_closed",
    "BatchedDualProjectionHoneX.gpu_epilogue_preserves_box",
    "BatchedDualProjectionHoneX.batched_disjoint_seq_commute",
    "BatchedDualProjectionHoneX.batched_fold_preserves_all_boxes",
    "BatchedDualProjectionHoneX.mergeTop2_ordered_and_nonneg_margin",
    "BatchedDualProjectionHoneX.mergeTop2_comm",
    "BatchedDualProjectionHoneX.mergeTop2_assoc",
)

SCALE32 = 1 << 32
SCALE16 = 1 << 16
M_MAX_Q32 = 256 * SCALE32
TAU_FLOOR_Q32 = 1 << 30
DRIFT_MAX_Q32 = SCALE32


class VerificationError(RuntimeError):
    """Fail-closed verification exception (immune to Python -O optimization)."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact-int & Exact-Fraction Independent Mathematical Oracles
# ---------------------------------------------------------------------------


def h16_entry(i: int, j: int) -> int:
    return 1 if ((i & j).bit_count() % 2 == 0) else -1


def clamp_int(x: int, lo: int, hi: int) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def honex24_step_exact(
    tau_q32: int,
    debt_q32: int,
    drift_q32: int,
    margin_q32: int | None,
    *,
    p_star_q16: int = 6553,
    kp_pos_shift: int = 4,
    kp_neg_shift: int = 9,
    beta_shift: int = 9,
    eta_slow: int = 8,
    eta_med: int = 6,
    eta_fast_down: int = 4,
    eta_fast_up: int = 2,
    d_hard_q32: int = 16 * SCALE32,
    d_max_q32: int = 256 * SCALE32,
) -> tuple[bool, int, int, int]:
    """Independent exact-int Hone-X 24B transition matching honex_24b_ref.h bit-for-bit."""
    if margin_q32 is None:
        return True, tau_q32, debt_q32, drift_q32
    m = clamp_int(margin_q32, 0, M_MAX_Q32)
    p_star_q32 = p_star_q16 * SCALE16
    scale = tau_q32 if tau_q32 > TAU_FLOOR_Q32 else TAU_FLOOR_Q32
    scale_q16 = scale >> 16
    debt_q16 = debt_q32 >> 16
    kp_s = kp_pos_shift if debt_q32 > 0 else kp_neg_shift
    adj_q32 = (scale_q16 * debt_q16) >> kp_s
    tau_eff = clamp_int(tau_q32 - adj_q32, 0, M_MAX_Q32)

    escalate = False if debt_q32 >= d_hard_q32 else (m <= tau_eff)
    q_ind = 1 if (m <= tau_q32) else 0

    one_minus_p = SCALE32 - p_star_q32
    hi_fast = one_minus_p >> 3
    hi_med = one_minus_p >> 4
    lo_fast = -((p_star_q32 * 3) >> 2)
    lo_med = -(p_star_q32 >> 1)

    if drift_q32 >= hi_fast:
        eta_shift = eta_fast_down
    elif drift_q32 <= lo_fast:
        eta_shift = eta_fast_up
    elif drift_q32 >= hi_med or drift_q32 <= lo_med:
        eta_shift = eta_med
    else:
        eta_shift = eta_slow

    err_q16 = (SCALE16 if q_ind else 0) - p_star_q16
    eta_q16 = scale >> (16 + eta_shift)
    if eta_q16 < 1:
        eta_q16 = 1
    delta_tau = eta_q16 * err_q16
    tau_next = clamp_int(tau_q32 - delta_tau, 0, M_MAX_Q32)

    esc_q32 = SCALE32 if escalate else 0
    debt_next = clamp_int(debt_q32 + (esc_q32 - p_star_q32), -d_max_q32, d_max_q32)

    q_err_q32 = (SCALE32 if q_ind else 0) - p_star_q32
    drift_step = (q_err_q32 - drift_q32) >> beta_shift
    drift_next = clamp_int(drift_q32 + drift_step, -DRIFT_MAX_Q32, DRIFT_MAX_Q32)
    return escalate, tau_next, debt_next, drift_next


def verify_exact_math_oracles() -> dict[str, Any]:
    # 1a. H_16 symmetry and orthogonality H_16^T H_16 = 16 I_16
    for i in range(16):
        for j in range(16):
            require(h16_entry(i, j) == h16_entry(j, i), f"H16 asymmetry at ({i},{j})")
            dot = sum(h16_entry(k, i) * h16_entry(k, j) for k in range(16))
            expected = 16 if i == j else 0
            require(dot == expected, f"H16 orthogonality mismatch at ({i},{j}): {dot}")

    # 1b. Exact Batched Dual-Projection identity over integer matrices (B=1..16, G=4)
    state = 0x120A55AA11223344
    def next_s8() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return ((state >> 56) & 0xFF) - 128

    G = 4
    B = 12
    X = [[[next_s8() for _ in range(B)] for _ in range(16)] for _ in range(G)]
    Y_fwht = [
        [
            [sum(h16_entry(k, j) * X[g][j][b] for j in range(16)) for b in range(B)]
            for k in range(16)
        ]
        for g in range(G)
    ]
    X_sum = [[sum(X[g][j][b] for j in range(16)) for b in range(B)] for g in range(G)]
    for _row in range(8):
        mus = [next_s8() for _ in range(G)]
        gates = [(next_s8() & 1) == 1 for _ in range(G)]
        zs = [[next_s8() for _ in range(16)] for _ in range(G)]
        for b in range(B):
            lhs = 0
            rhs = 0
            for g in range(G):
                if gates[g]:
                    for j in range(16):
                        w_j = 4 * mus[g] + sum(h16_entry(j, k) * zs[g][k] for k in range(16))
                        lhs += w_j * X[g][j][b]
                    rhs += 4 * mus[g] * X_sum[g][b] + sum(zs[g][k] * Y_fwht[g][k][b] for k in range(16))
                else:
                    for j in range(16):
                        lhs += 4 * zs[g][j] * X[g][j][b]
                    rhs += 4 * sum(zs[g][j] * X[g][j][b] for j in range(16))
            require(lhs == rhs, f"Batched dual-projection exact mismatch: {lhs} != {rhs}")

    # 1c. Exact Fraction bit-widths and Blackwell roofline ratios
    plain_bpw = Fraction(16 * 4 + 8, 16)
    j1b46_bpw = Fraction(16 * 4 + 8 + 16 + 1, 16)
    bf16_bpw = Fraction(16 * 16, 16)
    bw_ratio = bf16_bpw / j1b46_bpw
    meta_overhead = (j1b46_bpw - plain_bpw) / plain_bpw
    require(plain_bpw == Fraction(9, 2), f"Unexpected plain NVFP4 bpw: {plain_bpw}")
    require(j1b46_bpw == Fraction(89, 16), f"Unexpected Joint1b x 4/6 bpw: {j1b46_bpw}")
    require(Fraction(287, 100) < bw_ratio < Fraction(288, 100), f"Unexpected BW ratio: {bw_ratio}")
    require(meta_overhead < Fraction(24, 100), f"Unexpected metadata overhead: {meta_overhead}")

    # 1d. Exact Hone-X 24B box invariant, hard debt cap, non-finite fail-closed, commutativity
    tau, debt, drift = SCALE32, 0, 0
    for t in range(1000):
        m = ((t * 17389) % (8 * SCALE32)) if (t % 97 != 0) else None
        esc, tau2, debt2, drift2 = honex24_step_exact(tau, debt, drift, m)
        if m is None:
            require(esc is True and (tau2, debt2, drift2) == (tau, debt, drift), "Non-finite fail-closed violated")
        require(0 <= tau2 <= M_MAX_Q32, "tau out of box")
        require(-256 * SCALE32 <= debt2 <= 256 * SCALE32, "debt out of box")
        require(-DRIFT_MAX_Q32 <= drift2 <= DRIFT_MAX_Q32, "drift out of box")
        tau, debt, drift = tau2, debt2, drift2
    # Hard debt cap (16 * SCALE32) blocks finite escalation but non-finite still escalates
    esc_fin, _, _, _ = honex24_step_exact(M_MAX_Q32, 16 * SCALE32, 0, 0)
    esc_nf, t_nf, d_nf, r_nf = honex24_step_exact(M_MAX_Q32, 16 * SCALE32, 0, None)
    require(esc_fin is False, "Hard debt cap failed to block finite escalation")
    require(esc_nf is True and (t_nf, d_nf, r_nf) == (M_MAX_Q32, 16 * SCALE32, 0), "Non-finite did not override debt cap")

    return {
        "h16_exact_verified": True,
        "batched_dual_proj_exact_verified": True,
        "bw_ratio_exact": f"{bw_ratio.numerator}/{bw_ratio.denominator}",
        "meta_overhead_exact": f"{meta_overhead.numerator}/{meta_overhead.denominator}",
        "honex24_exact_steps_verified": 1000,
    }


# ---------------------------------------------------------------------------
# 2. Independent Receipt, SASS, PTXAS, Memcheck, NVML, and Lean Auditors
# ---------------------------------------------------------------------------


def verify_sha256sums(receipts_dir: Path) -> int:
    sums_path = receipts_dir / "SHA256SUMS"
    require(sums_path.exists(), f"Missing SHA256SUMS in {receipts_dir}")
    entries: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        require(len(parts) == 2 and len(parts[0]) == 64, f"Malformed SHA256SUMS line: {line}")
        digest, fname = parts
        require(fname not in entries, f"Duplicate SHA256SUMS entry: {fname}")
        entries[fname] = digest

    actual_files = sorted(
        p.name for p in receipts_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"
    )
    require(
        sorted(entries.keys()) == actual_files,
        f"SHA256SUMS file set mismatch: expected {actual_files}, got {sorted(entries.keys())}",
    )
    for fname, expected in entries.items():
        actual = sha256_file(receipts_dir / fname)
        require(actual == expected, f"SHA-256 mismatch for {fname}: {actual} != {expected}")
    return len(entries)


def audit_ptxas_independent(path: Path) -> dict[str, Any]:
    require(path.exists(), f"Missing {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    cur: str | None = None
    kernels: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            kernels[cur] = {"spill_stores": 0, "spill_loads": 0, "regs": 0}
            continue
        if cur is None:
            continue
        ms = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", line)
        if ms:
            kernels[cur]["spill_stores"] = int(ms.group(1))
            kernels[cur]["spill_loads"] = int(ms.group(2))
        mr = re.search(r"Used\s+(\d+)\s+registers", line)
        if mr:
            kernels[cur]["regs"] = int(mr.group(1))
    custom_tags = (
        "k_gemm_tc_plain_nvfp4",
        "k_gemm_tc_joint1b46",
        "k_gemv_simt_joint1b46",
        "k_lmhead_simt_top2_honex_b1",
        "k_lmhead_tc_top2_honex",
        "k_honex_stream_parity",
    )
    custom = {k: v for k, v in kernels.items() if any(t in k for t in custom_tags)}
    require(len(custom) >= 6, f"Expected >= 6 custom kernels in ptxas log, found {len(custom)}")
    max_st = max(v["spill_stores"] for v in custom.values())
    max_ld = max(v["spill_loads"] for v in custom.values())
    require(max_st == 0 and max_ld == 0, f"Non-zero register spills: stores={max_st}, loads={max_ld}")
    return {"custom_kernels": len(custom), "max_spill_stores": max_st, "max_spill_loads": max_ld}


def audit_sass_independent(path: Path) -> dict[str, Any]:
    require(path.exists(), f"Missing {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    cur: str | None = None
    counts: dict[str, dict[str, int]] = {}
    re_hdr = re.compile(r"Function\s*:\s*(\S+)")
    re_op = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)")
    for line in text.splitlines():
        mh = re_hdr.search(line)
        if mh:
            cur = mh.group(1)
            counts[cur] = {"HMMA": 0, "OMMA": 0, "QMMA": 0, "LDL": 0, "STL": 0, "SHFL": 0}
            continue
        if cur is None:
            continue
        mo = re_op.search(line)
        if not mo:
            continue
        op = mo.group(1)
        for key in ("HMMA", "OMMA", "QMMA", "LDL", "STL", "SHFL"):
            if op.startswith(key):
                counts[cur][key] += 1
    tc_kernels = {
        k: v
        for k, v in counts.items()
        if any(t in k for t in ("k_gemm_tc_plain_nvfp4", "k_gemm_tc_joint1b46", "k_lmhead_tc_top2_honex"))
    }
    require(len(tc_kernels) >= 3, f"Expected >= 3 Tensor-Core kernels in SASS, found {len(tc_kernels)}")
    hmma = sum(v["HMMA"] for v in tc_kernels.values())
    ldl_stl = sum(v["LDL"] + v["STL"] for v in tc_kernels.values())
    gemm_shfl = sum(
        v["SHFL"]
        for k, v in counts.items()
        if any(t in k for t in ("k_gemm_tc_plain_nvfp4", "k_gemm_tc_joint1b46"))
    )
    require(hmma > 0, "Zero HMMA Tensor-Core instructions found in SASS dump")
    require(ldl_stl == 0, f"Non-zero LDL/STL instructions in Tensor-Core SASS: {ldl_stl}")
    require(gemm_shfl == 0, f"Non-zero SHFL instructions inside pure TC GEMM kernels: {gemm_shfl}")
    return {"tc_kernels": len(tc_kernels), "hmma": hmma, "ldl_stl": ldl_stl, "gemm_shfl": gemm_shfl}


def audit_memcheck_independent(path: Path) -> dict[str, Any]:
    require(path.exists(), f"Missing {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    hits = [int(x) for x in re.findall(r"ERROR SUMMARY:\s*(\d+)\s+errors?", text)]
    require(len(hits) >= 3, f"Expected >= 3 compute-sanitizer memcheck runs, found {len(hits)}")
    require(sum(hits) == 0, f"compute-sanitizer memcheck reported {sum(hits)} errors")
    return {"runs_checked": len(hits), "errors": sum(hits)}


def audit_nvml_independent(path: Path) -> dict[str, float]:
    require(path.exists(), f"Missing {path}")
    by_phase: dict[str, list[float]] = {}
    total_valid = 0
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            phase = (row.get("phase") or "").strip()
            if not phase or phase == "IDLE":
                continue
            try:
                pw = float(row.get("power_w") or "nan")
            except ValueError:
                continue
            if math.isfinite(pw) and pw > 0.0:
                by_phase.setdefault(phase, []).append(pw)
                total_valid += 1
    require(total_valid >= 100, f"Expected >= 100 valid NVML samples, found {total_valid}")
    out: dict[str, float] = {}
    for phase, vals in by_phase.items():
        core = vals[1:-1] if len(vals) >= 4 else vals
        out[phase] = sum(core) / len(core)
    return out


def audit_lean_source_and_axioms(study_dir: Path) -> dict[str, Any]:
    lean_src = study_dir / "lean" / "BatchedDualProjectionHoneX.lean"
    require(lean_src.exists(), f"Missing {lean_src}")
    src_text = lean_src.read_text(encoding="utf-8")
    # Strip block and line comments before scanning for forbidden tokens
    cleaned = re.sub(r"/-.*?-/", "", src_text, flags=re.S)
    cleaned = re.sub(r"--[^\n]*", "", cleaned)
    for forbidden in (r"\bsorry\b", r"\baxiom\b", r"\bomega\b", r"\bnative_decide\b", r"import\s+Mathlib"):
        require(
            re.search(forbidden, cleaned) is None,
            f"Forbidden token matching /{forbidden}/ found in {lean_src.name}",
        )

    ax_log = study_dir / "receipts" / "batched_dual_projection_honex_axiom_audit.log"
    require(ax_log.exists(), f"Missing {ax_log}")
    ax_text = ax_log.read_text(encoding="utf-8")
    found: dict[str, set[str]] = {}
    for line in ax_text.splitlines():
        m_none = re.search(r"'([^']+)'\s+does not depend on any axioms", line)
        if m_none:
            found[m_none.group(1)] = set()
            continue
        m_dep = re.search(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", line)
        if m_dep:
            axs = {a.strip() for a in m_dep.group(2).split(",") if a.strip()}
            found[m_dep.group(1)] = axs
    allowed = {"propext"}
    for thm in EXPECTED_LEAN_THEOREMS:
        require(thm in found, f"Missing Lean axiom audit entry for {thm}")
        disallowed = found[thm] - allowed
        require(not disallowed, f"Theorem {thm} uses disallowed axioms: {sorted(disallowed)}")
    return {"theorems_verified": len(EXPECTED_LEAN_THEOREMS), "axiom_free": sum(1 for t in EXPECTED_LEAN_THEOREMS if not found[t])}


def verify_receipts_and_cross_check(study_dir: Path) -> dict[str, Any]:
    rdir = study_dir / "receipts"
    hashed_files = verify_sha256sums(rdir)
    ptxas_res = audit_ptxas_independent(rdir / "ptxas_build.log")
    sass_res = audit_sass_independent(rdir / "sass_dump.txt")
    mem_res = audit_memcheck_independent(rdir / "memcheck.log")
    nvml_phase_w = audit_nvml_independent(rdir / "nvml_power_10hz.csv")
    lean_res = audit_lean_source_and_axioms(study_dir)

    summary = json.loads((rdir / "sm120_tc_batched_honex_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((rdir / "bench_raw.json").read_text(encoding="utf-8"))
    verify_raw = json.loads((rdir / "verify_raw.json").read_text(encoding="utf-8"))
    honex_raw = json.loads((rdir / "honex_stream_parity.json").read_text(encoding="utf-8"))

    require(summary.get("schema_version") == "sm120_tc_batched_honex_v1", "Unexpected summary schema_version")
    require(bool(summary.get("nvml_power_disclaimer")), "Missing NVML power disclaimer")
    require(float(summary.get("energy_wh_run", 0.0)) > 0.0, "Non-positive energy_wh_run")
    require(verify_raw.get("all_pass") is True, "verify_raw.json all_pass is not True")
    require(honex_raw.get("all_pass") is True, "honex_stream_parity.json all_pass is not True")
    require(int(honex_raw.get("state_sizeof_bytes", 0)) == 24, "Hone-X state is not 24 bytes")

    runs = honex_raw.get("runs", [])
    require(len(runs) >= 3, f"Expected >= 3 Hone-X streaming parity batch runs (B=1,8,32), got {len(runs)}")
    seen_batches = set()
    total_stream_tokens = 0
    for r in runs:
        seen_batches.add(int(r["B"]))
        require(int(r["mismatches"]) == 0, f"Hone-X parity mismatch in {r}")
        require(int(r["tokens_per_seq"]) >= 10000, f"Hone-X tokens_per_seq < 10000 in {r}")
        require(len(r.get("regimes", [])) >= 3, f"Expected >= 3 regimes in {r}")
        require(
            int(r["injected_nonfinite"]) > 0
            and int(r["nonfinite_escalations"]) == int(r["injected_nonfinite"]),
            f"Missing or incomplete NaN/Inf fail-closed escalations in {r}",
        )
        total_stream_tokens += int(r["B"]) * int(r["tokens_per_seq"])
    require({1, 8, 32}.issubset(seen_batches), f"Missing required batch configs in Hone-X parity: {seen_batches}")
    require(total_stream_tokens == 503808, f"Hone-X streamed token total {total_stream_tokens} != documented 503,808")

    # Bound the per-arm parity values quoted in the README, not just `all_pass`.
    parity_bounds = {
        "tc_plain_rel_l2": 1.4e-6,
        "tc_j1b_rel_l2": 1.5e-4,
        "simt_j1b_rel_l2": 2.8e-4,
        "tc_plain_max_abs": 7e-5,
        "tc_j1b_max_abs": 4e-3,
        "simt_j1b_max_abs": 7.5e-3,
    }
    parity_checked = 0
    for c in verify_raw.get("checks", []):
        require(c.get("pass") is True, f"verify_raw check not passing: {c}")
        if "clean_mismatches" in c:
            require(
                int(c["clean_mismatches"]) == 0
                and int(c["failclosed_mismatches"]) == 0
                and float(c["max_margin_diff"]) == 0.0,
                f"Arm 4 mismatch in {c}",
            )
            continue
        for key, bound in parity_bounds.items():
            val = float(c[key])
            require(
                math.isfinite(val) and 0.0 <= val <= bound,
                f"{key}={val} out of bound for {c['shape']} B={c['B']}",
            )
        parity_checked += 1
    require(parity_checked == 2 * 5, f"Expected 10 numeric FP64 parity rows, checked {parity_checked}")

    # Independently cross-check bench_raw + NVML against summary comparison_table
    by_cell: dict[tuple[str, int, str], dict[str, float]] = {}
    for sh in bench["shapes"]:
        sname = sh["name"]
        for m in sh["measurements"]:
            b_val = int(m["B"])
            arm = str(m["arm"])
            phase = str(m["phase"])
            p50_us = float(m["p50_us"])
            require(p50_us > 0.0 and int(m["iters"]) >= 100, f"Invalid timing/iters in {sname} B={b_val} {arm}")
            avg_w = nvml_phase_w.get(phase, 0.0)
            require(avg_w > 0.0, f"Missing NVML power telemetry for phase {phase}")
            j_per_tok = (avg_w * (p50_us * 1e-6)) / float(b_val)
            by_cell[(sname, b_val, arm)] = {"p50_us": p50_us, "j_per_tok": j_per_tok, "avg_w": avg_w}

    require(len(summary["comparison_table"]) == len(ALL_5_SHAPES) * len(BATCHES), "Incomplete comparison_table")
    for row in summary["comparison_table"]:
        key_s, key_b = row["shape"], int(row["B"])
        c0 = by_cell[(key_s, key_b, "cublas_bf16")]
        c1 = by_cell[(key_s, key_b, "simt_joint1b46")]
        c3 = by_cell[(key_s, key_b, "tc_joint1b46")]
        sp_exp = c0["p50_us"] / c3["p50_us"]
        j_exp = c3["j_per_tok"] / c0["j_per_tok"]
        require(
            abs(float(row["tc_j1b_vs_cublas_x"]) - sp_exp) <= 1e-3,
            f"Speedup cross-check failed for {key_s} B={key_b}",
        )
        require(
            abs(float(row["tc_j1b_vs_cublas_j_ratio"]) - j_exp) <= 1e-3,
            f"J/tok ratio cross-check failed for {key_s} B={key_b}",
        )
        require(
            abs(float(row["simt_vs_cublas_x"]) - (c0["p50_us"] / c1["p50_us"])) <= 1e-3,
            f"SIMT speedup cross-check failed for {key_s} B={key_b}",
        )

    # Independently recompute KG1, KG2, KG3 verdicts and require exact match with summary
    kg1_passed_shapes = 0
    for sname in TARGET_4_SHAPES:
        ok_shape = True
        for b_val in (8, 16, 32):
            c0 = by_cell[(sname, b_val, "cublas_bf16")]
            c1 = by_cell[(sname, b_val, "simt_joint1b46")]
            c3 = by_cell[(sname, b_val, "tc_joint1b46")]
            if not (
                (c0["p50_us"] / c3["p50_us"]) >= 1.35
                and (c3["j_per_tok"] / c0["j_per_tok"]) <= 0.78
                and (c1["p50_us"] / c3["p50_us"]) > 1.0
            ):
                ok_shape = False
        if ok_shape:
            kg1_passed_shapes += 1
    kg1_expected = "PASS" if kg1_passed_shapes >= 3 else "FAIL"
    require(
        summary["kill_gates"]["KG1"]["verdict"] == kg1_expected,
        f"KG1 verdict mismatch: summary={summary['kill_gates']['KG1']['verdict']} vs recomputed={kg1_expected}",
    )

    max_ovh = -1e9
    for b_val in (1, 8, 16, 32):
        c4 = by_cell[("151936x4096", b_val, "fused_lmhead_honex")]
        ref = by_cell[("151936x4096", b_val, "simt_joint1b46" if b_val == 1 else "tc_joint1b46")]
        ovh = ((c4["p50_us"] - ref["p50_us"]) / ref["p50_us"]) * 100.0
        if ovh > max_ovh:
            max_ovh = ovh
    kg2_expected = "PASS" if max_ovh < 4.0 else "FAIL"
    require(
        summary["kill_gates"]["KG2"]["verdict"] == kg2_expected,
        f"KG2 verdict mismatch: summary={summary['kill_gates']['KG2']['verdict']} vs recomputed={kg2_expected}",
    )
    # KG3: independently recompute the crossover map, the cuBLASLt win regime and
    # the 32-layer 8B decode totals from bench_raw, mirroring parse_telemetry.py.
    crossover: dict[str, int | None] = {}
    win_regimes: list[tuple[str, int]] = []
    for sname in ALL_5_SHAPES:
        first_tc_beats_simt: int | None = None
        for b_val in BATCHES:
            c0 = by_cell[(sname, b_val, "cublas_bf16")]
            c1 = by_cell[(sname, b_val, "simt_joint1b46")]
            c3 = by_cell[(sname, b_val, "tc_joint1b46")]
            if first_tc_beats_simt is None and c3["p50_us"] < c1["p50_us"]:
                first_tc_beats_simt = b_val
            if c0["p50_us"] < min(c1["p50_us"], c3["p50_us"]):
                win_regimes.append((sname, b_val))
        crossover[sname] = first_tc_beats_simt
        require(
            summary["crossover_B_star"][sname]["empirical_B_star_tc_beats_simt"] == first_tc_beats_simt,
            f"Crossover B* mismatch for {sname}: summary={summary['crossover_B_star'][sname]} vs recomputed={first_tc_beats_simt}",
        )
    require(
        [(w["shape"], int(w["B"])) for w in summary["cublas_win_regimes"]] == win_regimes,
        "cublas_win_regimes does not match the recomputed bench_raw cells",
    )
    require(
        len(win_regimes) == int(summary["kill_gates"]["KG3"]["cublas_win_count"]),
        "KG3 cublas_win_count mismatch",
    )
    require(
        all((sname, 64) in win_regimes for sname in ALL_5_SHAPES),
        "cuBLASLt does not win at B=64 on all five shapes (README claim)",
    )

    esc_rate = 0.0974
    sum_e2e = {int(r["B"]): r for r in summary["e2e_32l_8b_tubeguard"]}
    require(len(sum_e2e) == len(BATCHES), "Incomplete e2e_32l_8b_tubeguard table")
    for b_val in BATCHES:
        def get_us(shape: str, arm: str) -> float:
            return by_cell[(shape, b_val, arm)]["p50_us"]

        def get_j(shape: str, arm: str) -> float:
            return by_cell[(shape, b_val, arm)]["j_per_tok"]

        def best_j1b_arm(shape: str) -> str:
            if shape == "151936x4096" and (shape, b_val, "fused_lmhead_honex") in by_cell:
                return "fused_lmhead_honex"
            return (
                "tc_joint1b46"
                if get_us(shape, "tc_joint1b46") < get_us(shape, "simt_joint1b46")
                else "simt_joint1b46"
            )

        bf16_layer_us = (
            2.5 * get_us("4096x4096", "cublas_bf16")
            + 2.0 * get_us("14336x4096", "cublas_bf16")
            + 1.0 * get_us("4096x14336", "cublas_bf16")
        )
        bf16_total_us = 32.0 * bf16_layer_us + get_us("151936x4096", "cublas_bf16")
        bf16_layer_j = (
            2.5 * get_j("4096x4096", "cublas_bf16")
            + 2.0 * get_j("14336x4096", "cublas_bf16")
            + 1.0 * get_j("4096x14336", "cublas_bf16")
        )
        bf16_total_j = 32.0 * bf16_layer_j + get_j("151936x4096", "cublas_bf16")
        arms = {s: best_j1b_arm(s) for s in ("4096x4096", "14336x4096", "4096x14336", "151936x4096")}
        j1b_layer_us = (
            2.5 * get_us("4096x4096", arms["4096x4096"])
            + 2.0 * get_us("14336x4096", arms["14336x4096"])
            + 1.0 * get_us("4096x14336", arms["4096x14336"])
        )
        j1b_total_us = 32.0 * j1b_layer_us + get_us("151936x4096", arms["151936x4096"])
        j1b_layer_j = (
            2.5 * get_j("4096x4096", arms["4096x4096"])
            + 2.0 * get_j("14336x4096", arms["14336x4096"])
            + 1.0 * get_j("4096x14336", arms["4096x14336"])
        )
        j1b_total_j = 32.0 * j1b_layer_j + get_j("151936x4096", arms["151936x4096"])
        tg_total_us = (1.0 - esc_rate) * j1b_total_us + esc_rate * bf16_total_us
        tg_total_j = (1.0 - esc_rate) * j1b_total_j + esc_rate * bf16_total_j
        row = sum_e2e[b_val]
        recomputed = {
            "bf16_total_ms": round(bf16_total_us / 1000.0, 4),
            "j1b_only_total_ms": round(j1b_total_us / 1000.0, 4),
            "tubeguard_9_74pct_ms": round(tg_total_us / 1000.0, 4),
            "tubeguard_speedup_vs_bf16_x": round(bf16_total_us / tg_total_us, 4),
            "tubeguard_j_per_tok": round(tg_total_j, 6),
            "tubeguard_j_ratio_vs_bf16": round(tg_total_j / bf16_total_j, 4),
        }
        for key, exp in recomputed.items():
            require(
                abs(float(row[key]) - exp) < 1e-9,
                f"e2e 32L B={b_val} {key}: summary={row[key]} vs recomputed={exp}",
            )
        require(
            row["dispatched_arms"]
            == {
                "4096x4096": arms["4096x4096"],
                "14336x4096": arms["14336x4096"],
                "4096x14336": arms["4096x14336"],
                "lmhead": arms["151936x4096"],
            },
            f"e2e 32L B={b_val} dispatched_arms mismatch",
        )

    require(
        summary["kill_gates"]["KG3"]["verdict"] == "PASS",
        "KG3 verdict is not PASS",
    )

    return {
        "sha256_verified_files": hashed_files,
        "ptxas": ptxas_res,
        "sass": sass_res,
        "memcheck": mem_res,
        "lean": lean_res,
        "honex_total_stream_tokens": total_stream_tokens,
        "kill_gates": {
            "KG1": kg1_expected,
            "KG2": kg2_expected,
            "KG3": "PASS",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    ap.add_argument("--math-only", action="store_true")
    args = ap.parse_args()

    math_res = verify_exact_math_oracles()
    if args.math_only:
        print(json.dumps({"status": "PASS", "math": math_res}, indent=2))
        return 0
    rec_res = verify_receipts_and_cross_check(args.study_dir.resolve())
    print(json.dumps({"status": "PASS", "math": math_res, "receipts": rec_res}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as exc:
        print(f"VERIFICATION_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
