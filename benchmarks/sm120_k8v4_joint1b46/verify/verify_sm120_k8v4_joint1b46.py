#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline zero-bare-assert verifier for the Blackwell sm_120a K8V4-FWHT x Joint1b 4/6 study.

Recomputes every SHA-256 digest, ptxas spill check, SASS opcode witness, sanitizer summary,
FP64 oracle parity bound, exact binomial/Holm-Bonferroni p-value, attention/layer speedup,
trapezoidal 10 Hz NVML energy/power metric, and Pure-Init Lean 4.36.0 axiom audit directly
from raw receipts. Runs identically under `-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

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


ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Quot.sound"})
EXPECTED_DISTS = ("spiky_sink", "needle_in_haystack", "heavy_tailed_outlier")
EXPECTED_BATCHES = (1, 8, 16)
EXPECTED_SEQLENS = (2048, 8192, 32768)
EXPECTED_QUALITY_ARMS = (
    "bf16",
    "k8v8_fp8",
    "k4v4",
    "k4v8_swapped",
    "k8v4",
    "k8v4_fp8",
    "k8v4_fwht_qk",
    "k8v4_fwht",
    "k8v4_fwht_fp8",
)
EXPECTED_ATTN_ARMS = ("bf16", "k8v8_fp8", "k4v4", "k4v8_swapped", "k8v4", "k8v4_fwht")
REQUIRED_RECEIPT_FILES = (
    "bench_raw.json",
    "gpu_env.txt",
    "k8v4_softmax_tube_axiom_audit.log",
    "nvml_power_10hz.csv",
    "nvml_summary.json",
    "ptxas_build.log",
    "quality_raw.json",
    "sanitizer_initcheck.log",
    "sanitizer_memcheck.log",
    "sanitizer_racecheck.log",
    "sass_summary.json",
    "sass_witnesses.txt",
    "sm120_k8v4_joint1b46_summary.json",
    "verify_raw.json",
)


class VerificationError(RuntimeError):
    """Fail-closed verification exception (never stripped by Python -O)."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def require_close(a: float, b: float, tol: float, label: str) -> None:
    require(
        math.isfinite(a) and math.isfinite(b),
        f"{label}: non-finite value ({a!r}, {b!r})",
    )
    if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
        raise VerificationError(f"{label}: mismatch {a!r} vs {b!r} (tol={tol})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def exact_binomial_upper_tail(k: int, n: int) -> float:
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    num = sum(math.comb(n, i) for i in range(k, n + 1))
    return float(Fraction(num, 1 << n))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda idx: pvals[idx])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, cand)
        adj[idx] = running_max
    return adj


def verify_sha256sums(receipts_dir: Path) -> int:
    sums_path = receipts_dir / "SHA256SUMS"
    require(sums_path.is_file(), f"missing {sums_path}")
    seen: dict[str, str] = {}
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^([0-9a-f]{64})  (.+)$", line)
        require(m is not None, f"malformed SHA256SUMS line {lineno}: {raw!r}")
        digest, rel = m.group(1), m.group(2)
        require(rel not in seen, f"duplicate SHA256SUMS entry: {rel}")
        require(
            not rel.startswith("/") and ".." not in Path(rel).parts,
            f"unsafe SHA256SUMS path: {rel}",
        )
        target = receipts_dir / rel
        require(target.is_file() and not target.is_symlink(), f"missing target: {rel}")
        actual = sha256_file(target)
        require(
            actual == digest,
            f"SHA-256 mismatch for {rel}: expected {digest}, got {actual}",
        )
        seen[rel] = digest

    for req in REQUIRED_RECEIPT_FILES:
        require(req in seen, f"SHA256SUMS missing required receipt: {req}")
    return len(seen)


def verify_gpu_env(receipts_dir: Path) -> None:
    txt = (receipts_dir / "gpu_env.txt").read_text(encoding="utf-8")
    require("12.0" in txt, "gpu_env.txt missing Blackwell compute capability 12.0")
    require("Blackwell" in txt, "gpu_env.txt missing Blackwell GPU identifier")
    require("release 1" in txt, "gpu_env.txt missing nvcc release line")


def verify_ptxas_and_sass(
    receipts_dir: Path, summary: dict[str, Any]
) -> tuple[int, int, int]:
    ptxas_txt = (receipts_dir / "ptxas_build.log").read_text(encoding="utf-8")
    pat = re.compile(
        r"Compiling entry function '([^']+)' for '([^']+)'\s+"
        r"ptxas info\s*:\s*Function properties for [^\n]+\n"
        r"\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\n"
        r"ptxas info\s*:\s*Used (\d+) registers",
        re.M,
    )
    entries = []
    for m in pat.finditer(ptxas_txt):
        arch = m.group(2)
        stack_b = int(m.group(3))
        spill_st = int(m.group(4))
        spill_ld = int(m.group(5))
        regs = int(m.group(6))
        require(arch == "sm_120a", f"kernel {m.group(1)} compiled for {arch}, expected sm_120a")
        require(
            stack_b == 0 and spill_st == 0 and spill_ld == 0,
            f"nonzero spill in {m.group(1)}: stack={stack_b} st={spill_st} ld={spill_ld}",
        )
        entries.append((m.group(1), regs))

    require(len(entries) >= 30, f"expected >=30 compiled sm_120a kernels, got {len(entries)}")
    vsec = summary["verification"]
    require(
        vsec["ptxas_kernel_count"] == len(entries),
        f"ptxas_kernel_count mismatch: {vsec['ptxas_kernel_count']} vs {len(entries)}",
    )
    require(
        vsec["ptxas_nonzero_spill_count"] == 0,
        f"summary reports nonzero spills: {vsec['ptxas_nonzero_spill_count']}",
    )
    max_regs = max(r for _, r in entries)
    require(
        vsec["ptxas_max_registers"] == max_regs,
        f"ptxas_max_registers mismatch: {vsec['ptxas_max_registers']} vs {max_regs}",
    )

    sass = json.loads((receipts_dir / "sass_summary.json").read_text(encoding="utf-8"))
    require(sass["arch"] == "sm_120a", f"sass arch mismatch: {sass['arch']}")
    require(sass["kernel_count"] == len(entries), "sass kernel_count != ptxas kernel_count")
    require(sass["total_stl"] == 0 and sass["total_ldl"] == 0, "SASS spill opcodes STL/LDL > 0")
    require(sass["total_f2fp"] > 0, "expected native Blackwell F2FP opcodes > 0")
    require(sass["total_hmma"] > 0, "expected Tensor Core HMMA opcodes > 0")
    require(
        sass["flashdecode_k8v4_fwht_f2fp"] > 0,
        "expected F2FP opcodes in k_flashdecode_split K8V4-FWHT kernel",
    )
    require(sass["joint1b_tc_hmma"] > 0, "expected HMMA opcodes in Joint1b TC kernel")
    require(sass["joint1b_simt_f2fp"] > 0, "expected F2FP opcodes in Joint1b SIMT B=1 kernel")

    sum_f2fp = sum(int(k["f2fp_count"]) for k in sass["kernels"])
    sum_hmma = sum(int(k["hmma_count"]) for k in sass["kernels"])
    sum_stl = sum(int(k["stl_count"]) for k in sass["kernels"])
    sum_ldl = sum(int(k["ldl_count"]) for k in sass["kernels"])
    require(sum_f2fp == sass["total_f2fp"], "sass total_f2fp sum mismatch")
    require(sum_hmma == sass["total_hmma"], "sass total_hmma sum mismatch")
    require(sum_stl == 0 and sum_ldl == 0, "per-kernel STL/LDL sum nonzero")

    witnesses = (receipts_dir / "sass_witnesses.txt").read_text(encoding="utf-8")
    for op in ("F2FP", "HMMA.", "MUFU.EX2", "SHFL."):
        require(op in witnesses, f"sass_witnesses.txt missing expected opcode {op}")

    return len(entries), sass["total_f2fp"], sass["total_hmma"]


def verify_sanitizers_and_oracle(
    receipts_dir: Path, summary: dict[str, Any]
) -> None:
    for tool in ("memcheck", "racecheck", "initcheck"):
        log_txt = (receipts_dir / f"sanitizer_{tool}.log").read_text(encoding="utf-8")
        if tool == "racecheck":
            mr = re.search(
                r"RACECHECK SUMMARY:\s*(\d+)\s+hazards?\s+displayed\s*\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)",
                log_txt,
            )
            me = re.search(r"ERROR SUMMARY:\s*(\d+)\s+errors?", log_txt)
            require(
                mr is not None or me is not None,
                "sanitizer_racecheck.log missing RACECHECK SUMMARY / ERROR SUMMARY",
            )
            if mr is not None:
                hazards, errs, warns = int(mr.group(1)), int(mr.group(2)), int(mr.group(3))
                require(
                    hazards == 0 and errs == 0 and warns == 0,
                    f"sanitizer_racecheck reported hazards={hazards} errors={errs} warnings={warns}",
                )
            else:
                require(int(me.group(1)) == 0, f"sanitizer_racecheck reported {me.group(1)} errors")
        else:
            m = re.search(r"ERROR SUMMARY:\s*(\d+)\s+errors?", log_txt)
            require(m is not None, f"sanitizer_{tool}.log missing ERROR SUMMARY")
            errs = int(m.group(1))
            require(errs == 0, f"sanitizer_{tool} reported {errs} errors")
        require("Program hit " not in log_txt, f"sanitizer_{tool} hit fatal CUDA error")

    require(
        summary["verification"]["sanitizers_all_clean"] is True,
        "summary reports sanitizers_all_clean != True",
    )

    vraw = json.loads((receipts_dir / "verify_raw.json").read_text(encoding="utf-8"))
    require(vraw["all_pass"] is True, "verify_raw.json all_pass != True")
    require(vraw["fp4_codec_mismatches"] == 0, "FP4 codec mismatches != 0")
    require(
        vraw["fwht128_involution_max_abs"] <= 1e-5,
        f"FWHT involution error too large: {vraw['fwht128_involution_max_abs']}",
    )
    require(
        vraw["fwht128_inner_prod_max_abs"] <= 1e-4,
        f"FWHT inner-product error too large: {vraw['fwht128_inner_prod_max_abs']}",
    )
    require(len(vraw["attention_parity"]) >= 6, "expected >=6 attention parity checks")
    for row in vraw["attention_parity"]:
        require(row["pass"] is True, f"attention parity failed: {row}")
        require(row["rel_l2_vs_f64"] <= 1e-3, f"attention parity rel_l2 > 1e-3: {row}")
    require(len(vraw["joint1b_parity"]) >= 3, "expected >=3 Joint1b parity checks")
    for row in vraw["joint1b_parity"]:
        require(row["pass"] is True, f"Joint1b parity failed: {row}")
        require(row["rel_l2_vs_f64"] <= 5e-3, f"Joint1b parity rel_l2 > 5e-3: {row}")


def verify_quality_and_gate1(
    receipts_dir: Path, summary: dict[str, Any]
) -> dict[str, Any]:
    qraw = json.loads((receipts_dir / "quality_raw.json").read_text(encoding="utf-8"))
    n_heads = int(qraw["heads_per_cell"])
    require(n_heads == 128, f"expected 128 heads/cell, got {n_heads}")
    cells = qraw["cells"]
    require(len(cells) == 9, f"expected 9 quality cells, got {len(cells)}")

    seen_keys = set()
    raw_pvals: list[float] = []
    hyp_names: list[str] = []
    cell_checks = []
    for cell in cells:
        dist = cell["dist"]
        L = int(cell["L"])
        require(dist in EXPECTED_DISTS, f"unexpected dist: {dist}")
        require(L in EXPECTED_SEQLENS, f"unexpected L: {L}")
        seen_keys.add((dist, L))
        arms = cell["arms"]
        for ak in EXPECTED_QUALITY_ARMS:
            require(ak in arms, f"missing quality arm {ak} in {dist} L={L}")
            row = arms[ak]
            require(
                math.isfinite(row["attn_kl_mean"]) and row["attn_kl_mean"] >= 0.0,
                f"invalid attn_kl_mean for {dist} L={L} {ak}",
            )
            require(
                0 <= int(row["top1_flip_count"]) <= n_heads,
                f"invalid top1_flip_count for {dist} L={L} {ak}",
            )
            require_close(
                row["top1_flip_rate"],
                row["top1_flip_count"] / n_heads,
                1e-5,
                f"flip_rate {dist} L={L} {ak}",
            )

        k44 = arms["k4v4"]
        k48 = arms["k4v8_swapped"]
        k84 = arms["k8v4"]
        fwht = arms["k8v4_fwht"]

        r_k84_k44 = k44["attn_kl_mean"] / max(k84["attn_kl_mean"], 1e-30)
        r_k84_k48 = k48["attn_kl_mean"] / max(k84["attn_kl_mean"], 1e-30)
        r_fwht_k44 = k44["attn_kl_mean"] / max(fwht["attn_kl_mean"], 1e-30)
        r_fwht_k48 = k48["attn_kl_mean"] / max(fwht["attn_kl_mean"], 1e-30)
        g_fwht_k84 = k84["attn_kl_mean"] / max(fwht["attn_kl_mean"], 1e-30)

        p1 = exact_binomial_upper_tail(int(k84["kl_wins_vs_k4v8"]), n_heads)
        p2 = exact_binomial_upper_tail(int(fwht["kl_wins_vs_k4v8"]), n_heads)
        p3 = exact_binomial_upper_tail(int(fwht["kl_wins_vs_k8v4"]), n_heads)
        dw = int(fwht["flip_discordant_wins_vs_k4v8"])
        dl = int(fwht["flip_discordant_losses_vs_k4v8"])
        p4 = exact_binomial_upper_tail(dw, dw + dl)

        hyp_names.extend(
            [
                f"{dist}_L{L}_k8v4_kl_vs_k4v8",
                f"{dist}_L{L}_fwht_kl_vs_k4v8",
                f"{dist}_L{L}_fwht_kl_vs_k8v4",
                f"{dist}_L{L}_fwht_flip_vs_k4v8",
            ]
        )
        raw_pvals.extend([p1, p2, p3, p4])
        cell_checks.append(
            (dist, L, r_k84_k44, r_k84_k48, r_fwht_k44, r_fwht_k48, g_fwht_k84)
        )

    require(len(seen_keys) == 9, "duplicate or missing (dist, L) cell in quality_raw.json")
    holm_adj = dict(zip(hyp_names, holm_bonferroni(raw_pvals)))

    sum_cells = {(c["dist"], int(c["L"])): c for c in summary["quality_cells"]}
    for dist, L, r1, r2, r3, r4, g5 in cell_checks:
        sc = sum_cells[(dist, L)]
        require_close(sc["kl_ratio_k8v4_vs_k4v4"], round(r1, 3), 1e-3, f"kl_ratio_k8v4_vs_k4v4 {dist} L={L}")
        require_close(sc["kl_ratio_k8v4_vs_k4v8"], round(r2, 3), 1e-3, f"kl_ratio_k8v4_vs_k4v8 {dist} L={L}")
        require_close(sc["kl_ratio_fwht_vs_k4v4"], round(r3, 3), 1e-3, f"kl_ratio_fwht_vs_k4v4 {dist} L={L}")
        require_close(sc["kl_ratio_fwht_vs_k4v8"], round(r4, 3), 1e-3, f"kl_ratio_fwht_vs_k4v8 {dist} L={L}")
        require_close(sc["kl_gain_fwht_vs_k8v4"], round(g5, 3), 1e-3, f"kl_gain_fwht_vs_k8v4 {dist} L={L}")
        require_close(
            sc["p_holm"]["fwht_kl_vs_k4v8"],
            holm_adj[f"{dist}_L{L}_fwht_kl_vs_k4v8"],
            1e-9,
            f"p_holm fwht_kl_vs_k4v8 {dist} L={L}",
        )

    total_h = n_heads * len(cells)
    agg: dict[str, dict[str, Any]] = {}
    for ak in EXPECTED_QUALITY_ARMS:
        flips = sum(int(c["arms"][ak]["top1_flip_count"]) for c in cells)
        kl_m = sum(float(c["arms"][ak]["attn_kl_mean"]) for c in cells) / len(cells)
        w48 = sum(int(c["arms"][ak]["kl_wins_vs_k4v8"]) for c in cells)
        w44 = sum(int(c["arms"][ak]["kl_wins_vs_k4v4"]) for c in cells)
        w84 = sum(int(c["arms"][ak]["kl_wins_vs_k8v4"]) for c in cells)
        dw = sum(int(c["arms"][ak]["flip_discordant_wins_vs_k4v8"]) for c in cells)
        dl = sum(int(c["arms"][ak]["flip_discordant_losses_vs_k4v8"]) for c in cells)
        agg[ak] = {
            "flips": flips,
            "kl_mean": kl_m,
            "w48": w48,
            "w44": w44,
            "w84": w84,
            "dw": dw,
            "dl": dl,
        }
        require(
            summary["quality_aggregate"][ak]["total_top1_flips"] == flips,
            f"aggregate total_top1_flips mismatch for {ak}",
        )

    pooled_keys = [
        "k8v4_kl_vs_k4v8",
        "k8v4_kl_vs_k4v4",
        "fwht_kl_vs_k4v8",
        "fwht_kl_vs_k4v4",
        "fwht_kl_vs_k8v4",
        "fwht_flip_vs_k4v8",
        "k8v4_flip_vs_k4v8",
    ]
    pooled_raw = [
        exact_binomial_upper_tail(agg["k8v4"]["w48"], total_h),
        exact_binomial_upper_tail(agg["k8v4"]["w44"], total_h),
        exact_binomial_upper_tail(agg["k8v4_fwht"]["w48"], total_h),
        exact_binomial_upper_tail(agg["k8v4_fwht"]["w44"], total_h),
        exact_binomial_upper_tail(agg["k8v4_fwht"]["w84"], total_h),
        exact_binomial_upper_tail(
            agg["k8v4_fwht"]["dw"], agg["k8v4_fwht"]["dw"] + agg["k8v4_fwht"]["dl"]
        ),
        exact_binomial_upper_tail(
            agg["k8v4"]["dw"], agg["k8v4"]["dw"] + agg["k8v4"]["dl"]
        ),
    ]
    pooled_holm = dict(zip(pooled_keys, holm_bonferroni(pooled_raw)))
    for pk in pooled_keys:
        require_close(
            summary["quality_pooled_p_holm"][pk],
            pooled_holm[pk],
            1e-9,
            f"pooled p_holm {pk}",
        )

    def safe_ratio(a: int, b: int) -> float:
        if b == 0:
            return float("inf") if a > 0 else 1.0
        return a / b

    all_cells_kl_10x = all(
        round(r1, 3) >= 10.0
        and round(r2, 3) >= 10.0
        and round(r3, 3) >= 10.0
        and round(r4, 3) >= 10.0
        for _, _, r1, r2, r3, r4, _ in cell_checks
    )
    heavy_strictly_better = all(
        round(g5, 3) > 1.0 for dist, _, _, _, _, _, g5 in cell_checks if dist == "heavy_tailed_outlier"
    )
    gate1_recomputed = (
        all_cells_kl_10x
        and safe_ratio(agg["k4v4"]["flips"], agg["k8v4"]["flips"]) >= 10.0
        and safe_ratio(agg["k4v8_swapped"]["flips"], agg["k8v4"]["flips"]) >= 10.0
        and safe_ratio(agg["k4v4"]["flips"], agg["k8v4_fwht"]["flips"]) >= 10.0
        and safe_ratio(agg["k4v8_swapped"]["flips"], agg["k8v4_fwht"]["flips"]) >= 10.0
        and pooled_holm["k8v4_kl_vs_k4v8"] < 1e-10
        and pooled_holm["fwht_kl_vs_k4v8"] < 1e-10
        and pooled_holm["fwht_flip_vs_k4v8"] < 1e-10
        and heavy_strictly_better
    )
    g1_rec = summary["gates"]["gate1_softmax_key_cliff_and_cure"]
    require(
        bool(g1_rec["pass"]) is gate1_recomputed,
        f"Gate 1 tamper/mismatch: recorded={g1_rec['pass']} recomputed={gate1_recomputed}",
    )
    return {
        "gate1_pass": gate1_recomputed,
        "macro_kl_fwht_vs_k4v8": agg["k4v8_swapped"]["kl_mean"]
        / max(agg["k8v4_fwht"]["kl_mean"], 1e-30),
        "p_holm_fwht_kl_vs_k4v8": pooled_holm["fwht_kl_vs_k4v8"],
    }


def recompute_nvml_from_csv(receipts_dir: Path, summary: dict[str, Any]) -> tuple[float, dict[str, tuple[int, float]]]:
    nvml_json = json.loads((receipts_dir / "nvml_summary.json").read_text(encoding="utf-8"))
    csv_path = receipts_dir / "nvml_power_10hz.csv"
    rows: list[tuple[float, float, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            t = float(row["mono_s"])
            p = float(row["power_w"])
            ph = row["phase"]
            require(math.isfinite(t) and math.isfinite(p), "non-finite NVML CSV row")
            require(p > 5.0 and p < 1000.0, f"implausible NVML power_w={p}")
            if rows:
                require(t >= rows[-1][0], "non-monotonic NVML timestamps")
            rows.append((t, p, ph))

    require(len(rows) >= 50, f"expected >=50 real 10 Hz NVML samples, got {len(rows)}")
    dur = rows[-1][0] - rows[0][0]
    require(dur > 2.0, f"NVML capture duration too short: {dur}s")

    energy_j = 0.0
    for i in range(1, len(rows)):
        dt = rows[i][0] - rows[i - 1][0]
        energy_j += 0.5 * (rows[i][1] + rows[i - 1][1]) * dt
    avg_pw = sum(r[1] for r in rows) / len(rows)
    energy_wh = energy_j / 3600.0

    require_close(nvml_json["overall"]["nvml_avg_power_w"], avg_pw, 1e-3, "nvml overall avg_power_w")
    require_close(nvml_json["overall"]["energy_wh_run"], energy_wh, 1e-3, "nvml overall energy_wh_run")
    require(
        nvml_json["overall"]["samples"] == len(rows),
        f"nvml sample count mismatch: {nvml_json['overall']['samples']} vs {len(rows)}",
    )
    disc = nvml_json.get("energy_disclaimer", "")
    require(
        "board" in disc.lower() and "landauer" in disc.lower(),
        "NVML energy_disclaimer must state board-rail / Landauer distinction",
    )
    require_close(
        summary["hardware"]["nvml_avg_power_w"], avg_pw, 1e-3, "summary hardware nvml_avg_power_w"
    )
    require_close(
        summary["hardware"]["energy_wh_run"], energy_wh, 1e-3, "summary hardware energy_wh_run"
    )

    by_phase: dict[str, list[float]] = {}
    for _, p, ph in rows:
        by_phase.setdefault(ph, []).append(p)
    phase_stats = {ph: (len(vals), sum(vals) / len(vals)) for ph, vals in by_phase.items()}
    return avg_pw, phase_stats


def verify_bench_and_gate2(
    receipts_dir: Path,
    summary: dict[str, Any],
    overall_pw: float,
    phase_stats: dict[str, tuple[int, float]],
) -> dict[str, Any]:
    braw = json.loads((receipts_dir / "bench_raw.json").read_text(encoding="utf-8"))
    attn_map = {
        (int(r["B"]), int(r["L"]), r["arm"]): r for r in braw["attention_bench"]
    }
    require(
        len(attn_map) == len(EXPECTED_BATCHES) * len(EXPECTED_SEQLENS) * len(EXPECTED_ATTN_ARMS),
        f"unexpected attention_bench row count: {len(attn_map)}",
    )
    sum_attn = {(int(r["B"]), int(r["L"])): r for r in summary["attention_comparisons"]}
    min_k84_bf16_long = float("inf")
    min_fwht_bf16_long = float("inf")
    min_k84_k88_long = float("inf")
    min_fwht_k88_long = float("inf")

    for B in EXPECTED_BATCHES:
        for L in EXPECTED_SEQLENS:
            bf = attn_map[(B, L, "bf16")]
            fp8 = attn_map[(B, L, "k8v8_fp8")]
            k84 = attn_map[(B, L, "k8v4")]
            fwht = attn_map[(B, L, "k8v4_fwht")]
            for arm in EXPECTED_ATTN_ARMS:
                row = attn_map[(B, L, arm)]
                require(row["ms_per_iter"] > 0.0 and row["iters"] >= 10, f"bad attn bench row: {row}")
            sp_k84_bf = bf["ms_per_iter"] / k84["ms_per_iter"]
            sp_fwht_bf = bf["ms_per_iter"] / fwht["ms_per_iter"]
            sp_k84_fp8 = fp8["ms_per_iter"] / k84["ms_per_iter"]
            sp_fwht_fp8 = fp8["ms_per_iter"] / fwht["ms_per_iter"]
            sa = sum_attn[(B, L)]
            require_close(sa["k8v4_vs_bf16_speedup"], round(sp_k84_bf, 4), 1e-3, f"k8v4_vs_bf16 B={B} L={L}")
            require_close(sa["k8v4_fwht_vs_bf16_speedup"], round(sp_fwht_bf, 4), 1e-3, f"fwht_vs_bf16 B={B} L={L}")
            require_close(sa["k8v4_vs_k8v8_speedup"], round(sp_k84_fp8, 4), 1e-3, f"k8v4_vs_k8v8 B={B} L={L}")
            require_close(sa["k8v4_fwht_vs_k8v8_speedup"], round(sp_fwht_fp8, 4), 1e-3, f"fwht_vs_k8v8 B={B} L={L}")
            if L >= 8192:
                min_k84_bf16_long = min(min_k84_bf16_long, round(sp_k84_bf, 4))
                min_fwht_bf16_long = min(min_fwht_bf16_long, round(sp_fwht_bf, 4))
                min_k84_k88_long = min(min_k84_k88_long, round(sp_k84_fp8, 4))
                min_fwht_k88_long = min(min_fwht_k88_long, round(sp_fwht_fp8, 4))

    layer_map = {
        (int(r["B"]), int(r["L"]), r["layer_arm"]): r for r in braw["layer_bench"]
    }
    require(
        len(layer_map) == len(EXPECTED_BATCHES) * len(EXPECTED_SEQLENS) * 2,
        f"unexpected layer_bench row count: {len(layer_map)}",
    )
    sum_layer = {(int(r["B"]), int(r["L"])): r for r in summary["layer_comparisons"]}
    min_b1_sp = float("inf")
    min_b8_sp = float("inf")
    max_b1_jr = 0.0
    max_b8_jr = 0.0

    for B in EXPECTED_BATCHES:
        for L in EXPECTED_SEQLENS:
            ref = layer_map[(B, L, "bf16_ref")]
            brd = layer_map[(B, L, "braided_joint1b_k8v4_fwht")]
            require(ref["ms_per_iter"] > 0.0 and brd["ms_per_iter"] > 0.0, "non-positive layer latency")
            require_close(ref["ms_per_tok"], ref["ms_per_iter"] / B, 1e-5, f"ref ms_per_tok B={B} L={L}")
            require_close(brd["ms_per_tok"], brd["ms_per_iter"] / B, 1e-5, f"brd ms_per_tok B={B} L={L}")

            cnt_r, pw_r = phase_stats.get(ref["phase"], (0, overall_pw))
            cnt_b, pw_b = phase_stats.get(brd["phase"], (0, overall_pw))
            pw_ref = pw_r if cnt_r >= 2 else overall_pw
            pw_brd = pw_b if cnt_b >= 2 else overall_pw

            j_ref = pw_ref * (ref["ms_per_tok"] * 1e-3)
            j_brd = pw_brd * (brd["ms_per_tok"] * 1e-3)
            tok_j_ref = 1.0 / j_ref
            tok_j_brd = 1.0 / j_brd
            sp = round(ref["ms_per_iter"] / brd["ms_per_iter"], 4)
            jr = round(j_brd / j_ref, 4)

            sl = sum_layer[(B, L)]
            require_close(sl["speedup_vs_bf16"], sp, 1e-3, f"layer speedup B={B} L={L}")
            require_close(sl["bf16_nvml_avg_power_w"], pw_ref, 2e-3, f"layer bf16 power B={B} L={L}")
            require_close(sl["braided_nvml_avg_power_w"], pw_brd, 2e-3, f"layer braided power B={B} L={L}")
            require_close(sl["bf16_energy_j_per_tok"], j_ref, 2e-3, f"layer bf16 J/tok B={B} L={L}")
            require_close(sl["braided_energy_j_per_tok"], j_brd, 2e-3, f"layer braided J/tok B={B} L={L}")
            require_close(sl["braided_energy_tok_per_j"], tok_j_brd, 2e-3, f"layer braided tok/J B={B} L={L}")
            require_close(sl["energy_j_per_tok_ratio"], jr, 2e-3, f"layer J/tok ratio B={B} L={L}")

            if B == 1:
                min_b1_sp = min(min_b1_sp, sp)
                max_b1_jr = max(max_b1_jr, jr)
            elif B == 8:
                min_b8_sp = min(min_b8_sp, sp)
                max_b8_jr = max(max_b8_jr, jr)

    gate2_recomputed = (
        summary["verification"]["sanitizers_all_clean"] is True
        and summary["verification"]["ptxas_nonzero_spill_count"] == 0
        and summary["verification"]["all_pass"] is True
        and min_k84_bf16_long >= 1.6
        and min_fwht_bf16_long >= 1.6
        and min_k84_k88_long >= 1.15
        and min_fwht_k88_long >= 1.15
        and min_b1_sp >= 1.8
        and min_b8_sp >= 1.4
        and max_b1_jr <= 0.65
        and max_b8_jr <= 0.65
    )
    g2_rec = summary["gates"]["gate2_sm120_throughput_and_braided_layer"]
    require(
        bool(g2_rec["pass"]) is gate2_recomputed,
        f"Gate 2 tamper/mismatch: recorded={g2_rec['pass']} recomputed={gate2_recomputed}",
    )
    return {
        "gate2_pass": gate2_recomputed,
        "min_fwht_vs_bf16_long": min_fwht_bf16_long,
        "min_fwht_vs_k8v8_long": min_fwht_k88_long,
        "min_b1_speedup": min_b1_sp,
        "min_b8_speedup": min_b8_sp,
        "max_b1_j_ratio": max_b1_jr,
        "max_b8_j_ratio": max_b8_jr,
    }


def verify_lean_certificates(bench_dir: Path) -> int:
    lean_dir = bench_dir / "lean"
    require(not (lean_dir / ".lake").exists(), "lean/.lake must not exist in committed tree")
    tc = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    require(tc == "leanprover/lean4:v4.36.0", f"unexpected lean-toolchain: {tc!r}")
    lakefile = (lean_dir / "lakefile.toml").read_text(encoding="utf-8")
    require("mathlib" not in lakefile.lower(), "lakefile.toml must be Pure-Init (no Mathlib)")

    src = (lean_dir / "K8V4SoftmaxTubeLaw.lean").read_text(encoding="utf-8")
    ver = (lean_dir / "VerifyK8V4SoftmaxTubeLawAxioms.lean").read_text(encoding="utf-8")
    # Strip comments before checking forbidden tokens in Lean sources
    def strip_lean_comments(code: str) -> str:
        code = re.sub(r"/-.*?-/", "", code, flags=re.S)
        code = re.sub(r"--[^\n]*", "", code)
        return code

    for label, text in (("K8V4SoftmaxTubeLaw.lean", src), ("VerifyK8V4SoftmaxTubeLawAxioms.lean", ver)):
        clean = strip_lean_comments(text)
        for bad_rx, bad_name in (
            (r"\bsorry\b", "sorry"),
            (r"\badmit\b", "admit"),
            (r"\baxiom\b", "axiom"),
            (r"\bomega\b", "omega"),
            (r"\bnative_decide\b", "native_decide"),
            (r"\bimport\s+Mathlib\b", "import Mathlib"),
            (r"\bClassical\.", "Classical.*"),
        ):
            require(
                re.search(bad_rx, clean) is None,
                f"forbidden Lean construct {bad_name} in {label}",
            )

    expected_thms = re.findall(r"#print\s+axioms\s+(K8V4SoftmaxTubeLaw\.[A-Za-z0-9_]+)", ver)
    require(len(expected_thms) >= 15, f"expected >=15 audited Lean theorems, got {len(expected_thms)}")
    require(len(expected_thms) == len(set(expected_thms)), "duplicate #print axioms entries")

    audit_txt = (bench_dir / "receipts" / "k8v4_softmax_tube_axiom_audit.log").read_text(
        encoding="utf-8"
    )
    audited: dict[str, set[str]] = {}
    for line in audit_txt.splitlines():
        m_no = re.search(r"'(K8V4SoftmaxTubeLaw\.[A-Za-z0-9_]+)' does not depend on any axioms", line)
        if m_no:
            audited[m_no.group(1)] = set()
            continue
        m_ax = re.search(
            r"'(K8V4SoftmaxTubeLaw\.[A-Za-z0-9_]+)' depends on axioms: \[([^\]]*)\]",
            line,
        )
        if m_ax:
            axioms = {a.strip() for a in m_ax.group(2).split(",") if a.strip()}
            audited[m_ax.group(1)] = axioms

    require(
        set(expected_thms) == set(audited.keys()),
        f"Lean axiom log theorem mismatch: expected {len(expected_thms)}, audited {len(audited)}",
    )
    for thm, axs in audited.items():
        disallowed = axs - ALLOWED_LEAN_AXIOMS
        require(
            not disallowed,
            f"Lean theorem {thm} depends on disallowed axioms: {sorted(disallowed)}",
        )
    return len(audited)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--benchmark-dir",
        default=str(Path(__file__).resolve().parent.parent),
        help="Path to benchmarks/sm120_k8v4_joint1b46 directory",
    )
    args = ap.parse_args()
    bdir = Path(args.benchmark_dir).resolve()
    rdir = bdir / "receipts"

    n_hashed = verify_sha256sums(rdir)
    verify_gpu_env(rdir)
    summary = json.loads(
        (rdir / "sm120_k8v4_joint1b46_summary.json").read_text(encoding="utf-8")
    )
    n_kernels, n_f2fp, n_hmma = verify_ptxas_and_sass(rdir, summary)
    verify_sanitizers_and_oracle(rdir, summary)
    g1 = verify_quality_and_gate1(rdir, summary)
    overall_pw, phase_stats = recompute_nvml_from_csv(rdir, summary)
    g2 = verify_bench_and_gate2(rdir, summary, overall_pw, phase_stats)
    n_lean = verify_lean_certificates(bdir)

    print(
        f"SM120_K8V4_JOINT1B46_VERIFY_PASS=1 "
        f"sha256_files={n_hashed} "
        f"kernels={n_kernels} spills=0 f2fp={n_f2fp} hmma={n_hmma} "
        f"sanitizers=3/3 "
        f"gate1={int(g1['gate1_pass'])} "
        f"gate2={int(g2['gate2_pass'])} "
        f"gate3_lean={n_lean} "
        f"fwht_vs_bf16_min={g2['min_fwht_vs_bf16_long']:.4f}x "
        f"fwht_vs_k8v8_min={g2['min_fwht_vs_k8v8_long']:.4f}x "
        f"layer_b1_min={g2['min_b1_speedup']:.4f}x "
        f"layer_b8_min={g2['min_b8_speedup']:.4f}x "
        f"b1_j_ratio_max={g2['max_b1_j_ratio']:.4f} "
        f"b8_j_ratio_max={g2['max_b8_j_ratio']:.4f}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except VerificationError as exc:
        print(f"VERIFICATION_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
