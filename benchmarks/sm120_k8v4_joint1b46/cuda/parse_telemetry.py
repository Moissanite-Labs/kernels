#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate raw Blackwell sm_120a telemetry, exact sign-test Holm-Bonferroni p-values, and NVML energy."""

import argparse
import json
import math
import re
from fractions import Fraction
from pathlib import Path


def exact_binomial_upper_tail(k: int, n: int) -> float:
    """Exact P(Bin(n, 0.5) >= k) computed with exact integer combinatorics."""
    if n <= 0:
        return 1.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    num = sum(math.comb(n, i) for i in range(k, n + 1))
    return float(Fraction(num, 1 << n))


def holm_bonferroni(pvals):
    """Apply Holm-Bonferroni step-down familywise error correction."""
    m = len(pvals)
    order = sorted(range(m), key=lambda idx: pvals[idx])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, cand)
        adj[idx] = running_max
    return adj


def parse_ptxas_log(path: Path):
    text = path.read_text(encoding="utf-8")
    pat = re.compile(
        r"Compiling entry function '([^']+)' for '([^']+)'\s+"
        r"ptxas info\s*:\s*Function properties for [^\n]+\n"
        r"\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\n"
        r"ptxas info\s*:\s*Used (\d+) registers",
        re.M,
    )
    entries = []
    for m in pat.finditer(text):
        entries.append(
            {
                "symbol": m.group(1),
                "arch": m.group(2),
                "stack_bytes": int(m.group(3)),
                "spill_stores_bytes": int(m.group(4)),
                "spill_loads_bytes": int(m.group(5)),
                "registers": int(m.group(6)),
            }
        )
    nonzero_spills = [
        e
        for e in entries
        if e["stack_bytes"] != 0
        or e["spill_stores_bytes"] != 0
        or e["spill_loads_bytes"] != 0
    ]
    return {
        "kernel_count": len(entries),
        "nonzero_spill_count": len(nonzero_spills),
        "max_registers": max((e["registers"] for e in entries), default=0),
        "kernels": entries,
    }


def parse_sanitizer_log(path: Path):
    text = path.read_text(encoding="utf-8")
    m = re.search(r"ERROR SUMMARY:\s*(\d+)\s+errors?", text)
    if m:
        return {"present": True, "parsed": True, "errors": int(m.group(1))}
    mr = re.search(
        r"RACECHECK SUMMARY:\s*(\d+)\s+hazards?\s+displayed\s*\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)",
        text,
    )
    if mr:
        hazards, errs, warns = int(mr.group(1)), int(mr.group(2)), int(mr.group(3))
        return {
            "present": True,
            "parsed": True,
            "hazards": hazards,
            "errors": errs + hazards + warns,
            "warnings": warns,
        }
    return {"present": True, "parsed": False, "errors": -1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipts-dir", required=True)
    args = ap.parse_args()
    rdir = Path(args.receipts_dir)

    verify_raw = json.loads((rdir / "verify_raw.json").read_text(encoding="utf-8"))
    quality_raw = json.loads((rdir / "quality_raw.json").read_text(encoding="utf-8"))
    bench_raw = json.loads((rdir / "bench_raw.json").read_text(encoding="utf-8"))
    nvml = json.loads((rdir / "nvml_summary.json").read_text(encoding="utf-8"))
    sass = json.loads((rdir / "sass_summary.json").read_text(encoding="utf-8"))
    ptxas = parse_ptxas_log(rdir / "ptxas_build.log")

    sanitizers = {
        tool: parse_sanitizer_log(rdir / f"sanitizer_{tool}.log")
        for tool in ("memcheck", "racecheck", "initcheck")
    }
    sanitizers_all_clean = all(
        v["parsed"] and v["errors"] == 0 for v in sanitizers.values()
    )

    # 1. Quality / Softmax-Key Wilkinson-Tube analysis & Holm-Bonferroni tests
    n_heads = int(quality_raw["heads_per_cell"])
    raw_pvals = []
    hypotheses = []
    cell_summaries = []

    for cell in quality_raw["cells"]:
        dist = cell["dist"]
        L = int(cell["L"])
        arms = cell["arms"]
        k4v4 = arms["k4v4"]
        k4v8 = arms["k4v8_swapped"]
        k8v4 = arms["k8v4"]
        k8v4_fwht = arms["k8v4_fwht"]
        k8v4_fp8 = arms["k8v4_fp8"]
        k8v4_fwht_fp8 = arms["k8v4_fwht_fp8"]
        k8v4_fwht_qk = arms["k8v4_fwht_qk"]

        kl_ratio_k8v4_vs_k4v4 = k4v4["attn_kl_mean"] / max(k8v4["attn_kl_mean"], 1e-30)
        kl_ratio_k8v4_vs_k4v8 = k4v8["attn_kl_mean"] / max(k8v4["attn_kl_mean"], 1e-30)
        kl_ratio_fwht_vs_k4v4 = k4v4["attn_kl_mean"] / max(k8v4_fwht["attn_kl_mean"], 1e-30)
        kl_ratio_fwht_vs_k4v8 = k4v8["attn_kl_mean"] / max(k8v4_fwht["attn_kl_mean"], 1e-30)
        kl_gain_fwht_vs_k8v4 = k8v4["attn_kl_mean"] / max(k8v4_fwht["attn_kl_mean"], 1e-30)
        kl_ratio_fp8_rot_vs_unrot = k8v4_fp8["attn_kl_mean"] / max(
            k8v4_fwht_fp8["attn_kl_mean"], 1e-30
        )

        flip_ratio_k8v4_vs_k4v8 = (
            float("inf")
            if k8v4["top1_flip_count"] == 0 and k4v8["top1_flip_count"] > 0
            else (
                k4v8["top1_flip_rate"] / max(k8v4["top1_flip_rate"], 1e-12)
                if k4v8["top1_flip_count"] > 0
                else 1.0
            )
        )
        flip_ratio_fwht_vs_k4v8 = (
            float("inf")
            if k8v4_fwht["top1_flip_count"] == 0 and k4v8["top1_flip_count"] > 0
            else (
                k4v8["top1_flip_rate"] / max(k8v4_fwht["top1_flip_rate"], 1e-12)
                if k4v8["top1_flip_count"] > 0
                else 1.0
            )
        )

        # Exact paired sign-test p-values across 128 independent heads per cell
        p_k8v4_kl_vs_k4v8 = exact_binomial_upper_tail(k8v4["kl_wins_vs_k4v8"], n_heads)
        p_fwht_kl_vs_k4v8 = exact_binomial_upper_tail(k8v4_fwht["kl_wins_vs_k4v8"], n_heads)
        p_fwht_kl_vs_k8v4 = exact_binomial_upper_tail(k8v4_fwht["kl_wins_vs_k8v4"], n_heads)
        # Exact paired McNemar sign test on discordant top-1 routing flips (K8V4-FWHT vs K4V8)
        disc_w = k8v4_fwht["flip_discordant_wins_vs_k4v8"]
        disc_l = k8v4_fwht["flip_discordant_losses_vs_k4v8"]
        p_fwht_flip_vs_k4v8 = exact_binomial_upper_tail(disc_w, disc_w + disc_l)

        h_ids = [
            f"{dist}_L{L}_k8v4_kl_vs_k4v8",
            f"{dist}_L{L}_fwht_kl_vs_k4v8",
            f"{dist}_L{L}_fwht_kl_vs_k8v4",
            f"{dist}_L{L}_fwht_flip_vs_k4v8",
        ]
        h_ps = [
            p_k8v4_kl_vs_k4v8,
            p_fwht_kl_vs_k4v8,
            p_fwht_kl_vs_k8v4,
            p_fwht_flip_vs_k4v8,
        ]
        hypotheses.extend(h_ids)
        raw_pvals.extend(h_ps)

        cell_summaries.append(
            {
                "dist": dist,
                "L": L,
                "kl_ratio_k8v4_vs_k4v4": round(kl_ratio_k8v4_vs_k4v4, 3),
                "kl_ratio_k8v4_vs_k4v8": round(kl_ratio_k8v4_vs_k4v8, 3),
                "kl_ratio_fwht_vs_k4v4": round(kl_ratio_fwht_vs_k4v4, 3),
                "kl_ratio_fwht_vs_k4v8": round(kl_ratio_fwht_vs_k4v8, 3),
                "kl_gain_fwht_vs_k8v4": round(kl_gain_fwht_vs_k8v4, 3),
                "kl_gain_fp8_fwht_vs_unrot": round(kl_ratio_fp8_rot_vs_unrot, 4),
                "flip_rate_k4v4": round(k4v4["top1_flip_rate"], 6),
                "flip_rate_k4v8": round(k4v8["top1_flip_rate"], 6),
                "flip_rate_k8v4": round(k8v4["top1_flip_rate"], 6),
                "flip_rate_k8v4_fwht": round(k8v4_fwht["top1_flip_rate"], 6),
                "flip_reduction_k8v4_vs_k4v8": (
                    "inf" if math.isinf(flip_ratio_k8v4_vs_k4v8) else round(flip_ratio_k8v4_vs_k4v8, 3)
                ),
                "flip_reduction_fwht_vs_k4v8": (
                    "inf" if math.isinf(flip_ratio_fwht_vs_k4v8) else round(flip_ratio_fwht_vs_k4v8, 3)
                ),
                "v_underflow_unrot": round(k8v4["v_e2m1_underflow_rate"], 6),
                "v_underflow_fwht_qk": round(k8v4_fwht_qk["v_e2m1_underflow_rate"], 6),
                "v_underflow_fwht": round(k8v4_fwht["v_e2m1_underflow_rate"], 6),
                "out_mse_ratio_v_rot_cure": round(
                    k8v4_fwht_qk["out_mse_mean"] / max(k8v4_fwht["out_mse_mean"], 1e-30), 3
                ),
                "p_raw": {
                    "k8v4_kl_vs_k4v8": p_k8v4_kl_vs_k4v8,
                    "fwht_kl_vs_k4v8": p_fwht_kl_vs_k4v8,
                    "fwht_kl_vs_k8v4": p_fwht_kl_vs_k8v4,
                    "fwht_flip_vs_k4v8": p_fwht_flip_vs_k4v8,
                },
            }
        )

    adj_pvals = holm_bonferroni(raw_pvals)
    holm_map = dict(zip(hypotheses, adj_pvals))
    for cs in cell_summaries:
        dist = cs["dist"]
        L = cs["L"]
        cs["p_holm"] = {
            "k8v4_kl_vs_k4v8": holm_map[f"{dist}_L{L}_k8v4_kl_vs_k4v8"],
            "fwht_kl_vs_k4v8": holm_map[f"{dist}_L{L}_fwht_kl_vs_k4v8"],
            "fwht_kl_vs_k8v4": holm_map[f"{dist}_L{L}_fwht_kl_vs_k8v4"],
            "fwht_flip_vs_k4v8": holm_map[f"{dist}_L{L}_fwht_flip_vs_k4v8"],
        }

    # Aggregate paired totals across all 9 cells (1152 heads)
    agg = {}
    for arm_key in (
        "bf16",
        "k8v8_fp8",
        "k4v4",
        "k4v8_swapped",
        "k8v4",
        "k8v4_fp8",
        "k8v4_fwht_qk",
        "k8v4_fwht",
        "k8v4_fwht_fp8",
    ):
        flips = sum(c["arms"][arm_key]["top1_flip_count"] for c in quality_raw["cells"])
        kl_mean = sum(c["arms"][arm_key]["attn_kl_mean"] for c in quality_raw["cells"]) / len(
            quality_raw["cells"]
        )
        mse_mean = sum(c["arms"][arm_key]["out_mse_mean"] for c in quality_raw["cells"]) / len(
            quality_raw["cells"]
        )
        v_uf = sum(c["arms"][arm_key]["v_e2m1_underflow_rate"] for c in quality_raw["cells"]) / len(
            quality_raw["cells"]
        )
        kl_w_k4v8 = sum(c["arms"][arm_key]["kl_wins_vs_k4v8"] for c in quality_raw["cells"])
        kl_w_k4v4 = sum(c["arms"][arm_key]["kl_wins_vs_k4v4"] for c in quality_raw["cells"])
        kl_w_k8v4 = sum(c["arms"][arm_key]["kl_wins_vs_k8v4"] for c in quality_raw["cells"])
        disc_w = sum(c["arms"][arm_key]["flip_discordant_wins_vs_k4v8"] for c in quality_raw["cells"])
        disc_l = sum(
            c["arms"][arm_key]["flip_discordant_losses_vs_k4v8"] for c in quality_raw["cells"]
        )
        agg[arm_key] = {
            "total_heads": n_heads * len(quality_raw["cells"]),
            "total_top1_flips": flips,
            "mean_top1_flip_rate": round(flips / (n_heads * len(quality_raw["cells"])), 6),
            "macro_mean_attn_kl": kl_mean,
            "macro_mean_out_mse": mse_mean,
            "mean_v_e2m1_underflow_rate": round(v_uf, 6),
            "kl_wins_vs_k4v4": kl_w_k4v4,
            "kl_wins_vs_k4v8": kl_w_k4v8,
            "kl_wins_vs_k8v4": kl_w_k8v4,
            "flip_discordant_wins_vs_k4v8": disc_w,
            "flip_discordant_losses_vs_k4v8": disc_l,
        }

    # Global exact pooled sign tests (1152 heads)
    total_h = n_heads * len(quality_raw["cells"])
    pooled_tests = {
        "k8v4_kl_vs_k4v8": exact_binomial_upper_tail(agg["k8v4"]["kl_wins_vs_k4v8"], total_h),
        "k8v4_kl_vs_k4v4": exact_binomial_upper_tail(agg["k8v4"]["kl_wins_vs_k4v4"], total_h),
        "fwht_kl_vs_k4v8": exact_binomial_upper_tail(agg["k8v4_fwht"]["kl_wins_vs_k4v8"], total_h),
        "fwht_kl_vs_k4v4": exact_binomial_upper_tail(agg["k8v4_fwht"]["kl_wins_vs_k4v4"], total_h),
        "fwht_kl_vs_k8v4": exact_binomial_upper_tail(agg["k8v4_fwht"]["kl_wins_vs_k8v4"], total_h),
        "fwht_flip_vs_k4v8": exact_binomial_upper_tail(
            agg["k8v4_fwht"]["flip_discordant_wins_vs_k4v8"],
            agg["k8v4_fwht"]["flip_discordant_wins_vs_k4v8"]
            + agg["k8v4_fwht"]["flip_discordant_losses_vs_k4v8"],
        ),
        "k8v4_flip_vs_k4v8": exact_binomial_upper_tail(
            agg["k8v4"]["flip_discordant_wins_vs_k4v8"],
            agg["k8v4"]["flip_discordant_wins_vs_k4v8"]
            + agg["k8v4"]["flip_discordant_losses_vs_k4v8"],
        ),
    }
    pooled_keys = list(pooled_tests.keys())
    pooled_holm = dict(zip(pooled_keys, holm_bonferroni([pooled_tests[k] for k in pooled_keys])))

    # 2. Attention throughput & speedup ratios (matched with per-phase NVML)
    attn_map = {}
    for row in bench_raw["attention_bench"]:
        attn_map[(row["B"], row["L"], row["arm"])] = row

    attn_comparisons = []
    for B in (1, 8, 16):
        for L in (2048, 8192, 32768):
            bf = attn_map[(B, L, "bf16")]
            fp8 = attn_map[(B, L, "k8v8_fp8")]
            k44 = attn_map[(B, L, "k4v4")]
            k48 = attn_map[(B, L, "k4v8_swapped")]
            k84 = attn_map[(B, L, "k8v4")]
            fwht = attn_map[(B, L, "k8v4_fwht")]
            attn_comparisons.append(
                {
                    "B": B,
                    "L": L,
                    "bf16_ms": round(bf["ms_per_iter"], 6),
                    "k8v8_fp8_ms": round(fp8["ms_per_iter"], 6),
                    "k4v4_ms": round(k44["ms_per_iter"], 6),
                    "k4v8_swapped_ms": round(k48["ms_per_iter"], 6),
                    "k8v4_ms": round(k84["ms_per_iter"], 6),
                    "k8v4_fwht_ms": round(fwht["ms_per_iter"], 6),
                    "k8v4_vs_bf16_speedup": round(bf["ms_per_iter"] / k84["ms_per_iter"], 4),
                    "k8v4_fwht_vs_bf16_speedup": round(bf["ms_per_iter"] / fwht["ms_per_iter"], 4),
                    "k8v4_vs_k8v8_speedup": round(fp8["ms_per_iter"] / k84["ms_per_iter"], 4),
                    "k8v4_fwht_vs_k8v8_speedup": round(fp8["ms_per_iter"] / fwht["ms_per_iter"], 4),
                    "fwht_overhead_pct": round(
                        100.0 * (fwht["ms_per_iter"] - k84["ms_per_iter"]) / k84["ms_per_iter"], 3
                    ),
                    "k8v4_fwht_bw_gbs": round(fwht["eff_bw_gbs"], 2),
                    "bf16_bw_gbs": round(bf["eff_bw_gbs"], 2),
                }
            )

    # 3. End-to-end braided layer speedups + real NVML J/tok & tok/J
    layer_map = {}
    for row in bench_raw["layer_bench"]:
        layer_map[(row["B"], row["L"], row["layer_arm"])] = row

    overall_pw = nvml["overall"]["nvml_avg_power_w"]
    layer_comparisons = []
    for B in (1, 8, 16):
        for L in (2048, 8192, 32768):
            ref = layer_map[(B, L, "bf16_ref")]
            brd = layer_map[(B, L, "braided_joint1b_k8v4_fwht")]

            p_ref_phase = nvml["phases"].get(ref["phase"], {})
            p_brd_phase = nvml["phases"].get(brd["phase"], {})
            pw_ref = (
                p_ref_phase["nvml_avg_power_w"]
                if p_ref_phase.get("samples", 0) >= 2
                else overall_pw
            )
            pw_brd = (
                p_brd_phase["nvml_avg_power_w"]
                if p_brd_phase.get("samples", 0) >= 2
                else overall_pw
            )

            j_tok_ref = pw_ref * (ref["ms_per_tok"] * 1e-3)
            j_tok_brd = pw_brd * (brd["ms_per_tok"] * 1e-3)
            tok_j_ref = (1.0 / j_tok_ref) if j_tok_ref > 0 else 0.0
            tok_j_brd = (1.0 / j_tok_brd) if j_tok_brd > 0 else 0.0

            layer_comparisons.append(
                {
                    "B": B,
                    "L": L,
                    "proj_path": brd["proj_path"],
                    "bf16_ms_per_step": round(ref["ms_per_iter"], 6),
                    "braided_ms_per_step": round(brd["ms_per_iter"], 6),
                    "bf16_ms_per_tok": round(ref["ms_per_tok"], 6),
                    "braided_ms_per_tok": round(brd["ms_per_tok"], 6),
                    "speedup_vs_bf16": round(ref["ms_per_iter"] / brd["ms_per_iter"], 4),
                    "bf16_nvml_avg_power_w": round(pw_ref, 3),
                    "braided_nvml_avg_power_w": round(pw_brd, 3),
                    "bf16_nvml_samples": int(p_ref_phase.get("samples", 0)),
                    "braided_nvml_samples": int(p_brd_phase.get("samples", 0)),
                    "bf16_energy_j_per_tok": round(j_tok_ref, 8),
                    "braided_energy_j_per_tok": round(j_tok_brd, 8),
                    "bf16_energy_tok_per_j": round(tok_j_ref, 3),
                    "braided_energy_tok_per_j": round(tok_j_brd, 3),
                    "energy_j_per_tok_ratio": round(j_tok_brd / max(j_tok_ref, 1e-30), 4),
                    "energy_tok_per_j_gain": round(tok_j_brd / max(tok_j_ref, 1e-30), 4),
                }
            )

    # 4. Honest Kill-Gate Evaluation (zero cherry-picking)
    # Gate 1: K8V4 & K8V4-FWHT beat BOTH K4V4 & K4V8 by >= 10x on KL and top-1 flip rate
    #         (p_Holm < 1e-10) and K8V4-FWHT strictly improves over unrotated K8V4 on heavy-tailed keys
    macro_kl_k8v4_vs_k4v4 = agg["k4v4"]["macro_mean_attn_kl"] / max(agg["k8v4"]["macro_mean_attn_kl"], 1e-30)
    macro_kl_k8v4_vs_k4v8 = agg["k4v8_swapped"]["macro_mean_attn_kl"] / max(agg["k8v4"]["macro_mean_attn_kl"], 1e-30)
    macro_kl_fwht_vs_k4v4 = agg["k4v4"]["macro_mean_attn_kl"] / max(agg["k8v4_fwht"]["macro_mean_attn_kl"], 1e-30)
    macro_kl_fwht_vs_k4v8 = agg["k4v8_swapped"]["macro_mean_attn_kl"] / max(agg["k8v4_fwht"]["macro_mean_attn_kl"], 1e-30)

    def safe_ratio(a, b):
        if b == 0:
            return float("inf") if a > 0 else 1.0
        return a / b

    macro_flip_k8v4_vs_k4v4 = safe_ratio(agg["k4v4"]["total_top1_flips"], agg["k8v4"]["total_top1_flips"])
    macro_flip_k8v4_vs_k4v8 = safe_ratio(agg["k4v8_swapped"]["total_top1_flips"], agg["k8v4"]["total_top1_flips"])
    macro_flip_fwht_vs_k4v4 = safe_ratio(agg["k4v4"]["total_top1_flips"], agg["k8v4_fwht"]["total_top1_flips"])
    macro_flip_fwht_vs_k4v8 = safe_ratio(agg["k4v8_swapped"]["total_top1_flips"], agg["k8v4_fwht"]["total_top1_flips"])

    heavy_cells = [c for c in cell_summaries if c["dist"] == "heavy_tailed_outlier"]
    heavy_fwht_strictly_better = all(c["kl_gain_fwht_vs_k8v4"] > 1.0 for c in heavy_cells)
    all_cells_kl_10x = all(
        c["kl_ratio_k8v4_vs_k4v4"] >= 10.0
        and c["kl_ratio_k8v4_vs_k4v8"] >= 10.0
        and c["kl_ratio_fwht_vs_k4v4"] >= 10.0
        and c["kl_ratio_fwht_vs_k4v8"] >= 10.0
        for c in cell_summaries
    )
    gate1_pass = (
        all_cells_kl_10x
        and macro_flip_k8v4_vs_k4v4 >= 10.0
        and macro_flip_k8v4_vs_k4v8 >= 10.0
        and macro_flip_fwht_vs_k4v4 >= 10.0
        and macro_flip_fwht_vs_k4v8 >= 10.0
        and pooled_holm["k8v4_kl_vs_k4v8"] < 1e-10
        and pooled_holm["fwht_kl_vs_k4v8"] < 1e-10
        and pooled_holm["fwht_flip_vs_k4v8"] < 1e-10
        and heavy_fwht_strictly_better
    )

    # Gate 2: sanitizers 3/3 clean, 0 spills, K8V4/K8V4-FWHT >= 1.6x vs BF16 at L>=8192 and >= 1.15x vs K8V8,
    #         Arm 4 braided >= 1.8x at B=1 and >= 1.4x at B=8 with <= 0.65x J/tok
    attn_long = [r for r in attn_comparisons if r["L"] >= 8192]
    min_k8v4_vs_bf16_long = min(r["k8v4_vs_bf16_speedup"] for r in attn_long)
    min_fwht_vs_bf16_long = min(r["k8v4_fwht_vs_bf16_speedup"] for r in attn_long)
    min_k8v4_vs_k8v8_long = min(r["k8v4_vs_k8v8_speedup"] for r in attn_long)
    min_fwht_vs_k8v8_long = min(r["k8v4_fwht_vs_k8v8_speedup"] for r in attn_long)

    b1_layers = [r for r in layer_comparisons if r["B"] == 1]
    b8_layers = [r for r in layer_comparisons if r["B"] == 8]
    b16_layers = [r for r in layer_comparisons if r["B"] == 16]
    min_b1_speedup = min(r["speedup_vs_bf16"] for r in b1_layers)
    min_b8_speedup = min(r["speedup_vs_bf16"] for r in b8_layers)
    min_b16_speedup = min(r["speedup_vs_bf16"] for r in b16_layers)
    max_b1_j_ratio = max(r["energy_j_per_tok_ratio"] for r in b1_layers)
    max_b8_j_ratio = max(r["energy_j_per_tok_ratio"] for r in b8_layers)

    gate2_pass = (
        sanitizers_all_clean
        and ptxas["nonzero_spill_count"] == 0
        and bool(verify_raw["all_pass"])
        and min_k8v4_vs_bf16_long >= 1.6
        and min_fwht_vs_bf16_long >= 1.6
        and min_k8v4_vs_k8v8_long >= 1.15
        and min_fwht_vs_k8v8_long >= 1.15
        and min_b1_speedup >= 1.8
        and min_b8_speedup >= 1.4
        and max_b1_j_ratio <= 0.65
        and max_b8_j_ratio <= 0.65
    )

    summary = {
        "hardware": {
            "gpu_name": nvml["gpu_name"],
            "sm_count": bench_raw["sm_count"],
            "peak_bw_gbs": round(bench_raw["peak_bw_gbs"], 2),
            "power_limit_w": nvml["power_limit_w"],
            "nvml_backend": nvml["backend"],
            "nvml_avg_power_w": nvml["overall"]["nvml_avg_power_w"],
            "nvml_peak_power_w": nvml["overall"]["nvml_peak_power_w"],
            "energy_wh_run": nvml["overall"]["energy_wh_run"],
            "nvml_samples_total": nvml["overall"]["samples"],
            "nvml_sampling_hz_actual": nvml["overall"]["sampling_hz_actual"],
            "energy_disclaimer": nvml["energy_disclaimer"],
        },
        "verification": {
            "all_pass": bool(verify_raw["all_pass"]),
            "fp4_codec_mismatches": verify_raw["fp4_codec_mismatches"],
            "fwht128_involution_max_abs": verify_raw["fwht128_involution_max_abs"],
            "fwht128_inner_prod_max_abs": verify_raw["fwht128_inner_prod_max_abs"],
            "attention_parity_count": len(verify_raw["attention_parity"]),
            "attention_parity_max_rel_l2": max(
                r["rel_l2_vs_f64"] for r in verify_raw["attention_parity"]
            ),
            "joint1b_parity_count": len(verify_raw["joint1b_parity"]),
            "joint1b_parity_max_rel_l2": max(
                r["rel_l2_vs_f64"] for r in verify_raw["joint1b_parity"]
            ),
            "ptxas_kernel_count": ptxas["kernel_count"],
            "ptxas_nonzero_spill_count": ptxas["nonzero_spill_count"],
            "ptxas_max_registers": ptxas["max_registers"],
            "sass_summary": sass,
            "sanitizers": sanitizers,
            "sanitizers_all_clean": sanitizers_all_clean,
        },
        "quality_aggregate": agg,
        "quality_pooled_p_raw": pooled_tests,
        "quality_pooled_p_holm": pooled_holm,
        "quality_cells": cell_summaries,
        "attention_comparisons": attn_comparisons,
        "layer_comparisons": layer_comparisons,
        "gates": {
            "gate1_softmax_key_cliff_and_cure": {
                "pass": gate1_pass,
                "all_cells_kl_ge_10x": all_cells_kl_10x,
                "macro_kl_k8v4_vs_k4v4": round(macro_kl_k8v4_vs_k4v4, 3),
                "macro_kl_k8v4_vs_k4v8": round(macro_kl_k8v4_vs_k4v8, 3),
                "macro_kl_fwht_vs_k4v4": round(macro_kl_fwht_vs_k4v4, 3),
                "macro_kl_fwht_vs_k4v8": round(macro_kl_fwht_vs_k4v8, 3),
                "macro_flip_k8v4_vs_k4v4": (
                    "inf" if math.isinf(macro_flip_k8v4_vs_k4v4) else round(macro_flip_k8v4_vs_k4v4, 3)
                ),
                "macro_flip_k8v4_vs_k4v8": (
                    "inf" if math.isinf(macro_flip_k8v4_vs_k4v8) else round(macro_flip_k8v4_vs_k4v8, 3)
                ),
                "macro_flip_fwht_vs_k4v4": (
                    "inf" if math.isinf(macro_flip_fwht_vs_k4v4) else round(macro_flip_fwht_vs_k4v4, 3)
                ),
                "macro_flip_fwht_vs_k4v8": (
                    "inf" if math.isinf(macro_flip_fwht_vs_k4v8) else round(macro_flip_fwht_vs_k4v8, 3)
                ),
                "heavy_tailed_fwht_strictly_better": heavy_fwht_strictly_better,
                "p_holm_k8v4_kl_vs_k4v8": pooled_holm["k8v4_kl_vs_k4v8"],
                "p_holm_fwht_kl_vs_k4v8": pooled_holm["fwht_kl_vs_k4v8"],
                "p_holm_fwht_flip_vs_k4v8": pooled_holm["fwht_flip_vs_k4v8"],
            },
            "gate2_sm120_throughput_and_braided_layer": {
                "pass": gate2_pass,
                "sanitizers_all_clean": sanitizers_all_clean,
                "zero_spills": (ptxas["nonzero_spill_count"] == 0),
                "min_k8v4_vs_bf16_long": min_k8v4_vs_bf16_long,
                "min_fwht_vs_bf16_long": min_fwht_vs_bf16_long,
                "min_k8v4_vs_k8v8_long": min_k8v4_vs_k8v8_long,
                "min_fwht_vs_k8v8_long": min_fwht_vs_k8v8_long,
                "min_layer_b1_speedup": min_b1_speedup,
                "min_layer_b8_speedup": min_b8_speedup,
                "min_layer_b16_speedup": min_b16_speedup,
                "max_layer_b1_j_per_tok_ratio": max_b1_j_ratio,
                "max_layer_b8_j_per_tok_ratio": max_b8_j_ratio,
            },
        },
    }

    out_path = rdir / "sm120_k8v4_joint1b46_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[SUMMARY] wrote {out_path}")
    print(
        f"[GATES] Gate1={gate1_pass} Gate2={gate2_pass} "
        f"(sanitizers={sanitizers_all_clean}, spills={ptxas['nonzero_spill_count']}, "
        f"min_fwht_vs_bf16_long={min_fwht_vs_bf16_long:.3f}x, "
        f"min_fwht_vs_k8v8_long={min_fwht_vs_k8v8_long:.3f}x, "
        f"layer_B1={min_b1_speedup:.3f}x, layer_B8={min_b8_speedup:.3f}x, "
        f"B1_J_ratio={max_b1_j_ratio:.3f}, B8_J_ratio={max_b8_j_ratio:.3f})"
    )


if __name__ == "__main__":
    main()
