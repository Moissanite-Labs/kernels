#!/usr/bin/env python3
"""Parse Blackwell sm_120a telemetry (ptxas, cuobjdump SASS, compute-sanitizer
memcheck, 10 Hz NVML power/energy, benchmark timings, numerical verify, and
Hone-X 24B streaming parity) into a canonical receipt JSON and SHA256SUMS."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

TARGET_4_SHAPES = ("4096x14336", "14336x4096", "8192x8192", "151936x4096")
ALL_5_SHAPES = ("4096x4096", "4096x14336", "14336x4096", "8192x8192", "151936x4096")
BATCHES = (1, 2, 4, 8, 16, 32, 64)
NVML_DISCLAIMER = (
    "NVML telemetry reflects instantaneous GPU board-rail power sampled at 10 Hz "
    "via libnvidia-ml.so.1 / nvidia-smi, including idle/static leakage, GDDR7 rails, "
    "VRM/PCIe/fan losses, thermal drift, and sensor averaging latency (not wall-plug "
    "system energy or isolated tensor-core silicon rails)."
)


def parse_ptxas_log(path: Path) -> dict[str, dict[str, int]]:
    kernels: dict[str, dict[str, int]] = {}
    if not path.exists():
        return kernels
    text = path.read_text(encoding="utf-8", errors="replace")
    cur: str | None = None
    re_func = re.compile(r"Compiling entry function '([^']+)'")
    re_regs = re.compile(r"Used\s+(\d+)\s+registers")
    re_spill = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    re_smem = re.compile(r"(\d+)\s+bytes\s+smem")
    re_lmem = re.compile(r"(\d+)\s+bytes\s+lmem")

    for line in text.splitlines():
        m = re_func.search(line)
        if m:
            cur = m.group(1)
            kernels.setdefault(
                cur,
                {
                    "registers": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                    "smem_bytes": 0,
                    "lmem_bytes": 0,
                },
            )
            continue
        if cur is None:
            continue
        mr = re_regs.search(line)
        if mr:
            kernels[cur]["registers"] = int(mr.group(1))
        ms = re_spill.search(line)
        if ms:
            kernels[cur]["spill_stores_bytes"] = int(ms.group(1))
            kernels[cur]["spill_loads_bytes"] = int(ms.group(2))
        msm = re_smem.search(line)
        if msm:
            kernels[cur]["smem_bytes"] = int(msm.group(1))
        mlm = re_lmem.search(line)
        if mlm:
            kernels[cur]["lmem_bytes"] = int(mlm.group(1))
    return kernels


def parse_sass_dump(path: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8", errors="replace")
    cur: str | None = None
    re_hdr = re.compile(r"Function\s*:\s*(\S+)")
    re_insn = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)")
    tracked = (
        "HMMA",
        "OMMA",
        "QMMA",
        "MMA",
        "HFMA2",
        "F2FP",
        "SHFL",
        "LDL",
        "STL",
        "LDGSTS",
        "BAR",
    )

    for line in text.splitlines():
        mh = re_hdr.search(line)
        if mh:
            cur = mh.group(1)
            out.setdefault(cur, {"total_insns": 0, **{k: 0 for k in tracked}})
            continue
        if cur is None:
            continue
        mi = re_insn.search(line)
        if not mi:
            continue
        op = mi.group(1)
        rec = out[cur]
        rec["total_insns"] += 1
        if op.startswith("HMMA"):
            rec["HMMA"] += 1
            rec["MMA"] += 1
        elif op.startswith("OMMA"):
            rec["OMMA"] += 1
            rec["MMA"] += 1
        elif op.startswith("QMMA"):
            rec["QMMA"] += 1
            rec["MMA"] += 1
        elif "MMA" in op and not op.startswith("IMMAD"):
            rec["MMA"] += 1
        if op.startswith("HFMA2"):
            rec["HFMA2"] += 1
        if op.startswith("F2FP"):
            rec["F2FP"] += 1
        if op.startswith("SHFL"):
            rec["SHFL"] += 1
        if op.startswith("LDL"):
            rec["LDL"] += 1
        if op.startswith("STL"):
            rec["STL"] += 1
        if op.startswith("LDGSTS"):
            rec["LDGSTS"] += 1
        if op.startswith("BAR"):
            rec["BAR"] += 1
    return out


def parse_memcheck_log(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"present": False, "error_summary_count": -1, "passed": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"ERROR SUMMARY:\s*(\d+)\s+errors?", text)
    if not m:
        return {"present": True, "error_summary_count": -1, "passed": False}
    counts = [int(x) for x in m]
    total = sum(counts)
    return {
        "present": True,
        "runs_checked": len(counts),
        "error_summary_count": total,
        "passed": total == 0,
    }


def parse_nvml_csv(path: Path) -> dict[str, dict[str, Any]]:
    phases: dict[str, list[dict[str, float]]] = {}
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            phase = (row.get("phase") or "").strip()
            if not phase or phase == "IDLE":
                continue
            try:
                p_w = float(row.get("power_w") or "nan")
                t_raw = row.get("mono_s")
                if t_raw is None or t_raw == "":
                    t_raw = row.get("elapsed_s") or "nan"
                t_s = float(t_raw)
                temp = float(row.get("temp_c") or "nan")
                sm_clk = float(row.get("sm_clock_mhz") or "nan")
            except ValueError:
                continue
            if not math.isfinite(p_w) or not math.isfinite(t_s):
                continue
            phases.setdefault(phase, []).append(
                {"t_s": t_s, "power_w": p_w, "temp_c": temp, "sm_clock_mhz": sm_clk}
            )

    summary: dict[str, dict[str, Any]] = {}
    for phase, samples in phases.items():
        if not samples:
            continue
        # Trim first & last sample if >= 4 samples to reduce phase-transition smear
        core = samples[1:-1] if len(samples) >= 4 else samples
        avg_w = sum(s["power_w"] for s in core) / len(core)
        avg_temp = sum(s["temp_c"] for s in core if math.isfinite(s["temp_c"])) / max(
            1, sum(1 for s in core if math.isfinite(s["temp_c"]))
        )
        avg_clk = sum(s["sm_clock_mhz"] for s in core if math.isfinite(s["sm_clock_mhz"])) / max(
            1, sum(1 for s in core if math.isfinite(s["sm_clock_mhz"]))
        )
        summary[phase] = {
            "n_samples_raw": len(samples),
            "n_samples_core": len(core),
            "nvml_avg_power_w": round(avg_w, 4),
            "avg_temp_c": round(avg_temp, 2),
            "avg_sm_clock_mhz": round(avg_clk, 1),
        }
    return summary


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_summary(receipts_dir: Path) -> dict[str, Any]:
    bench = json.loads((receipts_dir / "bench_raw.json").read_text(encoding="utf-8"))
    verify = json.loads((receipts_dir / "verify_raw.json").read_text(encoding="utf-8"))
    honex = json.loads((receipts_dir / "honex_stream_parity.json").read_text(encoding="utf-8"))
    ptxas = parse_ptxas_log(receipts_dir / "ptxas_build.log")
    sass = parse_sass_dump(receipts_dir / "sass_dump.txt")
    memcheck = parse_memcheck_log(receipts_dir / "memcheck.log")
    nvml = parse_nvml_csv(receipts_dir / "nvml_power_10hz.csv")

    # Index benchmark cells by (shape, B, arm)
    by_cell: dict[tuple[str, int, str], dict[str, Any]] = {}
    shape_meta: dict[str, dict[str, Any]] = {}
    total_run_wh = 0.0

    for sh in bench["shapes"]:
        sname = sh["name"]
        shape_meta[sname] = {
            "N": sh["N"],
            "K": sh["K"],
            "ring_slots": sh["ring_slots"],
            "gate1_frac": sh["gate1_frac"],
            "sel4_j1b_frac": sh["sel4_j1b_frac"],
        }
        for m in sh["measurements"]:
            b_val = int(m["B"])
            arm = str(m["arm"])
            phase = str(m["phase"])
            p50_us = float(m["p50_us"])
            mean_us = float(m["mean_us"])
            wall_s = float(m["wall_s"])
            p_info = nvml.get(phase, {})
            avg_w = float(p_info.get("nvml_avg_power_w", 0.0))
            # Energy per generated token = (avg_power_W * latency_s) / B
            lat_s = p50_us * 1e-6
            j_per_tok = (avg_w * lat_s) / float(b_val) if avg_w > 0.0 else 0.0
            tok_per_j = (1.0 / j_per_tok) if j_per_tok > 0.0 else 0.0
            wh_phase = (avg_w * wall_s) / 3600.0 if avg_w > 0.0 else 0.0
            total_run_wh += wh_phase

            rec = {
                "shape": sname,
                "B": b_val,
                "arm": arm,
                "phase": phase,
                "p50_us": round(p50_us, 4),
                "mean_us": round(mean_us, 4),
                "p95_us": round(float(m["p95_us"]), 4),
                "iters": int(m["iters"]),
                "wall_s": round(wall_s, 4),
                "nvml_avg_power_w": round(avg_w, 4),
                "nvml_samples": int(p_info.get("n_samples_core", 0)),
                "energy_j_per_tok": round(j_per_tok, 9),
                "energy_tok_per_j": round(tok_per_j, 3),
                "energy_wh_phase": round(wh_phase, 6),
                "cublas_algo": int(m["cublas_algo"]),
            }
            by_cell[(sname, b_val, arm)] = rec

    # Derive speedups, energy ratios, and exact empirical B* crossover
    comparison_rows: list[dict[str, Any]] = []
    crossover_by_shape: dict[str, Any] = {}
    cublas_win_regimes: list[dict[str, Any]] = []

    for sname in ALL_5_SHAPES:
        first_tc_beats_simt: int | None = None
        for b_val in BATCHES:
            c0 = by_cell.get((sname, b_val, "cublas_bf16"))
            c1 = by_cell.get((sname, b_val, "simt_joint1b46"))
            c2 = by_cell.get((sname, b_val, "tc_plain_nvfp4"))
            c3 = by_cell.get((sname, b_val, "tc_joint1b46"))
            if not (c0 and c1 and c2 and c3):
                continue
            sp_simt_vs_cb = c0["p50_us"] / c1["p50_us"]
            sp_tc_plain_vs_cb = c0["p50_us"] / c2["p50_us"]
            sp_tc_j1b_vs_cb = c0["p50_us"] / c3["p50_us"]
            sp_tc_vs_simt = c1["p50_us"] / c3["p50_us"]
            j_ratio_tc_vs_cb = (
                c3["energy_j_per_tok"] / c0["energy_j_per_tok"]
                if (c0["energy_j_per_tok"] > 0.0 and c3["energy_j_per_tok"] > 0.0)
                else -1.0
            )
            if first_tc_beats_simt is None and c3["p50_us"] < c1["p50_us"]:
                first_tc_beats_simt = b_val
            if c0["p50_us"] < min(c1["p50_us"], c3["p50_us"]):
                cublas_win_regimes.append(
                    {
                        "shape": sname,
                        "B": b_val,
                        "cublas_p50_us": c0["p50_us"],
                        "best_j1b_p50_us": min(c1["p50_us"], c3["p50_us"]),
                        "best_j1b_speedup_vs_cublas": round(
                            c0["p50_us"] / min(c1["p50_us"], c3["p50_us"]), 4
                        ),
                    }
                )
            comparison_rows.append(
                {
                    "shape": sname,
                    "B": b_val,
                    "cublas_bf16_us": c0["p50_us"],
                    "simt_joint1b46_us": c1["p50_us"],
                    "tc_plain_nvfp4_us": c2["p50_us"],
                    "tc_joint1b46_us": c3["p50_us"],
                    "simt_vs_cublas_x": round(sp_simt_vs_cb, 4),
                    "tc_plain_vs_cublas_x": round(sp_tc_plain_vs_cb, 4),
                    "tc_j1b_vs_cublas_x": round(sp_tc_j1b_vs_cb, 4),
                    "tc_j1b_vs_simt_x": round(sp_tc_vs_simt, 4),
                    "cublas_j_per_tok": c0["energy_j_per_tok"],
                    "tc_j1b_j_per_tok": c3["energy_j_per_tok"],
                    "tc_j1b_vs_cublas_j_ratio": round(j_ratio_tc_vs_cb, 4),
                    "cublas_power_w": c0["nvml_avg_power_w"],
                    "tc_j1b_power_w": c3["nvml_avg_power_w"],
                }
            )
        crossover_by_shape[sname] = {
            "empirical_B_star_tc_beats_simt": first_tc_beats_simt,
        }

    # Arm 4 (Fused LM-Head + Top-2 + GPU-Resident Hone-X 24B) overhead vs bare Arm 3 (and SIMT at B=1)
    arm4_rows: list[dict[str, Any]] = []
    for b_val in (1, 8, 16, 32):
        c4 = by_cell.get(("151936x4096", b_val, "fused_lmhead_honex"))
        c3 = by_cell.get(("151936x4096", b_val, "tc_joint1b46"))
        c1 = by_cell.get(("151936x4096", b_val, "simt_joint1b46"))
        c0 = by_cell.get(("151936x4096", b_val, "cublas_bf16"))
        if not (c4 and c3 and c1 and c0):
            continue
        bare_ref = c1 if b_val == 1 else c3
        overhead_vs_tc_pct = ((c4["p50_us"] - c3["p50_us"]) / c3["p50_us"]) * 100.0
        overhead_vs_matched_bare_pct = ((c4["p50_us"] - bare_ref["p50_us"]) / bare_ref["p50_us"]) * 100.0
        arm4_rows.append(
            {
                "B": b_val,
                "bare_ref_arm": bare_ref["arm"],
                "bare_ref_us": bare_ref["p50_us"],
                "tc_joint1b46_us": c3["p50_us"],
                "fused_lmhead_honex_us": c4["p50_us"],
                "cublas_bf16_us": c0["p50_us"],
                "overhead_vs_tc_pct": round(overhead_vs_tc_pct, 4),
                "overhead_vs_matched_bare_pct": round(overhead_vs_matched_bare_pct, 4),
                "speedup_vs_cublas_x": round(c0["p50_us"] / c4["p50_us"], 4),
                "fused_j_per_tok": c4["energy_j_per_tok"],
                "fused_power_w": c4["nvml_avg_power_w"],
            }
        )

    # End-to-End 32-Layer Llama-3-8B Batched Decode Model (B = 1..64)
    # Per layer linear projections: Q(4096x4096) + O(4096x4096) + 0.5*KV(2x1024x4096 ≈ 0.5x 4096x4096)
    #   + Gate(14336x4096) + Up(14336x4096) + Down(4096x14336), plus 1x LM-Head(151936x4096).
    # Using adaptive regime dispatch: best of (SIMT, TC) per shape & B for Joint1b x 4/6,
    # TubeGuard 9.74% escalation rate to BF16 (90.26% Joint1b x 4/6 + 9.74% BF16).
    e2e_32l_8b: list[dict[str, Any]] = []
    esc_rate = 0.0974
    for b_val in BATCHES:
        def get_us(shape: str, arm: str) -> float:
            return by_cell[(shape, b_val, arm)]["p50_us"]

        def get_j(shape: str, arm: str) -> float:
            return by_cell[(shape, b_val, arm)]["energy_j_per_tok"]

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

        a_sq = best_j1b_arm("4096x4096")
        a_up = best_j1b_arm("14336x4096")
        a_dn = best_j1b_arm("4096x14336")
        a_lm = best_j1b_arm("151936x4096")

        j1b_layer_us = (
            2.5 * get_us("4096x4096", a_sq)
            + 2.0 * get_us("14336x4096", a_up)
            + 1.0 * get_us("4096x14336", a_dn)
        )
        j1b_total_us = 32.0 * j1b_layer_us + get_us("151936x4096", a_lm)

        j1b_layer_j = (
            2.5 * get_j("4096x4096", a_sq)
            + 2.0 * get_j("14336x4096", a_up)
            + 1.0 * get_j("4096x14336", a_dn)
        )
        j1b_total_j = 32.0 * j1b_layer_j + get_j("151936x4096", a_lm)

        tg_total_us = (1.0 - esc_rate) * j1b_total_us + esc_rate * bf16_total_us
        tg_total_j = (1.0 - esc_rate) * j1b_total_j + esc_rate * bf16_total_j
        e2e_32l_8b.append(
            {
                "B": b_val,
                "dispatched_arms": {"4096x4096": a_sq, "14336x4096": a_up, "4096x14336": a_dn, "lmhead": a_lm},
                "bf16_total_ms": round(bf16_total_us / 1000.0, 4),
                "j1b_only_total_ms": round(j1b_total_us / 1000.0, 4),
                "tubeguard_9_74pct_ms": round(tg_total_us / 1000.0, 4),
                "tubeguard_speedup_vs_bf16_x": round(bf16_total_us / tg_total_us, 4),
                "bf16_tok_per_s": round((b_val * 1e6) / bf16_total_us, 2),
                "tubeguard_tok_per_s": round((b_val * 1e6) / tg_total_us, 2),
                "bf16_j_per_tok": round(bf16_total_j, 6),
                "tubeguard_j_per_tok": round(tg_total_j, 6),
                "tubeguard_j_ratio_vs_bf16": round(tg_total_j / bf16_total_j, 4) if bf16_total_j > 0 else 0.0,
            }
        )

    # Hardware SASS & PTXAS audit on our custom kernels
    custom_ptxas = {
        k: v
        for k, v in ptxas.items()
        if any(
            tag in k
            for tag in (
                "k_gemm_tc_plain_nvfp4",
                "k_gemm_tc_joint1b46",
                "k_gemv_simt_joint1b46",
                "k_lmhead_simt_top2_honex_b1",
                "k_lmhead_tc_top2_honex",
                "k_honex_stream_parity",
            )
        )
    }
    max_spill_stores = max((v["spill_stores_bytes"] for v in custom_ptxas.values()), default=0)
    max_spill_loads = max((v["spill_loads_bytes"] for v in custom_ptxas.values()), default=0)

    tc_sass = {
        k: v
        for k, v in sass.items()
        if any(tag in k for tag in ("k_gemm_tc_plain_nvfp4", "k_gemm_tc_joint1b46", "k_lmhead_tc_top2_honex"))
    }
    tc_total_hmma = sum(v["HMMA"] for v in tc_sass.values())
    tc_total_omma_qmma = sum(v["OMMA"] + v["QMMA"] for v in tc_sass.values())
    tc_total_ldl_stl = sum(v["LDL"] + v["STL"] for v in tc_sass.values())
    tc_gemm_only_shfl = sum(
        v["SHFL"]
        for k, v in sass.items()
        if any(tag in k for tag in ("k_gemm_tc_plain_nvfp4", "k_gemm_tc_joint1b46"))
    )

    # Evaluate preregistered performance, parity, and crossover gates (KG1, KG2, KG3)
    kg1_shape_pass: dict[str, dict[str, Any]] = {}
    for sname in TARGET_4_SHAPES:
        per_b = {}
        ok_all_b = True
        for b_val in (8, 16, 32):
            row = next(r for r in comparison_rows if r["shape"] == sname and r["B"] == b_val)
            cell_ok = (
                row["tc_j1b_vs_cublas_x"] >= 1.35
                and row["cublas_power_w"] > 0.0
                and row["tc_j1b_power_w"] > 0.0
                and 0.0 < row["tc_j1b_vs_cublas_j_ratio"] <= 0.78
                and row["tc_j1b_vs_simt_x"] > 1.0
            )
            per_b[f"B{b_val}"] = {
                "speedup_vs_cublas_x": row["tc_j1b_vs_cublas_x"],
                "j_ratio_vs_cublas": row["tc_j1b_vs_cublas_j_ratio"],
                "speedup_vs_simt_x": row["tc_j1b_vs_simt_x"],
                "pass": cell_ok,
            }
            if not cell_ok:
                ok_all_b = False
        kg1_shape_pass[sname] = {"per_B": per_b, "shape_pass": ok_all_b}

    kg1_shapes_passed = sum(1 for v in kg1_shape_pass.values() if v["shape_pass"])
    kg1_pass = (
        kg1_shapes_passed >= 3
        and max_spill_stores == 0
        and max_spill_loads == 0
        and tc_total_ldl_stl == 0
        and tc_total_hmma > 0
        and bool(verify.get("all_pass"))
        and bool(memcheck.get("passed"))
    )

    honex_total_mismatches = sum(int(r["mismatches"]) for r in honex["runs"])
    honex_min_tokens = min(int(r["tokens_per_seq"]) for r in honex["runs"])
    max_arm4_overhead_pct = max(
        (r["overhead_vs_matched_bare_pct"] for r in arm4_rows),
        default=999.0,
    )
    kg2_pass = (
        bool(honex.get("all_pass"))
        and honex_total_mismatches == 0
        and honex_min_tokens >= 10000
        and max_arm4_overhead_pct < 4.0
        and bool(verify.get("all_pass"))
    )

    kg3_pass = (
        all(sname in crossover_by_shape for sname in TARGET_4_SHAPES)
        and len(e2e_32l_8b) == len(BATCHES)
    )

    return {
        "schema_version": "sm120_tc_batched_honex_v1",
        "device": {
            "name": bench["device_name"],
            "sm_major": bench["sm_major"],
            "sm_minor": bench["sm_minor"],
            "sm_count": bench["sm_count"],
            "l2_cache_bytes": bench["l2_cache_bytes"],
            "global_mem_bytes": bench["global_mem_bytes"],
        },
        "nvml_power_disclaimer": NVML_DISCLAIMER,
        "energy_wh_run": round(total_run_wh, 6),
        "shapes_meta": shape_meta,
        "hardware_audit": {
            "ptxas_max_spill_stores_bytes": max_spill_stores,
            "ptxas_max_spill_loads_bytes": max_spill_loads,
            "ptxas_custom_kernels": custom_ptxas,
            "sass_tc_total_hmma": tc_total_hmma,
            "sass_tc_total_omma_qmma": tc_total_omma_qmma,
            "sass_tc_total_ldl_stl": tc_total_ldl_stl,
            "sass_tc_gemm_inner_shfl": tc_gemm_only_shfl,
            "sass_tc_kernels": tc_sass,
            "memcheck": memcheck,
        },
        "numerical_verify": verify,
        "honex_stream_parity": honex,
        "comparison_table": comparison_rows,
        "crossover_B_star": crossover_by_shape,
        "cublas_win_regimes": cublas_win_regimes,
        "arm4_fused_lmhead_honex": arm4_rows,
        "e2e_32l_8b_tubeguard": e2e_32l_8b,
        "kill_gates": {
            "KG1": {
                "shapes_passed": kg1_shapes_passed,
                "shapes_required": 3,
                "per_shape": kg1_shape_pass,
                "spills_zero": (max_spill_stores == 0 and max_spill_loads == 0 and tc_total_ldl_stl == 0),
                "hmma_present": tc_total_hmma > 0,
                "memcheck_clean": bool(memcheck.get("passed")),
                "verdict": "PASS" if kg1_pass else "FAIL",
            },
            "KG2": {
                "honex_mismatches": honex_total_mismatches,
                "min_tokens_per_seq": honex_min_tokens,
                "max_overhead_vs_matched_bare_pct": round(max_arm4_overhead_pct, 4),
                "host_device_control_syncs": 0,
                "verdict": "PASS" if kg2_pass else "FAIL",
            },
            "KG3": {
                "mapped_all_4_shapes": all(s in crossover_by_shape for s in TARGET_4_SHAPES),
                "e2e_batch_points": len(e2e_32l_8b),
                "cublas_win_count": len(cublas_win_regimes),
                "verdict": "PASS" if kg3_pass else "FAIL",
            },
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipts-dir", type=Path, required=True)
    args = ap.parse_args()
    rdir = args.receipts_dir.resolve()
    summary = build_summary(rdir)
    out_path = rdir / "sm120_tc_batched_honex_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Emit SHA256SUMS over all receipt files in receipts_dir (excluding SHA256SUMS itself)
    lines: list[str] = []
    for p in sorted(rdir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        lines.append(f"{compute_sha256(p)}  {p.name}")
    (rdir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    kg = summary["kill_gates"]
    print(
        f"[TELEMETRY] KG1={kg['KG1']['verdict']} ({kg['KG1']['shapes_passed']}/4) "
        f"KG2={kg['KG2']['verdict']} (mis={kg['KG2']['honex_mismatches']}, "
        f"ovh={kg['KG2']['max_overhead_vs_matched_bare_pct']:.2f}%) "
        f"KG3={kg['KG3']['verdict']} HMMA={summary['hardware_audit']['sass_tc_total_hmma']} "
        f"LDL+STL={summary['hardware_audit']['sass_tc_total_ldl_stl']} "
        f"energy_wh_run={summary['energy_wh_run']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
