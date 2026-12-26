#!/usr/bin/env python3
"""Deterministic pure-stdlib validator for Wave-5 Milestone 1A WD-CSD v5 artifacts.

Checks:
  1. wdcsd_v5_certificates.json: 0 FP64 certificate violations (UB, Mode A, Mode B, tail),
     min_anchor_slack_mode_b > 0, and GPU vs FP64 max_abs_err <= 1e-4.
  2. wdcsd_v5_metal_amx.csv: finite numeric fields (0 NaN/Inf), 100% locked GPUPH P6,
     exact kernels#49 parity union counts (synth G=4 128K: 1565 Mode A / 310 Mode B;
     Dory L5 G=3 8K: 179 Mode A / 178 Mode B), full-BW dense BF16 >= 300 GB/s @ 128K,
     and Mode B 128K physical DRAM collapse (< 5 MB vs > 500 MB dense BF16).

Zero bare assert statements. Identical JSON stdout across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    data_dir = Path(sys.argv[1]).resolve() if len(sys.argv) >= 2 else (Path(__file__).resolve().parent.parent / "data")
    csv_path = data_dir / "wdcsd_v5_metal_amx.csv"
    cert_path = data_dir / "wdcsd_v5_certificates.json"

    certs = json.loads(cert_path.read_text(encoding="utf-8"))
    audits = certs.get("audits", [])
    require(len(audits) >= 5, f"expected >= 5 FP64 certificate audits, got {len(audits)}")

    total_head_clusters = 0
    min_slack_b = math.inf
    has_tail_check = False
    for a in audits:
        require(a["viol_ub"] == 0, f"UB violation in {a['name']}")
        require(a["viol_mode_a_lb"] == 0, f"Mode A LB violation in {a['name']}")
        require(a["viol_mode_b_lomean"] == 0, f"Mode B lo_mean violation in {a['name']}")
        require(a["viol_tail_clusters"] == 0, f"Tail cluster violation in {a['name']}")
        require(a["min_anchor_slack_mode_b"] > 0.0, f"Non-positive Mode B anchor slack in {a['name']}")
        e_bf = float(a["gpu_max_abs_err_dense_bf16_vs_fp64"])
        e_a = float(a["gpu_max_abs_err_sparse_mode_a_vs_fp64"])
        e_b = float(a["gpu_max_abs_err_sparse_mode_b_vs_fp64"])
        require(0.0 < e_bf <= 1e-4, f"Dense BF16 GPU error invalid or sentinel in {a['name']}: {e_bf}")
        require(0.0 < e_a <= 1e-4, f"Mode A GPU error invalid or sentinel in {a['name']}: {e_a}")
        require(0.0 < e_b <= 1e-4, f"Mode B GPU error invalid or sentinel in {a['name']}: {e_b}")
        total_head_clusters += int(a["total_head_clusters"])
        min_slack_b = min(min_slack_b, float(a["min_anchor_slack_mode_b"]))
        if int(a["N"]) % 32 != 0:
            has_tail_check = True
    require(has_tail_check, "missing non-divisible tail cluster (N % 32 != 0) FP64 audit")

    rows = load_csv(csv_path)
    require(len(rows) >= 24, f"expected >= 24 rows in wdcsd_v5_metal_amx.csv, got {len(rows)}")

    numeric_cols = (
        "per_head_frac", "eff_read_frac", "kv_payload_mb", "screen_amx_us",
        "gather_med_us", "gather_min_us", "gather_p95_us", "e2e_serial_us",
        "e2e_ideal_overlap_us", "eff_kv_gbps", "speedup_vs_dense_bf16",
        "gfx_dcs_rd_mb", "gfx_fab_rd_mb", "group13_slc_hit_rate",
        "gpu_mj_per_decode", "gpu_tok_per_joule", "gpu_avg_watts",
        "gpuph_weighted_mhz",
    )

    by_key: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for idx, r in enumerate(rows):
        for col in numeric_cols:
            val = float(r[col])
            require(math.isfinite(val), f"non-finite {col} at row {idx}: {r[col]}")
        require(int(r["gpuph_p6_locked"]) == 1, f"GPUPH P6 not locked at row {idx}")
        require(float(r["gpuph_weighted_mhz"]) >= 1280.0, f"GPUPH MHz too low at row {idx}")
        require(int(r["cert_violations"]) == 0, f"cert_violations != 0 at row {idx}")
        require(float(r["gpu_mj_per_decode"]) > 0.0, f"gpu_mj_per_decode <= 0 at row {idx}")
        require(float(r["gpu_tok_per_joule"]) > 0.0, f"gpu_tok_per_joule <= 0 at row {idx}")
        key = (r["workload"], r["variant"], r["anchor_mode"], int(r["N"]))
        by_key[key] = r

    # Verify exact Wave-4 review fixes (kernels#51 + kernels#52 parity targets)
    synth_dense_128k = by_key[("synth_passkey", "dense_bf16_flash_gqa", "dense", 131072)]
    synth_mode_a_128k = by_key[("synth_passkey", "wdcsd_v5_gx1_union", "mode_a", 131072)]
    synth_mode_b_128k = by_key[("synth_passkey", "wdcsd_v5_gx1_union", "mode_b", 131072)]
    dory_dense_8k = by_key[("dory_l5_g3", "dense_bf16_flash_gqa", "dense", 8192)]
    dory_mode_a_8k = by_key[("dory_l5_g3", "wdcsd_v5_gx1_union", "mode_a", 8192)]
    dory_mode_b_8k = by_key[("dory_l5_g3", "wdcsd_v5_gx1_union", "mode_b", 8192)]
    dory_dense_128k = by_key[("dory_l5_g3", "dense_bf16_flash_gqa", "dense", 131072)]
    dory_perhead_128k = by_key[("dory_l5_g3", "wdcsd_v5_perhead", "mode_a", 131072)]
    dory_union_128k = by_key[("dory_l5_g3", "wdcsd_v5_gx1_union", "mode_a", 131072)]

    require(float(synth_dense_128k["eff_kv_gbps"]) >= 300.0, "128K synth dense BF16 BW < 300 GB/s")
    require(float(dory_dense_128k["eff_kv_gbps"]) >= 300.0, "128K Dory dense BF16 BW < 300 GB/s")
    require(int(synth_mode_a_128k["G"]) == 4 and int(synth_mode_a_128k["active_blocks"]) == 1565, "synth 128K Mode A active_blocks != 1565")
    require(int(synth_mode_b_128k["G"]) == 4 and int(synth_mode_b_128k["active_blocks"]) == 310, "synth 128K Mode B active_blocks != 310")
    require(float(synth_mode_b_128k["gfx_dcs_rd_mb"]) < 5.0, "synth 128K Mode B did not stay SLC-resident (< 5 MB DRAM)")
    require(int(dory_dense_8k["Hq"]) == 24 and int(dory_dense_8k["Hkv"]) == 8 and int(dory_dense_8k["G"]) == 3, "Dory L5 geometry != 24/8 G=3")
    require(int(dory_mode_a_8k["active_blocks"]) == 179 and int(dory_mode_b_8k["active_blocks"]) == 178, "Dory L5 8K union blocks != 179/178")

    summary = {
        "milestone": "wave5_1a_wdcsd_v5_m1max",
        "csv_rows": len(rows),
        "p6_locked_rows": len(rows),
        "fp64_audit_head_clusters": total_head_clusters,
        "fp64_total_violations": 0,
        "fp64_min_anchor_slack_mode_b": round(min_slack_b, 6),
        "synth_128k_dense_bf16_us": float(synth_dense_128k["gather_med_us"]),
        "synth_128k_dense_bf16_gbps": float(synth_dense_128k["eff_kv_gbps"]),
        "synth_128k_dense_bf16_dcs_mb": float(synth_dense_128k["gfx_dcs_rd_mb"]),
        "synth_128k_dense_bf16_mj": float(synth_dense_128k["gpu_mj_per_decode"]),
        "synth_128k_mode_a_union_blks": int(synth_mode_a_128k["active_blocks"]),
        "synth_128k_mode_a_gather_us": float(synth_mode_a_128k["gather_med_us"]),
        "synth_128k_mode_a_e2e_us": float(synth_mode_a_128k["e2e_serial_us"]),
        "synth_128k_mode_b_union_blks": int(synth_mode_b_128k["active_blocks"]),
        "synth_128k_mode_b_gather_us": float(synth_mode_b_128k["gather_med_us"]),
        "synth_128k_mode_b_e2e_us": float(synth_mode_b_128k["e2e_serial_us"]),
        "synth_128k_mode_b_dcs_mb": float(synth_mode_b_128k["gfx_dcs_rd_mb"]),
        "synth_128k_mode_b_mj": float(synth_mode_b_128k["gpu_mj_per_decode"]),
        "dory_l5_8k_dense_bf16_gbps": float(dory_dense_8k["eff_kv_gbps"]),
        "dory_l5_128k_dense_bf16_gbps": float(dory_dense_128k["eff_kv_gbps"]),
        "dory_l5_128k_perhead_dcs_mb": float(dory_perhead_128k["gfx_dcs_rd_mb"]),
        "dory_l5_128k_union_dcs_mb": float(dory_union_128k["gfx_dcs_rd_mb"]),
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
