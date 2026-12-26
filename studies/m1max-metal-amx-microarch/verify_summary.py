#!/usr/bin/env python3
"""Deterministic pure-stdlib validator covering every CSV in data/.

Zero bare assert statements. Identical JSON stdout across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

EXPECTED_CSVS = (
    "amx_size_sweep.csv",
    "amx_topology.csv",
    "amx_wakeup.csv",
    "m1max_k47_copy_calibration.csv",
    "metal_core_ramp.csv",
    "metal_dvfs_ramp.csv",
    "metal_pchase.csv",
    "metal_reg_occupancy.csv",
    "metal_reg_occupancy_pipelined.csv",
    "metal_tgem_swizzle_grid_clean.csv",
    "metal_tgem_ushort_23_31.csv",
    "metal_tgmem.csv",
    "wdcsd_metal_amx_parity.csv",
    "wdcsd_v5_metal_amx.csv",
)


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    require(len(rows) > 0, f"{name} is empty")
    return rows


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def main() -> int:
    actual_csvs = tuple(sorted(p.name for p in DATA.glob("*.csv")))
    require(actual_csvs == EXPECTED_CSVS, f"CSV set mismatch: {actual_csvs} != {EXPECTED_CSVS}")

    caps = json.loads((DATA / "metal_device_caps.json").read_text(encoding="utf-8"))
    require(isinstance(caps, dict) and len(caps) > 0, "metal_device_caps.json empty")

    # 1. Core ramp (256 and 1024 threads/TG keyed separately)
    core_ramp = load_csv("metal_core_ramp.csv")
    by_tg_256 = {int(r["num_tgs"]): float(r["gpu_ns"]) for r in core_ramp if int(r["threads_per_tg"]) == 256}
    by_tg_1024 = {int(r["num_tgs"]): float(r["gpu_ns"]) for r in core_ramp if int(r["threads_per_tg"]) == 1024}
    require(1 in by_tg_256 and 32 in by_tg_256 and 33 in by_tg_256, "missing 256-thr TG cliff points")
    require(1 in by_tg_1024 and 32 in by_tg_1024 and 33 in by_tg_1024, "missing 1024-thr TG cliff points")
    tg_cliff_256 = round(by_tg_256[33] / by_tg_256[32], 4)
    tg_cliff_1024 = round(by_tg_1024[33] / by_tg_1024[32], 4)
    require(tg_cliff_256 > 1.5 and tg_cliff_1024 > 1.5, f"expected 32->33 TG cliff >1.5x, got {tg_cliff_256}, {tg_cliff_1024}")

    # 2. Legacy TGEM 128B bank period
    tgmem = load_csv("metal_tgmem.csv")
    bc_128 = {}
    bc_base = {}
    for r in tgmem:
        if r["test"] == "bank_conflict":
            wb = int(r["width_bits"])
            stride = int(r["stride_or_bytes"])
            ns = round(float(r["ns_per_op_or_gflops"]), 4)
            if wb * stride // 8 == 128:
                bc_128[wb] = ns
            if stride == 1:
                bc_base[wb] = ns
    require(16 in bc_128 and 32 in bc_128 and 64 in bc_128, "missing 128B bank-period rows")
    for wb in (16, 32, 64):
        require(wb in bc_base and bc_128[wb] > bc_base[wb] * 1.35, f"expected 128B conflict step >1.35x for {wb}-bit")

    # 3. AMX 4096B stride dip
    amx_sweep = load_csv("amx_size_sweep.csv")
    sgemm_mt = {
        int(r["N"]): float(r["gflops"])
        for r in amx_sweep
        if r["api"] == "cblas_sgemm" and r["threading"] == "multi"
    }
    require(768 in sgemm_mt and 1024 in sgemm_mt and 1536 in sgemm_mt, "missing sgemm 4096B dip")
    require(sgemm_mt[1024] < sgemm_mt[768] and sgemm_mt[1024] < sgemm_mt[1536], "expected N=1024 dip")

    # 4. Canonical warm 100-row k47 copy calibration CSV
    k47 = load_csv("m1max_k47_copy_calibration.csv")
    require(len(k47) == 100, f"expected 100 k47 rows, got {len(k47)}")
    for r in k47:
        require(r["ior_gfx1_dcs_rd_bytes"] == "NA", "expected NA for absent GFX1 DCS RD")
        require(int(r["checksum_mismatches"]) == 0, "k47 checksum mismatch")
        require(math.isfinite(float(r["bw_gbps"])) and float(r["bw_gbps"]) > 200.0, f"cold dip in k47: {r}")

    # 5. Pipelined register occupancy plateau and >=128 spill cliff
    reg = load_csv("metal_reg_occupancy.csv")
    reg_p = load_csv("metal_reg_occupancy_pipelined.csv")
    max_tgs = sorted({int(r["max_threads_per_tg"]) for r in reg})
    require(max_tgs[-1] == 1024 and max_tgs[0] <= 512, f"unexpected maxThreadsPerTG range: {max_tgs}")
    alu_p = {int(r["n_live_regs"]): float(r["tflops"]) for r in reg_p if r["mode"] == "pure_alu"}
    require(32 in alu_p and 120 in alu_p and 144 in alu_p, "missing pipelined occupancy rows")
    require(alu_p[120] > 4.0 and alu_p[144] < alu_p[120] * 0.35, f"unexpected spill cliff: {alu_p[120]} vs {alu_p[144]}")

    # 6. Round 2/3 TGEM swizzle grids & legacy WD-CSD parity CSV
    swz = load_csv("metal_tgem_swizzle_grid_clean.csv")
    require(len(swz) == 448, f"expected 448 swizzle grid rows, got {len(swz)}")
    u16 = load_csv("metal_tgem_ushort_23_31.csv")
    require(len(u16) >= 100, f"metal_tgem_ushort_23_31.csv too short: {len(u16)}")
    wd_old = load_csv("wdcsd_metal_amx_parity.csv")
    require(len(wd_old) >= 20, f"wdcsd_metal_amx_parity.csv too short: {len(wd_old)}")

    # 7. Canonical WD-CSD v5 CSV (structural; full certificate audit in verify_wdcsd_v5.py)
    wd5 = load_csv("wdcsd_v5_metal_amx.csv")
    require(len(wd5) == 26, f"expected 26 wdcsd_v5 rows, got {len(wd5)}")
    for r in wd5:
        require(int(r["gpuph_p6_locked"]) == 1, f"gpuph_p6_locked != 1 in {r.get('label')}")

    csv_rows = {name.removesuffix(".csv"): len(load_csv(name)) for name in EXPECTED_CSVS}
    summary = {
        "study": "m1max-metal-amx-microarch",
        "csv_count": len(EXPECTED_CSVS),
        "csv_rows": csv_rows,
        "tg_cliff_33_over_32_t256": tg_cliff_256,
        "tg_cliff_33_over_32_t1024": tg_cliff_1024,
        "tgmem_128b_conflict_ns": bc_128,
        "tgmem_stride1_ns": bc_base,
        "max_threads_per_tg_range": [max_tgs[0], max_tgs[-1]],
        "pipelined_alu_tflops": {"32": alu_p[32], "120": alu_p[120], "144": alu_p[144]},
        "amx_sgemm_mt_gflops": {
            "768": sgemm_mt[768],
            "1024": sgemm_mt[1024],
            "1536": sgemm_mt[1536],
        },
        "k47_rows": len(k47),
        "wdcsd_v5_rows": len(wd5),
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
