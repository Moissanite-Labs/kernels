#!/usr/bin/env python3
"""Deterministic pure-stdlib structural & invariant validator for M1 Max Wave 1/2 CSVs.

Zero bare assert statements. Identical JSON stdout across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def main() -> int:
    caps = json.loads((DATA / "metal_device_caps.json").read_text(encoding="utf-8"))
    require(isinstance(caps, dict) and len(caps) > 0, "metal_device_caps.json empty")

    core_ramp = load_csv("metal_core_ramp.csv")
    by_tg_256 = {
        int(r["num_tgs"]): float(r["gpu_ns"])
        for r in core_ramp
        if int(r["threads_per_tg"]) == 256
    }
    by_tg_1024 = {
        int(r["num_tgs"]): float(r["gpu_ns"])
        for r in core_ramp
        if int(r["threads_per_tg"]) == 1024
    }
    require(1 in by_tg_256 and 32 in by_tg_256 and 33 in by_tg_256, "missing 256-thr TG cliff points")
    require(1 in by_tg_1024 and 32 in by_tg_1024 and 33 in by_tg_1024, "missing 1024-thr TG cliff points")
    tg_cliff_256 = round(by_tg_256[33] / by_tg_256[32], 4)
    tg_cliff_1024 = round(by_tg_1024[33] / by_tg_1024[32], 4)
    require(tg_cliff_256 > 1.5 and tg_cliff_1024 > 1.5, f"expected 32->33 TG cliff >1.5x, got {tg_cliff_256}, {tg_cliff_1024}")

    pchase = load_csv("metal_pchase.csv")
    require(len(pchase) >= 20, "metal_pchase.csv too short")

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

    reg = load_csv("metal_reg_occupancy.csv")
    max_tgs = sorted({int(r["max_threads_per_tg"]) for r in reg})
    require(max_tgs[-1] == 1024 and max_tgs[0] <= 512, f"unexpected maxThreadsPerTG range: {max_tgs}")

    amx_sweep = load_csv("amx_size_sweep.csv")
    sgemm_mt = {
        int(r["N"]): float(r["gflops"])
        for r in amx_sweep
        if r["api"] == "cblas_sgemm" and r["threading"] == "multi"
    }
    require(768 in sgemm_mt and 1024 in sgemm_mt and 1536 in sgemm_mt, "missing sgemm 4096B dip")
    require(sgemm_mt[1024] < sgemm_mt[768] and sgemm_mt[1024] < sgemm_mt[1536], "expected N=1024 dip")

    summary = {
        "study": "m1max-metal-amx-microarch",
        "csv_rows": {
            "metal_core_ramp": len(core_ramp),
            "metal_dvfs_ramp": len(load_csv("metal_dvfs_ramp.csv")),
            "metal_pchase": len(pchase),
            "metal_tgmem": len(tgmem),
            "metal_reg_occupancy": len(reg),
            "amx_size_sweep": len(amx_sweep),
            "amx_topology": len(load_csv("amx_topology.csv")),
            "amx_wakeup": len(load_csv("amx_wakeup.csv")),
        },
        "tg_cliff_33_over_32_t256": tg_cliff_256,
        "tg_cliff_33_over_32_t1024": tg_cliff_1024,
        "tgmem_128b_conflict_ns": bc_128,
        "tgmem_stride1_ns": bc_base,
        "max_threads_per_tg_range": [max_tgs[0], max_tgs[-1]],
        "amx_sgemm_mt_gflops": {
            "768": sgemm_mt[768],
            "1024": sgemm_mt[1024],
            "1536": sgemm_mt[1536],
        },
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
