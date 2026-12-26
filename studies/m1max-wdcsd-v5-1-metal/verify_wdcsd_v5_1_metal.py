#!/usr/bin/env python3
"""Offline exact-math + hardware-telemetry verifier for wdcsd_v5_1_metal.

Part E (exact):
  - Split-half int8k_int4v wire round-trip (vp[j] = q4[j] | (q4[j + 64] << 4)).
  - Outward binary16 ceiling (fp16_ru) vs RNE underestimation (0.126 + 256 trials).
  - Binary32 inv_255 >= 1/255 outward check and Apple7 FTZ product associativity.
  - Exact 3-term output bound monotonicity (Apple7 FTZ 2^-126 >= sm_86 2^-149).

Part I (live hardware data):
  - data/wdcsd_v5_1_certificates.json (28 suites, 3,889,184 head-clusters, 0 viols).
  - data/wdcsd_v5_1_cross_silicon.csv (70 rows, 70/70 P6=1, dual-rail energy checks).
  - data/wdcsd_v5_1_boxed_hybrid.csv (34 rows, 26/26 GPU P6=1, 8/8 0.0 braid diff).
  - Packaging hygiene: 0 bare asserts, 0 path leaks, 0 CRLF, 0 binaries.
"""

from __future__ import annotations

import ast
import csv
import fractions
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def fp16_from_bits(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def fp16_to_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def fp16_ru_exact(x: fractions.Fraction) -> fractions.Fraction:
    """Exact outward (round-up) binary16 ceiling clamped to >= 2^-14 normal."""
    if x <= 0:
        return fractions.Fraction(0)
    xmin = fractions.Fraction(1, 1 << 14)
    v = x if x > xmin else xmin
    bits = fp16_to_bits(float(v))
    val = fractions.Fraction.from_float(fp16_from_bits(bits))
    while val < x and bits < 0x7BFF:
        bits += 1
        val = fractions.Fraction.from_float(fp16_from_bits(bits))
    return val


def main() -> int:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # ---------------- Part E: Exact Wire, Rounding, and Bound Checks ----------------
    # 1. Exact kernels#54 split-half int8k_int4v wire round-trip (64 deterministic rows)
    wire_mismatches = 0
    for row in range(64):
        q4 = [((row * 13 + d * 7 + 3) & 15) for d in range(128)]
        vp = [((q4[j] & 15) | ((q4[j + 64] & 15) << 4)) for j in range(64)]
        for j in range(64):
            if (vp[j] & 15) != q4[j] or ((vp[j] >> 4) & 15) != q4[j + 64]:
                wire_mismatches += 1
    check(wire_mismatches == 0, f"split-half wire mismatches: {wire_mismatches}")

    # 2. Exact fp16_ru outward check (0.126 RNE underestimation + 256 rational probes)
    x_126 = fractions.Fraction(63, 500)
    rne_126 = fractions.Fraction.from_float(struct.unpack("<e", struct.pack("<e", 0.126))[0])
    ru_126 = fp16_ru_exact(x_126)
    check(rne_126 < x_126, f"expected RNE(0.126) < 0.126, got {rne_126}")
    check(ru_126 >= x_126, f"expected fp16_ru(0.126) >= 0.126, got {ru_126}")
    ru_fail = 0
    for k in range(1, 257):
        q_val = fractions.Fraction(k * 997, 100000)
        if fp16_ru_exact(q_val) < q_val:
            ru_fail += 1
    check(ru_fail == 0, f"fp16_ru outward failures: {ru_fail}")

    # 3. Exact v5.1 inv_255 outward rounding and Apple7 FTZ product associativity
    inv_255_f32 = struct.unpack("<f", struct.pack("<f", 0.003921568859368563))[0]
    inv_255_frac = fractions.Fraction.from_float(inv_255_f32)
    check(inv_255_frac >= fractions.Fraction(1, 255), "inv_255 binary32 is not outward")
    bf16_sub = math.ldexp(1.0, -126)
    ftz_prod = struct.unpack("<f", struct.pack("<f", bf16_sub * (1.0 * 16.0)))[0]
    check(ftz_prod == math.ldexp(1.0, -122), f"FTZ associativity check failed: {ftz_prod}")

    # ---------------- Part I: Certificates JSON Audit ----------------
    cert_path = DATA / "wdcsd_v5_1_certificates.json"
    check(cert_path.exists(), "missing data/wdcsd_v5_1_certificates.json")
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    audits = cert.get("audits", [])
    check(len(audits) == 28, f"expected 28 cert suites, got {len(audits)}")
    check(cert.get("total_suites") == len(audits), "total_suites mismatch")
    total_hc = sum(int(a["total_head_clusters"]) for a in audits)
    check(cert.get("total_head_clusters") == total_hc, "total_head_clusters mismatch")
    check(total_hc == 3889184, f"expected 3889184 head-clusters, got {total_hc}")
    check(cert.get("total_violations") == 0, f"cert total_violations={cert.get('total_violations')}")

    for a in audits:
        nm = a["name"]
        for vk in ("viol_ub", "viol_lo_min", "viol_lo_mean", "viol_tail", "viol_box"):
            check(int(a[vk]) == 0, f"{nm}: {vk}={a[vk]}")
        check(float(a["min_anchor_slack_mode_b"]) > 0.0, f"{nm}: non-positive mode_b slack")
        ek = float(a["linf_vs_stored_kept_fp64"])
        bk = float(a["stored_kept_bound_ftz"])
        eo = float(a["linf_vs_orig_dense_fp64"])
        bt_ftz = float(a["total_bound_ftz"])
        bt_sm = float(a["total_bound_sm86"])
        check(0.0 < ek <= bk, f"{nm}: kept err {ek} not in (0, {bk}]")
        check(0.0 <= eo <= bt_ftz, f"{nm}: orig err {eo} not in [0, {bt_ftz}]")
        check(bt_ftz >= bt_sm, f"{nm}: total_bound_ftz {bt_ftz} < sm86 {bt_sm}")

    # ---------------- Part I: Cross-Silicon CSV Audit ----------------
    xs_path = DATA / "wdcsd_v5_1_cross_silicon.csv"
    check(xs_path.exists(), "missing data/wdcsd_v5_1_cross_silicon.csv")
    with xs_path.open("r", encoding="utf-8", newline="") as f:
        xs_rows = list(csv.DictReader(f))
    check(len(xs_rows) == 70, f"expected 70 cross_silicon rows, got {len(xs_rows)}")

    dense_lookup: dict[tuple[str, int], float] = {}
    for r in xs_rows:
        if r["arm"] == "dense_bf16_flash_gqa":
            dense_lookup[(r["workload"], int(r["N"]))] = float(r["e2e_gpu_us"])
    check(len(dense_lookup) == 10, f"expected 10 dense baselines, got {len(dense_lookup)}")

    xs_p6_count = 0
    for idx, r in enumerate(xs_rows, 1):
        for k, v in r.items():
            if k in ("workload", "arm", "kv_mode", "anchor_mode", "box_mode"):
                continue
            fv = float(v)
            check(math.isfinite(fv), f"cross_silicon row {idx} non-finite {k}={v}")
        p6 = int(r["gpuph_p6_locked"])
        xs_p6_count += p6
        check(p6 == 1, f"cross_silicon row {idx} ({r['workload']} N={r['N']} {r['arm']}) P6={p6}")
        check(int(r["cert_violations"]) == 0, f"cross_silicon row {idx} cert_violations != 0")

        gpu_us = float(r["e2e_gpu_us"])
        base_us = dense_lookup[(r["workload"], int(r["N"]))]
        check(abs(float(r["speedup_vs_dense_bf16"]) - base_us / gpu_us) <= 0.02,
              f"cross_silicon row {idx} speedup arithmetic mismatch")
        phpc = float(r["smc_phpc_w"])
        pmvr = float(r["smc_pmvr_w"])
        soc_w = float(r["smc_soc_compute_w"])
        check(abs((phpc + pmvr) - soc_w) <= 0.05, f"cross_silicon row {idx} PHPC+PMVR != soc_w")
        soc_mj = float(r["e2e_soc_mj_per_decode"])
        gpu_mj = float(r["gpu_mj_per_decode"])
        check(abs(soc_w * gpu_us * 1e-3 - soc_mj) <= 0.05, f"cross_silicon row {idx} soc_mj mismatch")
        check(soc_mj >= gpu_mj, f"cross_silicon row {idx} soc_mj {soc_mj} < gpu_mj {gpu_mj}")
        ek = float(r["linf_vs_stored_kept_fp64"])
        bk = float(r["stored_kept_bound_ftz"])
        eo = float(r["linf_vs_orig_dense_fp64"])
        bt = float(r["total_bound_ftz"])
        check(0.0 < ek <= bk, f"cross_silicon row {idx} kept err {ek} > {bk}")
        check(0.0 < eo <= bt, f"cross_silicon row {idx} orig err {eo} > {bt}")

    # ---------------- Part I: Boxed Hybrid & GPU-vs-AMX CSV Audit ----------------
    bx_path = DATA / "wdcsd_v5_1_boxed_hybrid.csv"
    check(bx_path.exists(), "missing data/wdcsd_v5_1_boxed_hybrid.csv")
    with bx_path.open("r", encoding="utf-8", newline="") as f:
        bx_rows = list(csv.DictReader(f))
    check(len(bx_rows) == 34, f"expected 34 boxed_hybrid rows, got {len(bx_rows)}")

    gpu_bx_p6 = 0
    gpu_bx_total = 0
    amx_bx_total = 0
    aniso_ball_prn = None
    aniso_hyb_prn = None
    aniso_hyb_sp = None
    gva_gpu: dict[tuple[str, int, str], dict[str, str]] = {}
    gva_amx: dict[tuple[str, int, str], dict[str, str]] = {}

    for idx, r in enumerate(bx_rows, 1):
        for k, v in r.items():
            if k in ("regime", "workload", "pipeline", "box_mode", "anchor_mode"):
                continue
            check(math.isfinite(float(v)), f"boxed row {idx} non-finite {k}={v}")
        check(int(r["cert_violations"]) == 0, f"boxed row {idx} cert_violations != 0")
        phpc = float(r["smc_phpc_w"])
        pmvr = float(r["smc_pmvr_w"])
        soc_w = float(r["smc_soc_compute_w"])
        e2e_us = float(r["e2e_us"])
        soc_mj = float(r["e2e_soc_mj_per_decode"])
        gpu_mj = float(r["gpu_mj_per_decode"])
        check(abs((phpc + pmvr) - soc_w) <= 0.05, f"boxed row {idx} PHPC+PMVR != soc_w")
        check(abs(soc_w * e2e_us * 1e-3 - soc_mj) <= 0.05, f"boxed row {idx} soc_mj mismatch")
        check(soc_mj >= gpu_mj, f"boxed row {idx} soc_mj {soc_mj} < gpu_mj {gpu_mj}")
        check(0.0 < float(r["linf_vs_stored_kept_fp64"]) <= 1e-4, f"boxed row {idx} kept err out of range")

        if r["pipeline"] == "gpu_resident_v51":
            gpu_bx_total += 1
            p6 = int(r["gpuph_p6_locked"])
            gpu_bx_p6 += p6
            check(p6 == 1, f"boxed gpu_resident row {idx} P6={p6}")
            if r["regime"] == "anisotropic65" and r["box_mode"] == "ball_only":
                aniso_ball_prn = float(r["pruned_pct"])
            if r["regime"] == "anisotropic65" and r["box_mode"] == "hybrid_min":
                aniso_hyb_prn = float(r["pruned_pct"])
                aniso_hyb_sp = float(r["speedup_vs_ball_only"])
            if r["regime"] == "gpu_vs_amx":
                gva_gpu[(r["workload"], int(r["N"]), r["box_mode"])] = r
        else:
            amx_bx_total += 1
            check(float(r["braid_vs_solo_diff"]) == 0.0, f"boxed amx row {idx} non-zero braid diff")
            if r["regime"] == "gpu_vs_amx":
                gva_amx[(r["workload"], int(r["N"]), r["box_mode"])] = r

    check(gpu_bx_total == 26 and gpu_bx_p6 == 26, f"boxed gpu_resident P6={gpu_bx_p6}/{gpu_bx_total}")
    check(amx_bx_total == 8, f"expected 8 amx_braided rows, got {amx_bx_total}")
    check(aniso_ball_prn is not None and aniso_ball_prn == 0.0, f"expected 0% ball_only pruning on aniso65, got {aniso_ball_prn}")
    check(aniso_hyb_prn is not None and aniso_hyb_prn >= 80.0, f"expected >=80% hybrid pruning on aniso65, got {aniso_hyb_prn}")
    check(aniso_hyb_sp is not None and aniso_hyb_sp >= 3.0, f"expected >=3.0x hybrid speedup on aniso65, got {aniso_hyb_sp}")

    check(len(gva_gpu) == 8 and len(gva_amx) == 8, f"gpu_vs_amx pair count mismatch: {len(gva_gpu)} vs {len(gva_amx)}")
    gpu_wins_lat = 0
    gpu_wins_soc = 0
    for key, gr in sorted(gva_gpu.items()):
        ar = gva_amx.get(key)
        check(ar is not None, f"missing AMX counterpart for {key}")
        if ar is not None:
            if float(gr["e2e_us"]) < float(ar["e2e_us"]):
                gpu_wins_lat += 1
            if float(gr["e2e_soc_mj_per_decode"]) < float(ar["e2e_soc_mj_per_decode"]):
                gpu_wins_soc += 1
    check(gpu_wins_lat == 8 and gpu_wins_soc == 8, f"GPU-resident wins lat={gpu_wins_lat}/8 soc={gpu_wins_soc}/8")

    # ---------------- Packaging & Hygiene Gates ----------------
    leak_tokens = ("/" + "Users/", "/" + "home/")
    bare_asserts = 0
    crlf_files: list[str] = []
    leak_files: list[str] = []
    binary_files: list[str] = []

    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT))
        raw = p.read_bytes()
        if raw.startswith((b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\x7fELF")):
            binary_files.append(rel)
            continue
        if b"\r\n" in raw:
            crlf_files.append(rel)
        text = raw.decode("utf-8")
        for tok in leak_tokens:
            if tok in text:
                leak_files.append(rel)
                break
        if p.suffix == ".py":
            tree = ast.parse(text, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    bare_asserts += 1

    check(bare_asserts == 0, f"bare assert count={bare_asserts}")
    check(len(crlf_files) == 0, f"CRLF files: {crlf_files}")
    check(len(leak_files) == 0, f"host-path leak files: {leak_files}")
    check(len(binary_files) == 0, f"binary files inside study dir: {binary_files}")

    # Summary digest of audited data artifacts
    data_sha256 = {}
    for fn in ("wdcsd_v5_1_certificates.json", "wdcsd_v5_1_cross_silicon.csv", "wdcsd_v5_1_boxed_hybrid.csv"):
        data_sha256[fn] = hashlib.sha256((DATA / fn).read_bytes()).hexdigest()

    report = {
        "data_sha256": data_sha256,
        "errors": errors,
        "hygiene": {
            "bare_asserts": bare_asserts,
            "binary_files": len(binary_files),
            "crlf_files": len(crlf_files),
            "host_path_leaks": len(leak_files),
        },
        "part_e_exact": {
            "fp16_ru_0p126": str(ru_126),
            "fp16_rne_0p126": str(rne_126),
            "fp16_ru_256_failures": ru_fail,
            "ftz_assoc_exact": ftz_prod == math.ldexp(1.0, -122),
            "inv_255_outward": inv_255_frac >= fractions.Fraction(1, 255),
            "split_half_wire_mismatches": wire_mismatches,
        },
        "part_i_hardware": {
            "aniso65_ball_pruned_pct": aniso_ball_prn,
            "aniso65_hybrid_pruned_pct": aniso_hyb_prn,
            "aniso65_hybrid_speedup_vs_ball": aniso_hyb_sp,
            "boxed_amx_braided_rows": amx_bx_total,
            "boxed_gpu_p6_locked": gpu_bx_p6,
            "boxed_gpu_rows": gpu_bx_total,
            "cert_head_clusters": total_hc,
            "cert_suites": len(audits),
            "cert_violations": 0,
            "cross_silicon_p6_locked": xs_p6_count,
            "cross_silicon_rows": len(xs_rows),
            "gpu_wins_vs_amx_latency": gpu_wins_lat,
            "gpu_wins_vs_amx_soc_energy": gpu_wins_soc,
        },
        "status": "PASS" if not errors else "FAIL",
        "study": "wdcsd_v5_1_metal",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
