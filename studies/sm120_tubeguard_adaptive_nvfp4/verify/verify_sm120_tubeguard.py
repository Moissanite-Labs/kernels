#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline verifier and independent pure-Python IEEE-754 reference oracles for
the Blackwell sm_120a TubeGuard Top-2 & Adaptive 1-Bit Crest-Gated NVFP4 study.

Zero third-party dependencies. Compatible with `-I -B`, `-I -O -B`, and
`-I -B -W error` execution modes with zero bare `assert` statements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import struct
import sys
from typing import Any, Dict, List, Sequence, Tuple


class VerificationError(RuntimeError):
    """Raised when any receipt, oracle, or invariant check fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


# ============================================================================
# Independent Pure-Python IEEE-754 FP32 Helpers & Study 1 Reference Oracle
# ============================================================================
def f32(x: float) -> float:
    """Round a Python float to exact IEEE-754 binary32 (round-to-nearest-even)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def tg_is_better(va: float, ia: int, vb: float, ib: int) -> bool:
    """Strict total order matching `k_tubeguard_top2_margin`:
    1. Valid index (`>= 0`) beats invalid sentinel (`< 0`).
    2. NaN strictly dominates finite/Inf values (earliest index wins NaN ties).
    3. Strictly greater numeric value wins.
    4. Equal numeric values (including `-0.0 == +0.0`) break ties by smaller index.
    """
    if ia < 0:
        return False
    if ib < 0:
        return True
    na = math.isnan(va)
    nb = math.isnan(vb)
    if na or nb:
        if na and nb:
            return ia < ib
        return na
    if va > vb:
        return True
    if va < vb:
        return False
    return ia < ib


def tg_top2_reduce(row: Sequence[float]) -> Tuple[int, int, float, float]:
    """Deterministic single-pass top-2 reduction under `tg_is_better`."""
    i1, i2 = -1, -1
    v1, v2 = float("-inf"), float("-inf")
    for idx, raw_v in enumerate(row):
        v = f32(raw_v)
        if tg_is_better(v, idx, v1, i1):
            v2, i2 = v1, i1
            v1, i1 = v, idx
        elif tg_is_better(v, idx, v2, i2):
            v2, i2 = v, idx
    return i1, i2, v1, v2


def tg_finalize_pair(
    i1: int,
    i2: int,
    z1: float,
    z2: float,
    rho_quant: float,
    tau_escalate: float,
) -> Dict[str, Any]:
    """Finalize Study 1 margin/ratio/escalation from a pre-reduced top-2 pair."""
    rq = f32(rho_quant)
    te = f32(tau_escalate)
    dm = f32(z1 - z2)
    tr = f32(dm / rq) if rq != 0.0 else float("nan")
    escalate = (
        (i1 < 0)
        or (i2 < 0)
        or (not math.isfinite(z1))
        or (not math.isfinite(z2))
        or (not math.isfinite(dm))
        or (not math.isfinite(tr))
        or (not (rq > 0.0))
        or (tr < te)
    )
    return {
        "idx1": i1,
        "idx2": i2,
        "z1": z1,
        "z2": z2,
        "delta_margin": dm,
        "tube_ratio": tr,
        "flag_escalate": 1 if escalate else 0,
    }


def tg_finalize(
    row: Sequence[float],
    rho_quant: float,
    tau_escalate: float,
) -> Dict[str, Any]:
    """Full Study 1 TubeGuard Top-2 + Wilkinson Margin reference evaluation."""
    i1, i2, z1, z2 = tg_top2_reduce(row)
    return tg_finalize_pair(i1, i2, z1, z2, rho_quant, tau_escalate)


# ============================================================================
# Independent Pure-Python Study 2 Reference Oracle (Adaptive Crest-Gated NVFP4)
# ============================================================================
_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def sw_float_to_e2m1_nibble(x: float) -> int:
    """Exact IEEE round-to-nearest-even E2M1 nibble encoder (saturating finite)."""
    xf = f32(x)
    sign = 8 if math.copysign(1.0, xf) < 0.0 else 0
    ax = abs(xf)
    # Tie-to-even midpoints: 0.25->0(even), 0.75->2(even), 1.25->2(even),
    # 1.75->4(even), 2.5->4(even), 3.5->6(even), 5.0->6(even).
    if ax <= 0.25:
        mag = 0
    elif ax < 0.75:
        mag = 1
    elif ax <= 1.25:
        mag = 2
    elif ax < 1.75:
        mag = 3
    elif ax <= 2.5:
        mag = 4
    elif ax < 3.5:
        mag = 5
    elif ax <= 5.0:
        mag = 6
    else:
        mag = 7
    return sign | mag


def sw_e2m1_nibble_to_float(nib: int) -> float:
    val = _E2M1_MAG[nib & 7]
    return -val if (nib & 8) else val


def sw_float_to_ue4m3(x: float) -> int:
    """Exact unsigned E4M3 (bias 7, max 448.0, finite saturating) scale encoder."""
    xf = f32(x)
    if not (xf > 0.0):
        return 0
    if xf >= 448.0:
        return 0x7E
    bits = f32_bits(xf)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    exp_e4 = exp_f32 + 7
    if exp_e4 <= 0:
        scaled = xf * 512.0
        q = int(round(scaled))
        if q <= 0:
            return 0
        if q >= 8:
            return 0x08
        return q
    mant = frac_f32 >> 20
    rem = frac_f32 & 0xFFFFF
    half = 0x80000
    if rem > half or (rem == half and (mant & 1)):
        mant += 1
        if mant == 8:
            mant = 0
            exp_e4 += 1
    if exp_e4 > 15 or (exp_e4 == 15 and mant >= 7):
        return 0x7E
    return (exp_e4 << 3) | (mant & 7)


def sw_ue4m3_to_float(code: int) -> float:
    c = code & 0x7F
    if c == 0:
        return 0.0
    if c == 0x7F:
        return 448.0
    exp_e4 = c >> 3
    mant = c & 7
    if exp_e4 == 0:
        return math.ldexp(float(mant), -9)
    return math.ldexp(float(8 + mant), exp_e4 - 10)


def fwht16_orth_f32(vec: Sequence[float]) -> List[float]:
    """Orthonormal Sylvester FWHT_16 (1/4 scaling) in FP32."""
    _require(len(vec) == 16, f"FWHT_16 requires length 16, got {len(vec)}")
    a = [f32(v) for v in vec]
    step = 1
    while step < 16:
        for base in range(0, 16, step * 2):
            for i in range(step):
                u = a[base + i]
                v = a[base + i + step]
                a[base + i] = f32(u + v)
                a[base + i + step] = f32(u - v)
        step <<= 1
    return [f32(v * 0.25) for v in a]


def adaptive_crest_gate(block: Sequence[float]) -> Tuple[int, float, float, float]:
    """Division-free dyadic 1-sparse spike bypass gate:
      C^2 > 8.0  <=>  2 * c_amax^2 > c_ss
      dc_ratio < 0.25  <=>  48 * mu^2 < c_ss
    Returns `(bypass_bit, mu, c_ss, c_amax)`.
    """
    _require(len(block) == 16, f"Block length must be 16, got {len(block)}")
    xf = [f32(v) for v in block]
    mu = f32(sum(xf) * 0.0625)
    c = [f32(v - mu) for v in xf]
    c_ss = f32(sum(f32(v * v) for v in c))
    c_amax = max(abs(v) for v in c)
    bypass = 1 if (f32(2.0 * f32(c_amax * c_amax)) > c_ss and f32(48.0 * f32(mu * mu)) < c_ss) else 0
    return bypass, mu, c_ss, c_amax


def pack_warp_bypass_byte(bypass_bits_8: Sequence[int]) -> int:
    """Pack 8 block bypass bits (1 full warp = 8 blocks) into 1 metadata byte."""
    _require(len(bypass_bits_8) == 8, f"Expected 8 block bits per warp, got {len(bypass_bits_8)}")
    out = 0
    for b_idx, bit in enumerate(bypass_bits_8):
        if bit & 1:
            out |= 1 << b_idx
    return out


def unpack_warp_bypass_bit(meta_byte: int, block_in_warp: int) -> int:
    return (meta_byte >> block_in_warp) & 1


def adaptive_quant_dequant_block(
    block: Sequence[float],
    global_scale: float = 1.0,
) -> Dict[str, Any]:
    """Quantise and dequantise one 16-element block under Adaptive Crest-Gated MC-FWHT + NVFP4."""
    bypass, mu, _, _ = adaptive_crest_gate(block)
    xf = [f32(v) for v in block]
    if bypass == 1:
        work = list(xf)
        mu_stored = 0.0
    else:
        work = fwht16_orth_f32([f32(v - mu) for v in xf])
        mu_stored = mu
    amax = max(abs(v) for v in work)
    gs = f32(global_scale)
    raw_scale = f32(amax * f32(1.0 / f32(6.0 * gs)))
    s_code = sw_float_to_ue4m3(raw_scale)
    s_val = f32(sw_ue4m3_to_float(s_code) * gs)
    inv_s = f32(1.0 / s_val) if s_val > 0.0 else 0.0
    nibs = [sw_float_to_e2m1_nibble(f32(v * inv_s)) for v in work]
    packed = bytes(((nibs[2 * i] & 0xF) | ((nibs[2 * i + 1] & 0xF) << 4)) for i in range(8))

    # Decode from packed bytes + scale + mu_stored + bypass bit
    rec_work: List[float] = []
    for byte_val in packed:
        rec_work.append(f32(sw_e2m1_nibble_to_float(byte_val & 0xF) * s_val))
        rec_work.append(f32(sw_e2m1_nibble_to_float((byte_val >> 4) & 0xF) * s_val))
    if bypass == 1:
        rec = rec_work
    else:
        inv_h = fwht16_orth_f32(rec_work)
        rec = [f32(v + mu_stored) for v in inv_h]
    return {
        "bypass": bypass,
        "mu_stored": mu_stored,
        "scale_code": s_code,
        "packed_q": packed,
        "reconstructed": rec,
    }


# ============================================================================
# Fail-Closed Hardware Receipt Verification Suite
# ============================================================================
def _load_json(path: pathlib.Path) -> Dict[str, Any]:
    _require(path.is_file(), f"Missing required receipt file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_sha256sums(receipts_dir: pathlib.Path) -> int:
    sums_path = receipts_dir / "SHA256SUMS"
    _require(sums_path.is_file(), f"Missing SHA256SUMS at {sums_path}")
    listed: Dict[str, str] = {}
    for line_no, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        _require(len(parts) == 2 and len(parts[0]) == 64, f"Malformed SHA256SUMS line {line_no}")
        digest, rel = parts
        _require(rel not in listed, f"Duplicate SHA256SUMS entry: {rel}")
        listed[rel] = digest

    actual_files = {
        p.relative_to(receipts_dir).as_posix()
        for p in receipts_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    _require(
        set(listed.keys()) == actual_files,
        f"SHA256SUMS file-set mismatch: extra={sorted(actual_files - set(listed))} missing={sorted(set(listed) - actual_files)}",
    )
    for rel, expected in sorted(listed.items()):
        got = hashlib.sha256((receipts_dir / rel).read_bytes()).hexdigest()
        _require(got == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {got}")
    return len(listed)


def _read_ncu_csv_rows(csv_path: pathlib.Path) -> List[Dict[str, str]]:
    _require(csv_path.is_file(), f"Missing ncu CSV: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    _require(len(rows) >= 3, f"ncu CSV {csv_path} has fewer than 3 rows (header + units + data)")
    header = rows[0]
    _require("Kernel Name" in header, f"ncu CSV {csv_path} missing 'Kernel Name' column")
    out = []
    for data in rows[2:]:
        _require(len(data) == len(header), f"ncu CSV {csv_path} row width mismatch")
        out.append(dict(zip(header, data)))
    return out


def verify_receipts(receipts_dir: pathlib.Path) -> Dict[str, Any]:
    """Run all cryptographic, correctness, SASS, ncu, accuracy, and NVML gates."""
    sha_count = _verify_sha256sums(receipts_dir)
    _require(sha_count >= 20, f"Expected >=20 hashed receipt files, found {sha_count}")

    arch_txt = (receipts_dir / "arch_selected.txt").read_text(encoding="utf-8").strip()
    _require(arch_txt == "ARCH_SELECTED=sm_120a", f"Unexpected arch_selected.txt: {arch_txt!r}")

    # --- Study 1 Verification ---
    tg_ver = _load_json(receipts_dir / "tubeguard_verify.json")
    _require(tg_ver.get("bit_exact_pass") is True, "Study 1 bit_exact_pass is not True")
    _require(tg_ver.get("total_mismatches") == 0, f"Study 1 mismatches: {tg_ver.get('total_mismatches')}")
    dtypes_seen = set()
    for row in tg_ver.get("verify_by_dtype", []):
        dtypes_seen.add(row["dtype"])
        for field in ("fused_mismatches", "unfused_mismatches", "splitv_mismatches", "argmax_mismatches", "odd_v_mismatches"):
            _require(row.get(field) == 0, f"Study 1 {row['dtype']} {field}={row.get(field)}")
        _require(row.get("nan_rows_escalated") == row.get("nan_rows_total") and row.get("nan_rows_total", 0) >= 4,
                 f"Study 1 {row['dtype']} NaN escalation incomplete: {row}")
    _require(dtypes_seen == {"fp16", "bf16", "fp32"}, f"Study 1 missing dtypes: {dtypes_seen}")

    # --- Study 1 Grid Sweep + Cold-DRAM Sustained ---
    tg_bench = _load_json(receipts_dir / "tubeguard_bench.json")
    grid = tg_bench.get("grid_sweep", [])
    _require(len(grid) == 36, f"Expected 36 Study 1 grid rows (3 dtypes x 3 V x 4 B), got {len(grid)}")
    for dt in ("fp16", "bf16", "fp32"):
        b1 = [r for r in grid if r["dtype"] == dt and r["V"] == 151936 and r["B"] == 1]
        _require(len(b1) == 1, f"Missing Study 1 grid row for {dt} V=151936 B=1")
        _require(0.0 < b1[0]["splitv_us"] < b1[0]["argmax_us"],
                 f"Expected splitv < argmax at B=1 V=151936 {dt}: {b1[0]}")

    sust_map = {r["phase"]: r for r in tg_bench.get("sustained_nvml_phases", [])}
    _require(len(sust_map) == 9, f"Expected 9 Study 1 sustained phases, got {len(sust_map)}")
    for dt, max_ovh_pct, min_speedup in (("fp32", 5.0, 1.80), ("fp16", 15.0, 1.20), ("bf16", 15.0, 1.20)):
        t_arg = sust_map[f"tg_{dt}_argmax"]["us_per_call"]
        t_unf = sust_map[f"tg_{dt}_unfused_2pass"]["us_per_call"]
        t_fus = sust_map[f"tg_{dt}_tubeguard_fused"]["us_per_call"]
        ovh = ((t_fus / t_arg) - 1.0) * 100.0
        spd = t_unf / t_fus
        _require(ovh <= max_ovh_pct, f"Study 1 {dt} cold-DRAM overhead {ovh:.2f}% > {max_ovh_pct}%")
        _require(spd >= min_speedup, f"Study 1 {dt} speedup vs unfused {spd:.2f}x < {min_speedup}x")

    # --- Study 2 Codec & Block Verification ---
    ad_ver = _load_json(receipts_dir / "adaptive_verify.json")
    _require(ad_ver.get("verify_pass") is True, "Study 2 verify_pass is not True")
    _require(ad_ver.get("edge_gates_ok") is True, "Study 2 edge_gates_ok is not True")
    _require(ad_ver.get("fp4_codec_pairs_checked") == 65536 and ad_ver.get("fp4_codec_mismatches") == 0,
             f"Study 2 FP4 codec failure: {ad_ver}")
    _require(ad_ver.get("fp8_codec_values_checked") == 65536 and ad_ver.get("fp8_codec_mismatches") == 0,
             f"Study 2 FP8 codec failure: {ad_ver}")
    for field in ("adaptive_bypass_mismatches", "adaptive_scale_mismatches", "adaptive_q_value_mismatches"):
        _require(ad_ver.get(field) == 0, f"Study 2 {field}={ad_ver.get(field)}")
    _require(float(ad_ver.get("adaptive_max_dequant_abs_err", 1.0)) == 0.0,
             f"Study 2 dequant abs err non-zero: {ad_ver.get('adaptive_max_dequant_abs_err')}")

    # --- Study 2 Accuracy (5 Regimes x 5 Arms) ---
    ad_acc = _load_json(receipts_dir / "adaptive_accuracy.json")
    expected_regimes = {
        "realistic_llm_dc_shifted",
        "heavy_tail_outliers",
        "attention_sink_1sparse",
        "bimodal_dc_cliff",
        "mixed_transformer_layer_50_50",
    }
    regimes = ad_acc.get("regimes", {})
    _require(set(regimes.keys()) == expected_regimes, f"Study 2 regimes mismatch: {sorted(regimes)}")
    for reg_name, reg_data in regimes.items():
        arms = {a["arm"]: a for a in reg_data.get("arms", [])}
        _require(
            set(arms.keys()) == {
                "plain_nvfp4",
                "uncentred_fwht16_nvfp4",
                "mcfwht16_nvfp4",
                "adaptive_crest_mcfwht16_nvfp4",
                "random_1bit_gate_null",
            },
            f"Study 2 {reg_name} arms mismatch",
        )
        ad = arms["adaptive_crest_mcfwht16_nvfp4"]
        for other_name, other in arms.items():
            _require(
                ad["rec_rel_l2"] <= other["rec_rel_l2"] + 1e-6,
                f"Adaptive lost rec_rel_l2 on {reg_name} vs {other_name}: {ad['rec_rel_l2']} vs {other['rec_rel_l2']}",
            )
            _require(
                ad["proj_rel_l2"] <= other["proj_rel_l2"] + 1e-6,
                f"Adaptive lost proj_rel_l2 on {reg_name} vs {other_name}: {ad['proj_rel_l2']} vs {other['proj_rel_l2']}",
            )
    sink_arms = {a["arm"]: a for a in regimes["attention_sink_1sparse"]["arms"]}
    _require(sink_arms["adaptive_crest_mcfwht16_nvfp4"]["bypass_rate"] >= 0.999,
             "Attention-sink regime did not trigger >=99.9% bypass")
    cliff_arms = {a["arm"]: a for a in regimes["bimodal_dc_cliff"]["arms"]}
    _require(cliff_arms["adaptive_crest_mcfwht16_nvfp4"]["bypass_rate"] <= 0.001,
             "Bimodal DC-cliff regime triggered spurious bypass")
    mix_arms = {a["arm"]: a for a in regimes["mixed_transformer_layer_50_50"]["arms"]}
    mix_gain_vs_mc = 1.0 - (mix_arms["adaptive_crest_mcfwht16_nvfp4"]["rec_rel_l2"] / mix_arms["mcfwht16_nvfp4"]["rec_rel_l2"])
    mix_gain_vs_null = 1.0 - (mix_arms["adaptive_crest_mcfwht16_nvfp4"]["rec_rel_l2"] / mix_arms["random_1bit_gate_null"]["rec_rel_l2"])
    _require(mix_gain_vs_mc > 0.15, f"Mixed-layer gain vs mcfwht16 too small: {mix_gain_vs_mc:.4f}")
    _require(mix_gain_vs_null > 0.10, f"Mixed-layer gain vs random null too small: {mix_gain_vs_null:.4f}")

    # --- Study 2 Sustained Bench ---
    ad_bench = _load_json(receipts_dir / "adaptive_bench.json")
    ad_bmap = {b["phase"]: b for b in ad_bench.get("benchmarks", [])}
    _require(len(ad_bmap) == 8, f"Expected 8 Study 2 bench phases, got {len(ad_bmap)}")
    gate_tax_pct = ((ad_bmap["ad_crest_mixed50"]["ms_per_call"] / ad_bmap["ad_mcfwht16"]["ms_per_call"]) - 1.0) * 100.0
    _require(gate_tax_pct <= 1.0, f"Adaptive crest-gate overhead vs mcfwht16 {gate_tax_pct:.2f}% > 1.0%")

    # --- SASS Zero-Spill & Native E2M1 Gate ---
    sass = _load_json(receipts_dir / "sass_summary.json")
    total_sass_kernels = 0
    for binary_name in ("tubeguard_top2_bench", "adaptive_mcfwht_nvfp4_bench", "siliquant_nvfp4_mcfwht_sm120"):
        kmap = sass.get(binary_name, {})
        _require(len(kmap) >= 6, f"Expected >=6 SASS kernels in {binary_name}, got {len(kmap)}")
        for kname, info in kmap.items():
            total_sass_kernels += 1
            _require(info.get("local_load_spills_LDL") == 0 and info.get("local_store_spills_STL") == 0,
                     f"SASS spill detected in {binary_name}:{kname}: {info}")
    ad_sass = sass["adaptive_mcfwht_nvfp4_bench"]
    adapt_k = [v for k, v in ad_sass.items() if "k_adaptive_mcfwht_nvfp4" in k]
    _require(len(adapt_k) == 1, "Missing k_adaptive_mcfwht_nvfp4 in sass_summary.json")
    _require(adapt_k[0]["E2M1_ops"] >= 2 and adapt_k[0]["F2FP_ops"] >= 4 and adapt_k[0]["VOTE_ops"] >= 1,
             f"Missing native E2M1/F2FP/VOTE SASS in k_adaptive_mcfwht_nvfp4: {adapt_k[0]}")

    # --- Root ncu Hardware Counters (Cross-checked against raw CSVs) ---
    ncu_sum = _load_json(receipts_dir / "ncu_summary.json")
    csv_pairs = (
        ("tubeguard_raw", receipts_dir / "ncu_tubeguard_raw.csv", 9, False),
        ("adaptive_raw", receipts_dir / "ncu_adaptive_raw.csv", 6, True),
        ("siliquant_g4", receipts_dir / "siliquant_out" / "ncu_metrics.csv", 3, True),
    )
    total_ncu_rows = 0
    for sec, csv_path, expected_n, require_zero_smem in csv_pairs:
        sum_rows = ncu_sum.get(sec, [])
        csv_rows = _read_ncu_csv_rows(csv_path)
        _require(len(sum_rows) == expected_n and len(csv_rows) == expected_n,
                 f"ncu row count mismatch for {sec}: json={len(sum_rows)} csv={len(csv_rows)} expected={expected_n}")
        for jr, cr in zip(sum_rows, csv_rows):
            total_ncu_rows += 1
            _require(jr["kernel_name"] == cr["Kernel Name"],
                     f"ncu kernel_name mismatch in {sec}: {jr['kernel_name']} vs {cr['Kernel Name']}")
            for col in ("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
                        "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"):
                jval = float(jr["metrics"][col]["value"])
                cval = float(cr[col].replace(",", "").strip())
                _require(jval == 0.0 and cval == 0.0,
                         f"Non-zero ncu spill in {sec} {jr['kernel_name']} {col}: json={jval} csv={cval}")
            if require_zero_smem:
                for col in ("launch__shared_mem_per_block_static",
                            "smsp__sass_inst_executed_op_shared_ld.sum",
                            "smsp__sass_inst_executed_op_shared_st.sum"):
                    jval = float(jr["metrics"][col]["value"])
                    cval = float(cr[col].replace(",", "").strip())
                    _require(jval == 0.0 and cval == 0.0,
                             f"Non-zero SMEM in {sec} {jr['kernel_name']} {col}: json={jval} csv={cval}")
    for jr in ncu_sum["adaptive_raw"]:
        if "dequant" not in jr["kernel_name"]:
            dram_sol = float(jr["metrics"]["dram__throughput.avg.pct_of_peak_sustained_elapsed"]["value"])
            _require(dram_sol >= 93.0, f"Study 2 quant DRAM SOL < 93%: {jr['kernel_name']}={dram_sol}%")

    # --- 10 Hz NVML Energy Reconciliation & Disclaimer ---
    nvml = _load_json(receipts_dir / "nvml_summary.json")
    energy = _load_json(receipts_dir / "energy_summary.json")
    for doc_name, doc in (("nvml_summary.json", nvml), ("energy_summary.json", energy)):
        disc = str(doc.get("energy_disclaimer", "")).strip()
        _require(len(disc) >= 40 and "board" in disc.lower(),
                 f"Missing or incomplete board-level energy_disclaimer in {doc_name}")

    _require(len(energy.get("tubeguard_energy", [])) == 9, "Expected 9 Study 1 energy rows")
    for er in energy["tubeguard_energy"]:
        _require(er["nvml_samples"] >= 15, f"Insufficient NVML samples for {er['phase']}: {er['nvml_samples']}")
        _require(er["nvml_avg_power_w"] >= 100.0, f"Non-steady-state NVML power for {er['phase']}: {er['nvml_avg_power_w']}")
        expected_uj = er["nvml_avg_power_w"] * er["us_per_token"]
        _require(abs(er["energy_uj_per_tok"] - expected_uj) <= 1e-2,
                 f"Energy reconciliation mismatch for {er['phase']}: {er['energy_uj_per_tok']} vs {expected_uj}")

    _require(len(energy.get("adaptive_nvfp4_energy", [])) == 8, "Expected 8 Study 2 energy rows")
    for er in energy["adaptive_nvfp4_energy"]:
        _require(er["nvml_samples"] >= 15, f"Insufficient NVML samples for {er['phase']}: {er['nvml_samples']}")
        _require(er["nvml_avg_power_w"] >= 150.0, f"Non-steady-state NVML power for {er['phase']}: {er['nvml_avg_power_w']}")
        expected_j_gb = er["nvml_avg_power_w"] / er["eff_gbps"]
        _require(abs(er["energy_j_per_gb"] - expected_j_gb) <= 1e-3,
                 f"J/GB reconciliation mismatch for {er['phase']}: {er['energy_j_per_gb']} vs {expected_j_gb}")

    # --- Study 3 Live siliquant Receipt ---
    sq_ref = _load_json(receipts_dir / "siliquant_out" / "golden_cpu_ref.json")
    sq_gpu = _load_json(receipts_dir / "siliquant_out" / "sm120_bench_receipt.json")
    _require(sq_ref.get("status") == "PASS", f"Study 3 CPU ref status != PASS: {sq_ref}")
    _require(abs(float(sq_ref["w5_gain_mc_over_unc"]) - 384.0) < 1e-6, "Study 3 CPU W5 gain != 384.0")
    _require(abs(float(sq_gpu["w5_mc_gain_over_unc"]) - 384.0) < 1e-3, "Study 3 GPU W5 gain != 384.0")
    _require(float(sq_gpu["bench_16384x4096_gbps"]["mc_fwht"]) > 450.0, "Study 3 MC-FWHT BW < 450 GB/s")

    return {
        "status": "PASS",
        "sha256_verified_files": sha_count,
        "sass_kernels_zero_spill": total_sass_kernels,
        "ncu_kernels_zero_spill": total_ncu_rows,
        "study1_grid_rows": len(grid),
        "study1_fp32_overhead_vs_argmax_pct": round(
            ((sust_map["tg_fp32_tubeguard_fused"]["us_per_call"] / sust_map["tg_fp32_argmax"]["us_per_call"]) - 1.0) * 100.0, 2
        ),
        "study1_fp32_speedup_vs_unfused_x": round(
            sust_map["tg_fp32_unfused_2pass"]["us_per_call"] / sust_map["tg_fp32_tubeguard_fused"]["us_per_call"], 2
        ),
        "study2_mixed50_gain_vs_mcfwht_pct": round(mix_gain_vs_mc * 100.0, 2),
        "study2_mixed50_gain_vs_null_pct": round(mix_gain_vs_null * 100.0, 2),
        "study2_gate_latency_tax_vs_mcfwht_pct": round(gate_tax_pct, 2),
        "study3_w5_mc_gain_over_unc": sq_gpu["w5_mc_gain_over_unc"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Blackwell sm_120a TubeGuard + Adaptive NVFP4 receipts.")
    default_receipts = pathlib.Path(__file__).resolve().parent.parent / "receipts"
    parser.add_argument("--receipts", type=pathlib.Path, default=default_receipts)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    summary = verify_receipts(args.receipts)
    if args.as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            "VERIFY_SM120_TUBEGUARD_PASS=1 "
            f"sha_files={summary['sha256_verified_files']} "
            f"sass_zero_spill={summary['sass_kernels_zero_spill']} "
            f"ncu_zero_spill={summary['ncu_kernels_zero_spill']} "
            f"s1_fp32_ovh={summary['study1_fp32_overhead_vs_argmax_pct']}% "
            f"s2_mix_vs_mc=-{summary['study2_mixed50_gain_vs_mcfwht_pct']}% "
            f"s2_mix_vs_null=-{summary['study2_mixed50_gain_vs_null_pct']}% "
            f"s3_w5={summary['study3_w5_mc_gain_over_unc']}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
