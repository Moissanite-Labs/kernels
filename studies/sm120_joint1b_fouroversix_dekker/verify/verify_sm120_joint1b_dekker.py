#!/usr/bin/env python3
"""Independent zero-shared-code offline verifier for Blackwell sm_120a Joint1b x 4/6 & Dekker det2x2 receipts."""

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import sys


REQUIRED_RECEIPT_FILES = (
    "arch_selected.txt",
    "dekker_bench.json",
    "dekker_verify.json",
    "energy_summary.json",
    "hardware_toolchain.txt",
    "joint1b_accuracy.json",
    "joint1b_bench.json",
    "joint1b_verify.json",
    "ncu_dekker_raw.csv",
    "ncu_joint1b_raw.csv",
    "ncu_status.txt",
    "ncu_summary.json",
    "nvml_power_10hz.csv",
    "nvml_summary.json",
    "ptxas_dekker_equivariant_det2x2_bench.txt",
    "ptxas_joint1b_fouroversix_nvfp4_bench.txt",
    "sass_summary.json",
    "sass_witnesses.txt",
)

STANDARD_REGIMES = (
    "gaussian_zero_mean",
    "laplace_heavy_tail",
    "student_t3_outliers",
    "realistic_llm_dc_shifted",
    "bimodal_dc_cliff",
    "attention_sink_1sparse",
    "mixed_transformer_layer_50_50",
    "moe_router_narrow_margin",
)

ALL_REGIMES = STANDARD_REGIMES + ("walsh_equal_multiset_trap",)


class VerificationError(ValueError):
    """Raised when any receipt integrity, parity, or hardware invariant fails."""


def fail(msg):
    raise VerificationError(msg)


def check(cond, msg):
    if not cond:
        fail(msg)


# ============================================================================
# Independent IEEE-754 Float32 / E2M1 / UE4M3 / Binary16 Oracle
# ============================================================================
def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_from_hex(h):
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def f64_from_hex(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def f32_to_u32(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def py_float_to_e2m1_nibble(x):
    x = f32(x)
    bits = f32_to_u32(x)
    sign = 8 if (bits >> 31) else 0
    ax = abs(x)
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


E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def py_e2m1_nibble_to_float(nib):
    v = E2M1_LUT[nib & 7]
    return f32(-v if (nib & 8) else v)


def py_float_to_ue4m3(x):
    x = f32(x)
    if not (x > 0.0):
        return 0
    if x >= 448.0:
        return 0x7E
    bits = f32_to_u32(x)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    exp_e4 = exp_f32 + 7
    if exp_e4 <= 0:
        scaled = float(x) * 512.0
        fl = math.floor(scaled)
        frac = scaled - fl
        q = int(fl)
        if frac > 0.5 or (frac == 0.5 and (q & 1)):
            q += 1
        if q <= 0:
            return 0
        if q >= 8:
            return 0x08
        return q
    mant = frac_f32 >> 20
    rem = frac_f32 & 0xFFFFF
    if rem > 0x80000 or (rem == 0x80000 and (mant & 1)):
        mant += 1
        if mant == 8:
            mant = 0
            exp_e4 += 1
    if exp_e4 > 15 or (exp_e4 == 15 and mant >= 7):
        return 0x7E
    return (exp_e4 << 3) | (mant & 7)


def py_ue4m3_to_float(code):
    c = code & 0x7F
    if c == 0:
        return f32(0.0)
    if c == 0x7F:
        return f32(448.0)
    exp_e4 = c >> 3
    mant = c & 7
    if exp_e4 == 0:
        return f32(math.ldexp(float(mant), -9))
    return f32(math.ldexp(float(8 + mant), exp_e4 - 10))


def py_float_to_fp16(x):
    x = f32(x)
    if x > 65504.0:
        x = f32(65504.0)
    elif x < -65504.0:
        x = f32(-65504.0)
    bits = f32_to_u32(x)
    sign = (bits >> 16) & 0x8000
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    if exp_f32 == 128:
        return sign | 0x7BFF
    exp_h = exp_f32 + 15
    if exp_h >= 31:
        return sign | 0x7BFF
    if exp_h <= 0:
        if exp_h < -10:
            return sign
        sig = 0x800000 | frac_f32
        shift = 14 - exp_h
        mant = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (mant & 1)):
            mant += 1
        return sign | mant
    mant = frac_f32 >> 13
    rem = frac_f32 & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (mant & 1)):
        mant += 1
        if mant == 1024:
            mant = 0
            exp_h += 1
            if exp_h >= 31:
                return sign | 0x7BFF
    return sign | (exp_h << 10) | mant


def py_fp16_to_float(h):
    sign = (h & 0x8000) != 0
    exp_h = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp_h == 0:
        val = math.ldexp(float(mant), -24)
    elif exp_h == 31:
        val = 65504.0
    else:
        val = math.ldexp(float(1024 + mant), exp_h - 25)
    return f32(-val if sign else val)


def py_tree_sum16(v):
    l0 = f32(f32(v[0] + v[1]) + f32(v[2] + v[3]))
    l1 = f32(f32(v[4] + v[5]) + f32(v[6] + v[7]))
    l2 = f32(f32(v[8] + v[9]) + f32(v[10] + v[11]))
    l3 = f32(f32(v[12] + v[13]) + f32(v[14] + v[15]))
    return f32(f32(l0 + l1) + f32(l2 + l3))


def py_fwht16(src):
    v = [f32(x) for x in src]
    step = 1
    while step < 16:
        for i in range(0, 16, step * 2):
            for j in range(step):
                a = v[i + j]
                b = v[i + j + step]
                v[i + j] = f32(a + b)
                v[i + j + step] = f32(a - b)
        step *= 2
    return [f32(x * 0.25) for x in v]


def py_quant46_block(src, gs_46):
    gs_46 = f32(gs_46)
    amax = f32(max(abs(x) for x in src))
    inv_g6 = f32(1.0 / f32(6.0 * gs_46)) if gs_46 > 0.0 else f32(0.0)
    raw_s6 = f32(amax * inv_g6)
    raw_s4 = f32(raw_s6 * 1.5)
    sc6_u8 = py_float_to_ue4m3(raw_s6)
    sc4_u8 = py_float_to_ue4m3(raw_s4)
    sc6 = f32(py_ue4m3_to_float(sc6_u8) * gs_46)
    sc4 = f32(py_ue4m3_to_float(sc4_u8) * gs_46)
    inv_sc6 = f32(1.0 / sc6) if sc6 > 0.0 else f32(0.0)
    inv_sc4 = f32(1.0 / sc4) if sc4 > 0.0 else f32(0.0)

    q6, q4, dq6, dq4, e6, e4 = [], [], [], [], [], []
    for i in range(8):
        lo6 = py_float_to_e2m1_nibble(f32(src[2 * i] * inv_sc6))
        hi6 = py_float_to_e2m1_nibble(f32(src[2 * i + 1] * inv_sc6))
        q6.append(lo6 | (hi6 << 4))
        v6a = f32(py_e2m1_nibble_to_float(lo6) * sc6)
        v6b = f32(py_e2m1_nibble_to_float(hi6) * sc6)
        dq6.extend((v6a, v6b))
        d6a = f32(v6a - src[2 * i])
        d6b = f32(v6b - src[2 * i + 1])
        e6.extend((f32(d6a * d6a), f32(d6b * d6b)))

        lo4 = py_float_to_e2m1_nibble(f32(src[2 * i] * inv_sc4))
        hi4 = py_float_to_e2m1_nibble(f32(src[2 * i + 1] * inv_sc4))
        q4.append(lo4 | (hi4 << 4))
        v4a = f32(py_e2m1_nibble_to_float(lo4) * sc4)
        v4b = f32(py_e2m1_nibble_to_float(hi4) * sc4)
        dq4.extend((v4a, v4b))
        d4a = f32(v4a - src[2 * i])
        d4b = f32(v4b - src[2 * i + 1])
        e4.extend((f32(d4a * d4a), f32(d4b * d4b)))

    sse6 = py_tree_sum16(e6)
    sse4 = py_tree_sum16(e4)
    sel4 = sse4 < sse6
    return {
        "q8": q4 if sel4 else q6,
        "sc_u8": sc4_u8 if sel4 else sc6_u8,
        "sel4": sel4,
        "sse": sse4 if sel4 else sse6,
        "dq": dq4 if sel4 else dq6,
    }


def py_joint1b_46_block(x, gs_raw_46, gs_mc_46):
    r_raw = py_quant46_block(x, gs_raw_46)
    mu_raw = f32(py_tree_sum16(x) * 0.0625)
    mu_h = py_float_to_fp16(mu_raw)
    mu_f = py_fp16_to_float(mu_h)
    h = py_fwht16([f32(v - mu_f) for v in x])
    dc_err = f32(h[0] * h[0])
    h[0] = f32(0.0)
    r_mc = py_quant46_block(h, gs_mc_46)
    L0 = r_raw["sse"]
    L1 = f32(r_mc["sse"] + dc_err)
    bypass = L0 <= L1
    if bypass:
        return {
            "q8": r_raw["q8"],
            "sc_u8": r_raw["sc_u8"],
            "mu_h": 0,
            "bypass": 1,
            "sel4": 1 if r_raw["sel4"] else 0,
            "dq": r_raw["dq"],
        }
    dq_h = py_fwht16(r_mc["dq"])
    return {
        "q8": r_mc["q8"],
        "sc_u8": r_mc["sc_u8"],
        "mu_h": mu_h,
        "bypass": 0,
        "sel4": 1 if r_mc["sel4"] else 0,
        "dq": [f32(v + mu_f) for v in dq_h],
    }


def sgn_num(v):
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


# ============================================================================
# Receipt Verification Pipeline
# ============================================================================
def verify_sha256sums(receipts_dir):
    sha_path = receipts_dir / "SHA256SUMS"
    check(sha_path.is_file(), f"Missing SHA256SUMS at {sha_path}")
    seen = {}
    for raw_line in sha_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        check(len(parts) == 2, f"Malformed SHA256SUMS line: {line}")
        digest, rel = parts[0].strip(), parts[1].strip()
        check(len(digest) == 64, f"Invalid SHA256 digest length for {rel}")
        target = receipts_dir / rel
        check(target.is_file(), f"Missing hashed file: {rel}")
        h = hashlib.sha256(target.read_bytes()).hexdigest()
        check(h == digest, f"SHA256 mismatch for {rel}: expected {digest}, got {h}")
        seen[rel] = digest
    for req in REQUIRED_RECEIPT_FILES:
        check(req in seen, f"Required receipt file absent from SHA256SUMS: {req}")
    return len(seen)


def verify_joint1b_receipts(receipts_dir):
    jv = json.loads((receipts_dir / "joint1b_verify.json").read_text(encoding="utf-8"))
    check(jv.get("verify_pass") is True, "joint1b_verify.json verify_pass is not True")
    for k in (
        "fp4_codec_mismatches",
        "fp8_codec_mismatches",
        "fp16_codec_mismatches",
        "plain_mismatches",
        "mcfwht16_mismatches",
        "fouroversix_mismatches",
        "crest_46_mismatches",
        "joint1b_46_bypass_mismatches",
        "joint1b_46_select4_mismatches",
        "joint1b_46_scale_mismatches",
        "joint1b_46_mu_fp16_mismatches",
        "joint1b_46_q_value_mismatches",
    ):
        check(jv.get(k) == 0, f"joint1b_verify.json {k} != 0 (got {jv.get(k)})")
    for ek in (
        "plain_max_dequant_abs_err",
        "mcfwht16_max_dequant_abs_err",
        "fouroversix_max_dequant_abs_err",
        "crest_46_max_dequant_abs_err",
        "joint1b_46_max_dequant_abs_err",
    ):
        check(float(jv.get(ek, 1.0)) == 0.0, f"joint1b_verify.json {ek} != 0.0")

    walsh = jv.get("walsh_equal_multiset_trap", {})
    check(walsh.get("verified") is True, "walsh_equal_multiset_trap not verified")
    cb = walsh.get("crest_46_bypass_pair", [])
    jb = walsh.get("joint1b_46_bypass_pair", [])
    check(len(cb) == 2 and cb[0] == cb[1], f"Crest-4/6 must be equal-multiset blind, got {cb}")
    check(len(jb) == 2 and jb[0] != jb[1], f"Joint1b must separate Walsh pair, got {jb}")
    check(
        float(walsh.get("sse_reduction_vs_crest_x", 0.0)) >= 4.0,
        f"Walsh SSE reduction too small: {walsh.get('sse_reduction_vs_crest_x')}",
    )

    # Independent pure-Python IEEE-754 float32 witness replay on actual GPU silicon outputs
    wb = jv.get("gpu_witness_batch", {})
    n_wit = int(wb.get("n_blocks", 0))
    check(n_wit == 32, f"Expected 32 witness blocks, got {n_wit}")
    gs_raw = f32_from_hex(wb["global_scale_raw_46_hex"])
    gs_mc = f32_from_hex(wb["global_scale_mc_46_hex"])
    inp = [f32_from_hex(h) for h in wb["input_hex"]]
    check(len(inp) == n_wit * 16, "Invalid witness input length")
    for b in range(n_wit):
        ref = py_joint1b_46_block(inp[b * 16 : (b + 1) * 16], gs_raw, gs_mc)
        check(wb["gpu_scales"][b] == ref["sc_u8"], f"Witness block {b} scale mismatch")
        check(wb["gpu_mu_fp16"][b] == ref["mu_h"], f"Witness block {b} fp16-mu mismatch")
        check(wb["gpu_bypass"][b] == ref["bypass"], f"Witness block {b} bypass mismatch")
        check(wb["gpu_select4"][b] == ref["sel4"], f"Witness block {b} select4 mismatch")
        for i in range(8):
            gb = int(wb["gpu_q_bytes"][b * 8 + i])
            rb = int(ref["q8"][i])
            check(
                py_e2m1_nibble_to_float(gb & 0xF) == py_e2m1_nibble_to_float(rb & 0xF)
                and py_e2m1_nibble_to_float((gb >> 4) & 0xF)
                == py_e2m1_nibble_to_float((rb >> 4) & 0xF),
                f"Witness block {b} byte {i} E2M1 value mismatch",
            )
        for i in range(16):
            gdq = f32_from_hex(wb["gpu_dq_hex"][b * 16 + i])
            check(gdq == ref["dq"][i], f"Witness block {b} elem {i} dequant mismatch")

    # 8 standard regimes + Walsh equal-multiset trap accuracy verification
    ja = json.loads((receipts_dir / "joint1b_accuracy.json").read_text(encoding="utf-8"))
    regs = ja.get("regimes", {})
    wins = 0
    for rname in ALL_REGIMES:
        check(rname in regs, f"Missing regime in joint1b_accuracy.json: {rname}")
        rdata = regs[rname]
        arms = {a["arm"]: a for a in rdata.get("arms", [])}
        for req_arm in (
            "k_plain_nvfp4",
            "k_fouroversix_nvfp4",
            "k_mcfwht16_nvfp4",
            "k_adaptive_crest_mcfwht_46",
            "k_joint1b_mcfwht_46",
            "k_random_null_46_3seed",
        ):
            check(req_arm in arms, f"Missing arm {req_arm} in regime {rname}")
        e_j1b = float(arms["k_joint1b_mcfwht_46"]["rec_rel_l2"])
        for other_arm, row in arms.items():
            if other_arm == "k_joint1b_mcfwht_46":
                continue
            other_e = float(row["rec_rel_l2"])
            if other_arm in ("k_plain_nvfp4", "k_fouroversix_nvfp4", "k_mcfwht16_nvfp4"):
                check(
                    e_j1b < other_e,
                    f"k_joint1b_mcfwht_46 ({e_j1b}) did not strictly beat {other_arm} ({other_e}) on {rname}",
                )
            else:
                check(
                    e_j1b <= other_e + 1e-12,
                    f"k_joint1b_mcfwht_46 ({e_j1b}) lost to {other_arm} ({other_e}) on {rname}",
                )
        check(rdata.get("joint1b_wins_all_arms") is True, f"joint1b_wins_all_arms false on {rname}")
        wins += 1

    # Super-multiplicative synergy check (rho < 1.0) on mixed, heavy-tail, sink, and Walsh regimes
    for syn_reg in (
        "gaussian_zero_mean",
        "laplace_heavy_tail",
        "student_t3_outliers",
        "attention_sink_1sparse",
        "mixed_transformer_layer_50_50",
        "moe_router_narrow_margin",
        "walsh_equal_multiset_trap",
    ):
        rho = float(regs[syn_reg]["interaction_rho_joint"])
        check(rho < 1.0, f"Expected super-multiplicative synergy rho<1 on {syn_reg}, got {rho}")

    # Sustained 8192x4096 throughput check
    jb_json = json.loads((receipts_dir / "joint1b_bench.json").read_text(encoding="utf-8"))
    brows = {r["phase"]: r for r in jb_json.get("benchmarks", [])}
    for req_phase in (
        "j1b_plain",
        "j1b_fouroversix",
        "j1b_mcfwht16",
        "j1b_crest_46",
        "j1b_joint_mixed",
        "j1b_joint_dequant",
        "j1b_joint_llm",
        "j1b_joint_sink",
    ):
        check(req_phase in brows, f"Missing benchmark phase {req_phase} in joint1b_bench.json")
        check(float(brows[req_phase]["eff_gbps"]) > 100.0, f"Low bandwidth on {req_phase}")

    return {
        "witness_blocks_replayed": n_wit,
        "regimes_won_by_joint1b": wins,
        "walsh_sse_reduction_x": float(walsh["sse_reduction_vs_crest_x"]),
        "joint1b_mixed_gbps": float(brows["j1b_joint_mixed"]["eff_gbps"]),
    }


def verify_dekker_receipts(receipts_dir):
    dv = json.loads((receipts_dir / "dekker_verify.json").read_text(encoding="utf-8"))
    check(dv.get("verify_pass") is True, "dekker_verify.json verify_pass is not True")
    check(int(dv.get("total_pairs_per_dtype", 0)) == 1000000, "Expected 1,000,000 pairs per dtype")

    summary = {}
    for dtype, key in (("fp32", "fp32_results"), ("fp64", "fp64_results")):
        by_k = {r["kernel"]: r for r in dv.get(key, [])}
        sfx = "f32" if dtype == "fp32" else "f64"
        fma = by_k[f"k_det2x2_fma_default_{sfx}"]
        nofma = by_k[f"k_det2x2_strict_nofma_{sfx}"]
        kahan = by_k[f"k_det2x2_kahan_fma_{sfx}"]
        dek2 = by_k[f"k_det2x2_dekker_twotier_{sfx}"]
        deka = by_k[f"k_det2x2_dekker_always_{sfx}"]

        # FMA breaks both sign and row-swap antisymmetry (non-vacuity check!)
        check(int(fma["sign_flips_fwd"]) > 10000, f"{dtype} FMA sign flips unexpectedly low")
        check(
            int(fma["antisym_value_violations"]) > 100000,
            f"{dtype} FMA antisymmetry violations unexpectedly low",
        )
        check(
            float(fma["canonical_2k_antisym_value_pct"]) > 50.0,
            f"{dtype} canonical 2k FMA antisymmetry violation pct unexpectedly low",
        )

        # Strict no-FMA is antisymmetric (0 breaks) but suffers Wilkinson-tube sign flips
        check(int(nofma["antisym_value_violations"]) == 0, f"{dtype} strict_nofma broke antisymmetry")
        check(int(nofma["sign_flips_fwd"]) > 10000, f"{dtype} strict_nofma sign flips unexpectedly low")

        # Kahan 2-FMA is sign-exact (0 sign flips)
        check(int(kahan["sign_flips_either"]) == 0, f"{dtype} Kahan had sign flips")

        # Equivariant Dekker Two-Tier & Dekker Always achieve 0 sign flips AND 0 antisymmetry breaks!
        for label, row in (("twotier", dek2), ("always", deka)):
            check(int(row["sign_flips_either"]) == 0, f"{dtype} dekker_{label} had sign flips")
            check(
                int(row["antisym_sign_violations"]) == 0,
                f"{dtype} dekker_{label} had antisym sign violations",
            )
            check(
                int(row["antisym_value_violations"]) == 0,
                f"{dtype} dekker_{label} had antisym value violations",
            )

        # Independent pure-Python arbitrary-precision int oracle replay on GPU witnesses
        wits = dv.get(f"gpu_witnesses_{sfx}", [])
        check(len(wits) == 64, f"Expected 64 {dtype} witnesses, got {len(wits)}")
        decode = f32_from_hex if dtype == "fp32" else f64_from_hex
        fma_witness_breaks = 0
        for w in wits:
            a, b, c, d = (int(v) for v in w["abcd"])
            ex_sgn = sgn_num(a * d - b * c)
            df = decode(w["dekker_fwd_hex"])
            ds = decode(w["dekker_swp_hex"])
            check(sgn_num(df) == ex_sgn, f"{dtype} witness idx {w['idx']} Dekker fwd sign mismatch")
            check(sgn_num(ds) == -ex_sgn, f"{dtype} witness idx {w['idx']} Dekker swp sign mismatch")
            check(df == -ds, f"{dtype} witness idx {w['idx']} Dekker value antisymmetry broken")

            ff = decode(w["fma_fwd_hex"])
            fs = decode(w["fma_swp_hex"])
            if sgn_num(ff) != ex_sgn or not (ff == -fs):
                fma_witness_breaks += 1
        check(fma_witness_breaks >= 5, f"{dtype} FMA witnesses appear vacuous ({fma_witness_breaks})")

        summary[dtype] = {
            "fma_sign_flips_fwd": int(fma["sign_flips_fwd"]),
            "fma_antisym_val_violations": int(fma["antisym_value_violations"]),
            "fma_canonical_2k_antisym_pct": float(fma["canonical_2k_antisym_value_pct"]),
            "kahan_antisym_val_violations": int(kahan["antisym_value_violations"]),
            "dekker_twotier_sign_flips": int(dek2["sign_flips_either"]),
            "dekker_twotier_antisym_val_violations": int(dek2["antisym_value_violations"]),
            "witnesses_checked": len(wits),
        }

    # Benchmark receipt validation
    db = json.loads((receipts_dir / "dekker_bench.json").read_text(encoding="utf-8"))
    brows = {r["phase"]: r for r in db.get("benchmarks", [])}
    for req_phase in (
        "det_f32_nat_fma",
        "det_f32_nat_nofma",
        "det_f32_nat_kahan",
        "det_f32_nat_dekker2t",
        "det_f32_nat_dekkeralw",
        "det_f32_adv_dekker2t",
        "det_f64_nat_fma",
        "det_f64_nat_nofma",
        "det_f64_nat_kahan",
        "det_f64_nat_dekker2t",
        "det_f64_nat_dekkeralw",
        "det_f64_adv_dekker2t",
    ):
        check(req_phase in brows, f"Missing benchmark phase {req_phase} in dekker_bench.json")
        check(float(brows[req_phase]["ns_per_det"]) > 0.0, f"Invalid ns_per_det on {req_phase}")
        check(float(brows[req_phase]["eff_gbps"]) > 10.0, f"Invalid eff_gbps on {req_phase}")

    summary["f32_nat_dekker2t_ns"] = float(brows["det_f32_nat_dekker2t"]["ns_per_det"])
    summary["f64_nat_dekker2t_ns"] = float(brows["det_f64_nat_dekker2t"]["ns_per_det"])
    return summary


def find_kernel_entry(kmap, kname):
    mangled_prefix = f"_Z{len(kname)}{kname}"
    pat = re.compile(rf"(?:^|[^A-Za-z0-9_]){re.escape(kname)}(?:$|[^A-Za-z0-9_])")
    matches = [
        (k, v)
        for k, v in kmap.items()
        if mangled_prefix in k or pat.search(k)
    ]
    check(len(matches) == 1, f"Expected 1 kernel matching '{kname}' in SASS summary, got {len(matches)}: {[m[0] for m in matches]}")
    return matches[0][1]


def verify_sass_ncu_energy(receipts_dir):
    arch_txt = (receipts_dir / "arch_selected.txt").read_text(encoding="utf-8").strip()
    check("sm_120a" in arch_txt, f"Expected sm_120a in arch_selected.txt, got {arch_txt}")

    sass = json.loads((receipts_dir / "sass_summary.json").read_text(encoding="utf-8"))
    j1b_s = sass.get("joint1b_fouroversix_nvfp4_bench", {})
    dek_s = sass.get("dekker_equivariant_det2x2_bench", {})

    # Family 1 SASS: 0 spills across all 6 kernels + E2M1 + F2FP + VOTE + SHFL
    for kname in (
        "k_plain_nvfp4",
        "k_fouroversix_nvfp4",
        "k_mcfwht16_nvfp4",
        "k_adaptive_crest_mcfwht_46",
        "k_joint1b_mcfwht_46",
        "k_joint1b_mcfwht_46_dequant",
    ):
        info = find_kernel_entry(j1b_s, kname)
        check(info["local_load_spills_LDL"] == 0, f"SASS LDL spill > 0 in {kname}")
        check(info["local_store_spills_STL"] == 0, f"SASS STL spill > 0 in {kname}")
        if kname != "k_joint1b_mcfwht_46_dequant":
            check(info["E2M1_ops"] > 0, f"Missing E2M1 SASS op in {kname}")
            check(info["F2FP_ops"] > 0, f"Missing F2FP SASS op in {kname}")

    j1b_main = find_kernel_entry(j1b_s, "k_joint1b_mcfwht_46")
    check(j1b_main["VOTE_ops"] > 0, "Missing VOTE SASS op in k_joint1b_mcfwht_46")
    check(j1b_main["SHFL_ops"] > 0, "Missing SHFL SASS op in k_joint1b_mcfwht_46")

    # Family 2 SASS: 0 spills across all 10 kernels + FFMA/DFMA vs FMUL/DMUL witnesses
    for kname in (
        "k_det2x2_fma_default_f32",
        "k_det2x2_strict_nofma_f32",
        "k_det2x2_kahan_fma_f32",
        "k_det2x2_dekker_twotier_f32",
        "k_det2x2_dekker_always_f32",
        "k_det2x2_fma_default_f64",
        "k_det2x2_strict_nofma_f64",
        "k_det2x2_kahan_fma_f64",
        "k_det2x2_dekker_twotier_f64",
        "k_det2x2_dekker_always_f64",
    ):
        info = find_kernel_entry(dek_s, kname)
        check(info["local_load_spills_LDL"] == 0, f"SASS LDL spill > 0 in {kname}")
        check(info["local_store_spills_STL"] == 0, f"SASS STL spill > 0 in {kname}")

    check(find_kernel_entry(dek_s, "k_det2x2_fma_default_f32")["FFMA_ops"] >= 1, "Missing FFMA in fma_default_f32")
    check(find_kernel_entry(dek_s, "k_det2x2_fma_default_f64")["DFMA_ops"] >= 1, "Missing DFMA in fma_default_f64")
    check(find_kernel_entry(dek_s, "k_det2x2_strict_nofma_f32")["FFMA_ops"] == 0, "Unexpected FFMA in strict_nofma_f32")
    check(find_kernel_entry(dek_s, "k_det2x2_strict_nofma_f64")["DFMA_ops"] == 0, "Unexpected DFMA in strict_nofma_f64")
    check(find_kernel_entry(dek_s, "k_det2x2_strict_nofma_f32")["FMUL_ops"] >= 2, "Missing FMUL in strict_nofma_f32")
    check(find_kernel_entry(dek_s, "k_det2x2_strict_nofma_f64")["DMUL_ops"] >= 2, "Missing DMUL in strict_nofma_f64")
    dt32 = find_kernel_entry(dek_s, "k_det2x2_dekker_twotier_f32")
    dt64 = find_kernel_entry(dek_s, "k_det2x2_dekker_twotier_f64")
    check(dt32["FMUL_ops"] >= 2 and dt32["FFMA_ops"] >= 2 and dt32["VOTE_ops"] >= 1, "Incomplete SASS in dekker_twotier_f32")
    check(dt64["DMUL_ops"] >= 2 and dt64["DFMA_ops"] >= 2 and dt64["VOTE_ops"] >= 1, "Incomplete SASS in dekker_twotier_f64")

    # Nsight Compute (ncu) verification
    ncu = json.loads((receipts_dir / "ncu_summary.json").read_text(encoding="utf-8"))
    j_ncu = ncu.get("joint1b_raw", [])
    d_ncu = ncu.get("dekker_raw", [])
    check(len(j_ncu) == 6, f"Expected 6 joint1b ncu launches, got {len(j_ncu)}")
    check(len(d_ncu) == 12, f"Expected 12 dekker ncu launches, got {len(d_ncu)}")

    for grp_name, launches in (("joint1b_raw", j_ncu), ("dekker_raw", d_ncu)):
        for row in launches:
            m = row["metrics"]
            check(
                float(m["launch__shared_mem_per_block_static"]["value"]) == 0.0,
                f"Non-zero static SMEM in {grp_name}:{row['kernel_name']}",
            )
            check(
                float(m["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"]["value"]) == 0.0,
                f"Non-zero local LD spill sectors in {grp_name}:{row['kernel_name']}",
            )
            check(
                float(m["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]["value"]) == 0.0,
                f"Non-zero local ST spill sectors in {grp_name}:{row['kernel_name']}",
            )
            check(
                float(m["smsp__sass_inst_executed_op_shared_ld.sum"]["value"]) == 0.0,
                f"Non-zero shared LD ops in {grp_name}:{row['kernel_name']}",
            )
            check(
                float(m["smsp__sass_inst_executed_op_shared_st.sum"]["value"]) == 0.0,
                f"Non-zero shared ST ops in {grp_name}:{row['kernel_name']}",
            )
            check(
                float(m["gpu__time_duration.sum"]["value"]) > 0.0,
                f"Non-positive ncu duration in {grp_name}:{row['kernel_name']}",
            )
            if grp_name == "joint1b_raw":
                check(
                    float(m["dram__throughput.avg.pct_of_peak_sustained_elapsed"]["value"]) > 50.0,
                    f"DRAM SOL% unexpectedly low in {row['kernel_name']}",
                )

    # 10 Hz NVML energy telemetry & board-rail disclaimer check
    es = json.loads((receipts_dir / "energy_summary.json").read_text(encoding="utf-8"))
    disc = str(es.get("energy_disclaimer", "")).lower()
    check(
        "board" in disc and "rail" in disc and "landauer" in disc,
        "Missing required NVML board-rail/Landauer disclaimer in energy_summary.json",
    )
    ov = es.get("overall_nvml", {})
    check(int(ov.get("samples", 0)) >= 50, f"Too few NVML samples: {ov.get('samples')}")
    check(float(ov.get("sampling_hz_actual", 0.0)) >= 5.0, "NVML sampling Hz < 5 Hz")
    check(float(ov.get("nvml_avg_power_w", 0.0)) > 10.0, "Invalid NVML avg power")
    check(len(es.get("joint1b_nvfp4_energy", [])) == 8, "Expected 8 joint1b energy phases")
    check(len(es.get("dekker_det2x2_energy", [])) == 12, "Expected 12 dekker energy phases")
    for row in es["joint1b_nvfp4_energy"] + es["dekker_det2x2_energy"]:
        check(int(row["nvml_samples"]) >= 5, f"Too few NVML samples for phase {row['phase']}")
        check(float(row["nvml_avg_power_w"]) > 10.0, f"Invalid power for phase {row['phase']}")
        check(float(row["energy_j_per_gb"]) > 0.0, f"Invalid J/GB for phase {row['phase']}")

    return {
        "ncu_joint1b_launches": len(j_ncu),
        "ncu_dekker_launches": len(d_ncu),
        "nvml_total_samples": int(ov["samples"]),
        "nvml_hz": float(ov["sampling_hz_actual"]),
        "nvml_avg_power_w": float(ov["nvml_avg_power_w"]),
    }


def verify_all(receipts_dir):
    rdir = pathlib.Path(receipts_dir)
    n_hashed = verify_sha256sums(rdir)
    j1b = verify_joint1b_receipts(rdir)
    dek = verify_dekker_receipts(rdir)
    hw = verify_sass_ncu_energy(rdir)
    return {
        "status": "PASS",
        "sha256_files_verified": n_hashed,
        "joint1b": j1b,
        "dekker": dek,
        "hardware": hw,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify Blackwell sm_120a Joint1b x 4/6 & Dekker det2x2 receipts.")
    default_receipts = pathlib.Path(__file__).resolve().parent.parent / "receipts"
    ap.add_argument("--receipts-dir", type=pathlib.Path, default=default_receipts)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = verify_all(args.receipts_dir)
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(
            f"SM120_JOINT1B_DEKKER_VERIFY=PASS files={res['sha256_files_verified']} "
            f"regimes_won={res['joint1b']['regimes_won_by_joint1b']}/9 "
            f"nvml_samples={res['hardware']['nvml_total_samples']}"
        )


if __name__ == "__main__":
    main()
