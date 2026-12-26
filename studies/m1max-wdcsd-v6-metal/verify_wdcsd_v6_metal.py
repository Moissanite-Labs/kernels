#!/usr/bin/env python3
"""Offline exact-math + hardware-telemetry verifier for wdcsd_v6_metal.

Part E (exact):
  - Split-half int8k_int4v wire round-trip (vp[j] = q4[j] | (q4[j + 64] << 4)).
  - Exact 264 B/cluster BMinMax signed int8 interleaving equivalence with
    ((u & 255) ^ 128) - 128 across all 65,536 uint16 encodings.
  - Exact rational 127 * bs >= amax enclosure across 256 probes plus the exact
    amax = 1 witness (rejects 0x3c010204 -> 1 - 2^-28; selects 0x3c010205).
  - Exact reconstruction of the Moissanite-Labs/kernels#58 shared_fixture.py
    canonical JSON and verification of its SHA-256 digest.
  - Exact 3D joint ball-box Lagrangian witness q=(1,1,1), h=(1,1,0), R=1.
  - Exact FP32 unnormalized accumulation overflow guard check (V=2^127, N=32).
  - Exact Apple7 FTZ subnormal-Q witness (Q=0x007FFFFF, K_scale=scale=2^50,
    K=+/-127, V=+/-1, N=64) and conservative 2^-15 > 129*2^-23 exp2 step check.

Part I (live hardware data):
  - data/wdcsd_v6_certificates.json (24 suites, 3,498,016 head-clusters,
    100% full-head output parity heads_checked == Hq, finite bounds, 0 viols).
  - data/wdcsd_v6_cross_silicon.csv (50 rows, 50/50 P6=1, 50/50 smc_fallback=0,
    exact dense/v5.1 speedups, survivor/pruned_pct/cert cross-checks, eager
    timing bounds, dual-rail PHPC+PMVR energy reconciliation, finite bounds).
  - data/wdcsd_v6_shared_fixture_parity.json (144/144 masks exact, 0 viols).
  - data/wdcsd_v6_joint_lagrangian_ablation.csv (8 rows, 8/8 P6=1, 0 viols,
    survivor/pruned_pct and cross-CSV baseline reconciliation, monotonicity).
  - Packaging hygiene: exact manifest set, 0 bare asserts, 0 path leaks, 0 CRLF,
    0 binaries.
"""

from __future__ import annotations

import ast
import csv
import fractions
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

EXPECTED_K58_SHA256 = "ff5ecfa0a403ca1c55207782d325777aaedc3056c261660dc5644cc3bb46754c"
EXPECTED_STUDY_FILES = frozenset({
    "Makefile",
    "README.md",
    "SHA256SUMS",
    "r4.sh",
    "verify_wdcsd_v6_metal.py",
    "src/wdcsd_v6_metal.mm",
    "data/wdcsd_v6_certificates.json",
    "data/wdcsd_v6_cross_silicon.csv",
    "data/wdcsd_v6_shared_fixture_parity.json",
    "data/wdcsd_v6_joint_lagrangian_ablation.csv",
})


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def f32_nextafter_inf(x: float) -> float:
    u = f32_bits(x)
    if x < 0.0:
        u -= 1
    elif x == 0.0:
        u = 1
    elif (u & 0x7F800000) != 0x7F800000:
        u += 1
    return f32_from_bits(u)


def fp32_scale_ceil_127_exact(amax: fractions.Fraction) -> fractions.Fraction:
    floor_s = math.ldexp(1.0, -120)
    s = f32_round(max(float(amax) / 127.0, floor_s))
    for _ in range(8):
        if 127 * fractions.Fraction.from_float(s) >= amax:
            return fractions.Fraction.from_float(s)
        s = f32_nextafter_inf(s)
    return fractions.Fraction.from_float(s)


def build_k58_shared_fixture_digest() -> str:
    """Reconstruct kernels#58 shared_fixture.py canonical JSON and hash it."""
    d_dim, bc, n_tok = 128, 32, 1037
    lengths = [0, 31, 32, 511, 512, 513, 1024, 1025, n_tok]
    queries = [
        [0] + [(-1) ** ((h & i).bit_count()) for i in range(64)] + [0] * 63
        for h in range(4)
    ]
    keys = []
    for token in range(n_tok):
        c, t = divmod(token, bc)
        x = [2 * v for v in queries[c % 4]]
        x[-1] = 127
        sign = 1 if t % 2 == 0 else -1
        if c < 32:
            for d in range(1 + 8 * (t // 2), min(9 + 8 * (t // 2), 127)):
                x[d] += sign
        if c >= 16 and not (c == 32 and t == 12):
            x[0] = sign * 64
        keys.append(x)

    cases = []
    for length in lengths:
        masks = []
        for h, q in enumerate(queries):
            maxima = []
            for start in range(0, length, bc):
                scores = [
                    sum(a * b for a, b in zip(q, key))
                    for key in keys[start : min(start + bc, length)]
                ]
                maxima.append(max(scores))
            active = [i for i, m in enumerate(maxima) if m >= max(maxima) - 20]
            masks.append(active)
        cases.append({"length": length, "hybrid_ids_by_head": masks})

    obj = {
        "D": d_dim,
        "BC": bc,
        "N": n_tok,
        "scale": 1,
        "margin": 20,
        "q": queries,
        "stored_k": keys,
        "cases": cases,
    }
    payload = json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def certify_ftz_stored_kept_witness(
    d_dim: int,
    bc: int,
    n_live: int,
    c_cnt: int,
    max_splits: int,
    chunk_c: int,
    scale_f32: float,
    q_norm2: float,
    q_norm1: float,
    k_span2: float,
    k_span_inf: float,
    v_stored_inf: float,
) -> float:
    flt_max = f32_from_bits(0x7F7FFFFF)
    if 2.0 * n_live * v_stored_inf >= flt_max:
        return math.inf
    u = math.ldexp(1.0, -24)
    c_tile = min(c_cnt, max(chunk_c, (c_cnt + max_splits - 1) // max_splits))
    s_tile = c_tile
    n_sp_max = min(max_splits, max(1, (c_cnt + chunk_c - 1) // chunk_c))
    gamma_dot = ((d_dim + 2) * u) / (1.0 - (d_dim + 2) * u)
    dot_base = gamma_dot * scale_f32 * min(q_norm1 * k_span_inf, q_norm2 * k_span2)
    l_acc = float(bc + 2 * s_tile + n_sp_max + 8)
    gamma_acc = (l_acc * u) / (1.0 - l_acc * u)
    sub_floor = math.ldexp(1.0, -126)
    exp_step = math.ldexp(1.0, -15)
    ds_exp = float(s_tile + 5) * exp_step
    rel_f32 = math.tanh(0.5 * ds_exp) + (2.0 * gamma_acc) / (1.0 - gamma_acc) + n_live * sub_floor
    ds_dot = (
        dot_base
        + (d_dim + 2) * sub_floor * (1.0 + scale_f32)
        + 2.0 * scale_f32 * sub_floor * (d_dim * k_span_inf + q_norm1)
    )
    tv_dot = math.tanh(0.5 * ds_dot)
    eta_sub = float(2 * n_live + 2 * s_tile + 2 * n_sp_max + 4) * sub_floor
    fp32_t = 2.0 * v_stored_inf * rel_f32 + eta_sub
    return 2.0 * v_stored_inf * tv_dot + fp32_t


def main() -> int:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # ---------------- Part E: Exact Wire, BMinMax, Scale, Fixture & Geometry ----------------
    wire_mismatches = 0
    for row in range(64):
        q4 = [((row * 13 + d * 7 + 3) & 15) for d in range(128)]
        vp = [((q4[j] & 15) | ((q4[j + 64] & 15) << 4)) for j in range(64)]
        for j in range(64):
            if (vp[j] & 15) != q4[j] or ((vp[j] >> 4) & 15) != q4[j + 64]:
                wire_mismatches += 1
    check(wire_mismatches == 0, f"split-half wire mismatches: {wire_mismatches}")

    # Exhaustive 65,536-entry uint16 signed int8 BMinMax equivalence check
    bminmax_mismatches = 0
    for u in range(65536):
        lo_xor = ((u & 255) ^ 128) - 128
        hi_xor = (((u >> 8) & 255) ^ 128) - 128
        lo_s8, hi_s8 = struct.unpack("<bb", struct.pack("<H", u))
        if lo_xor != lo_s8 or hi_xor != hi_s8:
            bminmax_mismatches += 1
    check(bminmax_mismatches == 0, f"BMinMax int8 mismatches: {bminmax_mismatches}")

    # Exact rational 127 * bs >= amax (NO FP32 rounding shortcut!) + exact amax=1 witness
    bad_bs_exact = 127 * fractions.Fraction.from_float(f32_from_bits(0x3C010204))
    check(bad_bs_exact < fractions.Fraction(1), "expected 127 * 0x3c010204 < 1")
    bs_one = fp32_scale_ceil_127_exact(fractions.Fraction(1))
    bs_one_bits = f32_bits(float(bs_one))
    check(bs_one_bits == 0x3C010205, f"expected 0x3c010205 for amax=1, got 0x{bs_one_bits:08x}")
    check(127 * bs_one >= fractions.Fraction(1), "127 * bs_one < 1")

    scale_ceil_fails = 0
    for k in range(1, 257):
        amax = fractions.Fraction(k * 10007, 10000)
        bs = fp32_scale_ceil_127_exact(amax)
        if 127 * bs < amax:
            scale_ceil_fails += 1
    check(scale_ceil_fails == 0, f"exact rational fp32_scale_ceil_127 failures: {scale_ceil_fails}")

    # Exact kernels#58 shared_fixture.py SHA-256 reconstruction
    recomputed_k58_sha = build_k58_shared_fixture_digest()
    check(
        recomputed_k58_sha == EXPECTED_K58_SHA256,
        f"kernels#58 fixture sha mismatch: {recomputed_k58_sha}",
    )

    # Exact 3D joint ball-box Lagrangian witness: q=(1,1,1), h=(1,1,0), R=1, m=0
    q_w = (1.0, 1.0, 1.0)
    h_w = (1.0, 1.0, 0.0)
    r_w = 1.0
    qn_w = math.sqrt(sum(v * v for v in q_w))
    u_ball = r_w * qn_w
    u_box = sum(abs(a) * b for a, b in zip(q_w, h_w))
    u_hybrid = min(u_ball, u_box)
    u_jlag = u_ball - (qn_w / (2.0 * r_w)) * sum(
        max(0.0, (r_w * abs(a) / qn_w) - b) ** 2 for a, b in zip(q_w, h_w)
    )
    u_exact_inter = math.sqrt(2.0)
    slack_closed = (u_hybrid - u_jlag) / (u_hybrid - u_exact_inter)
    check(abs(u_hybrid - math.sqrt(3.0)) < 1e-12, "3D witness u_hybrid mismatch")
    check(abs(u_jlag - (5.0 / (2.0 * math.sqrt(3.0)))) < 1e-12, "3D witness u_jlag mismatch")
    check(u_exact_inter <= u_jlag < u_hybrid and slack_closed > 0.908, "3D witness slack closure failed")

    # Exact FP32 unnormalized accumulation overflow guard witness (V=2^127, N=32)
    flt_max = f32_from_bits(0x7F7FFFFF)
    ovf_guard_trips = (2.0 * 32.0 * math.ldexp(1.0, 127)) >= flt_max
    check(ovf_guard_trips, "overflow guard failed to trip on V=2^127, N=32")

    # Exact exp2 step bound check (2^-15 = 256*2^-23 > 129*2^-23) + B1 subnormal-Q FTZ witness
    check(math.ldexp(1.0, -15) > 129.0 * math.ldexp(1.0, -23), "exp2 step bound <= 129*2^-23")
    subq = f32_from_bits(0x007FFFFF)
    ks_w = math.ldexp(1.0, 50)
    s_w = math.ldexp(1.0, 50)
    exact_subq_score = s_w * 128.0 * subq * 127.0 * ks_w
    exact_subq_out = math.tanh(exact_subq_score)
    bsc_w = float(fp32_scale_ceil_127_exact(fractions.Fraction(127) * fractions.Fraction.from_float(ks_w)))
    kspan_inf_w = 127.0 * ks_w + 127.0 * bsc_w
    subq_bound_ftz = certify_ftz_stored_kept_witness(
        128, 32, 64, 2, 1, 4, s_w, math.sqrt(128.0) * subq, 128.0 * subq,
        math.sqrt(128.0) * kspan_inf_w, kspan_inf_w, 1.0,
    )
    check(
        exact_subq_out > 2.0e-4 and exact_subq_out <= subq_bound_ftz < 2.0e-3,
        f"subnormal-Q FTZ witness failed: err={exact_subq_out:.4e} bound={subq_bound_ftz:.4e}",
    )

    # ---------------- Part I: Certificates JSON Audit ----------------
    cert_path = DATA / "wdcsd_v6_certificates.json"
    check(cert_path.exists(), "missing data/wdcsd_v6_certificates.json")
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    audits = cert.get("audits", [])
    check(len(audits) == 24, f"expected 24 cert suites, got {len(audits)}")
    check(cert.get("total_suites") == len(audits), "total_suites mismatch")
    total_hc = sum(int(a["total_head_clusters"]) for a in audits)
    check(cert.get("total_head_clusters") == total_hc, "total_head_clusters mismatch")
    check(total_hc == 3498016, f"expected 3498016 head-clusters, got {total_hc}")
    check(cert.get("total_violations") == 0, f"cert total_violations={cert.get('total_violations')}")
    check(
        abs(float(cert.get("apple7_ftz_subnormal_floor", 0.0)) - math.ldexp(1.0, -126)) <= math.ldexp(1.0, -160),
        "apple7_ftz_subnormal_floor != 2^-126",
    )
    check(
        abs(float(cert.get("apple7_msl_exp2_step_bound", 0.0)) - math.ldexp(1.0, -15)) <= 1e-15,
        "apple7_msl_exp2_step_bound != 2^-15",
    )
    check(
        abs(float(cert.get("sm86_subnormal_floor", 0.0)) - math.ldexp(1.0, -149)) <= math.ldexp(1.0, -180),
        "sm86_subnormal_floor != 2^-149",
    )

    total_heads_checked = 0
    total_heads_expected = 0
    cert_by_name: dict[str, dict[str, object]] = {}
    for a in audits:
        nm = str(a["name"])
        cert_by_name[nm] = a
        hq = int(a["Hq"])
        hchk = int(a.get("heads_checked", -1))
        total_heads_checked += hchk
        total_heads_expected += hq
        check(hchk == hq, f"{nm}: heads_checked={hchk} != Hq={hq}")
        for vk in ("viol_ub", "viol_anchor", "viol_tail", "viol_box_enclosure"):
            check(int(a[vk]) == 0, f"{nm}: {vk}={a[vk]}")
        check(math.isfinite(float(a["min_anchor_slack"])) and float(a["min_anchor_slack"]) >= 0.0,
              f"{nm}: invalid anchor slack")
        ek = float(a["linf_vs_stored_kept_fp64"])
        bk = float(a["stored_kept_bound_ftz"])
        eo = float(a["linf_vs_orig_dense_fp64"])
        bt_ftz = float(a["total_bound_ftz"])
        bt_sm = float(a["total_bound_sm86"])
        check(
            all(math.isfinite(x) for x in (ek, bk, eo, bt_ftz, bt_sm)),
            f"{nm}: non-finite error or bound",
        )
        check(0.0 < ek <= bk < 1.0, f"{nm}: kept err {ek} / bound {bk} out of range")
        check(0.0 <= eo <= bt_ftz < 10.0, f"{nm}: orig err {eo} / bound {bt_ftz} out of range")
        check(bt_ftz >= bt_sm, f"{nm}: total_bound_ftz {bt_ftz} < sm86 {bt_sm}")

    # ---------------- Part I: Cross-Silicon CSV Audit ----------------
    csv_path = DATA / "wdcsd_v6_cross_silicon.csv"
    check(csv_path.exists(), "missing data/wdcsd_v6_cross_silicon.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 50, f"expected 50 cross_silicon rows, got {len(rows)}")

    dense_lookup: dict[tuple[str, int], float] = {}
    v51_lookup: dict[tuple[str, int, str], float] = {}
    v6_128k_q_act: dict[str, int] = {}
    for r in rows:
        if r["version"] == "dense_bf16":
            dense_lookup[(r["workload"], int(r["N"]))] = float(r["e2e_gpu_us"])
        elif r["version"] == "v51_metal":
            v51_lookup[(r["workload"], int(r["N"]), r["kv_mode"])] = float(r["e2e_gpu_us"])
        elif (
            r["version"] == "v6_metal"
            and r["kv_mode"] == "int8k_int4v"
            and r["anchor_mode"] == "mode_b_exactpivot"
            and int(r["N"]) == 131072
        ):
            v6_128k_q_act[r["workload"]] = int(r["active_clusters_total"])
    check(len(dense_lookup) == 11, f"expected 11 dense baselines, got {len(dense_lookup)}")

    p6_count = 0
    smc_fb_count = 0
    skew_bf_sp = 0.0
    skew_q_sp = 0.0
    aniso_bf_sp = 0.0
    aniso_q_sp = 0.0

    for idx, r in enumerate(rows, 1):
        for k, v in r.items():
            if k in ("workload", "version", "kv_mode", "anchor_mode"):
                continue
            check(math.isfinite(float(v)), f"row {idx} non-finite {k}={v}")
        p6 = int(r["gpuph_p6_locked"])
        fb = int(r["smc_fallback"])
        p6_count += p6
        smc_fb_count += fb
        check(p6 == 1, f"row {idx} ({r['workload']} N={r['N']} {r['version']} {r['kv_mode']}) P6={p6}")
        check(fb == 0, f"row {idx} ({r['workload']} N={r['N']} {r['version']} {r['kv_mode']}) smc_fallback={fb}")
        check(int(r["cert_violations"]) == 0, f"row {idx} cert_violations != 0")

        meta_b = int(r["meta_bytes_per_cluster"])
        if r["version"] == "v6_metal":
            check(meta_b == 264, f"row {idx} expected 264 B/cluster, got {meta_b}")
        elif r["version"] == "v51_metal":
            check(meta_b == 260, f"row {idx} expected 260 B/cluster, got {meta_b}")
        else:
            check(meta_b == 0, f"row {idx} expected 0 B/cluster for dense, got {meta_b}")

        # Survivor count, pruned_pct, and certificate cross-check
        hq_r = int(r["Hq"])
        c_r = int(r["C"])
        tot_hc_r = hq_r * c_r
        act_r = int(r["active_clusters_total"])
        prn_r = float(r["pruned_pct"])
        check(0 < act_r <= tot_hc_r, f"row {idx} active_clusters_total={act_r} out of (0, {tot_hc_r}]")
        exp_prn_r = (1.0 - act_r / tot_hc_r) * 100.0
        check(abs(prn_r - exp_prn_r) <= 0.02, f"row {idx} pruned_pct={prn_r} != {exp_prn_r:.2f}")
        if r["version"] == "dense_bf16":
            check(act_r == tot_hc_r and prn_r == 0.0, f"row {idx} dense must keep all clusters")

        # Timing ordering and eager wall-time sanity
        gpu_us = float(r["e2e_gpu_us"])
        min_us = float(r["e2e_min_us"])
        p95_us = float(r["e2e_p95_us"])
        egr_us = float(r["eager_inclusive_us"])
        check(0.0 < min_us <= gpu_us <= p95_us, f"row {idx} timing order violation {min_us}/{gpu_us}/{p95_us}")
        check(gpu_us <= egr_us <= max(gpu_us * 6.0, gpu_us + 450.0),
              f"row {idx} eager_inclusive_us={egr_us} out of bounds for gpu_us={gpu_us}")

        base_us = dense_lookup[(r["workload"], int(r["N"]))]
        check(float(r["speedup_vs_dense_bf16"]) > 0.0, f"row {idx} speedup_vs_dense_bf16 <= 0")
        check(
            abs(float(r["speedup_vs_dense_bf16"]) - base_us / gpu_us) <= 0.02,
            f"row {idx} speedup_vs_dense_bf16 mismatch",
        )
        v51_key = (r["workload"], int(r["N"]), r["kv_mode"])
        if r["version"] == "v6_metal" and v51_key in v51_lookup:
            check(
                abs(float(r["speedup_vs_v51_same_kv"]) - v51_lookup[v51_key] / gpu_us) <= 0.02,
                f"row {idx} speedup_vs_v51_same_kv mismatch",
            )

        s_sum = float(r["screen_us"]) + float(r["compact_us"]) + float(r["gather_us"]) + float(r["reduce_us"])
        check(abs(s_sum - float(r["stage_sum_us"])) <= 0.05, f"row {idx} stage_sum_us mismatch")

        phpc = float(r["smc_phpc_w"])
        pmvr = float(r["smc_pmvr_w"])
        soc_w = float(r["smc_soc_compute_w"])
        check(abs((phpc + pmvr) - soc_w) <= 0.05, f"row {idx} PHPC+PMVR != soc_w")
        soc_mj = float(r["e2e_soc_mj_per_decode"])
        gpu_mj = float(r["gpu_mj_per_decode"])
        check(abs(soc_w * gpu_us * 1e-3 - soc_mj) <= 0.05, f"row {idx} soc_mj mismatch")
        check(soc_mj >= gpu_mj, f"row {idx} soc_mj {soc_mj} < gpu_mj {gpu_mj}")

        ek = float(r["linf_vs_stored_kept_fp64"])
        bk = float(r["stored_kept_bound_ftz"])
        eo = float(r["linf_vs_orig_dense_fp64"])
        bt = float(r["total_bound_ftz"])
        check(0.0 < ek <= bk < 1.0, f"row {idx} kept err {ek} / bound {bk} out of range")
        check(0.0 < eo <= bt < 10.0, f"row {idx} orig err {eo} / bound {bt} out of range")

        if r["version"] == "v6_metal" and r["anchor_mode"] == "mode_b_exactpivot":
            cname = f"{r['workload']}_N{r['N']}_v6_{r['kv_mode']}"
            check(cname in cert_by_name, f"row {idx} missing cert entry {cname}")
            if cname in cert_by_name:
                ca = cert_by_name[cname]
                check(abs(prn_r - float(ca["pruned_pct"])) <= 0.02, f"row {idx} pruned_pct != cert {cname}")
                check(abs(bk - float(ca["stored_kept_bound_ftz"])) <= 1e-6, f"row {idx} kept bound != cert {cname}")
                check(abs(bt - float(ca["total_bound_ftz"])) <= 1e-4, f"row {idx} total bound != cert {cname}")
            if r["workload"] == "onesided_skewed" and int(r["N"]) == 131072:
                if r["kv_mode"] == "bf16":
                    skew_bf_sp = float(r["speedup_vs_v51_same_kv"])
                else:
                    skew_q_sp = float(r["speedup_vs_v51_same_kv"])
            if r["workload"] == "anisotropic_outlier" and int(r["N"]) == 131072:
                if r["kv_mode"] == "bf16":
                    aniso_bf_sp = float(r["speedup_vs_v51_same_kv"])
                else:
                    aniso_q_sp = float(r["speedup_vs_v51_same_kv"])

    check(
        skew_bf_sp >= 9.0 and skew_q_sp >= 8.0,
        f"expected v6 skewed speedup >=9x/8x vs v5.1, got {skew_bf_sp:.2f}x/{skew_q_sp:.2f}x",
    )
    check(
        aniso_bf_sp >= 8.0 and aniso_q_sp >= 8.0,
        f"expected v6 aniso speedup >=8x/8x vs v5.1, got {aniso_bf_sp:.2f}x/{aniso_q_sp:.2f}x",
    )

    # ---------------- Part I: kernels#58 Shared Fixture Parity Audit ----------------
    k58_path = DATA / "wdcsd_v6_shared_fixture_parity.json"
    check(k58_path.exists(), "missing data/wdcsd_v6_shared_fixture_parity.json")
    k58 = json.loads(k58_path.read_text(encoding="utf-8"))
    check(k58.get("fixture_sha256") == EXPECTED_K58_SHA256, "k58 parity json fixture_sha256 mismatch")
    check(int(k58.get("masks_matched", -1)) == 144, f"k58 masks_matched={k58.get('masks_matched')}")
    check(int(k58.get("masks_total", -1)) == 144, f"k58 masks_total={k58.get('masks_total')}")
    check(int(k58.get("audit_violations", -1)) == 0, f"k58 audit_violations={k58.get('audit_violations')}")
    check(0.0 <= float(k58.get("max_linf_vs_fp64", 1.0)) <= 1e-4, "k58 max_linf_vs_fp64 > 1e-4")
    check(k58.get("status") == "PASS", f"k58 status={k58.get('status')}")

    # ---------------- Part I: Joint Ball-Box Lagrangian Ablation Audit ----------------
    jlag_path = DATA / "wdcsd_v6_joint_lagrangian_ablation.csv"
    check(jlag_path.exists(), "missing data/wdcsd_v6_joint_lagrangian_ablation.csv")
    with jlag_path.open("r", encoding="utf-8", newline="") as f:
        jrows = list(csv.DictReader(f))
    check(len(jrows) == 8, f"expected 8 joint_lagrangian rows, got {len(jrows)}")

    jlag_p6 = 0
    jlag_by_wl: dict[str, dict[str, dict[str, str]]] = {}
    for idx, jr in enumerate(jrows, 1):
        for k, v in jr.items():
            if k in ("workload", "bound_variant"):
                continue
            check(math.isfinite(float(v)), f"jlag row {idx} non-finite {k}={v}")
        p6 = int(jr["gpuph_p6_locked"])
        jlag_p6 += p6
        check(p6 == 1, f"jlag row {idx} P6={p6}")
        check(int(jr["cert_violations"]) == 0, f"jlag row {idx} cert_violations != 0")
        ek = float(jr["linf_vs_stored_kept_fp64"])
        check(0.0 < ek <= 1e-4, f"jlag row {idx} kept err {ek} out of bounds")
        wl = jr["workload"]
        hq_j = 24 if wl == "dory_l5_real" else 32
        tot_hc_j = hq_j * 4096
        act_j = int(jr["active_clusters_total"])
        prn_j = float(jr["pruned_pct"])
        exp_prn_j = (1.0 - act_j / tot_hc_j) * 100.0
        check(abs(prn_j - exp_prn_j) <= 0.01, f"jlag row {idx} pruned_pct={prn_j} != {exp_prn_j:.3f}")
        jlag_by_wl.setdefault(wl, {})[jr["bound_variant"]] = jr

    check(len(jlag_by_wl) == 4, f"expected 4 joint_lagrangian workloads, got {len(jlag_by_wl)}")
    jlag_reductions: dict[str, float] = {}
    for wl, pair in sorted(jlag_by_wl.items()):
        check("v6_min_ball_box" in pair and "v6_joint_lagrangian" in pair, f"jlag missing pair for {wl}")
        if "v6_min_ball_box" in pair and "v6_joint_lagrangian" in pair:
            base = pair["v6_min_ball_box"]
            joint = pair["v6_joint_lagrangian"]
            b_act = int(base["active_clusters_total"])
            j_act = int(joint["active_clusters_total"])
            check(wl in v6_128k_q_act and b_act == v6_128k_q_act[wl],
                  f"jlag {wl}: base active {b_act} != cross_silicon {v6_128k_q_act.get(wl)}")
            check(j_act <= b_act, f"jlag {wl}: joint active {j_act} > base {b_act}")
            check(
                float(joint["avg_ub_slack"]) <= float(base["avg_ub_slack"]) + 1e-4,
                f"jlag {wl}: joint slack > base slack",
            )
            exp_red = (100.0 * (b_act - j_act) / b_act) if b_act > 0 else 0.0
            got_red = float(joint["survivor_reduction_pct"])
            check(abs(got_red - exp_red) <= 0.05, f"jlag {wl}: reduction pct {got_red} != {exp_red:.2f}")
            jlag_reductions[wl] = got_red

    # ---------------- Packaging & Hygiene Gates ----------------
    leak_tokens = ("/" + "Users/", "/" + "home/")
    bare_asserts = 0
    crlf_files: list[str] = []
    leak_files: list[str] = []
    binary_files: list[str] = []
    seen_files: set[str] = set()

    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        seen_files.add(rel)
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

    extra_files = sorted(seen_files - EXPECTED_STUDY_FILES)
    missing_files = sorted(EXPECTED_STUDY_FILES - seen_files)
    check(len(extra_files) == 0, f"unmanifested extra files: {extra_files}")
    check(len(missing_files) == 0, f"missing manifest files: {missing_files}")
    check(bare_asserts == 0, f"bare assert count={bare_asserts}")
    check(len(crlf_files) == 0, f"CRLF files: {crlf_files}")
    check(len(leak_files) == 0, f"host-path leak files: {leak_files}")
    check(len(binary_files) == 0, f"binary files inside study dir: {binary_files}")

    data_sha256 = {}
    for fn in (
        "wdcsd_v6_certificates.json",
        "wdcsd_v6_cross_silicon.csv",
        "wdcsd_v6_joint_lagrangian_ablation.csv",
        "wdcsd_v6_shared_fixture_parity.json",
    ):
        data_sha256[fn] = hashlib.sha256((DATA / fn).read_bytes()).hexdigest()

    report = {
        "data_sha256": data_sha256,
        "errors": errors,
        "hygiene": {
            "bare_asserts": bare_asserts,
            "binary_files": len(binary_files),
            "crlf_files": len(crlf_files),
            "extra_files": len(extra_files),
            "host_path_leaks": len(leak_files),
            "manifest_files_seen": len(seen_files),
        },
        "part_e_exact": {
            "astra_3d_slack_closed_pct": round(100.0 * slack_closed, 2),
            "astra_3d_u_hybrid": round(u_hybrid, 6),
            "astra_3d_u_jlag": round(u_jlag, 6),
            "bminmax_u16_mismatches": bminmax_mismatches,
            "bscale_one_bits_hex": f"0x{bs_one_bits:08x}",
            "cert_overflow_guard_trips": ovf_guard_trips,
            "fp32_scale_ceil_256_exact_failures": scale_ceil_fails,
            "k58_shared_fixture_sha256": recomputed_k58_sha,
            "split_half_wire_mismatches": wire_mismatches,
            "subq_ftz_witness_bound": round(subq_bound_ftz, 7),
            "subq_ftz_witness_err": round(exact_subq_out, 7),
        },
        "part_i_hardware": {
            "aniso_128k_v6_vs_v51_bf16": aniso_bf_sp,
            "aniso_128k_v6_vs_v51_i8k_i4v": aniso_q_sp,
            "cert_head_clusters": total_hc,
            "cert_heads_checked": total_heads_checked,
            "cert_heads_expected": total_heads_expected,
            "cert_suites": len(audits),
            "cert_violations": 0,
            "cross_silicon_p6_locked": p6_count,
            "cross_silicon_rows": len(rows),
            "cross_silicon_smc_fallback": smc_fb_count,
            "joint_lagrangian_p6_locked": jlag_p6,
            "joint_lagrangian_rows": len(jrows),
            "joint_lagrangian_survivor_reduction_pct": jlag_reductions,
            "k58_masks_matched": int(k58.get("masks_matched", 0)),
            "k58_masks_total": int(k58.get("masks_total", 0)),
            "skewed_128k_v6_vs_v51_bf16": skew_bf_sp,
            "skewed_128k_v6_vs_v51_i8k_i4v": skew_q_sp,
        },
        "status": "PASS" if not errors else "FAIL",
        "study": "wdcsd_v6_metal",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
