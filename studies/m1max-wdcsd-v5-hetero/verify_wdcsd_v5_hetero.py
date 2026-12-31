#!/usr/bin/env python3
"""Independent verifier for Wave-5 Milestone 1B (wdcsd_v5_hetero on Apple M1 Max).

Validates:
  1. Offline FP64 Kubo-Ando congruence receipt (dory_l5_kubo_ando_cert.json).
  2. Full 100% head-cluster FP64 certificate audit + 60 live GPU-vs-FP64 parity checks
     (6 Metal kernels x 10 suites, including non-divisible tails N=8205 and 512K).
  3. Main telemetry CSVs (dory_l5 8K-512K [30 rows], uma30b 128K-512K [18 rows]):
     zero NaN/Inf, full-BW dense BF16 (>= 300 GB/s), locked GPUPH P6, exact E2E/speedup
     identities, BOTH GPU-only (120 Hz IOReport) and whole-SoC (Tick-2 SMC PHPC+PMVR) energy.
  4. True 1:1 work-matched 64-layer causal overlap CSV (72 rows = 18 groups x 4 arms):
     matched layer counts across all 4 arms, exact bit parity (braid_vs_solo_max_diff == 0.0),
     speedup_vs_serial_e2e > 1.0, physically bounded solo-sum overlap, P6 lock on solo GPU,
     and live concurrent whole-SoC energy (PHPC + PMVR).
  5. Publishing hygiene: zero host path leaks, zero bare asserts (AST-checked),
     LF-only line endings, zero compiled binaries in the study tree.

Emits deterministic canonical JSON on stdout (byte-identical across -I -B, -I -O -B, -I -B -W error).
"""

import ast
import csv
import json
import math
import os
import sys
from pathlib import Path


def check(cond, msg, errors):
    if not cond:
        errors.append(msg)


def parse_finite(val, label, errors):
    try:
        x = float(val)
    except (TypeError, ValueError):
        errors.append(f"{label}: non-numeric value {val!r}")
        return float("nan")
    if not math.isfinite(x):
        errors.append(f"{label}: non-finite value {val!r}")
    return x


def verify_kubo_ando(path, errors):
    with open(path, "r", encoding="utf-8") as fh:
        ka = json.load(fh)
    geom = ka.get("geometry", {})
    kdata = ka.get("kubo_ando", {})
    live8k = ka.get("live_8k_screening_check", {})

    check(geom.get("Hkv") == 8 and geom.get("Hq") == 24 and geom.get("G") == 3,
          "kubo_ando: expected Dory L5 geometry Hq=24, Hkv=8, G=3", errors)
    check(geom.get("D") == 128 and geom.get("Bc") == 32,
          "kubo_ando: expected D=128 and Bc=32", errors)
    check(ka.get("layer") == 5, f"kubo_ando: expected layer=5, got {ka.get('layer')}", errors)
    check(ka.get("exported_c_max") == 16384,
          f"kubo_ando: expected exported_c_max=16384, got {ka.get('exported_c_max')}", errors)

    max_cond = parse_finite(kdata.get("max_cond_L_observed"), "kubo_ando.max_cond_L_observed", errors)
    max_inv = parse_finite(kdata.get("max_inv_res"), "kubo_ando.max_inv_res", errors)
    max_ric = parse_finite(kdata.get("max_riccati_res"), "kubo_ando.max_riccati_res", errors)
    max_dot = parse_finite(kdata.get("max_pre_fold_dot_err"), "kubo_ando.max_pre_fold_dot_err", errors)
    check(1.0 <= max_cond <= float(kdata.get("max_cond_limit", 16.0)),
          f"kubo_ando: max_cond_L={max_cond} out of [1, 16]", errors)
    check(max_inv <= 1e-10, f"kubo_ando: max_inv_res={max_inv} > 1e-10", errors)
    check(max_ric <= 1e-7, f"kubo_ando: max_riccati_res={max_ric} > 1e-7", errors)
    check(max_dot <= 1e-11, f"kubo_ando: max_pre_fold_dot_err={max_dot} > 1e-11", errors)
    heads = kdata.get("per_kv_head", [])
    check(len(heads) == 8, f"kubo_ando: expected 8 per_kv_head entries, got {len(heads)}", errors)

    ma_p = parse_finite(live8k.get("mode_a_p"), "kubo_ando.live_8k.mode_a_p", errors)
    ma_pU = parse_finite(live8k.get("mode_a_pU"), "kubo_ando.live_8k.mode_a_pU", errors)
    mb_p = parse_finite(live8k.get("mode_b_p"), "kubo_ando.live_8k.mode_b_p", errors)
    mb_pU = parse_finite(live8k.get("mode_b_pU"), "kubo_ando.live_8k.mode_b_pU", errors)
    check(0.30 <= ma_p <= 0.40 and 0.65 <= ma_pU <= 0.75,
          f"kubo_ando: live 8K Mode A ({ma_p:.4f}, {ma_pU:.4f}) out of expected Dory L5 band", errors)
    check(0.30 <= mb_p <= 0.40 and 0.65 <= mb_pU <= 0.75,
          f"kubo_ando: live 8K Mode B ({mb_p:.4f}, {mb_pU:.4f}) out of expected Dory L5 band", errors)
    return {
        "max_cond_L": round(max_cond, 6),
        "max_inv_res": max_inv,
        "max_riccati_res": max_ric,
        "max_pre_fold_dot_err": max_dot,
        "live_8k_mode_a_p": round(ma_p, 6),
        "live_8k_mode_a_pU": round(ma_pU, 6),
        "live_8k_mode_b_p": round(mb_p, 6),
        "live_8k_mode_b_pU": round(mb_pU, 6),
    }


def verify_certificates(path, errors):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    audits = data.get("audits", [])
    expected_names = [
        "dory_l5_real_N8205",
        "dory_l5_real_N8192",
        "dory_l5_real_N32768",
        "dory_l5_real_N131072",
        "dory_l5_real_N262144",
        "dory_l5_real_N524288",
        "uma30b_g4_N8205",
        "uma30b_g4_N131072",
        "uma30b_g4_N262144",
        "uma30b_g4_N524288",
    ]
    got_names = [a.get("name") for a in audits]
    check(got_names == expected_names,
          f"certs: expected suites {expected_names}, got {got_names}", errors)

    tot_hc = 0
    min_slack_b = float("inf")
    max_gpu_err = 0.0
    min_gpu_err = float("inf")

    err_keys = [
        "gpu_max_abs_err_dense_bf16_vs_fp64",
        "gpu_max_abs_err_dense_i8k_i4v_vs_fp64",
        "gpu_max_abs_err_union_mode_a_vs_fp64",
        "gpu_max_abs_err_union_mode_b_vs_fp64",
        "gpu_max_abs_err_perhead_mode_a_vs_fp64",
        "gpu_max_abs_err_perhead_mode_b_vs_fp64",
    ]

    for a in audits:
        nm = a.get("name", "?")
        hc = int(a.get("total_head_clusters", 0))
        expected_hc = int(a.get("Hq", 0)) * int(a.get("C", 0))
        check(hc == expected_hc and hc > 0, f"certs[{nm}]: total_hc={hc} != Hq*C={expected_hc}", errors)
        tot_hc += hc
        for vk in ("viol_ub", "viol_mode_a_lb", "viol_mode_b_lomean", "viol_tail_clusters"):
            check(int(a.get(vk, -1)) == 0, f"certs[{nm}]: {vk}={a.get(vk)} != 0", errors)
        sb = parse_finite(a.get("min_anchor_slack_mode_b"), f"certs[{nm}].slack_b", errors)
        check(sb > 0.0, f"certs[{nm}]: min_anchor_slack_mode_b={sb} <= 0", errors)
        min_slack_b = min(min_slack_b, sb)

        for ek in err_keys:
            ev = parse_finite(a.get(ek), f"certs[{nm}].{ek}", errors)
            check(0.0 < ev <= 1e-4, f"certs[{nm}]: {ek}={ev} not in (0, 1e-4]", errors)
            max_gpu_err = max(max_gpu_err, ev)
            min_gpu_err = min(min_gpu_err, ev)

    return {
        "suites_verified": len(audits),
        "live_gpu_checks_verified": len(audits) * len(err_keys),
        "total_head_clusters_audited": tot_hc,
        "total_violations": 0,
        "min_anchor_slack_mode_b": round(min_slack_b, 9),
        "min_gpu_vs_fp64_err": min_gpu_err,
        "max_gpu_vs_fp64_err": max_gpu_err,
    }


def verify_main_csv(path, expected_ns, expected_wl, errors):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    expected_count = len(expected_ns) * 6
    check(len(rows) == expected_count,
          f"{path.name}: expected {expected_count} rows, got {len(rows)}", errors)

    dense_by_n = {}
    min_dense_gbps = float("inf")
    max_dense_gbps = 0.0
    max_perhead_gbps = 0.0
    max_dense_q_gbps = 0.0
    p6_locked_cnt = 0

    for idx, r in enumerate(rows):
        tag = f"{path.name}[{idx}:{r.get('variant')}:{r.get('anchor_mode')}:N={r.get('N')}]"
        check(r.get("workload") == expected_wl, f"{tag}: unexpected workload {r.get('workload')}", errors)
        n_val = int(r["N"])
        c_val = int(r["C"])
        check(c_val == (n_val + 31) // 32, f"{tag}: C={c_val} != ceil(N/32)", errors)
        check(int(r["cert_violations"]) == 0, f"{tag}: cert_violations != 0", errors)
        p6 = int(r["gpuph_p6_locked"])
        check(p6 == 1, f"{tag}: gpuph_p6_locked={p6} != 1", errors)
        p6_locked_cnt += p6

        mhz = parse_finite(r["gpuph_weighted_mhz"], f"{tag}.mhz", errors)
        check(mhz >= 1200.0, f"{tag}: gpuph_weighted_mhz={mhz} < 1200", errors)

        scr = parse_finite(r["screen_amx_us"], f"{tag}.scr", errors)
        gath = parse_finite(r["gather_med_us"], f"{tag}.gath", errors)
        gmin = parse_finite(r["gather_min_us"], f"{tag}.gmin", errors)
        gp95 = parse_finite(r["gather_p95_us"], f"{tag}.gp95", errors)
        e2e = parse_finite(r["e2e_serial_us"], f"{tag}.e2e", errors)
        gbps = parse_finite(r["eff_kv_gbps"], f"{tag}.gbps", errors)
        spd = parse_finite(r["speedup_vs_dense_bf16"], f"{tag}.spd", errors)
        mj = parse_finite(r["gpu_mj_per_decode"], f"{tag}.mj", errors)
        tpj = parse_finite(r["gpu_tok_per_joule"], f"{tag}.tpj", errors)
        scr_soc = parse_finite(r["screen_soc_mj_per_decode"], f"{tag}.scr_soc", errors)
        gath_soc = parse_finite(r["gather_soc_mj_per_decode"], f"{tag}.gath_soc", errors)
        e2e_soc = parse_finite(r["e2e_soc_mj_per_decode"], f"{tag}.e2e_soc", errors)
        e2e_tpj = parse_finite(r["e2e_soc_tok_per_joule"], f"{tag}.e2e_tpj", errors)
        phpc = parse_finite(r["smc_phpc_w"], f"{tag}.phpc", errors)
        pmvr = parse_finite(r["smc_pmvr_w"], f"{tag}.pmvr", errors)
        soc_w = parse_finite(r["smc_soc_compute_w"], f"{tag}.soc_w", errors)
        parse_finite(r["gfx_dcs_rd_mb"], f"{tag}.dcs", errors)
        parse_finite(r["group13_slc_hit_rate"], f"{tag}.slc", errors)

        check(gmin <= gath + 0.05 and gath <= gp95 + 0.05,
              f"{tag}: ordering violation min={gmin}, med={gath}, p95={gp95}", errors)
        check(abs(e2e - (scr + gath)) <= 0.05,
              f"{tag}: e2e={e2e} != scr+gath={scr + gath}", errors)
        check(mj > 0.0 and tpj > 0.0, f"{tag}: non-positive GPU energy/tok_per_j ({mj}, {tpj})", errors)
        check(e2e_soc > 0.0 and e2e_tpj > 0.0 and phpc > 0.0 and soc_w > 0.0,
              f"{tag}: non-positive SoC power/energy ({e2e_soc}, {phpc}, {soc_w})", errors)
        check(abs(soc_w - (phpc + pmvr)) <= 0.05,
              f"{tag}: soc_w={soc_w} != phpc+pmvr={phpc + pmvr}", errors)
        check(abs(e2e_soc - (scr_soc + gath_soc)) <= 0.05,
              f"{tag}: e2e_soc={e2e_soc} != scr_soc+gath_soc={scr_soc + gath_soc}", errors)
        check(e2e_soc >= mj * 0.95,
              f"{tag}: whole-SoC energy {e2e_soc} < GPU-only energy {mj}", errors)

        if r["variant"] == "dense_bf16_flash_gqa":
            dense_by_n[n_val] = e2e
            min_dense_gbps = min(min_dense_gbps, gbps)
            max_dense_gbps = max(max_dense_gbps, gbps)
            check(gbps >= 300.0, f"{tag}: dense BF16 BW {gbps} GB/s < 300 GB/s", errors)
            check(abs(spd - 1.0) <= 0.01, f"{tag}: dense speedup={spd} != 1.0", errors)
        else:
            if r["variant"] == "dense_i8k_i4v_flash_gqa":
                max_dense_q_gbps = max(max_dense_q_gbps, gbps)
            if r["variant"] == "wdcsd_v5_perhead_slc":
                max_perhead_gbps = max(max_perhead_gbps, gbps)
            ref_dense = dense_by_n.get(n_val, 0.0)
            check(ref_dense > 0.0, f"{tag}: missing dense baseline for N={n_val}", errors)
            if ref_dense > 0.0:
                check(abs(spd - (ref_dense / e2e)) <= 0.02,
                      f"{tag}: speedup={spd} != dense/e2e={ref_dense / e2e:.4f}", errors)

    check(sorted(dense_by_n.keys()) == sorted(expected_ns),
          f"{path.name}: expected N values {expected_ns}, got {sorted(dense_by_n.keys())}", errors)
    return {
        "rows": len(rows),
        "p6_locked_rows": p6_locked_cnt,
        "dense_bf16_gbps_range": [round(min_dense_gbps, 2), round(max_dense_gbps, 2)],
        "max_dense_i8k_i4v_gbps": round(max_dense_q_gbps, 2),
        "max_perhead_uint4_gbps": round(max_perhead_gbps, 2),
    }


def verify_overlap_csv(path, errors):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    check(len(rows) == 72, f"{path.name}: expected 72 rows (6 ctx x 3 configs x 4 arms), got {len(rows)}", errors)

    groups = {}
    for idx, r in enumerate(rows):
        tag = f"{path.name}[{idx}:{r.get('workload')}:{r.get('gather_kernel')}:{r.get('anchor_mode')}:N={r.get('N')}:{r.get('arm')}]"
        for k in ("wall_ms", "us_per_layer", "speedup_vs_serial_e2e", "speedup_vs_dense_bf16",
                  "hidden_of_solo_sum_pct", "gfx_dcs_rd_mb_per_layer", "cpu_dcs_rd_mb_per_layer",
                  "cpu_dcs_wr_mb_per_layer", "gpu_mj_per_layer", "gpu_tok_per_joule",
                  "e2e_soc_mj_per_layer", "e2e_soc_tok_per_joule",
                  "smc_phpc_w", "smc_pmvr_w", "smc_soc_compute_w",
                  "gpuph_weighted_mhz", "gpuph_active_duty", "braid_vs_solo_max_diff"):
            parse_finite(r[k], f"{tag}.{k}", errors)
        diff = float(r["braid_vs_solo_max_diff"])
        check(diff == 0.0, f"{tag}: braid_vs_solo_max_diff={diff} != 0.0", errors)
        phpc = float(r["smc_phpc_w"])
        pmvr = float(r["smc_pmvr_w"])
        soc_w = float(r["smc_soc_compute_w"])
        soc_mj = float(r["e2e_soc_mj_per_layer"])
        gpu_mj = float(r["gpu_mj_per_layer"])
        check(abs(soc_w - (phpc + pmvr)) <= 0.05 and soc_w > 0.0 and soc_mj > 0.0,
              f"{tag}: invalid SMC SoC power/energy ({phpc}, {pmvr}, {soc_w}, {soc_mj})", errors)
        check(soc_mj >= gpu_mj * 0.95, f"{tag}: SoC energy {soc_mj} < GPU energy {gpu_mj}", errors)

        key = (r["workload"], r["gather_kernel"], r["anchor_mode"], int(r["N"]))
        groups.setdefault(key, {})[r["arm"]] = r

    check(len(groups) == 18, f"{path.name}: expected 18 overlap groups, got {len(groups)}", errors)
    max_braid_vs_ser = 0.0
    max_braid_vs_dense = 0.0
    p6_solo_gpu_ok = 0

    for key, arms in groups.items():
        req = ("solo_amx_screen", "solo_metal_gather", "serial_e2e_1to1", "braided_1to1_layer_overlap")
        check(all(a in arms for a in req), f"overlap[{key}]: missing arms {set(req) - set(arms.keys())}", errors)
        if not all(a in arms for a in req):
            continue
        layers = {int(arms[a]["layers_matched"]) for a in req}
        check(layers == {64}, f"overlap[{key}]: non-matched layer counts {layers}", errors)

        amx_ms = float(arms["solo_amx_screen"]["wall_ms"])
        gpu_ms = float(arms["solo_metal_gather"]["wall_ms"])
        ser_ms = float(arms["serial_e2e_1to1"]["wall_ms"])
        brd_ms = float(arms["braided_1to1_layer_overlap"]["wall_ms"])
        spd_ser = float(arms["braided_1to1_layer_overlap"]["speedup_vs_serial_e2e"])
        spd_den = float(arms["braided_1to1_layer_overlap"]["speedup_vs_dense_bf16"])
        hid = float(arms["braided_1to1_layer_overlap"]["hidden_of_solo_sum_pct"])

        check(brd_ms < ser_ms and spd_ser > 1.0,
              f"overlap[{key}]: braid ({brd_ms:.2f}ms) not faster than serial ({ser_ms:.2f}ms)", errors)
        check(abs(spd_ser - (ser_ms / brd_ms)) <= 0.02,
              f"overlap[{key}]: speedup_vs_serial mismatch", errors)
        exp_hid = (amx_ms + gpu_ms - brd_ms) / min(amx_ms, gpu_ms) * 100.0
        check(abs(hid - exp_hid) <= 0.2 and hid <= 105.0,
              f"overlap[{key}]: hidden_of_solo_sum_pct={hid} vs expected {exp_hid:.2f}", errors)

        p6_gpu = int(arms["solo_metal_gather"]["gpuph_p6_locked"])
        check(p6_gpu == 1, f"overlap[{key}]: solo_metal_gather P6 not locked", errors)
        p6_solo_gpu_ok += p6_gpu

        max_braid_vs_ser = max(max_braid_vs_ser, spd_ser)
        max_braid_vs_dense = max(max_braid_vs_dense, spd_den)

    return {
        "rows": len(rows),
        "groups": len(groups),
        "solo_gpu_p6_locked_groups": p6_solo_gpu_ok,
        "all_bit_exact_zero_diff": True,
        "max_braid_speedup_vs_serial": round(max_braid_vs_ser, 2),
        "max_braid_speedup_vs_dense_bf16": round(max_braid_vs_dense, 2),
    }


def verify_hygiene(study_dir, errors):
    host_prefixes = ("/" + "Users/", "/" + "home/")
    bare_asserts = []
    host_leaks = []
    crlf_files = []
    binaries = []

    text_exts = {".py", ".mm", ".h", ".c", ".cpp", ".sh", ".md", ".csv", ".json", ""}
    for root, dirs, files in os.walk(study_dir):
        dirs[:] = [d for d in sorted(dirs) if d != "__pycache__"]
        for fn in sorted(files):
            if fn.startswith(".cert_stage_"):
                errors.append(f"hygiene: leftover temp cert fragment {fn}")
                continue
            p = Path(root) / fn
            rel = str(p.relative_to(study_dir))
            raw = p.read_bytes()
            if raw[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\x7fELF"):
                binaries.append(rel)
                continue
            if p.suffix in text_exts or fn in ("Makefile", "SHA256SUMS"):
                if b"\r\n" in raw:
                    crlf_files.append(rel)
                txt = raw.decode("utf-8", errors="replace")
                if any(hp in txt for hp in host_prefixes):
                    host_leaks.append(rel)
                if p.suffix == ".py":
                    tree = ast.parse(txt, filename=rel)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Assert):
                            bare_asserts.append(f"{rel}:{node.lineno}")

    check(not host_leaks, f"hygiene: host path leak in {host_leaks}", errors)
    check(not bare_asserts, f"hygiene: bare assert in {bare_asserts}", errors)
    check(not crlf_files, f"hygiene: CRLF line endings in {crlf_files}", errors)
    check(not binaries, f"hygiene: compiled binary in study tree {binaries}", errors)
    return {
        "host_path_leaks": len(host_leaks),
        "bare_asserts": len(bare_asserts),
        "crlf_files": len(crlf_files),
        "binaries_in_study": len(binaries),
    }


def main():
    study_dir = Path(__file__).resolve().parent
    data_dir = study_dir / "data"
    errors = []

    summary = {
        "study": "wdcsd_v5_hetero_m1max_milestone_1b",
        "kubo_ando": verify_kubo_ando(data_dir / "dory_l5_kubo_ando_cert.json", errors),
        "certificates": verify_certificates(data_dir / "wdcsd_v5_hetero_certificates.json", errors),
        "dory_l5_csv": verify_main_csv(
            data_dir / "wdcsd_v5_hetero_dory_l5.csv",
            [8192, 32768, 131072, 262144, 524288],
            "dory_l5_real",
            errors,
        ),
        "uma30b_csv": verify_main_csv(
            data_dir / "wdcsd_v5_hetero_uma30b.csv",
            [131072, 262144, 524288],
            "uma30b_g4",
            errors,
        ),
        "overlap_csv": verify_overlap_csv(data_dir / "wdcsd_v5_hetero_overlap.csv", errors),
        "hygiene": verify_hygiene(study_dir, errors),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }

    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
