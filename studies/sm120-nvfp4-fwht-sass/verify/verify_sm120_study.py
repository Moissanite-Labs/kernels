#!/usr/bin/env python3
"""Offline verifier for the Blackwell sm_120 NVFP4 + FWHT & Compiler SASS/FMA study.

Pure Python standard library (plus host gcc for re-running the standalone C11 exact oracle).
Zero bare `assert` statements; fails closed with explicit diagnostics under `-I -B`,
`-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums(receipts_dir: Path) -> dict[str, int]:
    sums_path = receipts_dir / "SHA256SUMS"
    check(sums_path.is_file(), f"Missing {sums_path}")
    listed: dict[str, str] = {}
    for line_no, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        check(len(parts) == 2, f"Malformed SHA256SUMS line {line_no}: {line!r}")
        digest, fname = parts
        check(re.fullmatch(r"[0-9a-f]{64}", digest) is not None, f"Bad digest at line {line_no}")
        check(fname not in listed, f"Duplicate SHA256SUMS entry: {fname}")
        listed[fname] = digest

    actual_files = {p.name for p in receipts_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"}
    missing_from_sums = sorted(actual_files - set(listed.keys()))
    missing_on_disk = sorted(set(listed.keys()) - actual_files)
    check(not missing_from_sums, f"Unlisted files in receipts/: {missing_from_sums}")
    check(not missing_on_disk, f"Files listed in SHA256SUMS missing on disk: {missing_on_disk}")
    check(len(listed) >= 18, f"Expected >= 18 receipt files, got {len(listed)}")

    for fname, expected in sorted(listed.items()):
        got = sha256_file(receipts_dir / fname)
        check(got == expected, f"SHA-256 mismatch for {fname}: expected {expected}, got {got}")

    return {"verified_files": len(listed)}


def fwht_exact_unscaled(vec: list[Fraction]) -> list[Fraction]:
    n = len(vec)
    out = list(vec)
    step = 1
    while step < n:
        for i in range(0, n, step * 2):
            for j in range(step):
                a = out[i + j]
                b = out[i + j + step]
                out[i + j] = a + b
                out[i + j + step] = a - b
        step *= 2
    return out


def e2m1_rne_exact(x: Fraction) -> Fraction:
    sign = -1 if x < 0 else 1
    ax = abs(x)
    if ax <= Fraction(1, 4):
        mag = Fraction(0)
    elif ax < Fraction(3, 4):
        mag = Fraction(1, 2)
    elif ax <= Fraction(5, 4):
        mag = Fraction(1)
    elif ax < Fraction(7, 4):
        mag = Fraction(3, 2)
    elif ax <= Fraction(5, 2):
        mag = Fraction(2)
    elif ax < Fraction(7, 2):
        mag = Fraction(3)
    elif ax <= Fraction(5):
        mag = Fraction(4)
    else:
        mag = Fraction(6)
    return sign * mag


def verify_exact_algebra() -> dict[str, int]:
    # 1. Exact Q-orthogonality: H_16^2 = 16*I_16 and H_64^2 = 64*I_64
    for n in (16, 64):
        for k in range(n):
            basis = [Fraction(1 if i == k else 0) for i in range(n)]
            back = fwht_exact_unscaled(fwht_exact_unscaled(basis))
            for i in range(n):
                expected = Fraction(n if i == k else 0)
                check(back[i] == expected, f"H_{n}^2 failed at ({k},{i}): {back[i]} != {expected}")

    # 2. Exact post-DC-zero mean-centring identity over Q:
    #    For H_n = (1/sqrt(n)) * W_n, (W_n x)_0 = n * mu and (W_n (x - mu*1))_m = (W_n x)_m for m >= 1.
    for n in (16, 64):
        vec = [Fraction((7 * i * i - 13 * i + 29) % 41 - 11, 3) + Fraction(17, 2) for i in range(n)]
        mu = sum(vec) / Fraction(n)
        w_raw = fwht_exact_unscaled(vec)
        w_mc = fwht_exact_unscaled([v - mu for v in vec])
        check(w_raw[0] == n * mu, f"DC identity failed for n={n}: {w_raw[0]} != {n * mu}")
        check(w_mc[0] == 0, f"Centred DC bin non-zero for n={n}: {w_mc[0]}")
        for m in range(1, n):
            check(w_mc[m] == w_raw[m], f"AC bin {m} mismatch for n={n}: {w_mc[m]} != {w_raw[m]}")

    # 3. Extremal Wilkinson tube contraction on spike + DC:
    #    1-sparse spike e_0 has Phi_16^2 = 16 -> H_16(e_0) has Phi_16^2 = 1.
    e0 = [Fraction(1 if i == 0 else 0) for i in range(16)]
    w_e0 = fwht_exact_unscaled(e0)
    phi_sq_before = Fraction(16) * max(v * v for v in e0) / sum(v * v for v in e0)
    phi_sq_after = Fraction(16) * max(v * v for v in w_e0) / sum(v * v for v in w_e0)
    check(phi_sq_before == 16 and phi_sq_after == 1, "Extremal spike Phi_16 contraction failed")

    # 4. E2M1 exact tie-to-even boundaries
    ties = [
        (Fraction(1, 4), Fraction(0)),
        (Fraction(3, 4), Fraction(1)),
        (Fraction(5, 4), Fraction(1)),
        (Fraction(7, 4), Fraction(2)),
        (Fraction(5, 2), Fraction(2)),
        (Fraction(7, 2), Fraction(4)),
        (Fraction(5, 1), Fraction(4)),
        (Fraction(7, 1), Fraction(6)),
    ]
    for inp, exp in ties:
        check(e2m1_rne_exact(inp) == exp, f"E2M1 RNE mismatch on {inp}")
        check(e2m1_rne_exact(-inp) == -exp, f"E2M1 RNE mismatch on {-inp}")

    return {"orthogonality_dims_checked": 2, "e2m1_ties_checked": len(ties) * 2}


def verify_ncu_and_sass(receipts_dir: Path) -> dict[str, int]:
    arch = (receipts_dir / "arch_selected.txt").read_text(encoding="utf-8").strip()
    check("sm_120" in arch, f"Expected Blackwell sm_120 target, got: {arch!r}")

    probe_txt = (receipts_dir / "probe_fp4_run.txt").read_text(encoding="utf-8").strip()
    check("HAS_CUDA_FP4_H=1" in probe_txt and "MISMATCHES=0" in probe_txt, f"FP4 probe failed: {probe_txt!r}")

    ncu_status = (receipts_dir / "ncu_status.txt").read_text(encoding="utf-8")
    check("NCU_RAW_RC=0" in ncu_status and "NCU_DET_RC=0" in ncu_status, f"Unexpected ncu_status: {ncu_status!r}")

    ncu = json.loads((receipts_dir / "ncu_summary.json").read_text(encoding="utf-8"))
    raw = ncu.get("raw_metrics", [])
    check(len(raw) == 11, f"Expected 11 ncu-profiled kernels, got {len(raw)}")

    quant_names = {
        "k_nvfp4_quant_plain",
        "k_nvfp4_quant_fwht16_uncentered",
        "k_nvfp4_quant_fwht16_mc_pre",
        "k_nvfp4_quant_fwht16_mc_fused",
        "k_nvfp4_quant_fwht64_mc_fused",
    }
    seen_quant: set[str] = set()
    for entry in raw:
        kname = entry["kernel_name"].split("(")[0]
        m = entry["metrics"]
        ldl = m["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"]["value"]
        stl = m["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]["value"]
        check(ldl == 0.0 and stl == 0.0, f"Register spill detected in {kname}: LDL={ldl}, STL={stl}")
        if kname in quant_names:
            seen_quant.add(kname)
            regs = m["launch__registers_per_thread"]["value"]
            smem = m["launch__shared_mem_per_block_static"]["value"]
            occ = m["sm__warps_active.avg.pct_of_peak_sustained_active"]["value"]
            dram = m["dram__throughput.avg.pct_of_peak_sustained_elapsed"]["value"]
            check(regs <= 18.0, f"{kname} registers {regs} > 18")
            check(smem == 0.0, f"{kname} static shared mem {smem} != 0")
            check(occ >= 80.0, f"{kname} occupancy {occ}% < 80%")
            check(dram >= 90.0, f"{kname} DRAM SOL {dram}% < 90%")
    check(seen_quant == quant_names, f"Missing quantizer kernels in ncu_summary: {quant_names - seen_quant}")

    # SASS contract verification
    sass = json.loads((receipts_dir / "sass_summary.json").read_text(encoding="utf-8"))
    wit_txt = (receipts_dir / "sass_witnesses.txt").read_text(encoding="utf-8")
    check("EF_CUDA_SM120" in wit_txt, "Missing EF_CUDA_SM120 headerflag in sass_witnesses.txt")
    check("F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C" in wit_txt, "Missing native sm_120 FP4 pack SASS opcode")
    check("F2FP.F16.E2M1.UNPACK_B" in wit_txt, "Missing native sm_120 FP4 unpack SASS opcode")
    check("SHFL.BFLY" in wit_txt, "Missing SHFL.BFLY warp-shuffle SASS opcode")

    bench_sass = sass["sass_nvfp4_fwht_bench.txt"]
    for fn, d in bench_sass.items():
        check(
            d["local_load_spills_LDL"] == 0 and d["local_store_spills_STL"] == 0,
            f"SASS spill opcode in {fn}: LDL={d['local_load_spills_LDL']}, STL={d['local_store_spills_STL']}",
        )

    def find_fn(table: dict, substr: str) -> dict:
        matches = [v for k, v in table.items() if substr in k]
        check(len(matches) == 1, f"Expected unique match for {substr}, found {len(matches)}")
        return matches[0]

    q_plain = find_fn(bench_sass, "k_nvfp4_quant_plain")
    q_fw16_u = find_fn(bench_sass, "k_nvfp4_quant_fwht16_uncentered")
    q_fw16_pre = find_fn(bench_sass, "k_nvfp4_quant_fwht16_mc_pre")
    q_fw16_fus = find_fn(bench_sass, "k_nvfp4_quant_fwht16_mc_fused")
    q_fw64_fus = find_fn(bench_sass, "k_nvfp4_quant_fwht64_mc_fused")
    check(q_plain["SHFL_ops"] == 3, f"Expected 3 SHFL in plain quant, got {q_plain['SHFL_ops']}")
    check(q_fw16_u["SHFL_ops"] == 9, f"Expected 9 SHFL in fwht16_uncentered, got {q_fw16_u['SHFL_ops']}")
    check(q_fw16_fus["SHFL_ops"] == 9, f"Expected 9 SHFL in fwht16_mc_fused (0 extra shuffles), got {q_fw16_fus['SHFL_ops']}")
    check(q_fw16_pre["SHFL_ops"] == 12, f"Expected 12 SHFL in fwht16_mc_pre, got {q_fw16_pre['SHFL_ops']}")
    check(q_fw64_fus["SHFL_ops"] == 13, f"Expected 13 SHFL in fwht64_mc_fused, got {q_fw64_fus['SHFL_ops']}")

    # Compiler differential SASS proofs
    s_strict = sass["sass_diff_strict_nofma.txt"]
    s_fma = sass["sass_diff_default_fma.txt"]
    s_fast = sass["sass_diff_fastmath.txt"]

    sch32_st = find_fn(s_strict, "k_schur_fp32")
    sch32_fm = find_fn(s_fma, "k_schur_fp32")
    check(sch32_st["FMUL_ops"] == 2 and sch32_st["FADD_ops"] == 1 and sch32_st["FFMA_ops"] == 0, "k_schur_fp32 strict SASS mismatch")
    check(sch32_fm["FMUL_ops"] == 1 and sch32_fm["FFMA_ops"] == 1 and sch32_fm["FADD_ops"] == 0, "k_schur_fp32 FMA SASS mismatch")

    sch64_st = find_fn(s_strict, "k_schur_fp64")
    sch64_fm = find_fn(s_fma, "k_schur_fp64")
    check(sch64_st["DMUL_ops"] == 2 and sch64_st["DADD_ops"] == 1 and sch64_st["DFMA_ops"] == 0, "k_schur_fp64 strict SASS mismatch")
    check(sch64_fm["DMUL_ops"] == 1 and sch64_fm["DFMA_ops"] == 1 and sch64_fm["DADD_ops"] == 0, "k_schur_fp64 FMA SASS mismatch")

    dot_st = find_fn(s_strict, "k_dot_margin_fp32")
    dot_fm = find_fn(s_fma, "k_dot_margin_fp32")
    check(dot_st["FFMA_ops"] == 0 and dot_st["FMUL_ops"] == 32, "k_dot_margin_fp32 strict SASS mismatch")
    check(dot_fm["FFMA_ops"] == 32 and dot_fm["FMUL_ops"] == 0, "k_dot_margin_fp32 FMA SASS mismatch")

    orb_st = find_fn(s_strict, "k_orbital_fp32")
    orb_fast = find_fn(s_fast, "k_orbital_fp32")
    check(orb_st["total_instructions"] >= 90 and orb_fast["total_instructions"] <= 40, "k_orbital_fp32 fastmath SASS collapse mismatch")
    check(orb_fast["MUFU_ops"] == 1 and "MUFU.RCP" in wit_txt and "FFMA.FTZ" in wit_txt, "Missing MUFU.RCP / FFMA.FTZ fastmath witness")

    return {"ncu_kernels": len(raw), "quantizers_verified": len(seen_quant)}


def verify_accuracy_bench_energy(receipts_dir: Path) -> dict[str, object]:
    acc = json.loads((receipts_dir / "accuracy_results.json").read_text(encoding="utf-8"))
    bench = json.loads((receipts_dir / "bench_results.json").read_text(encoding="utf-8"))
    energy = json.loads((receipts_dir / "energy_per_kernel.json").read_text(encoding="utf-8"))
    nvml = json.loads((receipts_dir / "nvml_summary.json").read_text(encoding="utf-8"))

    check(acc["fp4_hw_codec_mismatches"] == 0 and acc["fp8_hw_codec_mismatches"] == 0, "Accuracy codec mismatch")
    check(bench["fp4_hw_codec_mismatches"] == 0 and bench["fp8_hw_codec_mismatches"] == 0, "Bench codec mismatch")

    expected_dists = {
        "gaussian_null",
        "laplace_heavy",
        "student_t3_heavy",
        "powerlaw_pareto_signed",
        "attention_sink_spike",
        "attention_sink_dc_biased",
        "multi_outlier_llm_real",
    }
    dists = acc["distributions"]
    check(set(dists.keys()) == expected_dists, f"Unexpected distribution set: {set(dists.keys())}")

    for dname, ddata in dists.items():
        # Check Phi_16 bounds in [1, 4]
        for k, ps in ddata["phi16"].items():
            check(1.0 <= ps["mean"] <= 4.0001 and 1.0 <= ps["max"] <= 4.0001, f"Phi_16 out of [1,4] for {dname}.{k}")
        # Check Wilkinson RMS tube stratification: inside flip rate >= 3x outside flip rate
        for method in ("plain_nvfp4", "fwht16_uncentered", "fwht16_mc_fused", "fwht64_mc_fused"):
            lm = ddata["gemm_logits"][method]
            check(lm["inside_rms_tube_rows"] > 0 and lm["outside_rms_tube_rows"] > 0, f"Empty RMS tube split in {dname}.{method}")
            check(
                lm["inside_rms_tube_rows"] + lm["outside_rms_tube_rows"] == lm["total_rows"],
                f"RMS tube row count mismatch in {dname}.{method}",
            )
            check(
                lm["inside_rms_tube_flip_rate"] >= 3.0 * lm["outside_rms_tube_flip_rate"],
                f"Wilkinson RMS tube concentration failed in {dname}.{method}",
            )

    # Heavy-tailed & realistic multi-outlier assertions
    for dname in ("laplace_heavy", "student_t3_heavy", "powerlaw_pareto_signed", "attention_sink_spike", "attention_sink_dc_biased", "multi_outlier_llm_real"):
        p = dists[dname]["phi16"]
        check(p["fwht16_mc"]["mean"] < p["raw"]["mean"], f"Expected fwht16_mc to contract Phi_16 on {dname}")

    # Realistic multi-outlier LLM distribution: uncentered worsens Phi_16; mean-centred wins on all 4 metrics
    mo = dists["multi_outlier_llm_real"]
    check(mo["phi16"]["fwht16_uncentered"]["mean"] > mo["phi16"]["raw"]["mean"], "Expected uncentered FWHT to inflate Phi_16 under DC bias")
    check(mo["phi16"]["fwht16_mc"]["mean"] < mo["phi16"]["raw"]["mean"], "Expected centred FWHT16 to contract Phi_16 on multi_outlier_llm_real")
    check(mo["reconstruction"]["fwht16_mc_fused"]["rel_l2"] < mo["reconstruction"]["plain_nvfp4"]["rel_l2"], "Expected centred FWHT16 to lower recon rel_l2")
    check(mo["gemm_logits"]["fwht16_mc_fused"]["rel_l2"] < mo["gemm_logits"]["plain_nvfp4"]["rel_l2"], "Expected centred FWHT16 to lower logit rel_l2")
    check(mo["gemm_logits"]["fwht16_mc_fused"]["argmax_flips"] < mo["gemm_logits"]["plain_nvfp4"]["argmax_flips"], "Expected centred FWHT16 to cut argmax flips")

    # Honest obstruction check on pure 1-sparse attention_sink_spike (E2M1 logarithmic [4,6] gap)
    sp = dists["attention_sink_spike"]
    check(sp["phi16"]["fwht16_mc"]["mean"] < 1.35 and sp["phi16"]["raw"]["mean"] > 3.9, "Expected >3x Phi_16 drop on 1-sparse spike")
    check(
        sp["reconstruction"]["fwht16_mc_fused"]["rel_l2"] > sp["reconstruction"]["plain_nvfp4"]["rel_l2"],
        "Expected 1-sparse E2M1 logarithmic-grid obstruction to hold honestly in receipt",
    )

    # Bench & NVML energy consistency + mandatory disclaimer
    for obj_name, obj in (("nvml_summary.json", nvml), ("energy_per_kernel.json", energy)):
        disc = obj.get("energy_disclaimer", "")
        check(
            isinstance(disc, str) and "NVML" in disc and "board-level" in disc.lower() and "Landauer" in disc,
            f"Missing or incomplete energy_disclaimer in {obj_name}",
        )

    ov = nvml["overall"]
    check(ov["samples"] >= 400 and 9.0 <= ov["sampling_hz_actual"] <= 11.0, f"Unexpected NVML sampling stats: {ov}")
    check(ov["energy_wh_run"] > 0.0 and ov["nvml_avg_power_w"] > 50.0, f"Invalid NVML overall power/energy: {ov}")

    ek = energy["kernels"]
    bk = bench["kernels"]
    for qk in ("quant_plain", "quant_fwht16_uncentered", "quant_fwht16_mc_pre", "quant_fwht16_mc_fused", "quant_fwht64_mc_fused"):
        check(ek[qk]["nvml_samples"] >= 20, f"Too few NVML samples for {qk}: {ek[qk]['nvml_samples']}")
        check(155.0 <= ek[qk]["nvml_avg_power_w"] <= 170.0, f"Non-steady-state power for {qk}: {ek[qk]['nvml_avg_power_w']}")
        check(abs(ek[qk]["ms_per_call"] - bk[qk]["ms"]) < 1e-6, f"Bench/energy ms mismatch for {qk}")

    check(ek["quant_fwht16_uncentered"]["energy_tax_pct"] < 1.0, "Expected <1% energy tax for uncentered FWHT16")
    check(ek["quant_fwht16_mc_fused"]["energy_tax_pct"] < ek["quant_fwht16_mc_pre"]["energy_tax_pct"], "Expected fused DC-zero to beat pre-subtract")
    check(ek["quant_fwht64_mc_fused"]["energy_tax_pct"] < 6.0, "Expected <6% energy tax for fused FWHT64")

    return {
        "distributions_verified": len(dists),
        "fwht16_mc_fused_tax_pct": ek["quant_fwht16_mc_fused"]["energy_tax_pct"],
        "fwht64_mc_fused_tax_pct": ek["quant_fwht64_mc_fused"]["energy_tax_pct"],
    }


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def verify_compiler_oracle_and_witnesses(study_dir: Path) -> dict[str, int]:
    receipts_dir = study_dir / "receipts"
    oracle_c = study_dir / "oracle" / "cpu_exact_oracle.c"
    check(oracle_c.is_file(), f"Missing {oracle_c}")

    diff_strict = json.loads((receipts_dir / "diff_strict_nofma.json").read_text(encoding="utf-8"))
    diff_fma = json.loads((receipts_dir / "diff_default_fma.json").read_text(encoding="utf-8"))
    diff_fast = json.loads((receipts_dir / "diff_fastmath.json").read_text(encoding="utf-8"))
    diff_low = json.loads((receipts_dir / "diff_lowprec.json").read_text(encoding="utf-8"))
    pw = json.loads((receipts_dir / "diff_pairwise_matrix.json").read_text(encoding="utf-8"))

    # Compile & run standalone C11 exact oracle live
    with tempfile.TemporaryDirectory(prefix="sm120_oracle_") as td:
        exe = Path(td) / "cpu_exact_oracle"
        ex_bin = Path(td) / "ex.bin"
        cp_bin = Path(td) / "cp.bin"
        subprocess.run(
            ["gcc", "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", str(oracle_c), "-o", str(exe)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        res = subprocess.run([str(exe), str(ex_bin), str(cp_bin)], check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        check("CPU_ORACLE_PASS=1 total=12000" in res.stdout, f"Unexpected C11 oracle stdout: {res.stdout!r}")
        ex = [b - 256 if b >= 128 else b for b in ex_bin.read_bytes()]
        cp = [b - 256 if b >= 128 else b for b in cp_bin.read_bytes()]

    check(len(ex) == 12000 and len(cp) == 12000, "Oracle output length != 12000")

    # Cross-check exact C11 oracle against committed pairwise matrix & GPU strict_nofma_O0
    slices = [
        ("schur_fp32", 0, 2000),
        ("schur_fp64", 2000, 4000),
        ("kuramoto_fp32", 4000, 5500),
        ("orbital_fp32", 5500, 7000),
        ("fwht16_uncentered_fp32", 7000, 10000),
        ("dot_margin_fp32", 10000, 12000),
    ]
    c_vs_g = pw["cpu_ieee_nofma__vs__gpu_strict_nofma_O0"]
    check(
        c_vs_g["total_sign_mismatches"] == 0 and c_vs_g["total_opposite_sign_flips"] == 0,
        f"Expected 0 CPU-vs-GPU strict IEEE no-FMA mismatches, got {c_vs_g}",
    )

    ex_vs_cpu = pw["exact_i128__vs__cpu_ieee_nofma"]
    for fname, lo, hi in slices:
        diffs = sum(1 for i in range(lo, hi) if ex[i] != cp[i])
        opps = sum(1 for i in range(lo, hi) if ex[i] != 0 and cp[i] == -ex[i])
        rec_f = ex_vs_cpu["by_family"][fname]
        check(rec_f["sign_mismatches"] == diffs and rec_f["opposite_sign_flips"] == opps, f"Pairwise mismatch on {fname}")
        st_f = diff_strict["families"][fname]
        check(st_f["any_sign_mismatch"] == diffs and st_f["sign_flips"] == opps, f"Strict GPU receipt mismatch vs live C11 oracle on {fname}")

    # Verify FMA-induced silent flips, antisymmetry breakdown, and fast-math orbital cliff
    check(diff_strict["families"]["schur_fp32"]["sign_flips"] == 0 and diff_strict["families"]["schur_fp32"]["antisym_violations"] == 0, "Strict schur_fp32 should have 0 flips & 0 antisym")
    check(diff_strict["families"]["schur_fp64"]["sign_flips"] == 0 and diff_strict["families"]["schur_fp64"]["antisym_violations"] == 0, "Strict schur_fp64 should have 0 flips & 0 antisym")
    check(diff_fma["families"]["schur_fp32"]["sign_flips"] > 700 and diff_fma["families"]["schur_fp32"]["antisym_violations"] > 1700, "Expected FMA schur_fp32 flips & antisym violations")
    check(diff_fma["families"]["schur_fp64"]["sign_flips"] > 600 and diff_fma["families"]["schur_fp64"]["antisym_violations"] > 1700, "Expected DFMA schur_fp64 flips & antisym violations")
    check(diff_fma["families"]["dot_margin_fp32"]["any_sign_mismatch"] > 3 * diff_strict["families"]["dot_margin_fp32"]["any_sign_mismatch"], "Expected >3x dot_margin flips under FFMA")
    check(diff_fast["families"]["orbital_fp32"]["sign_flips"] > diff_fma["families"]["orbital_fp32"]["sign_flips"], "Expected fastmath to increase orbital_fp32 sign flips")

    # Verify mean-centring eliminates 100% of FWHT butterfly collapses across FP32, FP16, BF16, and NVFP4
    for mode_obj in (diff_strict, diff_fma, diff_fast, diff_low):
        check(mode_obj["families"]["fwht16_uncentered_fp32"]["collapsed_to_zero"] == 1400, "Expected 1400 uncentered FP32 FWHT collapses")
        check(mode_obj["families"]["fwht16_mc_fp32"]["any_sign_mismatch"] == 0, "Expected 0 centred FP32 FWHT mismatches")
    for lp_u, lp_m in (
        ("fwht16_uncentered_fp16", "fwht16_mc_fp16"),
        ("fwht16_uncentered_bf16", "fwht16_mc_bf16"),
        ("fwht16_uncentered_nvfp4", "fwht16_mc_nvfp4"),
    ):
        check(diff_low["families"][lp_u]["any_sign_mismatch"] >= 2900, f"Expected massive uncentered failure in {lp_u}")
        check(diff_low["families"][lp_m]["any_sign_mismatch"] == 0, f"Expected 0 errors in {lp_m}")

    # Independent exact Python replay of Schur FP32 & FP64 FMA witnesses (proving antisymmetry break!)
    w32 = diff_fma["families"]["schur_fp32"]["witness"]
    exact32 = int(w32["a"]) * int(w32["d"]) - int(w32["b"]) * int(w32["c"])
    check(exact32 == int(w32["exact"]) and exact32 != 0, f"schur_fp32 witness exact mismatch: {w32}")
    bc_f32 = f32(float(w32["b"]) * float(w32["c"]))
    ad_f32 = f32(float(w32["a"]) * float(w32["d"]))
    # Exact FMA(a, d, -fl(b*c)) and FMA(b, c, -fl(a*d)) computed in exact integer/Fraction then rounded to f32
    fma_ad_minus_bc_32 = f32(float(Fraction(int(w32["a"]) * int(w32["d"])) - Fraction(bc_f32)))
    fma_bc_minus_ad_32 = f32(float(Fraction(int(w32["b"]) * int(w32["c"])) - Fraction(ad_f32)))
    check(fma_ad_minus_bc_32 == float(w32["gpu"]), f"schur_fp32 FMA replay mismatch: {fma_ad_minus_bc_32} != {w32['gpu']}")
    check(fma_bc_minus_ad_32 == float(w32["gpu_swap"]), f"schur_fp32 swap FMA replay mismatch: {fma_bc_minus_ad_32} != {w32['gpu_swap']}")
    check((fma_ad_minus_bc_32 > 0) == (fma_bc_minus_ad_32 > 0) and fma_ad_minus_bc_32 != 0, "schur_fp32 witness must break antisymmetry")

    w64 = diff_fma["families"]["schur_fp64"]["witness"]
    exact64 = int(w64["a"]) * int(w64["d"]) - int(w64["b"]) * int(w64["c"])
    check(exact64 == int(w64["exact"]) and exact64 != 0, f"schur_fp64 witness exact mismatch: {w64}")
    bc_f64 = float(w64["b"]) * float(w64["c"])
    ad_f64 = float(w64["a"]) * float(w64["d"])
    fma_ad_minus_bc_64 = float(Fraction(int(w64["a"]) * int(w64["d"])) - Fraction(bc_f64))
    fma_bc_minus_ad_64 = float(Fraction(int(w64["b"]) * int(w64["c"])) - Fraction(ad_f64))
    check(fma_ad_minus_bc_64 == float(w64["gpu"]), f"schur_fp64 DFMA replay mismatch: {fma_ad_minus_bc_64} != {w64['gpu']}")
    check(fma_bc_minus_ad_64 == float(w64["gpu_swap"]), f"schur_fp64 swap DFMA replay mismatch: {fma_bc_minus_ad_64} != {w64['gpu_swap']}")
    check((fma_ad_minus_bc_64 > 0) == (fma_bc_minus_ad_64 > 0) and fma_ad_minus_bc_64 != 0, "schur_fp64 witness must break antisymmetry")

    # Verify exact Kuramoto witness
    wk = diff_fma["families"]["kuramoto_fp32"]["witness"]
    dw = int(wk["w1"]) - int(wk["w2"])
    ex_k = int(wk["K"]) * int(wk["K"]) - dw * dw - int(wk["c0"])
    check(ex_k == int(wk["exact"]), f"kuramoto witness exact mismatch: {wk}")

    # Verify exact Orbital witness
    wo = diff_fma["families"]["orbital_fp32"]["witness"]
    ex_o = int(wo["L"]) * int(wo["L"]) - 2 * int(wo["mu"]) * int(wo["r"]) - 2 * int(wo["E0"]) * int(wo["r"]) * int(wo["r"])
    check(ex_o == int(wo["exact_num"]), f"orbital witness exact mismatch: {wo}")

    return {
        "oracle_cases_verified": len(ex),
        "schur_fp32_fma_flips": diff_fma["families"]["schur_fp32"]["sign_flips"],
        "schur_fp64_dfma_flips": diff_fma["families"]["schur_fp64"]["sign_flips"],
        "dot_margin_fma_mismatches": diff_fma["families"]["dot_margin_fp32"]["any_sign_mismatch"],
        "orbital_fastmath_flips": diff_fast["families"]["orbital_fp32"]["sign_flips"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Blackwell sm_120 NVFP4+FWHT and SASS/FMA study receipts.")
    ap.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to studies/sm120-nvfp4-fwht-sass",
    )
    ap.add_argument("--json", action="store_true", help="Emit machine-readable summary JSON")
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    receipts_dir = study_dir / "receipts"

    summary = {
        "status": "PASS",
        "sha256": verify_sha256sums(receipts_dir),
        "exact_algebra": verify_exact_algebra(),
        "ncu_sass": verify_ncu_and_sass(receipts_dir),
        "accuracy_bench_energy": verify_accuracy_bench_energy(receipts_dir),
        "compiler_oracle": verify_compiler_oracle_and_witnesses(study_dir),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            "SM120_STUDY_VERIFY_PASS=1 "
            f"files={summary['sha256']['verified_files']} "
            f"ncu={summary['ncu_sass']['ncu_kernels']} "
            f"oracle_cases={summary['compiler_oracle']['oracle_cases_verified']}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"SM120_STUDY_VERIFY_FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
