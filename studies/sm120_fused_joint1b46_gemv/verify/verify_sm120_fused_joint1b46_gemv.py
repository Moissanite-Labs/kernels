#!/usr/bin/env python3
"""Offline zero-shared-code verifier for the Blackwell sm_120a Fused Joint1b x 4/6 Dual-Projection GEMV study.

Performs:
  1. SHA256SUMS bit-exact integrity verification across all receipt artifacts.
  2. 64 exact-rational (fractions.Fraction) algebraic witnesses proving H_16 symmetry,
     involution H_16^2 = 16 I_16, butterfly equivalence, and exact dual-projection identity
     (mu*1 + (1/4)*H_16*z)^T x == mu*(1^T x) + z^T*((1/4)*H_16*x), plus exact bitwidth ratios.
  3. Silicon verification receipt checks (all 5 shapes, CPU/GPU FP64 bounds, 0 TubeGuard
     mismatches, adversarial NaN fail-closed escalation check).
  4. Compiler ptxas and cuobjdump SASS audit (sm_120a, 0/0 stack/spills, LDL=0/STL=0,
     0 B static SMEM on dual-projection GEMV, SHFL parity proving zero inner-loop FWHT,
     native E2M1/F2FP witnesses).
  5. Nsight Compute (ncu) CSV & JSON verification (0 local ld/st sectors on custom kernels,
     valid DRAM throughput, zero hostname/path leaks).
  6. Independent re-derivation of 10 Hz NVML power, J/tok, tok/J, Wh, Landauer/board-rail
     disclaimer, all 3 preregistered evaluation criteria, and TubeGuard 10% / 9.74% hybrid
     decode cost from raw CSV and benchmark JSON.
  7. Pure-Init Lean 4.36.0 source & axiom-audit log verification (20 theorems, axioms <= {propext}).
  8. Public hygiene scan (zero host paths, zero hostnames, zero internal tracking IDs).

Uses zero bare `assert` statements so behavior is strictly identical under `-I -B`,
`-I -O -B`, and `-I -B -W error`.
"""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
import re
import sys


EXPECTED_SHAPES = [
    ("4096x4096", 4096, 4096),
    ("4096x14336", 4096, 14336),
    ("14336x4096", 14336, 4096),
    ("8192x8192", 8192, 8192),
    ("151936x4096", 151936, 4096),
]
EXPECTED_BATCHES = [1, 4, 8]
EXPECTED_ARMS = [
    "arm0_cublas_bf16",
    "arm1_plain_nvfp4",
    "arm2_fouroversix_nvfp4",
    "arm3_joint1b46_dualproj",
]
REQUIRED_RECEIPT_FILES = [
    "arch_selected.txt",
    "energy_and_gates_summary.json",
    "fused_bench.json",
    "fused_verify.json",
    "hardware_toolchain.txt",
    "ncu_fused_raw.csv",
    "ncu_status.txt",
    "ncu_summary.json",
    "nvml_power_10hz.csv",
    "nvml_summary.json",
    "ptxas_fused_joint1b46_gemv_bench.txt",
    "ptxas_summary.json",
    "sass_summary.json",
    "sass_witnesses.txt",
]
EXPECTED_LEAN_THEOREMS = [
    "DualProjectionHadamard.h16Entry_symm",
    "DualProjectionHadamard.h16Entry_sq_one",
    "DualProjectionHadamard.h16_gram_eq_16_id",
    "DualProjectionHadamard.fwht16_eq_matVecH16_basis",
    "DualProjectionHadamard.fwht16_eq_matVecH16",
    "DualProjectionHadamard.fwht16_involution",
    "DualProjectionHadamard.fwhtStage1_adjoint",
    "DualProjectionHadamard.fwhtStage2_adjoint",
    "DualProjectionHadamard.fwhtStage3_adjoint",
    "DualProjectionHadamard.fwhtStage4_adjoint",
    "DualProjectionHadamard.fwht16_adjoint_dot",
    "DualProjectionHadamard.dot16_scale_left",
    "DualProjectionHadamard.fwht16_parseval",
    "DualProjectionHadamard.fwht16_const_one",
    "DualProjectionHadamard.dot16_add_left",
    "DualProjectionHadamard.dot16_const_left",
    "DualProjectionHadamard.dual_projection_block_identity",
    "DualProjectionHadamard.gated_block_dual_projection_equiv",
    "DualProjectionHadamard.multi_block_row_dual_projection_equiv",
    "DualProjectionHadamard.joint1b46_bitwidth_and_compression_exact",
]
ALLOWED_AXIOMS = {"propext"}
NVFP4_EXACT_GRID = [
    Fraction(-6, 1),
    Fraction(-4, 1),
    Fraction(-3, 1),
    Fraction(-2, 1),
    Fraction(-3, 2),
    Fraction(-1, 1),
    Fraction(-1, 2),
    Fraction(0, 1),
    Fraction(1, 2),
    Fraction(1, 1),
    Fraction(3, 2),
    Fraction(2, 1),
    Fraction(3, 1),
    Fraction(4, 1),
    Fraction(6, 1),
]


class VerificationError(RuntimeError):
    """Raised when any verification invariant fails."""


def check(cond, msg):
    if not cond:
        raise VerificationError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums(receipts_dir):
    sums_path = os.path.join(receipts_dir, "SHA256SUMS")
    check(os.path.isfile(sums_path), f"Missing SHA256SUMS: {sums_path}")
    with open(sums_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    check(len(lines) >= len(REQUIRED_RECEIPT_FILES), f"Too few SHA256SUMS entries: {len(lines)}")

    listed = {}
    for ln in lines:
        parts = ln.split("  ", 1)
        check(len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}")
        digest, rel = parts[0].strip(), parts[1].strip()
        check(re.fullmatch(r"[0-9a-f]{64}", digest) is not None, f"Invalid SHA256 digest: {digest}")
        check(not os.path.isabs(rel) and ".." not in rel.split("/"), f"Unsafe relative path: {rel}")
        check(rel not in listed, f"Duplicate SHA256SUMS entry: {rel}")
        full = os.path.join(receipts_dir, rel)
        check(os.path.isfile(full), f"Missing receipt file listed in SHA256SUMS: {rel}")
        actual = sha256_file(full)
        check(actual == digest, f"SHA256 mismatch for {rel}: expected {digest}, got {actual}")
        listed[rel] = digest

    for req in REQUIRED_RECEIPT_FILES:
        check(req in listed, f"Required receipt file absent from SHA256SUMS: {req}")

    actual_files = set()
    for root, _, filenames in os.walk(receipts_dir):
        for fn in filenames:
            if fn == "SHA256SUMS":
                continue
            rel = os.path.relpath(os.path.join(root, fn), receipts_dir)
            actual_files.add(rel)
    extra = sorted(actual_files - set(listed.keys()))
    check(not extra, f"Unhashed files present in receipts directory: {extra}")
    return len(listed)


def h16_entry_exact(i, j):
    bits = i & j
    parity = 0
    while bits:
        parity ^= bits & 1
        bits >>= 1
    return Fraction(1, 1) if parity == 0 else Fraction(-1, 1)


def matvec_h16_exact(v):
    out = []
    for i in range(16):
        s = Fraction(0, 1)
        for j in range(16):
            s += h16_entry_exact(i, j) * v[j]
        out.append(s)
    return out


def fwht16_exact(v):
    a = list(v)
    for stride in (1, 2, 4, 8):
        nxt = [Fraction(0, 1)] * 16
        for i in range(0, 16, 2 * stride):
            for j in range(stride):
                u = a[i + j]
                w = a[i + j + stride]
                nxt[i + j] = u + w
                nxt[i + j + stride] = u - w
        a = nxt
    return a


def dot_exact(a, b):
    s = Fraction(0, 1)
    for x, y in zip(a, b):
        s += x * y
    return s


def verify_exact_rational_witnesses():
    # 1. Exact H_16 symmetry & involution over Q
    for i in range(16):
        for j in range(16):
            hij = h16_entry_exact(i, j)
            hji = h16_entry_exact(j, i)
            check(hij == hji, f"H_16 not symmetric at ({i},{j})")
            check(hij * hij == Fraction(1, 1), f"H_16 entry squared != 1 at ({i},{j})")
            gram = Fraction(0, 1)
            for k in range(16):
                gram += h16_entry_exact(i, k) * h16_entry_exact(k, j)
            expected = Fraction(16, 1) if i == j else Fraction(0, 1)
            check(gram == expected, f"H_16^2 != 16 I at ({i},{j}): got {gram}")

    # 2. Exact bitwidth and compression rational identities
    plain_bpw = Fraction(64 + 8, 16)
    joint_bpw = Fraction(64 + 8 + 16 + 1, 16)
    bf16_bpw = Fraction(16, 1)
    check(plain_bpw == Fraction(9, 2), f"Unexpected plain NVFP4 bpw: {plain_bpw}")
    check(joint_bpw == Fraction(89, 16), f"Unexpected Joint1b x 4/6 bpw: {joint_bpw}")
    check(bf16_bpw / joint_bpw == Fraction(256, 89), "Exact BF16/Joint1b compression ratio mismatch")
    check(joint_bpw / plain_bpw == Fraction(89, 72), "Exact Joint1b/Plain ratio mismatch")

    # 3. 64 exact-rational witnesses for dual-projection identity (zero tolerance)
    inv4 = Fraction(1, 4)
    state = 0x9E3779B97F4A7C15
    witness_count = 64
    for w_idx in range(witness_count):
        # Deterministic splitmix64 PRNG (zero external deps)
        def next_u64():
            nonlocal state
            state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return z ^ (z >> 31)

        # Mix NVFP4 exact grid values, dense signed fractions, and scale powers of 2
        if w_idx < 16:
            # Basis & Walsh-aligned edge cases
            z_vec = [NVFP4_EXACT_GRID[(w_idx + i) % len(NVFP4_EXACT_GRID)] for i in range(16)]
            x_vec = [Fraction(((w_idx * 7 + i * 13) % 29) - 14, 1 << (i % 4)) for i in range(16)]
            mu = Fraction((w_idx - 8) * 3, 16)
        elif w_idx < 32:
            # Exact NVFP4 quantized block scale * E2M1 grid
            scale_num = ((next_u64() % 15) + 1)
            scale_den = 1 << (next_u64() % 6)
            scale = Fraction(scale_num, scale_den)
            z_vec = [scale * NVFP4_EXACT_GRID[next_u64() % len(NVFP4_EXACT_GRID)] for _ in range(16)]
            x_vec = [Fraction(int(next_u64() % 2001) - 1000, 128) for _ in range(16)]
            mu = Fraction(int(next_u64() % 1025) - 512, 256)
        else:
            # General arbitrary rationals with prime denominators
            z_vec = [Fraction(int(next_u64() % 1999) - 999, int(next_u64() % 31) + 1) for _ in range(16)]
            x_vec = [Fraction(int(next_u64() % 1999) - 999, int(next_u64() % 37) + 1) for _ in range(16)]
            mu = Fraction(int(next_u64() % 1999) - 999, int(next_u64() % 29) + 1)

        hz_fwht = fwht16_exact(z_vec)
        hz_mat = matvec_h16_exact(z_vec)
        check(hz_fwht == hz_mat, f"Witness {w_idx}: fwht16 != matvec H_16 on z")
        check(fwht16_exact(hz_fwht) == [Fraction(16, 1) * v for v in z_vec], f"Witness {w_idx}: involution failed")

        # Direct weight reconstruction: w = mu * 1 + (1/4) * H_16 * z
        w_direct = [mu + inv4 * hz_mat[i] for i in range(16)]
        lhs = dot_exact(w_direct, x_vec)

        # Dual projection: mu * sum(x) + z^T * ((1/4) * H_16 * x)
        x_sum = sum(x_vec, Fraction(0, 1))
        x_fwht = [inv4 * v for v in fwht16_exact(x_vec)]
        rhs = mu * x_sum + dot_exact(z_vec, x_fwht)

        check(lhs == rhs, f"Witness {w_idx}: dual-projection mismatch: lhs={lhs} != rhs={rhs}")

        # Gated equivalence check (gate=0 vs gate=1)
        gate = w_idx & 1
        direct_gated = lhs if gate == 1 else dot_exact(z_vec, x_vec)
        dual_gated = (mu * x_sum + dot_exact(z_vec, x_fwht)) if gate == 1 else dot_exact(z_vec, x_vec)
        check(direct_gated == dual_gated, f"Witness {w_idx}: gated dual-projection mismatch")

    return witness_count


def verify_silicon_correctness(receipts_dir):
    path = os.path.join(receipts_dir, "fused_verify.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    check(data.get("all_pass") is True, f"fused_verify.json all_pass is not True: {data.get('all_pass')}")
    check(
        int(data.get("total_tubeguard_mismatches", -1)) == 0,
        f"Non-zero TubeGuard mismatches: {data.get('total_tubeguard_mismatches')}",
    )
    shapes = data.get("shapes", [])
    check(len(shapes) == len(EXPECTED_SHAPES), f"Expected {len(EXPECTED_SHAPES)} shapes, got {len(shapes)}")

    seen = {}
    for s in shapes:
        name = s.get("shape")
        check(s.get("pass") is True, f"Shape {name} failed verification")
        cb_rel = float(s.get("cublas_bf16_vs_cpu_f64_rel_l2", 1.0))
        check(math.isfinite(cb_rel) and 0.0 <= cb_rel <= 1e-4, f"Shape {name} cublas_bf16_vs_cpu_f64_rel_l2={cb_rel} out of bound")
        cpu_alg = float(s.get("cpu_f64_dual_vs_deq_max_abs", 1.0))
        check(math.isfinite(cpu_alg) and 0.0 <= cpu_alg <= 1e-13, f"Shape {name} cpu_f64_dual_vs_deq_max_abs={cpu_alg} out of bound")
        # Bounds track the exactness figures quoted in the README/PR body (with a small
        # hardware-variance margin) instead of a loose 2e-3 that cannot catch a claim drift.
        rel_l2_bounds = {
            "plain_vs_deq_gpu_rel_l2": 2e-3,
            "fouroversix_vs_deq_gpu_rel_l2": 2e-3,
            "joint1b46_dual_vs_deq_gpu_rel_l2": 2.5e-4,
            "gpu_dual_vs_cpu_f64_deq_rel_l2": 2.6e-4,
        }
        for key, bound in rel_l2_bounds.items():
            val = float(s.get(key, 1.0))
            check(math.isfinite(val) and 0.0 <= val <= bound, f"Shape {name} {key}={val} out of bound")
        for key in (
            "joint1b46_dual_vs_deq_gpu_max_abs",
            "gpu_dual_vs_cpu_f64_deq_max_abs",
        ):
            val = float(s.get(key, 1.0))
            check(math.isfinite(val) and 0.0 <= val <= 7e-3, f"Shape {name} {key}={val} out of bound")
        seen[name] = s

    for exp_name, exp_n, exp_k in EXPECTED_SHAPES:
        check(exp_name in seen, f"Missing shape {exp_name} in fused_verify.json")
        check(int(seen[exp_name]["N"]) == exp_n and int(seen[exp_name]["K"]) == exp_k, f"Dim mismatch on {exp_name}")

    lm = seen["151936x4096"]
    check(int(lm.get("tubeguard_lmhead_mismatches", -1)) == 0, "LM-Head TubeGuard mismatches != 0")
    check(
        lm.get("tubeguard_nan_failclosed_pass") is True,
        "TubeGuard NaN fail-closed check did not pass",
    )
    tg_err = float(lm.get("tubeguard_lmhead_max_margin_err", 1.0))
    check(math.isfinite(tg_err) and 0.0 <= tg_err <= 1e-4, f"LM-Head margin err out of bound: {tg_err}")
    return data


def verify_ptxas_and_sass(receipts_dir):
    with open(os.path.join(receipts_dir, "arch_selected.txt"), "r", encoding="utf-8") as f:
        arch_txt = f.read().strip()
    check("ARCH_SELECTED=sm_120a" in arch_txt, f"Expected sm_120a arch, got: {arch_txt!r}")

    with open(os.path.join(receipts_dir, "ptxas_summary.json"), "r", encoding="utf-8") as f:
        ptxas = json.load(f)
    with open(os.path.join(receipts_dir, "sass_summary.json"), "r", encoding="utf-8") as f:
        sass = json.load(f)

    check(len(ptxas) >= 13, f"Too few kernels in ptxas_summary.json: {len(ptxas)}")
    check(len(sass) >= 13, f"Too few kernels in sass_summary.json: {len(sass)}")

    for kname, info in ptxas.items():
        check(info.get("arch") == "sm_120a", f"Kernel {kname} compiled for {info.get('arch')} != sm_120a")
        check(int(info.get("spill_stores_bytes", -1)) == 0, f"Non-zero spill stores in {kname}")
        check(int(info.get("spill_loads_bytes", -1)) == 0, f"Non-zero spill loads in {kname}")
        if "k_init_mixed_weights_and_bf16" not in kname:
            check(int(info.get("stack_frame_bytes", -1)) == 0, f"Non-zero stack frame in {kname}")
        check(int(info.get("registers", 0)) > 0, f"Zero registers in {kname}")
        if "k_gemv_joint1b46_dualproj" in kname:
            check(
                int(info.get("static_smem_bytes", -1)) == 0,
                f"Expected 0 B static SMEM on {kname}, got {info.get('static_smem_bytes')}",
            )

    plain_shfl = {}
    dual_shfl = {}
    for kname, info in sass.items():
        if "k_init_mixed_weights_and_bf16" not in kname:
            check(int(info.get("local_load_spills_LDL", -1)) == 0, f"SASS LDL spill in {kname}")
            check(int(info.get("local_store_spills_STL", -1)) == 0, f"SASS STL spill in {kname}")
        check(int(info.get("total_instructions", 0)) > 0, f"Zero SASS instructions in {kname}")
        m_plain = re.search(r"k_gemv_plain_nvfp4ILi(\d+)E", kname)
        if m_plain:
            plain_shfl[int(m_plain.group(1))] = int(info["SHFL_ops"])
            check(int(info.get("E2M1_ops", 0)) > 0 or int(info.get("F2FP_ops", 0)) > 0, f"Missing E2M1/F2FP in {kname}")
        m_dual = re.search(r"k_gemv_joint1b46_dualprojILi(\d+)E", kname)
        if m_dual:
            dual_shfl[int(m_dual.group(1))] = int(info["SHFL_ops"])
            check(int(info.get("E2M1_ops", 0)) > 0 or int(info.get("F2FP_ops", 0)) > 0, f"Missing E2M1/F2FP in {kname}")
            check(int(info.get("LDG128_ops", 0)) > 0, f"Expected vectorized LDG.E.128 in {kname}")
        if "k_lmhead_joint1b46_tubeguard" in kname:
            check(int(info.get("E2M1_ops", 0)) > 0 or int(info.get("F2FP_ops", 0)) > 0, f"Missing E2M1/F2FP in {kname}")

    for b in EXPECTED_BATCHES:
        check(b in plain_shfl and b in dual_shfl, f"Missing SASS SHFL audit for B={b}")
        check(
            dual_shfl[b] == plain_shfl[b],
            f"SASS SHFL mismatch at B={b}: dualproj={dual_shfl[b]} != plain={plain_shfl[b]} (inner-loop FWHT leak?)",
        )
    return len(ptxas), dual_shfl


def verify_ncu(receipts_dir):
    with open(os.path.join(receipts_dir, "ncu_status.txt"), "r", encoding="utf-8") as f:
        status_txt = f.read()
    check("NCU_RC_FUSED=0" in status_txt, f"ncu failed or missing RC=0: {status_txt!r}")

    with open(os.path.join(receipts_dir, "ncu_summary.json"), "r", encoding="utf-8") as f:
        ncu = json.load(f)
    entries = ncu.get("fused_gemv_raw", [])
    check(len(entries) >= 6, f"Too few ncu kernel rows: {len(entries)}")

    custom_seen = {
        "k_gemv_plain_nvfp4": False,
        "k_gemv_fouroversix_nvfp4": False,
        "k_gemv_joint1b46_dualproj": False,
        "k_pretransform_x_dual": False,
        "k_lmhead_joint1b46_tubeguard": False,
    }
    cublas_seen = False

    for entry in entries:
        kname = entry.get("kernel_name", "")
        metrics = entry.get("metrics", {})
        is_custom = False
        for tag in custom_seen:
            if tag in kname:
                custom_seen[tag] = True
                is_custom = True
        if not is_custom and ("gemv" in kname.lower() or "gemm" in kname.lower() or "nvjet" in kname.lower() or "cutlass" in kname.lower() or "cublas" in kname.lower()):
            cublas_seen = True

        if is_custom:
            ld_sec = float(metrics.get("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", {}).get("value", -1.0))
            st_sec = float(metrics.get("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", {}).get("value", -1.0))
            check(ld_sec == 0.0 and st_sec == 0.0, f"ncu local spill sectors non-zero on {kname}: ld={ld_sec}, st={st_sec}")
            if "k_gemv_joint1b46_dualproj" in kname:
                smem_st = float(metrics.get("launch__shared_mem_per_block_static", {}).get("value", -1.0))
                check(smem_st == 0.0, f"ncu static SMEM non-zero on {kname}: {smem_st}")
            dram_pct = float(metrics.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0))
            check(0.0 < dram_pct <= 100.0, f"Invalid ncu DRAM throughput % on {kname}: {dram_pct}")

    for tag, found in custom_seen.items():
        check(found, f"Missing expected custom kernel in ncu_summary.json: {tag}")
    check(cublas_seen, "Missing vendor cuBLAS BF16 kernel in ncu_summary.json")

    # Verify CSV has zero leaked hostnames or absolute user home paths
    csv_path = os.path.join(receipts_dir, "ncu_fused_raw.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        csv_text = f.read()
    home_prefix = "/" + "home/"
    users_prefix = "/" + "Users/"
    check(home_prefix not in csv_text and users_prefix not in csv_text, "Leaked user path in ncu_fused_raw.csv")
    check("ip-10-" not in csv_text and "ip-172-" not in csv_text, "Leaked cloud hostname in ncu_fused_raw.csv")
    return len(entries)


def verify_nvml_and_energy_gates(receipts_dir):
    with open(os.path.join(receipts_dir, "nvml_summary.json"), "r", encoding="utf-8") as f:
        nvml_sum = json.load(f)
    with open(os.path.join(receipts_dir, "fused_bench.json"), "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(os.path.join(receipts_dir, "energy_and_gates_summary.json"), "r", encoding="utf-8") as f:
        eg = json.load(f)

    # Check mandatory board-rail / Landauer disclaimer
    for name, obj in (("nvml_summary.json", nvml_sum), ("energy_and_gates_summary.json", eg)):
        disc = str(obj.get("energy_disclaimer", ""))
        check(
            "board" in disc.lower() and "landauer" in disc.lower(),
            f"Missing board-rail/Landauer energy disclaimer in {name}",
        )

    # Re-parse raw 10 Hz NVML CSV independently
    csv_path = os.path.join(receipts_dir, "nvml_power_10hz.csv")
    phase_power = {}
    prev_t = -1.0
    total_samples = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_s = float(row["mono_s"])
            p_w = float(row["power_w"])
            ph = row["phase"]
            check(t_s >= prev_t, f"Non-monotonic NVML timestamp: {t_s} < {prev_t}")
            check(10.0 <= p_w <= 300.0, f"Unrealistic NVML power reading: {p_w} W")
            prev_t = t_s
            total_samples += 1
            phase_power.setdefault(ph, []).append(p_w)

    check(total_samples >= 200, f"Too few 10 Hz NVML samples: {total_samples}")
    overall_n = int(nvml_sum.get("overall", {}).get("samples", -1))
    check(overall_n == total_samples, f"NVML sample count mismatch: csv={total_samples} != summary={overall_n}")

    # Verify every phase average matches raw CSV
    for ph, pinfo in nvml_sum.get("phases", {}).items():
        vals = phase_power.get(ph, [])
        check(len(vals) == int(pinfo["samples"]), f"Phase {ph} sample count mismatch")
        recomp_avg = sum(vals) / float(len(vals))
        check(
            abs(recomp_avg - float(pinfo["nvml_avg_power_w"])) <= 0.01,
            f"Phase {ph} avg power mismatch: csv={recomp_avg:.4f} vs summary={pinfo['nvml_avg_power_w']}",
        )

    # Verify all 63 benchmark records & exact effective_bytes formulas
    records = bench.get("records", [])
    expected_count = len(EXPECTED_SHAPES) * len(EXPECTED_BATCHES) * len(EXPECTED_ARMS) + len(EXPECTED_BATCHES)
    check(len(records) == expected_count, f"Expected {expected_count} bench records, got {len(records)}")

    by_key = {}
    eg_records = eg.get("records", [])
    check(len(eg_records) == expected_count, f"Expected {expected_count} enriched records, got {len(eg_records)}")

    for rec, er in zip(records, eg_records):
        sh = rec["shape"]
        b = int(rec["B"])
        n = int(rec["N"])
        k = int(rec["K"])
        arm = rec["arm"]
        check(er["shape"] == sh and int(er["B"]) == b and er["arm"] == arm, f"Record order mismatch at {sh} B={b} {arm}")

        # Exact memory traffic check (FP32 output buffer = 4 B/elem; FP16 dual activations + FP32 x_sum)
        blocks = n * (k // 16)
        x_dual_b = b * (k * 4 + (k // 16) * 4)
        if arm == "arm0_cublas_bf16":
            exp_bytes = n * k * 2 + b * k * 2 + b * n * 4
        elif arm in ("arm1_plain_nvfp4", "arm2_fouroversix_nvfp4"):
            exp_bytes = blocks * 9 + b * k * 2 + b * n * 4
        elif arm == "arm3_joint1b46_dualproj":
            exp_bytes = blocks * 11 + n * ((k // 16 + 7) // 8) + x_dual_b + b * n * 4
        elif arm == "arm4_lmhead_tubeguard":
            exp_bytes = blocks * 11 + n * ((k // 16 + 7) // 8) + x_dual_b + b * 24
        else:
            raise VerificationError(f"Unknown arm: {arm}")
        check(int(rec["effective_bytes"]) == exp_bytes, f"effective_bytes mismatch on {sh} B={b} {arm}")

        lat_ms = float(rec["latency_ms"])
        check(math.isfinite(lat_ms) and lat_ms > 0.0, f"Invalid latency_ms on {sh} B={b} {arm}")
        recomp_gbps = (float(exp_bytes) / 1e9) / (lat_ms * 1e-3)
        check(abs(recomp_gbps - float(rec["achieved_gbps"])) <= 0.15, f"achieved_gbps mismatch on {sh} B={b} {arm}")

        # Recompute energy metrics independently from CSV phase average
        ph_vals = phase_power.get(rec["phase"], [])
        if ph_vals:
            avg_w = sum(ph_vals) / float(len(ph_vals))
        else:
            avg_w = float(nvml_sum["overall"]["nvml_avg_power_w"])
        j_tok = avg_w * (lat_ms * 1e-3) / float(b)
        tok_j = 1.0 / j_tok
        check(
            abs(j_tok - float(er["energy_j_per_tok"])) <= max(1e-7, 1e-3 * j_tok),
            f"J/tok mismatch on {sh} B={b} {arm}: recomp={j_tok} vs json={er['energy_j_per_tok']}",
        )
        check(
            abs(tok_j - float(er["energy_tok_per_j"])) <= max(0.05, 1e-3 * tok_j),
            f"tok/J mismatch on {sh} B={b} {arm}: recomp={tok_j} vs json={er['energy_tok_per_j']}",
        )
        by_key[(sh, b, arm)] = {
            "latency_ms": lat_ms,
            "achieved_gbps": float(rec["achieved_gbps"]),
            "avg_w": avg_w,
            "j_tok": j_tok,
            "tok_j": tok_j,
        }

    # Recompute and verify all 3 preregistered criteria
    for sh in ("4096x14336", "14336x4096", "8192x8192", "151936x4096"):
        bf = by_key[(sh, 1, "arm0_cublas_bf16")]
        j1 = by_key[(sh, 1, "arm3_joint1b46_dualproj")]
        sp = bf["latency_ms"] / j1["latency_ms"]
        eratio = j1["j_tok"] / bf["j_tok"]
        check(sp >= 2.0, f"Criterion 1 latency failed on {sh}: {sp:.4f}x < 2.0x")
        check(eratio <= 0.55, f"Criterion 1 energy failed on {sh}: {eratio:.4f}x > 0.55x")

    for sh, _, _ in EXPECTED_SHAPES:
        pl = by_key[(sh, 1, "arm1_plain_nvfp4")]
        j1 = by_key[(sh, 1, "arm3_joint1b46_dualproj")]
        ratio = j1["latency_ms"] / pl["latency_ms"]
        check(ratio <= 1.30, f"Criterion 2 failed on {sh}: ratio={ratio:.4f}x > 1.30x")

    bf_lm = by_key[("151936x4096", 1, "arm0_cublas_bf16")]
    j3_lm = by_key[("151936x4096", 1, "arm3_joint1b46_dualproj")]
    j4_lm = by_key[("151936x4096", 1, "arm4_lmhead_tubeguard")]
    ovh_pct = ((j4_lm["latency_ms"] / j3_lm["latency_ms"]) - 1.0) * 100.0
    lm_sp = bf_lm["latency_ms"] / j4_lm["latency_ms"]
    lm_er = j4_lm["j_tok"] / bf_lm["j_tok"]
    check(ovh_pct <= 3.0, f"Criterion 3 epilogue overhead failed: {ovh_pct:.4f}% > 3.0%")
    check(lm_sp >= 2.0, f"Criterion 3 LM-Head speedup failed: {lm_sp:.4f}x < 2.0x")
    check(lm_er <= 0.55, f"Criterion 3 LM-Head energy ratio failed: {lm_er:.4f}x > 0.55x")

    crit = eg.get("evaluation_criteria", {})
    check(crit.get("all_criteria_pass") is True, "evaluation_criteria.all_criteria_pass is not True")

    # Recompute and verify TubeGuard 10% and 9.74% hybrid decode cost
    hyb_json = eg.get("tubeguard_hybrid_decode_cost", {})
    for label, p_esc in (("tubeguard_10pct", 0.10), ("tubeguard_9p74pct", 0.0974)):
        check(label in hyb_json, f"Missing hybrid decode model {label}")
        agg = hyb_json[label].get("aggregate_32layer_8b_plus_lmhead_b1", {})
        weights_32l = [
            ("4096x4096", 128, "arm3_joint1b46_dualproj"),
            ("14336x4096", 64, "arm3_joint1b46_dualproj"),
            ("4096x14336", 32, "arm3_joint1b46_dualproj"),
            ("151936x4096", 1, "arm4_lmhead_tubeguard"),
        ]
        tot_bf_ms = sum(m * by_key[(s, 1, "arm0_cublas_bf16")]["latency_ms"] for s, m, _ in weights_32l)
        tot_j1_ms = sum(m * by_key[(s, 1, a)]["latency_ms"] for s, m, a in weights_32l)
        tot_bf_j = sum(m * by_key[(s, 1, "arm0_cublas_bf16")]["j_tok"] for s, m, _ in weights_32l)
        tot_j1_j = sum(m * by_key[(s, 1, a)]["j_tok"] for s, m, a in weights_32l)
        t_hyb = (1.0 - p_esc) * tot_j1_ms + p_esc * tot_bf_ms
        e_hyb = (1.0 - p_esc) * tot_j1_j + p_esc * tot_bf_j
        check(
            abs((tot_bf_ms / t_hyb) - float(agg.get("hybrid_speedup_vs_bf16", 0.0))) <= 0.01,
            f"Hybrid 32L speedup mismatch for {label}",
        )
        check(
            abs((e_hyb / tot_bf_j) - float(agg.get("hybrid_energy_ratio_vs_bf16", 0.0))) <= 0.01,
            f"Hybrid 32L energy ratio mismatch for {label}",
        )
    return total_samples, expected_count


def verify_lean_artifacts(study_dir):
    lean_dir = os.path.join(study_dir, "lean")
    src_path = os.path.join(lean_dir, "DualProjectionHadamard.lean")
    audit_path = os.path.join(lean_dir, "dual_projection_axiom_audit.log")
    tc_path = os.path.join(lean_dir, "lean-toolchain")

    for p in (src_path, audit_path, tc_path):
        check(os.path.isfile(p), f"Missing Lean artifact: {p}")

    with open(tc_path, "r", encoding="utf-8") as f:
        tc = f.read().strip()
    check(tc == "leanprover/lean4:v4.36.0", f"Unexpected lean-toolchain: {tc!r}")

    with open(src_path, "r", encoding="utf-8") as f:
        src = f.read()
    check(re.search(r"\bsorry\b", src) is None, "Forbidden `sorry` found in DualProjectionHadamard.lean")
    check(re.search(r"\badmit\b", src) is None, "Forbidden `admit` found in DualProjectionHadamard.lean")
    check(re.search(r"^\s*axiom\b", src, re.MULTILINE) is None, "Forbidden `axiom` found in DualProjectionHadamard.lean")
    check("native_decide" not in src, "Forbidden `native_decide` found in DualProjectionHadamard.lean")

    with open(audit_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    found = {}
    no_ax_re = re.compile(r"^'([^']+)' does not depend on any axioms$")
    with_ax_re = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$")
    for ln in lines:
        m0 = no_ax_re.match(ln)
        if m0:
            found[m0.group(1)] = set()
            continue
        m1 = with_ax_re.match(ln)
        check(m1 is not None, f"Unrecognized axiom audit line: {ln!r}")
        ax_set = {a.strip() for a in m1.group(2).split(",") if a.strip()}
        found[m1.group(1)] = ax_set

    for thm in EXPECTED_LEAN_THEOREMS:
        check(thm in found, f"Missing theorem in axiom audit log: {thm}")
        bad = found[thm] - ALLOWED_AXIOMS
        check(not bad, f"Forbidden axioms in {thm}: {sorted(bad)}")
    return len(EXPECTED_LEAN_THEOREMS)


def verify_hygiene(study_dir):
    # Check all text files under study_dir for host path leaks or private cloud hostnames
    home_pat = "/" + "home/[A-Za-z0-9_.-]+"
    users_pat = "/" + "Users/[A-Za-z0-9_.-]+"
    cred_pat = (
        r"\b(?:" + "BEGIN " + "RSA PRIVATE KEY|"
        + "BEGIN " + "OPENSSH PRIVATE KEY|"
        + "ghp" + r"_[A-Za-z0-9]{20,})\b"
    )
    forbidden_patterns = [
        (home_pat, "unix user home path leak"),
        (users_pat, "macOS user home path leak"),
        (r"\bip-(?:10|172|192)-\d+-\d+-\d+\b", "private cloud hostname leak"),
        (cred_pat, "credential leak"),
    ]
    compiled = [(re.compile(pat), desc) for pat, desc in forbidden_patterns]
    scanned = 0
    for root, dirs, filenames in os.walk(study_dir):
        dirs[:] = [d for d in dirs if d not in (".lake", "__pycache__", ".git")]
        for fn in filenames:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, study_dir)
            try:
                with open(full, "r", encoding="utf-8") as f:
                    text = f.read()
            except UnicodeDecodeError:
                continue
            scanned += 1
            for rx, desc in compiled:
                m = rx.search(text)
                if m is not None:
                    raise VerificationError(f"Hygiene failure ({desc}) in {rel}: matched {m.group(0)!r}")
    return scanned


def run_all_checks(study_dir):
    receipts_dir = os.path.join(study_dir, "receipts")
    n_hashed = verify_sha256sums(receipts_dir)
    n_witnesses = verify_exact_rational_witnesses()
    verify_silicon_correctness(receipts_dir)
    n_kernels, dual_shfl = verify_ptxas_and_sass(receipts_dir)
    n_ncu = verify_ncu(receipts_dir)
    n_nvml, n_bench = verify_nvml_and_energy_gates(receipts_dir)
    n_lean = verify_lean_artifacts(study_dir)
    n_hyg = verify_hygiene(study_dir)
    return {
        "status": "PASS",
        "sha256_files_verified": n_hashed,
        "exact_rational_witnesses": n_witnesses,
        "ptxas_sass_kernels": n_kernels,
        "dualproj_shfl_ops": dual_shfl,
        "ncu_rows": n_ncu,
        "nvml_samples": n_nvml,
        "bench_records": n_bench,
        "lean_theorems": n_lean,
        "hygiene_files_scanned": n_hyg,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify all receipts, algebraic witnesses, Lean proofs, and hygiene invariants."
    )
    default_study = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--study-dir", default=default_study, help="Path to study directory")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    try:
        summary = run_all_checks(args.study_dir)
    except VerificationError as exc:
        sys.stderr.write(f"VERIFY_FAIL: {exc}\n")
        return 1
    except Exception as exc:
        sys.stderr.write(f"VERIFY_ERROR: {type(exc).__name__}: {exc}\n")
        return 2

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            "VERIFY_SM120_FUSED_JOINT1B46_GEMV=PASS "
            f"sha256={summary['sha256_files_verified']} "
            f"rational_witnesses={summary['exact_rational_witnesses']} "
            f"kernels={summary['ptxas_sass_kernels']} "
            f"ncu_rows={summary['ncu_rows']} "
            f"nvml_samples={summary['nvml_samples']} "
            f"bench_records={summary['bench_records']} "
            f"lean_theorems={summary['lean_theorems']} "
            f"hygiene_scanned={summary['hygiene_files_scanned']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
