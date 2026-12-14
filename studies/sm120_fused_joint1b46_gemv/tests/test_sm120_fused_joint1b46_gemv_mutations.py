#!/usr/bin/env python3
"""18 strict fail-closed mutation tests for the Blackwell sm_120a Fused Joint1b x 4/6 Dual-Projection GEMV verifier.

Every mutation clones the study directory into an isolated tempfile.TemporaryDirectory,
injects one surgical defect, updates SHA256SUMS when testing post-integrity invariants,
and confirms that `verify_sm120_fused_joint1b46_gemv.run_all_checks` fails closed with
`VerificationError`. Uses zero bare `assert` statements for 3-mode Python parity.
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile

STUDY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFY_DIR = os.path.join(STUDY_DIR, "verify")
if VERIFY_DIR not in sys.path:
    sys.path.insert(0, VERIFY_DIR)

import verify_sm120_fused_joint1b46_gemv as verifier  # noqa: E402


class MutationFailure(RuntimeError):
    """Raised when a mutation test fails to trigger fail-closed rejection."""


def rehash_receipts(receipts_dir):
    files = []
    for root, _, filenames in os.walk(receipts_dir):
        for fn in filenames:
            if fn == "SHA256SUMS":
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, receipts_dir)
            files.append((rel, full))
    files.sort()
    lines = []
    for rel, full in files:
        h = hashlib.sha256()
        with open(full, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {rel}")
    with open(os.path.join(receipts_dir, "SHA256SUMS"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def mutate_json(path, fn):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    fn(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_mutation(name, mutator, rehash=True, expect_substr=""):
    with tempfile.TemporaryDirectory(prefix="sm120_mut_") as tmp:
        dst = os.path.join(tmp, "study")
        shutil.copytree(
            STUDY_DIR,
            dst,
            ignore=shutil.ignore_patterns(".lake", "__pycache__", "*.pyc"),
        )
        mutator(dst)
        if rehash:
            rehash_receipts(os.path.join(dst, "receipts"))
        try:
            verifier.run_all_checks(dst)
        except verifier.VerificationError as exc:
            msg = str(exc)
            if expect_substr and expect_substr.lower() not in msg.lower():
                raise MutationFailure(
                    f"Mutation {name!r} failed with unexpected message {msg!r} (expected substring {expect_substr!r})"
                )
            return msg
        raise MutationFailure(f"Mutation {name!r} was NOT caught by verifier (false PASS!)")


def m01_corrupt_sha256_byte(dst):
    p = os.path.join(dst, "receipts", "arch_selected.txt")
    with open(p, "a", encoding="utf-8") as f:
        f.write(" \n")


def m02_unhashed_extra_receipt(dst):
    p = os.path.join(dst, "receipts", "rogue_unhashed.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("unhashed payload\n")


def m03_verify_all_pass_false(dst):
    def edit(d):
        d["all_pass"] = False
    mutate_json(os.path.join(dst, "receipts", "fused_verify.json"), edit)


def m04_tubeguard_nonzero_mismatch(dst):
    def edit(d):
        d["total_tubeguard_mismatches"] = 1
        for s in d["shapes"]:
            if s["shape"] == "151936x4096":
                s["tubeguard_lmhead_mismatches"] = 1
    mutate_json(os.path.join(dst, "receipts", "fused_verify.json"), edit)


def m05_tubeguard_nan_failclosed_false(dst):
    def edit(d):
        for s in d["shapes"]:
            if s["shape"] == "151936x4096":
                s["tubeguard_nan_failclosed_pass"] = False
    mutate_json(os.path.join(dst, "receipts", "fused_verify.json"), edit)


def m06_dualproj_rel_l2_blowup(dst):
    def edit(d):
        d["shapes"][0]["gpu_dual_vs_cpu_f64_deq_rel_l2"] = 5e-2
    mutate_json(os.path.join(dst, "receipts", "fused_verify.json"), edit)


def m07_wrong_arch_fallback(dst):
    p = os.path.join(dst, "receipts", "arch_selected.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("ARCH_SELECTED=sm_120\n")


def m08_ptxas_nonzero_spill_stores(dst):
    def edit(d):
        for k in sorted(d.keys()):
            if "k_gemv_joint1b46_dualproj" in k:
                d[k]["spill_stores_bytes"] = 16
                break
    mutate_json(os.path.join(dst, "receipts", "ptxas_summary.json"), edit)


def m09_ptxas_dualproj_nonzero_smem(dst):
    def edit(d):
        for k in d:
            if "k_gemv_joint1b46_dualproj" in k:
                d[k]["static_smem_bytes"] = 256
                break
    mutate_json(os.path.join(dst, "receipts", "ptxas_summary.json"), edit)


def m10_sass_ldl_spill_injected(dst):
    def edit(d):
        for k in sorted(d.keys()):
            if "k_gemv_joint1b46_dualproj" in k:
                d[k]["local_load_spills_LDL"] = 1
                break
    mutate_json(os.path.join(dst, "receipts", "sass_summary.json"), edit)


def m11_sass_inner_loop_fwht_shfl_leak(dst):
    def edit(d):
        for k in d:
            if "k_gemv_joint1b46_dualprojILi1E" in k:
                d[k]["SHFL_ops"] = int(d[k]["SHFL_ops"]) + 4
                break
    mutate_json(os.path.join(dst, "receipts", "sass_summary.json"), edit)


def m12_ncu_local_spill_sector(dst):
    def edit(d):
        for entry in d["fused_gemv_raw"]:
            if "k_gemv_joint1b46_dualproj" in entry.get("kernel_name", ""):
                entry["metrics"]["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]["value"] = 4.0
                break
    mutate_json(os.path.join(dst, "receipts", "ncu_summary.json"), edit)


def m13_nvml_missing_landauer_disclaimer(dst):
    def edit(d):
        d["energy_disclaimer"] = "Power sampled from GPU."
    mutate_json(os.path.join(dst, "receipts", "nvml_summary.json"), edit)


def m14_nvml_tampered_j_per_tok(dst):
    def edit(d):
        d["records"][0]["energy_j_per_tok"] = float(d["records"][0]["energy_j_per_tok"]) * 0.5
    mutate_json(os.path.join(dst, "receipts", "energy_and_gates_summary.json"), edit)


def m15_criterion_1_speedup_violation(dst):
    def edit_bench(d):
        for r in d["records"]:
            if r["shape"] == "151936x4096" and r["B"] == 1 and r["arm"] == "arm3_joint1b46_dualproj":
                r["latency_ms"] = float(r["latency_ms"]) * 3.0
                r["achieved_gbps"] = (float(r["effective_bytes"]) / 1e9) / (float(r["latency_ms"]) * 1e-3)
                break
    def edit_eg(d):
        for r in d["records"]:
            if r["shape"] == "151936x4096" and r["B"] == 1 and r["arm"] == "arm3_joint1b46_dualproj":
                r["latency_ms"] = float(r["latency_ms"]) * 3.0
                r["energy_j_per_tok"] = float(r["energy_j_per_tok"]) * 3.0
                r["energy_tok_per_j"] = 1.0 / float(r["energy_j_per_tok"])
                break
    mutate_json(os.path.join(dst, "receipts", "fused_bench.json"), edit_bench)
    mutate_json(os.path.join(dst, "receipts", "energy_and_gates_summary.json"), edit_eg)


def m16_lean_forbidden_axiom_quot_sound(dst):
    p = os.path.join(dst, "lean", "dual_projection_axiom_audit.log")
    with open(p, "r", encoding="utf-8") as f:
        text = f.read()
    text = text.replace("[propext]", "[propext, Quot.sound]", 1)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def m17_lean_sorry_injection(dst):
    p = os.path.join(dst, "lean", "DualProjectionHadamard.lean")
    with open(p, "a", encoding="utf-8") as f:
        f.write("\ntheorem bad_sorry : True := by sorry\n")


def m18_hygiene_home_path_leak(dst):
    p = os.path.join(dst, "receipts", "hardware_toolchain.txt")
    leak = "/" + "home/alice/secret_run\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(leak)


MUTATIONS = [
    ("m01_corrupt_sha256_byte", m01_corrupt_sha256_byte, False, "SHA256 mismatch"),
    ("m02_unhashed_extra_receipt", m02_unhashed_extra_receipt, False, "Unhashed files"),
    ("m03_verify_all_pass_false", m03_verify_all_pass_false, True, "all_pass"),
    ("m04_tubeguard_nonzero_mismatch", m04_tubeguard_nonzero_mismatch, True, "TubeGuard mismatches"),
    ("m05_tubeguard_nan_failclosed_false", m05_tubeguard_nan_failclosed_false, True, "fail-closed"),
    ("m06_dualproj_rel_l2_blowup", m06_dualproj_rel_l2_blowup, True, "out of bound"),
    ("m07_wrong_arch_fallback", m07_wrong_arch_fallback, True, "sm_120a"),
    ("m08_ptxas_nonzero_spill_stores", m08_ptxas_nonzero_spill_stores, True, "spill stores"),
    ("m09_ptxas_dualproj_nonzero_smem", m09_ptxas_dualproj_nonzero_smem, True, "static SMEM"),
    ("m10_sass_ldl_spill_injected", m10_sass_ldl_spill_injected, True, "LDL spill"),
    ("m11_sass_inner_loop_fwht_shfl_leak", m11_sass_inner_loop_fwht_shfl_leak, True, "SHFL mismatch"),
    ("m12_ncu_local_spill_sector", m12_ncu_local_spill_sector, True, "local spill sectors"),
    ("m13_nvml_missing_landauer_disclaimer", m13_nvml_missing_landauer_disclaimer, True, "disclaimer"),
    ("m14_nvml_tampered_j_per_tok", m14_nvml_tampered_j_per_tok, True, "J/tok mismatch"),
    ("m15_criterion_1_speedup_violation", m15_criterion_1_speedup_violation, True, "Criterion 1"),
    ("m16_lean_forbidden_axiom_quot_sound", m16_lean_forbidden_axiom_quot_sound, True, "Forbidden axioms"),
    ("m17_lean_sorry_injection", m17_lean_sorry_injection, True, "sorry"),
    ("m18_hygiene_home_path_leak", m18_hygiene_home_path_leak, True, "Hygiene failure"),
]


def main():
    # First confirm unmodified study passes cleanly
    verifier.run_all_checks(STUDY_DIR)
    passed = 0
    for name, fn, do_rehash, expect_substr in MUTATIONS:
        msg = run_mutation(name, fn, rehash=do_rehash, expect_substr=expect_substr)
        passed += 1
        print(f"  [PASS {passed:02d}/{len(MUTATIONS)}] {name}: caught -> {msg}")
    print(f"MUTATION_SUITE=PASS caught={passed}/{len(MUTATIONS)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (MutationFailure, verifier.VerificationError) as exc:
        sys.stderr.write(f"MUTATION_SUITE_FAIL: {exc}\n")
        sys.exit(1)
