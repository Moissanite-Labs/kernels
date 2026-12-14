#!/usr/bin/env python3
"""Strict non-vacuous mutation test suite (>=22 mutants) for Blackwell sm_120a Joint1b x 4/6 & Dekker det2x2 study.

Runs offline on receipts/ in a temporary copy (zero side effects) with 3-mode Python parity
(-I -B, -I -O -B, -I -B -W error) and zero bare asserts.
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import struct
import sys
import tempfile

VERIFY_DIR = pathlib.Path(__file__).resolve().parent.parent / "verify"
if str(VERIFY_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFY_DIR))

import verify_sm120_joint1b_dekker as verifier


def _fail(msg):
    raise RuntimeError(msg)


def _rehash_dir(rdir):
    """Recompute SHA256SUMS inside a mutated temporary receipt directory so semantic checks fire."""
    sums_path = rdir / "SHA256SUMS"
    orig_lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    new_lines = []
    for ln in orig_lines:
        _, rel = ln.split(None, 1)
        p = rdir / rel
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            new_lines.append(f"{h}  {rel}")
    sums_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _mutate_json(rdir, fname, fn, rehash=True):
    p = rdir / fname
    data = json.loads(p.read_text(encoding="utf-8"))
    fn(data)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if rehash:
        _rehash_dir(rdir)


def _flip_hex_f32(hx):
    v = struct.unpack("<f", struct.pack("<I", int(hx, 16)))[0]
    nv = v + 1.25 if v != 0.0 else 0.75
    return f"{struct.unpack('<I', struct.pack('<f', nv))[0]:08x}"


def _negate_hex_f32(hx):
    u = int(hx, 16) ^ 0x80000000
    if (u & 0x7FFFFFFF) == 0:
        u = 0x3F800000
    return f"{u:08x}"


def _negate_hex_f64(hx):
    u = int(hx, 16) ^ 0x8000000000000000
    if (u & 0x7FFFFFFFFFFFFFFF) == 0:
        u = 0x3FF0000000000000
    return f"{u:016x}"


def build_mutants():
    """Return list of (name, mutator_fn) pairs; each must cause verify_all to fail with VerificationError."""

    def m01_corrupt_sha256_entry(rdir):
        p = rdir / "SHA256SUMS"
        lines = p.read_text(encoding="utf-8").splitlines()
        h, rel = lines[0].split(None, 1)
        bad_h = ("0" if h[0] != "0" else "1") + h[1:]
        lines[0] = f"{bad_h}  {rel}"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def m02_drop_required_file_from_sha256(rdir):
        p = rdir / "SHA256SUMS"
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if "dekker_verify.json" not in ln]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def m03_fp4_codec_mismatch(rdir):
        _mutate_json(rdir, "joint1b_verify.json", lambda d: d.__setitem__("fp4_codec_mismatches", 1))

    def m04_joint1b_cpu_gpu_bypass_mismatch(rdir):
        _mutate_json(
            rdir,
            "joint1b_verify.json",
            lambda d: d.__setitem__("joint1b_46_bypass_mismatches", 1),
        )

    def m05_witness_bypass_bit_flipped(rdir):
        def fn(d):
            d["gpu_witness_batch"]["gpu_bypass"][0] ^= 1
        _mutate_json(rdir, "joint1b_verify.json", fn)

    def m06_witness_select4_bit_flipped(rdir):
        def fn(d):
            d["gpu_witness_batch"]["gpu_select4"][3] ^= 1
        _mutate_json(rdir, "joint1b_verify.json", fn)

    def m07_witness_mu_fp16_corrupted(rdir):
        def fn(d):
            d["gpu_witness_batch"]["gpu_mu_fp16"][1] ^= 0x0040
        _mutate_json(rdir, "joint1b_verify.json", fn)

    def m08_witness_dequant_hex_corrupted(rdir):
        def fn(d):
            d["gpu_witness_batch"]["gpu_dq_hex"][5] = _flip_hex_f32(d["gpu_witness_batch"]["gpu_dq_hex"][5])
        _mutate_json(rdir, "joint1b_verify.json", fn)

    def m09_walsh_pair_unseparated(rdir):
        def fn(d):
            d["walsh_equal_multiset_trap"]["joint1b_46_bypass_pair"] = [1, 1]
        _mutate_json(rdir, "joint1b_verify.json", fn)

    def m10_joint1b_loses_one_regime(rdir):
        def fn(d):
            arms = d["regimes"]["attention_sink_1sparse"]["arms"]
            for row in arms:
                if row["arm"] == "k_joint1b_mcfwht_46":
                    row["rec_rel_l2"] = 0.99
        _mutate_json(rdir, "joint1b_accuracy.json", fn)

    def m11_super_multiplicative_synergy_broken(rdir):
        def fn(d):
            d["regimes"]["mixed_transformer_layer_50_50"]["interaction_rho_joint"] = 1.05
        _mutate_json(rdir, "joint1b_accuracy.json", fn)

    def m12_dekker_twotier_f32_sign_flip(rdir):
        def fn(d):
            for row in d["fp32_results"]:
                if row["kernel"] == "k_det2x2_dekker_twotier_f32":
                    row["sign_flips_either"] = 1
        _mutate_json(rdir, "dekker_verify.json", fn)

    def m13_dekker_twotier_f64_antisym_violation(rdir):
        def fn(d):
            for row in d["fp64_results"]:
                if row["kernel"] == "k_det2x2_dekker_twotier_f64":
                    row["antisym_value_violations"] = 1
        _mutate_json(rdir, "dekker_verify.json", fn)

    def m14_dekker_f32_witness_sign_corrupted(rdir):
        def fn(d):
            for w in d["gpu_witnesses_f32"]:
                a, b, c, dd = w["abcd"]
                if a * dd - b * c != 0:
                    w["dekker_fwd_hex"] = _negate_hex_f32(w["dekker_fwd_hex"])
                    return
        _mutate_json(rdir, "dekker_verify.json", fn)

    def m15_dekker_f64_witness_antisym_corrupted(rdir):
        def fn(d):
            for w in d["gpu_witnesses_f64"]:
                a, b, c, dd = w["abcd"]
                if a * dd - b * c != 0:
                    w["dekker_swp_hex"] = w["dekker_fwd_hex"]
                    return
        _mutate_json(rdir, "dekker_verify.json", fn)

    def m16_fma_vacuity_zero_breaks(rdir):
        def fn(d):
            for row in d["fp32_results"]:
                if row["kernel"] == "k_det2x2_fma_default_f32":
                    row["antisym_value_violations"] = 0
        _mutate_json(rdir, "dekker_verify.json", fn)

    def m17_sass_joint1b_ldl_spill_injected(rdir):
        def fn(d):
            for k, v in d["joint1b_fouroversix_nvfp4_bench"].items():
                if "k_joint1b_mcfwht_46" in k and "dequant" not in k:
                    v["local_load_spills_LDL"] = 2
        _mutate_json(rdir, "sass_summary.json", fn)

    def m18_sass_missing_e2m1_op(rdir):
        def fn(d):
            for k, v in d["joint1b_fouroversix_nvfp4_bench"].items():
                if "k_joint1b_mcfwht_46" in k and "dequant" not in k:
                    v["E2M1_ops"] = 0
        _mutate_json(rdir, "sass_summary.json", fn)

    def m19_sass_strict_nofma_has_ffma(rdir):
        def fn(d):
            for k, v in d["dekker_equivariant_det2x2_bench"].items():
                if "k_det2x2_strict_nofma_f32" in k:
                    v["FFMA_ops"] = 1
        _mutate_json(rdir, "sass_summary.json", fn)

    def m20_ncu_nonzero_static_smem(rdir):
        def fn(d):
            d["joint1b_raw"][0]["metrics"]["launch__shared_mem_per_block_static"]["value"] = 256.0
        _mutate_json(rdir, "ncu_summary.json", fn)

    def m21_ncu_nonzero_local_spill_sectors(rdir):
        def fn(d):
            d["dekker_raw"][0]["metrics"]["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]["value"] = 4.0
        _mutate_json(rdir, "ncu_summary.json", fn)

    def m22_energy_disclaimer_removed(rdir):
        def fn(d):
            d["energy_disclaimer"] = "removed"
        _mutate_json(rdir, "energy_summary.json", fn)

    def m23_wrong_sm_arch(rdir):
        (rdir / "arch_selected.txt").write_text("sm_89\n", encoding="utf-8")
        _rehash_dir(rdir)

    def m24_kahan_sign_flip_injected(rdir):
        def fn(d):
            for row in d["fp64_results"]:
                if row["kernel"] == "k_det2x2_kahan_fma_f64":
                    row["sign_flips_either"] = 1
        _mutate_json(rdir, "dekker_verify.json", fn)

    return [
        ("m01_corrupt_sha256_entry", m01_corrupt_sha256_entry),
        ("m02_drop_required_file_from_sha256", m02_drop_required_file_from_sha256),
        ("m03_fp4_codec_mismatch", m03_fp4_codec_mismatch),
        ("m04_joint1b_cpu_gpu_bypass_mismatch", m04_joint1b_cpu_gpu_bypass_mismatch),
        ("m05_witness_bypass_bit_flipped", m05_witness_bypass_bit_flipped),
        ("m06_witness_select4_bit_flipped", m06_witness_select4_bit_flipped),
        ("m07_witness_mu_fp16_corrupted", m07_witness_mu_fp16_corrupted),
        ("m08_witness_dequant_hex_corrupted", m08_witness_dequant_hex_corrupted),
        ("m09_walsh_pair_unseparated", m09_walsh_pair_unseparated),
        ("m10_joint1b_loses_one_regime", m10_joint1b_loses_one_regime),
        ("m11_super_multiplicative_synergy_broken", m11_super_multiplicative_synergy_broken),
        ("m12_dekker_twotier_f32_sign_flip", m12_dekker_twotier_f32_sign_flip),
        ("m13_dekker_twotier_f64_antisym_violation", m13_dekker_twotier_f64_antisym_violation),
        ("m14_dekker_f32_witness_sign_corrupted", m14_dekker_f32_witness_sign_corrupted),
        ("m15_dekker_f64_witness_antisym_corrupted", m15_dekker_f64_witness_antisym_corrupted),
        ("m16_fma_vacuity_zero_breaks", m16_fma_vacuity_zero_breaks),
        ("m17_sass_joint1b_ldl_spill_injected", m17_sass_joint1b_ldl_spill_injected),
        ("m18_sass_missing_e2m1_op", m18_sass_missing_e2m1_op),
        ("m19_sass_strict_nofma_has_ffma", m19_sass_strict_nofma_has_ffma),
        ("m20_ncu_nonzero_static_smem", m20_ncu_nonzero_static_smem),
        ("m21_ncu_nonzero_local_spill_sectors", m21_ncu_nonzero_local_spill_sectors),
        ("m22_energy_disclaimer_removed", m22_energy_disclaimer_removed),
        ("m23_wrong_sm_arch", m23_wrong_sm_arch),
        ("m24_kahan_sign_flip_injected", m24_kahan_sign_flip_injected),
    ]


def run_suite(receipts_dir):
    src = pathlib.Path(receipts_dir)
    baseline = verifier.verify_all(src)
    if baseline.get("status") != "PASS":
        _fail("Baseline receipts did not pass before mutation suite")

    mutants = build_mutants()
    killed = 0
    details = []
    for name, mutator in mutants:
        with tempfile.TemporaryDirectory(prefix=f"mut_{name}_") as td:
            dst = pathlib.Path(td) / "receipts"
            shutil.copytree(src, dst)
            mutator(dst)
            try:
                verifier.verify_all(dst)
            except verifier.VerificationError as exc:
                killed += 1
                details.append({"mutant": name, "killed": True, "reason": str(exc)})
            else:
                _fail(f"SURVIVING MUTANT: {name} was NOT caught by verify_all!")

    if killed != len(mutants):
        _fail(f"Mutation kill count mismatch: {killed}/{len(mutants)}")
    return {"status": "PASS", "mutants_total": len(mutants), "mutants_killed": killed, "details": details}


def main():
    ap = argparse.ArgumentParser(description="Run strict non-vacuous mutation suite for sm_120a Joint1b & Dekker receipts.")
    default_receipts = pathlib.Path(__file__).resolve().parent.parent / "receipts"
    ap.add_argument("--receipts-dir", type=pathlib.Path, default=default_receipts)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_suite(args.receipts_dir)
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(f"SM120_JOINT1B_DEKKER_MUTATIONS=PASS killed={res['mutants_killed']}/{res['mutants_total']}")


if __name__ == "__main__":
    main()
