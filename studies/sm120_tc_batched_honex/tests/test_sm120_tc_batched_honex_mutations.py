#!/usr/bin/env python3
"""Fail-closed adversarial mutation test suite for the Blackwell sm_120a
batched Dual-Projection Tensor-Core MMA + Hone-X 24B verifier.

Runs cleanly under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`
with zero bare `assert` statements."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable


def load_verifier(study_dir: Path):
    vpath = study_dir / "verify" / "verify_sm120_tc_batched_honex.py"
    spec = importlib.util.spec_from_file_location("verify_sm120_tc_batched_honex", vpath)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load verifier from {vpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rehash_receipts(rdir: Path) -> None:
    lines: list[str] = []
    for p in sorted(rdir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.name}")
    (rdir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_mutation(
    study_dir: Path,
    verifier_mod,
    name: str,
    mutate_fn: Callable[[Path], None],
    *,
    rehash: bool = True,
) -> None:
    with tempfile.TemporaryDirectory(prefix="sm120_tc_mut_") as td:
        tmp_study = Path(td) / "study"
        shutil.copytree(study_dir / "receipts", tmp_study / "receipts")
        shutil.copytree(study_dir / "lean", tmp_study / "lean")
        mutate_fn(tmp_study)
        if rehash:
            rehash_receipts(tmp_study / "receipts")
        try:
            verifier_mod.verify_receipts_and_cross_check(tmp_study)
        except verifier_mod.VerificationError:
            return
        raise RuntimeError(f"Mutation '{name}' FAILED to trigger VerificationError!")


def main() -> int:
    study_dir = Path(__file__).resolve().parent.parent
    vmod = load_verifier(study_dir)

    # 0. Exact math oracle + baseline clean receipts must PASS
    vmod.verify_exact_math_oracles()
    vmod.verify_receipts_and_cross_check(study_dir)

    mutations: list[tuple[str, Callable[[Path], None], bool]] = [
        # 1. Corrupt 1 byte without rehashing -> SHA256SUMS must catch
        (
            "m01_sha256_tamper",
            lambda d: (d / "receipts" / "verify_raw.json").write_text(
                (d / "receipts" / "verify_raw.json").read_text(encoding="utf-8") + " ",
                encoding="utf-8",
            ),
            False,
        ),
        # 2. Drop one line from SHA256SUMS -> missing file coverage caught
        (
            "m02_sha256_missing_entry",
            lambda d: (d / "receipts" / "SHA256SUMS").write_text(
                "\n".join(
                    (d / "receipts" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()[1:]
                )
                + "\n",
                encoding="utf-8",
            ),
            False,
        ),
        # 3. Extra unhashed file in receipts/
        (
            "m03_extra_unhashed_file",
            lambda d: (d / "receipts" / "stray_file.txt").write_text("rogue\n", encoding="utf-8"),
            False,
        ),
        # 4. Inject non-zero ptxas spill stores
        (
            "m04_ptxas_spill_stores",
            lambda d: (d / "receipts" / "ptxas_build.log").write_text(
                (d / "receipts" / "ptxas_build.log")
                .read_text(encoding="utf-8")
                .replace("0 bytes spill stores, 0 bytes spill loads", "32 bytes spill stores, 0 bytes spill loads", 1),
                encoding="utf-8",
            ),
            True,
        ),
        # 5. Inject non-zero ptxas spill loads
        (
            "m05_ptxas_spill_loads",
            lambda d: (d / "receipts" / "ptxas_build.log").write_text(
                (d / "receipts" / "ptxas_build.log")
                .read_text(encoding="utf-8")
                .replace("0 bytes spill stores, 0 bytes spill loads", "0 bytes spill stores, 16 bytes spill loads", 1),
                encoding="utf-8",
            ),
            True,
        ),
        # 6. Strip all HMMA instructions from SASS dump
        (
            "m06_sass_zero_hmma",
            lambda d: (d / "receipts" / "sass_dump.txt").write_text(
                (d / "receipts" / "sass_dump.txt").read_text(encoding="utf-8").replace("HMMA", "NOPX"),
                encoding="utf-8",
            ),
            True,
        ),
        # 7. Inject LDL spill instruction into Tensor-Core SASS
        (
            "m07_sass_inject_ldl",
            lambda d: (d / "receipts" / "sass_dump.txt").write_text(
                (d / "receipts" / "sass_dump.txt")
                .read_text(encoding="utf-8")
                .replace("HMMA.", "LDL.E R2, [R4];\n        /*0000*/ HMMA.", 1),
                encoding="utf-8",
            ),
            True,
        ),
        # 8. Inject SHFL inside pure TC GEMM kernel
        (
            "m08_sass_inject_shfl_in_tc_gemm",
            lambda d: (d / "receipts" / "sass_dump.txt").write_text(
                (d / "receipts" / "sass_dump.txt")
                .read_text(encoding="utf-8")
                .replace("k_gemm_tc_joint1b46", "k_gemm_tc_joint1b46\n        /*0010*/ SHFL.BFLY PT, R0, R0, 0x1, 0x1f;", 1),
                encoding="utf-8",
            ),
            True,
        ),
        # 9. Non-zero compute-sanitizer memcheck error
        (
            "m09_memcheck_error",
            lambda d: (d / "receipts" / "memcheck.log").write_text(
                (d / "receipts" / "memcheck.log")
                .read_text(encoding="utf-8")
                .replace("ERROR SUMMARY: 0 errors", "ERROR SUMMARY: 1 errors", 1),
                encoding="utf-8",
            ),
            True,
        ),
        # 10. Truncate memcheck runs below 3
        (
            "m10_memcheck_truncated",
            lambda d: (d / "receipts" / "memcheck.log").write_text(
                "========= ERROR SUMMARY: 0 errors\n",
                encoding="utf-8",
            ),
            True,
        ),
        # 11. Flip verify_raw all_pass to False
        (
            "m11_verify_raw_fail",
            lambda d: _patch_json(d / "receipts" / "verify_raw.json", lambda j: j.__setitem__("all_pass", False)),
            True,
        ),
        # 12. Inject 1 Hone-X streaming parity mismatch
        (
            "m12_honex_parity_mismatch",
            lambda d: _patch_json(
                d / "receipts" / "honex_stream_parity.json",
                lambda j: j["runs"][0].__setitem__("mismatches", 1),
            ),
            True,
        ),
        # 13. Reduce Hone-X streamed tokens below 10,000
        (
            "m13_honex_tokens_below_10k",
            lambda d: _patch_json(
                d / "receipts" / "honex_stream_parity.json",
                lambda j: j["runs"][0].__setitem__("tokens_per_seq", 5000),
            ),
            True,
        ),
        # 14. Zero out NaN/Inf fail-closed injections
        (
            "m14_honex_zero_nan_injections",
            lambda d: _patch_json(
                d / "receipts" / "honex_stream_parity.json",
                lambda j: j["runs"][0].__setitem__("injected_nonfinite", 0),
            ),
            True,
        ),
        # 15. Tamper Hone-X state size away from 24 bytes
        (
            "m15_honex_state_size_32",
            lambda d: _patch_json(
                d / "receipts" / "honex_stream_parity.json",
                lambda j: j.__setitem__("state_sizeof_bytes", 32),
            ),
            True,
        ),
        # 16. Inflate summary speedup without changing raw bench_raw.json
        (
            "m16_summary_speedup_forgery",
            lambda d: _patch_json(
                d / "receipts" / "sm120_tc_batched_honex_summary.json",
                lambda j: j["comparison_table"][0].__setitem__("tc_j1b_vs_cublas_x", 9.999),
            ),
            True,
        ),
        # 17. Flip KG1 verdict in summary against raw data
        (
            "m17_kg1_verdict_forgery",
            lambda d: _patch_json(
                d / "receipts" / "sm120_tc_batched_honex_summary.json",
                lambda j: j["kill_gates"]["KG1"].__setitem__(
                    "verdict", "FAIL" if j["kill_gates"]["KG1"]["verdict"] == "PASS" else "PASS"
                ),
            ),
            True,
        ),
        # 18. Blank out NVML board-rail disclaimer
        (
            "m18_missing_nvml_disclaimer",
            lambda d: _patch_json(
                d / "receipts" / "sm120_tc_batched_honex_summary.json",
                lambda j: j.__setitem__("nvml_power_disclaimer", ""),
            ),
            True,
        ),
        # 19. Inject Classical.choice into Lean axiom audit log
        (
            "m19_lean_disallowed_axiom",
            lambda d: (d / "receipts" / "batched_dual_projection_honex_axiom_audit.log").write_text(
                (d / "receipts" / "batched_dual_projection_honex_axiom_audit.log")
                .read_text(encoding="utf-8")
                .replace("[propext]", "[propext, Classical.choice]", 1),
                encoding="utf-8",
            ),
            True,
        ),
        # 20. Inject sorry into Lean source file
        (
            "m20_lean_source_sorry",
            lambda d: (d / "lean" / "BatchedDualProjectionHoneX.lean").write_text(
                (d / "lean" / "BatchedDualProjectionHoneX.lean").read_text(encoding="utf-8")
                + "\ntheorem rogue_sorry : True := sorry\n",
                encoding="utf-8",
            ),
            True,
        ),
    ]

    for name, fn, rehash in mutations:
        run_mutation(study_dir, vmod, name, fn, rehash=rehash)

    print(json.dumps({"status": "PASS", "mutations_caught": len(mutations)}))
    return 0


def _patch_json(path: Path, fn: Callable[[dict], None]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
