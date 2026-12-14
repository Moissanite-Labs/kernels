#!/usr/bin/env python3
"""Mutation / tamper-refusal test suite for verify_sm120_study.py.

Zero bare `assert` statements; proves every adversarial tampering mode fails closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def recompute_sha256sums(receipts_dir: Path) -> None:
    lines = []
    for p in sorted(receipts_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    (receipts_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_verifier(verifier: Path, study_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-B", str(verifier), "--study-dir", str(study_dir)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def main() -> int:
    study_src = Path(__file__).resolve().parent.parent
    verifier = study_src / "verify" / "verify_sm120_study.py"

    with tempfile.TemporaryDirectory(prefix="sm120_r5_") as td:
        base_copy = Path(td) / "baseline"
        shutil.copytree(study_src, base_copy)
        r0 = run_verifier(verifier, base_copy)
        require(r0.returncode == 0, f"Baseline copy unexpectedly failed: {r0.stderr}")

        mutations = []

        # M1: Raw byte corruption without updating SHA256SUMS
        m1 = Path(td) / "m1_bad_sha"
        shutil.copytree(study_src, m1)
        p = m1 / "receipts" / "bench_results.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        mutations.append(("M1_sha256_tamper", m1, "SHA-256 mismatch"))

        # M2: Inject a register spill into ncu_summary.json (+ update SHA256SUMS)
        m2 = Path(td) / "m2_spill"
        shutil.copytree(study_src, m2)
        p = m2 / "receipts" / "ncu_summary.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["raw_metrics"][1]["metrics"]["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]["value"] = 1.0
        p.write_text(json.dumps(obj), encoding="utf-8")
        recompute_sha256sums(m2 / "receipts")
        mutations.append(("M2_ncu_spill_injected", m2, "Register spill"))

        # M3: Break CPU-vs-GPU strict IEEE no-FMA zero-mismatch parity
        m3 = Path(td) / "m3_parity"
        shutil.copytree(study_src, m3)
        p = m3 / "receipts" / "diff_pairwise_matrix.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["cpu_ieee_nofma__vs__gpu_strict_nofma_O0"]["total_sign_mismatches"] = 1
        p.write_text(json.dumps(obj), encoding="utf-8")
        recompute_sha256sums(m3 / "receipts")
        mutations.append(("M3_strict_parity_broken", m3, "strict IEEE no-FMA"))

        # M4: Strip NVML board-level energy disclaimer
        m4 = Path(td) / "m4_disclaimer"
        shutil.copytree(study_src, m4)
        p = m4 / "receipts" / "energy_per_kernel.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["energy_disclaimer"] = ""
        p.write_text(json.dumps(obj), encoding="utf-8")
        recompute_sha256sums(m4 / "receipts")
        mutations.append(("M4_missing_energy_disclaimer", m4, "energy_disclaimer"))

        # M5: Corrupt SASS opcode contract (remove DFMA from k_schur_fp64 default_fma)
        m5 = Path(td) / "m5_sass_dfma"
        shutil.copytree(study_src, m5)
        p = m5 / "receipts" / "sass_summary.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        for k, v in obj["sass_diff_default_fma.txt"].items():
            if "k_schur_fp64" in k:
                v["DFMA_ops"] = 0
        p.write_text(json.dumps(obj), encoding="utf-8")
        recompute_sha256sums(m5 / "receipts")
        mutations.append(("M5_sass_dfma_corrupted", m5, "k_schur_fp64 FMA SASS"))

        # M6: Corrupt exact witness replay in diff_default_fma.json
        m6 = Path(td) / "m6_witness"
        shutil.copytree(study_src, m6)
        p = m6 / "receipts" / "diff_default_fma.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["families"]["schur_fp64"]["witness"]["gpu"] = 999.0
        p.write_text(json.dumps(obj), encoding="utf-8")
        recompute_sha256sums(m6 / "receipts")
        mutations.append(("M6_witness_replay_corrupted", m6, "DFMA replay mismatch"))

        # M7: Drop a required file from receipts/ without updating SHA256SUMS
        m7 = Path(td) / "m7_missing_file"
        shutil.copytree(study_src, m7)
        (m7 / "receipts" / "sass_witnesses.txt").unlink()
        mutations.append(("M7_missing_receipt", m7, "missing on disk"))

        for name, mdir, expected_err in mutations:
            r = run_verifier(verifier, mdir)
            require(r.returncode != 0, f"Mutation {name} was NOT rejected!")
            require(
                expected_err in r.stderr,
                f"Mutation {name} rejected for wrong reason: expected {expected_err!r} in {r.stderr!r}",
            )

    print(f"SM120_STUDY_R5_PASS=1 mutations_rejected={len(mutations)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"SM120_STUDY_R5_FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
