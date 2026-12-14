#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""20 fail-closed mutation tests for the Blackwell sm_120a K8V4-FWHT x Joint1b 4/6 verifier.

Every mutation clones the study directory to a temporary workspace, injects a targeted
tamper (re-hashing SHA256SUMS for semantic mutations so each downstream invariant is
exercised independently), and verifies that verify_sm120_k8v4_joint1b46.py rejects it
with a non-zero exit code. Contains zero bare `assert` statements.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable


BENCH_DIR = Path(__file__).resolve().parent.parent
VERIFIER = BENCH_DIR / "verify" / "verify_sm120_k8v4_joint1b46.py"


class MutationSuiteError(RuntimeError):
    """Fail-closed error (never stripped under Python -O)."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise MutationSuiteError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def rehash_receipts(receipts_dir: Path) -> None:
    lines = []
    for p in sorted(receipts_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{sha256_file(p)}  {p.name}")
    (receipts_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_verifier(target_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-I", "-B", str(VERIFIER), "--benchmark-dir", str(target_dir)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def mut01_sha256_tamper_unrehashed(d: Path) -> None:
    p = d / "receipts" / "verify_raw.json"
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")


def mut02_sha256_missing_required(d: Path) -> None:
    p = d / "receipts" / "SHA256SUMS"
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if "nvml_power_10hz.csv" not in ln]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mut03_gpu_env_non_blackwell(d: Path) -> None:
    p = d / "receipts" / "gpu_env.txt"
    p.write_text(p.read_text(encoding="utf-8").replace("12.0", "8.9"), encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut04_ptxas_nonzero_spill(d: Path) -> None:
    p = d / "receipts" / "ptxas_build.log"
    p.write_text(
        p.read_text(encoding="utf-8").replace("0 bytes spill stores", "16 bytes spill stores", 1),
        encoding="utf-8",
    )
    rehash_receipts(d / "receipts")


def mut05_ptxas_wrong_arch(d: Path) -> None:
    p = d / "receipts" / "ptxas_build.log"
    p.write_text(p.read_text(encoding="utf-8").replace("'sm_120a'", "'sm_90a'", 1), encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut06_sass_stl_spill(d: Path) -> None:
    p = d / "receipts" / "sass_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["total_stl"] = 1
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut07_sass_zero_f2fp(d: Path) -> None:
    p = d / "receipts" / "sass_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["flashdecode_k8v4_fwht_f2fp"] = 0
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut08_sanitizer_memcheck_error(d: Path) -> None:
    p = d / "receipts" / "sanitizer_memcheck.log"
    p.write_text(
        p.read_text(encoding="utf-8").replace("ERROR SUMMARY: 0 errors", "ERROR SUMMARY: 1 errors"),
        encoding="utf-8",
    )
    rehash_receipts(d / "receipts")


def mut09_sanitizer_racecheck_missing(d: Path) -> None:
    p = d / "receipts" / "sanitizer_racecheck.log"
    lines = [
        ln
        for ln in p.read_text(encoding="utf-8").splitlines()
        if "ERROR SUMMARY" not in ln and "RACECHECK SUMMARY" not in ln
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut10_oracle_all_pass_false(d: Path) -> None:
    p = d / "receipts" / "verify_raw.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["all_pass"] = False
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut11_oracle_fp4_codec_mismatch(d: Path) -> None:
    p = d / "receipts" / "verify_raw.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["fp4_codec_mismatches"] = 1
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut12_quality_holm_tamper(d: Path) -> None:
    p = d / "receipts" / "sm120_k8v4_joint1b46_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["quality_pooled_p_holm"]["fwht_kl_vs_k4v8"] = 0.25
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut13_quality_gate1_flip_tamper(d: Path) -> None:
    p = d / "receipts" / "sm120_k8v4_joint1b46_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["gates"]["gate1_softmax_key_cliff_and_cure"]["pass"] = not obj["gates"][
        "gate1_softmax_key_cliff_and_cure"
    ]["pass"]
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut14_nvml_csv_power_tamper(d: Path) -> None:
    p = d / "receipts" / "nvml_power_10hz.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        parts = ln.split(",")
        parts[3] = f"{float(parts[3]) * 1.35:.3f}"
        out.append(",".join(parts))
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut15_nvml_missing_disclaimer(d: Path) -> None:
    p = d / "receipts" / "nvml_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["energy_disclaimer"] = "removed"
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut16_bench_speedup_inflation(d: Path) -> None:
    p = d / "receipts" / "sm120_k8v4_joint1b46_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["attention_comparisons"][0]["k8v4_fwht_vs_bf16_speedup"] += 0.5
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut17_layer_j_per_tok_tamper(d: Path) -> None:
    p = d / "receipts" / "sm120_k8v4_joint1b46_summary.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["layer_comparisons"][0]["braided_energy_j_per_tok"] *= 0.5
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    rehash_receipts(d / "receipts")


def mut18_lean_classical_choice_axiom(d: Path) -> None:
    p = d / "receipts" / "k8v4_softmax_tube_axiom_audit.log"
    p.write_text(
        p.read_text(encoding="utf-8").replace("[propext]", "[propext, Classical.choice]", 1),
        encoding="utf-8",
    )
    rehash_receipts(d / "receipts")


def mut19_lean_sorry_in_source(d: Path) -> None:
    p = d / "lean" / "K8V4SoftmaxTubeLaw.lean"
    p.write_text(
        p.read_text(encoding="utf-8") + "\ntheorem injected_gap : True := by sorry\n",
        encoding="utf-8",
    )


def mut20_lean_dot_lake_dir_present(d: Path) -> None:
    (d / "lean" / ".lake").mkdir(parents=True, exist_ok=True)


MUTATIONS: list[tuple[str, Callable[[Path], None]]] = [
    ("mut01_sha256_tamper_unrehashed", mut01_sha256_tamper_unrehashed),
    ("mut02_sha256_missing_required", mut02_sha256_missing_required),
    ("mut03_gpu_env_non_blackwell", mut03_gpu_env_non_blackwell),
    ("mut04_ptxas_nonzero_spill", mut04_ptxas_nonzero_spill),
    ("mut05_ptxas_wrong_arch", mut05_ptxas_wrong_arch),
    ("mut06_sass_stl_spill", mut06_sass_stl_spill),
    ("mut07_sass_zero_f2fp", mut07_sass_zero_f2fp),
    ("mut08_sanitizer_memcheck_error", mut08_sanitizer_memcheck_error),
    ("mut09_sanitizer_racecheck_missing", mut09_sanitizer_racecheck_missing),
    ("mut10_oracle_all_pass_false", mut10_oracle_all_pass_false),
    ("mut11_oracle_fp4_codec_mismatch", mut11_oracle_fp4_codec_mismatch),
    ("mut12_quality_holm_tamper", mut12_quality_holm_tamper),
    ("mut13_quality_gate1_flip_tamper", mut13_quality_gate1_flip_tamper),
    ("mut14_nvml_csv_power_tamper", mut14_nvml_csv_power_tamper),
    ("mut15_nvml_missing_disclaimer", mut15_nvml_missing_disclaimer),
    ("mut16_bench_speedup_inflation", mut16_bench_speedup_inflation),
    ("mut17_layer_j_per_tok_tamper", mut17_layer_j_per_tok_tamper),
    ("mut18_lean_classical_choice_axiom", mut18_lean_classical_choice_axiom),
    ("mut19_lean_sorry_in_source", mut19_lean_sorry_in_source),
    ("mut20_lean_dot_lake_dir_present", mut20_lean_dot_lake_dir_present),
]


def main() -> int:
    # Baseline must pass first
    base = run_verifier(BENCH_DIR)
    require(
        base.returncode == 0,
        f"baseline verifier failed before mutations: rc={base.returncode} stderr={base.stderr}",
    )

    tmp_base = "/var/tmp" if Path("/var/tmp").is_dir() else None
    passed = 0
    for name, mut_fn in MUTATIONS:
        with tempfile.TemporaryDirectory(prefix=f"k8v4_{name}_", dir=tmp_base) as tmp:
            clone = Path(tmp) / "sm120_k8v4_joint1b46"
            shutil.copytree(BENCH_DIR, clone)
            mut_fn(clone)
            res = run_verifier(clone)
            require(
                res.returncode != 0,
                f"mutation {name} was NOT caught by verifier (stdout={res.stdout!r})",
            )
            require(
                "VERIFICATION_FAILED:" in res.stderr,
                f"mutation {name} exited {res.returncode} without VERIFICATION_FAILED banner: {res.stderr!r}",
            )
            passed += 1

    print(f"SM120_K8V4_JOINT1B46_MUTATIONS_PASS=1 caught={passed}/{len(MUTATIONS)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MutationSuiteError as exc:
        print(f"MUTATION_SUITE_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
