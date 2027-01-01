#!/usr/bin/env python3
"""Offline verifier for RECEIPT_GPU.json and bench_sm86_rns_tc.py.

Checks internal fields of the archived SM_86 receipt, not the GPU measurements, without requiring CUDA or
PyTorch: schema, zero integer and modular discrepancies, zero-byte VRAM
teardown, uncontrolled-laptop timing labels, accumulator bounds, exact
operation-collapse parity with algebraic_order_rns_engine.py, and absence of
bare assertion statements in the benchmark script.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECEIPT_PATH = ROOT / "RECEIPT_GPU.json"
BENCH_PATH = ROOT / "bench_sm86_rns_tc.py"
ENGINE_PATH = ROOT / "algebraic_order_rns_engine.py"

EXPECTED_SCHEMA = "sm86.rns.int8_tc.receipt.v2"
EXPECTED_TIMING = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
EXPECTED_ALGEBRAS = ("hurwitz", "cl30", "cl06", "cl13", "e8_zorn_mod256")
EXPECTED_SIZES = (256, 512, 1024)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_engine():
    spec = importlib.util.spec_from_file_location("algebraic_order_rns_engine", ENGINE_PATH)
    check(spec is not None and spec.loader is not None, "could not load algebraic_order_rns_engine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_bench_source() -> int:
    source = BENCH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(BENCH_PATH))
    assert_nodes = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
    check(assert_nodes == 0, "bare assert found in bench_sm86_rns_tc.py")
    check("allow_tf32 = False" in source, "allow_tf32 guard missing")
    check(EXPECTED_TIMING in source, "timing class literal missing")
    return assert_nodes


def check_receipt(engine) -> list[str]:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    check(data.get("schema") == EXPECTED_SCHEMA, "unexpected receipt schema")
    check(data.get("timing_class") == EXPECTED_TIMING, "unexpected root timing class")
    check(data.get("compute_capability") == "8.6", "unexpected compute capability")
    check(data.get("max_abs_integer_discrepancy") == 0, "root integer discrepancy nonzero")
    check(data.get("vram_delta_mib") == 0, "vram delta nonzero")
    check(data.get("vram_teardown_bytes") == 0, "vram teardown nonzero")
    check(data.get("compute_apps_after") == 0, "compute apps remained after teardown")
    check(data.get("vram_used_before_mib") == data.get("vram_used_after_mib"), "vram before/after mismatch")

    op_map = data.get("op_collapse", {})
    check(tuple(sorted(op_map.keys())) == tuple(sorted(EXPECTED_ALGEBRAS)), "op_collapse algebra keys")
    for alg in EXPECTED_ALGEBRAS:
        eng_key = "e8_zorn" if alg == "e8_zorn_mod256" else alg
        check(op_map[alg] == engine.OP_COLLAPSE[eng_key], "op_collapse drifted for " + alg)

    cases = data.get("cases", [])
    check(len(cases) == len(EXPECTED_ALGEBRAS) * len(EXPECTED_SIZES), "expected 15 benchmark rows")
    seen_pairs = set()
    max_acc = 0
    for row in cases:
        alg = row["algebra"]
        size = row["N"]
        seen_pairs.add((alg, size))
        check(row.get("timing_class") == EXPECTED_TIMING, "row timing class")
        check(row.get("max_abs_integer_discrepancy") == 0, "row integer discrepancy")
        check(row.get("pure_int_spot_max_abs_discrepancy") == 0, "row pure-int spot discrepancy")
        check(row.get("op_collapse_exact") == op_map[alg]["speedup"], "row speedup label")
        acc = int(row["accumulator_product_bound"])
        check(acc < (1 << 31) and acc < (1 << 53), "row accumulator bound exceeds int32/fp64")
        if acc > max_acc:
            max_acc = acc
        if alg == "e8_zorn_mod256":
            check(row.get("mod256_spot_discrepancy") == 0, "CPU-only mod256 spot discrepancy")
            check(row.get("fused_launches") == 26 and row.get("multiply_count") == 32, "e8 launch counts")
    expected_pairs = {(a, s) for a in EXPECTED_ALGEBRAS for s in EXPECTED_SIZES}
    check(seen_pairs == expected_pairs, "missing (algebra, N) benchmark pair")

    alg_checks = data.get("algebraic_gpu_checks", [])
    check(len(alg_checks) == len(EXPECTED_ALGEBRAS), "expected 5 untimed single-modulus algebra checks")
    seen_algs = set()
    for row in alg_checks:
        alg = row["algebra"]
        seen_algs.add(alg)
        check(row.get("timing_class") == EXPECTED_TIMING, "algebraic check timing class")
        check(row.get("max_abs_integer_discrepancy") == 0, "algebraic check integer discrepancy")
        check(row.get("mod_p_mismatches") == 0, "algebraic check modular mismatch")
        check(int(row["entries"]) == int(row["N"]) * int(row["N"]), "algebraic check entry count")
    check(seen_algs == set(EXPECTED_ALGEBRAS), "missing untimed single-modulus algebra check")

    return [
        "schema %s" % data["schema"],
        "compute_capability %s" % data["compute_capability"],
        "timing_class %s" % data["timing_class"],
        "algebras %d" % len(EXPECTED_ALGEBRAS),
        "benchmark_rows %d" % len(cases),
        "algebraic_gpu_checks %d" % len(alg_checks),
        "max_accumulator_bound %d" % max_acc,
        "max_abs_integer_discrepancy 0",
        "mod_p_mismatches 0",
        "vram_teardown_bytes 0",
        "compute_apps_after 0",
        "bench_bare_asserts 0",
        "RECEIPT_GPU_VERIFY_PASS",
    ]


def main() -> int:
    check_bench_source()
    engine = load_engine()
    sys.stdout.write("\n".join(check_receipt(engine)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
