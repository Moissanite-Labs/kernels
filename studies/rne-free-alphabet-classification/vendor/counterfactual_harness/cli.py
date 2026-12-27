"""Command line: ``grade``, ``self-test`` and ``atif-rollup``.

Exit codes: 0 success, 1 a gate or self-test check failed, 2 the input was refused.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import sys

from .atif import DEFAULT_CTX_THRESHOLD, load_steps, rollup
from .core import HarnessError, canonical_json, parse_strict_json
from .gates import grade_verdict
from .sandbox import DEFAULT_MAX_JSON_BYTES, probe_network_isolation, read_regular_bytes
from .selftest import run_self_test


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="counterfactual_harness", description="Exact, fail-closed grading for untrusted submissions."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    grade = commands.add_parser("grade", help="run the gates and slice score on a verdict file")
    grade.add_argument("verdict", help="path to a verdict JSON file")
    commands.add_parser("self-test", help="plant known faults and confirm that each is rejected")
    telemetry = commands.add_parser("atif-rollup", help="summarise a telemetry JSONL file")
    telemetry.add_argument("log", help="path to a telemetry JSONL file")
    telemetry.add_argument("--ctx-threshold", type=int, default=DEFAULT_CTX_THRESHOLD, metavar="TOKENS")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "grade":
            raw = read_regular_bytes(args.verdict, DEFAULT_MAX_JSON_BYTES)
            report = grade_verdict(parse_strict_json(raw, exact=True))
            report["verdict_sha256"] = hashlib.sha256(raw).hexdigest()
            passed = report["all_gates_passed"]
        elif args.command == "self-test":
            report = run_self_test()
            passed = report["all_passed"]
            # Depends on the host, so it stays out of the reproducible receipt.
            isolation = probe_network_isolation()
            print(f"network isolation: {isolation[0] if isolation else 'unavailable'}", file=sys.stderr)
        else:
            report = rollup(load_steps(args.log), args.ctx_threshold)
            passed = True
    except HarnessError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(canonical_json(report))
    return 0 if passed else 1
