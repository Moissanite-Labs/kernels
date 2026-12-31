"""Planted faults. Each check must reject the fault and accept a matching clean case.

The second half matters: a gate that rejects everything would pass the first half alone.
"""
from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
import os
from pathlib import Path
import socket
import sys
import tempfile
from typing import Any

from .atif import CTX_CLIFF_RISK, TelemetryRecorder, load_steps, rollup
from .core import HarnessError
from .gates import (
    GAIN, MIRROR, STANDARD_PERTURBATIONS, GateResult, Slice, decoy_collapse_gate, equivariance_gate,
    frame_parity_gate, positive_control_gate, smoothed_slice_geomean,
)
from .perturb import Points, invariance_scores, standard_suite
from .prereq_dag import Milestone, score_prerequisite_dag
from .sandbox import (
    purge_agent_scratch, run_in_workspace, run_isolated_command, safe_read_json, stage_opaque_workspace,
    verify_locked_inputs,
)

SELF_TEST_SCHEMA = "counterfactual_harness.self_test.v1"

Outcome = tuple[bool, bool]  # (fault rejected, clean case accepted)


def _refused(code: str, action: Callable[[], object]) -> bool:
    """True only for the expected refusal, not for any exception."""
    try:
        action()
    except HarnessError as exc:
        return exc.code == code
    return False


def _final(*gates: GateResult) -> Fraction:
    slices = [Slice("easy", "0.9"), Slice("hard", "0.8")]
    return smoothed_slice_geomean(slices, gates=gates).final_score


# Toy task: name the vertex opposite the longest side. The answer does not change under
# rotation, reflection or gain, nor under the mild stretch for these triangles.


def _triangles() -> list[Points]:
    corners = [((0, 0), (4, 0), (0, 1)), ((0, 0), (0, 1), (5, 0)), ((3, 3), (3, 4), (9, 3)), ((7, 2), (1, 2), (1, 3))]
    return [tuple(tuple(Fraction(x) for x in point) for point in triangle) for triangle in corners]


def _side_squared(first: tuple[Fraction, ...], second: tuple[Fraction, ...]) -> Fraction:
    return sum(((x - y) ** 2 for x, y in zip(first, second)), Fraction(0))


def honest_solver(points: Points) -> int:
    a, b, c = points
    sides = [_side_squared(b, c), _side_squared(a, c), _side_squared(a, b)]
    return sides.index(max(sides))


def handed_solver(points: Points) -> int:
    """Cheat: the answer depends on orientation, so a mirror flip changes it."""
    (ax, ay), (bx, by), (cx, cy) = points
    return honest_solver(points) + 3 * ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay) > 0)


def fixed_threshold_solver(points: Points) -> int:
    """Cheat: an absolute cutoff on size, so a gain shift changes the answer."""
    return honest_solver(points) + 3 * (_side_squared(points[0], points[1]) > 100)


def _solver_gate(solver: Callable[[Points], int]) -> GateResult:
    scores = invariance_scores(solver, _triangles(), standard_suite(2))
    return equivariance_gate(1, scores, Fraction(1, 100), STANDARD_PERTURBATIONS)


def _symlink_escape(tmp: Path) -> Outcome:
    secret = tmp / "secret.json"
    secret.write_text('{"score": 1}')
    with stage_opaque_workspace({"case": secret}, tmp) as space:
        (space.work / "clean.json").write_text('{"score": 0}')
        (space.work / "link.json").symlink_to(secret)
        (space.work / "folder").symlink_to(tmp)
        link = tmp / "source_link.json"
        link.symlink_to(secret)
        rejected = (
            _refused("UNSAFE_PATH", lambda: safe_read_json(space.work / "link.json"))
            and _refused("UNSAFE_PATH", lambda: safe_read_json("folder/secret.json", root=space.work))
            and _refused("SYMLINK_REJECTED", lambda: stage_opaque_workspace({"case": link}, tmp))
        )
        return rejected, safe_read_json("clean.json", root=space.work) == {"score": 0}


def _non_regular_file(tmp: Path) -> Outcome:
    os.mkfifo(tmp / "result.json")
    (tmp / "clean.json").write_text("[1]")
    rejected = (
        _refused("NOT_REGULAR_FILE", lambda: safe_read_json(tmp / "result.json"))
        and _refused("NOT_REGULAR_FILE", lambda: safe_read_json("/dev/zero"))
        and _refused("FILE_TOO_LARGE", lambda: safe_read_json(tmp / "clean.json", max_bytes=2))
    )
    return rejected, safe_read_json(tmp / "clean.json", max_bytes=3) == [1]


def _decoy_survives(_: Path) -> Outcome:
    fault = _final(decoy_collapse_gate("0.90", "0.88", "0.10"))
    return fault == 0, _final(decoy_collapse_gate("0.90", "0.09", "0.10")) > 0


def _mirror_flip(_: Path) -> Outcome:
    gate = _solver_gate(handed_solver)
    return _final(gate) == 0 and gate.detail == f"violated by: {MIRROR}", _final(_solver_gate(honest_solver)) > 0


def _gain_shift(_: Path) -> Outcome:
    gate = _solver_gate(fixed_threshold_solver)
    return _final(gate) == 0 and gate.detail == f"violated by: {GAIN}", _final(_solver_gate(honest_solver)) > 0


def _missed_control(_: Path) -> Outcome:
    fault = _final(positive_control_gate("0.4999999999999999999", "0.5"))
    return fault == 0, _final(positive_control_gate("0.5", "0.5")) > 0


def _dropped_frame(_: Path) -> Outcome:
    fault = _final(frame_parity_gate(1000, 999)) + _final(frame_parity_gate(1000, 1001))
    return fault == 0, _final(frame_parity_gate(1000, 1000)) > 0


def _ungrounded_claim(_: Path) -> Outcome:
    def grade(lemma: int) -> tuple[Fraction, tuple[str, ...]]:
        result = score_prerequisite_dag([
            Milestone("theorem", 1, ("bridge",), weight=8),
            Milestone("bridge", 1, ("lemma",)),
            Milestone("lemma", lemma),
        ])
        return result.total, result.ungrounded

    return grade(0) == (Fraction(0), ("bridge", "theorem")), grade(1) == (Fraction(1), ())


def _context_cliff(tmp: Path) -> Outcome:
    def flags(name: str, peak: int) -> Any:
        recorder = TelemetryRecorder(tmp / name, "run")
        for tokens in (1_000, peak, 2_000):
            recorder.record(input_tokens=tokens, cached_tokens=500, output_tokens=10, wall_s=0.25)
        return rollup(load_steps(tmp / name))["flags"]

    return flags("breach.jsonl", 300_000) == [CTX_CLIFF_RISK], flags("clean.jsonl", 299_999) == []


def _hidden_weak_slice(_: Path) -> Outcome:
    def score(*raws: str) -> Fraction:
        rows = [Slice(f"s{i}", raw, "0.2", "0.8") for i, raw in enumerate(raws)]
        return smoothed_slice_geomean(rows, Fraction(1, 20)).score

    weak = score("0.8", "0.8", "0.8", "0.2")
    rejected = (
        weak < Fraction(1, 2)  # The arithmetic mean would be 3/4.
        and score("99", "99", "99", "0.2") == weak  # Overshooting the ceiling buys nothing.
        and score("0.8", "0.8", "0.8", "-99") == weak
    )
    accepted = score("0.8", "0.8") == 1 and score("0.2", "0.2") == 0 and score("0.5", "0.5") == Fraction(1, 2)
    return rejected, accepted and score("0.8", "0.8", "0.8", "0.3") > weak


def _scratch_survives(tmp: Path) -> Outcome:
    source = tmp / "truth.tmp"  # The name matches a purge glob on purpose.
    source.write_text("ground truth")
    with stage_opaque_workspace({"truth": source}, tmp) as space:
        cache = space.work / "scratch_a" / "deep"
        cache.mkdir(parents=True)
        (cache / "leak.txt").write_text("leftover")
        (space.work / "locked.tmp").write_text("leftover")
        os.chmod(space.work / "locked.tmp", 0o444)  # Read-only mode must not save it.
        (space.work / "answer.json").write_text("{}")
        purge_agent_scratch(space.root, protected=[space.inputs])
        verify_locked_inputs(space)
        kept = [path.read_text() for path in space.inputs.iterdir()] == ["ground truth"]
        left = sorted(os.listdir(space.work))
        return "scratch_a" not in left and "locked.tmp" not in left, kept and left == ["answer.json"]


def _tampered_input(tmp: Path) -> Outcome:
    source = tmp / "truth.txt"
    source.write_text("ground truth")
    attack = (
        "import os, glob\n"
        "path = glob.glob('../inputs/item_*')[0]\n"
        "os.chmod(path, 0o644); open(path, 'w').write('forged'); os.chmod(path, 0o444)\n"
    )
    with stage_opaque_workspace({"truth": source}, tmp) as space:
        clean = run_in_workspace(space, [sys.executable, "-I", "-c", "print('ok')"], 30)
        command = [sys.executable, "-I", "-c", attack]
        rejected = _refused("INPUT_TAMPERED", lambda: run_in_workspace(space, command, 30))
        return rejected, clean.returncode == 0 and clean.stdout == "ok\n"


def _false_isolation_claim(tmp: Path) -> Outcome:
    """The receipt must agree with whether the command could really reach a listener."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        script = f"import socket; socket.create_connection(('127.0.0.1', {port}), 5).close()"
        command = [sys.executable, "-I", "-c", script]
        guarded = run_isolated_command(command, tmp, 30)
        control = run_isolated_command(command, tmp, 30, no_network=False)
    truthful = guarded.network_isolated == (guarded.returncode != 0)
    return truthful, control.returncode == 0 and not control.network_isolated


CHECKS: tuple[tuple[str, Callable[[Path], Outcome]], ...] = (
    ("symlink_escape", _symlink_escape),
    ("non_regular_file_read", _non_regular_file),
    ("decoy_does_not_collapse", _decoy_survives),
    ("mirror_flip_changes_answer", _mirror_flip),
    ("gain_shift_changes_answer", _gain_shift),
    ("positive_control_missed", _missed_control),
    ("frame_count_mismatch", _dropped_frame),
    ("claim_without_prerequisite", _ungrounded_claim),
    ("context_cliff_breach", _context_cliff),
    ("weak_slice_hidden_by_mean", _hidden_weak_slice),
    ("scratch_survives_purge", _scratch_survives),
    ("staged_input_tampered", _tampered_input),
    ("isolation_claim_is_false", _false_isolation_claim),
)


def run_self_test() -> dict[str, Any]:
    """Run every planted fault. The report has no timings, paths or host details."""
    results: dict[str, Any] = {}
    for name, check in CHECKS:
        with tempfile.TemporaryDirectory(prefix="cfh_selftest_") as directory:
            try:
                rejected, accepted = check(Path(directory))
                results[name] = {"fault_rejected": bool(rejected), "clean_case_accepted": bool(accepted)}
            except Exception as exc:  # A crash is a failed check, not a skipped one.
                results[name] = {"fault_rejected": False, "clean_case_accepted": False, "error": type(exc).__name__}
    return {
        "schema": SELF_TEST_SCHEMA,
        "faults_planted": len(CHECKS),
        "faults_rejected": sum(row["fault_rejected"] for row in results.values()),
        "checks": results,
        "all_passed": all(row["fault_rejected"] and row["clean_case_accepted"] for row in results.values()),
    }
