"""Token and step telemetry in append-only JSONL, with a small rollup.

ATIF is the Agent Trajectory Interchange Format. These records cover only its usage
numbers: tokens, steps and time. ``input_tokens`` is the whole prompt for one step and
includes ``cached_tokens``. Some providers report the two separately; add them first.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
import re
import stat
from typing import Any

from .core import HarnessError, canonical_json, parse_strict_json, require
from .gates import decimal_text
from .sandbox import PathLike, read_regular_bytes

STEP_SCHEMA = "counterfactual_harness.atif_step.v1"
ROLLUP_SCHEMA = "counterfactual_harness.atif_rollup.v1"
CTX_CLIFF_RISK = "CTX_CLIFF_RISK"
DEFAULT_CTX_THRESHOLD = 300_000
MAX_ROLLUP_BYTES = 4_500
MAX_LOG_BYTES = 256 * 1024 * 1024

_RUN_ID = re.compile(r"[A-Za-z0-9._:-]{1,64}")
_FIELDS = {"schema", "run_id", "step", "input_tokens", "cached_tokens", "output_tokens", "wall_ms"}
_MAX_COUNT = 10**15


@dataclass(frozen=True)
class StepRecord:
    run_id: str
    step: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    wall_ms: int

    def __post_init__(self) -> None:
        valid_id = isinstance(self.run_id, str) and _RUN_ID.fullmatch(self.run_id) is not None
        require(valid_id, "INVALID_STEP", "run_id must be 1 to 64 characters of [A-Za-z0-9._:-]")
        for name in ("step", "input_tokens", "cached_tokens", "output_tokens", "wall_ms"):
            value = getattr(self, name)
            valid = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAX_COUNT
            require(valid, "INVALID_STEP", f"{name} must be a non-negative integer")
        require(self.cached_tokens <= self.input_tokens, "INVALID_STEP", "cached_tokens exceeds input_tokens")


class TelemetryRecorder:
    """Appends one JSON line per step to a private regular file."""

    def __init__(self, path: PathLike, run_id: str) -> None:
        self._path = os.fspath(path)
        self._run_id = run_id
        self._step = 0

    def record(self, *, input_tokens: int, cached_tokens: int, output_tokens: int, wall_s: float) -> StepRecord:
        require(math.isfinite(wall_s) and wall_s >= 0, "INVALID_STEP", "wall_s must be finite and non-negative")
        entry = StepRecord(self._run_id, self._step, input_tokens, cached_tokens, output_tokens, round(wall_s * 1000))
        line = json.dumps({"schema": STEP_SCHEMA, **vars(entry)}, sort_keys=True, separators=(",", ":")) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(self._path, flags, 0o600)
        except OSError as exc:
            raise HarnessError("UNSAFE_PATH", f"cannot open log safely: {os.strerror(exc.errno or 0)}") from None
        try:
            require(stat.S_ISREG(os.fstat(fd).st_mode), "NOT_REGULAR_FILE", "telemetry log must be a regular file")
            data = line.encode("ascii")
            require(os.write(fd, data) == len(data), "SHORT_WRITE", "telemetry line was only partly written")
        finally:
            os.close(fd)
        self._step += 1
        return entry


def load_steps(path: PathLike, max_bytes: int = MAX_LOG_BYTES) -> list[StepRecord]:
    """Read a log. Any malformed line is an error, so a rollup never skips data."""
    steps = []
    for number, line in enumerate(read_regular_bytes(path, max_bytes).split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            row = parse_strict_json(line)
            require(isinstance(row, dict) and set(row) == _FIELDS, "INVALID_STEP", "unexpected fields")
            require(row.pop("schema") == STEP_SCHEMA, "INVALID_STEP", f"schema must be {STEP_SCHEMA}")
            steps.append(StepRecord(**row))
        except HarnessError as exc:
            raise HarnessError("INVALID_LOG", f"line {number}: {exc}") from None
    return steps


def _totals(steps: list[StepRecord], threshold: int) -> dict[str, Any]:
    prompt, cached = sum(s.input_tokens for s in steps), sum(s.cached_tokens for s in steps)
    peak = max(s.input_tokens for s in steps)
    return {
        "steps": len(steps),
        "input_tokens": prompt,
        "cached_tokens": cached,
        "output_tokens": sum(s.output_tokens for s in steps),
        "wall_s": decimal_text(Fraction(sum(s.wall_ms for s in steps), 1000), 3),
        "cache_hit_ratio": decimal_text(Fraction(cached, prompt), 4) if prompt else None,
        "peak_context_tokens": peak,
        "flags": [CTX_CLIFF_RISK] if peak >= threshold else [],
    }


def rollup(steps: Iterable[StepRecord], ctx_threshold: int = DEFAULT_CTX_THRESHOLD) -> dict[str, Any]:
    """Summarise a log in at most 4,500 bytes of canonical JSON.

    Runs are listed by peak context, largest first. If they do not all fit, the smallest
    are left out and counted in ``runs_omitted``; totals and flags still cover every run.
    """
    require(ctx_threshold > 0, "INVALID_THRESHOLD", "ctx_threshold must be positive")
    everything = list(steps)
    require(bool(everything), "EMPTY_LOG", "no steps to summarise")
    by_run: dict[str, list[StepRecord]] = {}
    for step in everything:
        by_run.setdefault(step.run_id, []).append(step)
    runs = [{"run_id": name, **_totals(rows, ctx_threshold)} for name, rows in by_run.items()]
    runs.sort(key=lambda run: (-run["peak_context_tokens"], run["run_id"]))
    summary: dict[str, Any] = {
        "schema": ROLLUP_SCHEMA,
        "ctx_threshold": ctx_threshold,
        "run_count": len(runs),
        "runs_flagged": sum(bool(run["flags"]) for run in runs),
        **_totals(everything, ctx_threshold),
    }
    shown = min(len(runs), 32)
    while True:
        summary.update(runs=runs[:shown], runs_omitted=len(runs) - shown)
        if len(canonical_json(summary)) <= MAX_ROLLUP_BYTES:
            return summary
        shown -= 1
