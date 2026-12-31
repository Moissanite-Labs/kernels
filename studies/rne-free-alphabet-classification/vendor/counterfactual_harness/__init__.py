"""Exact, fail-closed grading for untrusted submissions."""
from .atif import CTX_CLIFF_RISK, StepRecord, TelemetryRecorder, load_steps, rollup
from .core import HarnessError, canonical_json, parse_strict_json, to_fraction
from .gates import (
    GateResult, Slice, SliceScore, chance_collapse_gate, decoy_collapse_gate, equivariance_gate, frame_parity_gate,
    grade_verdict, positive_control_gate, smoothed_slice_geomean,
)
from .prereq_dag import DagScore, Milestone, score_prerequisite_dag
from .sandbox import (
    CommandReceipt, StagedItem, StagedWorkspace, probe_network_isolation, purge_agent_scratch, run_in_workspace,
    run_isolated_command, safe_read_json, stage_opaque_workspace, verify_locked_inputs,
)

__version__ = "1.0.0"

__all__ = [
    "CTX_CLIFF_RISK", "CommandReceipt", "DagScore", "GateResult", "HarnessError", "Milestone", "Slice", "SliceScore",
    "StagedItem", "StagedWorkspace", "StepRecord", "TelemetryRecorder", "canonical_json", "chance_collapse_gate",
    "decoy_collapse_gate",
    "equivariance_gate", "frame_parity_gate", "grade_verdict", "load_steps", "parse_strict_json",
    "positive_control_gate", "probe_network_isolation", "purge_agent_scratch", "rollup", "run_in_workspace",
    "run_isolated_command", "safe_read_json", "score_prerequisite_dag", "smoothed_slice_geomean",
    "stage_opaque_workspace", "to_fraction", "verify_locked_inputs",
]
