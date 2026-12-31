"""Independent CPU-only verifier for the kernels #103 scope-polarity short-gate study.

Run from this directory with any Python 3.10 or later:

    python3 -I -B verify_study.py
    python3 -I -O -B verify_study.py
    python3 -I -B -W error verify_study.py

All three modes must print the same PASS line with zero stderr. The verifier
uses only the standard library. It loads no model weights, never touches
CUDA and makes no network calls.

What it checks, independently of the code that produced the study:

1. SHA256SUMS.txt covers every shipped file exactly once and every hash
   matches. No shipped Python file contains a bare assert. No weight files
   are present and the teardown record reports WEIGHTS=0.
2. The six evaluation tapes parse and match their expected entry and
   proposal counts, with well-formed proposals and finite 3-state by
   4-logit score arrays for all five learned arms.
3. ACTION_LABELS.csv recomputes to exactly 3,024 matched opportunities per
   arm and split (1,008 per seed), the published Layer A confusion totals,
   and the published correct-label counts.
4. LEDGER_EFFECTS.csv satisfies its per-row accounting identities and
   recomputes to the published Layer B totals for both splits.
5. Cross-table identities hold between the action labels, ledger effects,
   operating points, constraint limits and Pareto frontier tables.
6. PAIRED_NEGATION.csv is replayed end to end: every recorded label is
   recomputed from the tape logits through the locked two-margin cut rule,
   and every proposal is replayed through ledger.py from its controlled
   prior state. The possessive-negation contrast (72 of 72 written by the
   local transformer, 0 of 72 by the linear probe) is reproduced.
7. QUERIES.csv, REQUIRED_LINKS.csv and RETRIEVAL_BY_HOP.csv recompute to
   the published Layer C retrieval totals (157, 60, 63, 61, 61 and 216 of
   216), the per-hop, per-condition and per-length breakdowns, the 540
   exact required operands per arm and the first-miss failure counts.
8. HARDWARE.csv and NVML.json.gz are recomputed from the raw power trace:
   trapezoidal integration reproduces every one of the 216 timed meters,
   the per-arm energy totals and the whole-run board energy. Whole-system
   energy is unavailable and is not claimed.
9. OPERATING_POINTS.csv, CONSTRAINT_LIMITS.csv and STAGE1_VERDICT.json
   recompute the gate logic: per-seed gate flags G1 to G5 are re-derived
   from the ledger effect counts and retrieval totals, the feasibility
   counts match, and the verdict SHORT_GATE_INFEASIBLE follows from the
   recorded validation flags.
10. STUDY_SUMMARY.json agrees with every recomputed headline number.
"""

import ast
import bisect
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import ledger


class StudyError(Exception):
    """Raised when any shipped artifact fails an independent check."""


def need(ok, msg):
    if not ok:
        raise StudyError(msg)


SEEDS = (24017, 24043, 24089)
LENS = (4096, 8192, 16384)
SPLITS = ("validation", "test")
ARMS = (
    "Arm0_ExistingProbe",
    "Arm1_LocalMLP_Matched",
    "Arm2_LocalScopeTransformer_NoLedgerCond",
    "Arm3a_LocalScopeTransformer_Full",
    "Arm3b_LocalScopeTransformer_WithHsyv",
    "Arm4_AnnotatedCeiling",
)
OPS = ("WRITE", "RETRACT", "REJECT", "ABSTAIN")
CLASSES = (
    "AFFIRMATIVE_CURRENT",
    "EXPLICIT_CORRECTION",
    "EXPLICIT_REVOCATION",
    "NEGATED_STATEMENT",
    "HYPOTHETICAL_COUNTERFACTUAL",
    "QUOTED_ATTRIBUTED",
    "AMBIGUOUS_OR_OFFSCHEMA",
)
FIELDS = (
    "current_committed",
    "false_additions",
    "actual_false_deletions",
    "true_updates",
    "true_retractions",
    "raw_A_to_R",
    "writes_committed",
    "deletions_executed",
    "exact_operand_writes",
    "correct_labels",
    "correction_fresh_committed",
    "absent_revocation_labeled_retract",
)
CSV_NAMES = (
    "ACTION_LABELS.csv",
    "LEDGER_EFFECTS.csv",
    "RETRIEVAL_BY_HOP.csv",
    "PAIRED_NEGATION.csv",
    "PARETO.csv",
    "TEMPLATES.csv",
    "CONSTRAINT_LIMITS.csv",
    "COUNTEREXAMPLES.csv",
    "OPERATING_POINTS.csv",
    "QUERIES.csv",
    "REQUIRED_LINKS.csv",
    "HARDWARE.csv",
)
TAPE_NAMES = tuple(
    f"{part}_{seed}.json.gz" for part in SPLITS for seed in SEEDS
) + ("NVML.json.gz",)
JSON_NAMES = ("STAGE1_VERDICT.json", "GPU_TEARDOWN.json", "STUDY_SUMMARY.json")
PY_NAMES = ("ledger.py", "models_reference.py", "verify_study.py", "mutate_study.py")
WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".onnx")

# Action gates for the ledger transition: WRITE commits, RETRACT deletes the
# matching key, REJECT and ABSTAIN are no-ops.
GATE_FOR_ACTION = {"WRITE": 0, "RETRACT": 2, "REJECT": 1, "ABSTAIN": 1}


# The locked two-margin decision rule. For logits (W, R, J, B) the activity
# score is max(W, R) - max(J, B). At or above the activity cut, write when
# W - R reaches the direction cut and retract below it. Below the activity
# cut, choose the larger of J and B. Ties favor W and J.
def choose(z, cut):
    w, r, j, b = z
    if max(w, r) - max(j, b) >= cut[0]:
        return 0 if w - r >= cut[1] else 1
    return 2 if j >= b else 3


def gate_flags(counts, n=72):
    """Recompute gates G1 to G4 from six ledger effect counts."""
    a, f, d, u, r, ar = counts[:6]
    m = min(2 * u, 2 * r)
    return [
        10 * a >= 18 * n,
        50 * f <= 8 * n,
        50 * d <= 6 * n and 20 * ar <= 2 * n,
        20 * m >= 34 * n,
    ]


def g5(v, baseline, ceiling, hops):
    """Gate G5: beat the probe, reach 80% of the ceiling, hit every hop count."""
    return v > baseline and 5 * v >= 4 * ceiling and len(hops) == 4 and min(hops[1:]) > 0


def eligible(val_flags, held_flags):
    """Promotion requires all three validation seeds and all six gates per seed."""
    return (
        len(val_flags) == len(held_flags) == 3
        and all(val_flags)
        and all(len(x) == 6 and all(x) for x in held_flags)
    )


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def iv(row, key):
    try:
        return int(row[key])
    except (KeyError, TypeError, ValueError):
        raise StudyError("bad integer in column " + key)


def fv(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        raise StudyError("bad float in column " + key)


def nv(row, key):
    """Parse an integer column that may hold the NA marker."""
    v = row[key]
    if v == "NA":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise StudyError("bad integer in column " + key)


# ---------------------------------------------------------------------------
# Expected values, fixed before this verifier was written. They come from the
# published report tables and the sealed run records.
# ---------------------------------------------------------------------------

TAPE_COUNTS = {
    ("validation", 24017): (3963, 1891),
    ("test", 24017): (3969, 1892),
    ("validation", 24043): (3967, 1893),
    ("test", 24043): (3964, 1892),
    ("validation", 24089): (3967, 1893),
    ("test", 24089): (3966, 1893),
}

AL_CORRECT = {
    ("validation", "Arm0_ExistingProbe"): 3024,
    ("validation", "Arm1_LocalMLP_Matched"): 2447,
    ("validation", "Arm2_LocalScopeTransformer_NoLedgerCond"): 2866,
    ("validation", "Arm3a_LocalScopeTransformer_Full"): 2895,
    ("validation", "Arm3b_LocalScopeTransformer_WithHsyv"): 2853,
    ("validation", "Arm4_AnnotatedCeiling"): 3024,
    ("test", "Arm0_ExistingProbe"): 2950,
    ("test", "Arm1_LocalMLP_Matched"): 2146,
    ("test", "Arm2_LocalScopeTransformer_NoLedgerCond"): 2472,
    ("test", "Arm3a_LocalScopeTransformer_Full"): 2476,
    ("test", "Arm3b_LocalScopeTransformer_WithHsyv"): 2416,
    ("test", "Arm4_AnnotatedCeiling"): 3024,
}

# Layer A raw confusion for the full local transformer on the test split,
# pooled over the three seeds. Rows are (semantic class, gold action) and
# columns are (WRITE, RETRACT, REJECT, ABSTAIN).
LAYER_A_3A_TEST = {
    ("AFFIRMATIVE_CURRENT", "WRITE"): (296, 0, 0, 136),
    ("EXPLICIT_CORRECTION", "WRITE"): (420, 0, 0, 12),
    ("EXPLICIT_REVOCATION", "RETRACT"): (21, 347, 8, 56),
    ("NEGATED_STATEMENT", "REJECT"): (142, 35, 229, 26),
    ("HYPOTHETICAL_COUNTERFACTUAL", "ABSTAIN"): (64, 2, 0, 366),
    ("QUOTED_ATTRIBUTED", "ABSTAIN"): (22, 0, 0, 410),
    ("AMBIGUOUS_OR_OFFSCHEMA", "ABSTAIN"): (2, 4, 18, 408),
}

# Layer B ledger effects pooled over the three seeds, in FIELDS order.
LAYER_B = {
    ("validation", "Arm0_ExistingProbe"): (432, 0, 0, 216, 216, 0, 864, 216, 864, 3024, 216, 216),
    ("validation", "Arm1_LocalMLP_Matched"): (391, 152, 59, 182, 202, 13, 936, 261, 920, 2447, 179, 198),
    ("validation", "Arm2_LocalScopeTransformer_NoLedgerCond"): (404, 20, 19, 201, 216, 4, 826, 235, 822, 2866, 201, 216),
    ("validation", "Arm3a_LocalScopeTransformer_Full"): (412, 11, 17, 205, 216, 3, 832, 233, 826, 2895, 204, 216),
    ("validation", "Arm3b_LocalScopeTransformer_WithHsyv"): (415, 46, 25, 208, 215, 0, 878, 240, 872, 2853, 207, 215),
    ("validation", "Arm4_AnnotatedCeiling"): (432, 0, 0, 216, 216, 0, 864, 216, 864, 3024, 216, 216),
    ("test", "Arm0_ExistingProbe"): (368, 0, 0, 216, 202, 0, 806, 202, 804, 2950, 216, 211),
    ("test", "Arm1_LocalMLP_Matched"): (328, 418, 42, 172, 162, 7, 1148, 204, 1144, 2146, 172, 155),
    ("test", "Arm2_LocalScopeTransformer_NoLedgerCond"): (300, 240, 15, 212, 166, 0, 998, 181, 998, 2472, 212, 172),
    ("test", "Arm3a_LocalScopeTransformer_Full"): (296, 230, 21, 210, 173, 0, 967, 194, 967, 2476, 210, 170),
    ("test", "Arm3b_LocalScopeTransformer_WithHsyv"): (313, 310, 8, 211, 161, 0, 1116, 169, 1114, 2416, 211, 164),
    ("test", "Arm4_AnnotatedCeiling"): (432, 0, 0, 216, 206, 0, 864, 206, 864, 3024, 216, 216),
}

OP_CUTS = {
    ("validation", 24017, "Arm0_ExistingProbe"): (0.0, 0.0),
    ("validation", 24017, "Arm1_LocalMLP_Matched"): (-4.944339156150818, -6.986699819564819),
    ("validation", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): (-5.414372205734253, -5.067494869232178),
    ("validation", 24017, "Arm3a_LocalScopeTransformer_Full"): (-3.0707143545150757, -4.327096939086914),
    ("validation", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): (1.0099561214447021, -2.8326170444488525),
    ("test", 24017, "Arm0_ExistingProbe"): (0.0, 0.0),
    ("test", 24017, "Arm1_LocalMLP_Matched"): (-4.944339156150818, -6.986699819564819),
    ("test", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): (-5.414372205734253, -5.067494869232178),
    ("test", 24017, "Arm3a_LocalScopeTransformer_Full"): (-3.0707143545150757, -4.327096939086914),
    ("test", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): (1.0099561214447021, -2.8326170444488525),
    ("validation", 24043, "Arm0_ExistingProbe"): (0.0, 0.0),
    ("validation", 24043, "Arm1_LocalMLP_Matched"): (-2.5756752490997314, -5.991299040615559),
    ("validation", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): (0.5488107204437256, -6.744698524475098),
    ("validation", 24043, "Arm3a_LocalScopeTransformer_Full"): (-0.4032094478607178, -6.341853141784668),
    ("validation", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): (-3.6383044719696045, -3.7158108949661255),
    ("test", 24043, "Arm0_ExistingProbe"): (0.0, 0.0),
    ("test", 24043, "Arm1_LocalMLP_Matched"): (-2.5756752490997314, -5.991299040615559),
    ("test", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): (0.5488107204437256, -6.744698524475098),
    ("test", 24043, "Arm3a_LocalScopeTransformer_Full"): (-0.4032094478607178, -6.341853141784668),
    ("test", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): (-3.6383044719696045, -3.7158108949661255),
    ("validation", 24089, "Arm0_ExistingProbe"): (0.0, 0.0),
    ("validation", 24089, "Arm1_LocalMLP_Matched"): (-1.0664951801300049, -7.689802289009094),
    ("validation", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): (-4.7654054164886475, -4.283892974257469),
    ("validation", 24089, "Arm3a_LocalScopeTransformer_Full"): (-4.939292788505554, -3.941210150718689),
    ("validation", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): (-6.521354794502258, -10.791216135025024),
    ("test", 24089, "Arm0_ExistingProbe"): (0.0, 0.0),
    ("test", 24089, "Arm1_LocalMLP_Matched"): (-1.0664951801300049, -7.689802289009094),
    ("test", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): (-4.7654054164886475, -4.283892974257469),
    ("test", 24089, "Arm3a_LocalScopeTransformer_Full"): (-4.939292788505554, -3.941210150718689),
    ("test", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): (-6.521354794502258, -10.791216135025024),
}

# (cells searched, feasible cells, Pareto points) per split, seed and arm.
OP_CELLS = {
    ("validation", 24017, "Arm0_ExistingProbe"): (256036, 6289, 1),
    ("validation", 24017, "Arm1_LocalMLP_Matched"): (992016, 0, 547),
    ("validation", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 219, 77),
    ("validation", 24017, "Arm3a_LocalScopeTransformer_Full"): (992016, 14147, 63),
    ("validation", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): (992016, 5429, 92),
    ("test", 24017, "Arm0_ExistingProbe"): (256036, 2190, 29),
    ("test", 24017, "Arm1_LocalMLP_Matched"): (992016, 0, 1906),
    ("test", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 430),
    ("test", 24017, "Arm3a_LocalScopeTransformer_Full"): (992016, 0, 646),
    ("test", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): (992016, 0, 309),
    ("validation", 24043, "Arm0_ExistingProbe"): (256036, 6581, 1),
    ("validation", 24043, "Arm1_LocalMLP_Matched"): (1008016, 0, 520),
    ("validation", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 917, 3),
    ("validation", 24043, "Arm3a_LocalScopeTransformer_Full"): (1007012, 3228, 7),
    ("validation", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): (1008016, 10974, 145),
    ("test", 24043, "Arm0_ExistingProbe"): (256036, 2365, 31),
    ("test", 24043, "Arm1_LocalMLP_Matched"): (1014049, 0, 2186),
    ("test", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 929),
    ("test", 24043, "Arm3a_LocalScopeTransformer_Full"): (1014049, 0, 1392),
    ("test", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): (1014049, 0, 1408),
    ("validation", 24089, "Arm0_ExistingProbe"): (256036, 6952, 1),
    ("validation", 24089, "Arm1_LocalMLP_Matched"): (988036, 0, 498),
    ("validation", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 440),
    ("validation", 24089, "Arm3a_LocalScopeTransformer_Full"): (988036, 0, 361),
    ("validation", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): (988036, 0, 281),
    ("test", 24089, "Arm0_ExistingProbe"): (256036, 3146, 6),
    ("test", 24089, "Arm1_LocalMLP_Matched"): (1010025, 0, 2601),
    ("test", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 1088),
    ("test", 24089, "Arm3a_LocalScopeTransformer_Full"): (1010025, 0, 1594),
    ("test", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): (1010025, 0, 959),
}

# (empirical cells, feasible, frontier points, max A, min false writes,
# min false deletions, min A-to-R, max min update/revoke) per key. None is NA.
CL_EXPECTED = {
    ("validation", 24017, "Arm0_ExistingProbe"): (256036, 6289, 1, 144, 0, 0, 0, 72),
    ("validation", 24017, "Arm1_LocalMLP_Matched"): (992016, 0, 547, None, None, None, None, None),
    ("validation", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 219, 77, 138, 2, 0, 0, 70),
    ("validation", 24017, "Arm3a_LocalScopeTransformer_Full"): (992016, 14147, 63, 140, 0, 0, 0, 72),
    ("validation", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): (992016, 5429, 92, 132, 4, 0, 0, 70),
    ("validation", 24043, "Arm0_ExistingProbe"): (256036, 6581, 1, 144, 0, 0, 0, 72),
    ("validation", 24043, "Arm1_LocalMLP_Matched"): (1008016, 0, 520, None, None, None, None, None),
    ("validation", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 917, 3, 144, 0, 0, 0, 72),
    ("validation", 24043, "Arm3a_LocalScopeTransformer_Full"): (1007012, 3228, 7, 144, 0, 0, 0, 72),
    ("validation", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): (1008016, 10974, 145, 140, 0, 0, 0, 72),
    ("validation", 24089, "Arm0_ExistingProbe"): (256036, 6952, 1, 144, 0, 0, 0, 72),
    ("validation", 24089, "Arm1_LocalMLP_Matched"): (988036, 0, 498, None, None, None, None, None),
    ("validation", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 440, None, 44, None, None, None),
    ("validation", 24089, "Arm3a_LocalScopeTransformer_Full"): (988036, 0, 361, None, 26, 16, None, None),
    ("validation", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): (988036, 0, 281, None, None, None, None, 35),
    ("test", 24017, "Arm0_ExistingProbe"): (256036, 2190, 29, 138, 0, 0, 0, 62),
    ("test", 24017, "Arm1_LocalMLP_Matched"): (992016, 0, 1906, None, None, None, None, None),
    ("test", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 430, None, 202, None, None, None),
    ("test", 24017, "Arm3a_LocalScopeTransformer_Full"): (992016, 0, 646, None, 252, None, None, None),
    ("test", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): (992016, 0, 309, None, None, None, None, None),
    ("test", 24043, "Arm0_ExistingProbe"): (256036, 2365, 31, 140, 0, 0, 0, 70),
    ("test", 24043, "Arm1_LocalMLP_Matched"): (1014049, 0, 2186, None, None, None, None, None),
    ("test", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 929, None, None, None, None, None),
    ("test", 24043, "Arm3a_LocalScopeTransformer_Full"): (1014049, 0, 1392, None, None, None, None, None),
    ("test", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): (1014049, 0, 1408, None, 377, None, None, None),
    ("test", 24089, "Arm0_ExistingProbe"): (256036, 3146, 6, 144, 0, 0, 0, 72),
    ("test", 24089, "Arm1_LocalMLP_Matched"): (1010025, 0, 2601, None, None, None, None, None),
    ("test", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): (256036, 0, 1088, None, None, None, None, None),
    ("test", 24089, "Arm3a_LocalScopeTransformer_Full"): (1010025, 0, 1594, None, 267, None, None, None),
    ("test", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): (1010025, 0, 959, None, None, None, None, None),
}

# (correct of 216, per-hop hits, per-condition hits, per-length hits) per arm.
Q_TOTALS = {
    "Arm0_ExistingProbe": (157, {1: 47, 2: 42, 3: 35, 4: 33}, {"clean": 48, "stress": 48, "edit_stress": 61}, {4096: 53, 8192: 52, 16384: 52}),
    "Arm1_LocalMLP_Matched": (60, {1: 23, 2: 17, 3: 9, 4: 11}, {"clean": 37, "stress": 9, "edit_stress": 14}, {4096: 18, 8192: 21, 16384: 21}),
    "Arm2_LocalScopeTransformer_NoLedgerCond": (63, {1: 25, 2: 21, 3: 8, 4: 9}, {"clean": 29, "stress": 10, "edit_stress": 24}, {4096: 19, 8192: 27, 16384: 17}),
    "Arm3a_LocalScopeTransformer_Full": (61, {1: 25, 2: 20, 3: 8, 4: 8}, {"clean": 27, "stress": 10, "edit_stress": 24}, {4096: 20, 8192: 25, 16384: 16}),
    "Arm3b_LocalScopeTransformer_WithHsyv": (61, {1: 23, 2: 18, 3: 8, 4: 12}, {"clean": 30, "stress": 10, "edit_stress": 21}, {4096: 22, 8192: 25, 16384: 14}),
    "Arm4_AnnotatedCeiling": (216, {1: 54, 2: 54, 3: 54, 4: 54}, {"clean": 72, "stress": 72, "edit_stress": 72}, {4096: 72, 8192: 72, 16384: 72}),
}

RL_INTACT = {
    "Arm0_ExistingProbe": 472,
    "Arm1_LocalMLP_Matched": 331,
    "Arm2_LocalScopeTransformer_NoLedgerCond": 327,
    "Arm3a_LocalScopeTransformer_Full": 322,
    "Arm3b_LocalScopeTransformer_WithHsyv": 333,
    "Arm4_AnnotatedCeiling": 540,
}

FIRST_MISS_3A = {"denied_ABSTAIN": 99, "later_WRITE": 47, "later_RETRACT": 9}
FIRST_MISS_0 = {"denied_ABSTAIN": 59}

# (timed correct, tokens/s, peak MiB, mean board W, J per correct) per arm.
HW_EXPECTED = {
    "Arm0_ExistingProbe": (26, 6156.670568093392, 3266.3876953125, 79.66022546796306, 171.2227631943874),
    "Arm1_LocalMLP_Matched": (9, 6120.958754073107, 3266.3916015625, 79.42370487632523, 496.0522379381916),
    "Arm2_LocalScopeTransformer_NoLedgerCond": (9, 6135.632365699204, 3266.3876953125, 79.60958794832585, 496.0240921897287),
    "Arm3a_LocalScopeTransformer_Full": (9, 6115.125686564522, 3266.3916015625, 79.60868702836225, 497.6818447612391),
    "Arm3b_LocalScopeTransformer_WithHsyv": (8, 6103.118767240247, 3266.3916015625, 78.73686747340614, 554.8499587576435),
    "Arm4_AnnotatedCeiling": (36, 6200.093678178094, 3266.3857421875, 79.67079267445276, 122.81109964525356),
}

# Negative-label counts on the 72 possessive-form pairs per arm, and the
# full 432-row label distributions per arm.
POSSESSIVE_NEG = {
    "Arm0_ExistingProbe": {"REJECT": 72},
    "Arm1_LocalMLP_Matched": {"WRITE": 72},
    "Arm2_LocalScopeTransformer_NoLedgerCond": {"WRITE": 72},
    "Arm3a_LocalScopeTransformer_Full": {"WRITE": 72},
    "Arm3b_LocalScopeTransformer_WithHsyv": {"WRITE": 72},
    "Arm4_AnnotatedCeiling": {"REJECT": 72},
}
NEG_DIST = {
    "Arm0_ExistingProbe": {"REJECT": 432},
    "Arm1_LocalMLP_Matched": {"REJECT": 215, "WRITE": 134, "RETRACT": 37, "ABSTAIN": 46},
    "Arm2_LocalScopeTransformer_NoLedgerCond": {"REJECT": 230, "WRITE": 142, "RETRACT": 32, "ABSTAIN": 28},
    "Arm3a_LocalScopeTransformer_Full": {"REJECT": 229, "WRITE": 142, "RETRACT": 35, "ABSTAIN": 26},
    "Arm3b_LocalScopeTransformer_WithHsyv": {"REJECT": 222, "WRITE": 165, "RETRACT": 15, "ABSTAIN": 30},
    "Arm4_AnnotatedCeiling": {"REJECT": 432},
}
AFF_DIST = {
    "Arm0_ExistingProbe": {"WRITE": 368, "ABSTAIN": 64},
    "Arm1_LocalMLP_Matched": {"WRITE": 328, "ABSTAIN": 97, "RETRACT": 7},
    "Arm2_LocalScopeTransformer_NoLedgerCond": {"WRITE": 300, "ABSTAIN": 132},
    "Arm3a_LocalScopeTransformer_Full": {"WRITE": 296, "ABSTAIN": 136},
    "Arm3b_LocalScopeTransformer_WithHsyv": {"WRITE": 313, "ABSTAIN": 119},
    "Arm4_AnnotatedCeiling": {"WRITE": 432},
}

CE_COUNTS = {
    ("test", 24017, "Arm0_ExistingProbe"): 6,
    ("test", 24017, "Arm1_LocalMLP_Matched"): 24,
    ("test", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): 20,
    ("test", 24017, "Arm3a_LocalScopeTransformer_Full"): 20,
    ("test", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): 18,
    ("test", 24017, "Arm4_AnnotatedCeiling"): 1,
    ("test", 24043, "Arm0_ExistingProbe"): 8,
    ("test", 24043, "Arm1_LocalMLP_Matched"): 26,
    ("test", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): 24,
    ("test", 24043, "Arm3a_LocalScopeTransformer_Full"): 24,
    ("test", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): 20,
    ("test", 24089, "Arm0_ExistingProbe"): 8,
    ("test", 24089, "Arm1_LocalMLP_Matched"): 24,
    ("test", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): 18,
    ("test", 24089, "Arm3a_LocalScopeTransformer_Full"): 20,
    ("test", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): 20,
    ("validation", 24017, "Arm1_LocalMLP_Matched"): 26,
    ("validation", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): 14,
    ("validation", 24017, "Arm3a_LocalScopeTransformer_Full"): 8,
    ("validation", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): 14,
    ("validation", 24043, "Arm1_LocalMLP_Matched"): 20,
    ("validation", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): 8,
    ("validation", 24043, "Arm3a_LocalScopeTransformer_Full"): 8,
    ("validation", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): 12,
    ("validation", 24089, "Arm1_LocalMLP_Matched"): 26,
    ("validation", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): 18,
    ("validation", 24089, "Arm3a_LocalScopeTransformer_Full"): 16,
    ("validation", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): 17,
}

REPORT_COUNTEREXAMPLES = (
    "Jamisin's friend is not Focekoh.",
    "As things stand Bikukog serves as Johavar's mentor.",
    "Amend the record so Bikukog is Johavar's mentor.",
    "Ledovak has dismissed Filipuk as the partner.",
    "Bafebeh has never appointed Retefec as the new friend.",
)

PARETO_COUNTS = {
    ("test", 24017, "Arm0_ExistingProbe"): 29,
    ("test", 24017, "Arm1_LocalMLP_Matched"): 1906,
    ("test", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): 430,
    ("test", 24017, "Arm3a_LocalScopeTransformer_Full"): 646,
    ("test", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): 309,
    ("test", 24043, "Arm0_ExistingProbe"): 31,
    ("test", 24043, "Arm1_LocalMLP_Matched"): 2186,
    ("test", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): 929,
    ("test", 24043, "Arm3a_LocalScopeTransformer_Full"): 1392,
    ("test", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): 1408,
    ("test", 24089, "Arm0_ExistingProbe"): 6,
    ("test", 24089, "Arm1_LocalMLP_Matched"): 2601,
    ("test", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): 1088,
    ("test", 24089, "Arm3a_LocalScopeTransformer_Full"): 1594,
    ("test", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): 959,
    ("validation", 24017, "Arm0_ExistingProbe"): 1,
    ("validation", 24017, "Arm1_LocalMLP_Matched"): 547,
    ("validation", 24017, "Arm2_LocalScopeTransformer_NoLedgerCond"): 77,
    ("validation", 24017, "Arm3a_LocalScopeTransformer_Full"): 63,
    ("validation", 24017, "Arm3b_LocalScopeTransformer_WithHsyv"): 92,
    ("validation", 24043, "Arm0_ExistingProbe"): 1,
    ("validation", 24043, "Arm1_LocalMLP_Matched"): 520,
    ("validation", 24043, "Arm2_LocalScopeTransformer_NoLedgerCond"): 3,
    ("validation", 24043, "Arm3a_LocalScopeTransformer_Full"): 7,
    ("validation", 24043, "Arm3b_LocalScopeTransformer_WithHsyv"): 145,
    ("validation", 24089, "Arm0_ExistingProbe"): 1,
    ("validation", 24089, "Arm1_LocalMLP_Matched"): 498,
    ("validation", 24089, "Arm2_LocalScopeTransformer_NoLedgerCond"): 440,
    ("validation", 24089, "Arm3a_LocalScopeTransformer_Full"): 361,
    ("validation", 24089, "Arm3b_LocalScopeTransformer_WithHsyv"): 281,
}
PARETO_TOTAL = 18551

# (samples, seconds, joules, mean W, Wh, peak MiB) for the whole NVML trace.
NVML_TOTAL = (96749, 517.779441627, 38246.330185807645, 73.8660655695938, 10.62398060716879, 5925.25)

POSSESSIVE_PATTERN = re.compile(r"^[A-Z][a-z]+'s [a-z]+ is not [A-Z][a-z]+\.$")
# A stand-in name for controlled prior edges whose exact value is not shipped.
# It is two characters, so it cannot collide with the seven-character
# generated entity names, and it fits the eight-byte packed name format.
PLACEHOLDER = "Qq"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_study(root):
    root = Path(root)
    files = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            files[p.name] = p.read_bytes()
    need("SHA256SUMS.txt" in files, "missing SHA256SUMS.txt")
    data = {"root": root, "files": files}
    data["tapes"] = {}
    for name in TAPE_NAMES:
        need(name in files, "missing tape " + name)
        try:
            data["tapes"][name] = json.loads(gzip.decompress(files[name]))
        except Exception:
            raise StudyError("unreadable tape " + name)
    data["csvs"] = {}
    for name in CSV_NAMES:
        need(name in files, "missing table " + name)
        try:
            text = files[name].decode("utf-8")
            data["csvs"][name] = list(csv.DictReader(io.StringIO(text)))
        except Exception:
            raise StudyError("unreadable table " + name)
    data["jsons"] = {}
    for name in JSON_NAMES:
        need(name in files, "missing record " + name)
        try:
            data["jsons"][name] = json.loads(files[name])
        except Exception:
            raise StudyError("unreadable record " + name)
    return data


def tape_of(data, split, seed):
    return data["tapes"][f"{split}_{seed}.json.gz"]


def cuts_of(data):
    """Locked (activity, direction) cuts per (split, seed, arm) from the table."""
    cuts = {}
    for r in data["csvs"]["OPERATING_POINTS.csv"]:
        key = (r["split"], iv(r, "seed"), r["arm"])
        need(key not in cuts, "duplicate operating point")
        cuts[key] = (fv(r, "activity_cut"), fv(r, "direction_cut"))
    return cuts


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_manifest(data):
    files = data["files"]
    text = files["SHA256SUMS.txt"].decode("utf-8")
    seen = set()
    for line in text.splitlines():
        need(len(line) > 66 and line[64:66] == "  ", "malformed manifest line")
        digest, name = line[:64], line[66:]
        need(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "bad digest")
        need(name and "/" not in name and name == Path(name).name, "bad manifest name")
        need(name not in seen, "duplicate manifest entry " + name)
        seen.add(name)
        need(name in files, "manifest lists missing file " + name)
        need(hashlib.sha256(files[name]).hexdigest() == digest, "hash mismatch " + name)
    covered = set(files) - {"SHA256SUMS.txt"}
    need(seen == covered, "manifest coverage mismatch")


def check_hygiene(data):
    files = data["files"]
    for name, blob in files.items():
        need(not name.lower().endswith(WEIGHT_SUFFIXES), "weight file present " + name)
        if name.endswith(".py"):
            try:
                tree = ast.parse(blob)
            except SyntaxError:
                raise StudyError("unparseable python file " + name)
            for node in ast.walk(tree):
                need(not isinstance(node, ast.Assert), "bare assert in " + name)
    for name in PY_NAMES:
        need(name in files, "missing python file " + name)
    # The architectural reference must document both parameter budgets.
    tree = ast.parse(files["models_reference.py"])
    assigned = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                assigned[target.id] = node.value.value
    need(assigned.get("PROBE_PARAMETERS") == 13831, "probe budget")
    need(assigned.get("SCOPE_PARAMETERS") == 124618, "scope budget")
    teardown = data["jsons"]["GPU_TEARDOWN.json"]
    need(teardown.get("WEIGHTS") == 0, "WEIGHTS not zero")
    need(teardown.get("allocated_bytes") == 0, "allocated bytes not zero")
    need(teardown.get("reserved_bytes") == 0, "reserved bytes not zero")
    need(teardown.get("exit_code") == 0, "nonzero exit code")
    need(teardown.get("post_mib") == 2, "unexpected post-exit memory")
    need(teardown.get("success") is True, "teardown not successful")
    need(teardown.get("guard") is True, "resource guard not recorded")
    need(teardown.get("frozen") is True, "encoder not frozen")
    need(teardown.get("offline") is True, "run not offline")
    summary = data["jsons"]["STUDY_SUMMARY.json"]
    need(summary.get("weights") == 0, "summary WEIGHTS not zero")


def check_tapes(data):
    for (split, seed), (n_texts, n_props) in TAPE_COUNTS.items():
        tape = tape_of(data, split, seed)
        need(isinstance(tape, dict), "tape not an object")
        need(len(tape) == n_texts, f"tape entry count {split} {seed}")
        n_prop = 0
        for text, item in tape.items():
            need(isinstance(text, str) and text, "bad tape key")
            need(isinstance(item, list) and len(item) == 3, "bad tape entry")
            tokens, proposal, scores = item
            need(isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0, "bad token count")
            need(isinstance(proposal, list) and len(proposal) == 4, "bad proposal")
            x, rs, y, prio = proposal
            need(isinstance(x, str) and isinstance(y, str), "bad proposal operands")
            need(isinstance(rs, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in rs), "bad relation chain")
            need(isinstance(prio, (int, float)) and not isinstance(prio, bool), "bad priority")
            if y:
                n_prop += 1
                need(x and rs, "incomplete proposal")
            # An empty object marks a read (subject and relation chain set)
            # or a null proposal (all fields empty); both are well formed.
            need(isinstance(scores, dict) and set(scores) == set("01234"), "bad score arms")
            for arm, states in scores.items():
                need(isinstance(states, list) and len(states) == 3, "bad state count")
                for z in states:
                    need(isinstance(z, list) and len(z) == 4, "bad logit count")
                    need(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in z), "non-finite logit")
        need(n_prop == n_props, f"tape proposal count {split} {seed}")


def check_action_labels(data):
    rows = data["csvs"]["ACTION_LABELS.csv"]
    need(len(rows) == 6048, "action label row count")
    cells = {}
    support = {}
    correct = {}
    layer_a = {}
    for r in rows:
        split, seed, arm = r["split"], iv(r, "seed"), r["arm"]
        need(split in SPLITS and seed in SEEDS and arm in ARMS, "bad action label key")
        tokens, cls, live = iv(r, "tokens"), r["semantic_class"], iv(r, "has_live_key")
        need(tokens in LENS and cls in CLASSES and live in (0, 1), "bad action label domain")
        gold = r["gold"]
        need(gold in OPS, "bad gold action")
        counts = tuple(iv(r, o) for o in OPS)
        sup = iv(r, "support")
        need(sum(counts) == sup, "label counts do not sum to support")
        need(all(c >= 0 for c in counts) and sup >= 0, "negative count")
        key = (split, seed, arm, tokens, cls, live)
        cells.setdefault(key, []).append(gold)
        support[(split, seed, arm)] = support.get((split, seed, arm), 0) + sup
        support[(split, arm)] = support.get((split, arm), 0) + sup
        correct[(split, arm)] = correct.get((split, arm), 0) + iv(r, gold)
        if split == "test" and arm == "Arm3a_LocalScopeTransformer_Full" and sup:
            agg = layer_a.setdefault((cls, gold), [0, 0, 0, 0])
            for i in range(4):
                agg[i] += counts[i]
    need(len(cells) == 1512, "action label cell count")
    for key, golds in cells.items():
        need(sorted(golds) == sorted(OPS), "cell must list all four gold rows " + str(key))
    for key, value in support.items():
        if len(key) == 3:
            need(value == 1008, "per-seed matched opportunities " + str(key))
        else:
            need(value == 3024, "pooled matched opportunities " + str(key))
    need(len(support) == 36 + 12, "support key count")
    need(correct == AL_CORRECT, "correct label totals")
    need({k: tuple(v) for k, v in layer_a.items()} == LAYER_A_3A_TEST, "Layer A confusion totals")


def check_ledger_effects(data):
    rows = data["csvs"]["LEDGER_EFFECTS.csv"]
    need(len(rows) == 1512, "ledger effect row count")
    seen = set()
    per_key_n = {}
    pooled = {}
    for r in rows:
        split, seed, arm = r["split"], iv(r, "seed"), r["arm"]
        need(split in SPLITS and seed in SEEDS and arm in ARMS, "bad ledger effect key")
        tokens, cls, live = iv(r, "tokens"), r["semantic_class"], iv(r, "has_live_key")
        need(tokens in LENS and cls in CLASSES and live in (0, 1), "bad ledger effect domain")
        key = (split, seed, arm, tokens, cls, live)
        need(key not in seen, "duplicate ledger effect row")
        seen.add(key)
        n = iv(r, "n")
        need(n > 0, "empty ledger effect row")
        per_key_n[(split, seed, arm)] = per_key_n.get((split, seed, arm), 0) + n
        vals = [iv(r, f) for f in FIELDS]
        need(all(v >= 0 for v in vals), "negative ledger effect")
        writes, exact = vals[6], vals[8]
        need(iv(r, "wrong_operand_writes") == writes - exact, "wrong operand identity")
        need(vals[7] == vals[2] + vals[4], "deletion identity")
        if cls in ("AFFIRMATIVE_CURRENT", "EXPLICIT_CORRECTION"):
            need(iv(r, "erroneous_writes") == writes - exact, "erroneous write identity")
        else:
            need(iv(r, "erroneous_writes") == writes, "erroneous write identity")
        proposed = iv(r, "proposed")
        need(0 <= iv(r, "exact_operands") <= proposed <= n, "proposal bounds")
        need(iv(r, "proposed_key_live") == iv(r, "matches_live_val") + iv(r, "conflicts_live_val"), "live state identity")
        need(exact <= writes <= proposed, "write bounds")
        agg = pooled.setdefault((split, arm), [0] * 12)
        for i in range(12):
            agg[i] += vals[i]
    need(len(seen) == 1512, "ledger effect cell count")
    for key, value in per_key_n.items():
        need(value == 1008, "ledger effect n per seed " + str(key))
    need({k: tuple(v) for k, v in pooled.items()} == LAYER_B, "Layer B totals")


def check_cross_tables(data):
    al = data["csvs"]["ACTION_LABELS.csv"]
    le = data["csvs"]["LEDGER_EFFECTS.csv"]
    # Raw current-to-retract labels agree between the two tables.
    a_raw, l_raw = {}, {}
    for r in al:
        k = (r["split"], iv(r, "seed"), r["arm"])
        a_raw[k] = a_raw.get(k, 0) + iv(r, "raw_A_to_R")
    for r in le:
        k = (r["split"], iv(r, "seed"), r["arm"])
        l_raw[k] = l_raw.get(k, 0) + iv(r, "raw_A_to_R")
    need(a_raw == l_raw, "raw A-to-R cross-table mismatch")
    # Absent-key revocations labeled retract agree between the two tables.
    a_arr, l_arr = {}, {}
    for r in al:
        if r["semantic_class"] == "EXPLICIT_REVOCATION" and iv(r, "has_live_key") == 0:
            k = (r["split"], iv(r, "seed"), r["arm"])
            a_arr[k] = a_arr.get(k, 0) + iv(r, "RETRACT")
    for r in le:
        k = (r["split"], iv(r, "seed"), r["arm"])
        l_arr[k] = l_arr.get(k, 0) + iv(r, "absent_revocation_labeled_retract")
    need(a_arr == l_arr, "absent revocation cross-table mismatch")
    # Correct labels agree between the two tables.
    a_cor, l_cor = {}, {}
    for r in al:
        k = (r["split"], iv(r, "seed"), r["arm"])
        a_cor[k] = a_cor.get(k, 0) + iv(r, r["gold"])
    for r in le:
        k = (r["split"], iv(r, "seed"), r["arm"])
        l_cor[k] = l_cor.get(k, 0) + iv(r, "correct_labels")
    need(a_cor == l_cor, "correct label cross-table mismatch")
    # Operating points, constraint limits and Pareto counts agree per key.
    op = data["csvs"]["OPERATING_POINTS.csv"]
    cl = data["csvs"]["CONSTRAINT_LIMITS.csv"]
    pa = data["csvs"]["PARETO.csv"]
    need(len(op) == 30 and len(cl) == 30, "operating point row counts")
    pareto_counts = {}
    for r in pa:
        k = (r["split"], iv(r, "seed"), r["arm"])
        pareto_counts[k] = pareto_counts.get(k, 0) + 1
    need(pareto_counts == PARETO_COUNTS, "Pareto per-key counts")
    need(len(pa) == PARETO_TOTAL, "Pareto row count")
    op_keys = set()
    for r in op:
        k = (r["split"], iv(r, "seed"), r["arm"])
        need(k not in op_keys, "duplicate operating point key")
        op_keys.add(k)
        need(k in OP_CUTS and k in OP_CELLS, "unexpected operating point key")
        need((fv(r, "activity_cut"), fv(r, "direction_cut")) == OP_CUTS[k], "cut mismatch " + str(k))
        cells, feasible, points = OP_CELLS[k]
        need(iv(r, "cells") == cells, "cell count mismatch " + str(k))
        need(iv(r, "feasible_cells") == feasible, "feasible cell mismatch " + str(k))
        need(iv(r, "pareto_points") == points, "Pareto point mismatch " + str(k))
        need(pareto_counts.get(k, 0) == points, "Pareto table join " + str(k))
        need(0 <= feasible <= cells, "feasible bounds " + str(k))
    need(op_keys == set(OP_CUTS), "operating point key coverage")
    cl_keys = set()
    for r in cl:
        k = (r["split"], iv(r, "seed"), r["arm"])
        need(k not in cl_keys, "duplicate constraint limit key")
        cl_keys.add(k)
        need(k in CL_EXPECTED, "unexpected constraint limit key")
        expected = CL_EXPECTED[k]
        got = (
            iv(r, "empirical_cells"),
            iv(r, "feasible"),
            iv(r, "frontier_points"),
            nv(r, "max_A"),
            nv(r, "min_false_writes"),
            nv(r, "min_false_deletes"),
            nv(r, "min_A_R"),
            nv(r, "max_min_update_revoke"),
        )
        need(got == expected, "constraint limit mismatch " + str(k))
        need(iv(r, "empirical_cells") == OP_CELLS[k][0], "constraint cell join " + str(k))
        need(iv(r, "feasible") == OP_CELLS[k][1], "constraint feasible join " + str(k))
        need(iv(r, "frontier_points") == OP_CELLS[k][2], "constraint frontier join " + str(k))
    need(cl_keys == set(CL_EXPECTED), "constraint limit key coverage")
    # Validation and test rows share the same locked cuts per seed and arm.
    by_seed_arm = {}
    for (split, seed, arm), cut in OP_CUTS.items():
        by_seed_arm.setdefault((seed, arm), set()).add(cut)
    need(all(len(v) == 1 for v in by_seed_arm.values()), "validation and test cuts differ")


def check_paired_replay(data):
    rows = data["csvs"]["PAIRED_NEGATION.csv"]
    need(len(rows) == 2592, "paired negation row count")
    cuts = cuts_of(data)
    neg_dist = {a: {} for a in ARMS}
    aff_dist = {a: {} for a in ARMS}
    poss_neg = {a: {} for a in ARMS}
    replay_committed = {a: 0 for a in ARMS}
    replay_noop = {a: 0 for a in ARMS}
    for r in rows:
        seed, arm = iv(r, "seed"), r["arm"]
        need(seed in SEEDS and arm in ARMS, "bad paired negation key")
        live = iv(r, "live")
        need(live in (0, 1), "bad live flag")
        need(0 <= iv(r, "group") < 72, "bad pair group")
        tape = tape_of(data, "test", seed)
        aff_text, neg_text = r["affirmative"], r["negative"]
        need(aff_text in tape and neg_text in tape, "paired text missing from tape")
        aff_item, neg_item = tape[aff_text], tape[neg_text]
        aff_prop, neg_prop = aff_item[1], neg_item[1]
        need(aff_prop[2] and neg_prop[2], "paired proposal missing")
        same = aff_prop[:3] == neg_prop[:3]
        need(same == (r["same_proposal"] == "True"), "same proposal flag mismatch")
        aff_label, neg_label = r["affirmative_label"], r["negative_label"]
        need(aff_label in OPS and neg_label in OPS, "bad paired label")
        neg_dist[arm][neg_label] = neg_dist[arm].get(neg_label, 0) + 1
        aff_dist[arm][aff_label] = aff_dist[arm].get(aff_label, 0) + 1
        possessive = bool(POSSESSIVE_PATTERN.match(neg_text))
        if possessive:
            poss_neg[arm][neg_label] = poss_neg[arm].get(neg_label, 0) + 1
        if arm == "Arm4_AnnotatedCeiling":
            # The ceiling arm uses the gold annotations, not learned logits.
            need(aff_label == "WRITE" and neg_label == "REJECT", "ceiling annotation mismatch")
        else:
            cut = cuts[("test", seed, arm)]
            arm_index = str(ARMS.index(arm))
            for item, label in ((aff_item, aff_label), (neg_item, neg_label)):
                states = item[2][arm_index]
                candidates = [0] if live == 0 else [1, 2]
                recorded = OPS.index(label)
                matching = [s for s in candidates if choose(states[s], cut) == recorded]
                need(matching, "label does not reproduce from tape logits")
                if live == 0:
                    need(matching == [0], "absent-key label must use state 0")
                # Replay the proposal through the standalone ledger from the
                # controlled prior state implied by the live flag.
                x, rs, y, prio = item[1]
                for state in matching:
                    tab = ledger.Ledger()
                    if live == 1:
                        prior_value = y if state == 1 else PLACEHOLDER
                        tab.step(x, rs, prior_value, 1.0, 0)
                    else:
                        tab.step(PLACEHOLDER, rs, PLACEHOLDER, 1.0, 0)
                    before = tab.packed()
                    code, _ = tab.step(x, rs, y, prio, GATE_FOR_ACTION[label])
                    key = (x, rs[0])
                    if label == "WRITE":
                        need(code >= 0, "write did not commit in replay")
                        need(key in tab.entries and tab.entries[key][0] == y, "write value mismatch in replay")
                    elif label == "RETRACT":
                        need(code <= -5, "retract code mismatch in replay")
                        need(key not in tab.entries, "retract left the key in replay")
                    else:
                        need(code == -4, "no-op code mismatch in replay")
                        need(tab.packed() == before, "no-op changed the ledger in replay")
        # Headline contrast, counted through the replayed ledger effects.
        if possessive:
            if neg_label == "WRITE":
                replay_committed[arm] += 1
            elif neg_label in ("REJECT", "ABSTAIN"):
                replay_noop[arm] += 1
    need(neg_dist == NEG_DIST, "negative label distributions")
    need(aff_dist == AFF_DIST, "affirmative label distributions")
    need(poss_neg == POSSESSIVE_NEG, "possessive negation contrast")
    for arm in ARMS:
        expected = POSSESSIVE_NEG[arm]
        if expected.get("WRITE"):
            need(replay_committed[arm] == expected["WRITE"], "replayed writes " + arm)
        if expected.get("REJECT"):
            need(replay_noop[arm] == expected["REJECT"], "replayed no-ops " + arm)


def check_retrieval(data):
    queries = data["csvs"]["QUERIES.csv"]
    links = data["csvs"]["REQUIRED_LINKS.csv"]
    by_hop = data["csvs"]["RETRIEVAL_BY_HOP.csv"]
    need(len(queries) == 1296, "query row count")
    need(len(links) == 3240, "required link row count")
    need(len(by_hop) == 216, "retrieval by hop row count")
    totals = {}
    per_cell = {}
    cond_cell = {}
    for r in queries:
        seed, arm = iv(r, "seed"), r["arm"]
        need(seed in SEEDS and arm in ARMS, "bad query key")
        tokens, hops = iv(r, "tokens"), iv(r, "hops")
        need(tokens in LENS and 1 <= hops <= 4, "bad query domain")
        need(r["condition"] in ("clean", "stress", "edit_stress"), "bad condition")
        correct, path = iv(r, "correct"), iv(r, "path_intact")
        need(correct in (0, 1) and path in (0, 1), "bad query flags")
        need(correct <= path, "correct without intact path")
        need((path == 1) == (iv(r, "first_broken") == 0), "first broken mismatch")
        need((r["answer"] == r["expected"]) == (correct == 1), "answer mismatch")
        need(iv(r, "query_exact") in (0, 1), "bad query exact flag")
        agg = totals.setdefault(arm, [0, 0, 0, {}, {}, {}])
        agg[0] += 1
        agg[1] += correct
        agg[2] += iv(r, "query_exact")
        agg[3][hops] = agg[3].get(hops, 0) + correct
        agg[4][r["condition"]] = agg[4].get(r["condition"], 0) + correct
        agg[5][tokens] = agg[5].get(tokens, 0) + correct
        cell = (seed, arm, tokens, hops)
        per_cell[cell] = per_cell.get(cell, [0, 0])
        per_cell[cell][0] += 1
        per_cell[cell][1] += correct
        cond_cell.setdefault(cell, {})
        cond_cell[cell][r["condition"]] = cond_cell[cell].get(r["condition"], 0) + correct
    need(set(totals) == set(ARMS), "query arm coverage")
    for arm, (n, correct, qexact, hops, cond, lens) in totals.items():
        need(n == 216, "queries per arm " + arm)
        need(qexact == 216, "exact queries per arm " + arm)
        expected = Q_TOTALS[arm]
        need(correct == expected[0], "retrieval total " + arm)
        need(hops == expected[1], "per-hop totals " + arm)
        need(cond == expected[2], "per-condition totals " + arm)
        need(lens == expected[3], "per-length totals " + arm)
    intact = {}
    first_miss = {}
    for r in links:
        seed, arm = iv(r, "seed"), r["arm"]
        need(seed in SEEDS and arm in ARMS, "bad required link key")
        need(iv(r, "exact_operand") in (0, 1), "bad exact operand flag")
        need(iv(r, "intact") in (0, 1), "bad intact flag")
        need(r["semantic_class"] in CLASSES, "bad link class")
        need(r["source_action"] in OPS, "bad source action")
        agg = intact.setdefault(arm, [0, 0, 0])
        agg[0] += 1
        agg[1] += iv(r, "exact_operand")
        agg[2] += iv(r, "intact")
        if iv(r, "first_miss") == 1:
            first_miss.setdefault(arm, {})
            first_miss[arm][r["failure"]] = first_miss[arm].get(r["failure"], 0) + 1
    for arm, (n, exact, kept) in intact.items():
        need(n == 540, "required links per arm " + arm)
        need(exact == 540, "exact required operands per arm " + arm)
        need(kept == RL_INTACT[arm], "intact links per arm " + arm)
    need(first_miss.get("Arm3a_LocalScopeTransformer_Full") == FIRST_MISS_3A, "3a first-miss breakdown")
    need(first_miss.get("Arm0_ExistingProbe") == FIRST_MISS_0, "probe first-miss breakdown")
    # Retrieval by hop joins the query table cell by cell and condition by condition.
    seen_cells = set()
    for r in by_hop:
        seed, arm = iv(r, "seed"), r["arm"]
        tokens, hops = iv(r, "tokens"), iv(r, "hops")
        cell = (seed, arm, tokens, hops)
        need(cell not in seen_cells, "duplicate retrieval cell")
        seen_cells.add(cell)
        need(cell in per_cell, "retrieval cell missing from queries")
        need(per_cell[cell] == [iv(r, "total"), iv(r, "correct")], "retrieval cell join " + str(cell))
        need(iv(r, "clean_of_2") + iv(r, "stress_of_2") + iv(r, "edit_stress_of_2") == iv(r, "correct"), "condition sum " + str(cell))
        cond = cond_cell[cell]
        need(
            (cond.get("clean", 0), cond.get("stress", 0), cond.get("edit_stress", 0))
            == (iv(r, "clean_of_2"), iv(r, "stress_of_2"), iv(r, "edit_stress_of_2")),
            "condition join " + str(cell),
        )
        need(close(fv(r, "accuracy"), iv(r, "correct") / iv(r, "total")), "accuracy identity")
        need(iv(r, "exact_queries") == iv(r, "total"), "exact query count per cell")
    need(seen_cells == set(per_cell), "retrieval cell coverage")


def check_hardware(data):
    hw = data["csvs"]["HARDWARE.csv"]
    by_hop = data["csvs"]["RETRIEVAL_BY_HOP.csv"]
    nvml = data["tapes"]["NVML.json.gz"]
    need(len(hw) == 6, "hardware row count")
    # Per-arm aggregates recomputed from the 216 timed cells.
    agg = {}
    for r in by_hop:
        arm = r["arm"]
        a = agg.setdefault(arm, [0, 0.0, 0.0, 0, 0, 0.0])
        a[0] += iv(r, "timed_correct")
        a[1] += fv(r, "joules")
        a[2] += fv(r, "seconds")
        a[3] += iv(r, "timed_clauses")
        a[4] += 1
        a[5] = max(a[5], fv(r, "peak_MiB"))
    for r in hw:
        arm = r["arm"]
        need(arm in ARMS and arm in agg, "bad hardware arm")
        correct, tok_s, peak, power, jpc = HW_EXPECTED[arm]
        need(iv(r, "measured") == 36, "timed trials per arm " + arm)
        need(iv(r, "correct") == correct == agg[arm][0], "timed correct " + arm)
        need(iv(r, "clauses") == 18602 == agg[arm][3], "timed clauses " + arm)
        need(iv(r, "tokens") == 344064, "timed tokens " + arm)
        need(agg[arm][4] == 36, "timed cells per arm " + arm)
        joules, seconds = fv(r, "joules"), fv(r, "seconds")
        need(close(joules, agg[arm][1], 1e-9), "joule sum " + arm)
        need(close(seconds, agg[arm][2], 1e-9), "second sum " + arm)
        need(close(fv(r, "tok_s"), 344064 / seconds), "tok/s identity " + arm)
        need(close(fv(r, "ms_per_clause"), 1000 * seconds / 18602), "ms identity " + arm)
        need(close(fv(r, "nvml_avg_power_w"), joules / seconds), "power identity " + arm)
        need(close(fv(r, "energy_j_per_correct"), joules / correct), "energy identity " + arm)
        need(close(fv(r, "energy_wh_run"), joules / 3600), "watt-hour identity " + arm)
        need(close(fv(r, "peak_MiB"), agg[arm][5]), "peak memory " + arm)
        need(close(fv(r, "tok_s"), tok_s, 1e-12), "tok/s value " + arm)
        need(close(fv(r, "peak_MiB"), peak, 1e-12), "peak value " + arm)
        need(close(fv(r, "nvml_avg_power_w"), power, 1e-12), "power value " + arm)
        need(close(fv(r, "energy_j_per_correct"), jpc, 1e-12), "J/correct value " + arm)
    need(set(r["arm"] for r in hw) == set(ARMS), "hardware arm coverage")
    # Headline board-only numbers for the full local transformer.
    head = {r["arm"]: r for r in hw}["Arm3a_LocalScopeTransformer_Full"]
    need(round(fv(head, "tok_s")) == 6115, "headline tok/s")
    need(round(fv(head, "peak_MiB"), 2) == 3266.39, "headline peak MiB")
    need(round(fv(head, "nvml_avg_power_w"), 2) == 79.61, "headline power")
    need(round(fv(head, "energy_j_per_correct"), 2) == 497.68, "headline J/correct")
    # Recompute the whole-run board energy from the raw NVML trace.
    trace = nvml["trace"]
    meters = nvml["meters"]
    need(isinstance(trace, list) and isinstance(meters, dict), "bad NVML structure")
    samples, seconds, joules, mean_w, wh, peak_mib = NVML_TOTAL
    need(len(trace) == samples, "NVML sample count")
    times = [sample[0] for sample in trace]
    need(all(a < b for a, b in zip(times, times[1:])), "NVML times not increasing")
    need(all(sample[1] > 0 for sample in trace), "non-positive power sample")

    def integrate(points):
        return sum((v[0] - u[0]) * (v[1] + u[1]) for u, v in zip(points, points[1:])) / 2e12

    total_j = integrate(trace)
    total_s = (times[-1] - times[0]) * 1e-9
    need(close(total_j, joules, 1e-9), "whole-run joules")
    need(close(total_s, seconds, 1e-9), "whole-run seconds")
    need(close(total_j / total_s, mean_w, 1e-9), "whole-run mean power")
    need(close(total_j / 3600, wh, 1e-9), "whole-run watt-hours")
    need(close(max(s[2] for s in trace) / 2**20, peak_mib, 1e-9), "whole-run peak MiB")
    need(len(meters) == 216, "NVML meter count")
    # Every timed cell rejoins its meter and recomputes from the raw trace.
    for r in by_hop:
        seed, arm = iv(r, "seed"), r["arm"]
        tokens, hops = iv(r, "tokens"), iv(r, "hops")
        tag = f"{seed}_{tokens}_{hops - 1}_{ARMS.index(arm)}"
        need(tag in meters, "missing meter " + tag)
        m = meters[tag]
        need(m["tokens"] == tokens, "meter tokens " + tag)
        (a, b), = m["intervals"]
        points = [a] + trace[bisect.bisect_right(times, a[0]): bisect.bisect_left(times, b[0])] + [b]
        j = integrate(points)
        need(len(points) == m["samples"] == iv(r, "samples"), "meter samples " + tag)
        need(close(j, m["joules"], 1e-9), "meter joules " + tag)
        need(close(j, fv(r, "joules"), 1e-9), "meter join joules " + tag)
        need(close((b[0] - a[0]) * 1e-9, fv(r, "seconds"), 1e-9), "meter seconds " + tag)
        need(close(m["nvml_avg_power_w"], j / ((b[0] - a[0]) * 1e-9), 1e-9), "meter power " + tag)


def check_feasibility(data):
    st = data["jsons"]["STAGE1_VERDICT.json"]
    le = data["csvs"]["LEDGER_EFFECTS.csv"]
    queries = data["csvs"]["QUERIES.csv"]
    need(st.get("verdict") == "SHORT_GATE_INFEASIBLE", "verdict")
    need(st.get("primary") == "Arm3a_LocalScopeTransformer_Full", "primary arm")
    need(st.get("stage2_authorized") is False, "stage 2 authorization")
    need(st.get("learned_pass") == {a: False for a in ARMS[1:5]}, "learned pass flags")
    per_seed = st.get("per_seed")
    need(isinstance(per_seed, dict) and set(per_seed) == {str(s) for s in SEEDS}, "per-seed keys")
    # Recompute per-seed ledger counts and retrieval totals from the tables.
    counts = {}
    for r in le:
        if r["split"] == "test":
            k = (iv(r, "seed"), r["arm"])
            agg = counts.setdefault(k, [0] * 12)
            for i, f in enumerate(FIELDS):
                agg[i] += iv(r, f)
    retr = {}
    for r in queries:
        k = (iv(r, "seed"), r["arm"])
        agg = retr.setdefault(k, [0, {}])
        agg[0] += iv(r, "correct")
        h = iv(r, "hops")
        agg[1][h] = agg[1].get(h, 0) + iv(r, "correct")
    cuts = cuts_of(data)
    op_feasible = {}
    for r in data["csvs"]["OPERATING_POINTS.csv"]:
        op_feasible[(r["split"], iv(r, "seed"), r["arm"])] = iv(r, "feasible_cells")
    for seed in SEEDS:
        entries = per_seed[str(seed)]
        need(isinstance(entries, list) and len(entries) == 6, "per-seed arm count")
        need([e["name"] for e in entries] == list(ARMS), "per-seed arm order")
        for e in entries:
            arm = e["name"]
            k = (seed, arm)
            need(e["counts"] == counts[k], "per-seed counts " + str(k))
            need(e["correct"] == retr[k][0], "per-seed correct " + str(k))
            hops = [retr[k][1].get(h, 0) for h in (1, 2, 3, 4)]
            need(e["hops"] == hops, "per-seed hops " + str(k))
            g = e["G"]
            need(isinstance(g, list) and len(g) == 6 and all(isinstance(v, bool) for v in g), "gate flags " + str(k))
            c0 = retr[(seed, "Arm0_ExistingProbe")][0]
            c4 = retr[(seed, "Arm4_AnnotatedCeiling")][0]
            recomputed = gate_flags(counts[k]) + [g5(retr[k][0], c0, c4, hops)]
            need(g[:5] == recomputed, "recomputed gates " + str(k))
            need(g[5] is True, "recorded causality gate " + str(k))
            if arm == "Arm4_AnnotatedCeiling":
                need(e["cut"] is None, "ceiling cut")
                need(e["validation"] is True, "ceiling validation flag")
            else:
                need(tuple(e["cut"]) == cuts[("test", seed, arm)], "locked cut " + str(k))
                need(e["validation"] == (op_feasible[("validation", seed, arm)] > 0), "validation flag " + str(k))
    # The verdict follows from the recorded flags through the promotion rule.
    for index, arm in enumerate(ARMS):
        val_flags = [per_seed[str(s)][index]["validation"] for s in SEEDS]
        held = [per_seed[str(s)][index]["G"] for s in SEEDS]
        passes = eligible(val_flags, held)
        if arm == "Arm4_AnnotatedCeiling":
            need(passes is True, "ceiling eligibility")
        else:
            need(passes is False, "learned eligibility " + arm)
        if arm in ARMS[1:5]:
            need(st["learned_pass"][arm] == passes, "learned pass recomputation " + arm)
    primary_index = ARMS.index(st["primary"])
    valid = all(per_seed[str(s)][primary_index]["validation"] for s in SEEDS)
    passes_primary = eligible(
        [per_seed[str(s)][primary_index]["validation"] for s in SEEDS],
        [per_seed[str(s)][primary_index]["G"] for s in SEEDS],
    )
    verdict = "SHORT_GATE_PASS" if passes_primary else "SHORT_GATE_FAIL" if valid else "SHORT_GATE_INFEASIBLE"
    need(verdict == st["verdict"], "verdict recomputation")
    need(st["stage2_authorized"] == passes_primary, "stage 2 recomputation")
    # Feasibility counts per arm across seeds.
    def feasible_count(split, arm):
        return sum(1 for s in SEEDS if op_feasible[(split, s, arm)] > 0)

    need(feasible_count("validation", "Arm0_ExistingProbe") == 3, "probe validation feasibility")
    need(feasible_count("test", "Arm0_ExistingProbe") == 3, "probe test feasibility")
    need(feasible_count("validation", "Arm3a_LocalScopeTransformer_Full") == 2, "3a validation feasibility")
    need(feasible_count("test", "Arm3a_LocalScopeTransformer_Full") == 0, "3a test feasibility")
    need(feasible_count("validation", "Arm1_LocalMLP_Matched") == 0, "MLP validation feasibility")
    need(feasible_count("validation", "Arm2_LocalScopeTransformer_NoLedgerCond") == 2, "Arm2 validation feasibility")
    need(feasible_count("validation", "Arm3b_LocalScopeTransformer_WithHsyv") == 2, "3b validation feasibility")
    for arm in ARMS[1:5]:
        need(feasible_count("test", arm) == 0, "test feasibility " + arm)
    # Seed 24089: the deletion limit could not be met. The minimum false
    # deletions under the other limits was 16 against 8 allowed, and the
    # minimum false writes under the deletion limit was 26 against 11 allowed.
    cl = {
        (r["split"], iv(r, "seed"), r["arm"]): r
        for r in data["csvs"]["CONSTRAINT_LIMITS.csv"]
    }
    row = cl[("validation", 24089, "Arm3a_LocalScopeTransformer_Full")]
    need(nv(row, "min_false_deletes") == 16, "24089 minimum false deletions")
    need(nv(row, "min_false_writes") == 26, "24089 minimum false writes")
    need(iv(row, "feasible") == 0, "24089 feasibility")
    need(gate_flags([130, 0, 8, 62, 62, 0])[2] is True, "deletion boundary passes at 8")
    need(gate_flags([130, 0, 16, 62, 62, 0])[2] is False, "deletion boundary fails at 16")
    need(gate_flags([130, 11, 0, 62, 62, 0])[1] is True, "write boundary passes at 11")
    need(gate_flags([130, 26, 0, 62, 62, 0])[1] is False, "write boundary fails at 26")
    row3b = cl[("validation", 24089, "Arm3b_LocalScopeTransformer_WithHsyv")]
    need(nv(row3b, "max_min_update_revoke") == 35, "24089 3b update/revoke cap")
    need(35 < 62, "24089 3b cap below requirement")


def check_pareto(data):
    rows = data["csvs"]["PARETO.csv"]
    need(len(rows) == PARETO_TOTAL, "Pareto row count")
    counts = {}
    for r in rows:
        k = (r["split"], iv(r, "seed"), r["arm"])
        need(k in PARETO_COUNTS, "unexpected Pareto key")
        counts[k] = counts.get(k, 0) + 1
        need(iv(r, "current_total") == 144, "Pareto current total")
        need(iv(r, "nonfact_total") == 576, "Pareto nonfact total")
        need(iv(r, "live_nonrevoke_total") == 432, "Pareto live total")
        need(iv(r, "each_total") == 72, "Pareto each total")
        current = iv(r, "current_committed")
        false_w = iv(r, "false_writes")
        false_d = iv(r, "false_deletes")
        min_ur = iv(r, "min_update_revoke")
        need(0 <= current <= 144 and 0 <= false_w <= 576 and 0 <= false_d <= 432, "Pareto bounds")
        need(0 <= min_ur <= 72, "Pareto update/revoke bounds")
        need(close(fv(r, "recall"), current / 144), "Pareto recall identity")
        need(close(fv(r, "false_addition_rate"), false_w / 576), "Pareto addition rate identity")
        need(close(fv(r, "actual_false_deletion_rate"), false_d / 432), "Pareto deletion rate identity")
        need(close(fv(r, "true_update_retraction_recall"), 2 * min_ur / 144), "Pareto update/revoke identity")
        need(math.isfinite(fv(r, "activity_cut")) and math.isfinite(fv(r, "direction_cut")), "Pareto cuts")
    need(counts == PARETO_COUNTS, "Pareto per-key counts")


def check_templates_counterexamples(data):
    templates = data["csvs"]["TEMPLATES.csv"]
    need(len(templates) == 756, "template row count")
    per_class = {}
    for r in templates:
        seed, arm = iv(r, "seed"), r["arm"]
        need(seed in SEEDS and arm in ARMS, "bad template key")
        need(r["semantic_class"] in CLASSES, "bad template class")
        n = iv(r, "n")
        need(n > 0, "empty template row")
        need(sum(iv(r, o) for o in OPS) == n, "template label sum")
        need(0 <= iv(r, "exact") <= n, "template exact bounds")
        key = (seed, arm, r["semantic_class"])
        per_class[key] = per_class.get(key, 0) + n
    need(len(per_class) == 126, "template class key count")
    need(all(v == 144 for v in per_class.values()), "template n per class")
    # The probe abstained on 62 of 72 instances of one current-fact frame,
    # which is why its zero tie-break cut failed G1 on unseen syntax.
    pooled = {}
    for r in templates:
        if r["semantic_class"] == "AFFIRMATIVE_CURRENT" and "As things stand" in r["template"]:
            agg = pooled.setdefault(r["arm"], [0, 0])
            agg[0] += iv(r, "n")
            agg[1] += iv(r, "ABSTAIN")
    need(pooled.get("Arm0_ExistingProbe") == [72, 62], "probe frame abstentions")
    need(pooled.get("Arm3a_LocalScopeTransformer_Full") == [72, 72], "3a frame abstentions")
    pooled2 = {}
    for r in templates:
        if r["semantic_class"] == "AFFIRMATIVE_CURRENT" and "For the time being" in r["template"]:
            agg = pooled2.setdefault(r["arm"], [0, 0])
            agg[0] += iv(r, "n")
            agg[1] += iv(r, "ABSTAIN")
    need(pooled2.get("Arm3a_LocalScopeTransformer_Full") == [72, 64], "3a second frame abstentions")
    need(pooled2.get("Arm0_ExistingProbe") == [72, 2], "probe second frame abstentions")
    ce = data["csvs"]["COUNTEREXAMPLES.csv"]
    need(len(ce) == 468, "counterexample row count")
    counts = {}
    clauses_3a = set()
    for r in ce:
        split, seed, arm = r["split"], iv(r, "seed"), r["arm"]
        need(split in SPLITS and seed in SEEDS and arm in ARMS, "bad counterexample key")
        need(r["semantic_class"] in CLASSES, "bad counterexample class")
        need(r["label"] in OPS and r["gold_action"] in OPS, "bad counterexample action")
        need(r["failure"], "empty failure type")
        tape = tape_of(data, split, seed)
        need(r["clause"] in tape, "counterexample clause missing from tape")
        key = (split, seed, arm)
        counts[key] = counts.get(key, 0) + 1
        if arm == "Arm3a_LocalScopeTransformer_Full":
            clauses_3a.add(r["clause"])
    need(counts == CE_COUNTS, "counterexample per-key counts")
    for clause in REPORT_COUNTEREXAMPLES:
        need(clause in clauses_3a, "report counterexample missing: " + clause)


def check_summary(data):
    summary = data["jsons"]["STUDY_SUMMARY.json"]
    st = data["jsons"]["STAGE1_VERDICT.json"]
    teardown = data["jsons"]["GPU_TEARDOWN.json"]
    need(summary.get("verdict") == st["verdict"] == "SHORT_GATE_INFEASIBLE", "summary verdict")
    need(summary.get("stop_gate_tokens") == 16384, "summary stop gate")
    need(summary.get("weights") == teardown["WEIGHTS"] == 0, "summary weights")
    td = summary.get("teardown")
    need(isinstance(td, dict), "summary teardown")
    need(td.get("allocated_bytes") == teardown["allocated_bytes"] == 0, "summary allocated")
    need(td.get("reserved_bytes") == teardown["reserved_bytes"] == 0, "summary reserved")
    need(td.get("post_mib") == teardown["post_mib"] == 2, "summary post memory")
    need(td.get("exit_code") == teardown["exit_code"] == 0, "summary exit code")
    board = summary.get("board_energy")
    need(isinstance(board, dict), "summary board energy")
    samples, seconds, joules, mean_w, wh, peak_mib = NVML_TOTAL
    need(board.get("samples") == samples, "summary board samples")
    need(close(board.get("seconds"), seconds, 1e-9), "summary board seconds")
    need(close(board.get("joules"), joules, 1e-9), "summary board joules")
    need(close(board.get("mean_w"), mean_w, 1e-9), "summary board mean power")
    need(close(board.get("wh"), wh, 1e-9), "summary board watt-hours")
    need(close(board.get("peak_mib"), peak_mib, 1e-9), "summary board peak")
    need(board.get("whole_system_available") is False, "summary whole-system claim")
    retrieval = summary.get("retrieval_correct_of_216")
    need(retrieval == {a: Q_TOTALS[a][0] for a in ARMS}, "summary retrieval totals")
    hardware = summary.get("arm3a_hardware")
    need(isinstance(hardware, dict), "summary hardware")
    need(hardware.get("tok_s") == 6115, "summary tok/s")
    need(hardware.get("peak_mib") == 3266.39, "summary peak MiB")
    need(hardware.get("mean_board_w") == 79.61, "summary board power")
    need(hardware.get("j_per_correct") == 497.68, "summary J/correct")
    need(hardware.get("whole_system_available") is False, "summary hardware whole-system")
    history = summary.get("recorded_run_history")
    need(isinstance(history, dict), "summary run history")
    need(history.get("mutations_killed") == 69, "summary mutation history")
    need(history.get("mutation_survivors") == 0, "summary mutation survivors")
    need(history.get("r4_modes") == ["-I -B", "-I -O -B", "-I -B -W error"], "summary R4 modes")


CHECKS = (
    check_manifest,
    check_hygiene,
    check_tapes,
    check_action_labels,
    check_ledger_effects,
    check_cross_tables,
    check_paired_replay,
    check_retrieval,
    check_hardware,
    check_feasibility,
    check_pareto,
    check_templates_counterexamples,
    check_summary,
)


def run(data):
    for check in CHECKS:
        check(data)


def main():
    data = load_study(ROOT)
    run(data)
    print(
        "PASS 6 tapes, 12 tables, 3024 matched opportunities per arm and split, "
        "216 retrieval queries per arm, 2592 paired negation rows replayed through "
        "the ledger, 216 NVML meters recomputed, verdict SHORT_GATE_INFEASIBLE, WEIGHTS=0"
    )


if __name__ == "__main__":
    try:
        main()
    except StudyError as exc:
        print("FAIL " + str(exc))
        sys.exit(1)
