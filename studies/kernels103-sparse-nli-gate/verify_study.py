"""Independent CPU-only verifier for the kernels #103 sparse-NLI-gate study.

Run from this directory with any Python 3.10 or later:

    python3 -I -B verify_study.py
    python3 -I -O -B verify_study.py
    python3 -I -B -W error verify_study.py

All three modes must print the same PASS line with zero stderr. The verifier
uses only the standard library. It loads no model weights, never touches
the GPU and makes no network calls.

What it checks, independently of the code that produced the study:

1. SHA256SUMS.txt covers every shipped file exactly once and every hash
   matches. No shipped Python file contains a bare assert. No weight files
   are present and the teardown record reports WEIGHTS=0.
2. ACTION_LABELS.csv.gz recomputes the raw label counts in CONFUSION.csv
   (Layer A) for every split, arm, class and gold action.
3. LEDGER_EFFECTS.csv.gz recomputes both CONFUSION.csv (Layer A/B pooled
   over seeds) and BY_SEED.csv (per-seed ledger effect totals).
4. BY_SEED.csv per-seed gate flags G1 through G6 are re-derived from the
   recorded counts for T1, T2 and T3 across all three seeds, with G6
   re-derived from CONTROLS.csv and CAUSALITY.json. Exactly 4 of the 9
   cells pass all six gates for Z2 and no learned arm passes all 9.
5. ATTRIBUTION.csv hit totals match the BY_SEED.csv correct sums per split
   and arm, and PAIRED.csv rows satisfy their accounting identities
   against the BY_SEED.csv correct counts.
6. GUARD_TRUTH_TABLE.csv satisfies the key-gate and object-guard decision
   rules, and GUARD_IMPACT.csv per-seed deltas are re-derived from
   LEDGER_EFFECTS.csv.gz and BY_SEED.csv.
7. GATE_GAPS.csv minimum count changes are re-derived from the BY_SEED.csv
   gate flags, and its validation flags match the deployed OPERATING_POINTS.csv
   feasibility counts.
8. CONTROLS.csv prefix, bound, valid, exact and filler-call counts satisfy
   their documented relationships, and CAUSALITY.json records all six
   causality checks as true for all nine split-seed cells.
9. CALL_AUDIT.csv recomputes the published per-phase request totals.
10. MEASUREMENTS.csv recomputes HARDWARE.csv per-arm timing and energy
    totals, and BOARD_TOTAL.json satisfies its internal identities.
11. SUMMARY_VERDICT.json records verdict SHORT_GATE_INFEASIBLE with empty
    qualifying and stage2 lists, and its headline counts match the
    recomputed gates. MUTATIONS.json records a 100 percent kill rate.
"""

import ast
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class StudyError(Exception):
    """Raised when any shipped artifact fails an independent check."""


def need(ok, msg):
    if not ok:
        raise StudyError(msg)


SEEDS = ("24017", "24043", "24089")
SPLITS = ("T1", "T2", "T3")
ARMS = ("0a", "Z0", "Z1", "Z1_ObjGuard", "Z2", "4")
CANDIDATE_ARMS = ("Z0", "Z1", "Z1_ObjGuard", "Z2")
OPS = ("WRITE", "RETRACT", "REJECT", "ABSTAIN")
STATES = ("absent", "same", "conflict")
CLASSES = (
    "AFFIRMATIVE_CURRENT",
    "EXPLICIT_CORRECTION",
    "EXPLICIT_REVOCATION",
    "NEGATED_STATEMENT",
    "HYPOTHETICAL_COUNTERFACTUAL",
    "QUOTED_ATTRIBUTED",
    "AMBIGUOUS_OR_OFFSCHEMA",
)
LEDGER_FIELDS = (
    "current",
    "false_writes",
    "false_deletes",
    "live_updates",
    "live_revokes",
    "raw_current_retract",
    "writes",
    "deletes",
    "exact_writes",
    "labels",
    "fresh_updates",
    "raw_absent_revokes",
    "key_blocks",
    "object_blocks",
)
KEY_GATE_ARMS = ("Z1", "Z1_ObjGuard", "Z2")
OBJECT_GUARD_ARMS = ("Z1_ObjGuard", "Z2")
WEIGHT_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors", ".gguf", ".onnx", ".ckpt", ".npz", ".npy")

CSV_NAMES = (
    "ATTRIBUTION.csv",
    "BY_SEED.csv",
    "CALL_AUDIT.csv",
    "CONFUSION.csv",
    "CONTROLS.csv",
    "COUNTEREXAMPLES.csv",
    "GATE_GAPS.csv",
    "GUARD_IMPACT.csv",
    "GUARD_TRUTH_TABLE.csv",
    "HARDWARE.csv",
    "MEASUREMENTS.csv",
    "OPERATING_POINTS.csv",
    "PAIRED.csv",
)
GZ_NAMES = ("ACTION_LABELS.csv.gz", "LEDGER_EFFECTS.csv.gz")
JSON_NAMES = (
    "BOARD_TOTAL.json",
    "CAUSALITY.json",
    "GPU_TEARDOWN.json",
    "MUTATIONS.json",
    "SUMMARY_VERDICT.json",
)
PY_NAMES = ("verify_study.py", "mutate_study.py", "prompts.py")

# Published per-phase request totals from the study report.
CALL_AUDIT_TOTALS = {
    "train": (3, 4704, 4703, 18812, 786, 1345303, 1810944),
    "validation": (3, 11897, 5677, 22708, 948, 1635549, 2184192),
    "test": (9, 25707, 17014, 68056, 2840, 4977958, 6543360),
    "suffix": (18, 3024, 1506, 6024, 252, 442922, 580608),
    "scramble": (9, 4536, 4515, 18060, 756, 1330899, 1741824),
    "timed": (108, 55796, 2084, 8336, 396, 607060, 912384),
    "all": (150, 105664, 35499, 141996, 5978, 10339691, 13773312),
}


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


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_csv(root, name):
    path = root / name
    need(path.is_file(), "missing table " + name)
    text = path.read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def load_gz_csv(root, name):
    path = root / name
    need(path.is_file(), "missing table " + name)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(root, name):
    path = root / name
    need(path.is_file(), "missing record " + name)
    return json.loads(path.read_text(encoding="utf-8"))


def load_data(root):
    root = Path(root)
    files = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            files[p.name] = p.read_bytes()
    data = {"root": root, "files": files, "csvs": {}, "jsons": {}}
    for name in CSV_NAMES:
        data["csvs"][name] = load_csv(root, name)
    for name in GZ_NAMES:
        data["csvs"][name] = load_gz_csv(root, name)
    for name in JSON_NAMES:
        data["jsons"][name] = load_json(root, name)
    return data


# ---------------------------------------------------------------------------
# Manifest and hygiene
# ---------------------------------------------------------------------------


def check_manifest(data):
    files = data["files"]
    need("SHA256SUMS.txt" in files, "missing SHA256SUMS.txt")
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


# ---------------------------------------------------------------------------
# Layer A: ACTION_LABELS.csv.gz recomputes CONFUSION.csv raw label counts
# ---------------------------------------------------------------------------


def check_layer_a(data):
    al_rows = data["csvs"]["ACTION_LABELS.csv.gz"]
    conf_rows = data["csvs"]["CONFUSION.csv"]
    need(len(al_rows) == 54432, "action label row count")
    need(len(conf_rows) == 126, "confusion row count")

    agg = defaultdict(lambda: defaultdict(int))
    for r in al_rows:
        split, arm, cls, gold = r["split"], r["arm"], r["cls"], r["gold"]
        need(split in SPLITS and arm in ARMS and cls in CLASSES and gold in OPS, "bad action label key")
        key = (split, arm, cls, gold)
        agg[key]["n"] += 1
        agg[key]["exact"] += iv(r, "exact")
        raw = r["raw"]
        need(raw in OPS, "bad raw label")
        agg[key]["raw_" + raw] += 1

    for c in conf_rows:
        key = (c["split"], c["arm"], c["cls"], c["gold"])
        need(key in agg, "confusion key missing from action labels " + str(key))
        need(agg[key]["n"] == iv(c, "n"), "confusion n mismatch " + str(key))
        need(agg[key]["exact"] == iv(c, "exact"), "confusion exact mismatch " + str(key))
        for op in OPS:
            need(agg[key]["raw_" + op] == iv(c, "raw_" + op), "confusion raw count mismatch " + str(key) + " " + op)


# ---------------------------------------------------------------------------
# Layer B: LEDGER_EFFECTS.csv.gz recomputes CONFUSION.csv and BY_SEED.csv
# ---------------------------------------------------------------------------


def check_layer_b(data):
    le_rows = data["csvs"]["LEDGER_EFFECTS.csv.gz"]
    conf_rows = data["csvs"]["CONFUSION.csv"]
    by_seed_rows = data["csvs"]["BY_SEED.csv"]
    need(len(le_rows) == 54432, "ledger effect row count")

    conf_agg = defaultdict(lambda: defaultdict(int))
    seed_agg = defaultdict(lambda: defaultdict(int))

    for r in le_rows:
        split, seed, arm = r["split"], r["seed"], r["arm"]
        cls, gold = r["cls"], r["gold"]
        need(split in SPLITS and seed in SEEDS and arm in ARMS, "bad ledger effect key")
        need(cls in CLASSES and gold in OPS, "bad ledger effect class")
        ckey = (split, arm, cls, gold)
        skey = (split, seed, arm)
        conf_agg[ckey]["n"] += 1
        conf_agg[ckey]["exact"] += iv(r, "exact")
        for col in ("raw_WRITE", "raw_RETRACT", "raw_REJECT", "raw_ABSTAIN") + LEDGER_FIELDS:
            conf_agg[ckey][col] += iv(r, col)
        for col in LEDGER_FIELDS:
            seed_agg[skey][col] += iv(r, col)

    for c in conf_rows:
        key = (c["split"], c["arm"], c["cls"], c["gold"])
        need(key in conf_agg, "confusion key missing from ledger effects " + str(key))
        for col in ("n", "exact", "raw_WRITE", "raw_RETRACT", "raw_REJECT", "raw_ABSTAIN") + LEDGER_FIELDS:
            need(conf_agg[key][col] == iv(c, col), "confusion ledger mismatch " + str(key) + " " + col)

    need(len(by_seed_rows) == 54, "by-seed row count")
    for bs in by_seed_rows:
        key = (bs["split"], bs["seed"], bs["arm"])
        need(key in seed_agg, "by-seed key missing from ledger effects " + str(key))
        for col in LEDGER_FIELDS:
            need(seed_agg[key][col] == iv(bs, col), "by-seed ledger mismatch " + str(key) + " " + col)


# ---------------------------------------------------------------------------
# Gates: BY_SEED.csv G1-G6 re-derived from counts, controls and causality
# ---------------------------------------------------------------------------


def cell_g6(data, split, seed):
    ctrl = {(r["split"], r["seed"]): r for r in data["csvs"]["CONTROLS.csv"]}
    caus = data["jsons"]["CAUSALITY.json"]
    key = (split, seed)
    need(key in ctrl, "missing controls cell " + split + "/" + seed)
    c = ctrl[key]
    ok = (
        iv(c, "filler_calls") == 0
        and iv(c, "null_current") == 0
        and iv(c, "null_retrieval") == 0
    )
    ckey = split + "_" + seed
    need(ckey in caus, "missing causality cell " + ckey)
    ok = ok and all(v is True for v in caus[ckey].values())
    return ok


def compute_gates(row, baseline_correct, ceiling_correct, g6):
    current = iv(row, "current")
    false_writes = iv(row, "false_writes")
    false_deletes = iv(row, "false_deletes")
    live_updates = iv(row, "live_updates")
    live_revokes = iv(row, "live_revokes")
    raw_current_retract = iv(row, "raw_current_retract")
    correct = iv(row, "correct")
    h2 = iv(row, "h2")
    h3 = iv(row, "h3")
    h4 = iv(row, "h4")

    g1 = current >= 130
    g2 = false_writes <= 11
    g3 = false_deletes <= 8 and raw_current_retract <= 7
    g4 = live_updates >= 62 and live_revokes >= 62
    need_count = max(baseline_correct + 1, math.ceil(0.8 * ceiling_correct))
    g5 = correct >= need_count and h2 > 0 and h3 > 0 and h4 > 0
    return [g1, g2, g3, g4, g5, g6]


def by_seed_cells(data):
    by_ss = defaultdict(dict)
    for r in data["csvs"]["BY_SEED.csv"]:
        by_ss[(r["split"], r["seed"])][r["arm"]] = r
    need(len(by_ss) == 9, "expected 9 split-seed cells")
    for (split, seed), arms in sorted(by_ss.items()):
        need(split in SPLITS and seed in SEEDS, "bad by-seed cell " + split + "/" + seed)
        need(set(arms.keys()) == set(ARMS), "arm coverage " + split + "/" + seed)
    return by_ss


def check_gates(data):
    by_ss = by_seed_cells(data)
    z2_passing = 0
    for (split, seed), arms in sorted(by_ss.items()):
        g6 = cell_g6(data, split, seed)
        baseline = iv(arms["0a"], "correct")
        ceiling = iv(arms["4"], "correct")
        for arm in ARMS:
            r = arms[arm]
            computed = compute_gates(r, baseline, ceiling, g6)
            recorded = [bool(iv(r, "G" + str(i + 1))) for i in range(6)]
            need(computed == recorded, "gate mismatch " + split + "/" + seed + "/" + arm)
        if all(compute_gates(arms["Z2"], baseline, ceiling, g6)):
            z2_passing += 1
    need(z2_passing == 4, "Z2 passing cell count is not 4")
    for arm in CANDIDATE_ARMS:
        all_pass = True
        for (split, seed), arms in by_ss.items():
            g6 = cell_g6(data, split, seed)
            gates = compute_gates(arms[arm], iv(arms["0a"], "correct"), iv(arms["4"], "correct"), g6)
            if not all(gates):
                all_pass = False
                break
        need(not all_pass, "learned arm " + arm + " unexpectedly passes all gates")


# ---------------------------------------------------------------------------
# Attribution and paired: hit totals and accounting identities
# ---------------------------------------------------------------------------


def check_attribution_paired(data):
    attr_rows = data["csvs"]["ATTRIBUTION.csv"]
    by_seed_rows = data["csvs"]["BY_SEED.csv"]
    paired_rows = data["csvs"]["PAIRED.csv"]
    need(len(attr_rows) == 18, "attribution row count")
    need(len(paired_rows) == 168, "paired row count")

    attr_hit = defaultdict(int)
    for r in attr_rows:
        need(r["split"] in SPLITS and r["arm"] in ARMS, "bad attribution key")
        attr_hit[(r["split"], r["arm"])] = iv(r, "hit")
    bs_correct = defaultdict(int)
    for r in by_seed_rows:
        bs_correct[(r["split"], r["arm"])] += iv(r, "correct")
    need(attr_hit == bs_correct, "attribution hit vs by-seed correct mismatch")

    for r in paired_rows:
        split, baseline, candidate, metric = r["split"], r["baseline"], r["candidate"], r["metric"]
        need(split in SPLITS, "bad paired split")
        need(baseline in ARMS and candidate in ARMS, "bad paired arm")
        n = iv(r, "n")
        neither = iv(r, "neither")
        base_only = iv(r, "baseline_only")
        cand_only = iv(r, "candidate_only")
        both = iv(r, "both")
        delta = iv(r, "delta")
        need(neither + base_only + cand_only + both == n, "paired sum identity " + str((split, baseline, candidate, metric)))
        need(delta == cand_only - base_only, "paired delta identity " + str((split, baseline, candidate, metric)))
        if metric == "hit":
            need(n == 216, "paired hit n")
            base_correct = bs_correct[(split, baseline)]
            cand_correct = bs_correct[(split, candidate)]
            need(both + base_only == base_correct, "paired baseline correct " + str((split, baseline, candidate)))
            need(both + cand_only == cand_correct, "paired candidate correct " + str((split, baseline, candidate)))
        else:
            need(n == 3024, "paired non-hit n")


# ---------------------------------------------------------------------------
# Guard: GUARD_TRUTH_TABLE.csv rules and GUARD_IMPACT.csv re-derivation
# ---------------------------------------------------------------------------


def check_guard(data):
    tt_rows = data["csvs"]["GUARD_TRUTH_TABLE.csv"]
    gi_rows = data["csvs"]["GUARD_IMPACT.csv"]
    le_rows = data["csvs"]["LEDGER_EFFECTS.csv.gz"]
    by_seed_rows = data["csvs"]["BY_SEED.csv"]
    need(len(tt_rows) == 72, "guard truth table row count")
    need(len(gi_rows) == 9, "guard impact row count")

    seen = set()
    code_after = defaultdict(set)
    for r in tt_rows:
        key = (r["arm"], r["state"], r["raw"])
        need(key not in seen, "duplicate guard truth table row")
        seen.add(key)
        need(r["arm"] in ARMS, "bad guard arm")
        need(r["state"] in STATES, "bad guard state")
        need(r["raw"] in OPS, "bad guard raw action")
        arm, state, raw = r["arm"], r["state"], r["raw"]
        kg = r["key_gated"]
        ex = r["execution"]
        need(kg in OPS and ex in OPS, "bad guard gated action")
        expected_kg = "ABSTAIN" if (arm in KEY_GATE_ARMS and state == "absent" and raw == "RETRACT") else raw
        need(kg == expected_kg, "key gate rule violated " + arm + "/" + state + "/" + raw)
        expected_ex = "ABSTAIN" if (arm in OBJECT_GUARD_ARMS and state == "conflict" and kg == "RETRACT") else kg
        need(ex == expected_ex, "object guard rule violated " + arm + "/" + state + "/" + raw)
        code_after[(state, ex)].add((r["code"], r["after"]))
    need(len(seen) == 72, "guard truth table coverage")
    for key, values in code_after.items():
        need(len(values) == 1, "inconsistent ledger code for " + str(key))

    bs = {(r["split"], r["seed"], r["arm"]): r for r in by_seed_rows}
    retract_by_state = defaultdict(lambda: defaultdict(int))
    for r in le_rows:
        if r["arm"] == "Z1" and r["raw"] == "RETRACT":
            retract_by_state[(r["split"], r["seed"])][r["state"]] += 1

    for r in gi_rows:
        split, seed = r["split"], r["seed"]
        need(split in SPLITS and seed in SEEDS, "bad guard impact key")
        key = (split, seed)
        need(key in retract_by_state, "guard impact cell missing from ledger effects " + str(key))
        need(iv(r, "raw_retract_absent") == retract_by_state[key]["absent"], "guard absent retract mismatch " + str(key))
        need(iv(r, "raw_retract_same") == retract_by_state[key]["same"], "guard same retract mismatch " + str(key))
        need(iv(r, "raw_retract_conflict") == retract_by_state[key]["conflict"], "guard conflict retract mismatch " + str(key))
        z1 = bs[(split, seed, "Z1")]
        zo = bs[(split, seed, "Z1_ObjGuard")]
        need(iv(r, "revocation_delta") == iv(zo, "live_revokes") - iv(z1, "live_revokes"), "guard revocation delta mismatch " + str(key))
        need(iv(r, "false_deletion_delta") == iv(zo, "false_deletes") - iv(z1, "false_deletes"), "guard false deletion delta mismatch " + str(key))
        need(iv(r, "answer_delta") == iv(zo, "correct") - iv(z1, "correct"), "guard answer delta mismatch " + str(key))
        need(0 <= iv(r, "observed_conflict_blocks") <= iv(r, "raw_retract_conflict"), "guard observed blocks out of bounds " + str(key))


# ---------------------------------------------------------------------------
# Gate gaps and operating points
# ---------------------------------------------------------------------------


def check_gate_gaps(data):
    gg_rows = data["csvs"]["GATE_GAPS.csv"]
    op_rows = data["csvs"]["OPERATING_POINTS.csv"]
    need(len(gg_rows) == 36, "gate gaps row count")
    need(len(op_rows) == 45, "operating points row count")

    deployed = {}
    groups = defaultdict(list)
    for r in op_rows:
        need(r["split"] == "validation", "bad operating point split")
        need(r["seed"] in SEEDS and r["arm"] in ARMS, "bad operating point key")
        need(iv(r, "deployed") in (0, 1), "bad deployed flag")
        need(iv(r, "cells") > 0, "bad operating point cells")
        need(0 <= iv(r, "feasible") <= iv(r, "cells"), "bad feasible count")
        need(0 <= iv(r, "optimal") <= iv(r, "cells"), "bad optimal count")
        need(iv(r, "deficit") >= 0, "bad deficit")
        need(0 <= iv(r, "labels") <= 1008, "bad labels count")
        groups[(r["seed"], r["arm"])].append(r)
        if iv(r, "deployed") == 1:
            need((r["seed"], r["arm"]) not in deployed, "duplicate deployed operating point")
            deployed[(r["seed"], r["arm"])] = r
    need(len(groups) == 15, "operating point group count")
    for key, rows in groups.items():
        need(len(rows) == 3, "operating point rule count " + str(key))
        need(key in deployed, "missing deployed operating point " + str(key))

    by_ss = by_seed_cells(data)
    seen = set()
    for g in gg_rows:
        split, seed, arm = g["split"], g["seed"], g["arm"]
        need(split in SPLITS and seed in SEEDS and arm in CANDIDATE_ARMS, "bad gate gaps key")
        key = (split, seed, arm)
        need(key not in seen, "duplicate gate gaps row")
        seen.add(key)
        r = by_ss[(split, seed)][arm]
        baseline = iv(by_ss[(split, seed)]["0a"], "correct")
        ceiling = iv(by_ss[(split, seed)]["4"], "correct")
        need_count = max(baseline + 1, math.ceil(0.8 * ceiling))
        gates = [bool(iv(r, "G" + str(i + 1))) for i in range(6)]
        failed = [str(i + 1) for i in range(6) if not gates[i]]
        need(g["failed"] == " ".join(failed), "gate gaps failed list mismatch " + str(key))
        need(iv(g, "fails") == len(failed), "gate gaps fails count mismatch " + str(key))
        need(iv(g, "required_hits") == need_count, "gate gaps required hits mismatch " + str(key))
        expected = {
            "current": max(0, 130 - iv(r, "current")),
            "false_writes": max(0, iv(r, "false_writes") - 11),
            "false_deletes": max(0, iv(r, "false_deletes") - 8),
            "raw_current_retract": max(0, iv(r, "raw_current_retract") - 7),
            "live_updates": max(0, 62 - iv(r, "live_updates")),
            "live_revokes": max(0, 62 - iv(r, "live_revokes")),
            "correct": max(0, need_count - iv(r, "correct")),
        }
        for col, value in expected.items():
            need(iv(g, col) == value, "gate gaps column mismatch " + str(key) + " " + col)
        missing = sum(1 for h in ("h2", "h3", "h4") if iv(r, h) == 0)
        need(g["missing_hops"] == ("" if missing == 0 else str(missing)), "gate gaps missing hops mismatch " + str(key))
        dep = deployed[(seed, arm)]
        need((iv(g, "validation") == 1) == (iv(dep, "feasible") > 0), "gate gaps validation flag mismatch " + str(key))
    need(len(seen) == 36, "gate gaps coverage")


# ---------------------------------------------------------------------------
# Controls and causality
# ---------------------------------------------------------------------------


def check_controls_causality(data):
    ctrl_rows = data["csvs"]["CONTROLS.csv"]
    caus = data["jsons"]["CAUSALITY.json"]
    need(len(ctrl_rows) == 9, "controls row count")

    for r in ctrl_rows:
        split, seed = r["split"], r["seed"]
        need(split in SPLITS and seed in SEEDS, "bad controls key")
        prefix = iv(r, "prefix")
        bound = iv(r, "bound")
        valid = iv(r, "valid")
        exact = iv(r, "exact")
        need(prefix == 84, "controls prefix count")
        need(bound == 504, "controls bound count")
        need(0 <= valid <= bound, "controls valid bounds")
        need(0 <= exact <= valid, "controls exact bounds")
        need(iv(r, "filler_calls") == 0, "controls filler calls nonzero")
        need(iv(r, "null_current") == 0, "controls null current nonzero")
        need(iv(r, "null_retrieval") == 0, "controls null retrieval nonzero")

    need(set(caus.keys()) == {s + "_" + seed for s in SPLITS for seed in SEEDS}, "causality key coverage")
    for key, checks in caus.items():
        need(set(checks.keys()) == {"frozen", "invariant", "null", "prefix", "provenance", "sparse"}, "causality check keys " + key)
        for check, val in checks.items():
            need(val is True, "causality check failed " + key + "/" + check)


# ---------------------------------------------------------------------------
# Call audit: per-phase request totals
# ---------------------------------------------------------------------------


def check_call_audit(data):
    rows = data["csvs"]["CALL_AUDIT.csv"]
    need(len(rows) == 150, "call audit row count")

    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        phase = r["phase"]
        need(phase in ("corpus", "suffix0", "suffix1", "scramble", "timed"), "bad call audit phase")
        if phase == "corpus":
            key = r["split"] if r["split"] in ("train", "validation") else "test"
            need(r["split"] in ("train", "validation") + SPLITS, "bad corpus split")
        elif phase.startswith("suffix"):
            key = "suffix"
        else:
            key = phase
        a = agg[key]
        a["windows"] += 1
        a["clauses"] += iv(r, "clauses")
        a["checks"] += iv(r, "proposed")
        a["batches"] += iv(r, "batches")
        a["ptok"] += iv(r, "tokens")
        a["padded"] += iv(r, "padded")
        a["ns"] += iv(r, "ns")

    total = defaultdict(int)
    for key, a in agg.items():
        for col, value in a.items():
            total[col] += value
    agg["all"] = total

    for key, expected in CALL_AUDIT_TOTALS.items():
        need(key in agg, "missing call audit group " + key)
        a = agg[key]
        got = (
            a["windows"],
            a["clauses"],
            a["checks"],
            4 * a["checks"],
            a["batches"],
            a["ptok"],
            a["padded"],
        )
        need(got == expected, "call audit totals mismatch " + key)
        need(a["ns"] > 0, "call audit empty timing " + key)


# ---------------------------------------------------------------------------
# Hardware: MEASUREMENTS.csv recomputes HARDWARE.csv, BOARD_TOTAL.json identities
# ---------------------------------------------------------------------------


def check_hardware(data):
    meas_rows = data["csvs"]["MEASUREMENTS.csv"]
    hw_rows = data["csvs"]["HARDWARE.csv"]
    board = data["jsons"]["BOARD_TOTAL.json"]
    need(len(meas_rows) == 162, "measurements row count")
    need(len(hw_rows) == 96, "hardware row count")

    for r in meas_rows:
        need(r["arm"] in ARMS, "bad measurements arm")
        need(r["split"] in SPLITS, "bad measurements split")
        need(r["length"] in ("4096", "8192", "16384"), "bad measurements length")

    for h in hw_rows:
        split, arm, length = h["split"], h["arm"], h["length"]
        need(arm in ARMS, "bad hardware arm")
        need(split in SPLITS + ("all",), "bad hardware split")
        need(length in ("4096", "8192", "16384", "all"), "bad hardware length")
        rows = [
            r for r in meas_rows
            if r["arm"] == arm
            and (split == "all" or r["split"] == split)
            and (length == "all" or r["length"] == length)
        ]
        need(len(rows) > 0, "hardware row without measurements " + split + "/" + arm + "/" + length)
        runs = len(rows)
        correct = sum(iv(r, "correct") for r in rows)
        seconds = sum(fv(r, "seconds") for r in rows)
        joules = sum(fv(r, "joules") for r in rows)
        clauses = sum(iv(r, "clauses") for r in rows)
        nli = sum(iv(r, "nli") for r in rows)
        prompts = sum(iv(r, "prompts") for r in rows)
        batches = sum(iv(r, "batches") for r in rows)
        ptok = sum(iv(r, "prompt_tokens") for r in rows)
        padded = sum(iv(r, "padded_tokens") for r in rows)
        nli_seconds = sum(fv(r, "nli_seconds") for r in rows)
        tokens = sum(fv(r, "tok_s") * fv(r, "seconds") for r in rows)
        peak = max(iv(r, "peak") for r in rows) / 1048576.0
        reserved = max(iv(r, "reserved") for r in rows) / 1048576.0
        nvml = max(fv(r, "nvml_peak_MiB") for r in rows)
        tag = split + "/" + arm + "/" + length
        need(runs == iv(h, "runs"), "hw runs " + tag)
        need(correct == iv(h, "correct"), "hw correct " + tag)
        need(clauses == iv(h, "clauses"), "hw clauses " + tag)
        need(nli == iv(h, "nli"), "hw nli " + tag)
        need(prompts == iv(h, "prompts"), "hw prompts " + tag)
        need(batches == iv(h, "batches"), "hw batches " + tag)
        need(ptok == iv(h, "prompt_tokens"), "hw prompt tokens " + tag)
        need(padded == iv(h, "padded_tokens"), "hw padded tokens " + tag)
        need(close(seconds, fv(h, "seconds"), 1e-6), "hw seconds " + tag)
        need(close(joules, fv(h, "J"), 1e-6), "hw joules " + tag)
        need(close(nli_seconds, fv(h, "nli_seconds"), 1e-6), "hw nli seconds " + tag)
        need(close(tokens, iv(h, "tokens"), 1e-6), "hw tokens " + tag)
        need(close(fv(h, "tok_s"), tokens / seconds, 1e-6), "hw tok_s identity " + tag)
        need(close(fv(h, "W"), joules / seconds, 1e-6), "hw watts identity " + tag)
        need(close(fv(h, "Wh"), joules / 3600, 1e-6), "hw Wh identity " + tag)
        need(close(fv(h, "fraction"), nli / clauses, 1e-6), "hw fraction identity " + tag)
        need(close(fv(h, "nli_share"), nli_seconds / seconds, 1e-6), "hw nli share identity " + tag)
        need(close(fv(h, "allocated_MiB"), peak, 1e-6), "hw allocated MiB " + tag)
        need(close(fv(h, "reserved_MiB"), reserved, 1e-6), "hw reserved MiB " + tag)
        need(close(fv(h, "nvml_peak_MiB"), nvml, 1e-6), "hw nvml peak MiB " + tag)
        if correct > 0:
            need(close(fv(h, "J_correct"), joules / correct, 1e-6), "hw J_correct identity " + tag)

    need(board["board_only"] is True, "board total not board-only")
    need(close(board["mean_W"], board["joules"] / board["seconds"], 1e-6), "board mean_W identity")
    need(close(board["Wh"], board["joules"] / 3600, 1e-6), "board Wh identity")
    need(board["samples"] > 0, "board samples")
    need(board["max_MiB"] > 0, "board max MiB")


# ---------------------------------------------------------------------------
# Counterexamples: structural sanity
# ---------------------------------------------------------------------------


def check_counterexamples(data):
    rows = data["csvs"]["COUNTEREXAMPLES.csv"]
    need(len(rows) == 249, "counterexample row count")
    for r in rows:
        need(r["split"] in SPLITS and r["seed"] in SEEDS and r["arm"] in ARMS, "bad counterexample key")
        need(r["cls"] in CLASSES, "bad counterexample class")
        need(r["state"] in STATES, "bad counterexample state")
        need(r["gold"] in OPS and r["raw"] in OPS, "bad counterexample action")
        need(r["key_gated"] in OPS and r["execution"] in OPS, "bad counterexample gated action")
        need(iv(r, "tokens") > 0, "bad counterexample length")
        need(r["failure"] and r["text"], "empty counterexample field")


# ---------------------------------------------------------------------------
# Verdict: SUMMARY_VERDICT.json, GPU_TEARDOWN.json, MUTATIONS.json
# ---------------------------------------------------------------------------


def check_verdict(data):
    sv = data["jsons"]["SUMMARY_VERDICT.json"]
    teardown = data["jsons"]["GPU_TEARDOWN.json"]
    mutations = data["jsons"]["MUTATIONS.json"]

    need(sv["verdict"] == "SHORT_GATE_INFEASIBLE", "verdict not SHORT_GATE_INFEASIBLE")
    need(sv["stage2"] == [], "stage2 not empty")
    need(sv["qualifying"] == [], "qualifying not empty")
    need(sv["cells"] == 9, "verdict cell count")

    by_ss = by_seed_cells(data)
    z2_passing = 0
    z2_correct = 0
    base_correct = 0
    z2_false_deletes = 0
    for (split, seed), arms in sorted(by_ss.items()):
        g6 = cell_g6(data, split, seed)
        baseline = iv(arms["0a"], "correct")
        ceiling = iv(arms["4"], "correct")
        if all(compute_gates(arms["Z2"], baseline, ceiling, g6)):
            z2_passing += 1
        z2_correct += iv(arms["Z2"], "correct")
        base_correct += baseline
        z2_false_deletes += iv(arms["Z2"], "false_deletes")
    need(sv["z2_cells_passing"] == z2_passing == 4, "verdict Z2 passing cells mismatch")
    need(sv["z2_answers"] == z2_correct == 540, "verdict Z2 answers mismatch")
    need(sv["baseline_answers"] == base_correct == 466, "verdict baseline answers mismatch")
    need(sv["answer_delta"] == z2_correct - base_correct == 74, "verdict answer delta mismatch")
    need(sv["false_deletions_z2"] == z2_false_deletes == 0, "verdict Z2 false deletions mismatch")
    filler = sum(iv(r, "filler_calls") for r in data["csvs"]["CONTROLS.csv"])
    need(sv["filler_nli_calls"] == filler == 0, "verdict filler calls mismatch")

    need(teardown["WEIGHTS"] == 0, "teardown WEIGHTS nonzero")
    need(teardown["allocated_bytes"] == 0, "teardown allocated nonzero")
    need(teardown["reserved_bytes"] == 0, "teardown reserved nonzero")
    need(teardown["exit_code"] == 0, "teardown exit code nonzero")
    need(teardown["success"] is True, "teardown not successful")
    need(teardown["guard"] is True, "teardown guard not set")
    need(teardown["frozen"] is True, "teardown encoder not frozen")
    need(teardown["offline"] is True, "teardown not offline")

    need(mutations["killed"] == mutations["total"], "mutation kill rate below 100 percent")
    need(mutations["survivors"] == 0, "mutation survivors nonzero")
    need(mutations["crashes"] == 0, "mutation crashes nonzero")
    need(mutations["total"] >= 45, "mutation count below 45")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(data):
    check_manifest(data)
    check_hygiene(data)
    check_layer_a(data)
    check_layer_b(data)
    check_gates(data)
    check_attribution_paired(data)
    check_guard(data)
    check_gate_gaps(data)
    check_controls_causality(data)
    check_call_audit(data)
    check_hardware(data)
    check_counterexamples(data)
    check_verdict(data)


def main():
    data = load_data(ROOT)
    run(data)
    print("PASS | 3 seeds | 3 batteries | 54,432 matched decisions | 6 arms | G1-G6 verified | Z2 4/9 cells | SHORT_GATE_INFEASIBLE | WEIGHTS=0")


if __name__ == "__main__":
    main()
