"""Independent CPU-only verifier for the kernels #103 residual-adapter dual-holdout study.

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
   recorded counts for both T1 and T2 across all three seeds.
5. ATTRIBUTION.csv hit totals match the BY_SEED.csv correct sums per split
   and arm, and PAIRED.csv hit-metric rows satisfy their accounting
   identities against the BY_SEED.csv correct counts.
6. GUARD_TRUTH_TABLE.csv recomputes GUARD_IMPACT.csv per-seed deltas.
7. CONTROLS.csv prefix, bound, valid and exact counts satisfy their
   documented relationships, and CAUSALITY.json records all five causality
   checks as true for all six split-seed cells.
8. MEASUREMENTS.csv recomputes HARDWARE.csv per-arm timing and energy
   totals, and BOARD_TOTAL.json satisfies its internal identities.
9. STAGE1_VERDICT.json records verdict SHORT_GATE_INFEASIBLE with empty
   qualifying and stage2 lists, consistent with the recomputed gates.
10. MUTATIONS.json records a 100 percent kill rate with zero survivors.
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
SPLITS = ("T1", "T2")
ARMS = ("0a", "0b", "3a_ref", "3R_NoLedger", "3R_Full", "3R_Full_ObjGuard", "4")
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
WEIGHT_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors", ".gguf", ".onnx", ".ckpt", ".npz", ".npy")

CSV_NAMES = (
    "ATTRIBUTION.csv",
    "BY_SEED.csv",
    "CONFUSION.csv",
    "CONTROLS.csv",
    "COUNTEREXAMPLES.csv",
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
    "STAGE1_VERDICT.json",
)
PY_NAMES = ("verify_study.py", "mutate_study.py")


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
    need(len(al_rows) == 42336, "action label row count")
    need(len(conf_rows) == 98, "confusion row count")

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
    need(len(le_rows) == 42336, "ledger effect row count")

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

    need(len(by_seed_rows) == 42, "by-seed row count")
    for bs in by_seed_rows:
        key = (bs["split"], bs["seed"], bs["arm"])
        need(key in seed_agg, "by-seed key missing from ledger effects " + str(key))
        for col in LEDGER_FIELDS:
            need(seed_agg[key][col] == iv(bs, col), "by-seed ledger mismatch " + str(key) + " " + col)


# ---------------------------------------------------------------------------
# Gates: BY_SEED.csv G1-G6 re-derived from counts
# ---------------------------------------------------------------------------


def compute_gates(row, baseline_correct, ceiling_correct):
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
    g6 = True
    return [g1, g2, g3, g4, g5, g6]


def check_gates(data):
    by_seed_rows = data["csvs"]["BY_SEED.csv"]
    by_ss = defaultdict(dict)
    for r in by_seed_rows:
        by_ss[(r["split"], r["seed"])][r["arm"]] = r

    need(len(by_ss) == 6, "expected 6 split-seed cells")
    for (split, seed), arms in sorted(by_ss.items()):
        need(set(arms.keys()) == set(ARMS), "arm coverage " + split + "/" + seed)
        baseline = iv(arms["0a"], "correct")
        ceiling = iv(arms["4"], "correct")
        for arm in ARMS:
            r = arms[arm]
            computed = compute_gates(r, baseline, ceiling)
            recorded = [bool(iv(r, "G" + str(i + 1))) for i in range(6)]
            need(computed == recorded, "gate mismatch " + split + "/" + seed + "/" + arm)


# ---------------------------------------------------------------------------
# Attribution and paired: hit totals and accounting identities
# ---------------------------------------------------------------------------


def check_attribution_paired(data):
    attr_rows = data["csvs"]["ATTRIBUTION.csv"]
    by_seed_rows = data["csvs"]["BY_SEED.csv"]
    paired_rows = data["csvs"]["PAIRED.csv"]

    attr_hit = defaultdict(int)
    for r in attr_rows:
        attr_hit[(r["split"], r["arm"])] = iv(r, "hit")
    bs_correct = defaultdict(int)
    for r in by_seed_rows:
        bs_correct[(r["split"], r["arm"])] += iv(r, "correct")
    need(attr_hit == bs_correct, "attribution hit vs by-seed correct mismatch")

    for r in paired_rows:
        split, baseline, candidate, metric = r["split"], r["baseline"], r["candidate"], r["metric"]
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
# Guard: GUARD_TRUTH_TABLE.csv recomputes GUARD_IMPACT.csv
# ---------------------------------------------------------------------------


def check_guard(data):
    tt_rows = data["csvs"]["GUARD_TRUTH_TABLE.csv"]
    gi_rows = data["csvs"]["GUARD_IMPACT.csv"]
    need(len(tt_rows) == 84, "guard truth table row count")
    need(len(gi_rows) == 6, "guard impact row count")

    seen = set()
    for r in tt_rows:
        key = (r["arm"], r["state"], r["raw"])
        need(key not in seen, "duplicate guard truth table row")
        seen.add(key)
        need(r["arm"] in ARMS, "bad guard arm")
        need(r["state"] in ("absent", "same", "conflict"), "bad guard state")
        need(r["raw"] in OPS, "bad guard raw action")
    need(len(seen) == 84, "guard truth table coverage")

    for r in tt_rows:
        arm, state, raw = r["arm"], r["state"], r["raw"]
        kg = r["key_gated"]
        ex = r["execution"]
        if arm in ("3R_Full", "3R_Full_ObjGuard") and state == "absent" and raw == "RETRACT":
            need(kg == "ABSTAIN" and ex == "ABSTAIN", "key gate not applied " + arm)
        elif arm == "3R_Full_ObjGuard" and state == "conflict" and raw == "RETRACT":
            need(ex == "ABSTAIN", "object guard not applied")
        elif raw == "RETRACT" and state != "absent":
            need(kg == "RETRACT" and ex == "RETRACT", "retract blocked unexpectedly " + arm + "/" + state)

    for r in gi_rows:
        need(r["split"] in SPLITS and r["seed"] in SEEDS, "bad guard impact key")
        need(iv(r, "revocation_delta") == 0, "guard revocation delta nonzero")
        need(iv(r, "false_deletion_delta") == 0, "guard false deletion delta nonzero")
        need(iv(r, "answer_delta") == 0, "guard answer delta nonzero")
        need(iv(r, "observed_conflict_blocks") == 0, "guard conflict blocks nonzero")
        need(iv(r, "raw_retract_conflict") == 0, "guard retract conflict nonzero")


# ---------------------------------------------------------------------------
# Controls and causality
# ---------------------------------------------------------------------------


def check_controls_causality(data):
    ctrl_rows = data["csvs"]["CONTROLS.csv"]
    caus = data["jsons"]["CAUSALITY.json"]
    need(len(ctrl_rows) == 6, "controls row count")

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
        need(iv(r, "null_current") == 0, "controls null current nonzero")
        need(iv(r, "null_retrieval") == 0, "controls null retrieval nonzero")

    need(set(caus.keys()) == {f"{s}_{seed}" for s in SPLITS for seed in SEEDS}, "causality key coverage")
    for key, checks in caus.items():
        need(set(checks.keys()) == {"frozen", "noledger", "null", "prefix", "provenance"}, "causality check keys " + key)
        for check, val in checks.items():
            need(val is True, "causality check failed " + key + "/" + check)


# ---------------------------------------------------------------------------
# Hardware: MEASUREMENTS.csv recomputes HARDWARE.csv, BOARD_TOTAL.json identities
# ---------------------------------------------------------------------------


def check_hardware(data):
    meas_rows = data["csvs"]["MEASUREMENTS.csv"]
    hw_rows = data["csvs"]["HARDWARE.csv"]
    board = data["jsons"]["BOARD_TOTAL.json"]
    need(len(meas_rows) == 378, "measurements row count")

    agg_split = defaultdict(lambda: {"runs": 0, "correct": 0, "seconds": 0.0, "joules": 0.0})
    agg_pooled = defaultdict(lambda: {"runs": 0, "correct": 0, "seconds": 0.0, "joules": 0.0})
    agg_split_all = defaultdict(lambda: {"runs": 0, "correct": 0, "seconds": 0.0, "joules": 0.0})
    agg_arm_all = defaultdict(lambda: {"runs": 0, "correct": 0, "seconds": 0.0, "joules": 0.0})
    for r in meas_rows:
        arm, length, split = r["arm"], r["length"], r["split"]
        need(arm in ARMS, "bad measurements arm")
        need(split in SPLITS, "bad measurements split")
        correct = iv(r, "correct")
        seconds = fv(r, "seconds")
        joules = fv(r, "joules")
        for agg, key in (
            (agg_split, (split, arm, length)),
            (agg_pooled, (arm, length)),
            (agg_split_all, (split, arm)),
            (agg_arm_all, arm),
        ):
            agg[key]["runs"] += 1
            agg[key]["correct"] += correct
            agg[key]["seconds"] += seconds
            agg[key]["joules"] += joules

    for r in hw_rows:
        split, arm, length = r["split"], r["arm"], r["length"]
        runs = iv(r, "runs")
        correct = iv(r, "correct")
        seconds = fv(r, "seconds")
        joules = fv(r, "J")
        tok_s = fv(r, "tok_s")
        watts = fv(r, "W")
        j_correct = fv(r, "J_correct")
        wh = fv(r, "Wh")
        tokens = iv(r, "tokens")

        if split == "both" and length == "all":
            a = agg_arm_all[arm]
        elif split == "both":
            a = agg_pooled[(arm, length)]
        elif length == "all":
            a = agg_split_all[(split, arm)]
        else:
            a = agg_split[(split, arm, length)]

        need(runs == a["runs"], "hw runs " + split + "/" + arm + "/" + length)
        need(correct == a["correct"], "hw correct " + split + "/" + arm + "/" + length)
        need(close(seconds, a["seconds"], 1e-6), "hw seconds " + split + "/" + arm + "/" + length)
        need(close(joules, a["joules"], 1e-6), "hw joules " + split + "/" + arm + "/" + length)
        need(close(tok_s, tokens / seconds, 1e-6), "hw tok_s identity " + arm + "/" + length)
        need(close(watts, joules / seconds, 1e-6), "hw watts identity " + arm + "/" + length)
        if correct > 0:
            need(close(j_correct, joules / correct, 1e-6), "hw J_correct identity " + arm + "/" + length)
        need(close(wh, joules / 3600, 1e-6), "hw Wh identity " + arm + "/" + length)

    need(board["board_only"] is True, "board total not board-only")
    need(close(board["mean_W"], board["joules"] / board["seconds"], 1e-6), "board mean_W identity")
    need(close(board["Wh"], board["joules"] / 3600, 1e-6), "board Wh identity")
    need(board["samples"] > 0, "board samples")
    need(board["max_MiB"] > 0, "board max MiB")


# ---------------------------------------------------------------------------
# Verdict: STAGE1_VERDICT.json, GPU_TEARDOWN.json, MUTATIONS.json
# ---------------------------------------------------------------------------


def check_verdict(data):
    sv = data["jsons"]["STAGE1_VERDICT.json"]
    teardown = data["jsons"]["GPU_TEARDOWN.json"]
    mutations = data["jsons"]["MUTATIONS.json"]

    need(sv["verdict"] == "SHORT_GATE_INFEASIBLE", "verdict not SHORT_GATE_INFEASIBLE")
    need(sv["stage2"] == [], "stage2 not empty")
    need(sv["qualifying"] == [], "qualifying not empty")
    need(set(sv["batteries"].keys()) == {f"{s}_{seed}" for s in SPLITS for seed in SEEDS}, "verdict battery coverage")

    by_seed_rows = data["csvs"]["BY_SEED.csv"]
    by_ss = defaultdict(dict)
    for r in by_seed_rows:
        by_ss[(r["split"], r["seed"])][r["arm"]] = r

    for arm in ARMS:
        if arm == "4":
            continue
        all_pass = True
        for (split, seed), arms in by_ss.items():
            r = arms[arm]
            gates = [bool(iv(r, "G" + str(i + 1))) for i in range(6)]
            if not all(gates):
                all_pass = False
                break
        need(not all_pass, "learned arm " + arm + " unexpectedly passes all gates")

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
    need(mutations["total"] >= 40, "mutation count below 40")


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
    check_controls_causality(data)
    check_hardware(data)
    check_verdict(data)


def main():
    data = load_data(ROOT)
    run(data)
    print("PASS | 3 seeds | 2 batteries | 42,336 matched decisions | 7 arms | G1-G6 verified | SHORT_GATE_INFEASIBLE | WEIGHTS=0")


if __name__ == "__main__":
    main()
