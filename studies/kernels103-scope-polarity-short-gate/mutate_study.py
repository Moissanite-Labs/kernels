"""CPU-only mutation suite for the scope-polarity short-gate study bundle.

Run from this directory with any Python 3.10 or later:

    python3 -I -B mutate_study.py
    python3 -I -O -B mutate_study.py
    python3 -I -B -W error mutate_study.py

All three modes must print the same JSON line with zero stderr. The suite
first confirms the clean bundle passes verify_study.py, then applies forty
semantic negative controls: corrupted hashes, flipped labels, broken
accounting identities, tampered gates, altered power samples and two broken
decision rules. Every mutant must be rejected by the verifier. The suite
uses only the standard library, loads no weights and never touches CUDA.
"""

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import verify_study as V


def fresh(data, **overrides):
    """Shallow copy of the study data with selected components replaced."""
    d = dict(data)
    d.update(overrides)
    return d


def mutated_csv(data, name, edit):
    rows = copy.deepcopy(data["csvs"][name])
    edit(rows)
    return fresh(data, csvs={**data["csvs"], name: rows})


def mutated_json(data, name, edit):
    obj = copy.deepcopy(data["jsons"][name])
    edit(obj)
    return fresh(data, jsons={**data["jsons"], name: obj})


def mutated_tape(data, name, edit):
    obj = copy.deepcopy(data["tapes"][name])
    edit(obj)
    return fresh(data, tapes={**data["tapes"], name: obj})


def mutated_files(data, name, blob):
    return fresh(data, files={**data["files"], name: blob})


def build_mutants(data):
    """Return a list of (name, fn) pairs. Each fn must raise StudyError."""
    mutants = []

    def add(name, fn):
        mutants.append((name, fn))

    files = data["files"]
    manifest = files["SHA256SUMS.txt"]

    # 1-3: manifest integrity.
    def flip_hash(text):
        lines = text.decode().splitlines()
        lines[0] = ("0" if lines[0][0] != "0" else "1") + lines[0][1:]
        return ("\n".join(lines) + "\n").encode()

    add("manifest hash flipped", lambda: V.check_manifest(mutated_files(data, "SHA256SUMS.txt", flip_hash(manifest))))

    def drop_line(text):
        lines = text.decode().splitlines()
        return ("\n".join(lines[1:]) + "\n").encode()

    add("manifest entry dropped", lambda: V.check_manifest(mutated_files(data, "SHA256SUMS.txt", drop_line(manifest))))

    def dupe_line(text):
        lines = text.decode().splitlines()
        return ("\n".join(lines + [lines[0]]) + "\n").encode()

    add("manifest entry duplicated", lambda: V.check_manifest(mutated_files(data, "SHA256SUMS.txt", dupe_line(manifest))))

    # 4-7: hygiene.
    add(
        "bare assert injected",
        lambda: V.check_hygiene(mutated_files(data, "ledger.py", files["ledger.py"] + b"\nassert True\n")),
    )
    add(
        "teardown weights flag flipped",
        lambda: V.check_hygiene(mutated_json(data, "GPU_TEARDOWN.json", lambda o: o.__setitem__("WEIGHTS", 1))),
    )
    add(
        "weight file present",
        lambda: V.check_hygiene(mutated_files(data, "model.pt", b"weights")),
    )
    add(
        "probe budget altered",
        lambda: V.check_hygiene(
            mutated_files(
                data,
                "models_reference.py",
                files["models_reference.py"].replace(b"PROBE_PARAMETERS = 13831", b"PROBE_PARAMETERS = 13832"),
            )
        ),
    )

    # 8-10: tape structure.
    def drop_entry(tape):
        tape.pop(next(iter(tape)))

    add("tape entry removed", lambda: V.check_tapes(mutated_tape(data, "test_24017.json.gz", drop_entry)))

    def malformed_proposal(tape):
        item = next(iter(tape.values()))
        item[1][1] = ["not-an-int"]

    add("tape proposal malformed", lambda: V.check_tapes(mutated_tape(data, "test_24017.json.gz", malformed_proposal)))

    def drop_arm(tape):
        item = next(iter(tape.values()))
        del item[2]["4"]

    add("tape score arm removed", lambda: V.check_tapes(mutated_tape(data, "test_24017.json.gz", drop_arm)))

    # 11-13: action labels.
    add(
        "action label count inflated",
        lambda: V.check_action_labels(
            mutated_csv(data, "ACTION_LABELS.csv", lambda rows: rows[0].__setitem__("WRITE", str(int(rows[0]["WRITE"]) + 1)))
        ),
    )
    add(
        "action support inflated",
        lambda: V.check_action_labels(
            mutated_csv(data, "ACTION_LABELS.csv", lambda rows: rows[0].__setitem__("support", str(int(rows[0]["support"]) + 1)))
        ),
    )
    add(
        "action gold swapped",
        lambda: V.check_action_labels(
            mutated_csv(data, "ACTION_LABELS.csv", lambda rows: rows[0].__setitem__("gold", "RETRACT"))
        ),
    )

    # 14-16: ledger effects.
    add(
        "ledger current committed inflated",
        lambda: V.check_ledger_effects(
            mutated_csv(data, "LEDGER_EFFECTS.csv", lambda rows: rows[0].__setitem__("current_committed", str(int(rows[0]["current_committed"]) + 1)))
        ),
    )
    add(
        "ledger identity broken",
        lambda: V.check_ledger_effects(
            mutated_csv(data, "LEDGER_EFFECTS.csv", lambda rows: rows[0].__setitem__("wrong_operand_writes", str(int(rows[0]["wrong_operand_writes"]) + 1)))
        ),
    )
    add(
        "ledger n altered",
        lambda: V.check_ledger_effects(
            mutated_csv(data, "LEDGER_EFFECTS.csv", lambda rows: rows[0].__setitem__("n", str(int(rows[0]["n"]) + 1)))
        ),
    )

    # 17-19: cross-table joins.
    add(
        "pareto row removed",
        lambda: V.check_cross_tables(mutated_csv(data, "PARETO.csv", lambda rows: rows.pop())),
    )
    add(
        "operating cut altered",
        lambda: V.check_cross_tables(
            mutated_csv(data, "OPERATING_POINTS.csv", lambda rows: rows[0].__setitem__("activity_cut", str(float(rows[0]["activity_cut"]) + 0.5)))
        ),
    )

    def edit_cl(rows):
        for r in rows:
            if r["split"] == "validation" and r["seed"] == "24089" and r["arm"] == "Arm3a_LocalScopeTransformer_Full":
                r["min_false_deletes"] = "15"
                return
        raise RuntimeError("constraint row not found")

    add("constraint limit altered", lambda: V.check_cross_tables(mutated_csv(data, "CONSTRAINT_LIMITS.csv", edit_cl)))

    # 20-22: paired negation replay.
    add(
        "paired label flipped",
        lambda: V.check_paired_replay(
            mutated_csv(data, "PAIRED_NEGATION.csv", lambda rows: rows[0].__setitem__("negative_label", "WRITE"))
        ),
    )
    add(
        "paired same-proposal flag flipped",
        lambda: V.check_paired_replay(
            mutated_csv(data, "PAIRED_NEGATION.csv", lambda rows: rows[0].__setitem__("same_proposal", "False"))
        ),
    )
    add(
        "paired row removed",
        lambda: V.check_paired_replay(mutated_csv(data, "PAIRED_NEGATION.csv", lambda rows: rows.pop())),
    )

    # 23: a tape logit corrupted so a recorded label no longer reproduces.
    def corrupt_logits(tape):
        for r in data["csvs"]["PAIRED_NEGATION.csv"]:
            if r["arm"] == "Arm0_ExistingProbe" and r["negative_label"] == "REJECT" and V.POSSESSIVE_PATTERN.match(r["negative"]):
                item = tape[r["negative"]]
                item[2]["0"] = [[0.0, 0.0, 0.0, 0.0]] * 3
                return
        raise RuntimeError("paired row not found")

    add(
        "tape logits zeroed on a rejected negation",
        lambda: V.check_paired_replay(mutated_tape(data, "test_24017.json.gz", corrupt_logits)),
    )

    # 24-28: retrieval tables.
    add(
        "query correct flipped",
        lambda: V.check_retrieval(
            mutated_csv(data, "QUERIES.csv", lambda rows: rows[0].__setitem__("correct", "0"))
        ),
    )
    add(
        "query exact flag flipped",
        lambda: V.check_retrieval(
            mutated_csv(data, "QUERIES.csv", lambda rows: rows[0].__setitem__("query_exact", "0"))
        ),
    )
    add(
        "required link exact flag flipped",
        lambda: V.check_retrieval(
            mutated_csv(data, "REQUIRED_LINKS.csv", lambda rows: rows[0].__setitem__("exact_operand", "0"))
        ),
    )

    def edit_first_miss(rows):
        for r in rows:
            if r["arm"] == "Arm3a_LocalScopeTransformer_Full" and r["first_miss"] == "1" and r["failure"] == "denied_ABSTAIN":
                r["failure"] = "later_WRITE"
                return
        raise RuntimeError("first-miss row not found")

    add("first-miss failure relabeled", lambda: V.check_retrieval(mutated_csv(data, "REQUIRED_LINKS.csv", edit_first_miss)))
    add(
        "retrieval cell correct inflated",
        lambda: V.check_retrieval(
            mutated_csv(data, "RETRIEVAL_BY_HOP.csv", lambda rows: rows[0].__setitem__("correct", str(int(rows[0]["correct"]) + 1)))
        ),
    )

    # 29-31: hardware and NVML.
    add(
        "hardware tok/s altered",
        lambda: V.check_hardware(
            mutated_csv(data, "HARDWARE.csv", lambda rows: rows[0].__setitem__("tok_s", str(float(rows[0]["tok_s"]) * 1.01)))
        ),
    )

    def edit_trace(nvml):
        nvml["trace"][0][1] += 1000

    add("nvml trace power altered", lambda: V.check_hardware(mutated_tape(data, "NVML.json.gz", edit_trace)))

    def edit_meter(nvml):
        tag = next(iter(nvml["meters"]))
        nvml["meters"][tag]["joules"] += 1.0

    add("nvml meter joules altered", lambda: V.check_hardware(mutated_tape(data, "NVML.json.gz", edit_meter)))

    # 32-34: verdict record.
    add(
        "stage1 gate flag flipped",
        lambda: V.check_feasibility(
            mutated_json(data, "STAGE1_VERDICT.json", lambda o: o["per_seed"]["24017"][3]["G"].__setitem__(0, True))
        ),
    )
    add(
        "stage1 verdict altered",
        lambda: V.check_feasibility(
            mutated_json(data, "STAGE1_VERDICT.json", lambda o: o.__setitem__("verdict", "SHORT_GATE_PASS"))
        ),
    )
    add(
        "stage1 count altered",
        lambda: V.check_feasibility(
            mutated_json(data, "STAGE1_VERDICT.json", lambda o: o["per_seed"]["24017"][0]["counts"].__setitem__(0, o["per_seed"]["24017"][0]["counts"][0] + 1))
        ),
    )

    # 35-38: remaining tables and the summary.
    add(
        "pareto recall altered",
        lambda: V.check_pareto(
            mutated_csv(data, "PARETO.csv", lambda rows: rows[0].__setitem__("recall", str(float(rows[0]["recall"]) * 1.5)))
        ),
    )
    add(
        "template abstain altered",
        lambda: V.check_templates_counterexamples(
            mutated_csv(data, "TEMPLATES.csv", lambda rows: rows[0].__setitem__("ABSTAIN", str(int(rows[0]["ABSTAIN"]) + 1)))
        ),
    )
    add(
        "counterexample clause replaced",
        lambda: V.check_templates_counterexamples(
            mutated_csv(data, "COUNTEREXAMPLES.csv", lambda rows: rows[0].__setitem__("clause", "A clause that is not in any tape."))
        ),
    )
    add(
        "summary verdict altered",
        lambda: V.check_summary(
            mutated_json(data, "STUDY_SUMMARY.json", lambda o: o.__setitem__("verdict", "SHORT_GATE_PASS"))
        ),
    )
    add(
        "summary retrieval total altered",
        lambda: V.check_summary(
            mutated_json(data, "STUDY_SUMMARY.json", lambda o: o["retrieval_correct_of_216"].__setitem__("Arm0_ExistingProbe", 158))
        ),
    )

    # 39-40: the verifier's own decision rules must have teeth.
    def broken_choose():
        original = V.choose
        V.choose = lambda z, cut: z.index(max(z))
        try:
            V.check_paired_replay(data)
        finally:
            V.choose = original

    add("choose rule replaced by argmax", broken_choose)

    def broken_gates():
        original = V.GATE_FOR_ACTION
        V.GATE_FOR_ACTION = {**original, "WRITE": 1}
        try:
            V.check_paired_replay(data)
        finally:
            V.GATE_FOR_ACTION = original

    add("ledger write gate replaced by no-op", broken_gates)

    return mutants


def main():
    data = V.load_study(ROOT)
    V.run(data)
    killed = []
    survivors = []
    crashes = []
    for name, fn in build_mutants(data):
        try:
            fn()
        except V.StudyError:
            killed.append(name)
        except Exception as exc:
            crashes.append(name + ": " + str(exc))
        else:
            survivors.append(name)
    result = {
        "killed": len(killed),
        "total": len(killed) + len(survivors) + len(crashes),
        "survivors": survivors,
        "crashes": crashes,
        "cases": killed,
    }
    print(json.dumps(result, sort_keys=True))
    if survivors or crashes:
        sys.exit(1)


if __name__ == "__main__":
    main()
