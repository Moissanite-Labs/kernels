"""CPU-only mutation suite for the sparse-NLI-gate triple-holdout study bundle.

Run from this directory with any Python 3.10 or later:

    python3 -I -B mutate_study.py
    python3 -I -O -B mutate_study.py
    python3 -I -B -W error mutate_study.py

All three modes must print the same JSON line with zero stderr. The suite
first confirms the clean bundle passes verify_study.py, then applies
semantic negative controls: corrupted hashes, flipped labels, broken
accounting identities, tampered gates, altered power totals, broken
guard rules and corrupted request totals. Every mutant must be rejected
by the verifier. The suite uses only the standard library, loads no
weights and never touches the GPU.
"""

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import verify_study as V


def fresh(data, **overrides):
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


def mutated_files(data, name, blob):
    return fresh(data, files={**data["files"], name: blob})


def flip_op(value):
    return "RETRACT" if value != "RETRACT" else "WRITE"


def build_mutants(data):
    mutants = []

    def add(name, fn):
        mutants.append((name, fn))

    files = data["files"]
    manifest = files["SHA256SUMS.txt"]

    # 1-3: manifest integrity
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

    # 4-6: hygiene
    add(
        "bare assert injected",
        lambda: V.check_hygiene(fresh(data, files={**files, "verify_study.py": files["verify_study.py"] + b"\nassert True\n"})),
    )
    add(
        "weight file present",
        lambda: V.check_hygiene(fresh(data, files={**files, "model.pt": b"weights"})),
    )
    add(
        "teardown WEIGHTS flipped",
        lambda: V.check_verdict(mutated_json(data, "GPU_TEARDOWN.json", lambda o: o.__setitem__("WEIGHTS", 1))),
    )

    # 7-9: Layer A raw label counts
    add(
        "action label raw flipped",
        lambda: V.check_layer_a(mutated_csv(data, "ACTION_LABELS.csv.gz", lambda rows: rows[0].__setitem__("raw", flip_op(rows[0]["raw"])))),
    )
    add(
        "confusion n altered",
        lambda: V.check_layer_a(mutated_csv(data, "CONFUSION.csv", lambda rows: rows[0].__setitem__("n", str(int(rows[0]["n"]) + 1)))),
    )
    add(
        "confusion raw_WRITE altered",
        lambda: V.check_layer_a(mutated_csv(data, "CONFUSION.csv", lambda rows: rows[0].__setitem__("raw_WRITE", str(int(rows[0]["raw_WRITE"]) + 1)))),
    )

    # 10-12: Layer B ledger effects
    add(
        "ledger current inflated",
        lambda: V.check_layer_b(mutated_csv(data, "LEDGER_EFFECTS.csv.gz", lambda rows: rows[0].__setitem__("current", str(int(rows[0]["current"]) + 1)))),
    )
    add(
        "by-seed false_writes altered",
        lambda: V.check_layer_b(mutated_csv(data, "BY_SEED.csv", lambda rows: rows[0].__setitem__("false_writes", str(int(rows[0]["false_writes"]) + 1)))),
    )
    add(
        "confusion ledger field altered",
        lambda: V.check_layer_b(mutated_csv(data, "CONFUSION.csv", lambda rows: rows[0].__setitem__("current", str(int(rows[0]["current"]) + 1)))),
    )

    # 13-18: gate recomputation
    add(
        "gate G1 flag flipped",
        lambda: V.check_gates(mutated_csv(data, "BY_SEED.csv", lambda rows: rows[0].__setitem__("G1", str(1 - int(rows[0]["G1"]))))),
    )
    add(
        "gate G5 flag flipped",
        lambda: V.check_gates(mutated_csv(data, "BY_SEED.csv", lambda rows: rows[0].__setitem__("G5", str(1 - int(rows[0]["G5"]))))),
    )

    def edit_arm4(field, value):
        def edit(rows):
            for r in rows:
                if r["arm"] == "4" and r["split"] == "T1" and r["seed"] == "24017":
                    r[field] = value
                    return
            raise RuntimeError("ceiling row not found")
        return edit

    add(
        "ceiling current below G1 threshold",
        lambda: V.check_gates(mutated_csv(data, "BY_SEED.csv", edit_arm4("current", "129"))),
    )
    add(
        "ceiling correct zeroed",
        lambda: V.check_gates(mutated_csv(data, "BY_SEED.csv", edit_arm4("correct", "0"))),
    )
    add(
        "ceiling h2 zeroed",
        lambda: V.check_gates(mutated_csv(data, "BY_SEED.csv", edit_arm4("h2", "0"))),
    )
    add(
        "by-seed live_updates below threshold",
        lambda: V.check_gates(mutated_csv(data, "BY_SEED.csv", lambda rows: rows[0].__setitem__("live_updates", "61"))),
    )

    # 19-21: attribution and paired
    add(
        "attribution hit altered",
        lambda: V.check_attribution_paired(mutated_csv(data, "ATTRIBUTION.csv", lambda rows: rows[0].__setitem__("hit", str(int(rows[0]["hit"]) + 1)))),
    )
    add(
        "paired delta altered",
        lambda: V.check_attribution_paired(mutated_csv(data, "PAIRED.csv", lambda rows: rows[0].__setitem__("delta", str(int(rows[0]["delta"]) + 1)))),
    )
    add(
        "paired both altered",
        lambda: V.check_attribution_paired(mutated_csv(data, "PAIRED.csv", lambda rows: rows[0].__setitem__("both", str(int(rows[0]["both"]) + 1)))),
    )

    # 22-26: guard rules and impact
    def edit_guard_row(arm, state, raw, field, value):
        def edit(rows):
            for r in rows:
                if r["arm"] == arm and r["state"] == state and r["raw"] == raw:
                    r[field] = value
                    return
            raise RuntimeError("guard row not found")
        return edit

    add(
        "guard retract execution altered",
        lambda: V.check_guard(mutated_csv(data, "GUARD_TRUTH_TABLE.csv", edit_guard_row("0a", "same", "RETRACT", "execution", "ABSTAIN"))),
    )
    add(
        "guard key gate removed",
        lambda: V.check_guard(mutated_csv(data, "GUARD_TRUTH_TABLE.csv", edit_guard_row("Z1", "absent", "RETRACT", "key_gated", "RETRACT"))),
    )
    add(
        "guard impact answer_delta nonzero",
        lambda: V.check_guard(mutated_csv(data, "GUARD_IMPACT.csv", lambda rows: rows[0].__setitem__("answer_delta", "1"))),
    )
    add(
        "guard impact raw_retract altered",
        lambda: V.check_guard(mutated_csv(data, "GUARD_IMPACT.csv", lambda rows: rows[0].__setitem__("raw_retract_absent", str(int(rows[0]["raw_retract_absent"]) + 1)))),
    )
    add(
        "guard truth table row removed",
        lambda: V.check_guard(mutated_csv(data, "GUARD_TRUTH_TABLE.csv", lambda rows: rows.pop())),
    )

    # 27-30: gate gaps
    add(
        "gate gaps current altered",
        lambda: V.check_gate_gaps(mutated_csv(data, "GATE_GAPS.csv", lambda rows: rows[0].__setitem__("current", str(int(rows[0]["current"]) + 1)))),
    )
    add(
        "gate gaps failed list altered",
        lambda: V.check_gate_gaps(mutated_csv(data, "GATE_GAPS.csv", lambda rows: rows[0].__setitem__("failed", "1"))),
    )
    add(
        "gate gaps required_hits altered",
        lambda: V.check_gate_gaps(mutated_csv(data, "GATE_GAPS.csv", lambda rows: rows[0].__setitem__("required_hits", str(int(rows[0]["required_hits"]) + 1)))),
    )
    add(
        "gate gaps validation flag flipped",
        lambda: V.check_gate_gaps(mutated_csv(data, "GATE_GAPS.csv", lambda rows: rows[0].__setitem__("validation", str(1 - int(rows[0]["validation"]))))),
    )

    # 31-33: controls and causality
    add(
        "controls prefix altered",
        lambda: V.check_controls_causality(mutated_csv(data, "CONTROLS.csv", lambda rows: rows[0].__setitem__("prefix", "83"))),
    )
    add(
        "controls filler_calls nonzero",
        lambda: V.check_controls_causality(mutated_csv(data, "CONTROLS.csv", lambda rows: rows[0].__setitem__("filler_calls", "1"))),
    )
    add(
        "causality check flipped",
        lambda: V.check_controls_causality(mutated_json(data, "CAUSALITY.json", lambda o: o["T1_24017"].__setitem__("frozen", False))),
    )

    # 34-36: call audit totals
    add(
        "call audit clauses altered",
        lambda: V.check_call_audit(mutated_csv(data, "CALL_AUDIT.csv", lambda rows: rows[0].__setitem__("clauses", str(int(rows[0]["clauses"]) + 1)))),
    )
    add(
        "call audit checks altered",
        lambda: V.check_call_audit(mutated_csv(data, "CALL_AUDIT.csv", lambda rows: rows[0].__setitem__("proposed", str(int(rows[0]["proposed"]) + 1)))),
    )
    add(
        "call audit phase altered",
        lambda: V.check_call_audit(mutated_csv(data, "CALL_AUDIT.csv", lambda rows: rows[0].__setitem__("phase", "timed"))),
    )

    # 37-40: hardware
    add(
        "measurements seconds altered",
        lambda: V.check_hardware(mutated_csv(data, "MEASUREMENTS.csv", lambda rows: rows[0].__setitem__("seconds", str(float(rows[0]["seconds"]) * 2)))),
    )
    add(
        "hardware tok_s altered",
        lambda: V.check_hardware(mutated_csv(data, "HARDWARE.csv", lambda rows: rows[0].__setitem__("tok_s", str(float(rows[0]["tok_s"]) * 1.01)))),
    )
    add(
        "board total joules altered",
        lambda: V.check_hardware(mutated_json(data, "BOARD_TOTAL.json", lambda o: o.__setitem__("joules", o["joules"] + 1))),
    )
    add(
        "hardware correct altered",
        lambda: V.check_hardware(mutated_csv(data, "HARDWARE.csv", lambda rows: rows[0].__setitem__("correct", str(int(rows[0]["correct"]) + 1)))),
    )

    # 41-42: operating points
    def duplicate_deployed(rows):
        seen = False
        for r in rows:
            if r["seed"] == "24017" and r["arm"] == "0a":
                if r["deployed"] == "1":
                    seen = True
                elif seen:
                    r["deployed"] = "1"
                    return
        raise RuntimeError("operating point row not found")

    add(
        "operating point deployed duplicated",
        lambda: V.check_gate_gaps(mutated_csv(data, "OPERATING_POINTS.csv", duplicate_deployed)),
    )

    def zero_z2_feasible(rows):
        for r in rows:
            if r["seed"] == "24017" and r["arm"] == "Z2" and r["deployed"] == "1":
                r["feasible"] = "0"
                return
        raise RuntimeError("deployed Z2 row not found")

    add(
        "operating point feasible zeroed",
        lambda: V.check_gate_gaps(mutated_csv(data, "OPERATING_POINTS.csv", zero_z2_feasible)),
    )

    # 43-46: verdict
    add(
        "verdict altered",
        lambda: V.check_verdict(mutated_json(data, "SUMMARY_VERDICT.json", lambda o: o.__setitem__("verdict", "SHORT_GATE_PASS"))),
    )
    add(
        "stage2 nonempty",
        lambda: V.check_verdict(mutated_json(data, "SUMMARY_VERDICT.json", lambda o: o.__setitem__("stage2", ["Z2"]))),
    )
    add(
        "verdict Z2 cells altered",
        lambda: V.check_verdict(mutated_json(data, "SUMMARY_VERDICT.json", lambda o: o.__setitem__("z2_cells_passing", 5))),
    )
    add(
        "verdict answer delta altered",
        lambda: V.check_verdict(mutated_json(data, "SUMMARY_VERDICT.json", lambda o: o.__setitem__("answer_delta", 75))),
    )

    # 47-48: mutation receipt
    add(
        "mutations kill rate below 100",
        lambda: V.check_verdict(mutated_json(data, "MUTATIONS.json", lambda o: o.__setitem__("killed", o["total"] - 1))),
    )
    add(
        "mutations survivors nonzero",
        lambda: V.check_verdict(mutated_json(data, "MUTATIONS.json", lambda o: o.__setitem__("survivors", 1))),
    )

    # 49-54: the verifier's own decision rules must have teeth
    def broken_close():
        original = V.close
        V.close = lambda a, b, rel=1e-9: False
        try:
            V.check_hardware(data)
        finally:
            V.close = original

    add("float comparison always fails", broken_close)

    def broken_iv():
        original = V.iv
        V.iv = lambda row, key: 0
        try:
            V.check_layer_b(data)
        finally:
            V.iv = original

    add("integer parsing disabled", broken_iv)

    def force_gate(index, value):
        original = V.compute_gates
        def patched(row, baseline, ceiling, g6):
            result = original(row, baseline, ceiling, g6)
            result[index] = value
            return result
        V.compute_gates = patched
        try:
            V.check_gates(data)
        finally:
            V.compute_gates = original

    add("gate G1 threshold disabled", lambda: force_gate(0, True))
    add("gate G2 threshold disabled", lambda: force_gate(1, True))
    add("gate G4 threshold disabled", lambda: force_gate(3, True))
    add("gate G5 rule disabled", lambda: force_gate(4, True))
    add("gate G6 flag forced false", lambda: force_gate(5, False))

    return mutants


def main():
    data = V.load_data(ROOT)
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
        "survivors": len(survivors),
        "crashes": len(crashes),
        "cases": killed,
    }
    if survivors:
        result["survivor_cases"] = survivors
    if crashes:
        result["crash_cases"] = crashes
    print(json.dumps(result, sort_keys=True))
    if survivors or crashes:
        sys.exit(1)


if __name__ == "__main__":
    main()
