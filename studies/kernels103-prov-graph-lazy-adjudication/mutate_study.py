"""CPU-only mutation suite for the append-only provenance graph study bundle.

Run from this directory with any Python 3.10 or later:

    python3 -I -B mutate_study.py
    python3 -I -O -B mutate_study.py
    python3 -I -B -W error mutate_study.py

All three modes must print the same PASS line with zero stderr. The suite
first confirms the clean bundle passes verify_study.py, then applies
semantic negative controls: corrupted hashes, flipped hit labels, broken
accounting identities, tampered gate values, altered power totals and
corrupted verdict decisions. Every mutant must be rejected by the verifier.
The suite uses only the standard library, loads no weights and never
touches the GPU.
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

    add("manifest hash flipped",
        lambda: V.check_manifest(mutated_files(data, "SHA256SUMS.txt", flip_hash(manifest))))

    def drop_line(text):
        lines = text.decode().splitlines()
        return ("\n".join(lines[1:]) + "\n").encode()

    add("manifest entry dropped",
        lambda: V.check_manifest(mutated_files(data, "SHA256SUMS.txt", drop_line(manifest))))

    def dupe_line(text):
        lines = text.decode().splitlines()
        return ("\n".join(lines + [lines[0]]) + "\n").encode()

    add("manifest entry duplicated",
        lambda: V.check_manifest(mutated_files(data, "SHA256SUMS.txt", dupe_line(manifest))))

    # 4-6: QUERIES.csv hit label flips
    def flip_first_hit(rows):
        for r in rows:
            if r["hit"] == "1":
                r["hit"] = "0"
                return

    add("QUERIES hit flipped",
        lambda: V.check_by_suite(mutated_csv(data, "QUERIES.csv", flip_first_hit)))

    def flip_first_answer(rows):
        for r in rows:
            if r["answer"] != "NONE":
                r["answer"] = "NONE"
                return

    add("QUERIES answer set to NONE",
        lambda: V.check_by_suite(mutated_csv(data, "QUERIES.csv", flip_first_answer)))

    def bump_first_tokens(rows):
        rows[0]["tokens"] = str(int(rows[0]["tokens"]) + 1)

    add("QUERIES tokens bumped",
        lambda: V.check_by_suite(mutated_csv(data, "QUERIES.csv", bump_first_tokens)))

    # 7-9: BY_SUITE.csv tampering
    def bump_correct(rows):
        rows[0]["correct"] = str(int(rows[0]["correct"]) + 1)

    add("BY_SUITE correct bumped",
        lambda: V.check_by_suite(mutated_csv(data, "BY_SUITE.csv", bump_correct)))

    def bump_accuracy(rows):
        rows[0]["accuracy"] = str(float(rows[0]["accuracy"]) + 0.01)

    add("BY_SUITE accuracy bumped",
        lambda: V.check_by_suite(mutated_csv(data, "BY_SUITE.csv", bump_accuracy)))

    def drop_row(rows):
        rows.pop()

    add("BY_SUITE row dropped",
        lambda: V.check_by_suite(mutated_csv(data, "BY_SUITE.csv", drop_row)))

    # 10-12: BY_HOP.csv tampering
    add("BY_HOP correct bumped",
        lambda: V.check_by_hop(mutated_csv(data, "BY_HOP.csv", bump_correct)))
    add("BY_HOP row dropped",
        lambda: V.check_by_hop(mutated_csv(data, "BY_HOP.csv", drop_row)))

    def bump_hop_n(rows):
        rows[0]["n"] = str(int(rows[0]["n"]) + 1)

    add("BY_HOP n bumped",
        lambda: V.check_by_hop(mutated_csv(data, "BY_HOP.csv", bump_hop_n)))

    # 13-15: BY_SEED.csv tampering
    add("BY_SEED correct bumped",
        lambda: V.check_by_seed(mutated_csv(data, "BY_SEED.csv", bump_correct)))
    add("BY_SEED row dropped",
        lambda: V.check_by_seed(mutated_csv(data, "BY_SEED.csv", drop_row)))
    add("BY_SEED accuracy bumped",
        lambda: V.check_by_seed(mutated_csv(data, "BY_SEED.csv", bump_accuracy)))

    # 16-18: BY_CONDITION.csv tampering
    add("BY_CONDITION correct bumped",
        lambda: V.check_by_condition(mutated_csv(data, "BY_CONDITION.csv", bump_correct)))
    add("BY_CONDITION row dropped",
        lambda: V.check_by_condition(mutated_csv(data, "BY_CONDITION.csv", drop_row)))
    add("BY_CONDITION none bumped",
        lambda: V.check_by_condition(mutated_csv(data, "BY_CONDITION.csv",
                                                   lambda rows: rows[0].__setitem__(
                                                       "none", str(int(rows[0]["none"]) + 1)))))

    # 19-22: SCALING_512K.csv tampering
    def bump_scaling_correct(rows):
        rows[0]["P1_correct"] = str(int(rows[0]["P1_correct"]) + 1)

    add("SCALING P1_correct bumped",
        lambda: V.check_scaling(mutated_csv(data, "SCALING_512K.csv", bump_scaling_correct)))

    def bump_scaling_memory(rows):
        rows[0]["allocated_MiB"] = str(float(rows[0]["allocated_MiB"]) + 1.0)

    add("SCALING allocated_MiB bumped",
        lambda: V.check_scaling(mutated_csv(data, "SCALING_512K.csv", bump_scaling_memory)))

    def bump_scaling_toks(rows):
        rows[0]["ingest_tok_s"] = str(float(rows[0]["ingest_tok_s"]) + 1.0)

    add("SCALING ingest_tok_s bumped",
        lambda: V.check_scaling(mutated_csv(data, "SCALING_512K.csv", bump_scaling_toks)))

    add("SCALING row dropped",
        lambda: V.check_scaling(mutated_csv(data, "SCALING_512K.csv", drop_row)))

    # 23-26: HARDWARE.csv tampering
    def bump_hw_joules(rows):
        rows[0]["joules"] = str(float(rows[0]["joules"]) + 1.0)

    add("HARDWARE joules bumped",
        lambda: V.check_hardware(mutated_csv(data, "HARDWARE.csv", bump_hw_joules)))

    def bump_hw_wh(rows):
        rows[0]["Wh"] = str(float(rows[0]["Wh"]) + 0.001)

    add("HARDWARE Wh bumped",
        lambda: V.check_hardware(mutated_csv(data, "HARDWARE.csv", bump_hw_wh)))

    add("HARDWARE row dropped",
        lambda: V.check_hardware(mutated_csv(data, "HARDWARE.csv", drop_row)))

    def bump_hw_seconds(rows):
        rows[0]["seconds"] = str(float(rows[0]["seconds"]) + 0.1)

    add("HARDWARE seconds bumped",
        lambda: V.check_hardware(mutated_csv(data, "HARDWARE.csv", bump_hw_seconds)))

    # 27-30: BOARD_TOTAL.json tampering
    def bump_board_wh(obj):
        obj["Wh"] = obj["Wh"] + 0.001

    add("BOARD_TOTAL Wh bumped",
        lambda: V.check_hardware(mutated_json(data, "BOARD_TOTAL.json", bump_board_wh)))

    def bump_board_mean_w(obj):
        obj["mean_W"] = obj["mean_W"] + 0.1

    add("BOARD_TOTAL mean_W bumped",
        lambda: V.check_hardware(mutated_json(data, "BOARD_TOTAL.json", bump_board_mean_w)))

    def set_board_only_false(obj):
        obj["board_only"] = False

    add("BOARD_TOTAL board_only false",
        lambda: V.check_hardware(mutated_json(data, "BOARD_TOTAL.json", set_board_only_false)))

    def bump_board_samples(obj):
        obj["samples"] = obj["samples"] + 1

    add("BOARD_TOTAL samples bumped",
        lambda: V.check_hardware(mutated_json(data, "BOARD_TOTAL.json", bump_board_samples)))

    # 31-40: STAGE1_VERDICT.json gate tampering
    def flip_k1(obj):
        obj["gates"]["K1"] = not obj["gates"]["K1"]

    add("verdict K1 gate flipped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", flip_k1)))

    def flip_k3(obj):
        obj["gates"]["K3"] = not obj["gates"]["K3"]

    add("verdict K3 gate flipped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", flip_k3)))

    def set_decision_promote(obj):
        obj["decision"] = "PROMOTE"

    add("verdict decision set to PROMOTE",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", set_decision_promote)))

    def bump_k3_gain(obj):
        obj["K3"]["gain_pp"] = obj["K3"]["gain_pp"] + 1.0

    add("verdict K3 gain_pp bumped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", bump_k3_gain)))

    def bump_k1_short(obj):
        obj["K1"]["P2"]["short"] = obj["K1"]["P2"]["short"] + 1

    add("verdict K1 P2 short bumped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", bump_k1_short)))

    def bump_k2_end(obj):
        obj["K2"]["end_MiB"] = obj["K2"]["end_MiB"] + 1.0

    add("verdict K2 end_MiB bumped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", bump_k2_end)))

    def bump_null_count(obj):
        key = next(iter(obj["null"]))
        obj["null"][key][0] = obj["null"][key][0] + 1

    add("verdict null count bumped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", bump_null_count)))

    def bump_k3_draft(obj):
        obj["K3"]["draft_diagnostic"] = obj["K3"]["draft_diagnostic"] + 1

    add("verdict K3 draft_diagnostic bumped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", bump_k3_draft)))

    def flip_k1_qualifies(obj):
        obj["K1"]["P2"]["qualifies"] = not obj["K1"]["P2"]["qualifies"]

    add("verdict K1 P2 qualifies flipped",
        lambda: V.check_verdict(mutated_json(data, "STAGE1_VERDICT.json", flip_k1_qualifies)))

    # 41-44: FRAME_AUDIT.csv tampering
    def flip_frame_status(rows):
        rows[0]["status"] = "draft" if rows[0]["status"] != "draft" else "correct"

    add("FRAME_AUDIT status flipped",
        lambda: V.check_frame_audit(mutated_csv(data, "FRAME_AUDIT.csv", flip_frame_status)))

    add("FRAME_AUDIT row dropped",
        lambda: V.check_frame_audit(mutated_csv(data, "FRAME_AUDIT.csv", drop_row)))

    def flip_frame_order(rows):
        rows[0]["order"] = "draft_last" if rows[0]["order"] == "draft_first" else "draft_first"

    add("FRAME_AUDIT order flipped",
        lambda: V.check_frame_audit(mutated_csv(data, "FRAME_AUDIT.csv", flip_frame_order)))

    def bump_frame_calls(rows):
        rows[0]["calls"] = str(int(rows[0]["calls"]) + 1)

    add("FRAME_AUDIT calls bumped",
        lambda: V.check_frame_audit(mutated_csv(data, "FRAME_AUDIT.csv", bump_frame_calls)))

    # 45-47: CAUSALITY.json tampering
    def bump_causality_drift(obj):
        obj["drift"] = 1

    add("CAUSALITY drift bumped",
        lambda: V.check_causality(mutated_json(data, "CAUSALITY.json", bump_causality_drift)))

    def bump_causality_grid(obj):
        obj["grid"] = obj["grid"] + 1

    add("CAUSALITY grid bumped",
        lambda: V.check_causality(mutated_json(data, "CAUSALITY.json", bump_causality_grid)))

    def bump_causality_gpu(obj):
        obj["gpu"] = obj["gpu"] + 1

    add("CAUSALITY gpu bumped",
        lambda: V.check_causality(mutated_json(data, "CAUSALITY.json", bump_causality_gpu)))

    # 48-55: GPU_TEARDOWN.json tampering
    def bump_tear_weights(obj):
        obj["WEIGHTS"] = 1

    add("teardown WEIGHTS bumped",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", bump_tear_weights)))

    def bump_tear_allocated(obj):
        obj["allocated_bytes"] = 1

    add("teardown allocated_bytes bumped",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", bump_tear_allocated)))

    def bump_tear_reserved(obj):
        obj["reserved_bytes"] = 1

    add("teardown reserved_bytes bumped",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", bump_tear_reserved)))

    def bump_tear_ooms(obj):
        obj["ooms"] = 1

    add("teardown ooms bumped",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", bump_tear_ooms)))

    def set_tear_success_false(obj):
        obj["success"] = False

    add("teardown success false",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", set_tear_success_false)))

    def set_tear_guard_false(obj):
        obj["guard"] = False

    add("teardown guard false",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", set_tear_guard_false)))

    def corrupt_encoder(obj):
        obj["encoder_close"] = "0" * 64

    add("teardown encoder_close corrupted",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", corrupt_encoder)))

    def bump_tear_post_mib(obj):
        obj["post_mib"] = 100

    add("teardown post_mib bumped",
        lambda: V.check_teardown(mutated_json(data, "GPU_TEARDOWN.json", bump_tear_post_mib)))

    # 56-60: MUTATIONS.json tampering
    def bump_mut_killed(obj):
        obj["killed"] = obj["killed"] - 1

    add("MUTATIONS killed decremented",
        lambda: V.check_mutations(mutated_json(data, "MUTATIONS.json", bump_mut_killed)))

    def add_mut_survivor(obj):
        obj["survivors"] = ["fake/survivor"]

    add("MUTATIONS survivor added",
        lambda: V.check_mutations(mutated_json(data, "MUTATIONS.json", add_mut_survivor)))

    def bump_mut_attempted(obj):
        obj["attempted"] = obj["attempted"] + 1

    add("MUTATIONS attempted bumped",
        lambda: V.check_mutations(mutated_json(data, "MUTATIONS.json", bump_mut_attempted)))

    def flip_mut_result_killed(obj):
        obj["results"][0]["killed"] = False

    add("MUTATIONS result killed flipped",
        lambda: V.check_mutations(mutated_json(data, "MUTATIONS.json", flip_mut_result_killed)))

    def flip_mut_result_changed(obj):
        obj["results"][0]["changed"] = False

    add("MUTATIONS result changed flipped",
        lambda: V.check_mutations(mutated_json(data, "MUTATIONS.json", flip_mut_result_changed)))

    # 61-66: R4_PARITY.json tampering
    def bump_parity_exit(obj):
        obj[0]["exit"] = 1

    add("R4_PARITY exit bumped",
        lambda: V.check_parity(mutated_json(data, "R4_PARITY.json", bump_parity_exit)))

    def bump_parity_stderr(obj):
        obj[0]["stderr_bytes"] = 1

    add("R4_PARITY stderr bumped",
        lambda: V.check_parity(mutated_json(data, "R4_PARITY.json", bump_parity_stderr)))

    def drop_parity_entry(obj):
        obj.pop()

    add("R4_PARITY entry dropped",
        lambda: V.check_parity(mutated_json(data, "R4_PARITY.json", drop_parity_entry)))

    def change_parity_mode(obj):
        obj[0]["mode"] = "-I -B -X"

    add("R4_PARITY mode changed",
        lambda: V.check_parity(mutated_json(data, "R4_PARITY.json", change_parity_mode)))

    def change_parity_file(obj):
        obj[0]["file"] = "other.py"

    add("R4_PARITY file changed",
        lambda: V.check_parity(mutated_json(data, "R4_PARITY.json", change_parity_file)))

    def drift_parity_stdout(obj):
        obj[0]["stdout_sha256"] = "0" * 64

    add("R4_PARITY stdout drifted",
        lambda: V.check_parity(mutated_json(data, "R4_PARITY.json", drift_parity_stdout)))

    return mutants


def main():
    data = V.load_data(ROOT)
    V.run(data)

    mutants = build_mutants(data)
    survivors = []
    for name, fn in mutants:
        try:
            fn()
            survivors.append(name)
        except V.StudyError:
            pass
        except Exception as e:
            survivors.append(f"{name} (wrong error: {type(e).__name__})")

    total = len(mutants)
    killed = total - len(survivors)
    if survivors:
        print(f"FAIL {killed}/{total} survivors: {survivors}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS {killed}/{total} mutations killed, 0 survivors")


if __name__ == "__main__":
    main()
