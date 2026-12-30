"""CPU-only consistency verification for the prompt-cascade 512K falsification study.

A scientific FAIL is a valid observation; the gate rows record it explicitly.
Core mode (--core) skips the R4 receipt, gate recomputation and report checks
so the R4 receipt can be captured before those files exist; full mode runs
every check. Both modes print identical stdout.

The gate tables are recomputed from the shipped evidence CSVs with the original
summarize() logic and compared cell by cell against GATES.csv and
GATE_CRITERIA.csv. The sealed preregistration replay over the omitted pinned
inputs is not re-run here; those inputs and their digests are recorded in
RAW_OMISSIONS_PROVENANCE.json, and the detached seals, digest links and
chronology of the registration-lock-opening chain are verified directly.
"""

import os, sys
from pathlib import Path

os.environ.update(WEIGHTS="0", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv
from collections import defaultdict

from gates58 import *
from manifest58 import no_weights, verify_manifest, digest
from run_r4 import receipt_ok
from mutate_study import success

TABLES = ("WORKERS", "POOLED", "POINTER", "RETRIEVAL", "DIRECT", "SERVING", "OVERHEAD", "CUTS", "PRESSURE")


def convert(cell):
    try:
        return int(cell)
    except ValueError:
        pass
    try:
        return float(cell)
    except ValueError:
        return cell


def load_tables():
    data = defaultdict(list)
    for name in TABLES:
        with open(name + ".csv", newline="") as fp:
            for row in csv.DictReader(fp):
                data[name].append({k: convert(v) for k, v in row.items()})
    return data


def cell_text(value):
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def check_gate_tables(data):
    for name in ("GATES", "GATE_CRITERIA"):
        with open(name + ".csv", newline="") as fp:
            shipped = list(csv.DictReader(fp))
        recomputed = data[name]
        check(len(shipped) == len(recomputed), name + " row count")
        for s, r in zip(shipped, recomputed, strict=True):
            check(list(s) == list(r), name + " header")
            for key in s:
                check(cell_text(r[key]) == s[key], name + " cell " + key)


def main():
    no_weights()
    check(sys.argv[1:] in ([], ["--core"]), "arguments")
    core = bool(sys.argv[1:])
    verify_manifest()
    check(not weight_files(), "weight files")
    for p in ("PREREGISTRATION", "LOCK", "TEST_OPEN"):
        check(Path(p + ".sha256").read_text() == digest(p + ".json") + "  " + p + ".json\n", "seal")
    pr, k, o = (obj(p + ".json") for p in ("PREREGISTRATION", "LOCK", "TEST_OPEN"))
    check(k["preregistration"] == digest("PREREGISTRATION.json"), "lock preregistration link")
    check(o["lock"] == digest("LOCK.json"), "open lock link")
    check(pr["registered_ns"] < k["locked_ns"] < o["opened_ns"], "chain order")
    cleanup = obj("CLEANUP.json")
    check(cleanup == {p: h for p, h in k["artifacts"].items() if p.endswith(".pt")}, "cleanup hashes")
    mutations = obj("MUTATIONS.json")
    success(mutations)
    check(sum(mutations["families"].values()) == mutations["total"], "mutation families")
    data = load_tables()
    if not core:
        modes = receipt_ok(obj("R4_PARITY.json"))
        summarize(data, k, mutations, modes)
        check_gate_tables(data)
        report = Path("REPORT.md").read_text()
        for marker in ("G0", "G1a", "G1b", "G2a", "G2b", "G3", "G4", "G5", "PASS", "FAIL"):
            check(marker in report, "report marker " + marker)
    arm = k["arm"]
    print(
        "Prompt-cascade 512K study verified | WEIGHTS=0 | 3 banks | seals intact | mutations %d/%d"
        % (mutations["killed"], mutations["total"])
    )
    for r in data["POOLED"]:
        if r["arm"] == arm and r["model"] == "instruct" and r["split"] == "main":
            print(
                r["bank"],
                "AUROC %.6f  F1 %.6f  N->A %d/%d" % (r["auc"], r["retraction_f1"], r["NA"], r["proposed_N"]),
            )


if __name__ == "__main__":
    main()
