"""Targeted negative tests on decoded evidence, independent of the package checksum."""

import os, sys
from pathlib import Path

os.environ.update(WEIGHTS="0", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gates58 import *
from manifest58 import line_ok, no_weights, verify_manifest
from bank55 import audit, CUES
from collections import Counter


def exercise():
    totals = Counter()
    failures = []

    def reject(family, fn, *args):
        totals[family] += 1
        try:
            fn(*args)
        except ValueError:
            return
        except Exception as exc:
            failures.append([family, totals[family], "crash", type(exc).__name__])
        else:
            failures.append([family, totals[family], "survived"])

    k = obj("LOCK.json")
    check_loco(k)
    for a in [ONLY, VER]:
        for j in range(4):
            for field in ("cv", "refit"):
                altered = copy.deepcopy(k)
                values = altered["fits"][a]["folds"][j][field]
                values[3] = 3
                values[4] = 141
                values[5] = 0
                reject("LOCO", check_loco, altered)
    for part in PARTS:
        for cue in sorted(CUES[part]):
            reject("quarantine", audit, [["test", "A " + cue + " sentence."]])
    for s in SEEDS:
        d = obj("raw/dev" + str(s) + ".json")
        for p in d["ptr"]:
            valid_pointer(p)
            reject("pointer", valid_pointer, p[:4] + [0x7FC00000])
        for a, ans in d["prompts"].items():
            for z in ans.values():
                prompt_ok(a, z, None)
                changed = copy.deepcopy(z)
                if a == VER:
                    changed[0] = 0.25
                else:
                    changed[1][1] = 0.25
                reject("probability", prompt_ok, a, changed, None)
    for tag in sorted(Path("raw").glob("*.run.json")):
        label = tag.name.split(".")[0]
        run = obj(tag)
        freeze = obj("raw/" + label + ".freeze.json")
        post = list(map(int, Path("raw/" + label + ".post_mib").read_text().split()))
        models = obj("MODELS.json")["models"]
        verify_freeze(label, run, freeze, models, post)
        for key, value in [
            ("opening_sha256", ""),
            ("closing_sha256", ""),
            ("cleanup_bytes", 1),
            ("offline", "0"),
            ("state", "error"),
            ("device", "cpu"),
            ("guard", "0"),
            ("start", run["end"]),
        ]:
            reject("worker", verify_freeze, label, run | {key: value}, freeze, models, post)
        for key, value in [("trainable", 1), ("before", ""), ("after", ""), ("parameters", 0)]:
            reject("worker", verify_freeze, label, run, freeze | {key: value}, models, post)
        reject("worker", verify_freeze, label, run, freeze, models, post[:2] + [50])
    power = json.loads(gzip.decompress(Path("raw/bench_instruct.power.gz").read_bytes()))
    for span in power["meters"].values():
        # Bound each negative check to the bracketing samples for that interval.
        a, b = span["intervals"][0]
        trace = power["trace"]
        ts = [x[0] for x in trace]
        region = trace[bisect_left(ts, a[0]) - 1 : bisect_right(ts, b[0]) + 1]
        integral(region, span)
        for key in (
            "samples",
            "joules",
            "seconds",
            "energy_j_per_tok",
            "energy_tok_per_j",
            "energy_wh_run",
            "nvml_avg_power_w",
        ):
            reject("NVML", integral, region, span | {key: span[key] + 1})
    arm = k["arm"]
    w = k["fits"][arm]["thresholds"]
    for part in PARTS:
        select(part)
        for seed in SEEDS:
            for item, record in zip(sides(seed, 0), load(prefix(seed) + ".cut0.gz"), strict=True):
                check_cut(item, record, arm, w)
                altered = copy.deepcopy(record)
                altered[4] = "00"
                reject("prefix_state", check_cut, item, altered, arm, w)
                altered = copy.deepcopy(record)
                altered[3][0][0] += 1
                reject("action", check_cut, item, altered, arm, w)
                row = copy.deepcopy(record[2][0])
                row[0][-1] = (row[0][-1] + 1) % 3
                reject("routing", detail_ok, item[2][0], row, arm, w)
    for p in sorted(Path(".").glob("*.csv")):
        if p.name in ["GATES.csv", "GATE_CRITERIA.csv"]:
            continue
        raw = p.read_bytes()
        compare_table(raw, raw)
        reject("table", compare_table, raw[1:], raw)
    for p in ["LOCK.json", "TEST_OPEN.json", "PREREGISTRATION.json", "FORENSICS.json"]:
        h = digest(p)
        line_ok(h + "  " + p)
        reject("seal", line_ok, ("f" if h[0] == "0" else "0") + h[1:] + "  " + p)
    n = sum(totals.values())
    return dict(
        total=n,
        killed=n - len(failures),
        survivors=sum(v[2] == "survived" for v in failures),
        crashes=sum(v[2] == "crash" for v in failures),
        families=dict(totals),
        failed=failures,
    )


def success(m):
    check(
        m["total"] >= 1000
        and m["total"] == m["killed"]
        and m["crashes"] == m["survivors"] == 0
        and not m["failed"],
        "mutations",
    )


if __name__ == "__main__":
    no_weights()
    verify_manifest()
    m = exercise()
    success(m)
    check(m == obj("MUTATIONS.json"), "mutation receipt")
    print("Prompt-cascade study mutation checks passed, %d/%d killed, 0 survivors, 0 crashes" % (m["killed"], m["total"]))
