"""All acceptance criteria. Missing data fails closed."""

from telemetry58 import *
import operator, io, os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def one_match(rows, **keys):
    found = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    check(len(found) == 1, "unique table cell")
    return found[0]


def summarize(out, k, mutations, modes):
    w = out["WORKERS"]
    a = k["arm"]
    result = []
    for part in PARTS:
        b = BANK[part]

        def subset(table):
            return [r for r in out[table] if r["bank"] == b]

        def add(g, name, value, op, target):
            ok = {"=": operator.eq, ">=": operator.ge, "<=": operator.le, "<": operator.lt}[op](value, target)
            result.append(
                dict(
                    bank=b,
                    gate=g,
                    criterion=name,
                    observed=value,
                    op=op,
                    target=target,
                    result="PASS" if ok else "FAIL",
                )
            )

        q = obj("PREREGISTRATION.json")["quarantine"]
        for key in ("cue_hits", "stem_hits", "snowball_hits"):
            add("G0", key, sum(v[key] for v in q["banks"].values()), "=", 0)
        add("G0", "marked cues", len(q["cues"][part]), "=", 37 if part == "ood" else 24)
        add("G0", "intersections between banks", sum(q["cross_hits"]), "=", 0)
        add("G0", "paired fingerprints", sum(r["opening"] == r["closing"] for r in w), "=", len(w))
        add(
            "G0", "archive proposal differences", sum(z["prior_different"] for z in subset("POINTER")), "=", 0
        )
        add(
            "G1a",
            "maximum LOCO risk",
            max(f[x] for f in k["fits"][a]["folds"] for x in ["risk", "refit_risk"]),
            "<=",
            0.015,
        )
        cell = one_match(subset("POOLED"), model="instruct", arm=a, split="main")
        for key, op, target in [
            ("auc", ">=", 0.985),
            ("retraction_f1", ">=", 0.95),
            ("false_write", "<=", 0.03),
        ]:
            add("G1a", key, cell[key], op, target)
        ptr = subset("POINTER")
        add("G1b", "grid facts", sum(z["grid_total"] for z in ptr), "=", 5760)
        add("G1b", "exact grid fraction", sum(z["grid_exact"] for z in ptr) / 5760, ">=", 0.99)
        add("G1b", "prose proposals", sum(z["prose_proposed"] for z in ptr), "=", 0)
        add("G1b", "prose writes", sum(z["prose_writes"] for z in ptr), "=", 0)
        for c, threshold in [("clean", 65), ("poison", 65), ("diverse", 62), ("update", 65)]:
            r = one_match(subset("RETRIEVAL"), arm=a, condition=c, tokens=524288)
            add(
                "G2a",
                ("live overwrite" if c == "update" else c) + " 512K",
                r["edited" if c == "update" else "correct"],
                ">=",
                threshold,
            )
        d = subset("DIRECT")
        add("G2b", "byte paths", len(d), "=", 35)
        for key in ("event_delta", "action_delta", "answer_delta", "state_delta"):
            add("G2b", key, sum(z[key] for z in d), "=", 0)
        peaks = [r["allocated_MiB"] for r in subset("SERVING") if r["mode"] == "WINNER"]
        add("G3", "pairs", len(peaks), "=", 5)
        add("G3", "peak levels", len(set(peaks)), "=", 1)
        add("G3", "allocated GiB", max(peaks) / 1024, "<", 3.5)
        add("G3", "512K wall_pct", one_match(subset("OVERHEAD"), tokens=524288)["wall_pct"], "<", 4)
        cuts = subset("CUTS")
        add("G4", "cuts", len(cuts), "=", 240)
        add("G4", "changed continuations", sum(z["changed"] for z in cuts), "=", 240)
        add("G4", "prefix discrepancies", sum(z["different"] for z in cuts), "=", 0)
        add("G4", "validated pressure events", out["PRESSURE"][0]["verified"], "=", 49152)
        add("G5", "interrupted workers", sum(r["exit"] != 0 for r in w), "=", 0)
        add(
            "G5",
            "freeze and exit pairs",
            len(w),
            "=",
            4 if Path("raw/base_transfer.run.json").exists() else 3,
        )
        add("G5", "teardown bytes", sum(r["teardown_B"] for r in w), "=", 0)
        add("G5", "maximum post MiB", max(r["post_MiB"] for r in w), "<", 50)
        add(
            "G5",
            "registered to last exit seconds",
            (w[-1]["post_ns"] - obj("PREREGISTRATION.json")["registered_ns"]) / 1e9,
            "<=",
            1680,
        )
        add("G5", "model or head tensors", len(weight_files()), "=", 0)
        add("G5", "mutations killed", mutations["killed"], "=", mutations["total"])
        for key in ("survivors", "crashes"):
            add("G5", key, mutations[key], "=", 0)
        add("G5", "read-only fresh clone R4 modes per script", modes, "=", 3)
    out["GATE_CRITERIA"] = result
    for b in BANK.values():
        for g in ["G0", "G1a", "G1b", "G2a", "G2b", "G3", "G4", "G5"]:
            cells = [r for r in result if r["bank"] == b and r["gate"] == g]
            bad = [r["criterion"] for r in cells if r["result"] == "FAIL"]
            out["GATES"].append(
                dict(
                    bank=b,
                    gate=g,
                    result="FAIL" if bad else "PASS",
                    criteria=len(cells),
                    passed=len(cells) - len(bad),
                    failed_criteria=" | ".join(bad),
                )
            )


def weight_files():
    return [
        p
        for p in Path(".").rglob("*")
        if p.suffix in {".pt", ".safetensors", ".pth", ".ckpt", ".bin", ".onnx"} and p.is_file()
    ]


def aggregate(seed_results):
    out = union_tables()
    for d in seed_results:
        merge(out, d)
    pr, k, opened = check_chain()
    power = workers(out, pr, k, opened)
    if len(out["WORKERS"]) == 4:
        base_tables(out)
    serving(out, power)
    pooled(out)
    combine_grid(out)
    paired(out)
    historical_attacks(out)
    check_pressure()
    out["PRESSURE"].append(dict(seeds=32, policies=3, events_per_seed=512, verified=49152))
    out["QUARANTINE"] = [
        dict(group=g, **{k: v for k, v in r.items() if k != "counts"})
        for g, r in pr["quarantine"]["banks"].items()
    ]
    for arm, v in k["fits"].items():
        for fold in v["folds"]:
            out["LOCO"].append(
                dict(
                    arm=arm,
                    group=fold["group"],
                    tau_F=fold["f"],
                    tau_T=fold["t"],
                    F_all=v["thresholds"][0],
                    cv_NA=fold["cv"][3],
                    cv_N=sum(fold["cv"][3:6]),
                    risk=fold["risk"],
                    refit_risk=fold["refit_risk"],
                    cv_utility=v["cv_utility"],
                    selected=int(arm == k["arm"]),
                )
            )
    return out


def derive():
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("fork")) as pool:
        data = list(pool.map(per_seed, SEEDS))
    return aggregate(data)


def table_path(name):
    return Path(name + ".csv" + (".gz" if name in ["PREDICTIONS", "TRIALS"] else ""))


def compare_table(data, expected):
    diff_check(data, expected, "derived table mismatch")


def handle_tables(out, write=False):
    for name, rows in out.items():
        p = table_path(name)
        value = csv_bytes(rows)
        if write:
            p.write_bytes(gzip.compress(value, compresslevel=5, mtime=0) if p.suffix == ".gz" else value)
        else:
            actual = p.read_bytes()
            if p.suffix == ".gz":
                actual = gzip.decompress(actual)
            try:
                compare_table(actual, value)
            except ValueError as e:
                raise ValueError(name) from e
