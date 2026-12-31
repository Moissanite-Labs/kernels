"""Recompute the selection, gates, factorial contrasts and board energy on CPU."""

import csv, gzip, hashlib, json, math, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from meter import aggregate, integrate
from rules import select, fidelity, release_thresholds, KEYS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def design(corpus):
    idx = corpus["indices"]
    windows = corpus["windows"]
    require(
        len(windows) == 128 and len(set(w["sha256"] for w in windows)) == 128,
        "unique windows",
    )
    require(
        set(corpus["tests"]) == {"test", "math", "arc"}
        and all(
            row["common_8grams"] == row["common_64chars"] == 0
            for row in corpus["tests"].values()
        ),
        "test overlap",
    )
    for name, counts in (
        ("P", (8, 0)),
        ("M", (6, 2)),
        ("holdout", (2, 2)),
        ("p2", (8, 0)),
        ("m2", (6, 2)),
    ):
        width = sum(counts)
        ids = idx[name]
        require(
            len(set(ids)) == len(ids) == width * (1 if name.endswith("2") else 8), name
        )
        for j in range(0, len(ids), width):
            kinds = [windows[i]["kind"] for i in ids[j : j + width]]
            require(
                [kinds.count(k) for k in ("wiki", "code")] == list(counts),
                "block composition",
            )
    require(
        all(set(idx[a]).isdisjoint(idx["holdout"]) for a in ("P", "M", "p2", "m2")),
        "selection overlap",
    )
    require(set(idx["p2"]) < set(idx["P"]) and set(idx["m2"]) < set(idx["M"]), "nested")
    require(
        len(set(idx["P"]) & set(idx["M"])) == 48
        and len(set(idx["p2"]) & set(idx["m2"])) == 6,
        "shared prose",
    )
    require(
        set(range(0, 64, 2)) < set(idx["M"])
        and set(idx["M"]) - set(idx["P"]) < set(range(1, 64, 2)),
        "historical design",
    )
    require(
        all(
            windows[i]["kind"] == ("wiki" if i < 112 else "code")
            for i in idx["holdout"]
        ),
        "domain indices",
    )
    offsets = sorted(w["offset"] for w in windows if w["kind"] == "wiki")
    require(min(y - x for x, y in zip(offsets, offsets[1:])) >= 256, "spacing")
    return True


def verify_timing(out, fit, name):
    with gzip.open(out / (name + ".csv.gz"), "rt") as f:
        reader = csv.reader(f)
        next(reader)
        samples = [list(map(float, row)) for row in reader]
    best = fit["best"]
    orders = ["raw", best, best, "raw"] * 2
    require([r["arm"] for r in fit["timed"]] == orders, "order")
    for r in fit["timed"]:
        obs = integrate(samples, r["start"], r["end"], 64)
        require(all(r[k] == v for k, v in obs.items()), "integration")
    timing = {}
    for name in ("raw", best):
        trials = [r for r in fit["timed"] if r["arm"] == name]
        obs = aggregate(trials)
        require(obs == fit["by_arm"][name], "NVML")
        timing[name] = dict(
            **obs, median_tps=statistics.median(t["event_tps"] for t in trials)
        )
    delta = statistics.median(fit["deltas_pct"])
    pairs = [
        100 * (v["event_tps"] / u["event_tps"] - 1)
        for u, v in zip(
            [r for r in fit["timed"] if r["arm"] == "raw"],
            [r for r in fit["timed"] if r["arm"] == best],
        )
    ]
    require(pairs == fit["deltas_pct"] and delta == fit["paired_median_pct"], "pairs")
    require(
        all(math.isclose(r["event_tps"], 64000 / r["event_ms"]) for r in fit["timed"]),
        "event speed",
    )
    return timing, delta


def verify_cold(out, fit, record):
    cold = read(out / "cold.json")
    require(cold["sha256"] == record["sha256"] and record["extra_bytes"] == 0, "shard")
    require(cold["sources"] == fit["sources"] and cold["cleanup_bytes"] == 0, "cold")
    require(cold["logit_sha256"] == record["logit_sha256"], "cold hashes")
    best = fit["best"]
    for k in KEYS:
        for arm in ("teacher", "A", best, "Null"):
            row = cold["quality"][k][arm]
            require(row == fit["quality"][k][arm], f"cold {k} {arm}")
            if arm == best:
                wins = sum(
                    x[1] < y[1]
                    for x, y in zip(
                        row["windows"], cold["quality"][k]["A"]["windows"], strict=True
                    )
                )
                require(wins == row["wins"] == 8, "cold wins")
    for arm in ("A", best):
        require(cold["greedy"][arm] == fit["greedy"][arm], "cold continuation")
    require(fidelity(cold["quality"], best) == cold["criteria"], "cold criteria")
    require(release_thresholds(cold["quality"], best), "cold K1")
    for a, b in zip(fit["timed"], cold["timed"], strict=True):
        for key in ("arm", "rep", "tokens_sha256"):
            require(a[key] == b[key], "cold timing " + key)
    timing, delta = verify_timing(out, dict(cold, best=best), "cold")
    status = {}
    for script in ("test_cpu", "verify_gpu"):
        rc = int((out / (script + ".rc")).read_text())
        require(rc == 0, script)
        status[script] = rc
    require((out / "test_cpu.stderr").read_text().rstrip().endswith("OK"), "CPU output")
    gpu = read(out / "verify_gpu.stdout")
    require(set(gpu["tests"]) == {"reasoning", "code"}, "GPU cases")
    for case in gpu["tests"].values():
        require(
            case["identical_logit_bytes"]
            and case["max_abs_logit_diff"] == 0
            and case["matched_tokens"] == 128
            and case["greedy_flips"] == 0
            and case["cleanup_bytes"] == 0,
            "GPU parity",
        )
    memory = {
        name: int((out / (name + ".post_exit_mib")).read_text())
        for name in ("release", "cold", "verify_gpu")
    }
    require(all(0 <= m < 50 for m in memory.values()), "post-exit VRAM")
    return dict(timing=timing, delta=delta, status=status, post_exit_mib=memory)


def run(out):
    def result(name):
        return read(out / (name + ".json"))

    require(result("pre") == result("post"), "model fingerprints")
    fit, small, trace = map(result, ("fit", "small", "trace"))
    locked, corpus = map(result, ("selection", "corpus"))
    history = read(HERE / "controls.json")
    prior = read(HERE / "prior.json")
    for name in ("trace", "fit", "small"):
        stage = result(name)
        require(
            stage["cleanup_bytes"] == 0
            and int((out / (name + ".post_exit_mib")).read_text()) < 50,
            "teardown",
        )
        require(
            stage["sources"] == history["sources"] == prior["sources"], "split hashes"
        )
        require(stage["calibration"] == corpus["sha256"], "calibration hash")
    require(
        all(fit[k] == v for k, v in locked.items()) and "quality" not in locked,
        "selection lock",
    )
    require(
        locked["protocol_sha256"]
        == hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
        == (out / "protocol.sha256").read_text().split()[0],
        "rule hash",
    )
    require(all(locked[k] == v for k, v in select(locked["cv"]).items()), "selection")
    require(locked["seed"] == 16005 and locked["permutations_checked"] == 231, "null")
    changed = {}
    for arm in ("P", "M", "p2", "m2"):
        details = result("fit_" + arm)
        require(len(details) == 231, "projectors")
        for d in details.values():
            require(d["cv_sse"][d["index"]] == min(d["cv_sse"]), "ridge CV")
            if arm in ("P", "M"):
                require(
                    d["etas"] == [0.25, 2.0, 16.0] and len(d["cv_delta_by_fold"]) == 8,
                    "full grid",
                )
                require(
                    math.isclose(
                        sum(d["cv_delta_by_fold"]) + d["base_sse"],
                        min(d["cv_sse"]),
                        rel_tol=1e-9,
                    ),
                    "fold sums",
                )
        changed[arm] = sum(d["changed"] for d in details.values())
    for details in fit["norm"].values():
        norm = details["readout"]
        for name, indices in (("scalar", range(1, 4)), ("diagonal", range(4, 13))):
            for j in indices:
                require(
                    math.isclose(
                        norm["loss"][j],
                        statistics.mean(r[j][0] + 0.05 * r[j][1] for r in norm["cv"]),
                        rel_tol=1e-12,
                    ),
                    "norm objective",
                )
            require(
                norm[name] == min(indices, key=lambda j: norm["loss"][j]), "proposal"
            )
    q = fit["quality"]
    best = locked["best"]
    rmse = {**fit["rmse"], **small["rmse"]}
    greedy = {**fit["greedy"], **small["greedy"]}
    for arm in ("2K", "50/50"):
        rmse[arm] = {k: dict(relative=history[arm]["rmse"][k]) for k in KEYS}
        greedy[arm] = history[arm]["greedy"]
    effects = {}
    for k in KEYS:
        for a in ("2K", "50/50"):
            q[k][a] = history[a]["quality"][k]
        for arm in ("p2", "m2"):
            q[k][arm] = small["quality"][k][arm]
        for a, ref in (("A", "raw"), ("2K", "3")):
            old = prior["quality"][k][ref]
            require(
                all(q[k][a][v] == old[v] for v in ("ppl", "nll", "kl", "top1_pct")),
                "reference drift",
            )
            require(
                [r[:3] for r in q[k][a]["windows"]] == old["windows"], "window drift"
            )
        for arm, m in q[k].items():
            require(
                len(m["windows"]) == 8 and math.exp(m["nll"]) == m["ppl"], "perplexity"
            )
            if arm != "teacher":
                require(
                    m["wins"]
                    == sum(
                        u[1] < v[1] for u, v in zip(m["windows"], q[k]["A"]["windows"])
                    ),
                    "wins",
                )
                require(len(rmse[arm][k]["relative"]) == 4, "passes")

        def diff(a, b):
            return q[k][b]["kl"] - q[k][a]["kl"]

        effects[k] = dict(
            size_prose=diff("p2", "P"),
            size_mixed=diff("m2", "M"),
            mix_2K=diff("p2", "m2"),
            mix_16K=diff("P", "M"),
            interaction=diff("P", "M") - diff("p2", "m2"),
            to_half=diff("M", "50/50"),
            historical_to_P=diff("2K", "P"),
        )
    for seq in greedy.values():
        for k in KEYS[1:]:
            d = seq[k]
            eq = [
                [u == v for u, v in zip(a, b, strict=True)]
                for a, b in zip(d["tokens"], trace["greedy"][k], strict=True)
            ]
            require(
                len(eq) == 8
                and all(len(r) == 16 for r in eq)
                and d["exact"] == sum(map(all, eq))
                and d["matched"] == sum(map(sum, eq)),
                "greedy",
            )
    timing, delta = verify_timing(out, fit, "fit")
    require(
        fit["layout_check"]["extra_bytes"] == 0
        and all(x == 0 for x in fit["memory_roundtrip"]["max_logit_diff"].values()),
        "memory reload",
    )
    criteria = fidelity(q, best)
    require(criteria == fit["fidelity"], "fidelity drift")
    require(
        all(
            v["new_windows"] == 128 and v["max_shared"] == [0, 0]
            for v in result("overlap").values()
        ),
        "scored slice overlap",
    )
    checks = dict(
        K1=all(v["passed"] for v in criteria.values()),
        K2=design(corpus),
        speed_ok=abs(delta) <= 1,
    )
    audit = dict(
        **checks,
        criteria=criteria,
        delta=delta,
        timing=timing,
        best=best,
        changed=changed,
        quality=q,
        greedy=greedy,
        rmse=rmse,
        effects=effects,
        K3=None if checks["speed_ok"] else False,
        disk_reload=None,
        K4=None,
        eligible_for_disk_check=all(checks.values()),
        verdict="PENDING_DISK_CHECK" if all(checks.values()) else "NO_RELEASE",
    )
    if (out / "release.json").exists():
        stage = result("release")
        require(
            stage["cleanup_bytes"] == 0
            and int((out / "release.post_exit_mib").read_text()) < 50,
            "release cleanup",
        )
        record = stage["disk_reload"]
        require(
            stage["sources"] == fit["sources"]
            and record["max_logit_diff"] == {k: 0.0 for k in KEYS},
            "disk",
        )
        require(
            record["logit_sha256"] == fit["memory_roundtrip"]["logit_sha256"],
            "logit digests",
        )
        require(
            record["bytes"] == read(HERE / "reference.json")["inputs"]["release_bytes"],
            "disk bytes",
        )
        expected = {
            path + ".scales_f16"
            for path, d in result("fit_" + best[0]).items()
            if d["changed"]
        }
        if best.endswith("+N"):
            expected.add("model.norm_f.weight")
        require(
            set(record["changed"]) == expected
            and len(record["changed"]) == len(expected),
            "allowed changes",
        )
        require(all(checks.values()), "disk prerequisites")
        cold = verify_cold(out, fit, record)
        passed = abs(cold["delta"]) <= 1
        audit.update(
            K3=passed,
            disk_reload=record,
            cold=cold,
            verdict="PENDING_VERIFICATION" if passed else "NO_RELEASE",
        )
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(checks, criteria)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
