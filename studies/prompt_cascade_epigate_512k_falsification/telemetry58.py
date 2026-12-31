"""Reintegrate measured board power, validate paired receipts and stimuli."""

from analysis58 import *
from bisect import bisect_left, bisect_right
from lock58 import lock_body
from forensic58 import diagnose
from calibration58 import risk


def verify_freeze(label, run, freeze, models, after):
    m = "base" if label.startswith("base_") else "instruct"
    h = models[m]["fingerprint"]
    check(
        freeze["worker"] == label
        and freeze["model"] == m
        and freeze["parameters"] == 1543714304
        and freeze["trainable"] == 0,
        "model identity",
    )
    check(
        run["opening_sha256"] == h == run["closing_sha256"] == freeze["before"] == freeze["after"],
        "model fingerprint",
    )
    check(
        run["guard"] == run["offline"] == "1" and run["device"] == "NVIDIA GeForce RTX 3080 Laptop GPU",
        "device",
    )
    check(run["state"] == "ok" and run["cleanup_ok"] is True and run["cleanup_bytes"] == 0, "worker cleanup")
    check(
        run["start"] <= freeze["start"] < freeze["end"] <= run["end"] < after[0]
        and 0 < run["end"] - run["start"] < 1500 * 10**9,
        "worker chronology",
    )
    check(len(after) == 3 and after[1] == 0 and 0 <= after[2] < 50, "post exit")


def integral(trace, span):
    check(len(span["intervals"]) == 1, "single synchronized measurement")
    a, b = span["intervals"][0]
    ts = [x[0] for x in trace]
    check(ts[0] < a[0] < b[0] < ts[-1], "measurement bounds")
    points = [a] + trace[bisect_right(ts, a[0]) : bisect_left(ts, b[0])] + [b]
    sec = (b[0] - a[0]) * 1e-9
    area = sum((v[0] - u[0]) * (v[1] + u[1]) for u, v in zip(points, points[1:]))
    j = area / 2e12
    n = span["tokens"]
    check(
        n in LENGTHS
        and len(points) > 50
        and sec > 0
        and j > 0
        and all(0 < s[1] < 200000 and s[2] > 0 for s in points),
        "telemetry range",
    )
    stats = dict(
        samples=len(points),
        seconds=sec,
        joules=j,
        nvml_avg_power_w=j / sec,
        energy_j_per_tok=j / n,
        energy_tok_per_j=n / j,
        energy_wh_run=j / 3600,
    )
    check(span == dict(stats, intervals=span["intervals"], tokens=n), "power integral")
    return stats, max(x[2] for x in points)


def verify_telemetry(power, run):
    trace = power["trace"]
    check(power["units"] == ["monotonic_ns", "mW", "bytes"] and len(trace) >= 100, "NVML sample count")
    check(all(0 < t and 0 < p < 200000 and 0 < mem <= 8192 * 1048576 for t, p, mem in trace), "NVML units")
    check(
        all(b[0] > a[0] for a, b in zip(trace, trace[1:])) and max(x[2] for x in trace) == run["board_peak"],
        "NVML trace",
    )


def check_loco(k):
    for a in [ONLY, VER]:
        v = k["fits"][a]
        for fold in v["folds"]:
            for name in ("cv", "refit"):
                m = fold[name]
                check(sum(m) == 288 and sum(m[3:6]) == 144 and risk(m) <= 0.015, "LOCO constraint")


def check_chain():
    pr, k, o = [obj(p + ".json") for p in ("PREREGISTRATION", "LOCK", "TEST_OPEN")]
    for p in ("PREREGISTRATION", "LOCK", "TEST_OPEN"):
        check(Path(p + ".sha256").read_text() == digest(p + ".json") + "  " + p + ".json\n", "seal")
    check(
        k == dict(lock_body(), locked_ns=k["locked_ns"]) and o["lock"] == digest("LOCK.json"), "lock replay"
    )
    check(pr["registered_ns"] < k["locked_ns"] < o["opened_ns"], "chain order")
    check_loco(k)
    check(obj("inputs/LOCK.json")["threshold"] == 0 and obj("FORENSICS.json") == diagnose(), "sign check")
    for seed in SEEDS:
        d = obj("raw/dev" + str(seed) + ".json")
        for p in d["ptr"]:
            valid_pointer(p)
        for arm, answers in d["prompts"].items():
            for z in answers.values():
                prompt_ok(arm, z, None)
    return pr, k, o


def workers(out, pr, k, o):
    optional = Path("raw/base_transfer.run.json").exists()
    labels = ["fit_instruct", "bench_instruct", "test_instruct"] + ["base_transfer"] * optional
    for ext in ["run.json", "freeze.json", "power.gz", "mem_kib", "pre_mib", "post_mib"]:
        check(
            set(p.name.split(".")[0] for p in Path("raw").glob("*." + ext)) == set(labels), "worker inventory"
        )
    end = pr["registered_ns"]
    for label in labels:
        tag = "raw/" + label
        r = obj(tag + ".run.json")
        f = obj(tag + ".freeze.json")
        post = list(map(int, Path(tag + ".post_mib").read_text().split()))
        mem = int(Path(tag + ".mem_kib").read_text())
        before, free = map(int, Path(tag + ".pre_mib").read_text().split(","))
        check(before <= 5 and free > 7400 and mem >= 10485760, "admission")
        verify_freeze(label, r, f, obj("MODELS.json")["models"], post)
        check(end < r["start"], "worker serial")
        end = post[0]
        if label == "fit_instruct":
            check(end < k["locked_ns"] and len(f["fits"]) == 3, "fit chronology")
        else:
            check(r["start"] > o["opened_ns"] and not f["fits"], "test chronology")
        required = ["worker58.py", "guard.sh", "engine55.py", "semantic58.py", label.split("_")[0] + "58.py"]
        if label.startswith(("test_", "base_")):
            required += ["records58.py", "test58.py", "core58.py"]
        check(all(r["sources"][p] == digest(p) for p in required), "worker source")
        power = json.loads(gzip.decompress(Path(tag + ".power.gz").read_bytes()))
        verify_telemetry(power, r)
        if label == "bench_instruct":
            bench = power
        else:
            check(not power["meters"], "extra measurement")
        out["WORKERS"].append(
            dict(
                worker=label,
                model=f["model"],
                gpu=r["device"],
                torch=r["torch"],
                opening=f["before"],
                closing=f["after"],
                start=r["start"],
                end=r["end"],
                seconds=(r["end"] - r["start"]) / 1e9,
                pre_MiB=before,
                exit=post[1],
                post_ns=end,
                post_MiB=post[2],
                teardown_B=r["cleanup_bytes"],
                peak_B=r["peak_bytes"],
            )
        )
    return bench


def serving(out, power):
    ms = power["meters"]
    rows = obj("raw/serving.json")
    check(len(ms) == len(rows) == 30, "measurement inventory")
    readings = iter(rows)
    last = 0
    seed = SEEDS[0]
    for bi, part in enumerate(PARTS):
        select(part)
        lens, ev = classify(seed, union_tables())
        lookup = ev[obj("LOCK.json")["arm"]]
        by = partitions(lens)
        for ii, n in enumerate(LENGTHS):
            seq = next(episodes(trial(seed, n, 3), lens, by))[1]
            size, pin = encoded_identity(seq, lens)
            tokens = token_hash(seq)
            check(n == size, "serving size")
            padded = 0
            for j in range(0, len(seq), 8192):
                sub = seq[j : j + 8192]
                for lo, hi, b in [
                    (0, 16, 160),
                    (16, 24, 120),
                    (24, 32, 96),
                    (32, 48, 64),
                    (48, 80, 40),
                    (80, 256, 12),
                ]:
                    padded += math.ceil(sum(lo < lens[s] <= hi for s in sub) / b) * b * hi
            tab = Ledger()
            for s in seq:
                if lookup[s][0]:
                    tab.step(*event(lookup[s]))
            modes = ["LOCAL", "WINNER"]
            stats = {}
            for mode in modes if (ii + bi) % 2 == 0 else modes[::-1]:
                r = next(readings)
                key = part + "_" + mode + "_" + str(n)
                check(
                    r["key"] == key
                    and r["mode"] == mode
                    and r["bank"] == BANK[part]
                    and ms[key]["tokens"] == r["n"] == n,
                    "key",
                )
                check(
                    r["clauses"] == len(seq)
                    and r["padded"] == padded
                    and r["token_sha"] == tokens
                    and r["pin"] == pin,
                    "stimuli",
                )
                start, stop = ms[key]["intervals"][0]
                check(last < start[0] < stop[0], "window order")
                last = stop[0]
                local = mode == "LOCAL"
                proposals = sum(bool(lookup[s][2]) for s in seq)
                check(r["proposed"] == (0 if local else proposals), "timed proposals")
                check(
                    r["event_sha"] == (sha(b"") if local else packed_hash(lookup[s] for s in seq)),
                    "timed events",
                )
                check(r["result"] == ("" if local else sha(tab.packed())), "timed table")
                result, board = integral(power["trace"], ms[key])
                check(
                    2900 * 1048576 < r["allocated"] <= r["reserved"] <= 8192 * 1048576
                    and 0 <= r["prompt_ns"] < result["seconds"] * 1e9,
                    "measurement range",
                )
                stats[mode] = result
                out["SERVING"].append(
                    dict(
                        bank=BANK[part],
                        tokens=n,
                        mode=mode,
                        clauses=len(seq),
                        padded=padded,
                        proposals=r["proposed"],
                        prompt_batches=r["prompt_batches"],
                        prompt_seconds=r["prompt_ns"] / 1e9,
                        tok_s=n / result["seconds"],
                        allocated_MiB=r["allocated"] / 1048576,
                        reserved_MiB=r["reserved"] / 1048576,
                        board_MiB=board / 1048576,
                        **result,
                        token_sha=tokens,
                    )
                )

            def pct(k):
                return (stats["WINNER"][k] / stats["LOCAL"][k] - 1) * 100

            out["OVERHEAD"].append(
                dict(
                    bank=BANK[part],
                    tokens=n,
                    wall_pct=pct("seconds"),
                    energy_pct=pct("joules"),
                    tok_s=n / stats["WINNER"]["seconds"],
                    **stats["WINNER"],
                )
            )
