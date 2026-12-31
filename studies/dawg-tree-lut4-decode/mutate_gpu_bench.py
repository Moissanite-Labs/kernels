"""Semantic fault injection into copies of real GPU evidence. No GPU access."""

from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_gpu_bench as v


def faults(directory):
    plan, prompts = v.inputs()
    clean = v.read(directory / (plan["tasks"][0] + ".json"))
    v.task(clean, plan, prompts, 0)
    killed = {}

    def reject(label, fn, *args):
        v.check(label not in killed, "duplicate mutation")
        try:
            fn(*args)
        except v.Invalid as error:
            killed[label] = str(error)
        else:
            raise RuntimeError(f"survived {label}")

    def assignment(label, path, change, args, validate):
        copy = deepcopy(args)
        obj = copy
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = change(obj[path[-1]])
        reject(label, validate, copy)

    def increase(x):
        return x + 1

    def task(obj):
        return v.task(obj, plan, prompts, 0)

    for name in v.ARMS:
        for key, path, edit in [
            ("output flip", ["ids", 1], increase),
            ("truncated", ["ids"], lambda a: a[:-1]),
            ("extra EOS", ["ids"], lambda a: a + [11]),
            ("cache", ["cache_sha256"], lambda _: "a" * 64),
            ("emitted", ["trace", 0, 1, 0], increase),
            ("greedy", ["trace", 0, 3, 0], increase),
            ("power", ["nvml", 10, "power"], increase),
        ]:
            assignment(name + " " + key, ["runs", name] + path, edit, clean, task)
    for name in v.ARMS[1:]:
        row = clean["runs"][name]
        idx = next(i for i, r in enumerate(row["trace"]) if r[2])

        def validate(r, arm=name):
            return v.measure(r, arm, prompts[clean["name"]][1])

        for key, field, edit in [
            ("drop proposal", [2], lambda _: None),
            ("short predictions", [3], lambda a: a[:-1]),
            ("nonfinite sentinel", [3, 0], lambda _: -1),
            ("wrong bonus", [3, -1], increase),
        ]:
            if key == "wrong bonus" and len(row["trace"][idx][1]) != len(
                row["trace"][idx][3]
            ):
                continue
            assignment(name + " " + key, ["trace", idx] + field, edit, row, validate)
        if name.startswith("tree"):
            for label, field in [
                ("root", [0, 0]),
                ("parent", [1, 1]),
                ("gather", [2, 1]),
            ]:
                assignment(
                    name + " " + label,
                    ["trace", idx, 2] + field,
                    increase,
                    row,
                    validate,
                )
        else:
            assignment(
                name + " proposed ID", ["trace", idx, 2, 0], increase, row, validate
            )

    for key in ["prompt_tokens", "regime", "order", "name"]:
        assignment(key, [key], lambda _: None, clean, task)
    for key in [
        "tok_s",
        "tokens",
        "blocks",
        "accepted",
        "branched",
        "steps",
        "snapshot_bytes",
        "speedup",
        "latency_ratio",
        "compared",
        "mismatches",
        "bypass_rate",
    ]:
        assignment("reported " + key, ["runs", "tree8", key], increase, clean, task)
    for key in [
        "energy_j_per_tok",
        "energy_tok_per_j",
        "energy_wh_run",
        "nvml_avg_power_w",
        "sample_count",
        "measured_hz",
        "max_sample_gap_s",
        "target_hz",
        "unknown_bits",
        "gpu_temp_c",
    ]:
        assignment(
            "energy " + key, ["runs", "base", "energy", key], increase, clean, task
        )
    for label, path, edit in [
        (
            "repeat time",
            ["trace", 1, 0],
            lambda _: clean["runs"]["base"]["trace"][0][0],
        ),
        ("alter boundary", ["start"], lambda t: t - 0.2),
        ("wrong time unit", ["end"], lambda t: t * 1000),
        ("no bracket", ["nvml"], lambda s: s[:-10]),
        ("energy scope", ["energy", "source"], lambda _: "whole system"),
        ("over VRAM", ["peak_reserved"], lambda _: 9000 * v.MIB),
        ("no capture", ["capture_warmup"], lambda _: []),
        ("bad capture", ["capture_warmup", 0, 2], lambda _: 0),
        ("wall gap", ["nvml"], lambda s: s[:20] + s[80:]),
        ("low Hz", ["nvml"], lambda s: s[:10] + s[10:-10:2] + s[-10:]),
        ("unordered", ["nvml", 20, "t"], lambda _: 0),
        ("negative watts", ["nvml", 20, "power"], lambda _: -1),
        ("invalid mask", ["nvml", 20, "active"], lambda _: 1 << 62),
        ("NaN", ["nvml", 20, "power"], lambda _: float("nan")),
        ("excess usage", ["nvml", 20, "memory_mib"], lambda _: 9999),
    ]:
        assignment(label, ["runs", "base"] + path, edit, clean, task)
    kern = v.read(directory / "kernel_parity.json")
    v.kernels(kern)
    for key, change in [
        ("byte_diff", increase),
        ("widths", lambda a: a[:-1]),
        ("shapes", lambda a: a[:-1]),
    ]:
        assignment("kernel " + key, [key], change, kern, v.kernels)
    return killed


def formulas():
    """Compile single-edit mutants. Only a wrong numeric answer counts."""
    import inspect
    import math
    from hashlib import sha256

    ramp = [
        dict(
            t=i * 0.005,
            power=10 + 5 * i,
            temp=50,
            active=0,
            supported=1,
            memory_mib=3000,
            utilization=95,
        )
        for i in range(7)
    ]

    def energy(fn):
        # From 2 to 27 ms on a linear ramp from 12 to 37 W.
        value = fn(ramp, 0.002, 0.027)
        return value["joules"], value["hz"]

    blank = dict.fromkeys(
        (
            "capture_s",
            "block_seconds",
            "blocks",
            "forked",
            "samples",
            "live_lanes",
            "graph_lanes",
            "peak_board_mib",
            "peak_reserved_mib",
            "peak_allocated_mib",
            "gap",
            "temp",
            "release_hits",
            "hz",
        ),
        0,
    )

    def aggregate(fn):
        m = fn(
            [
                dict(**blank, tokens=1, steps=1, hits=0, seconds=0.5, joules=2),
                dict(**blank, tokens=6, steps=2, hits=4, seconds=1.5, joules=8),
            ]
        )
        return tuple(
            m[key]
            for key in (
                "tok_s",
                "j_tok",
                "tok_j",
                "watts",
                "wh",
                "mean_hits",
                "mean_out",
            )
        )

    changes = [
        (
            v.integrate,
            energy,
            (0.6125, 200),
            [
                ("max(x, start)", "x"),
                ("min(y, stop)", "y"),
                ("(pl + pr)", "(pl + pl)"),
                ("(pl + pr)", "(pr + pr)"),
                ("(pl + pr) / 2", "(pl + pr)"),
                ("math.fsum(terms)", "math.fsum(terms)*1000"),
                ("len(inside) - 1", "len(inside)"),
            ],
        ),
        (
            v.pool,
            aggregate,
            (3.5, 10 / 7, 0.7, 5, 1 / 360, 4 / 3, 7 / 3),
            [
                ("tok_s=n / t", 'tok_s=total["steps"] / t'),
                (
                    "tok_s=n / t",
                    'tok_s=sum(r["tokens"]/r["seconds"] for r in rows)/len(rows)',
                ),
                ("watts=j / t", "watts=t / j"),
                ("j_tok=j / n", "j_tok=n / j"),
                ("tok_j=n / j", "tok_j=j / n"),
                ("wh=j / 3600", "wh=j / 360"),
                (
                    'mean_hits=total["hits"] / total["steps"]',
                    'mean_hits=total["hits"] / n',
                ),
                ('mean_out=n / total["steps"]', 'mean_out=n / total["hits"]'),
            ],
        ),
    ]
    rejected = {}
    for fn, measure, oracle, edits in changes:

        def matches(values, reference=oracle):
            return len(values) == len(reference) and all(
                math.isclose(x, y, rel_tol=1e-11) for x, y in zip(values, reference)
            )

        v.check(matches(measure(fn)), "analytic control failed")
        source = inspect.getsource(fn)
        for old, new in edits:
            v.check(source.count(old) == 1, "source drift")
            mutant = source.replace(old, new)
            env = dict(vars(v))
            exec(compile(mutant, "<formula mutation>", "exec"), env)
            actual = measure(env[fn.__name__])
            v.check(not matches(actual), "surviving formula mutation " + new)
            rejected["formula " + fn.__name__ + " " + new] = dict(
                sha256=sha256(mutant.encode()).hexdigest(),
                actual=actual,
                expected=oracle,
            )
    return rejected


def main():
    root = v.ROOT
    runs = v.read(root / "RUNS_GPU.json")
    directory = root / runs["initial"]["directory"]
    killed = faults(directory)
    killed.update(formulas())

    def run(label, action, *args):
        try:
            action(*args)
        except v.Invalid as e:
            killed[label] = str(e)
        else:
            raise RuntimeError(f"survived {label}")

    summary = v.read(directory / "summary.json")
    teardown = v.read(directory / "teardown.json")
    v.teardown(summary, teardown)
    for key, value in [
        ("allocated_after", 1),
        ("reserved_after", 50 * v.MIB),
        ("plan_sha256", "0" * 64),
    ]:
        run("worker " + key, v.teardown, {**summary, key: value}, teardown)
    for key, value in [
        ("after_mib", 50),
        ("baseline_mib", 300),
        ("delta_mib", 99),
        ("compute_pids", "42"),
        ("pass_teardown", False),
    ]:
        run("driver " + key, v.teardown, summary, {**teardown, key: value})
    gdp = v.read(root / runs["optimized"]["directory"] / "gdp.json")
    v.gdp(gdp)
    for j in range(3):
        broken = deepcopy(gdp)
        broken["probes"][1]["diffs"][j] = 1
        run("GDP " + str(j), v.gdp, broken)
    phases = v.read(root / runs["profile"]["directory"] / "profile-8.json")
    v.phase(phases, "profile", 8, directory)
    for label, change in [
        ("missing trial", lambda p: p["control"]["times"].pop()),
        (
            "bad phase",
            lambda p: p["instrumented"]["devices"][0][0][0].__setitem__(0, "unknown"),
        ),
        ("bad clock", lambda p: p["control"]["times"][0]["wall"].reverse()),
    ]:
        broken = deepcopy(phases)
        change(broken)
        run(label, v.phase, broken, "profile", 8, directory)
    text = (root / "SHA256SUMS_GPU.txt").read_text()
    expected = v.inventory()
    v.verify_manifest(text, expected)
    run(
        "checksum",
        v.verify_manifest,
        ("0" if text[0] != "0" else "1") + text[1:],
        expected,
    )
    run("omitted", v.verify_manifest, "\n".join(text.splitlines()[1:]), expected)
    run("duplicate", v.verify_manifest, text + text.splitlines()[0] + "\n", expected)
    print(
        json.dumps(
            dict(killed=len(killed), survivors=0, rate=1.0, rejections=killed),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
