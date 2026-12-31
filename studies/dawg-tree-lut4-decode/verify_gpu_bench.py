"""Independent CPU audit of DAWG-Tree-LUT4 GPU evidence. No inference code imports."""

import ast
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parent
RELEASE = Path.home() / "hf-releases/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv"
LOCK = "f83ee636ab05780ce72e6f22197bcf3bfc8cf6210f09fcd0a11b1bf8b2169722"
ARMS = ["base", "pld4", "pld8", "tree8", "tree12", "tree16"]
GROUPS = ["code", "rag", "structured", "cold", "all"]
EOS = {2, 11}
MIB = 2**20
ENV = dict(
    CUDA_VISIBLE_DEVICES="0",
    HF_HUB_OFFLINE="1",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)


class Invalid(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def close(x, y, field):
    check(
        type(x) in (float, int)
        and math.isfinite(x)
        and math.isclose(x, y, rel_tol=2e-9, abs_tol=1e-10),
        field,
    )


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), "duplicate key")
    return d


def read(path):
    return json.loads(
        path.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda t: check(False, t),
    )


def inputs():
    from tokenizers import Tokenizer

    lock = ROOT / "PREREGISTRATION_GPU.json"
    check(digest(lock) == LOCK, "plan pin")
    plan = read(lock)
    for folder, key in [(ROOT, "files"), (RELEASE, "release")]:
        for name, value in plan[key].items():
            check(digest(folder / name) == value, name)
    check(
        digest(Path.home() / "Projects/expedition/scripts/host_resource_guard.py")
        == plan["guard_sha256"],
        "guard pin",
    )
    codec = Tokenizer.from_file(str(RELEASE / "tokenizer.json"))
    data = read(ROOT / "bench/real_workloads.json")
    check([r["name"] for r in data] == plan["tasks"], "corpus")
    check(
        Counter(r["regime"] for r in data) == dict.fromkeys(GROUPS[:-1], 6), "families"
    )
    prompts = {}
    for row in data:
        template = (
            "<|im_start|>user\n"
            + row["prompt"]
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        ids = [1] + codec.encode(template, add_special_tokens=False).ids
        prompts[row["name"]] = (row["regime"], ids)
    check(sum(len(v[1]) for v in prompts.values()) == 6374, "prompt token total")
    return plan, prompts


def expand_tree(history, k, candidates):
    # Brute-force voting by longest suffix, independent of the online automaton.
    # 'end' is the position of the proposed next token.
    nodes, parents, queue = [history[-1]], [-1], []
    paths = [()]
    mass = [1.0]
    while len(nodes) < k:
        prefix = history + list(paths[-1])
        if len(paths[-1]) < 8:
            best, votes, latest = 0, Counter(), {}
            for end in candidates[tuple(prefix[-3:])]:
                length = 3
                while (
                    length < min(end, len(prefix))
                    and prefix[-1 - length] == history[end - 1 - length]
                ):
                    length += 1
                if length > best:
                    best, votes, latest = length, Counter(), {}
                if length == best:
                    word = history[end]
                    votes[word] += 1
                    latest[word] = end
            for word in sorted(votes, key=lambda v: (-votes[v], -latest[v], v))[:3]:
                p = mass[-1] * 0.90 * (votes[word] / sum(votes.values()))
                queue.append((-p, -latest[word], word, len(nodes) - 1))
        if not queue:
            break
        entry = min(queue)
        queue.remove(entry)
        cost, _, token, parent = entry
        parents.append(parent)
        nodes.append(token)
        paths.append(paths[parent] + (token,))
        mass.append(-cost)
    return nodes, parents


def linear(prompt, history, k, candidates):
    for size in range(min(12, len(history)), 3, -1):
        for end in reversed(candidates[tuple(history[-4:])]):
            if end >= size and prompt[end - size : end] == history[-size:]:
                return prompt[end : end + k - 1]
    return None


def tokens(values):
    return (
        isinstance(values, list)
        and len(values) > 0
        and all(type(v) is int and 0 <= v < 131072 for v in values)
    )


def steps(row, arm, prompt):
    outputs, intervals = [], []
    start, stop = row["start"], row["end"]
    previous = start
    blocks = forked = rejected = release_hits = 0
    k = (
        int(arm[4:])
        if arm.startswith("tree")
        else int(arm[3:])
        if arm.startswith("pld")
        else 1
    )
    index = defaultdict(list)
    if arm.startswith("pld"):
        for end in range(4, len(prompt) - k + 2):
            index[tuple(prompt[end - 4 : end])].append(end)
    cursor = 3
    block_intervals = []
    used_lanes = 0
    for t, emit, draft, scores in row["trace"]:
        check(previous < t <= stop and math.isfinite(t), "step clock")
        intervals.append(t - previous)
        previous = t
        check(tokens(emit) and tokens(scores), "invalid token")
        visible = prompt + outputs
        eligible = len(outputs) + k <= 512
        tree = arm.startswith("tree")
        if tree and eligible:
            while cursor < len(visible):
                index[tuple(visible[cursor - 3 : cursor])].append(cursor)
                cursor += 1
            nodes, parents = expand_tree(visible, k, index)
            speculative = len(nodes) > 1
        elif arm.startswith("pld") and eligible:
            prop = linear(prompt, visible, k, index)
            speculative = prop is not None
        else:
            speculative = False
        check(bool(draft is not None) == speculative, "bypass decision")
        check(len(scores) == (k if speculative else 1), "verification width")
        if speculative:
            used_lanes += len(nodes) if tree else k
            block_intervals.append(intervals[-1])
        if not speculative:
            expected = scores
        elif tree:
            blocks += 1
            check(draft[:2] == [nodes, parents], "tree proposal")
            forked += len(set(parents)) != len(nodes)
            walk, expected = [], []
            i = 0
            while i is not None:
                walk.append(i)
                expected.append(scores[i])
                if scores[i] in EOS:
                    break
                i = next(
                    (
                        j
                        for j in range(1, len(nodes))
                        if parents[j] == i and nodes[j] == expected[-1]
                    ),
                    None,
                )
            check(walk == draft[2], "accepted branch")
            release_hits += len(walk) - 1
        else:
            blocks += 1
            check(draft == prop, "linear proposal")
            n = next((i + 1 for i, v in enumerate(prop) if scores[i] != v), k)
            rejected += n < k
            take = next((i + 1 for i in range(n) if scores[i] in EOS), n)
            expected = scores[:take]
            release_hits += min(take, n - 1)
        check(emit == expected, "target walk")
        outputs.extend(emit)
    check(tokens(row["ids"]) and outputs == row["ids"], "trace vs output")
    check(
        len(outputs) <= 512
        and (len(outputs) == 512 or outputs[-1] in EOS)
        and not EOS.intersection(outputs[:-1]),
        "EOS/budget",
    )
    check(
        row["tokens"] == len(outputs) and row["steps"] == len(intervals),
        "reported counts",
    )
    check(
        row["blocks"] == blocks and row["accepted"] == release_hits,
        "reported acceptance",
    )
    if arm.startswith("tree"):
        check(
            row["branched"] == forked and row["snapshot_bytes"] == k * 47824896,
            "tree accounting",
        )
        close(row["bypass_rate"], 1 - blocks / len(intervals), "bypass rate")
    else:
        check(row["rejected_blocks"] == rejected, "rejected blocks")
    # Start through first commit includes index build. Add final synchronization.
    seconds = math.fsum(intervals + [stop - previous])
    close(row["tok_s"], len(outputs) / seconds, "throughput")
    return dict(
        tokens=len(outputs),
        steps=len(intervals),
        seconds=seconds,
        blocks=blocks,
        forked=forked,
        hits=len(outputs) - len(intervals),
        release_hits=release_hits,
        live_lanes=used_lanes,
        graph_lanes=k * blocks,
        block_seconds=math.fsum(block_intervals),
    )


def integrate(samples, start, stop):
    check(
        len(samples) >= 3 and samples[0]["t"] <= start < stop <= samples[-1]["t"],
        "bracket",
    )
    inside = []
    mask = 0
    for s in samples:
        check(
            all(type(v) in (int, float) and math.isfinite(v) for v in s.values()),
            "sample number",
        )
        check(
            s["power"] > 0
            and 0 < s["memory_mib"] <= 8192
            and 0 <= s["utilization"] <= 100,
            "sample range",
        )
        if start <= s["t"] <= stop:
            check(not (s["active"] & ~s["supported"]), "unknown throttle")
            mask |= s["active"]
            inside.append(s)
    terms, gaps = [], []
    for a, b in pairwise(samples):
        x, y = a["t"], b["t"]
        check(x < y, "monotonic NVML")
        l, r = max(x, start), min(y, stop)
        if r <= l:
            continue
        gaps.append(y - x)
        # Clip the two endpoints first, then add the trapezoid.
        pl = (a["power"] * (y - l) + b["power"] * (l - x)) / (y - x)
        pr = (a["power"] * (y - r) + b["power"] * (r - x)) / (y - x)
        terms.append((r - l) * (pl + pr) / 2)
    check(len(inside) >= 2 and max(gaps) <= 0.2, "NVML gap or coverage")
    hz = (len(inside) - 1) / (inside[-1]["t"] - inside[0]["t"])
    check(hz >= 160, "NVML frequency")
    return dict(
        joules=math.fsum(terms),
        peak_board_mib=max(s["memory_mib"] for s in inside),
        samples=len(inside),
        hz=hz,
        gap=max(gaps),
        mask=mask,
        temp=max(s["temp"] for s in inside),
    )


def measure(row, arm, prompt):
    metrics = steps(row, arm, prompt)
    metrics.update(integrate(row["nvml"], row["start"], row["end"]))
    n, sec, joules = metrics["tokens"], metrics["seconds"], metrics["joules"]
    e = row["energy"]
    check(
        e["source"] == "NVML board only"
        and e["target_hz"] == 200
        and e["unknown_bits"] == 0,
        "power scope",
    )
    for field, value in dict(
        measured_hz=metrics["hz"],
        sample_count=metrics["samples"],
        max_sample_gap_s=metrics["gap"],
        nvml_avg_power_w=joules / sec,
        energy_j_per_tok=joules / n,
        energy_tok_per_j=n / joules,
        energy_wh_run=joules / 3600,
        gpu_temp_c=metrics["temp"],
        throttle_mask=metrics["mask"],
    ).items():
        close(e[field], value, field)
    check(
        0 < row["peak_allocated"] <= row["peak_reserved"] <= 8192 * MIB,
        "allocator peak",
    )
    check(re.fullmatch("[0-9a-f]{64}", row["cache_sha256"]), "cache hash")
    metrics.update(
        peak_reserved_mib=row["peak_reserved"] / MIB,
        peak_allocated_mib=row["peak_allocated"] / MIB,
    )
    return metrics


def pool(rows):
    total = {
        k: math.fsum(r[k] for r in rows)
        for k in ("seconds", "joules", "capture_s", "block_seconds")
    }
    for k in (
        "steps",
        "hits",
        "tokens",
        "release_hits",
        "blocks",
        "forked",
        "samples",
        "live_lanes",
        "graph_lanes",
    ):
        total[k] = sum(r[k] for r in rows)
    for k in (
        "peak_board_mib",
        "peak_reserved_mib",
        "peak_allocated_mib",
        "gap",
        "temp",
    ):
        total[k] = max(r[k] for r in rows)
    n, t, j = total["tokens"], total["seconds"], total["joules"]
    total.update(
        tok_s=n / t,
        watts=j / t,
        j_tok=j / n,
        tok_j=n / j,
        wh=j / 3600,
        mismatches=0,
        mean_hits=total["hits"] / total["steps"],
        live_fraction=total["live_lanes"] / total["graph_lanes"]
        if total["graph_lanes"]
        else None,
        block_interval_ms=1000 * total["block_seconds"] / total["blocks"]
        if total["blocks"]
        else None,
        mean_out=n / total["steps"],
        min_hz=min(r["hz"] for r in rows),
    )
    return total


def compare(runs, arms):
    check(set(runs) == set(arms), "arms")
    base = runs["base"]
    for name, r in runs.items():
        a, b = r["ids"], base["ids"]
        diff = abs(len(a) - len(b)) + sum(x != y for x, y in zip(a, b))
        check(diff == 0, "greedy token or length difference " + name)
        check(r["cache_sha256"] == base["cache_sha256"], "cache parity")
        check(
            r["mismatches"] == diff
            and r["compared"] == len(b)
            and r["cache_parity"] is True,
            "parity claims",
        )
        ratio = (base["end"] - base["start"]) / (r["end"] - r["start"])
        close(r["speedup"], ratio, "task speedup")
        close(r["latency_ratio"], 1 / ratio, "task latency")


def task(record, plan, prompts, i, previous=0):
    name = plan["tasks"][i]
    family, prompt = prompts[name]
    check(
        record["name"] == name
        and record["regime"] == family
        and record["prompt_tokens"] == len(prompt),
        "task identity",
    )
    arms = plan["arms"]
    expected = arms[i % 5 :] + arms[: i % 5] + ["pld4"]
    runs = record["runs"]
    check(record["order"] == list(runs) == expected, "task order")
    compare(runs, ARMS)
    metrics = {}
    for index, (arm, r) in enumerate(runs.items()):
        metrics[arm] = m = measure(r, arm, prompt)
        cap = r["capture_warmup"]
        fns = (["scalar"] if index == 0 else []) + (
            []
            if arm == "base"
            else ["verify", "<lambda>" if arm.startswith("tree") else "commit"]
        )
        check([c[0] for c in cap] == fns, "graph count")
        m["capture_s"] = 0.0
        for _, start, stop in cap:
            check(previous < start < stop, "capture time")
            previous = stop
            m["capture_s"] += stop - start
        check(previous < r["start"], "overlapping trials")
        previous = r["end"]
        m.update(
            pool([m]),
            vs_base=(runs["base"]["end"] - runs["base"]["start"]) / m["seconds"],
            vs_pld8=(runs["pld8"]["end"] - runs["pld8"]["start"]) / m["seconds"],
        )
    return metrics, previous


def summarize(per_task, prompts):
    groups = {}
    for group in GROUPS:
        by_arm = {}
        for arm in ARMS:
            rows = [
                v[arm]
                for name, v in per_task.items()
                if group == "all" or prompts[name][0] == group
            ]
            check(len(rows) == (24 if group == "all" else 6), "suite size")
            by_arm[arm] = pool(rows)
        for arm, r in by_arm.items():
            r.update(
                vs_base=r["tok_s"] / by_arm["base"]["tok_s"],
                vs_pld8=r["tok_s"] / by_arm["pld8"]["tok_s"],
                latency_ratio=r["seconds"] / by_arm["base"]["seconds"],
            )
            r["cold_pass"] = None
            if group == "cold":
                r["cold_pass"] = r["latency_ratio"] < 1.01
        groups[group] = by_arm
    return groups


def guard(log, directory, rc):
    lines = log.read_text().splitlines()
    invocation = json.loads(next(x for x in lines if x.startswith('{"entry":')))
    check(invocation["env"] == ENV and invocation["entry"][-1] == "--gpu", "launch env")
    args = invocation["guard"]
    check(
        args[3].endswith("/host_resource_guard.py")
        and args[4:11]
        == [
            "--exec",
            "--min-mem-gib",
            "10",
            "--require-gpu-idle",
            "--timeout-seconds",
            "3000",
            "--json",
        ],
        "guard flags",
    )
    check("Run directory " + str(directory) in lines, "run directory")
    payload = json.loads(lines[-1])
    g = payload["guard"]
    check(
        payload["returncode"] == rc
        and g["passed"]
        and g["lock_acquired"]
        and g["pool"] == "heavy"
        and g["require_gpu_idle"]
        and g["min_mem_gib"] == 10
        and g["mem_available_kib"] >= 10 * 2**20
        and g["gpu_apps_count"] == 0
        and g["gpu_used_mib"] < 300,
        "host admission",
    )
    return g


def teardown(summary, after):
    check(
        summary["allocated_after"] == 0 and 0 <= summary["reserved_after"] < 50 * MIB,
        "torch teardown",
    )
    check(
        after["pass_teardown"] is True
        and after["compute_pids"] == ""
        and 0 <= after["baseline_mib"] < 300
        and 0 <= after["after_mib"] < 50
        and after["after_mib"] - after["baseline_mib"] == after["delta_mib"] < 50,
        "board teardown",
    )
    check("3080" in summary["gpu"] and summary["plan_sha256"] == LOCK, "GPU or plan")
    return dict(
        **after, **{k: summary[k] for k in ("gpu", "allocated_after", "reserved_after")}
    )


def kernels(raw):
    expected = [
        [pin, 3072, width]
        for pin in (False, True)
        for width in (96, 288, 512, 1024, 1536, 3072, 12288)
    ]
    expected += [
        [False, 3072, 9216],
        [True, 3072, 131072],
        [False, 12288, 3072],
        [True, 12288, 3072],
    ]
    check(
        sorted(expected) == raw["shapes"]
        and raw["widths"] == [1, 2, 4, 8, 12, 16]
        and raw["byte_diff"] == 0,
        "packed kernel parity",
    )


def audit_run(stage, item, plan, prompts, initial=None):
    where = ROOT / item["directory"]
    check(digest(where / "plan.json") == LOCK, "plan copy")
    kernels(read(where / "kernel_parity.json"))
    info = read(where / "extension.json")
    check(
        info["mode"] == stage
        and info["env"] == ENV
        and info["source"] == digest(ROOT / item["source"]),
        "runner pin",
    )
    previous = 0
    measured = {}
    for i, name in enumerate(plan["tasks"]):
        row = read(where / (name + ".json"))
        measured[name], previous = task(row, plan, prompts, i, previous)
        if initial:
            anchor = read(initial / (name + ".json"))["runs"]
            for arm, r in row["runs"].items():
                old = anchor[arm]
                check(
                    old["ids"] == r["ids"] and old["cache_sha256"] == r["cache_sha256"],
                    "cross-run parity",
                )
                check(
                    [x[1:] for x in old["trace"]] == [x[1:] for x in r["trace"]],
                    "cross-run tree/logits",
                )
    stats = summarize(measured, prompts)
    summary = read(where / "summary.json")
    for family, arms in stats.items():
        for arm, m in arms.items():
            raw = summary[family][arm]
            for k in ("tokens", "seconds", "tok_s", "tok_j", "mismatches"):
                close(raw[k], m[k], "summary." + k)
            close(raw["speedup"], m["vs_base"], "summary speed")
            if family == "cold" and arm.startswith("tree"):
                check(raw["cold_pass"] is m["cold_pass"], "cold gate claim")
    good = all(stats["cold"][a]["cold_pass"] for a in ARMS[3:])
    log = ROOT / item["log"]
    g = guard(log, where, 0 if good else 1)
    if not good:
        check(
            "RuntimeError: cold regression gate failed" in log.read_text(),
            "unexplained nonzero RC",
        )
    receipt = teardown(summary, read(where / "teardown.json"))
    receipt.update(
        guard_used_mib=g["gpu_used_mib"],
        available_gib=g["mem_available_kib"] / 2**20,
        directory=item["directory"],
        cold_pass=good,
    )
    return dict(tasks=measured, groups=stats), receipt


def gdp(result):
    check(result["source"] == digest(ROOT / "src/fast_tree.py"), "GDP source")
    check(
        [(r["k"], r["live"]) for r in result["probes"]]
        == [(k, l) for k in (8, 12, 16) for l in (k, k - 3)],
        "GDP test set",
    )
    for r in result["probes"]:
        check(
            r["bytes"] == [r["k"] * size for size in (6144, 67584, 786432)]
            and r["diffs"] == [0, 0, 0],
            "GDP equivalence",
        )


def microbench(trials, shapes):
    from statistics import median

    check(sorted(r["shape"] for r in trials) == shapes, "microbench shapes")
    rows = []
    totals = dict(v4_bytes=0, torch_bytes=0)
    for r in trials:
        pin, i, n = r["shape"]
        values = r["trials"]
        check(list(values) == ["1", "2", "4", "8", "12", "16"], "microbench widths")
        for w, sample in values.items():
            k = int(w)
            check(
                sample["v4_bytes"] == 2 * n * k
                and sample["torch_bytes"] == 8 * k
                and sample["torch_diff"] == sample["v4_diff"] == 0,
                "kernel comparison",
            )
            for name in totals:
                totals[name] += sample[name]
            if k in (1, 8, 12, 16):
                calls = sample["calls"]
                series = sample["ms"]
                check(
                    len(series) == 5
                    and min(series) > 0
                    and calls == (16 if i * n < 40_000_000 else 2),
                    "microbench repetitions",
                )
                if k == 1:
                    check(
                        len(sample["scalar_ms"]) == 5 and min(sample["scalar_ms"]) > 0,
                        "microbench scalar",
                    )
                    scalar = median(sample["scalar_ms"]) / calls
                latency = median(series) / calls
                rows.append(
                    dict(
                        format="W8" if pin else "LUT4",
                        inputs=i,
                        outputs=n,
                        k=k,
                        us=latency * 1000,
                        scalar_us=scalar * 1000,
                        speedup=k * scalar / latency,
                    )
                )
    return dict(rows=rows, **totals)


def phase(raw, stage, k, where):
    from statistics import mean

    check(raw["width"] == k and raw["mode"] == stage, "profile stage")
    record = read(where / (raw["task"] + ".json"))
    trace = record["runs"]["tree" + str(k)]["trace"]
    idx = raw["step"]
    step = trace[idx]
    check(
        record["regime"] == "structured"
        and raw["prefix"] == sum(len(x[1]) for x in trace[:idx])
        and raw["position"] == record["prompt_tokens"] + raw["prefix"] - 1
        and raw["emitted"] == step[1]
        and len(step[2][0]) == raw["nodes"]
        and len(set(step[2][1])) < raw["nodes"],
        "branched profile prefix",
    )
    output = {field: raw[field] for field in ("task", "prefix", "step", "nodes")}
    keys = [
        "lut4",
        "w8",
        "gdp",
        "kv",
        "sdpa",
        "mask",
        "attention_other",
        "other",
        "restore",
    ]
    sums = defaultdict(list)
    for group, count in [("control", 7), ("instrumented", 3)]:
        trial = raw[group]
        check(
            len(trial["times"]) == count and len(trial["captures"]) == 2,
            "phase sample count",
        )
        cap = []
        for _, a, b, c, d in trial["captures"]:
            check(a < b < c < d, "capture sequence")
            cap.append(1000 * (c - b))
        if group == "control":
            output["capture_ms"] = sum(cap)
        for sample in trial["times"]:
            wall = sample["wall"]
            check(
                len(wall) == 7 and all(x < y for x, y in pairwise(wall)),
                "profile clock",
            )
            gpu = sample["verify_ms"] + sample["commit_ms"]
            total = 1000 * (wall[-1] - wall[0])
            check(0 < gpu <= total + 0.05, "event timing")
            sums[group].append(total)
            if group == "control":
                sums["verify_ms"].append(sample["verify_ms"])
                sums["commit_ms"].append(sample["commit_ms"])
                sums["host_residual_ms"].append(total - gpu)
                for key, x, y in zip(
                    ("draft", "stage", "launch", "readback", "walk_restore", "drain"),
                    wall,
                    wall[1:],
                ):
                    sums[key + "_ms"].append(1000 * (y - x))
    devices = raw["instrumented"]["devices"]
    check(len(devices) == 3, "phase replays")
    for pair, trial in zip(devices, raw["instrumented"]["times"]):
        check(len(pair) == 2, "verify and commit")
        parts = Counter()
        for stream, label in zip(pair, ["verify_ms", "commit_ms"]):
            for name, elapsed in stream:
                check(name in keys and elapsed >= 0, "phase label/time")
                parts[name] += elapsed
            check(
                0 < sum(y for _, y in stream) <= trial[label] + 0.1, "phase time bound"
            )
        check(set(parts) == set(keys) and min(parts.values()) > 0, "missing phases")
        for key in keys:
            sums[key + "_event_ms"].append(parts[key])
    output.update({k: mean(v) for k, v in sums.items()})
    return output


def audit_profile(stage, item, base):
    where = ROOT / item["directory"]
    check(digest(where / "plan.json") == LOCK, "profile plan")
    summary = read(where / "summary.json")
    check(summary["source"] == digest(ROOT / "src/profile_gpu.py"), "profile script")
    g = guard(ROOT / item["log"], where, 0)
    receipt = teardown(summary, read(where / "teardown.json"))
    receipt.update(
        guard_used_mib=g["gpu_used_mib"],
        available_gib=g["mem_available_kib"] / 2**20,
        directory=item["directory"],
    )
    rows = {
        str(k): phase(read(where / f"{stage}-{k}.json"), stage, k, base)
        for k in (8, 12, 16)
    }
    if stage == "profile_opt":
        gdp(read(where / "gdp.json"))
    return rows, receipt


def audit():
    index = read(ROOT / "RUNS_GPU.json")
    plan, prompts = inputs()
    first = ROOT / index["initial"]["directory"]
    runs, cleanup = {}, {}
    for name in ("initial", "optimized"):
        runs[name], cleanup[name] = audit_run(
            name, index[name], plan, prompts, first if name == "optimized" else None
        )
    gdp(read(ROOT / index["optimized"]["directory"] / "gdp.json"))
    for name in ("profile", "profile_opt"):
        runs[name], cleanup[name] = audit_profile(name, index[name], first)
    runs["microbench"] = microbench(
        read(ROOT / index["profile"]["directory"] / "micro.json"),
        read(first / "kernel_parity.json")["shapes"],
    )
    check(len(set(item["uuid"] for item in cleanup.values())) == 1, "device change")
    check(
        digest(RELEASE / "model.safetensors") == plan["checkpoint_sha256"],
        "checkpoint digest",
    )
    cleanup["checkpoint_sha256"] = plan["checkpoint_sha256"]
    return runs, cleanup


def inventory():
    names = set()
    for pattern in (
        "*.py",
        "*.sh",
        "*.md",
        "*.json",
        "src/*.py",
        "src/*.cu",
        "src/*.sh",
        "bench/*",
        "receipts/*",
        "gpu_runs/**/*",
        "receipts_gpu/*",
        "SHA256SUMS.txt",
    ):
        names.update(
            str(p.relative_to(ROOT)) for p in ROOT.glob(pattern) if p.is_file()
        )
    return names


def verify_manifest(text, expected):
    listed = set()
    for line in text.splitlines():
        check(re.fullmatch("[0-9a-f]{64}  .+", line), "manifest format")
        value, name = line.split("  ", 1)
        check(
            name in expected and name not in listed and not (ROOT / name).is_symlink(),
            "manifest coverage",
        )
        check(digest(ROOT / name) == value, "manifest digest " + name)
        listed.add(name)
    check(listed == expected, "manifest omissions")


def no_asserts():
    files = sorted(n for n in inventory() if n.endswith(".py"))
    for f in files:
        tree = ast.parse((ROOT / f).read_text())
        check(
            not any(isinstance(n, ast.Assert) for n in ast.walk(tree)),
            "bare assertion " + f,
        )
    return len(files)


def exports(runs):
    import csv

    folder = ROOT / "receipts_gpu"
    labels = dict(
        zip(
            ARMS, ["Base", "Linear_PLD4", "Linear_PLD8", "DAWG_8", "DAWG_12", "DAWG_16"]
        )
    )
    families = dict(
        zip(GROUPS, ["code", "RAG", "structured/math", "cold_prose", "overall"])
    )
    corpus = read(ROOT / "bench/real_workloads.json")
    tasks, summary = [], []
    for stage in ("initial", "optimized"):
        for c in corpus:
            for arm in ARMS:
                tasks.append(
                    dict(
                        stage=stage,
                        task=c["name"],
                        family=families[c["regime"]],
                        arm=labels[arm],
                        **runs[stage]["tasks"][c["name"]][arm],
                    )
                )
        for family in GROUPS:
            for arm in ARMS:
                summary.append(
                    dict(
                        stage=stage,
                        family=families[family],
                        arm=labels[arm],
                        **runs[stage]["groups"][family][arm],
                    )
                )
    for file, data in [
        ("tasks.csv", tasks),
        ("headline.csv", summary),
        ("microbench.csv", runs["microbench"]["rows"]),
    ]:
        with (folder / file).open(newline="") as f:
            rows = list(csv.DictReader(f))
        check(
            rows
            == [{k: "" if x is None else str(x) for k, x in r.items()} for r in data],
            "export " + file,
        )
    for stage in ("initial", "optimized"):
        table = (folder / (stage + ".md")).read_text().splitlines()[2:]
        check(len(table) == 30, "headline length")
        for line, row in zip(table, [v for v in summary if v["stage"] == stage]):
            cells = [w.strip() for w in line.strip("|").split("|")]
            check(
                cells[:2] == [row["family"], row["arm"]]
                and cells[6] == f"0/{row['tokens']}",
                "headline parity",
            )
            for i, key, precision in [
                (2, "tok_s", 2),
                (3, "vs_base", 3),
                (4, "vs_pld8", 3),
                (5, "mean_hits", 3),
                (7, "peak_reserved_mib", 0),
                (8, "peak_board_mib", 0),
                (9, "watts", 2),
                (10, "j_tok", 3),
                (11, "tok_j", 3),
                (12, "wh", 4),
            ]:
                check(cells[i] == format(row[key], f".{precision}f"), "headline " + key)
    report = ROOT / "DAWG_TREE_GPU_REPORT.md"
    if report.exists():
        text = report.read_text()
        for name in [
            "initial",
            "optimized",
            "cold",
            "delta",
            "device",
            "host",
            "kernels",
        ]:
            check(
                (folder / (name + ".md")).read_text().strip() in text,
                "missing report table " + name,
            )


def main():
    check(len(sys.argv) == 1, "usage: verify_gpu_bench.py")
    verify_manifest((ROOT / "SHA256SUMS_GPU.txt").read_text(), inventory())
    runs, cleanup = audit()
    exports(runs)
    check(read(ROOT / "GPU_TEARDOWN.json") == cleanup, "teardown receipt")
    check(read(ROOT / "receipts_gpu/metrics.json") == runs, "metric receipt")
    record = dict(
        tasks=24,
        arms=6,
        stages=2,
        sequences=288,
        greedy_diffs=0,
        cache_diffs=0,
        cross_run_token_diffs=0,
        script_count=no_asserts(),
        bare_asserts=0,
        manifest=True,
        metrics_sha256=digest(ROOT / "receipts_gpu/metrics.json"),
    )
    for stage in ("initial", "optimized"):
        group = runs[stage]["groups"]["all"]
        record[stage] = dict(
            tokens_per_arm=group["base"]["tokens"],
            cold_pass=cleanup[stage]["cold_pass"],
            steps=sum(v["steps"] for v in group.values()),
            samples=sum(v["samples"] for v in group.values()),
            min_hz=min(v["min_hz"] for v in group.values()),
            max_gap_ms=1000 * max(v["gap"] for v in group.values()),
        )
    print(json.dumps(record, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
