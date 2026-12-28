"""In a new process, score the staged checkpoint and repeat the paired decode."""

import hashlib
import statistics
import sys

import torch
import torch.nn.functional as F

from data import check
from experiment import SPLITS, read, release
from fingerprint import sha
from lens import extract
from meter import aggregate
from rules import fidelity, release_thresholds
from scoring import gaps, metrics
from stage import DEST, WEIGHT, logits, raw
from timing import measure
from runtime_files import runtime_files
from traces import greedy


def load_runtime(src, out, record):
    check(not DEST.is_symlink() and str(DEST) == record["path"], "destination")
    check(not any(p.is_symlink() for p in DEST.rglob("*")), "symlink in stage")
    check(sha(DEST / WEIGHT) == record["sha256"], "staged shard")
    base = read(out / "pre.json")
    expected = runtime_files(src.root, base, record["sha256"])
    for name, payload in expected.items():
        check((DEST / name).read_bytes() == payload, "runtime " + name)
    for p in DEST.rglob("*"):
        if p.parent == DEST and p.name in {
            WEIGHT,
            "verification_receipt.json",
            "README.md",
            "SHA256SUMS",
            "NVML_TELEMETRY.json",
        }:
            continue
        if p.is_file() and p.relative_to(DEST).as_posix() not in expected:
            check(sha(p) == base["packed/" + p.relative_to(DEST).as_posix()], str(p))
    sys.path.insert(0, str(DEST))
    from v4_turbo.decode import load_runtime as load

    return load(DEST)


def evaluate(runtime, src, data, fit, report):
    best = fit["best"]
    sets = {k: data[k] for k in SPLITS}
    loaded = runtime.load_packed(DEST, device="cuda")
    actual = logits(loaded, sets, packed=True)
    hashes = {k: hashlib.sha256(raw(actual[k])).hexdigest() for k in SPLITS}
    check(hashes == fit["memory_roundtrip"]["logit_sha256"], "cold logit bytes")
    report["logit_sha256"] = hashes
    generated = greedy(loaded, data)
    del loaded
    release()

    # Both checkpoints must use the same prefill tiling as the measured run.
    base = runtime.load_packed(src.root, device="cuda")
    original = logits(base, sets, packed=True)
    base_generated = greedy(base, data)
    del base
    release()

    teacher, _ = src.load("bf16")
    _, refs = extract(teacher, sets, True)
    reference = greedy(teacher, data)
    del teacher
    release()

    quality = {}
    for k in SPLITS:
        q = {"teacher": metrics(refs[k], refs[k], sets[k])}
        for arm, predictions in (("A", original), (best, actual)):
            m = metrics(predictions[k], refs[k], sets[k])
            gaps(m, q["teacher"])
            q[arm] = m
            m["wins"] = sum(
                a[1] < b[1]
                for a, b in zip(m["windows"], q["A"]["windows"], strict=True)
            )
        # Null is the original permutation control, never a substitute for disk logits.
        q["Null"] = fit["quality"][k]["Null"]
        for arm in ("teacher", "A", best):
            check(q[arm] == fit["quality"][k][arm], f"cold metrics {k} {arm}")
        quality[k] = q
        print("cold", k, {key: m[key] for key in ("kl", "ppl", "top1_pct", "wins")})
    report["quality"] = quality
    report["criteria"] = fidelity(quality, best)
    check(release_thresholds(quality, best), "cold thresholds")
    report["greedy"] = {}
    for arm, seq in (("A", base_generated), (best, generated)):
        rows = {}
        for k, tokens in seq.items():
            match = torch.tensor(tokens) == torch.tensor(reference[k])
            rows[k] = dict(
                tokens=tokens,
                matched=int(match.sum()),
                total=match.numel(),
                exact=int(match.all(1).sum()),
            )
        check(rows == fit["greedy"][arm], "cold greedy " + arm)
        report["greedy"][arm] = rows


def paired(runtime, src, data, fit, report, sampler):
    from v4_turbo import native

    best = fit["best"]
    trials = []
    for previous in fit["timed"]:
        arm, rep = previous["arm"], previous["rep"]
        root = src.root if arm == "raw" else DEST
        prompt = F.pad(data["eval_in"][rep : rep + 1, :32], (1, 0), value=1).cuda()
        model = runtime.load_packed(root, device="cuda")
        native.prepare(model, runtime)
        row = measure(
            model,
            runtime,
            lambda m: native.install(m, runtime),
            sampler,
            prompt,
            arm,
            rep,
        )
        check(row["tokens_sha256"] == previous["tokens_sha256"], "decode tokens")
        trials.append(row)
        del model, prompt
        release()
    groups = {k: [t for t in trials if t["arm"] == k] for k in ("raw", best)}
    changes = [
        100 * (b["event_tps"] / a["event_tps"] - 1)
        for a, b in zip(groups["raw"], groups[best], strict=True)
    ]
    report.update(
        timed=trials,
        deltas_pct=changes,
        paired_median_pct=statistics.median(changes),
        by_arm={k: aggregate(rows) for k, rows in groups.items()},
    )
    print("disk paired median %", report["paired_median_pct"])


def run(src, data, report, out, sampler):
    record = read(out / "release.json")["disk_reload"]
    fit = read(out / "fit.json")
    report["sha256"] = record["sha256"]
    runtime = load_runtime(src, out, record)
    evaluate(runtime, src, data, fit, report)
    release()
    paired(runtime, src, data, fit, report, sampler)
