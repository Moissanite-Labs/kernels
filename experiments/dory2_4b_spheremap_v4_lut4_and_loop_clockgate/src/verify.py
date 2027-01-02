"""Offline independent consistency checks for quality, time series and sealed trees."""

import ast
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def audit_power(folder, record, stem):
    with gzip.open(folder / (stem + ".csv.gz"), "rt") as stream:
        fields = csv.reader(stream)
        check(next(fields) == ["t", "power", "temp", "active", "supported", "memory_mib"], "CSV schema")
        samples = [tuple(map(float, r)) for r in fields]
    check(all(a[0] < b[0] for a, b in zip(samples, samples[1:])), "clock")
    start, end = record["start"], record["end"]
    check(samples[0][0] <= start < end <= samples[-1][0], "sample range")
    rows = [r for r in samples if start <= r[0] <= end]
    check(len(rows) == record["sample_count"], "sample count")
    pieces = []
    for a, b in zip(samples, samples[1:]):
        l, r = max(a[0], start), min(b[0], end)
        if r <= l:
            continue

        def interp(t):
            return a[1] + (b[1] - a[1]) * ((t - a[0]) / (b[0] - a[0]))

        pieces.append((r - l) * (interp(r) + interp(l)) / 2)
    joules = math.fsum(pieces)
    check(math.isclose(joules / 3600, record["energy_wh_run"], rel_tol=1e-9), "Wh")
    check(math.isclose(joules / (end - start), record["nvml_avg_power_w"], rel_tol=1e-9), "W")
    if record.get("tok_s"):
        check(math.isclose(128 / joules, record["energy_tok_per_j"], rel_tol=1e-9), "tokens per joule")
        check(math.isclose(joules / 128, record["energy_j_per_tok"], rel_tol=1e-9), "joules per token")
        check(math.isclose(128 / (end - start), record["tok_s"], rel_tol=1e-9), "throughput")
        check(max(x[5] for x in rows) == record["nvml_peak_mib"], "decode memory")
        check(len(record["tokens"]) == 128, "length")
    else:
        check(max(x[5] for x in samples) == record["nvml_peak_mib"], "stage memory")


def audit_tree(folder):
    paths = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        paths.remove(name)
        with (folder / name).open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == digest, name)
    check(not paths, "coverage")
    for p in folder.rglob("*.py"):
        tree = ast.parse(p.read_text())
        check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), p)
    print("checksums, coverage and syntax verified", folder.name)


def audit(folder):
    for path in folder.glob("*.nvml.json"):
        audit_power(folder, read(path), path.name.split(".")[0])
    if (folder / "interleaved.json").exists():
        repeats = read(folder / "interleaved.json")["runs"]
        for arm in repeats.values():
            check(len(arm["repeats"]) == 3, "repeats")
            for run in arm["repeats"]:
                audit_power(folder, run, "decode-interleaved")
    for path in folder.glob("eval-*.json"):
        stats = read(path)
        rows = [w for batch in stats["batches"] for w in batch["windows"]]
        n, loss, kl, same = [math.fsum(col) for col in zip(*rows)]
        summary = stats["summary"]
        check(n == summary["tokens"], "total targets")
        for k, v in [("ppl", math.exp(loss / n)), ("kl", kl / n), ("top1_pct", 100 * same / n)]:
            check(math.isclose(summary[k], v, rel_tol=1e-10), k)
    print("independent energy and quality reconstruction passed")


if __name__ == "__main__":
    package = Path(__file__).resolve().parents[1]
    audit(package / "results")
    audit_tree(package)
    audit_tree(Path(os.environ["STAGE"]))
