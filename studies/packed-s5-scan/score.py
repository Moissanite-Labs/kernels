# SPDX-License-Identifier: Apache-2.0
"""Recompute the latency table and reject incomplete or duplicated trials."""
import json
from pathlib import Path
import runpy
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
spec = runpy.run_path(str(HERE / "verify.py"))
require = spec["require"]
seeds = spec["SEEDS"]
lengths = spec["LENGTHS"]
timed = spec["TIMED"]
kinds = ("packed", "deep", "walk")
path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipts/samples.jsonl"
records = [json.loads(line) for line in path.read_text().splitlines()]
summary = records.pop()
counts = {k: sum(n for n in lengths if k == "packed" or n % 2 == 0)
          * len(seeds) * spec["ROWS"] for k in kinds}
require(summary == dict(prefixes=counts, wrong_images=0, ordered=166, crossing=166, WEIGHTS=0),
        "wrong coverage or failed comparison")
trials = {}
for row in records:
    key = row["kind"], row["length"], row["seed"]
    require(key not in trials, "duplicate trial")
    samples = row["ns"]
    require(len(samples) == 5 and all(len(s) == 25 for s in samples), "sample count")
    require(all(type(t) is int and t > 0 for s in samples for t in s), "invalid time")
    trials[key] = list(map(median, samples))

require(set(trials) == {(k, n, s) for k in kinds for n in timed for s in seeds}, "trial grid")
print("input L parallel_ns serial_gpu_ns control_ns direct_cpu_ns lookup_cpu_ns speedup")
for kind in kinds:
    for n in timed:
        times = [median(group) for group in zip(*(trials[kind, n, seed] for seed in seeds))]
        # For packed words the control is another parallel scan. For brackets
        # it uses a serial stack to pair events before the parallel scan.
        serial = [1, 3, 4] if kind == "packed" else [1, 2, 3, 4]
        fastest = min(times[i] for i in serial)
        print(kind, n, *times, f"{fastest / times[0]:.6f}")
