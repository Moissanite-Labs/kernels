"""Store one row per shuffled round and one per kernel in the repeat pass."""
import argparse
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_checks import need

ROUNDS = 31
WARMUPS = 100
FIELDS = ("phase", "kernels", "cycles")


def load_samples(path, count):
    samples = defaultdict(list)
    shuffle_rounds = 0
    expected = set(range(count))
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        need(rows.fieldnames == list(FIELDS), "sample columns")
        for row in rows:
            kernels = list(map(int, row["kernels"].split()))
            cycles = list(map(int, row["cycles"].split()))
            need(all(100 <= t < 2**40 for t in cycles), "cycle interval")
            if row["phase"] == "shuffle":
                need(shuffle_rounds < ROUNDS and len(kernels) == len(cycles) == count
                     and set(kernels) == expected, "shuffled round coverage")
                for kernel, value in zip(kernels, cycles):
                    samples["shuffle", kernel].append(value)
                shuffle_rounds += 1
            else:
                need(row["phase"] == "repeat" and shuffle_rounds == ROUNDS
                     and len(kernels) == 1 and len(cycles) == ROUNDS, "repeat row")
                kernel = kernels[0]
                need(kernel in expected and ("repeat", kernel) not in samples, "repeat kernel")
                samples["repeat", kernel] = cycles
    need(shuffle_rounds == ROUNDS and len(samples) == 2 * count, "incomplete samples")
    return samples


def medians(samples):
    return {key: median(cycles) for key, cycles in samples.items()}


def pack(raw_path, packed_path, count):
    with raw_path.open(encoding="utf-8", newline="") as stream:
        raw = [
            (row["phase"], *map(int, (row["round"], row["position"], row["kernel"], row["cycles"])))
            for row in csv.DictReader(stream)
        ]

    packed = []
    unpacked = []
    offset = 0
    for round_index in range(ROUNDS):
        group = raw[offset:offset + count]
        kernels = [row[3] for row in group]
        cycles = [row[4] for row in group]
        packed.append(("shuffle", " ".join(map(str, kernels)), " ".join(map(str, cycles))))
        unpacked.extend(
            ("shuffle", round_index, pos, kernel, value)
            for pos, (kernel, value) in enumerate(zip(kernels, cycles))
        )
        offset += count
    for _ in range(count):
        group = raw[offset:offset + ROUNDS]
        need(len(group) == ROUNDS, "incomplete repeat samples")
        kernel = group[0][3]
        cycles = [row[4] for row in group]
        packed.append(("repeat", str(kernel), " ".join(map(str, cycles))))
        unpacked.extend(
            ("repeat", rnd, WARMUPS + rnd, kernel, value)
            for rnd, value in enumerate(cycles)
        )
        offset += ROUNDS
    need(unpacked == raw, "packing changed sample rows")
    with packed_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(packed)
    load_samples(packed_path, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("kernels", type=int)
    args = parser.parse_args()
    pack(args.raw, args.packed, args.kernels)
