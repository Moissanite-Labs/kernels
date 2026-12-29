"""Compare batch and lag orders while varying copy and shared load widths."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from generate import dial, emit, kit, lower, need
from samples import load_samples, medians
from replay_checks import check_csv


def cases():
    for n in range(72, 85):
        for read, sink in ((1, 1), (2, 1), (3, 1), (4, 1), (4, 2), (4, 3), (4, 4)):
            orders = [("batch6", dial.grouped_order(n, 6)), ("lag3", kit.lag_order(n, 3))]
            for tag, order in orders:
                ops, prewaits = lower(n, 6, order, False)
                need(prewaits == 0, "unexpected group cap")
                yield (n, 512 * read, 512 * sink, tag), (6, read, sink, ops)


def replay():
    design = list(cases())
    times = medians(load_samples(HERE / "timing_samples.csv", len(design)))
    pairs = defaultdict(dict)
    for kernel, ((n, read, sink, order), _) in enumerate(design):
        pairs[n, read, sink][order] = times["shuffle", kernel]

    rows = []
    for (n, read, sink), times in pairs.items():
        batch, lag = times["batch6"], times["lag3"]
        rows.append([n, read, sink, batch, lag, batch - lag, f"{100 * (batch / lag - 1):.6f}"])
        if n == 80:
            print(f"Isolation N={n} read={read} sink={sink} batch={batch} lag={lag} "
                  f"batch excess={100 * (batch / lag - 1):.6f}%")
    check_csv(HERE / "contrast.csv",
              "n read_bytes sink_bytes batch6 lag3 batch_minus_lag batch_over_lag_pct", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    emit(args.output, [key for _, key in cases()], padded=True)
