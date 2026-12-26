"""Freeze the original orders and extra controls before acquiring data."""
import argparse
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
SUITE = ROOT.parent / 'dial_compiler_suite'
sys.path.insert(0, str(SUITE))
import copy_engine_calibrator as kit
import dial_compiler as dial
from suite_common import need


def programs():
    ps = kit.probes()
    with (SUITE / 'copy_engine_probes.csv').open(newline='') as f:
        need(list(csv.DictReader(f)) == [{k: str(v) for k, v in p.items()} for p in ps], 'probe CSV drift')
    need(len(ps) == 222 and sum(p['split'] == 'fit' for p in ps) == 36, 'split')
    for p in ps:
        yield p['id'], p['tiles'], p['buffers'], p['order'], kit.probe_order(p)
    # Fixed synthetic design points for hardware controls, excluded from judge().
    idx = 222
    for n in range(16, 65, 8):
        for b in range(1, 9):
            m = dial.Machine(n, b, 4, 1, 1, 1)
            for label, order in [('serial', dial.grouped_order(n, 1)),
                                 ('batched', dial.grouped_order(n, b)),
                                 ('rolling', kit.lag_order(n, b)),
                                 ('linear', dial.linearize(*dial.run_split_queues(m)[1:])),
                                 ('pool', dial.synthesize(dial.Machine(n, b, 4, 1, shared_ports=1),'periodic').order)]:
                yield idx, n, b, label, order
                idx += 1
    # Shared 1-port symmetric unit-latency test: B*=1 vs separate B*=2.
    # Also exercise nontrivial P=1,a=4,b=1 turnaround at B*=3 vs B=5.
    for a, b in [(1, 1), (4, 1)]:
        k = dial.saturating_buffers_shared(a, b, 1)
        for size in sorted({max(1, k-1), k, a+b}):
            order = (dial.linearize(*dial.half_duplex_schedule(64, a, b, 1))
                     if size >= k else dial.grouped_order(64, size))
            yield idx, 64, size, f'hd{a}', order
            idx += 1


def encode():
    for idx, n, b, tag, order in programs():
        for d in (0, 1):
            need([i for i, op in order if op == d] == list(range(n)), 'direction order')
        yield f'{idx} {n} {b} {tag} ' + ''.join('RW'[d] for _, d in order) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text("".join(encode()), encoding="utf-8")
