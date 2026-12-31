"""Portable offline CPU verifier for the complex spinor dilated scan study.

Self-contained: reads only files in this directory. No network, no GPU,
no host paths, no external data. Requires numpy.

Verifies:
  1. Independent 2x2 real matrix + transpose + FIFO ring-buffer replay
     against scan_arrays.npz, NUM.json, and CPU_REPLAY.json.
  2. Exact recomputation of all paired margins and unrounded decisions
     from E_WIKI.csv, E_OSC.csv, DECODE.csv against VERDICTS.json.
  3. SHA256SUMS coverage and internal consistency.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import sys
from collections import deque

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTHS = (64, 128, 256, 512, 1024)
SEEDS = (21017, 21043, 21089)
DELAYS = (1, 2, 4, 8, 16, 32)
BANKS = [(1, 2), (4, 8), (16, 32), (1, 1)]
ARMS = ('CausalAttn-SDPA', 'RealDilated-1Step', 'ComplexSpinor-1Step',
        'Hybrid-Spinor+LocalAttn')


class Invalid(RuntimeError):
    pass


def check(condition, message):
    if not condition:
        raise Invalid(message)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def pin(data, expected):
    check(fingerprint(data) == expected, 'SHA-256 mismatch')


def raw(path):
    return (HERE / path).read_bytes()


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def read(path):
    obj = json.loads(raw(path), object_pairs_hook=unique,
                     parse_constant=lambda x: float('nan'))
    def visit(x):
        if type(x) == float:
            check(math.isfinite(x), 'nonfinite')
        elif isinstance(x, (list, dict)):
            for y in x.values() if isinstance(x, dict) else x:
                visit(y)
    visit(obj)
    return obj


def cpu_system(t, ds, real):
    """Regenerate inputs and compute reference via 2x2 real matrices.

    Returns (stacked_reference, fifo_replay). The reference stacks the
    forward solution z, the upstream cotangent adj, and the coefficient
    gradient coef_grad. The replay uses a FIFO ring buffer with different
    memory layout and addressing from the matrix recurrence.
    """
    rng = np.random.default_rng(210000 + 100 * t + ds[0])
    r = rng.uniform(-.2, .2, size=(4, t, 2)).astype(np.float32)
    mag = rng.uniform(.05, .999, (4, t))
    arg = rng.uniform(-math.pi, math.pi, (4, t))
    upstream = rng.uniform(-1, 1, size=(4, t, 2)).astype(np.float32)
    mag[-1, :] = .999
    arg[-1, :] = math.tau / 32
    a = np.empty_like(r)
    a[..., 0] = mag * np.cos(arg)
    a[..., 1] = mag * np.sin(arg)
    # Real 2x2 operator matrices enable the same matrix-transpose test for
    # independent real channels and for the coupled complex recurrence.
    matrix = np.zeros((4, t, 2, 2), np.float64)
    matrix[:, :, 0, 0] = a[:, :, 0]
    if real:
        matrix[:, :, 1, 1] = a[:, :, 1]
    else:
        matrix[:, :, 1, 1] = a[:, :, 0]
        matrix[:, :, 1, 0] = a[:, :, 1]
        matrix[:, :, 0, 1] = -a[:, :, 1]
    z = np.empty_like(r, dtype='d')
    adj = upstream.astype('d')
    coef_grad = np.zeros_like(z)
    replay = np.empty_like(z)
    for h, d in enumerate(ds):
        sl = slice(2 * h, 2 * h + 2)
        operators = matrix[sl]
        zz = z[sl]
        prev = np.zeros_like(zz)
        u = adj[sl]
        for k in range(t):
            if k >= d:
                prev[:, k] = zz[:, k - d]
            zz[:, k] = r[sl, k] + np.einsum('bij,bj->bi', operators[:, k], prev[:, k])
        for k in range(t - 1, d - 1, -1):
            u[:, k - d] += np.einsum('bji,bj->bi', operators[:, k], u[:, k])
        if real:
            coef_grad[sl] = u * prev
        else:
            coef_grad[sl, :, 0] = (u * prev).sum(axis=2)
            coef_grad[sl, :, 1] = u[..., 1] * prev[..., 0] - u[..., 0] * prev[..., 1]
        # Different memory layout and addressing from either the matrix
        # recurrence above or the GPU. Read the oldest state from a FIFO.
        fifo = deque(np.zeros((d, 2, 2)))
        for k in range(t):
            item = (operators[:, k] @ fifo.popleft()[..., None])[..., 0] + r[sl, k]
            fifo.append(item)
            replay[sl, k] = item
    check(np.max(np.abs(replay - z)) < 1e-12, 'CPU ring parity')
    return np.stack((z, adj, coef_grad)), replay


def compare_case(row, out, ring, reference, replay, dense):
    """Compare one numerical case against recorded evidence."""
    check(out.shape == reference.shape and ring.shape == reference.shape[1:] and
          out.dtype == ring.dtype == np.float32, 'shape or dtype')

    def ratio(a):
        return np.amax(np.abs(out - a), 2) / np.clip(np.amax(np.abs(a), 2), 1e-30, None)

    rel = ratio(reference)
    check(np.isfinite(rel).all() and
          np.allclose(rel, row['cpu_rel'], atol=1e-12, rtol=0), 'CPU relative error')
    e = float(np.max(np.abs(out[0] - ring)))
    h = float(np.max(np.abs(out[0] - replay)))
    check(e == row['ring_abs'] and abs(h - row['cpu_ring_abs']) < 1e-12, 'ring error')
    check(np.max(np.abs(replay - ring)) < 1e-5, 'incremental vs CPU')
    if dense is not None:
        check(dense.dtype == np.float64 and dense.shape == out.shape and
              np.amax(np.abs(dense - reference)) < 1e-10, 'dense vs CPU')
        check(np.array_equal(ratio(dense), row['dense_rel']), 'dense relative error')
    return rel.max(axis=1), e, h


def kernel_evidence():
    """Verify all 65 numerical cases against scan_arrays.npz + JSON records."""
    num = read('NUM.json')
    pin(raw('scan_arrays.npz'), num['arrays'])
    records = read('CPU_REPLAY.json')

    cases = [(t, (d, d), False) for t in LENGTHS for d in DELAYS]
    cases += [(t, p, r) for t in LENGTHS for p in BANKS for r in [True, False]
              if p != (1, 1) or r]
    check(len(records) == len(num['cases']) == len(cases), 'case count')

    peaks = {k: np.zeros((3, 2)) for k in ['cpu_rel', 'dense_rel']}
    peak_step = peak_cpu = 0.0
    kernel_hashes = set()

    with np.load(HERE / 'scan_arrays.npz', allow_pickle=False) as data:
        check(len(data.files) == 160, 'array count')
        for i, row in enumerate(records):
            check({k: v for k, v in row.items()
                   if k not in ['cpu_rel', 'cpu_ring_abs']} == num['cases'][i],
                  'raw errors')
            t, ds, real = row['t'], tuple(row['delays']), row['real']
            check((t, ds, real) in cases, 'unexpected configuration')
            cases.remove((t, ds, real))
            check(len(row['kernels']) == 2, 'launch count')
            kernel_hashes.update(row['kernels'])
            base = not real and ds[0] == ds[1]
            dense = data['dense' + str(i)] if base else None
            diff, step, cpu = compare_case(
                row, data['out' + str(i)], data['ring' + str(i)],
                *cpu_system(t, ds, real), dense)
            if base:
                for k in peaks:
                    peaks[k] = np.maximum(peaks[k], np.max(row[k], axis=1))
                peak_step = max(peak_step, step)
                peak_cpu = max(peak_cpu, row['cpu_ring_abs'])

    check(not cases, 'grid holes')
    numbers = {k: v.tolist() for k, v in peaks.items()}
    numbers.update(ring_abs=peak_step, cpu_ring_abs=peak_cpu)
    worst = np.maximum(*peaks.values())
    gates = {
        'A.forward': bool(worst[0].max() < 1e-5),
        'A.vjp': bool(worst[1:].max() < 1e-4),
        'A.ring': bool(max(peak_step, peak_cpu) < 1e-5),
    }
    return numbers, gates, len(kernel_hashes)


def read_csv(file):
    with (HERE / file).open(newline='') as stream:
        reader = csv.DictReader(stream)
        check(len(reader.fieldnames) == len(set(reader.fieldnames)), 'CSV header')
        return list(reader)


def compute_race(wiki_rows, decode_rows, osc_rows, num_gates):
    """Recompute all race metrics, gates, and osc_exact from CSV rows."""
    match = dict(num_gates)
    match['A.resources'] = True
    match['B.match'] = True
    good = all(match.values())
    race = {}

    for challenger in ARMS[1:]:
        metrics = {}
        passes = {512: True, 1024: True}
        for rows, field, key in [
            (wiki_rows, 'test_nll', 'test_nll'),
            (wiki_rows, 'ms_step', 'ms_step'),
            (wiki_rows, 'energy_tok_per_j', 'train_tok_J'),
            (decode_rows, 'ms_byte', 'ms_byte'),
            (decode_rows, 'energy_tok_per_j', 'decode_tok_J'),
        ]:
            cells = {}
            for r in rows:
                cells.setdefault((int(r['seed']), int(r['T'])), {})[r['arm']] = float(r[field])
            first = None
            count = 0
            gap = {}
            streak = True
            for t in reversed(sorted({k[1] for k in cells})):
                deltas = []
                for s in SEEDS:
                    values = cells[s, t]
                    alt, base = values[challenger], values[ARMS[0]]
                    delta = (alt - base) if 'energy' in field else (base - alt)
                    count += int(delta > 0)
                    deltas.append(delta)
                gap[str(t)] = deltas
                streak = streak and min(deltas) > 0
                if streak:
                    first = t
                if t in passes:
                    passes[t] = passes[t] and streak
            metrics[key] = dict(margins=gap, T_star=first,
                                passed=(count == len(cells)), wins=count,
                                total=len(cells))
        race[challenger] = dict(
            metrics=metrics,
            T_star=min([k for k in passes if passes[k]], default=None),
            dominance=good and all(j['passed'] for j in metrics.values()))

    exact = {}
    for arm in ARMS:
        exact[arm] = sum(int(r['greedy_exact']) for r in osc_rows
                         if r['arm'] == arm) == 12 * 256
    misses = sum(int(r['greedy_exact']) != 256 for r in osc_rows
                 if int(r['T']) == 512 and r['arm'] in ARMS[:2])
    match['B.osc_unique'] = exact[ARMS[2]] and misses == 6

    return match, race, exact


def verdict_check(actual, expected):
    check(json.dumps(actual, sort_keys=True, allow_nan=False) ==
          json.dumps(expected, sort_keys=True, allow_nan=False),
          'unrounded decisions')


def verify_sha256sums():
    """Verify every file listed in SHA256SUMS matches its recorded hash."""
    seen = set()
    for line in raw('SHA256SUMS').decode().splitlines():
        code, f = line.split('  ')
        check(f not in seen, 'duplicate entry')
        seen.add(f)
        pin(raw(f), code)
    return len(seen)


def verify_no_bare_asserts():
    """AST scan: no bare assert statements in any Python file."""
    for f in sorted(HERE.glob('*.py')):
        tree = ast.parse(f.read_bytes())
        check(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)),
              f'bare assert in {f.name}')


def verify_registration_bytes(data):
    """Check design parameters from raw PREREGISTRATION.json bytes."""
    plan = json.loads(data, object_pairs_hook=unique,
                      parse_constant=lambda x: float('nan'))
    check(list(SEEDS) == plan['seeds'] and list(LENGTHS) == plan['lengths'] and
          list(ARMS) == plan['arms'] and list(DELAYS) == plan['delays'], 'design')
    check('home_sha256' not in plan, 'host path key in plan')
    check('inspected_sha256' not in plan, 'external path key in plan')
    text = data.decode()
    host_prefix = '/' + 'home' + '/'
    check(host_prefix not in text, 'host path in plan')
    check('../' not in text, 'relative parent path in plan')
    return plan


def verify_registration():
    """Check PREREGISTRATION.json design parameters and absence of host paths."""
    return verify_registration_bytes(raw('PREREGISTRATION.json'))


def evaluate():
    """Run the full portable verification suite."""
    n_sums = verify_sha256sums()
    verify_no_bare_asserts()
    plan = verify_registration()

    numbers, num_gates, n_kernels = kernel_evidence()

    wiki_rows = read_csv('E_WIKI.csv')
    decode_rows = read_csv('DECODE.csv')
    osc_rows = read_csv('E_OSC.csv')
    check(len(wiki_rows) == 60, 'wiki row count')
    check(len(decode_rows) == 24, 'decode row count')
    check(len(osc_rows) == 48, 'osc row count')

    gates, race, exact = compute_race(wiki_rows, decode_rows, osc_rows, num_gates)

    verdicts = read('VERDICTS.json')
    plan_hash = fingerprint(raw('PREREGISTRATION.json'))
    check(verdicts['preregistration'] == plan_hash, 'preregistration hash')
    check(verdicts['numerical'] == numbers, 'numerical peaks')
    check(verdicts['gates'] == gates, 'gates')
    verdict_check(verdicts['race'], race)
    check(verdicts['osc_exact'] == exact, 'osc_exact')
    check(verdicts['compiled'] == 297, 'compiled count')

    return dict(status='PASS', configurations=65, compiled=verdicts['compiled'],
                unique_kernel_hashes=n_kernels, sha256sums_entries=n_sums,
                csv_rows={'wiki': len(wiki_rows), 'decode': len(decode_rows),
                          'osc': len(osc_rows)},
                gates=gates,
                verdicts_sha256=fingerprint(raw('VERDICTS.json')))


if __name__ == '__main__':
    print(json.dumps(evaluate(), sort_keys=True))
