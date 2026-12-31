"""Offline audit of the shipped study bundle. NumPy and stdlib only.

Self-contained on CPU. It verifies the preregistration pin, the five primary
CSVs, CPU_REPLAY.json, NVML.json, VERDICTS.json, CORPUS.json and
ENVIRONMENT.json without the excluded worker logs, power traces and device
scan arrays. Every gate, paired sign test and crossover length is re-derived
from the shipped CSVs, and the CPU reference recurrence with its independent
FIFO check is recomputed for all sixteen numerical cases. Device-side
provenance (raw traces and scan arrays) is not part of this bundle; the
sealed summaries are checked for internal consistency and cross-consistency.
"""
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# SHA-256 of the shipped (publicly scrubbed) PREREGISTRATION.json.
PLAN_PIN = '8c996c3895fc0d4956347c180f97d9a80ea746eece4d2c3a0818deb5505734cd'
# SHA-256 of the preregistration as registered before any GPU work ran.
# ENVIRONMENT.json and VERDICTS.json record this original pin; the shipped
# plan file differs only in two scrubbed campaign identifiers (see REPORT.md).
RECORDED_PLAN_PIN = '02bf9bafddb985951817c54a9e5a24d8629b726337ac8c8486ef86fb38042ddf'
# SHA-256 of the shipped kernel_scan.py source.
KERNEL_SCAN_PIN = 'd5c003263e612144be67d56d7ecabe118935737482f00f23743921545088694f'
LENGTHS = (1024, 2048, 4096, 8192)
PRIMARY = LENGTHS[:3]
SEEDS = (24017, 24043, 24089)
BANKS = [(1, 2), (4, 8), (16, 32), (1, 1)]
ARMS = 'ACRH'
TABLES = ('TRAIN_SCALING', 'DECODE_SCALING', 'WIKITEXT_NLL', 'EXTRAPOLATION', 'NEEDLE_RECALL')
HEADERS = {
    'TRAIN_SCALING': ['T', 'seed', 'arm', 'B', 'steps', 'ms_step', 'peak_mib', 'tokens',
                      'samples', 'seconds', 'joules', 'nvml_avg_power_w', 'energy_j_per_tok',
                      'energy_tok_per_j', 'energy_wh_run'],
    'DECODE_SCALING': ['T', 'seed', 'arm', 'ms_tok', 'cache_bytes', 'first_max_abs', 'same_top1',
                       'tokens', 'samples', 'seconds', 'joules', 'nvml_avg_power_w',
                       'energy_j_per_tok', 'energy_tok_per_j', 'energy_wh_run'],
    'WIKITEXT_NLL': ['T', 'seed', 'arm', 'validation', 'test_nll', 'delta_A', 'delta_R'],
    'EXTRAPOLATION': ['T', 'seed', 'arm', 'sequences', 'greedy_exact', 'parallel_exact',
                      'teacher_errors', 'teacher_nll'],
    'NEEDLE_RECALL': ['T', 'seed', 'arm', 'distance', 'exact', 'trials', 'accuracy',
                      'both_correct', 'changed_pred', 'pairs'],
}
HEX64 = re.compile(r'[0-9a-f]{64}')
INT_CELL = re.compile(r'-?\d+')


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
    return (HERE/path).read_bytes()


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def read(path):
    obj = json.loads(raw(path), object_pairs_hook=unique,
                     parse_constant=lambda x: float('nan'))
    def visit(x):
        if type(x) is float:
            check(math.isfinite(x), 'nonfinite')
        elif isinstance(x, (list, dict)):
            for y in x.values() if isinstance(x, dict) else x:
                visit(y)
    visit(obj)
    return obj


def cpu_system(t, ds, real):
    # Regenerate inputs without reading any device-produced coefficient.
    rng = np.random.default_rng(210000+100*t+ds[0])
    r = rng.uniform(-.2, .2, size=(4, t, 2)).astype(np.float32)
    mag = rng.uniform(.05, .999, (4, t))
    arg = rng.uniform(-math.pi, math.pi, (4, t))
    upstream = rng.uniform(-1, 1, size=(4, t, 2)).astype(np.float32)
    mag[-1, :] = .999
    arg[-1, :] = math.tau/32
    a = np.empty_like(r)
    a[..., 0] = mag*np.cos(arg)
    a[..., 1] = mag*np.sin(arg)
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
        sl = slice(2*h, 2*h+2)
        operators = matrix[sl]
        zz = z[sl]
        prev = np.zeros_like(zz)
        u = adj[sl]
        for k in range(t):
            if k >= d:
                prev[:, k] = zz[:, k-d]
            zz[:, k] = r[sl, k]+np.einsum('bij,bj->bi', operators[:, k], prev[:, k])
        for k in range(t-1, d-1, -1):
            u[:, k-d] += np.einsum('bji,bj->bi', operators[:, k], u[:, k])
        if real:
            coef_grad[sl] = u*prev
        else:
            coef_grad[sl, :, 0] = (u*prev).sum(axis=2)
            coef_grad[sl, :, 1] = u[..., 1]*prev[..., 0]-u[..., 0]*prev[..., 1]
        # Different memory layout and addressing from either the matrix
        # recurrence above or the GPU. Read the oldest state from a FIFO.
        from collections import deque
        fifo = deque(np.zeros((d, 2, 2)))
        for k in range(t):
            item = (operators[:, k] @ fifo.popleft()[..., None])[..., 0]+r[sl, k]
            fifo.append(item)
            replay[sl, k] = item
    check(np.max(np.abs(replay-z)) < 1e-12, 'CPU ring parity')
    return np.stack((z, adj, coef_grad)), replay


def registration(data):
    pin(data, PLAN_PIN)
    p = json.loads(data)
    check(list(SEEDS) == p['seeds'] and list(LENGTHS) == p['lengths'] and
          list(ARMS) == p['arms'] and list(map(list, BANKS)) == p['banks'], 'design')
    count = 4*(8*256**2+11*256)+2*256**2+3*256
    check(p['params'] == dict.fromkeys(ARMS, count), 'parameter formula')
    check(p['study'] == 'complex-spinor-long-context-scaling', 'study name')
    check('RTX 3080' in p['device'], 'device record')
    return p


def source_check(data):
    tree = ast.parse(data)
    check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), 'bare assert')
    check(b'/'+b'home/' not in data, 'host path')


def compare_case(out, ring, ref, fifo):
    check(out.shape == ref.shape and ring.shape == fifo.shape and
          out.dtype == ring.dtype == np.float32, 'scan shape or dtype')
    values = {}
    for key, a, b in zip(['forward', 'dV', 'dW', 'ring'], [*out, ring], [*ref, fifo]):
        err = np.abs(a-b)
        ratios = err.max(1) / np.maximum(np.abs(b).max(1), 1e-30)
        check(np.isfinite(ratios).all(), 'nonfinite residual')
        values[key] = dict(max_rel=float(ratios.max()), max_abs=float(err.max()),
                           rel_by_lane=ratios.tolist())
    return values


def parse_cell(text):
    if text == '':
        return ''
    if INT_CELL.fullmatch(text):
        return int(text)
    try:
        value = float(text)
    except ValueError:
        check(text in ARMS, 'CSV cell ' + text)
        return text
    check(math.isfinite(value), 'nonfinite CSV cell')
    return value


def load_table(name):
    with (HERE/(name+'.csv')).open(newline='') as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == HEADERS[name], 'CSV header ' + name)
        rows = []
        for row in reader:
            check(None not in row and all(v is not None for v in row.values()), 'CSV width')
            rows.append({k: parse_cell(v) for k, v in row.items()})
    return rows


def check_meter(row):
    check(row['tokens'] > 0 and row['samples'] > 1 and
          row['seconds'] > 0 and row['joules'] > 0, 'meter positive')
    check(row['nvml_avg_power_w'] == row['joules']/row['seconds'], 'average power')
    check(row['energy_j_per_tok'] == row['joules']/row['tokens'], 'joules per token')
    check(row['energy_tok_per_j'] == row['tokens']/row['joules'], 'tokens per joule')
    check(row['energy_wh_run'] == row['joules']/3600, 'watt hours')


def check_train_row(row):
    check(row['arm'] in ARMS and row['T'] in LENGTHS and row['seed'] in SEEDS, 'train key')
    check(row['B'] == 8192//row['T'] and row['steps'] == 128, 'batch or steps')
    check(row['tokens'] == 8192*128, 'training tokens')
    check(row['ms_step'] == 1000*row['seconds']/128, 'ms per step')
    check(0 < row['peak_mib'] < 8192, 'peak MiB')
    check_meter(row)


def cache_sizes(arm, t):
    if arm == 'A':
        return [2*2*256*(t+31)]*4
    sizes = [4*256*max(bank) for bank in BANKS]
    if arm == 'H':
        sizes[1:2] = [2*2*192*256, 2*2*64*(t+31)]
    return sizes


def check_decode_row(row):
    check(row['arm'] in ARMS and row['T'] in LENGTHS and row['seed'] in SEEDS, 'decode key')
    check(row['ms_tok'] == 1000*row['seconds']/row['tokens'], 'ms per token')
    check(row['cache_bytes'] == sum(cache_sizes(row['arm'], row['T'])), 'cache formula')
    check(row['first_max_abs'] >= 0 and row['same_top1'] in (0, 1), 'decode diagnostics')
    check_meter(row)


def check_wiki_rows(rows):
    scores = {(r['T'], r['seed'], r['arm']): r['test_nll'] for r in rows}
    check(len(scores) == len(rows), 'duplicate wiki row')
    for r in rows:
        check(r['arm'] in ARMS and r['T'] in LENGTHS and r['seed'] in SEEDS, 'wiki key')
        check(r['validation'] > 0 and r['test_nll'] > 0, 'NLL positive')
        check(r['delta_A'] == r['test_nll']-scores[r['T'], r['seed'], 'A'], 'delta A')
        check(r['delta_R'] == r['test_nll']-scores[r['T'], r['seed'], 'R'], 'delta R')


def check_phase_row(row):
    check(row['arm'] in ARMS and row['T'] in LENGTHS and row['seed'] in SEEDS, 'phase key')
    check(row['sequences'] == 256, 'phase sequences')
    check((row['greedy_exact'] == '') == (row['T'] not in PRIMARY), 'primary coverage')
    check(row['greedy_exact'] == '' or 0 <= row['greedy_exact'] <= 256, 'greedy exact')
    check(0 <= row['parallel_exact'] <= 256, 'parallel exact')
    check(row['teacher_errors'] >= 0 and row['teacher_nll'] > 0, 'teacher stats')


def check_needle_row(row):
    check(row['arm'] in ARMS and row['T'] in LENGTHS and row['seed'] in SEEDS, 'needle key')
    check(row['trials'] == 128 and row['pairs'] == 64, 'needle trials')
    check(row['distance'] in (64, row['T']//2, row['T']-96), 'needle distance')
    check(0 <= row['exact'] <= 128, 'needle exact')
    check(row['accuracy'] == row['exact']/128, 'needle accuracy')
    check(0 <= row['both_correct'] <= 64 and 0 <= row['changed_pred'] <= 128, 'needle pairs')


def check_coverage(rows, fields, expected):
    seen = set()
    for r in rows:
        key = tuple(r[f] for f in fields)
        check(key not in seen, 'duplicate row')
        seen.add(key)
    check(seen == expected, 'row coverage')


def check_tables(tables):
    train, decode, wiki, phase, needle = tables
    cells = {(t, s, a) for t in LENGTHS for s in SEEDS for a in ARMS}
    for rows, validator in ((train, check_train_row), (decode, check_decode_row),
                            (phase, check_phase_row)):
        for r in rows:
            validator(r)
        check_coverage(rows, ('T', 'seed', 'arm'), cells)
    check_wiki_rows(wiki)
    check_coverage(wiki, ('T', 'seed', 'arm'), cells)
    for r in needle:
        check_needle_row(r)
    check_coverage(needle, ('T', 'seed', 'arm', 'distance'),
                   {(t, s, a, d) for t in LENGTHS for s in SEEDS for a in ARMS
                    for d in (64, t//2, t-96)})


def check_environment(env):
    check(env['preregistration_sha256'] == RECORDED_PLAN_PIN, 'recorded plan pin')
    check(env['registration_ns'] <= env['checksum_ns'], 'registration order')
    check(isinstance(env['python'], str) and env['python'], 'python version')
    packages = env['packages']
    check(all(isinstance(packages.get(k), str) and packages[k]
              for k in ('torch', 'triton', 'numpy', 'pyarrow')), 'packages')
    check(HEX64.fullmatch(env['nvml_module_sha256']) is not None, 'nvml module pin')


def check_corpus(corpus, plan):
    check(set(corpus['sizes']) == {'train', 'validation', 'test'}, 'corpus splits')
    check(all(type(v) is int and v > 0 for v in corpus['sizes'].values()), 'corpus sizes')
    check(set(corpus['corpus']) == set(corpus['sizes']), 'corpus hash splits')
    check(all(HEX64.fullmatch(h) for h in corpus['corpus'].values()), 'corpus hash format')
    expected = {f'{t}/{s}' for t in plan['lengths'] for s in plan['seeds']}
    check(set(corpus['windows']) == expected, 'window coverage')
    for splits in corpus['windows'].values():
        check(set(splits) == {'train', 'validation', 'test'}, 'window splits')
        check(all(HEX64.fullmatch(h) for h in splits.values()), 'window hash format')


def check_replay(numeric):
    cases = [(t, ds, real) for t in LENGTHS[2:] for ds in BANKS for real in (False, True)]
    check(len(numeric) == len(cases), 'replay coverage')
    for row, (t, ds, real) in zip(numeric, cases):
        check((row['t'], row['banks'], row['real']) == (t, list(ds), real), 'case order')
        check(set(row['errors']) == {'forward', 'dV', 'dW', 'ring'}, 'error keys')
        for err in row['errors'].values():
            check(set(err) == {'max_rel', 'max_abs', 'rel_by_lane'}, 'error fields')
            lanes = err['rel_by_lane']
            check(len(lanes) == 4 and all(len(l) == 2 for l in lanes), 'lane shape')
            flat = [x for lane in lanes for x in lane]
            check(all(type(x) is float and x >= 0 for x in flat), 'lane values')
            check(err['max_rel'] == max(flat), 'max rel')
            check(type(err['max_abs']) is float and err['max_abs'] >= 0, 'max abs')
        check(type(row['parallel_ring_abs']) is float and row['parallel_ring_abs'] >= 0,
              'ring abs')
        # Recompute the CPU reference recurrence; cpu_system re-verifies the
        # independent FIFO ring parity for this case on every run.
        cpu_system(t, ds, real)


def check_kernels(hardware):
    check(set(hardware) == {'complex', 'real'}, 'kernel kinds')
    for info in hardware.values():
        check(set(info) == {'count', 'max_registers', 'max_shared', 'max_spills'},
              'kernel fields')
        check(type(info['count']) is int and info['count'] > 0, 'kernel count')
        check(info['max_registers'] > 0 and info['max_shared'] >= 0 and
              info['max_spills'] >= 0, 'kernel resources')


def check_nvml_row(row):
    check(set(row) == {'pass_name', 'attempt', 'status', 'started', 'ended', 'post_mib',
                       'cleanup_bytes', 'seconds', 'energy_wh', 'mean_w', 'samples',
                       'distinct_mw', 'max_gap_ms', 'min_w', 'max_w'}, 'worker fields')
    check(row['status'] in ('ok', 'failed'), 'worker status')
    check(str(row['attempt']).isdigit(), 'attempt tag')
    check(row['cleanup_bytes'] == 0 and 0 <= row['post_mib'] < 50, 'cleanup')
    check(row['started'] < row['ended'], 'worker times')
    check(row['seconds'] > 0 and row['energy_wh'] > 0 and row['mean_w'] > 0, 'worker totals')
    check(row['samples'] > 1 and 1 <= row['distinct_mw'] <= row['samples'], 'power samples')
    check(row['max_gap_ms'] > 0 and 0 < row['min_w'] <= row['max_w'], 'power range')
    check(math.isclose(row['mean_w'], row['energy_wh']*3600/row['seconds'],
                       rel_tol=1e-9), 'mean power')


def check_nvml(summary, tables):
    names = ['NUM']+[f'W{t}' for t in LENGTHS]+[f'J{s}' for s in SEEDS]
    by_name = {}
    for row in summary:
        check_nvml_row(row)
        by_name.setdefault(row['pass_name'], []).append(row)
    check(set(by_name) == set(names), 'worker names')
    for name in names:
        check(sum(r['status'] == 'ok' for r in by_name[name]) == 1,
              'single successful worker ' + name)
    failed = [r for r in summary if r['status'] == 'failed']
    check(len(failed) == 1 and failed[0]['pass_name'] == 'W1024', 'failed attempt record')
    # Timed training and decode intervals sit inside the whole-worker trace.
    train, decode = tables[0], tables[1]
    for row in summary:
        if row['status'] != 'ok' or not row['pass_name'].startswith('W'):
            continue
        t = int(row['pass_name'][1:])
        seconds = math.fsum(r['seconds'] for r in train if r['T'] == t)+\
            math.fsum(r['seconds'] for r in decode if r['T'] == t)
        check(seconds <= row['seconds']*(1+1e-9), 'intervals within trace')


def mean(numbers):
    return math.fsum(numbers)/len(numbers)


def suffix(grid, predicate):
    for i, t in enumerate(grid):
        if all(predicate(u, s) for u in grid[i:] for s in SEEDS):
            return t
    return None


def paired(deltas, higher):
    wins = sum(d > 0 if higher else d < 0 for d in deltas)
    n = sum(d != 0 for d in deltas)
    return dict(deltas=deltas, mean=mean(deltas), wins=wins, ties=len(deltas)-n,
                p_one_sided=sum(math.comb(n, k) for k in range(wins, n+1))/2**n)


def decisions(tables, hardware, numeric):
    train, decode, wiki, phase, needle = tables
    values = {}
    for table, prefix, fields in [
        (train, 'train_', ['ms_step', 'peak_mib', 'energy_tok_per_j']),
        (decode, 'decode_', ['ms_tok', 'cache_bytes', 'energy_tok_per_j']),
        (wiki, '', ['test_nll']), (phase, '', ['greedy_exact'])]:
        for r in table:
            key = r['T'], r['seed'], r['arm']
            values.setdefault(key, {}).update({prefix+k: r[k] for k in fields})
    for r in needle:
        t, s, arm, d = (r[k] for k in ('T', 'seed', 'arm', 'distance'))
        label = 'near' if d == 64 else 'middle' if d == t//2 else 'far'
        values[t, s, arm][label] = r['exact']
    training = ['train_ms_step', 'train_peak_mib', 'train_energy_tok_per_j']
    decoding = ['decode_ms_tok', 'decode_cache_bytes', 'decode_energy_tok_per_j']
    systems = training+decoding
    seven = systems+['test_nll']
    distances = ['near', 'middle', 'far']
    behavioral = ['greedy_exact']+distances
    higher = set(behavioral+[training[2], decoding[2]])

    def wins(a, b, fields, t, s):
        x, y = values[t, s, a], values[t, s, b]
        return all((x[f] > y[f] if f in higher else x[f] < y[f]) for f in fields)

    def cross(arms, fields, grid=LENGTHS):
        return suffix(grid, lambda t, s: all(wins(a, 'A', fields, t, s) for a in arms))

    groups = dict(train=training, decode=decoding, systems=systems, systems_wiki=seven)
    crossovers = {}
    for arms in ('C', 'R', 'H', 'CH'):
        row = {name: cross(arms, fields) for name, fields in groups.items()}
        row.update({k: cross(arms, [k]) for k in seven})
        row['all_with_recall_phase_primary'] = cross(arms, seven+behavioral, PRIMARY)
        crossovers[arms] = row

    signs = {}
    for a, b in ['CA', 'RA', 'HA', 'CR', 'HC']:
        block = {}
        for t in LENGTHS:
            block[str(t)] = {field: paired([values[t, s, a][field]-values[t, s, b][field]
                                             for s in SEEDS], field in higher)
                             for field in seven+behavioral
                             if t in PRIMARY or field != 'greedy_exact'}
        signs[a+'-'+b] = block

    def all_primary(a, b, fields):
        return all(wins(a, b, fields, t, s) for t in PRIMARY for s in SEEDS)

    quality = {a: all_primary(a, 'A', ['test_nll']) for a in 'CRH'}
    tests = {}
    for a in ARMS:
        rows = [values[t, s, a] for t in PRIMARY for s in SEEDS]
        tests[a] = dict(phase=all(r['greedy_exact']/256 >= .95 for r in rows),
                        needle=all(r[d]/128 >= .95 for r in rows for d in distances),
                        phase_above_A=all_primary(a, 'A', ['greedy_exact']),
                        far_above_C=all_primary(a, 'C', ['far']))
        tests[a]['joint'] = tests[a]['phase'] and tests[a]['needle']
    contrast = {k: all_primary('C', 'R', [k]) for k in ['test_nll', 'greedy_exact']}
    worst = {k: max(row['errors'][k]['max_rel'] for row in numeric if not row['real'])
             for k in ['forward', 'dV', 'dW', 'ring']}
    gates = dict(G1=max(worst.values()) < 1e-5 and hardware['complex']['max_spills'] == 0,
                 G2=crossovers['CH']['train'] is not None,
                 G3=crossovers['CH']['decode'] is not None,
                 G4=quality['C'] and quality['H'], G5=tests['H']['joint'],
                 G6=all(contrast.values()))
    # Verdicts record the pin of the preregistration as registered before the
    # run, which ENVIRONMENT.json also records (see REPORT.md for the scrub).
    return dict(plan_sha256=RECORDED_PLAN_PIN, gates=gates, complex_max_rel=worst,
                kernels=hardware, T_star=crossovers, wiki_vs_A=quality,
                synthetic=tests, C_vs_R=contrast, paired=signs)


def check_row(actual, expected):
    check(list(actual) == list(expected) and
          all(actual[k] == str(v) for k, v in expected.items()), 'CSV field or header')


def check_verdict(actual, expected):
    check(json.dumps(actual, sort_keys=True, allow_nan=False) ==
          json.dumps(expected, sort_keys=True, allow_nan=False), 'derived JSON mismatch')


def evaluate():
    plan = registration(raw('PREREGISTRATION.json'))
    check(raw('PREREGISTRATION.sha256') ==
          (PLAN_PIN+'  PREREGISTRATION.json\n').encode(), 'plan receipt')
    env = read('ENVIRONMENT.json')
    check_environment(env)
    corpus = read('CORPUS.json')
    check_corpus(corpus, plan)
    tables = [load_table(name) for name in TABLES]
    check_tables(tables)
    numeric = read('CPU_REPLAY.json')
    check_replay(numeric)
    summary = read('NVML.json')
    check_nvml(summary, tables)
    recorded = read('VERDICTS.json')
    check_kernels(recorded['kernels'])
    verdict = decisions(tables, recorded['kernels'], numeric)
    check_verdict(recorded, verdict)
    pin(raw('kernel_scan.py'), KERNEL_SCAN_PIN)
    for f in sorted(HERE.rglob('*')):
        if not f.is_file():
            continue
        data = f.read_bytes()
        check(b'/'+b'home/' not in data, 'host path ' + f.name)
        if f.suffix == '.py':
            source_check(data)
    return plan, env, corpus, tables, numeric, summary, verdict


def audit():
    plan, env, corpus, tables, numeric, summary, verdict = evaluate()
    return dict(audit='PASS', preregistration=PLAN_PIN,
                recorded_preregistration=RECORDED_PLAN_PIN,
                scan_cases=len(numeric), workers=len(summary),
                rows=dict(zip(TABLES, map(len, tables))),
                gates=verdict['gates'], complex_max_rel=verdict['complex_max_rel'],
                crossover=verdict['T_star']['CH'])


if __name__ == '__main__':
    print(json.dumps(audit(), allow_nan=False, sort_keys=True))
