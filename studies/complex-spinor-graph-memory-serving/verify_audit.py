"""Offline audit of the shipped study bundle. NumPy and stdlib only.

Self-contained on CPU: no GPU, network, model weights, worker logs or raw
power traces are needed. It verifies the scrubbed preregistration pin and
its recorded original seal, the inherited source pins, the corpus record,
the prefix digest record, all eight CSV tables, the detector provenance
pins, the masked Wiki trigger replay, the typed graph retrieval replay on
regenerated stimuli, the derived pooled decode table, the gate verdicts,
the mutation report, the R4 parity record and the SHA256SUMS manifest.
Raw worker logs, power traces, model weights and raw logit digests are not
part of this bundle; REPORT.md documents what this verifier recomputes and
what remains recorded evidence from the original run.
"""
import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np

from replay import Invalid, need, equal, read, issha, Replay, wiki_replay, retrieval_replay
from metrics import MIB, decisions, pooled_decode
from stimuli import pin

STUDY = 'complex-spinor-graph-memory-serving'
# SHA-256 of the shipped (publicly scrubbed) PREREGISTRATION.json.
PLAN_PIN = '9a9b34e8ed36692acc2a737cfc7de5dede566e7f6ac503bff197c53a0c2a5245'
# SHA-256 of the preregistration as sealed before any GPU work ran. The
# shipped plan differs only in scrubbed campaign identifiers (see REPORT.md);
# no metric, seed, gate or threshold changed.
RECORDED_SEAL = '4007f69e900442d8205da7830269fa98d329ca93982988c396d975407031280e'
SEEDS = [24017, 24043, 24089]
BATCHES = [1, 8, 16, 32, 64, 128]
ARMS = ['A', 'C', 'R', 'H']
PLAN = read('PREREGISTRATION.json')
TABLES = ('TRAIN', 'DECODE', 'DECODE_POOLED', 'CAPACITY', 'PHASE', 'WIKITEXT', 'RECALL', 'WORKERS')

SCHEMAS = {
    'TRAIN': [('task', str), ('seed', int), ('arm', str), ('steps', int), ('ms_step', float),
              ('peak_mib', float), ('tok_s', float), ('last_loss', float), ('tokens', int),
              ('samples', int), ('seconds', float), ('joules', float), ('nvml_avg_power_w', float),
              ('energy_j_per_tok', float), ('energy_tok_per_j', float), ('energy_wh_run', float)],
    'DECODE': [('seed', int), ('batch', int), ('arm', str), ('ms_tok', float), ('ms_batch', float),
               ('tok_s', float), ('peak_mib', float), ('reserved_mib', float),
               ('recurrent_or_kv_bytes', int), ('graph_bytes', int), ('tokens', int),
               ('samples', int), ('seconds', float), ('joules', float), ('nvml_avg_power_w', float),
               ('energy_j_per_tok', float), ('energy_tok_per_j', float), ('energy_wh_run', float)],
    'DECODE_POOLED': [('arm', str), ('batch', int), ('ms_tok', float), ('ms_batch', float),
                      ('tok_s', float), ('peak_mib', float), ('energy_tok_per_j', float)],
    'CAPACITY': [('seed', int), ('last_ok', int), ('first_oom', int), ('stage', str),
                 ('ok_peak_mib', float)],
    'PHASE': [('seed', int), ('A', int), ('C', int), ('C+G', int), ('events', int), ('R', int)],
    'WIKITEXT': [('seed', int), ('A', float), ('C', float), ('C-ckpt', float), ('C+G', float),
                 ('delta', float), ('writes', int), ('queries', int), ('hits', int),
                 ('ckpt_loss_max', float), ('ckpt_identical', bool)],
    'RECALL': [('seed', int), ('T', int), ('distance', int), ('hops', int), ('n', int),
               ('A', int), ('C', int), ('H', int), ('C+G', int), ('C+G_scrambled', int),
               ('G-off', int), ('both', int), ('null_hits', int), ('events', int),
               ('positives', int), ('true_events', int), ('precision', float), ('recall', float),
               ('causal', bool)],
    'WORKERS': [('name', str), ('started', int), ('ended', int), ('allocated', int),
                ('post_mib', int), ('attempts', int), ('samples', int), ('peak_board_mib', float),
                ('seconds', float), ('energy_wh_run', float), ('active_wh', float)],
}

INT_CELL = re.compile(r'-?\d+')
HEX64 = re.compile(r'[0-9a-f]{64}')
R4_FLAGS = ['-I -B', '-I -O -B', '-I -B -W error']
R4_NAMES = ['isolated', 'optimized', 'warnings']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(data, expected):
    need(hashlib.sha256(data).hexdigest() == expected, 'SHA-256 mismatch')


def raw(path):
    return (ROOT/path).read_bytes()


def parse_cell(text, kind):
    if kind is str:
        need(text != '', 'empty CSV cell')
        return text
    if kind is bool:
        need(text in ('True', 'False'), 'boolean CSV cell')
        return text == 'True'
    if kind is int:
        need(INT_CELL.fullmatch(text) is not None, 'integer CSV cell ' + text)
        return int(text)
    value = float(text)
    need(math.isfinite(value), 'nonfinite CSV cell')
    return value


def load_table(name):
    schema = SCHEMAS[name]
    with (ROOT/(name+'.csv')).open(newline='') as f:
        reader = csv.DictReader(f)
        need(reader.fieldnames == [k for k, _ in schema], 'CSV header ' + name)
        rows = []
        for row in reader:
            need(None not in row and all(v is not None for v in row.values()), 'CSV width ' + name)
            rows.append({k: parse_cell(row[k], t) for k, t in schema})
    need(rows, 'empty table ' + name)
    return rows


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def check_meter(r):
    need(r['tokens'] > 0 and r['samples'] > 1 and r['seconds'] > 0 and r['joules'] > 0,
         'meter positive')
    equal(r['nvml_avg_power_w'], r['joules']/r['seconds'], 'average power')
    equal(r['energy_j_per_tok'], r['joules']/r['tokens'], 'joules per token')
    equal(r['energy_tok_per_j'], r['tokens']/r['joules'], 'tokens per joule')
    equal(r['energy_wh_run'], r['joules']/3600, 'watt hours')


def check_train_row(r, arms, steps):
    need(r['task'] in arms and r['arm'] in arms[r['task']], 'train arm')
    need(r['seed'] in SEEDS, 'train seed')
    equal(r['steps'], steps[r['task']], 'train steps')
    equal(r['tokens'], 8192*r['steps'], 'train tokens')
    equal(r['ms_step'], 1000*r['seconds']/r['steps'], 'train ms per step')
    equal(r['tok_s'], r['tokens']/r['seconds'], 'train tokens per second')
    need(0 < r['peak_mib'] < 8192, 'train peak MiB')
    need(0 < r['last_loss'] < 100, 'train loss')
    check_meter(r)


def check_decode_row(r):
    need(r['seed'] in SEEDS and r['batch'] in BATCHES and r['arm'] in ('A', 'C', 'C+G'),
         'decode key')
    b = r['batch']
    equal(r['recurrent_or_kv_bytes'], b*(33681408 if r['arm'] == 'A' else 44032), 'cache storage')
    equal(r['graph_bytes'], b*3200 if r['arm'] == 'C+G' else 0, 'graph storage')
    peak = r['peak_mib']*MIB
    reserved = r['reserved_mib']*MIB
    need(r['recurrent_or_kv_bytes']+r['graph_bytes'] < peak <= reserved <= 8*2**30, 'live peak')
    equal(r['ms_tok'], 1000*r['seconds']/r['tokens'], 'decode ms per token')
    equal(r['ms_batch'], b*r['ms_tok'], 'decode ms per batch')
    equal(r['tok_s'], r['tokens']/r['seconds'], 'decode tokens per second')
    need(r['tokens'] >= 32*b and r['tokens'] % (32*b) == 0, 'decode tokens')
    need(r['seconds'] > 0.999999, 'decode active second')
    check_meter(r)


def check_pooled_row(r):
    need(r['arm'] in ('A', 'C', 'C+G') and r['batch'] in BATCHES, 'pooled key')
    need(r['ms_tok'] > 0 and r['tok_s'] > 0 and r['peak_mib'] > 0 and r['energy_tok_per_j'] > 0,
         'pooled positive')
    equal(r['ms_batch'], r['batch']*r['ms_tok'], 'pooled ms per batch')


def check_capacity_row(r):
    need(r['seed'] in SEEDS, 'capacity seed')
    equal(r['last_ok']+1, r['first_oom'], 'capacity adjacency')
    need(1 <= r['last_ok'] < r['first_oom'] <= 256, 'capacity bracket')
    need(r['stage'] in ('allocate', 'prefill', 'eager', 'capture', 'replay'), 'capacity stage')
    need(0 < r['ok_peak_mib'] < 8192, 'capacity peak')


def check_phase_row(r):
    need(r['seed'] in SEEDS, 'phase seed')
    for k in ('A', 'R', 'C', 'C+G', 'events'):
        need(type(r[k]) is int and 0 <= r[k] <= 256, 'phase count ' + k)
    need(r['events'] > 0 or r['C+G'] == r['C'], 'phase reuse consistency')


def check_wiki_row_static(r):
    need(r['seed'] in SEEDS, 'wiki seed')
    for k in ('A', 'C', 'C-ckpt', 'C+G'):
        need(type(r[k]) is float and r[k] > 0, 'wiki loss ' + k)
    equal(r['delta'], r['C+G']-r['C'], 'wiki delta')
    for k in ('writes', 'queries', 'hits'):
        need(type(r[k]) is int and r[k] >= 0, 'wiki count ' + k)
    need(type(r['ckpt_loss_max']) is float and r['ckpt_loss_max'] >= 0, 'wiki ckpt loss')
    need(r['ckpt_identical'] is True, 'wiki ckpt digests')


def check_wiki_row(r, det):
    check_wiki_row_static(r)
    wiki_replay(r['seed'], det, r)


def check_recall_row_static(r, plan):
    need(r['seed'] in plan['seeds'], 'recall seed')
    need([r['T'], r['distance']] in plan['distances'], 'recall distance')
    need(r['hops'] in plan['hops'], 'recall hops')
    equal(r['n'], plan['probes'], 'recall probes')
    for k in ('A', 'C', 'H', 'C+G', 'C+G_scrambled', 'G-off'):
        need(type(r[k]) is int and 0 <= r[k] <= r['n'], 'recall count ' + k)
    equal(r['G-off'], r['C'], 'recall matched ablation')
    need(type(r['both']) is int and 0 <= r['both'] <= r['n']//2, 'recall pairs')
    need(type(r['null_hits']) is int and 0 <= r['null_hits'] <= r['n'], 'recall null')
    for k in ('events', 'positives', 'true_events'):
        need(type(r[k]) is int and r[k] > 0, 'recall total ' + k)
    need(r['true_events'] <= min(r['events'], r['positives']), 'recall true events')
    equal(r['precision'], r['true_events']/r['events'], 'recall precision')
    equal(r['recall'], r['true_events']/r['positives'], 'recall recall')
    need(r['causal'] is True, 'recall causal record')


def check_recall_row(r, det, plan):
    check_recall_row_static(r, plan)
    retrieval_replay(r['seed'], det, plan, r)


def check_worker_row(r, plan):
    name = r['name']
    need(len(name) == 6 and name[0] in 'PWQDL' and name[1:].isdigit(), 'worker name')
    need(int(name[1:]) in plan['seeds'], 'worker seed')
    equal(r['allocated'], 0, 'worker cleanup')
    need(0 <= r['post_mib'] < 50, 'worker post mib')
    need(type(r['attempts']) is int and r['attempts'] >= 1, 'worker attempts')
    need(r['started'] < r['ended'], 'worker times')
    need(r['samples'] > 1, 'worker samples')
    need(0 < r['peak_board_mib'] <= 8192, 'worker board peak')
    need(r['seconds'] > 0 and r['energy_wh_run'] > 0, 'worker totals')
    need(0 <= r['active_wh'] <= r['energy_wh_run'], 'worker active energy')


def check_workers_serial(rows):
    ordered = sorted(rows, key=lambda r: r['started'])
    for a, b in zip(ordered, ordered[1:]):
        need(a['ended'] < b['started'], 'serial GPU')


def check_coverage(rows, key, expected, label):
    seen = set()
    for r in rows:
        k = key(r)
        need(k not in seen, 'duplicate ' + label + ' row')
        seen.add(k)
    equal(seen, expected, label + ' coverage')


def derive_pooled(decode_rows):
    out = []
    for b in BATCHES:
        for arm in ('A', 'C', 'C+G'):
            rows = [r for r in decode_rows if (r['batch'], r['arm']) == (b, arm)]
            if rows:
                out.append(pooled_decode(rows))
    return out


def registration(data):
    pin(data, PLAN_PIN)
    return check_plan(json.loads(data))


def check_plan(p):
    equal(p['study'], STUDY, 'study name')
    equal(p['seeds'], SEEDS, 'seeds')
    equal(p['batches'], BATCHES, 'batches')
    equal(p['arms'], ARMS, 'arms')
    equal(p['params'], dict.fromkeys(ARMS, 2240256), 'parameter count')
    equal(p['hops'], [1, 2, 3], 'hops')
    equal(p['distances'], [[4096, 4000], [8192, 8000]], 'distances')
    equal(p['probes'], 128, 'probes')
    equal(p['graph_steps'], 256, 'graph steps')
    equal(p['wiki_steps'], 128, 'wiki steps')
    equal(p['tokens_per_step'], 8192, 'tokens per step')
    need('RTX 3080' in p['device'], 'device record')
    need(isinstance(p['inherited'], dict) and p['inherited'], 'inherited pins')
    return p


def check_receipt():
    equal(Path('PREREGISTRATION.sha256').read_text(),
          PLAN_PIN + '  PREREGISTRATION.json\n', 'plan receipt')


def check_corpus(corpus, plan):
    equal(corpus, plan['expected_corpus'], 'offline corpus')


def check_seals(text):
    need(PLAN_PIN in text and RECORDED_SEAL in text, 'seal documentation')


def check_pooled(shipped, derived):
    equal(shipped, derived, 'pooled rows')


def check_prefixes(prefixes, plan):
    equal(set(prefixes), {str(s) for s in plan['seeds']}, 'prefix seeds')
    for s in plan['seeds']:
        entry = prefixes[str(s)]
        equal(set(entry), {str(b) for b in plan['batches']}, 'prefix batches')
        for b in plan['batches']:
            need(issha(entry[str(b)]), 'prefix digest')


def check_mutations(mut):
    need(set(mut) == {'cases', 'counts', 'killed', 'survivors'}, 'mutation fields')
    need(mut['survivors'] == [], 'mutation survivors')
    need(type(mut['killed']) is int and mut['killed'] >= 250, 'mutation kills')
    need(sum(mut['counts'].values()) == mut['killed'], 'mutation counts')
    need(len(mut['cases']) == mut['killed'], 'mutation cases')
    need(all(isinstance(k, str) and isinstance(v, str) for k, v in mut['cases'].items()),
         'mutation case format')
    equal(set(mut['counts']), {k.split('/')[0] for k in mut['cases']}, 'mutation families')


def check_r4():
    r4 = read('R4.json')
    need(r4.get('identical') is True, 'r4 identity')
    equal(set(r4['scripts']), {'verify_audit.py', 'mutations.py'}, 'r4 scripts')
    for script, info in r4['scripts'].items():
        runs = info['runs']
        equal([r['name'] for r in runs], R4_NAMES, 'r4 names ' + script)
        equal([r['flags'] for r in runs], R4_FLAGS, 'r4 flags ' + script)
        need(len({r['sha256'] for r in runs}) == 1, 'r4 stdout identity ' + script)
        for r in runs:
            fname = r['name']+'.stdout' if script == 'verify_audit.py' \
                else 'mutations_'+r['name']+'.stdout'
            path = Path('r4')/fname
            equal(sha(path), r['sha256'], 'r4 digest ' + fname)
            equal(path.stat().st_size, r['bytes'], 'r4 bytes ' + fname)


def check_manifest():
    seen = set()
    for line in Path('SHA256SUMS').read_text().splitlines():
        h, f = line.split('  ', 1)
        need(not Path(f).is_absolute() and '..' not in Path(f).parts and f not in seen,
             'manifest names')
        equal(sha(f), h, 'checksum ' + f)
        seen.add(f)
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    equal(seen, actual - {'SHA256SUMS'}, 'manifest coverage')


def source_check(data):
    tree = ast.parse(data)
    need(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), 'bare assert')
    need(b'/'+b'home/' not in data, 'host path')


def leak_scan():
    for f in sorted(ROOT.rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts or f.suffix == '.pyc':
            continue
        data = f.read_bytes()
        need(b'/'+b'home/' not in data, 'host path ' + f.name)
        if f.suffix == '.py':
            source_check(data)


def validate_tables(tables, plan, dets):
    seeds = plan['seeds']
    arms = {'P': {'A', 'C', 'R'}, 'W': {'A', 'C', 'C-ckpt'}, 'Q': {'A', 'C', 'H'}}
    steps = {'P': 512, 'W': 128, 'Q': 256}
    for r in tables['TRAIN']:
        check_train_row(r, arms, steps)
    check_coverage(tables['TRAIN'], lambda r: (r['task'], r['seed'], r['arm']),
                   {(t, s, a) for t in arms for s in seeds for a in arms[t]}, 'train')
    for r in tables['DECODE']:
        check_decode_row(r)
    check_coverage(tables['DECODE'], lambda r: (r['seed'], r['batch'], r['arm']),
                   {(s, b, a) for s in seeds for b in BATCHES for a in ('A', 'C', 'C+G')}, 'decode')
    for r in tables['DECODE_POOLED']:
        check_pooled_row(r)
    check_coverage(tables['DECODE_POOLED'], lambda r: (r['arm'], r['batch']),
                   {(a, b) for a in ('A', 'C', 'C+G') for b in BATCHES}, 'pooled')
    for r in tables['CAPACITY']:
        check_capacity_row(r)
    check_coverage(tables['CAPACITY'], lambda r: r['seed'], set(seeds), 'capacity')
    for r in tables['PHASE']:
        check_phase_row(r)
    check_coverage(tables['PHASE'], lambda r: r['seed'], set(seeds), 'phase')
    for r in tables['WIKITEXT']:
        check_wiki_row(r, dets[r['seed']])
    check_coverage(tables['WIKITEXT'], lambda r: r['seed'], set(seeds), 'wiki')
    for r in tables['RECALL']:
        check_recall_row(r, dets[r['seed']], plan)
    check_coverage(tables['RECALL'], lambda r: (r['seed'], r['T'], r['hops']),
                   {(s, t, h) for s in seeds for t, _ in plan['distances'] for h in plan['hops']},
                   'recall')
    for r in tables['WORKERS']:
        check_worker_row(r, plan)
    check_coverage(tables['WORKERS'], lambda r: r['name'],
                   {t+str(s) for t in 'PWQDL' for s in seeds}, 'worker')
    check_workers_serial(tables['WORKERS'])


def evaluate():
    plan = registration(raw('PREREGISTRATION.json'))
    check_receipt()
    if Path('REPORT.md').exists():
        check_seals(Path('REPORT.md').read_text())
    for k, h in plan['inherited'].items():
        equal(sha(k), h, 'inherited source pin ' + k)
    check_corpus(read('CORPUS.json'), plan)
    check_prefixes(read('PREFIXES.json'), plan)
    dets = {s: Replay(s) for s in plan['seeds']}
    tables = {name: load_table(name) for name in TABLES}
    validate_tables(tables, plan, dets)
    pooled = derive_pooled(tables['DECODE'])
    check_pooled(tables['DECODE_POOLED'], pooled)
    equal(Path('DECODE_POOLED.csv').read_bytes(), csv_text(pooled).encode(),
          'derived DECODE_POOLED')
    gates = decisions(plan, tables)
    equal(read('VERDICTS.json'), gates, 'gate recomputation')
    if Path('MUTATIONS.json').exists():
        check_mutations(read('MUTATIONS.json'))
    if Path('R4.json').exists():
        check_r4()
    if Path('SHA256SUMS').exists():
        check_manifest()
    leak_scan()
    return tables, gates


def main():
    tables, gates = evaluate()
    mut = read('MUTATIONS.json')
    print(json.dumps(dict(audit='PASS', plan_sha256=PLAN_PIN, recorded_seal=RECORDED_SEAL,
                          counts={k: len(v) for k, v in tables.items()},
                          gates=gates['gates'], kills=mut['killed'],
                          survivors=len(mut['survivors']), verdicts=sha('VERDICTS.json'),
                          mutations=sha('MUTATIONS.json')), sort_keys=True))


if __name__ == '__main__':
    main()
