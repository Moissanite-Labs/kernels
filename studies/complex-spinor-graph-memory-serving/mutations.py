"""In-memory negative controls against the shipped offline predicates.

Self-contained on CPU: every family attacks the predicates that verify the
shipped bundle (CSV tables, gate verdicts, detector and graph replays,
telemetry arithmetic, registration, sources). Raw worker outputs, power
traces and model weights are not part of this bundle, so the families act
on the shipped tables and the recomputed CPU replays instead. The report is
deterministic and independent of optional files, so it reproduces byte for
byte in any copy of the bundle.
"""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_audit as audit
from replay import Invalid, need, equal
from metrics import (train_win, decode_win, wiki_win, phase_win, graph_win,
                     first_suffix)


def boolean_paths(node, path=()):
    if type(node) is bool:
        yield path
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from boolean_paths(v, path+(k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from boolean_paths(v, path+(i,))


def exercise():
    tables, gates = audit.evaluate()
    plan = audit.PLAN
    dets = {s: audit.Replay(s) for s in plan['seeds']}
    killed = {}
    survivors = []

    def attack(kind, label, validator, *args):
        key = kind+'/'+label
        need(key not in killed and key not in survivors, 'duplicate mutation')
        try:
            validator(*args)
        except Invalid as err:
            killed[key] = str(err)
        else:
            survivors.append(key)

    def flip(label, fn, control, mutated):
        original = fn(*control)
        attack('gate_decision', label, equal, fn(*mutated), original, 'changed decision')

    def bump(value):
        return value+1 if type(value) is int else math.nextafter(value, math.inf)

    # CSV cell mutations against the row predicates.
    arms = {'P': {'A', 'C', 'R'}, 'W': {'A', 'C', 'C-ckpt'}, 'Q': {'A', 'C', 'H'}}
    steps = {'P': 512, 'W': 128, 'Q': 256}
    for i, r in enumerate(tables['TRAIN']):
        for field in ('tokens', 'joules', 'energy_tok_per_j'):
            mutant = dict(r)
            mutant[field] = bump(r[field])
            attack('csv', f'TRAIN.{i}.{field}', audit.check_train_row, mutant, arms, steps)
    for i, r in enumerate(tables['DECODE']):
        for field in ('recurrent_or_kv_bytes', 'ms_tok', 'energy_tok_per_j'):
            mutant = dict(r)
            mutant[field] = bump(r[field])
            attack('csv', f'DECODE.{i}.{field}', audit.check_decode_row, mutant)
    for i, r in enumerate(tables['DECODE_POOLED']):
        for field in ('ms_tok', 'ms_batch'):
            mutant = dict(r)
            mutant[field] = bump(r[field])
            attack('csv', f'DECODE_POOLED.{i}.{field}', audit.check_pooled_row, mutant)
    for i, r in enumerate(tables['CAPACITY']):
        mutant = dict(r)
        mutant['first_oom'] = r['first_oom']+1
        attack('csv', f'CAPACITY.{i}.first_oom', audit.check_capacity_row, mutant)
        mutant = dict(r)
        mutant['stage'] = 'invalid'
        attack('csv', f'CAPACITY.{i}.stage', audit.check_capacity_row, mutant)
    for i, r in enumerate(tables['PHASE']):
        mutant = dict(r)
        mutant['C+G'] = r['C+G']+1
        attack('csv', f'PHASE.{i}.C+G', audit.check_phase_row, mutant)
        mutant = dict(r)
        mutant['A'] = 257
        attack('csv', f'PHASE.{i}.A', audit.check_phase_row, mutant)
    for i, r in enumerate(tables['WIKITEXT']):
        for field, value in (('delta', bump(r['delta'])), ('ckpt_identical', False), ('A', 0.0)):
            mutant = dict(r)
            mutant[field] = value
            attack('csv', f'WIKITEXT.{i}.{field}', audit.check_wiki_row_static, mutant)
    for i, r in enumerate(tables['RECALL']):
        for field, value in (('precision', bump(r['precision'])), ('causal', False),
                             ('G-off', r['G-off']+1)):
            mutant = dict(r)
            mutant[field] = value
            attack('csv', f'RECALL.{i}.{field}', audit.check_recall_row_static, mutant, plan)
    for i, r in enumerate(tables['WORKERS']):
        for field, value in (('allocated', 1), ('post_mib', 50), ('attempts', 0)):
            mutant = dict(r)
            mutant[field] = value
            attack('csv', f'WORKERS.{i}.{field}', audit.check_worker_row, mutant, plan)

    # Gate verdict mutations: every recorded decision must be load bearing.
    def verdict_check(mutant):
        equal(audit.read('VERDICTS.json'), mutant, 'gate recomputation')

    for path in boolean_paths(gates):
        mutant = deepcopy(gates)
        node = mutant
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = not node[path[-1]]
        attack('verdict', '.'.join(map(str, path)), verdict_check, mutant)
    for arm in ('C', 'C+G'):
        for k in ('speed', 'peak', 'energy', 'all'):
            mutant = deepcopy(gates)
            value = mutant['suffix'][arm][k]
            mutant['suffix'][arm][k] = None if value is not None else 1
            attack('verdict', f'suffix.{arm}.{k}', verdict_check, mutant)
    for i in range(len(gates['pooled'])):
        mutant = deepcopy(gates)
        mutant['pooled'][i]['C+G'] += 1
        attack('verdict', f'pooled.{i}.C+G', verdict_check, mutant)
    for i in range(len(gates['capacity'])):
        mutant = deepcopy(gates)
        row = mutant['capacity'][i]
        row['ok_peak_mib'] = math.nextafter(row['ok_peak_mib'], math.inf)
        attack('verdict', f'capacity.{i}', verdict_check, mutant)

    # Decision boundary fixtures against the shipped win predicates.
    a = dict(ms_step=32, peak_mib=340, energy_tok_per_j=3500)
    b = dict(ms_step=31, peak_mib=339, energy_tok_per_j=3501)
    need(train_win(a, b), 'training control')
    for field, value in [('ms_step', 32), ('peak_mib', 339.5), ('energy_tok_per_j', 3500)]:
        flip('train/'+field, train_win, (a, b), (a, {**b, field: value}))
    flip('train/paired_peak', train_win, (a, b), ({**a, 'peak_mib': 339}, b))
    for i in range(6):
        wins = {k: k >= i for k in range(6)}
        equal(first_suffix(wins), i, 'suffix control')
        for k in range(i, 6):
            flip(f'suffix/{i}/{k}', first_suffix, (wins,), ({**wins, k: False},))
    a = dict(ms_tok=3, peak_mib=90, energy_tok_per_j=50)
    b = dict(ms_tok=2, peak_mib=80, energy_tok_per_j=60)
    for key in a:
        flip('decode/'+key, decode_win, (a, b), (a, {**b, key: a[key]}))
    for h in (1, 2, 3):
        row = {'hops': h, 'C+G': 90, 'C+G_scrambled': 5, 'n': 100, 'causal': True}
        need(graph_win(row), 'graph boundary')
        for field, val in [('C+G_scrambled', 6), ('causal', False)]+([('C+G', 89)] if h < 3 else []):
            flip(f'graph/{h}/{field}', graph_win, (row,), ({**row, field: val},))
    row = {'A': 2.4, 'C': 2., 'C+G': 2.005}
    need(wiki_win(row), 'wiki boundary')
    for k, v in [('C+G', 2.005001), ('A', 2.005)]:
        flip('wiki/'+k, wiki_win, (row,), ({**row, k: v},))
    row = {'C': 200, 'A': 0, 'R': 100, 'C+G': 200}
    need(phase_win(row), 'phase boundary')
    for k, v in [('C+G', 199), ('A', 200), ('R', 200)]:
        flip('phase/'+k, phase_win, (row,), ({**row, k: v},))

    # Replay mutations: recorded totals must match the recomputed CPU replays.
    for r in tables['WIKITEXT']:
        for field in ('writes', 'queries', 'hits'):
            mutant = dict(r)
            mutant[field] = r[field]+1
            attack('wiki_replay', f"{r['seed']}.{field}", audit.check_wiki_row, mutant,
                   dets[r['seed']])
    for r in tables['RECALL']:
        step = 1 if r['null_hits'] < r['n'] else -1
        mutant = dict(r)
        mutant['null_hits'] = r['null_hits']+step
        attack('graph_replay', f"{r['seed']}.{r['T']}.{r['hops']}.null",
               audit.check_recall_row, mutant, dets[r['seed']], plan)

    # Worker ledger mutations.
    rows = [dict(r) for r in tables['WORKERS']]
    rows[1]['started'] = rows[0]['started']
    attack('worker', 'serial.overlap', audit.check_workers_serial, rows)
    rows = [dict(r) for r in tables['WORKERS']]
    rows[0]['ended'] = rows[-1]['ended']
    attack('worker', 'serial.span', audit.check_workers_serial, rows)

    # Source mutations: bare asserts and host paths must be rejected.
    for f in sorted(audit.ROOT.glob('*.py')):
        data = f.read_bytes()
        audit.source_check(data)
        attack('source', f.name+'.assert', audit.source_check, data+b'\nassert False\n')
        attack('source', f.name+'.path', audit.source_check,
               data+b'\n# '+b'/ho'+b'me/x/\n')

    # Registration mutations beyond the pin, plus pin digest mutations.
    plan_bytes = audit.raw('PREREGISTRATION.json')
    audit.registration(plan_bytes)
    base = json.loads(plan_bytes)
    for label, mutate in [
            ('seeds', lambda p: p.update(seeds=[24017, 24043, 24090])),
            ('batches', lambda p: p.update(batches=[1, 8, 16, 32, 64, 256])),
            ('params', lambda p: p['params'].update(A=2240257)),
            ('study', lambda p: p.update(study='changed')),
            ('distances', lambda p: p.update(distances=[[4096, 4001], [8192, 8000]])),
            ('probes', lambda p: p.update(probes=129)),
            ('arms', lambda p: p.update(arms=['A', 'C', 'R'])),
            ('device', lambda p: p.update(device='one GPU'))]:
        mutant = deepcopy(base)
        mutate(mutant)
        attack('plan', label, audit.check_plan, mutant)
    for i in (0, 9, 32, 63):
        code = list(audit.PLAN_PIN)
        code[i] = '0' if code[i] != '0' else '1'
        attack('hash', str(i), audit.pin, plan_bytes, ''.join(code))

    # Seal documentation, prefix record, corpus record and report shape.
    attack('seals', 'missing', audit.check_seals, 'no recorded pins in this text')
    attack('seals', 'partial', audit.check_seals, audit.PLAN_PIN)
    prefixes = audit.read('PREFIXES.json')
    audit.check_prefixes(prefixes, plan)
    mutant = deepcopy(prefixes)
    mutant['24017']['1'] = '0'*63
    attack('prefix', 'digest', audit.check_prefixes, mutant, plan)
    mutant = deepcopy(prefixes)
    del mutant['24017']['128']
    attack('prefix', 'batch', audit.check_prefixes, mutant, plan)
    mutant = deepcopy(prefixes)
    mutant['99999'] = {}
    attack('prefix', 'seed', audit.check_prefixes, mutant, plan)
    corpus = audit.read('CORPUS.json')
    audit.check_corpus(corpus, plan)
    mutant = deepcopy(corpus)
    mutant['sizes']['test'] += 1
    attack('corpus', 'size', audit.check_corpus, mutant, plan)
    mutant = deepcopy(corpus)
    key = sorted(mutant['windows'])[0]
    mutant['windows'][key]['test'] = '0'*64
    attack('corpus', 'window', audit.check_corpus, mutant, plan)
    synth = dict(cases={f'fam/{i}': 'reason' for i in range(250)},
                 counts={'fam': 250}, killed=250, survivors=[])
    audit.check_mutations(synth)
    mutant = deepcopy(synth)
    mutant['killed'] = 249
    attack('report', 'kills', audit.check_mutations, mutant)
    mutant = deepcopy(synth)
    mutant['survivors'] = ['fam/0']
    attack('report', 'survivors', audit.check_mutations, mutant)
    mutant = deepcopy(synth)
    mutant['counts'] = {'fam': 249}
    attack('report', 'counts', audit.check_mutations, mutant)

    # Derived pooled table mutations.
    derived = audit.derive_pooled(tables['DECODE'])
    audit.check_pooled(tables['DECODE_POOLED'], derived)
    for i, r in enumerate(tables['DECODE_POOLED']):
        mutant = [dict(x) for x in tables['DECODE_POOLED']]
        mutant[i]['tok_s'] = math.nextafter(r['tok_s'], math.inf)
        attack('pooled', f'{i}.tok_s', audit.check_pooled, mutant, derived)

    counts = dict(Counter(k.split('/')[0] for k in killed))
    return dict(counts=counts, killed=len(killed), survivors=survivors, cases=killed)


def main():
    report = exercise()
    need(not report['survivors'] and report['killed'] >= 250, 'mutation gate')
    text = json.dumps(report, indent=2, sort_keys=True)+'\n'
    path = Path('MUTATIONS.json')
    if path.exists():
        need(path.read_text() == text, 'mutation report reproduction')
    else:
        path.write_text(text)
    print(json.dumps(dict(killed=report['killed'], survivors=len(report['survivors']),
                          families=report['counts']), sort_keys=True))


if __name__ == '__main__':
    main()
