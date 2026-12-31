"""Independent standard-library audit. No imports from training or analysis modules."""
import ast
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
PIN = 'e84129dc3db6277a406365633d4eb29ec2c422ab1b2a96b3e854f5a3541a7c9b'
SEEDS = (101, 202, 303)
LENGTHS = (16, 32, 64, 128)
NEEDLES = ('needle8192', 'needle16384', 'needle32768')
METHODS = ('fixed', 'linear', 'df')
WIDTHS = (256, 512, 1024)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-13)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate key')
    return obj


def finite(tree):
    if isinstance(tree, (list, dict)):
        for value in tree if isinstance(tree, list) else tree.values():
            finite(value)
    elif type(tree) is float:
        require(math.isfinite(tree), 'nonfinite')


def load(path):
    doc = json.loads(path.read_text(), object_pairs_hook=unique)
    finite(doc)
    return doc


def group_oracle(codes):
    # Convert row codes to ordinary integer matrices; use a dense product.
    def mat(row):
        return tuple(tuple((1 if x > 0 else -1) * int(abs(x) == i)
                           for i in range(1, 5)) for x in row)

    def dot(x, y):
        return sum(a*b for a, b in zip(x, y, strict=True))

    def mul(x, y):
        return tuple(tuple(dot(row, col) for col in zip(*y)) for row in x)

    generators = [mat(code) for code in codes]
    for code in codes:
        require(sorted(map(abs, code)) == [1, 2, 3, 4] and abs(code[3]) == 4, 'signed row')
        parity = sum(abs(a) > abs(b) for i, a in enumerate(code) for b in code[i+1:])
        require((-1)**parity * math.prod(code) == 24, 'orientation')
    require(mul(generators[0], generators[1]) != mul(generators[1], generators[0]), 'abelian')
    words = {mat([1, 2, 3, 4])}
    for _ in range(5):
        words = {mul(g, x) for x in words for g in generators}
    require(len(words) == 48, 'group order')
    vectors = [sum(m, ()) for m in generators]
    gram = tuple(tuple(dot(x, y) for x in vectors) for y in vectors)
    square = mul(gram, gram)
    require(len(gram) == 6 and all(square[i][j]-9*gram[i][j]+18*(i == j) == 0
                                  for i in range(6) for j in range(6)), 'rank six')
    require(sum(gram[i][i] for i in range(6)) == 24, 'Gram trace')


def expected_ids():
    a = {f'A-{s}-{i}' for s in SEEDS for i in range(4)}
    b = {f'B-{s}-{n}-{i}' for s in SEEDS for n in (2, 4) for i in (0, 2, 3)}
    c = {f'C-{s}-{w}-{m}' for s in SEEDS for w in WIDTHS for m in METHODS}
    return a | b | c


def check_plan():
    base = ROOT/'PREREGISTRATION.json'
    require(sha(base) == PIN and (ROOT/'PREREGISTRATION.sha256').read_text()
            == PIN+'  PREREGISTRATION.json\n', 'preregistration pin')
    plan = load(base)
    for name, digest in plan['files'].items():
        require(sha(ROOT/name) == digest, 'file changed '+name)
    require(len(plan['runs']) == 57 and {r['id'] for r in plan['runs']} == expected_ids(), 'trial grid')
    for f in ROOT.glob('*.py'):
        require(not any(isinstance(t, ast.Assert) for t in ast.walk(ast.parse(f.read_text()))), 'assertion')
    group_oracle(plan['B']['generators'])
    return plan


def telemetry(r):
    t = r['train_seconds']
    s = r['samples']
    require(0 < t and len(s) == r['nvml_samples'] and len(s) >= 2, 'sample count')
    require(s[0][0] == 0 and s[-1][0] == t, 'window')
    require(all(type(p) is int and 0 < p < 500000 and 0 < b <= r['nvml_peak_used_mib']*2**20
                for _, p, b in s), 'board sample')
    require(all(l[0] < h[0] for l, h in zip(s, s[1:])), 'sampling order')
    # Integral is exact over the binary64 times stored by the sampler.
    joules = sum((F(h[0])-F(l[0]))*(h[1]+l[1]) for l, h in zip(s, s[1:])) / 2000
    n = r['tokens']
    for key, value in (('nvml_avg_power_w', joules/F(t)), ('energy_wh_run', joules/3600),
                       ('energy_j_per_tok', joules/n), ('energy_tok_per_j', n/joules)):
        require(close(r[key], float(value)), key)


def check_row(spec, r):
    require(r['plan_sha256'] == PIN and all(r[k] == v for k, v in spec.items()), 'trial identity')
    require(type(r['steps']) is int and r['steps'] > 0 and 0 < r['peak_mib'] <= r['reserved_mib'], 'capacity')
    n = r['steps']
    if r['regime'] == 'A':
        require(r['seconds'] == 24 and n >= 50 and r['tokens'] == n*2048, 'byte count')
        require(len(r['births']) == (0 if r['arm'] == 0 else 2), 'birth count')
        require(0 < r['bpb'] and r['bpb2'] > 0 and 0 <= r['auroc'] <= 1
                and min(r['fp'],r['kick_ratio']) >= 0, 'A score')
        require(close(r['drift_bpb'], abs(r['bpb2']-r['bpb'])), 'drift')
        phase = r['phase_steps']
        require(len(phase) == len(r['fresh_lr_sums']) == 3 and sum(phase) == n
                and all(0 <= x <= .003001*k for x, k in zip(r['fresh_lr_sums'],phase)), 'exposure')
        for i, e in enumerate(r['births']):
            require([e['old'],e['new']] == [[48,64],[64,96]][i]
                    and (.30,.55)[i] <= e['fraction'] < (.55,1.)[i]
                    and e['step'] == sum(phase[:i+1]), 'birth timing')
            require(e['passive_grad'] > 0 and min(e['shock_bpb'],e['norm_error'],e['active_grad']) >= 0
                    and len(e['stiffness']) == 4 and all(0 <= x <= 1 for x in e['stiffness']), 'birth data')
    elif r['regime'] == 'B':
        require(r['seconds'] == 6 and r['tokens'] == 3072*n and r['eval_n'] == 4096, 'B counts')
        require(r['b_phi_last'] > 0 and r['b_phi_old'] > 0 and 0 <= r['b_stiffness'] <= 1, 'B exposure')
        if r['arm']:
            require(3 <= r['b_birth_s'] < 6 and 0 < r['b_pre_steps'] < n, 'B birth')
        else:
            require(r['b_birth_s'] == r['b_pre_steps'] == 0, 'B scratch')
        for l in LENGTHS:
            count = r[f'correct{l}']
            require(type(count) is int and 0 <= count <= 4096 and r[f'acc{l}'] == F(count,4096), 'B hits')
    else:
        require(r['seconds'] == 3 and n%4 == 0 and r['tokens'] == 512 + 768*n
                and r['recall_n'] == 128 and r['needle_n'] == 32, 'C counts')
        for k in ('recall',)+NEEDLES:
            count, total = r[k+'_hits'], 128 if k == 'recall' else 32
            require(type(count) is int and 0 <= count <= total and r[k] == F(count,total), 'C hits')
        require(0 < r['wd_q'] == r['ridge_lambda'] and 0 < r['df_eff'] < 64
                and 0 <= r['ridge_residual'] <= 1e-9, 'ridge fit')
        if r['method'] == 'df':
            require(abs(r['df_eff']-16) <= 1e-9, 'trace target')
        else:
            expected = F(1,25) * (F(r['width'], 256) if r['method'] == 'linear' else 1)
            require(F(str(r['wd_q'])) == expected, 'width penalty')
    telemetry(r)


def read_silicon(plan, rows):
    meta = load(OUT/'device.json')
    clean = load(OUT/'teardown.json')
    done = load(OUT/'STAGE1_VERDICT.json')
    require(meta['plan_sha256'] == clean['plan_sha256'] == done['plan_sha256'] == PIN
            and 'RTX 3080' in meta['device'] and meta['fraction'] == .7, 'device')
    start = meta['start_unix']
    require(datetime.fromisoformat(plan['registered']).timestamp() < start, 'chronology')
    for r in rows:
        require(r['end_unix']-start >= r['train_seconds']-.005, 'overlap')
        start = r['end_unix']
    require(done['completed'] == 57 and sum(r['train_seconds'] for r in rows)
            <= done['elapsed'] <= clean['elapsed'], 'completion')
    fields = {k: int((OUT/(k+'.txt')).read_text()) for k in ['guard_exit','pre_mib','post_mib']}
    return meta | clean | fields


def audit_gates(index, system, parity):
    require(set(index) == expected_ids(), 'missing run')
    births = [e for r in index.values() for e in r.get('births', [])]
    one = len(births) == 18 and all(F(str(e['shock_bpb'])) < F(1,100000)
                   and F(str(e['norm_error'])) <= F(1,100000)
                   and F(e['active_grad'])/F(e['passive_grad']) > 10 for e in births)

    def total(pattern, key):
        return sum(F(str(index[pattern.format(s)][key])) for s in SEEDS)

    pairs = all(index[f'A-{s}-3']['bpb'] < index[f'A-{s}-2']['bpb'] for s in SEEDS)
    x, y, z = [total('A-{}-'+i, 'bpb') for i in '023']
    alternative = (y > x and 5*(y-z) >= 4*(y-x)
                   and total('A-{}-3','drift_bpb') < total('A-{}-0','drift_bpb')
                   and total('A-{}-3','auroc') > total('A-{}-0','auroc'))
    two = pairs and (z <= x or alternative)
    three = (20*total('B-{}-4-3', 'correct32') >= 19*3*4096
             and 2*total('B-{}-4-2', 'correct32') < 3*4096
             and 5*total('B-{}-2-3', 'correct32') < 2*3*4096)
    four = False
    for m in ('linear', 'df'):
        pattern = 'C-{}-1024-'+m
        hits = total(pattern, 'recall_hits')
        if (10*hits >= 9*3*128 and 20*(hits-total('C-{}-1024-fixed','recall_hits')) >= 3*3*128
                and all(total(pattern,k+'_hits') == 3*32 for k in NEEDLES)):
            four = True
    five = (parity and system['ooms'] == system['allocated_bytes'] == system['guard_exit'] == 0
            and 0 <= system['post_mib'] < 50 and system['elapsed'] <= 900
            and all(r['seconds'] <= r['train_seconds'] <= 1.01*r['seconds']
                    and r['nvml_samples'] >= 2*r['train_seconds'] and r['nvml_avg_power_w'] > 0
                    and max(r['peak_mib'],r['reserved_mib'],r['nvml_peak_used_mib']) < 5632
                    for r in index.values()))
    return {f'gate_{i}': ('PASS' if flag else 'KILL')
            for i, flag in enumerate((one,two,three,four,five), 1)}


def check_mutations(plan, index, system):
    rejected = []
    def reject(tag, operation):
        try:
            operation()
        except ValueError as e:
            require(str(e) == tag, 'unexpected rejection '+str(e))
            rejected.append(tag)
        else:
            raise RuntimeError('accepted mutation '+tag)

    specs = {s['id']:s for s in plan['runs']}
    first = index['A-101-0']
    for row, tag, patch in (
        (first, 'trial identity', {'seed':303}),
        (first, 'byte count', {'tokens':first['tokens']+1}),
        (first, 'sample count', {'samples':first['samples'][1:]}),
        (first, 'board sample', {'samples':[[0,0,100]]+first['samples'][1:]}),
        (first, 'sampling order', {'samples':first['samples'][:2]+first['samples'][1:2]+first['samples'][3:]}),
        (first, 'energy_wh_run', {'energy_wh_run':0.}),
        (first, 'energy_tok_per_j', {'energy_tok_per_j':first['energy_tok_per_j']*1.03}),
        (index['A-101-3'], 'birth count', {'births':[]}),
        (index['B-101-4-3'], 'B hits', {'correct32':4097}),
        (index['C-101-1024-df'], 'trace target', {'df_eff':15}),
        (index['C-101-1024-linear'], 'width penalty', {'wd_q':.04, 'ridge_lambda':.04}),
        (index['C-101-1024-fixed'], 'C hits', {'needle8192_hits':-1})):
        reject(tag, lambda: check_row(specs[row['id']], row | patch))
    reject('missing run', lambda: audit_gates(dict(list(index.items())[1:]), system, True))
    reject('duplicate key', lambda: unique([('x',1),('x',2)]))
    reject('nonfinite', lambda: finite({'recall':float('nan')}))
    for patch in ({'allocated_bytes':1}, {'ooms':1}, {'post_mib':50}, {'elapsed':901}):
        require(audit_gates(index, system | patch, True)['gate_5'] == 'KILL', 'hygiene boundary')
    edited = dict(index)
    edited[first['id']] = first | {'peak_mib':5632}
    require(audit_gates(edited, system, True)['gate_5'] == 'KILL', 'VRAM boundary')
    a = index['A-101-3']
    for patch in ({'shock_bpb':1e-5}, {'active_grad':10., 'passive_grad':1.}):
        edited[a['id']] = a | {'births':[a['births'][0] | patch, a['births'][1]]}
        require(audit_gates(edited, system, True)['gate_1'] == 'KILL', 'birth boundary')
    print(f'PASS  {len(rejected)} adversarial rejections and 7 failure-boundary checks')


def gate_tests(index, system):
    """Decision-function fixtures in memory only. No synthetic observation is saved."""
    test = {k:dict(v) for k, v in index.items()}

    def gate(i, expected):
        require(audit_gates(test, system, True)[f'gate_{i}'] == expected, 'gate arithmetic')

    for s in SEEDS:
        test[f'A-{s}-0'].update(bpb=1, auroc=.8, drift_bpb=.05)
        test[f'A-{s}-2'].update(bpb=2)
        test[f'A-{s}-3'].update(bpb=1.20, auroc=.9, drift_bpb=.04)
        test[f'B-{s}-4-3'].update(correct32=3892)
        test[f'B-{s}-4-2'].update(correct32=2047)
        test[f'B-{s}-2-3'].update(correct32=1638)
        for m, hits in zip(METHODS, (96,116,80)):
            test[f'C-{s}-1024-{m}'].update(recall_hits=hits, **{k+'_hits':32 for k in NEEDLES})
    gate(2,'PASS')
    test['A-101-3']['bpb'] = 1.2001
    gate(2,'KILL')
    test['A-101-3']['bpb'] = .50
    gate(2,'PASS')
    test['A-101-2']['bpb'] = .50
    gate(2,'KILL')
    gate(3,'PASS')
    test['B-101-4-2']['correct32'] += 3
    gate(3,'KILL')
    gate(4,'PASS')
    test['C-101-1024-linear']['needle32768_hits'] -= 1
    gate(4,'KILL')
    print('PASS  8 additional threshold fixtures for gates 2 through 4')


def check_csv(name, runs, allowed=None):
    with (OUT/name).open(newline='') as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        cols = reader.fieldnames
    target = allowed if allowed is not None else set().union(*runs)
    require(len(rows) == len(runs) and set(cols) == target and len(cols) == len(target), 'CSV structure')
    for line, actual in zip(rows, runs):
        for k in cols:
            v = actual.get(k, '')
            require((json.loads(line[k]) == v if isinstance(v, list) else str(v) == line[k]), 'CSV '+k)


def check_summary(rows, system, verdicts):
    doc = load(OUT/'summary.json')
    runs = [{k:v for k,v in r.items() if k != 'samples'} for r in rows]
    require(doc['plan_sha256'] == PIN and doc['runs'] == runs, 'raw projection')
    require(doc['verdicts'] == verdicts, 'gate disagreement')
    meta = doc['silicon']
    require(all(meta[k] == v for k,v in system.items()), 'system projection')
    for k in ['peak_mib','reserved_mib','nvml_peak_used_mib']:
        require(meta[k] == max(r[k] for r in runs), 'peak')
    for k, source in [('wh','energy_wh_run'),('timed_seconds','train_seconds'),('nvml_samples','nvml_samples')]:
        require(close(meta[k],math.fsum(r[source] for r in runs)), 'total')
    require(close(meta['overshoot_max'], max(r['train_seconds']/r['seconds']-1 for r in runs)), 'overshoot')
    for letter, count in zip('ABC',(4,6,9)):
        require(len(doc[letter]) == count, 'group count')
        for label, averages in doc[letter].items():
            group = [r for r in runs if r['regime'] == letter
                     and ':'.join(r['id'].split('-')[2:]) == label]
            require(len(group) == 3, 'aggregate count')
            for key, value in averages.items():
                require(close(value, float(sum(F(r[key]) for r in group)/3)), 'aggregate '+key)
    diag = doc['details']
    events = [event for r in runs for event in r.get('births', [])]
    require(diag['max_shock_bpb'] == max(e['shock_bpb'] for e in events)
            and diag['max_norm_error'] == max(e['norm_error'] for e in events)
            and close(diag['min_wake_ratio'],min(e['active_grad']/e['passive_grad'] for e in events)), 'gate_1 detail')
    x, y, z = [doc['A'][k]['bpb'] for k in '023']
    require(close(diag['gap'], y-x) and (close(diag['closure'],(y-z)/(y-x)) if y>x
            else diag['closure'] is None), 'closure')
    require(diag['direct'] == (z<=x) and diag['strict'] == (z<x), 'direct')
    old, new = doc['A']['0'], doc['A']['3']
    require(diag['fallback'] == (y > x and (y-z)/(y-x) >= .8
            and new['drift_bpb'] < old['drift_bpb'] and new['auroc'] > old['auroc']), 'fallback')
    by_id = {r['id']:r for r in runs}
    require(diag['wins'] == sum(by_id[f'A-{s}-3']['bpb'] < by_id[f'A-{s}-2']['bpb'] for s in SEEDS), 'wins')
    for m, cand in diag['candidates'].items():
        group = doc['C']['1024:'+m]
        require(close(cand['gain'],group['recall']-doc['C']['1024:fixed']['recall'])
                and cand['qualifies'] == (cand['gain'] >= .15 and group['recall'] >= .9
                and all(group[k] == 1 for k in NEEDLES)), 'candidate detail')
    check_csv('arms.csv',[r for r in runs if r['regime'] != 'C'])
    check_csv('wmem_scaling.csv',[r for r in runs if r['regime'] == 'C'])
    check_csv('nvml_energy.csv',runs,set(('id regime seed arm added width method seconds train_seconds '
            'steps tokens nvml_samples nvml_avg_power_w energy_j_per_tok energy_tok_per_j energy_wh_run '
            'peak_mib reserved_mib nvml_peak_used_mib remaining_bytes').split()))


def main():
    raw_mode = sys.argv[1:] == ['--raw-only']
    require(raw_mode or not sys.argv[1:], 'arguments')
    plan = check_plan()
    require(set(p.stem for p in (OUT/'raw').glob('*.json')) == expected_ids(), 'raw file set')
    rows = []
    for spec in plan['runs']:
        r = load(OUT/'raw'/(spec['id']+'.json'))
        check_row(spec, r)
        rows.append(r)
    idx = {r['id']:r for r in rows}
    system = read_silicon(plan, rows)
    print('PASS  sealed inputs, 57 trials, group product oracle, trace targets and NVML integrals')
    check_mutations(plan, idx, system)
    gate_tests(idx, system)
    if raw_mode:
        print('PASS  raw audit complete')
    else:
        receipt = (OUT/'validation_r4.txt').read_text()
        require(receipt.startswith('Raw verification\n') and receipt.endswith('R4 PASS\n')
                and all(sha(ROOT/f) in receipt for f in ['verify_study_exact.py','verify_exact_math.py'])
                and receipt.count('identical stdout and empty stderr') == 2, 'R4 raw receipt')
        verdicts = audit_gates(idx, system, True)
        check_summary(rows, system, verdicts)
        print('PASS  three CSV projections, summary and independent gate decisions')
        print(' '.join(k+'='+v for k,v in verdicts.items()))


if __name__ == '__main__':
    main()
