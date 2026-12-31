"""Score frozen Law S2. Usage: validate.py FIT_BINARY   (writes results_v21.json, predictions_v21.csv, programs_from_tapes.csv)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import csv
import hashlib
import json
import random
from collections import defaultdict
from fractions import Fraction as F
from statistics import median
from common import HERE, U, need, program, rows, tapes, verify_inputs
from fit_train import engine, fit
from law_s2 import law_s2


def pct(x):
    return f'{float(100 * x):.3f}'


def reversals(xs, pred):
    cells, strict, bad = defaultdict(list), 0, []
    for r in xs:
        cells[r['n'], r['b']].append(r)
    for cell, c in sorted(cells.items()):
        for a in c:
            for b in c:
                if pred[a['kernel']] < pred[b['kernel']]:
                    strict += 1
                    if 100 * a['measured'] > 103 * b['measured']:
                        bad.append(f"N={cell[0]} B={cell[1]} {a['order']}{a['param']}<{b['order']}{b['param']} by {pct(F(a['measured'], b['measured']) - 1)}%")
    return strict, bad


def main():
    verify_inputs()
    fz = json.loads((HERE / 'frozen_s2.json').read_text())
    for name, dig in fz['sha256'].items():
        need(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == dig, 'frozen file changed ' + name)
    need(hashlib.sha256((HERE / 'frozen_s2.json').read_bytes()).hexdigest() in (HERE / 'PREREGISTRATION_V21.md').read_text(), 'prereg does not pin the fit')
    T, R = tapes(), rows({'T36', 'H', 'F', 'D64', 'W', 'W64'})
    need(len(R) == 1518, 'row count')
    used = {r['kernel'] for r in R if r['split'] in ('T36', 'D64')}
    hk = {r['kernel'] for r in R if r['split'] == 'H'}
    need(not used & hk, 'split leak')
    W = [r for r in R if r['split'] == 'W' and r['kernel'] not in used | hk]
    sets = {'T36': [r for r in R if r['split'] == 'T36'], 'H': [r for r in R if r['split'] == 'H'],
            'F': [r for r in R if r['split'] == 'F' and r['n'] not in (1, 16, 64) and r['kernel'] not in used], 'W': W,
            'W_batched': [r for r in W if r['order'] == 'batched'], 'W_other': [r for r in W if r['order'] != 'batched']}
    need((len(sets['H']), len(W)) == (186, 843), 'gate set sizes')
    ks = sorted(T)
    th = {tag: tuple(fz[tag]['theta_eighths']) for tag in ('primary', 'secondary')}
    pred = {tag: {k: law_s2(T[k], th[tag]) for k in ks} for tag in th}
    for tag, cc in zip(th, engine(sys.argv[1], {'A': [(T[k], 1) for k in ks]}, ['eval A ' + ' '.join(map(str, th[t])) for t in th])):
        need([pred[tag][k] for k in ks] == list(map(int, cc)), 'python and C++ laws differ')
    pred['v2_law_S'] = {r['kernel']: F(r['v2']) * U for r in R}
    print(f'python and C++ laws agree exactly on {len(ks)} kernels x {len(th)} parameter sets')
    out = {}
    for tag, p in pred.items():
        for name, xs in sets.items():
            e = sorted(abs(F(p[r['kernel']]) / (U * r['measured']) - 1) for r in xs)
            strict, bad = reversals(xs, p)
            w = max(xs, key=lambda r: abs(F(p[r['kernel']]) / (U * r['measured']) - 1))
            o = out[f'{tag}/{name}'] = dict(n=len(xs), median_pct=pct(median(e)), p90_pct=pct(e[(90 * len(e) + 99) // 100 - 1]), max_pct=pct(e[-1]),
                                            reversals=len(bad), strict_pairs=strict, reversed_pairs=bad,
                                            worst=f"N={w['n']} B={w['b']} {w['order']}{w['param']} {pct(F(p[w['kernel']]) / (U * w['measured']) - 1)}%")
            print(f"{tag:10s} {name:10s} n={o['n']:4d} median={o['median_pct']} p90={o['p90_pct']} max={o['max_pct']} rev={len(bad)}/{strict} worst {o['worst']}")
            for x in bad[:4]:
                print('    reversal', x)
    for tag in th:
        g = {k: out[f'{tag}/{k}'] for k in ('H', 'W', 'W_batched')}
        out[tag + '/gates'] = dict(G1=float(g['H']['median_pct']) < 2, G2=g['H']['reversals'] == 0,
                                   G3=float(g['W']['median_pct']) < 2 and g['W']['reversals'] == 0, G3b=float(g['W_batched']['median_pct']) < 2)
        print('GATES', tag, out[tag + '/gates'])
    for n in (96, 120):
        a, b = (next(r for r in sets['H'] if (r['n'], r['b'], r['order'], r['param']) == (n, 6, 'lag', d)) for d in (5, 6))
        out[f'lag5_vs_lag6/N{n}'] = {tag: pct(F(pred[tag][a['kernel']]) / pred[tag][b['kernel']] - 1) for tag in pred} | {'measured': pct(F(a['measured'], b['measured']) - 1)}
        print(f'lag5 slower than lag6 at N={n} B=6, percent:', out[f'lag5_vs_lag6/N{n}'])
    # Permutation nulls on H, primary law, as in v2.
    rng, H = random.Random(20261226), sets['H']
    base = median(abs(pred['primary'][r['kernel']] / U / r['measured'] - 1) for r in H)
    for label, key in (('within_N', lambda r: r['n']), ('within_N_B', lambda r: (r['n'], r['b']))):
        groups, vals = defaultdict(list), []
        for r in H:
            groups[key(r)].append((pred['primary'][r['kernel']] / U, r['measured']))
        for _ in range(2000):
            e = []
            for g in groups.values():
                t = [x[1] for x in g]
                rng.shuffle(t)
                e.extend(abs(a[0] / b - 1) for a, b in zip(g, t))
            vals.append(median(e))
        out['null/' + label] = dict(best_of_2000_pct=f'{100 * min(vals):.3f}', p=f'{(sum(v <= base for v in vals) + 1) / 2001:.6f}')
        print('null', label, out['null/' + label])
    # Leave one N out over the 222 static probes. Same start grid as the freeze.
    static = {r['kernel']: r for r in R if r['arm'] == 'static'}
    byn = defaultdict(list)
    for k, r in sorted(static.items()):
        byn[r['n']].append((T[k], r['measured']))
    alls = []
    for n in sorted(byn):
        q, _, _ = fit(sys.argv[1], {f'N{m}': d for m, d in byn.items()}, ','.join(f'N{m}' for m in sorted(byn) if m != n), '011010', [th['primary']])
        e = [abs(law_s2(T[r['kernel']], q) / U / r['measured'] - 1) for r in R if r['arm'] == 'static' and r['n'] == n]
        alls += e
        out[f'lono/{n}'] = dict(theta_eighths=q, median_pct=f'{100 * median(e):.3f}', max_pct=f'{100 * max(e):.3f}')
        print('leave out N =', n, out[f'lono/{n}'])
    out['lono/all'] = dict(median_pct=f'{100 * median(alls):.3f}', max_pct=f'{100 * max(alls):.3f}', probes=len(alls))
    print('leave one N out', out['lono/all'])
    (HERE / 'results_v21.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    with (HERE / 'predictions_v21.csv').open('w', newline='') as fh:
        wr = csv.writer(fh, lineterminator='\n')
        wr.writerow('split arm id n b order param kernel measured S2_primary S2_secondary'.split())
        for r in R:
            wr.writerow([r[c] for c in 'split arm id n b order param kernel measured'.split()] + [f"{pred[t][r['kernel']] / U:.3f}" for t in th])
    with (HERE / 'programs_from_tapes.csv').open('w', newline='') as fh:
        wr = csv.writer(fh, lineterminator='\n')
        wr.writerow('id arm n b order param read_bytes sink_bytes kernel measured program waits merged'.split())
        for r in R:
            o, w, m, g, s = program(T[r['kernel']], r['n'])
            wr.writerow([r['id'], r['arm'], r['n'], r['b'], r['order'], r['param'], g, s, r['kernel'], r['measured'], o, w, m])


if __name__ == '__main__':
    main()
