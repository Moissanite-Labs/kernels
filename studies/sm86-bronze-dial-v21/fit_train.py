"""Freeze Law S2. Reads training rows only. Usage: fit_train.py FIT_BINARY   (writes frozen_s2.json)

primary   occ and gap are pinned to widths (512 B at 128 B/clk, 512 B at 32 B/clk). lds, lat, pd fitted on the 36 rows.
secondary primary frozen, plus one constant w fitted on v2's N=64 depth arm, full-drain rows with 2 KiB tiles. That arm is in no gate.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hashlib
import json
import subprocess
import tempfile
from common import HERE, U, need, program, rows, tapes, verify_inputs
from law_s2 import law_s2

STARTS = [(32, l, a, 128, p, 0) for l in (160, 240) for a in (1920, 2016, 2100) for p in (8, 16, 32)]


def engine(binary, sets, jobs):
    """sets: {name: [(tape, measured)]}; jobs: 'FREE names theta'. Returns the split output lines."""
    with tempfile.NamedTemporaryFile('w', suffix='.txt') as fh:
        for name, data in sets.items():
            for t, m in data:
                fh.write(f'{name} {m} {len(t)} ' + ' '.join(' '.join(map(str, x)) for x in t) + '\n')
        fh.flush()
        p = subprocess.run([binary, fh.name], input='\n'.join(jobs) + '\n', capture_output=True, text=True, check=True)
    out = [x.split() for x in p.stdout.splitlines()]
    need(len(out) == len(jobs), 'engine output')
    return out


def fit(binary, sets, names, free, starts):
    res = engine(binary, sets, [f'{free} {names} ' + ' '.join(map(str, s)) for s in starts])
    v, th = min((float(r[-1]), tuple(map(int, r[:-1]))) for r in res)
    return th, v, sum(tuple(map(int, r[:-1])) == th for r in res)


def loss(data, theta):
    s = 0.0
    for t, m in data:
        e = law_s2(t, theta) / (U * m) - 1
        s += abs(e) + 20 * e * e
    return s / len(data)


def main():
    verify_inputs()
    T = tapes()
    t36 = {r['kernel']: r['measured'] for r in rows({'T36'})}
    d64 = {r['kernel']: r['measured'] for r in rows({'D64'}) if r['param'] == 1 and program(T[r['kernel']], 64)[3:] == (2048, 2048)}
    A, B = [(T[k], m) for k, m in sorted(t36.items())], [(T[k], m) for k, m in sorted(d64.items())]
    sets, out = {'A': A, 'B': B}, {}
    th, v, hits = fit(sys.argv[1], sets, 'A', '011010', STARTS)
    need(abs(loss(A, th) - v) < 1e-12, 'python and C++ losses differ')
    # Local optimality, re-proved in Python: no lattice neighbour (one or two coordinates, one eighth) is better.
    n = 0
    for i in (1, 2, 4):
        for j in (1, 2, 4):
            for a in (-1, 1):
                for b in (-1, 1):
                    q = list(th)
                    q[i] += a
                    q[j] += b if i != j else 0
                    need(loss(A, q) >= v - 1e-12, 'not a lattice optimum')
                    n += 1
    out['primary'] = dict(theta_eighths=th, loss=round(v, 9), kernels=len(A), starts_reaching_optimum=f'{hits}/{len(STARTS)}')
    w0 = min(range(0, 97), key=lambda w: loss(B, (*th[:5], w)))
    need(all(law_s2(t, th) == law_s2(t, (*th[:5], w)) for t, _ in A for w in (w0, 1000)), 'w reaches the 36 rows')
    out['secondary'] = dict(theta_eighths=(*th[:5], w0), loss=round(loss(B, (*th[:5], w0)), 9), loss_without_w=round(loss(B, th), 9), kernels=len(B))
    out['sha256'] = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('law_s2.py', 'law_s2.hpp', 'fit_s2.cpp', 'common.py', 'fit_train.py')}
    (HERE / 'frozen_s2.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
