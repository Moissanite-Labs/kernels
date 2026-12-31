"""What the 36 training rows can and cannot determine. Exact integer and rational arithmetic. Usage: identifiability.py FIT_BINARY

Lemma. `run` in law_s2 depends on the instruction order alone. If no quiet run in a tape exceeds four loads, `w` is never read, so
T(tape, theta, w) is the same function for every w. Consequence: the likelihood of the 36 rows is free of w, Fisher I_ww = 0.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from collections import Counter
from fractions import Fraction as F
from statistics import median
from common import HERE, U, need, rows, tapes, verify_inputs
from fit_train import engine, fit, loss, STARTS
from law_s2 import law_s2

NAMES = ('occ', 'lds', 'lat', 'gap', 'pd', 'w')


def rank(m):
    m, r = [[F(x) for x in row] for row in m], 0
    for c in range(len(m[0]) if m else 0):
        p = next((i for i in range(r, len(m)) if m[i][c]), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(r + 1, len(m)):
            if m[i][c]:
                q = m[i][c] / m[r][c]
                m[i] = [a - q * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def jac(ts, th, sign):
    """One-sided slopes. T is piecewise linear with integer slopes, so a one-eighth step is exact inside a cell."""
    base = [law_s2(t, th) for t in ts]
    cols = []
    for i in range(6):
        q = list(th)
        q[i] += sign
        cols.append([sign * (law_s2(t, q) - b) for t, b in zip(ts, base)] if q[i] >= 0 else [0] * len(ts))
    return [list(r) for r in zip(*cols)]


def main():
    verify_inputs()
    fz, T = json.loads((HERE / 'frozen_s2.json').read_text()), tapes()
    th, full = tuple(fz['primary']['theta_eighths']), tuple(fz['secondary']['theta_eighths'])
    R = rows({'T36', 'H', 'D64', 'W'})
    used = {r['kernel'] for r in R if r['split'] in ('T36', 'D64', 'H')}
    t36 = {r['kernel']: r['measured'] for r in R if r['split'] == 'T36'}
    drain = [r for r in R if r['split'] == 'W' and r['kernel'] not in used and r['order'] == 'batched']
    ts, out = [T[k] for k in sorted(t36)], {}

    def longest(k):
        q = []
        law_s2(T[k], th, q)
        return max(q)
    c36, cH = Counter(longest(k) for k in t36), Counter(longest(r['kernel']) for r in R if r['split'] == 'H')
    cW = Counter(longest(r['kernel']) for r in drain)
    print('longest quiet run (loads): 36 rows', dict(c36), ' H', dict(sorted(cH.items())), ' W full-drain', dict(sorted(cW.items())))
    need(max(c36) == 4 and max(cH) == 4 and min(cW) >= 8, 'event count')
    for w in (1, 36, 10 ** 6):
        need(all(law_s2(t, (*th[:5], w)) == law_s2(t, th) for t in ts), 'lemma')
    print('lemma checked: 35/35 training kernels unchanged for w in {1, 36, 10^6} eighths')

    # Rank with and without w, and with one drain row appended.
    for lab, sign in (('right', 1), ('left', -1)):
        J = jac(ts, full, sign)
        D = jac([T[r['kernel']] for r in drain], full, sign)
        r5, r6 = rank([x[:5] for x in J]), rank(J)
        ups = sum(rank(J + [d]) == r6 + 1 for d in D[::12])
        need(all(x[5] == 0 for x in J) and all(d[5] > 0 for d in D), 'w column')
        need(ups == len(D[::12]), 'a drain row must raise the rank')
        out['rank_' + lab] = dict(five_constants=r5, with_w=r6, columns=6, drain_rows_raising_rank=f'{ups}/{len(D[::12])}',
                                  dT_dw_min=min(d[5] for d in D), dT_dw_max=max(d[5] for d in D))
        print(lab, 'slopes: rank', out['rank_' + lab])

    # A second, exact degeneracy among the shared constants, below occ = 4 cycles.
    same = [o for o in range(0, 81) if o <= th[0] + th[1] and all(law_s2(t, (o, th[0] + th[1] - o, *th[2:])) == law_s2(t, th) for t in ts)]
    out['occ_tie'] = dict(occ_eighths=[min(same), max(same)], occ_plus_lds=th[0] + th[1])
    need(same == list(range(min(same), max(same) + 1)), 'tie interval')
    print(f'35/35 predictions identical for every occ in [{min(same) / 8}, {max(same) / 8}] cycles with occ + lds = {(th[0] + th[1]) / 8}')
    A = [(T[k], m) for k, m in sorted(t36.items())]
    prof = {}
    for o in (16, 32, 48, 64, 80):
        q, v, _ = fit(sys.argv[1], {'A': A}, 'A', '011110', [(o, 262 - 2 * o, 2018, 128 - max(0, o - 40), 18 + max(0, o - 40), 0), (o, 150, 2030, 110, 40, 0)])
        prof[o] = dict(loss=round(v, 6), theta=q)
        print(f'profile occ={o / 8:5.2f}: loss {v:.6f}, lds {q[1] / 8:.2f} lat {q[2] / 8:.2f} gap {q[3] / 8:.2f} pd {q[4] / 8:.2f}')
    out['profile_occ'] = prof

    # Two-point bound. w = 0 and w = w1 give the training rows one law, so every rule built on them outputs the same P for a drain row.
    # max(|P/T0 - 1|, |P/T1 - 1|) >= (T1 - T0)/(T1 + T0), attained at P = 2 T0 T1/(T0 + T1).
    lo = [(law_s2(T[r['kernel']], th), law_s2(T[r['kernel']], full)) for r in drain]
    bound = sorted(F(b - a, a + b) for a, b in lo)
    out['two_point'] = dict(w1_cycles=full[5] / U, median_pct=f'{float(100 * median(bound)):.3f}', max_pct=f'{float(100 * bound[-1]):.3f}', rows=len(bound))
    print('two-point lower bound on worst-case error over w in {0, w1}:', out['two_point'])

    # How big is w, and how well is it pinned? N=64 calibration rows only.
    est = {}
    for r in R:
        if r['split'] == 'D64' and r['param'] == 1 and r['order'] == 'batch' and 2 <= r['b'] <= 8 and sum(x[0] == 'S' for x in T[r['kernel']]) == 256 \
                and sum(x[0] == 'G' for x in T[r['kernel']]) == 256:
            est[r['b']] = min(range(0, 161), key=lambda w: abs(law_s2(T[r['kernel']], (*th[:5], w)) - U * r['measured'])) / U
    need(sorted(est) == list(range(2, 9)), 'calibration rows')
    out['w_from_one_row'] = est
    out['w'] = dict(cycles_per_load=full[5] / U, cycles_per_tile=4 * full[5] / U, sustained_bytes_per_cycle=round(512 / ((th[0] + full[5]) / U), 1))
    print('w from a single N=64 full-drain row, by batch size (cycles per load):', est)
    print('w =', out['w'])
    # Post hoc: which w would have passed G3b, had it been known.
    ok = [w for w in range(0, 97) if median(abs(F(law_s2(T[r['kernel']], (*th[:5], w)), U * r['measured']) - 1) for r in drain[::4]) < F(2, 100)]
    out['posthoc_w_window_G3b'] = [min(ok) / U, max(ok) / U]
    print('post hoc, every 4th full-drain row: G3b holds for w in', out['posthoc_w_window_G3b'], 'cycles per load')

    # The audit's constants inside the same law: tau_r = 68.33, tau_w = 24.71 cycles per tile, four instructions per tile.
    q, v, _ = fit(sys.argv[1], {'A': A}, 'A', '011010', [(round(24.71 * 2), s[1], s[2], round(68.33 * 2), s[4], 0) for s in STARTS])
    out['audit_constants'] = dict(theta=q, loss=round(v, 6), frozen_loss=round(loss(A, th), 6))
    print('audit tau_r, tau_w as gap and occ, others refitted on the 36 rows:', out['audit_constants'])
    # Ablation on the training rows: no port theft.
    q, v, _ = fit(sys.argv[1], {'A': A}, 'A', '011000', [(*s[:4], 0, 0) for s in STARTS])
    H = {(r['n'], r['param']): r['kernel'] for r in R if r['split'] == 'H' and r['b'] == 6 and r['order'] == 'lag'}
    gaps = {n: f'{100 * (law_s2(T[H[n, 5]], q) / law_s2(T[H[n, 6]], q) - 1):.2f}' for n in (24, 40, 56, 80, 96, 120)}
    out['ablation_pd0'] = dict(theta=q, loss=round(v, 6), lag5_over_lag6_pct=gaps)
    print('ablation pd = 0:', out['ablation_pd0'])
    (HERE / 'identifiability.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
