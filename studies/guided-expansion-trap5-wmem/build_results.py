"""Aggregate the sealed raw trials after successful raw-data R4 checks. Standard library only."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
PLAN = json.loads((ROOT/'PREREGISTRATION.json').read_text())
SEAL = hashlib.sha256((ROOT/'PREREGISTRATION.json').read_bytes()).hexdigest()
NEEDLES = ['needle8192', 'needle16384', 'needle32768']
ENERGY = ['id', 'regime', 'seed', 'arm', 'added', 'width', 'method', 'seconds', 'train_seconds',
          'steps', 'tokens', 'nvml_samples', 'nvml_avg_power_w', 'energy_j_per_tok', 'energy_tok_per_j',
          'energy_wh_run', 'peak_mib', 'reserved_mib', 'nvml_peak_used_mib', 'remaining_bytes']


def output(name, rows, fields=None):
    if fields is None:
        present = set().union(*rows)
        fields = [k for k in ENERGY if k in present] + sorted(present.difference(ENERGY))
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(r[k], sort_keys=True) if isinstance(r[k], list) else r[k]
                        for k in fields if k in r})


def means(rows, keys):
    return {k: fmean(r[k] for r in rows) for k in keys + ['steps', 'nvml_avg_power_w',
            'energy_wh_run', 'energy_tok_per_j', 'energy_j_per_tok']}


def main():
    rows = []
    for spec in PLAN['runs']:
        r = json.loads((OUT/'raw'/(spec['id']+'.json')).read_text())
        r.pop('samples')
        rows.append(r)
    a, b, c = ([x for x in rows if x['regime'] == regime] for regime in 'ABC')
    aa = {str(arm): means([r for r in a if r['arm'] == arm],
                          ['bpb', 'fp', 'drift_bpb', 'auroc', 'kick_ratio', 'bpb2']) for arm in range(4)}
    bb = {f'{n}:{arm}': means([r for r in b if r['arm'] == arm and r['added'] == n],
                                ['acc16','acc32','acc64','acc128','b_phi_last']) for n in (2,4) for arm in (0,2,3)}
    cc = {f'{w}:{m}': means([r for r in c if r['method'] == m and r['width'] == w],
                            ['recall', 'df_eff', 'wd_q', 'train_recall']+NEEDLES)
          for w in PLAN['C']['widths'] for m in PLAN['C']['methods']}
    events = [e for r in a for e in r['births']]
    kg1 = len(events) == 18 and all(e['shock_bpb'] < 1e-5 and e['norm_error'] <= 1e-5
                                    and e['active_grad'] > 10*e['passive_grad'] for e in events)
    keyed = {(x['seed'], x['arm']): x for x in a}
    wins = sum(keyed[s, 3]['bpb'] < keyed[s, 2]['bpb'] for s in PLAN['seeds'])
    scratch, tail, fresh = (aa[k] for k in '023')
    gap = tail['bpb']-scratch['bpb']
    close = (tail['bpb']-fresh['bpb'])/gap if gap > 0 else None
    direct = fresh['bpb'] <= scratch['bpb']
    fallback = (gap > 0 and close >= .8 and fresh['drift_bpb'] < scratch['drift_bpb']
                and fresh['auroc'] > scratch['auroc'])
    kg2 = wins == 3 and (direct or fallback)
    kg3 = bb['4:3']['acc32'] >= .95 and bb['4:2']['acc32'] < .50 and bb['2:3']['acc32'] < .40
    candidates = {}
    for m in ('linear','df'):
        scores = cc['1024:'+m]
        gain = scores['recall'] - cc['1024:fixed']['recall']
        candidates[m] = dict(gain=gain, qualifies=scores['recall'] >= .9 and gain >= .15
                             and all(scores[k] == 1 for k in NEEDLES))
    kg4 = any(x['qualifies'] for x in candidates.values())
    silicon = json.loads((OUT/'teardown.json').read_text())
    silicon.update(json.loads((OUT/'device.json').read_text()))
    silicon.update({k: max(r[k] for r in rows) for k in ('peak_mib','reserved_mib','nvml_peak_used_mib')})
    silicon.update(nvml_samples=sum(r['nvml_samples'] for r in rows),
                   timed_seconds=sum(r['train_seconds'] for r in rows),
                   wh=sum(r['energy_wh_run'] for r in rows),
                   overshoot_max=max(r['train_seconds']/r['seconds']-1 for r in rows))
    for k in ('pre_mib','post_mib','guard_exit'):
        silicon[k] = int((OUT/(k+'.txt')).read_text())
    receipt = (OUT/'validation_r4.txt').read_text()
    kg5 = (len(rows) == 57 and all(r['nvml_avg_power_w'] > 0 and r['nvml_samples'] >= 2*r['train_seconds']
           and r['seconds'] <= r['train_seconds'] <= 1.01*r['seconds'] for r in rows)
           and max(silicon[k] for k in ('peak_mib','reserved_mib','nvml_peak_used_mib')) < 5632
           and silicon['guard_exit'] == silicon['allocated_bytes'] == silicon['ooms'] == 0
           and silicon['post_mib'] < 50 and silicon['elapsed'] <= 900 and receipt.endswith('R4 PASS\n'))
    gates = {f'gate_{i}': 'PASS' if ok else 'KILL' for i, ok in enumerate((kg1,kg2,kg3,kg4,kg5),1)}
    details = dict(max_shock_bpb=max(e['shock_bpb'] for e in events),
                   max_norm_error=max(e['norm_error'] for e in events),
                   min_wake_ratio=min(e['active_grad']/e['passive_grad'] for e in events),
                   wins=wins, gap=gap, closure=close, direct=direct, strict=fresh['bpb'] < scratch['bpb'],
                   fallback=fallback, candidates=candidates)
    summary = dict(plan_sha256=SEAL, verdicts=gates, details=details, A=aa, B=bb, C=cc,
                   silicon=silicon, runs=rows, disclaimer=PLAN['telemetry'])
    (OUT/'summary.json').write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)+'\n')
    output('nvml_energy.csv', rows, ENERGY)
    output('arms.csv', a+b)
    output('wmem_scaling.csv', c)
    print(json.dumps(gates, sort_keys=True))


if __name__ == '__main__':
    main()
