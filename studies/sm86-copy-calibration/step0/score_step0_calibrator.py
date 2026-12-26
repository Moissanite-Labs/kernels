"""Refit each Step 0 arm from the recorded launch times."""
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from make_programs import encode, programs, kit, dial, need
import bank_stride_lint as lint
from suite_common import FREE

sys.path.insert(0, str(ROOT.parent))
from replay_checks import check_csv, check_json

PS = kit.probes()
PLANS = list(programs())
HOLD = [p for p in PS if p['split'] == 'holdout']
PCIE = {i for i,n,*_ in PLANS if i < 222 or n == 64}
MODES = ('counter', 'fence', 'dual', 'serial', 'h2d')


def load(name, modes, ids, size, unit, hardware):
    data = json.loads((ROOT / f'sm86_{name}_probes.json').read_text())
    signature = tuple(data[k] for k in ('gpu','sm','sms','global_bytes','clock_khz','asyncEngineCount','warp'))
    need(signature[0:2] == ('NVIDIA GeForce RTX 3080 Laptop GPU',86) and signature[-1] == 32, 'device')
    need(not hardware or signature == hardware[0], 'hardware drift')
    hardware.append(signature)
    need((data['tile_bytes'],data['unit'],data['rounds'],data['warmups'],data['seed']) ==
         (size,unit,31,100,860222), 'protocol')
    times = {}
    smallest = math.inf
    for row in data['trials']:
        key = row['mode'],row['id']
        values = row['samples']
        need(key not in times and type(key[1]) is int, 'duplicate or malformed trial')
        need(len(values) == 31 and all(type(x) is int and x > 0 for x in values), 'bad samples')
        times[key] = median(values)
        smallest = min(smallest,min(values))
    need(set(times) == {(m,i) for m in modes for i in ids}, 'trial coverage '+name)
    need(smallest >= (50000 if unit == 'ns' else 100), 'timer resolution')
    print(f'{name} trials={len(times)} min={smallest} {unit}')
    return times


def nearest(errors, pct):
    return sorted(errors)[(pct*len(errors)+99)//100-1]


def judge(mode, buf, check_lines, predictions, flips):
    t = {p['id']:buf[mode,p['id']] for p in PS}
    check_csv(ROOT / f"measured_{mode}.csv", "id time", sorted(t.items()))
    res = kit.judge(t)
    th, tau, c = (res[k] for k in ('theta','tau','overhead'))
    a,b,r,_,s = th
    port = 'shared' if s < FREE else 'separate'
    pred, errors, groups = {}, {}, defaultdict(list)
    for p in PS:
        i = p['id']
        machine = dial.Machine(p['tiles'],p['buffers'],*th)
        order = kit.probe_order(p)
        x,rs,ws = dial.run_in_order(machine,order)
        need(x == kit.predict(th,p) and not dial.violations(machine,rs,ws), 'prediction mismatch')
        check_lines.append(' '.join(map(str,[machine.n,machine.buffers,*th,x,*rs,*ws])))
        pred[i] = tau*x+c
        e = abs(pred[i]-t[i])/t[i]
        if p['split']=='holdout':
            errors[i] = e
            groups[p['tiles'],p['buffers']].append(i)
        predictions.append([mode,*p.values(),t[i],x,format(float(pred[i]),'.12f'),format(float(e*100),'.12f')])
    pairs, rev = 0, 0
    for (n,nb), ids in groups.items():
        for i in ids:
            for j in ids:
                if pred[i] < pred[j]:
                    pairs += 1
                    if t[i]*100 > 103*t[j]:
                        rev += 1
                        flips.append([mode,n,nb,i,j,t[i],t[j],float(pred[i]),float(pred[j])])
    err = median(errors.values())
    need(len(errors) == res['holdout'] == 186 and err == res['median_error'], 'error drift')
    need((pairs,rev) == (res['pairs'],res['flips']), 'reversal drift')
    need(res['pass'] == (err<=F(1,20) and not rev), 'verdict drift')
    quantiles = [err,nearest(errors.values(),90),nearest(errors.values(),95),max(errors.values())]
    verdict = 'PASS' if res['pass'] else 'FAIL'
    print(f'{mode} {verdict} {port} P={min(r,s)} a={a} b={b} L_hold={a+b} '
          f'tau={float(tau):.12f} c={float(c):.12f} med/p90/p95/max_pct='+
          '/'.join(f'{float(v*100):.9f}' for v in quantiles)+
          f' reversals={rev}/{pairs} worst_id={max(errors,key=errors.get)}')
    return dict(verdict=verdict,ports=port,P=min(r,s),a=a,b=b,L_hold=a+b,
                tau=str(tau),overhead=str(c),med_p90_p95_max_pct=[str(v*100) for v in quantiles],
                reversals=rev,pairs=pairs)


def controls(cp, bus, bank, waits):
    idx = {(n,b,tag):i for i,n,b,tag,_ in PLANS if i>=222}
    def ratio(xs):
        return f'{float(median(xs)):.6f}x'
    rolling = [i for i,n,b,tag,_ in PLANS if tag=='rolling' and b>1]
    print('CP rolling B=2..8, N=16:8:64  fence/counter',
          ratio([F(cp['fence',i],cp['counter',i]) for i in rolling]),
          'batch_fence/rolling_counter',
          ratio([F(cp['fence',idx[n,b,'batched']],cp['counter',i]) for i,n,b,_,_ in PLANS if i in rolling]))
    print('CP resident/counter fraction on all holdouts',
          ratio([F(cp['resident',p['id']],cp['counter',p['id']]) for p in HOLD]))
    for tag in ('serial','batched','rolling','linear','pool'):
        print('CP N64 B4',tag,*(cp[m,idx[64,4,tag]] for m in ('counter','fence','resident')))
    wait_ratios = [ratio(F(waits[m, b], waits['immediate', b]) for b in range(2, 9))
                   for m in ('full', 'switch')]
    need(wait_ratios == ['3.602404x', '2.164926x'], 'wait control drift')
    print('CP matched N64 full/immediate and switch/immediate B=2..8', *wait_ratios)
    for b in range(1,9):
        print('wait B',b,*(waits[m,b] for m in ('full','immediate','switch')))
    for s in (31,33,62,66,32):
        pad = lint.pad_pitch(32,s,[(1,0),(0,1)],32)[0]
        base = int(s in (31,62))
        banks = [len({lint.bank_map(m,32)((i+base)*s) for i in range(32)}) for m in ('low_bits','xor_fold')]
        raw,xor,odd = bank['native',s],bank['xor',s],bank['native',pad]
        if s != 32:
            need(banks[1] == 1 and f'{xor/odd:.6f}' == '3.689049', 'XOR bank control drift')
        print(f'bank s={s} odd={pad} banks={banks} native/xor/odd cycles_per_load '
              f'{raw/1024:.6f}/{xor/1024:.6f}/{odd/1024:.6f} XOR/odd={xor/odd:.6f}x native/odd={raw/odd:.6f}x')
    dual_speedup = ratio(F(bus['serial', p['id']], bus['dual', p['id']]) for p in HOLD)
    need(dual_speedup == '1.756810x', 'PCIe overlap drift')
    print('PCIe median serial/dual across all holdouts', dual_speedup)
    for m in ('dual','serial','h2d'):
        val = lambda b,tag: bus[m,idx[64,b,tag]]
        print(m,'N64 ns B1..8 rolling',*(val(b,'rolling') for b in range(1,9)))
        print(m,'N64 bulk B8/alternating B8',f"{val(8,'batched')/val(8,'serial'):.6f}x",
              'alt B8/turn B3',f"{val(8,'serial')/val(3,'hd4'):.6f}x",
              'hd1 B1,B2',val(1,'hd1'),val(2,'hd1'),'hd4 B2,B3,B5',*(val(b,'hd4') for b in (2,3,5)))
        print(m,'N64 batch8/lag8',val(8,'batched'),val(8,'rolling'))
    print('PCIe matched serial/dual N64 B2',f"{val_for(bus,idx,'serial')/val_for(bus,idx,'dual'):.6f}x")


def val_for(bus,idx,mode):
    return bus[mode,idx[64,2,'rolling']]


def replay():
    need((ROOT/'programs.txt').read_text()==''.join(encode()), 'program mismatch')
    hardware = []
    cp = load('cp_async',('counter','fence','resident'),range(len(PLANS)),512,'cycles',hardware)
    bus = load('pcie',('dual','serial','h2d'),PCIE,1<<20,'ns',hardware)
    bank = load('bank_stride',('native','xor'),(1,31,32,33,34,62,63,66,67),4,'cycles_per_1024',hardware)
    waits = load('wait_control',('full','immediate','switch'),range(1,9),512,'cycles',hardware)
    depths = load('depth',('counter','fence'),range(1,17),512,'cycles',hardware)
    for mode in ('counter','fence'):
        print(mode,'N64 lag B=1..16',*(depths[mode,b] for b in range(1,17)))
    print('counter lag B8/B9',format(depths['counter',8]/depths['counter',9],'.6f'))
    print('hardware',hardware[0])
    lines, pred, flips = [], [], []
    results = {m:judge(m,cp if m in ('counter','fence') else bus,lines,pred,flips) for m in MODES}
    controls(cp, bus, bank, waits)
    check_csv(ROOT / "predictions.csv",
              "mode id split tiles buffers order param median model_ticks prediction abs_error_pct", pred)
    check_csv(ROOT / "reversals.csv",
              "mode tiles buffers predicted_fast predicted_slow time_fast time_slow pred_fast pred_slow", flips)
    check_json(ROOT / "exact_scores.json", results)
    need(len(lines) == 222 * len(MODES), "Step 0 schedule coverage")

    cp_verdict = results["counter"]["verdict"]
    pcie_verdict = "PASS" if all(results[mode]["verdict"] == "PASS" for mode in ("dual", "serial")) else "FAIL"
    need((cp_verdict, pcie_verdict) == ("FAIL", "PASS"), "Step 0 verdict drift")
    print(f"STEP0_CP_ASYNC={cp_verdict} STEP0_PCIE={pcie_verdict}")
    return lines
