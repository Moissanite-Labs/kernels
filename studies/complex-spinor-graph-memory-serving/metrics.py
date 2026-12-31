"""Recompute disjoint synchronized measurement spans from raw NVML readings."""
import bisect
import math
from statistics import mean
from replay import need,equal

MIB=2**20
ENERGY=('nvml_avg_power_w','energy_j_per_tok','energy_tok_per_j','energy_wh_run')

def valid_sample(r):
    return len(r)==3 and all(type(z)==int and z>0 for z in r) and r[1]<500000 and r[2]<=8*2**30

def integrate(points):
    return sum((b[0]-a[0])*(a[1]+b[1]) for a,b in zip(points,points[1:]))

def measure(trace,times,raw,count,decode):
    intervals=raw['intervals']
    need(len(intervals)>=1 and (decode or len(intervals)==1),'span count')
    ns=area=samples=0
    last=times[0]
    for a,b in intervals:
        need(valid_sample(a) and valid_sample(b) and last<=a[0]<b[0]<=times[-1],'interval bounds')
        last=b[0]
        inside=trace[bisect.bisect_right(times,a[0]):bisect.bisect_left(times,last)]
        area+=integrate([a,*inside,b])
        samples+=len(inside)+2
        ns+=last-a[0]
    n=count*len(intervals)
    need(not decode or ns>=10**9,'minimum active time')
    seconds=ns*1e-9
    j=area/2e12
    rebuilt=dict(tokens=n,samples=samples,seconds=seconds,joules=j,nvml_avg_power_w=j/seconds,
                 energy_j_per_tok=j/n,energy_tok_per_j=n/j,energy_wh_run=j/3600)
    for k,val in rebuilt.items():
        equal(raw[k],val,'integrated '+k)
    return rebuilt

def power(log,counts,decode):
    equal(log['units'],['monotonic_ns','mW','bytes'],'telemetry units')
    trace=log['trace']
    times=[a[0] for a in trace]
    need(len(times)>2 and all(map(valid_sample,trace)) and all(a<b for a,b in zip(times,times[1:])),'poll trace')
    meters=log['meters']
    equal(set(meters),set(counts),'meter coverage')
    spans=sorted((a[0],b[0]) for m in meters.values() for a,b in m['intervals'])
    need(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),'overlap')
    metrics={k:measure(trace,times,m,n,decode) for k,n in counts.items() for m in [meters[k]]}
    return metrics,dict(samples=len(times),peak_board_mib=max(a[2] for a in trace)/MIB,
                        seconds=(times[-1]-times[0])*1e-9,energy_wh_run=integrate(trace)/7.2e15,
                        active_wh=sum(m['energy_wh_run'] for m in metrics.values()))

def train_win(a,b):
    return b['ms_step']<a['ms_step'] and b['peak_mib']<min(339.5,a['peak_mib']) and b['energy_tok_per_j']>a['energy_tok_per_j']

def decode_win(a,b):
    return dict(speed=b['ms_tok']<a['ms_tok'],peak=b['peak_mib']<a['peak_mib'],
                energy=b['energy_tok_per_j']>a['energy_tok_per_j'])

def phase_win(r):
    return r['C']==r['C+G']>max(r['A'],r['R'])

def wiki_win(r):
    return r['C+G']<r['A'] and r['C+G']<=r['C']+.005

def graph_win(r):
    return (r['hops']==3 or r['C+G']*10>=9*r['n']) and r['C+G_scrambled']*20<=r['n'] and r['causal']

def first_suffix(wins):
    return next((b for b in sorted(wins) if all(v for k,v in wins.items() if k>=b)),None)

def decisions(plan,tables):
    seeds=plan['seeds']
    batches=plan['batches']
    training=tables['TRAIN']
    tr={(r['seed'],r['arm']):r for r in training if r['task']=='W'}
    g2=[train_win(tr[s,'A'],tr[s,'C-ckpt']) for s in seeds]
    g4=list(map(phase_win,tables['PHASE']))
    g5=list(map(wiki_win,tables['WIKITEXT']))
    pooled=[]
    for t,d in plan['distances']:
        for h in plan['hops']:
            group=[r for r in tables['RECALL'] if r['T']==t and r['hops']==h]
            equal([r['seed'] for r in group],seeds,'recall seed coverage')
            totals={k:sum(a[k] for a in group) for k in ('n','A','C','H','C+G','C+G_scrambled','G-off','both','null_hits','events','positives','true_events')}
            row=dict(T=t,distance=d,hops=h,**totals,causal=all(r['causal'] for r in group))
            row['passed']=graph_win(row)
            pooled.append(row)
    dec={(r['seed'],r['batch'],r['arm']):r for r in tables['DECODE']}
    suffix={}
    for arm in ('C','C+G'):
        wins={}
        for b in batches:
            if all((s,b,k) in dec for s in seeds for k in ('A',arm)):
                states=[decode_win(dec[s,b,'A'],dec[s,b,arm]) for s in seeds]
                wins[b]={k:all(m[k] for m in states) for k in states[0]}
                wins[b]['all']=all(wins[b].values())
        suffix[arm]={k:first_suffix({b:r[k] for b,r in wins.items()}) for k in ['speed','peak','energy','all']}
        suffix[arm]['wins']={str(b):r for b,r in wins.items()}
    return dict(gates=dict(G1=suffix['C']['all'] is not None,G2=all(g2),G3=all(r['passed'] for r in pooled),
                           G4=all(g4),G5=all(g5)),suffix=suffix,by_seed=dict(G2=g2,G4=g4,G5=g5),
                capacity=tables['CAPACITY'],pooled=pooled)

def pooled_decode(rows):
    tokens=sum(r['tokens'] for r in rows)
    seconds=sum(r['seconds'] for r in rows)
    joules=sum(r['joules'] for r in rows)
    return dict(arm=rows[0]['arm'],batch=rows[0]['batch'],ms_tok=1e3*seconds/tokens,
                ms_batch=1e3*seconds/tokens*rows[0]['batch'],tok_s=tokens/seconds,
                peak_mib=max(r['peak_mib'] for r in rows),energy_tok_per_j=tokens/joules)
