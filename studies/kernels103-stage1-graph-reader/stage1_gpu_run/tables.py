"""Reference thresholds and report tables, using only the sealed run and audit."""
import collections, csv, json, math, sys
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
H=D.parent/'stage1_harness'
def read(p): return json.loads(p.read_bytes())
data=read(D/'results.json')
rs=data['results']
arms=['0','1','2','3a','3b','A','B','pool']
cand=arms[1:5]
units=['ood/4096','ood/8192','ood/16384','102/16384']
seeds=list(rs)
labels=['4 KiB','8 KiB','16 KiB','#102']
short=dict(zip(units,labels))
both=['actual_locked','annotated_locked','actual_annotated','annotated_annotated','arm0_locked_binding']
def get(c):
    return c.get('counts',c)
def summed(a,us=units,ss=seeds):
    v={k:Counter() for k in both+['metrics','runtime']}
    peak=0
    for seed in ss:
        for unit in us:
            row=rs[seed][a][unit]
            for k in v:
                v[k].update(get(row.get(k,{})))
            peak=max(peak,row['runtime']['peak_bytes'])
    v['runtime']['peak_bytes']=peak
    return v
def energy(x):
    t=x['runtime']
    m=x['metrics']
    w=t['wall_ns']
    j=t['twice_pj']/2e12
    hits=m['correct']
    return dict(native_tokens=t['native_tokens'],bytes=t['bytes'],wall_ns=w,correct=hits,queries=m['queries'],
          peak_bytes=t['peak_bytes'],twice_pj=t['twice_pj'],nvml_samples=t['samples'],board_j=j,
          nvml_avg_power_w=j*1e9/w,energy_wh_run=j/3600,energy_j_per_correct=j/hits if hits else None,
          system_j=None,system_j_per_correct=None,byte_per_s=t['bytes']*1e9/w)
def writecsv(file,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (D/file).open('w',newline='') as f:
        cw=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        cw.writeheader()
        cw.writerows(rows)
def gates(a,s,u):
    x=rs[s][a][u]
    ref=rs[s]['0'][u]
    m,b=x['metrics'],ref['metrics']
    t,p=x['runtime'],ref['runtime']
    fresh=u.startswith('ood')
    def rate(n,d,pct,lower=True):
        if a=='B': return None
        return m[d]>0 and (m[n]*100>=m[d]*pct if lower else m[n]*100<=m[d]*pct)
    g=dict(answers=m['correct']>b['correct'] if a!='0' else None,
           chains=m['chain_correct']>b['chain_correct'] if a not in ('0','B') else None,
           write=rate('write_ok','required',80),
           correction=rate('corrected','corrections',80),
           deletion=rate('deleted_live','retractions',80),
           reject=rate('rejected','negatives',90),
           unsafe=rate('false_commits','negatives',3,False),
           retract=rate('current_to_retract','required',3,False),
           abstain=rate('abstained','ambiguous',80) if fresh else None,
           feedback=m['cross_ok']>rs[s]['3a'][u]['metrics']['cross_ok'] if fresh and a=='3b' else None,
           latency=t['wall_ns']*100<=p['wall_ns']*110,
           allocation=0<t['peak_bytes']<=2**30,
           board_efficiency=bool(min(t['twice_pj'],p['twice_pj'],b['correct'])>0 and t['twice_pj']*b['correct']<=p['twice_pj']*m['correct']),
           system_efficiency=False)
    g['actual']=g['answers'] and g['chains'] if a not in ('0','B') else None
    g['policy']=all(g[k] for k in list(g)[2:8]+(['abstain'] if fresh else [])) if a!='B' else None
    return g
def tag(b): return {None:'NA',True:'PASS',False:'FAIL'}[b]
def fmt(v,places=3): return 'NA' if v is None else f'{v:.{places}f}'
def pair(v):
    return f"{v['correct']}/{v['chain_correct']}" if 'chain_correct' in v else f"{v['correct']}/NA"
def delta(x,y):
    return '/'.join(f'{x[k]-y[k]:+}' for k in ('correct','chain_correct'))
def replays(x):
    y=[get(x[k]) for k in both]
    l,o,d,j,c=y
    return [pair(l),pair(o),pair(d),pair(j),delta(o,l),delta(d,l),
       '/'.join(f'{j[k]-o[k]-d[k]+l[k]:+}' for k in ('correct','chain_correct')),pair(c)]
def line(*v):
    return '| '+' | '.join(map(str,v))+' |'
def header(*v):
    return line(*v)+'\n'+line('---',*(['---:']*(len(v)-1)))
def make():
    audit=read(D/'audit.json')
    zz=audit['groups']
    branches=[]
    for key,v in zz.items():
        if len(key.split())!=4: continue
        a,s,u,br=key.split()
        branches.append(dict(arm=a,seed=s,bank=u,branch=br,**v))
    writecsv('branches.csv',branches)
    totals={a:energy(summed(a)) for a in arms}
    t=Counter()
    for a in arms: t.update(summed(a)['runtime'])
    t['peak_bytes']=max(x['peak_bytes'] for x in totals.values())
    totals['all']=energy(dict(runtime=t,metrics=sum((summed(a)['metrics'] for a in arms),Counter())))
    (D/'energy.json').write_text(json.dumps(dict(scope='NVML board only, timed predictions only',totals=totals),indent=2)+'\n')
    gate_rows=[]
    replay_rows=[]
    columns=['answers','chains','actual','write','correction','deletion','reject','unsafe','retract','abstain','policy','feedback','latency','allocation','board_efficiency','system_efficiency']
    counts={a:Counter() for a in arms}
    failure={a:set() for a in cand}
    out=[]
    put=out.append
    put('## Appendix A. All decision cells')
    put('Each table covers all three seeds at one input length. The arm order matches execution. **PASS** and **FAIL** use unrounded numbers. NA means outside the comparison or undefined. Gates are binding for 1, 2, 3a and 3b only. The reference and controls show the same numerical checks wherever defined. B scores strings, so its answer, latency and energy checks are descriptive. It has no graph checks. The reference has no self-improvement test. Missing system measurements fail everywhere.')
    put('Each score is a count over the stated group size. The combined retrieval test needs two strict increases. Delayed scores are intact paths on the two cross-clause branches combined. Only 3b has to beat 3a. The policy test is the conjunction of all applicable tests in the second table. Units in the resource table are summed wall milliseconds, percent of Arm 0 time, peak allocated MiB, mean board W, board J, board Wh and J per correct answer. A missing ratio is NA and fails the efficiency test, as does zero reference credit. See [gate_matrix.csv](stage1_gpu_run/gate_matrix.csv) for raw counters, nanoseconds, bytes and twice the board energy in pJ.')
    for u in units:
        fresh=u.startswith('ood')
        size=72 if fresh else 120
        put(f'### {short[u]} per seed, {size} questions per arm')
        arr=[[],[],[],[],[]]
        arr[0].append(header('Seed','Arm','Answers','Intact','Both','Delayed /16','Policy'))
        arr[1].append(header('Seed','Arm','Writes','Corrections','Deletions','Reject','Unsafe','Retract current','Abstain'))
        arr[2].append(header('Seed','Arm','ms','% time','MiB','W','J','Wh','J/hit','System'))
        arr[3].append(header('Seed','Arm','Observed','Operands','Actions','Both','Δ operands','Δ actions','Interaction','Fixed 0'))
        arr[4].append(header('Seed','Arm','Native','Bytes','Bytes/s','Parse','Encode','Head + graph','Prefill','Decode'))
        for s in seeds:
            for a in arms:
                x=rs[s][a][u]
                m=x['metrics']
                t=x['runtime']
                b=rs[s]['0'][u]
                e=energy(x)
                g=gates(a,s,u)
                for k,val in g.items():
                    if val is not None:
                        counts[a][k]+=int(val)
                        counts[a][k+'_n']+=1
                if a in cand:
                    for k in ['actual','policy','feedback','latency','allocation','board_efficiency','system_efficiency']:
                        if g[k] is False: failure[a].add('/'.join((s,u,k)))
                def checked(v,k):
                    return f'{v} {tag(g[k])}' if g[k] is not None else str(v)
                def frac(n,d,k):
                    return checked(f'{m[n]}/{m[d]}',k) if d in m else 'NA'
                delay=checked(m['cross_ok'],'feedback') if fresh and a!='B' else 'NA'
                arr[0].append(line(s,a,checked(m['correct'],'answers'),checked(m.get('chain_correct','NA'),'chains'),
                                    tag(g['actual']),delay,tag(g['policy'])))
                arr[1].append(line(s,a,frac('write_ok','required','write'),frac('corrected','corrections','correction'),
                              frac('deleted_live','retractions','deletion'),frac('rejected','negatives','reject'),
                              frac('false_commits','negatives','unsafe'),frac('current_to_retract','required','retract'),
                              frac('abstained','ambiguous','abstain')))
                ratio=t['wall_ns']*100/b['runtime']['wall_ns']
                arr[2].append(line(s,a,fmt(t['wall_ns']/1e6,6),checked(fmt(ratio),'latency'),checked(fmt(t['peak_bytes']/2**20,5),'allocation'),
                                  fmt(e['nvml_avg_power_w']),fmt(e['board_j'],6),fmt(e['energy_wh_run'],8),
                                  checked(fmt(e['energy_j_per_correct'],6),'board_efficiency'),'NA FAIL'))
                if a!='B':
                    arr[3].append(line(s,a,*replays(x)))
                    replay_rows.append(dict(seed=s,arm=a,bank=u,**{k+'_'+field:get(x[k])[field] for k in both for field in ['correct','chain_correct','queries','write_ok','bound','query_ok','corrected','deleted_live']}))
                arr[4].append(line(s,a,t['native_tokens'],t['bytes'],fmt(e['byte_per_s'],1),*[fmt(t.get(k+'_ns',0)/1e6,6) if k!='head_ledger' or a!='B' else 'NA' for k in ['parser','encoder','head_ledger','prefill','decode']]))
                gate_rows.append(dict(seed=s,arm=a,bank=u,eligible_arm=a in cand,**{k+'_check':tag(g[k]) for k in columns},
                    **{**m,**t,**e},ref_correct=b['metrics']['correct'],ref_chain=b['metrics']['chain_correct'],ref_ns=b['runtime']['wall_ns'],
                    ref_twice_pj=b['runtime']['twice_pj'],ref_feedback=rs[s]['3a'][u]['metrics'].get('cross_ok')))
        for note,tab in zip(['Retrieval and policy','Policy counts by attempt or opportunity','Serving and efficiency','Replay in answer/intact pairs. The annotated columns are ceilings only. Fixed 0 holds Arm 0 decisions and priorities.','Native totals, byte throughput and component milliseconds. Prefill already includes encoding and graph work.'],arr):
            put('**'+note+'**')
            put('\n'.join(tab))
    for a in cand:
        if failure[a]!=set(data['gates'][a]['failures']) or data['gates'][a]['advance']!=bool(not failure[a]):
            raise ValueError(a,failure[a]^set(data['gates'][a]['failures']))
    writecsv('gate_matrix.csv',gate_rows)
    writecsv('replays.csv',replay_rows)
    (D/'pass_counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    (D/'appendix.md').write_text('\n\n'.join(out)+'\n')
    print('PASS',len(gate_rows),'rows',len(branches),'branch rows',len(replay_rows),'replay rows. Gate failures exactly match results.json.')
if __name__=='__main__': make()
