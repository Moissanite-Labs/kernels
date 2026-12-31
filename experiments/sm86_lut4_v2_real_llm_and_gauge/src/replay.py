"""Recompute aggregate results and integrate recorded power on a CPU."""
from bisect import bisect_left,bisect_right
from pathlib import Path
from statistics import mean
import csv,json,math
from functools import lru_cache

R=Path(__file__).resolve().parents[1]/'results'
ARMS=('fp16','adaptive','nf4','uniform')
SHAPES=[(4096,4096),(4096,11008),(11008,4096),(4096,14336),(14336,4096)]
def check(value,reason):
    if not value:
        raise RuntimeError(reason)
def read(name):
    return json.loads((R/name).read_text())
def close(a,b):
    check(math.isclose(a,b,rel_tol=1.e-8,abs_tol=1.e-10),f'{a} differs from {b}')
@lru_cache(None)
def trace(stage):
    path=R/'power'/(stage+'.csv')
    if not path.exists():
        path=R.parent/'logs'/(stage+'_power.csv')
    with path.open() as f:
        rows=[(float(r['time']),float(r['power_w']),int(r['mib'])) for r in csv.DictReader(f)]
    ts=[t for t,w,m in rows]
    check(ts==sorted(ts) and min(w for t,w,m in rows)>0,'power trace')
    return ts,rows

def integrate(stage,row):
    ts,samples=trace(stage)
    a,b=row['start'],row['end']
    data=samples[bisect_left(ts,a):bisect_right(ts,b)]
    check(len(data)==row['samples']>=2 and row['units']>0,'window')
    edges=[a]+[(l[0]+r[0])/2 for l,r in zip(data,data[1:])]+[b]
    j=sum((r-l)*w for (_,w,m),l,r in zip(data,edges,edges[1:]))
    close(row['seconds'],b-a)
    close(row['energy_wh_run'],j/3600)
    close(row['nvml_avg_power_w'],j/(b-a))
    close(row['energy_j_per_tok'],j/row['units'])
    close(row['energy_tok_per_j'],row['units']/j)
    close(row['energy_mj_per_vec'],1000*j/row['units'])
    check(row['board_peak_mib']==max(m for t,w,m in data),'peak')
def stage_check(stage):
    row=read(stage+'.stage.json')
    check(row['completed'] and row['final_allocated_bytes']==0 and int((R/(stage+'.exit')).read_text())<50,'teardown')
    check(row['board_peak_mib']<=(1536 if stage=='audit' else 5632),'peak')
    integrate(stage,row)
    return row

def sweep():
    rows=[]
    for i,(n,k) in enumerate(SHAPES):
        name='grid'+str(i)
        part=read(name+'.json')
        check(len(part)==192 and sum(x['units'] for x in part)==stage_check(name)['units'],'grid coverage')
        idx={(r['cache'],r['b'],r['method']):r for r in part}
        for cache in ('hot','flush'):
            for b in range(1,17):
                best=min(idx[cache,b,t]['us'] for t in ('gemm','linear'))
                for method in ('A','B','v1','scalar','gemm','linear'):
                    r=idx[cache,b,method]
                    check((r['n'],r['k'])==(n,k),'shape')
                    integrate(name,r)
                    close(r['ratio'],best/r['us'])
                    packed=method not in ('gemm','linear')
                    size=n*k*(34/64 if packed else 2)+b*(2*k+n*(4 if packed else 2))
                    close(r['gb_s'],size/r['us']/1000)
                    if packed:
                        check(r['bitdiff']==0 and max(r['linf'],r['l2'])<=1.e-5,'parity')
        rows+=part
    for t in ('A','B','v1','scalar','gemm','linear'):
        for cache in ('hot','flush'):
            s=[r for r in rows if r['method']==t and r['cache']==cache]
            def span(b,key):
                values=[r[key] for r in s if r['b']==b]
                return f'{min(values):.4f} to {max(values):.4f}'
            cross=[min([r['b'] for r in s if (r['n'],r['k'])==shape and r['ratio']<=1] or [17]) for shape in SHAPES]
            print(t,cache,'B1 GB/s',span(1,'gb_s'),'ratios',span(1,'ratio'),span(4,'ratio'),'first loss',cross)
    import statistics
    selection=read('selection.json')
    for design in ('A','B'):
        score=statistics.geometric_mean(r['ratio'] for r in rows if r['method']==design and r['b'] in (1,2,4,8,16))
        close(selection['ratios'][design],score)
    check(selection['best']==max(selection['ratios'],key=selection['ratios'].get),'selection')
    recorded_projection(rows)
    return rows

def published_rows(section):
    """Read the displayed rows from the archived report, preserving precision."""
    report=(R.parent/'BENCHMARK.md').read_text()
    block=report.split('## '+section+'\n',1)[1].split('\n## ',1)[0]
    lines=[line for line in block.splitlines() if line.startswith('|')]
    return [tuple(cell.strip() for cell in line.strip('|').split('|')) for line in lines[2:]]


def recorded_projection(rows):
    expected=published_rows('Projection grid')
    actual=[]
    for method in ('A','B','v1','scalar','gemm','linear'):
        for cache in ('hot','flush'):
            group=[r for r in rows if r['method']==method and r['cache']==cache]
            def span(b,key):
                values=[r[key] for r in group if r['b']==b]
                return f'{min(values):.3f}–{max(values):.3f}'
            dense=method in ('gemm','linear')
            cross='/'.join(str(min([r['b'] for r in group if
                (r['n'],r['k'])==shape and r['ratio']<=1] or [17])) for shape in SHAPES)
            wins=sum(r['ratio']>1 for r in group if r['b'] in (1,2,4,8,16))
            actual.append((method,cache,span(1,'us'),span(1,'gb_s'),
                           span(1,'nvml_avg_power_w'),span(1,'energy_mj_per_vec'),
                           span(1,'ratio'),span(4,'ratio'),'' if dense else cross,str(wins)))
    check(actual==expected,'published projection table')


def recorded_generation(name,rows,teacher):
    label={'fp16':'FP16','adaptive':'LUT A','adaptive_B':'LUT v2',
           'nf4':'NF4 A','nf4_B':'NF4','uniform':'Uniform'}[name]
    expected=[r for r in published_rows('Greedy generation') if r[0]==label]
    actual=[]
    for r,t in zip(rows,teacher):
        profile=r.get('profile_ms_step')
        share='' if r['mode']=='graph' or not profile else f"{100*profile['proj']/sum(profile.values()):.1f}"
        actual.append((label,r['mode'],str(r['b']),str(r['p']),
                       f"{r['wall_tps']:.2f}",f"{r['event_tps']:.2f}",
                       f"{r['energy_mj_per_vec']:.2f}",f"{r['energy_tok_per_j']:.3f}",
                       f"{r['wall_tps']/t['wall_tps']:.3f}",
                       f"{r['energy_tok_per_j']/t['energy_tok_per_j']:.3f}",share))
    check(actual==expected,name+' published generation table')


def recorded_clock(g,clock):
    actual=[]
    for name in ('oracle','calibrated','residual','entropy'):
        m=clock['metrics'][name]
        a,b=m['calibration'],m['heldout']
        actual.append((name,str(a['flips']),str(b['flips']),str(b['skipped']),
                       f"{b['saved_pct']:.6f}"))
    check(actual==published_rows('Exit tests'),'published exit table')
    check((f"{g['pr']:.3f}",g['r99'],f"{g['centered_pr']:.3f}",g['centered_r99'])
          ==('2.776',894,'20.216',1120),'published spectrum summary')


def recorded_quality(name, q):
    # Compare the published table, rounded to its displayed precision.
    expected = {
        'fp16':('8.2069911','0.0000000','100.00000','100.00000','100.00000',3087428608,0),
        'adaptive':('8.7214247','0.0664485','89.20898','86.58203','99.46289',1163078656,44096),
        'nf4':('8.6431492','0.0735265','87.64648','85.32715','99.41406',1163078656,42048),
        'uniform':('9.1983554','0.1284851','82.91016','80.41504','98.68164',1163078656,42048),
    }
    key=name.removesuffix('_B')
    actual=tuple(f"{q[k]:.{precision}f}" for k, precision in
                 [('ppl',7),('kl',7),('top1',5),('top5_overlap',5),('teacher_in_top5',5)])
    check(actual+(q['weight_bytes'],q['auxiliary_bytes'])==expected[key],
          name+' published quality/weight table')

def recorded_fidelity(rows):
    expected = {
        'adapter':(18,'0.079630','0.080015','0.994772','0.089898','0.099257','0.127020'),
        'full_attention':(12,'0.079525','0.074174','0.997087','0.084063','0.091011','0.114414'),
        'head':(1,'0.079411','0.074146','0.997082','0.084079','0.088974','0.108275'),
        'linear_attention':(21,'0.079307','0.062402','0.997699','0.071240','0.074100','0.090227'),
        'loop':(7,'0.080152','0.082085','0.994067','0.092811','0.111805','0.150768'),
        'mlp':(6,'0.079236','0.079339','0.996841','0.090881','0.092181','0.111671'),
        'all':(65,'0.079523','0.073316','0.996296','0.083108','0.090147','0.113658'),
    }
    for family, values in expected.items():
        group = rows if family=='all' else [r for r in rows if r['family']==family]
        actual = tuple(f"{mean(r['scores'][t][k] for r in group):.6f}" for t,k in
                       [('adaptive','weight_rel'),('adaptive','output_rel'),('adaptive','cosine'),
                        ('v3','output_rel'),('nf4','output_rel'),('uniform','output_rel')])
        check((len(group),)+actual==values, family+' published fidelity table')
    wins=sum(r['scores']['adaptive']['output_rel']==
             min(s['output_rel'] for s in r['scores'].values()) for r in rows)
    check(wins==64, 'adaptive published 64/65 wins')

def recorded_retrieval(t,n,rows):
    expected={('self',0):(640,640),('raw',0):(4,19),('shared',0):(640,640),
              ('shuffle',0):(6,31),('fit',16):(37,130),('fit',32):(61,176),
              ('fit',64):(86,226),('fit',128):(158,311),('fit',256):(398,580),
              ('fit',512):(627,640),('fit',1024):(640,640),('fit',1536):(640,640)}
    check(all(0<=r['top1']<=r['top5']<=r['total']==128 for r in rows),'retrieval ranges')
    check((sum(r['top1'] for r in rows),sum(r['top5'] for r in rows))==expected[t,n],
          'published retrieval table '+str((t,n)))

def decoder():
    teacher=read('fp16.decode.json')
    for name in ARMS+(('adaptive_B','nf4_B') if read('selection.json')['best']=='B' else ()):
        q=read(name+'.quality.json')
        close(q['ppl'],math.exp(q['nll']))
        recorded_quality(name, q)
        check(q['tokens']==4096 and q['packed_layers']==(0 if name=='fp16' else 196),'coverage')
        check(0<=q['top1']<=q['teacher_in_top5']<=100 and 0<=q['top5_overlap']<=100 and q['kl']>=0,'quality')
        rows=read(name+'.decode.json')
        check(len(rows)==8 and sum(r['units'] for r in rows)==stage_check(name)['units'],'decode')
        seen={}
        for r,t in zip(rows,teacher):
            b,p=r['b'],r['p']
            check((b,p,r['mode'])==(t['b'],t['p'],t['mode']) and r['units']==b*64,'pair')
            check(r['kv_bytes']==28*2*b*2*(p+64)*128*2,'cache')
            check(seen.setdefault((b,p),r['digest'])==r['digest'],'replay tokens')
            integrate(name,r)
            close(r['wall_tps'],r['units']/r['seconds'])
            close(r['event_tps']*r['event_ms_tok'],1000)
            print(name,b,p,r['mode'],round(r['wall_tps'],3),round(r['energy_tok_per_j'],4),
                  round(r['wall_tps']/t['wall_tps'],4),round(r['energy_tok_per_j']/t['energy_tok_per_j'],4))
        check(len(seen)==4,'prompt grid')
        recorded_generation(name,rows,teacher)

def audit():
    rows=read('blueprint.json')['matrices']
    recorded_fidelity(rows)
    check(len(rows)>=24 and stage_check('audit')['units']==len(rows)*512,'matrix coverage')
    for r in rows:
        check(sum(r['mode_groups'])*64==r['n']*r['k'],'groups')
        for s in r['scores'].values():
            close(s['bytes']*8/(r['n']*r['k']),s['bpw'])
    for t in ('adaptive','v3','nf4','uniform'):
        print(t,*[mean(r['scores'][t][k] for r in rows if r['scores'][t][k] is not None)
                  for k in ('weight_rel','output_rel','cosine')])

def recalculate_clock():
    d=read('clock_inputs.json')
    clock=read('clock.json')
    decisions={key:[27]*1024 for key in clock['metrics']}
    for l in range(27):
        m,a,h,r,w=(d[key][l] for key in ('margin','delta','entropy','residual','changed'))
        factor=max(a[i]/max(r[i],1.e-30) for i in range(512))
        close(factor,clock['factor'][l])
        def limit(v):
            return min([v[i] for i in range(512) if w[i]] or [math.inf])
        entropy,residual=limit(h),limit(r)
        for i in range(1024):
            for key,stop in [('oracle',m[i]>2*a[i]),('calibrated',m[i]>2*factor*r[i]),
                             ('entropy',h[i]<entropy),('residual',r[i]<residual)]:
                if stop and decisions[key][i]==27:
                    decisions[key][i]=l
    for key,t in decisions.items():
        for split,start in (('calibration',0),('heldout',512)):
            row=clock['metrics'][key][split]
            check(row['stops']==[t[start:start+512].count(l) for l in range(28)],'stopping histogram')
            check(row['flips']==sum(d['changed'][t[i]][i] for i in range(start,start+512)),'flip count')

def states():
    recalculate_clock()
    stage_check('states')
    for name,m in read('clock.json')['metrics'].items():
        for r in m.values():
            check(len(r['stops'])==28 and sum(r['stops'])==512 and sum(r['wrong_by_layer'])==r['flips'],'stops')
            close(sum((27-i)*n for i,n in enumerate(r['stops']))*100/(512*28),r['saved_pct'])
        check(name!='oracle' or m['heldout']['flips']==0,'oracle')
        print(name,m['heldout']['flips'],m['heldout']['saved_pct'])
    g=read('gauge.json')
    v=[a*a for a in g['spectrum']]
    check(len(v)==1536 and v==sorted(v,reverse=True),'spectrum')
    close(sum(v)**2/sum(t*t for t in v),g['pr'])
    check(sum(v[:g['r99']-1])<.99*sum(v)<=sum(v[:g['r99']]),'energy rank')
    centered=[a*a for a in g['centered_spectrum']]
    close(sum(centered)**2/sum(t*t for t in centered),g['centered_pr'])
    n=g['centered_r99']
    check(sum(centered[:n-1])<.99*sum(centered)<=sum(centered[:n]),'centred energy rank')
    check(max(r.get('probe_residual',0) for r in g['rows'])<1.e-8,'paired fit')
    recorded_clock(g,read('clock.json'))
    print('ranks',g['pr'],g['r99'])
    for t,n in [('self',0),('raw',0),('shared',0),('shuffle',0)]+[('fit',n) for n in (16,32,64,128,256,512,1024,1536)]:
        rows=[r for r in g['rows'] if r['method']==t and r['n']==n]
        check(len(rows)==5 and {r['seed'] for r in rows}==set(range(5)),'seeds')
        recorded_retrieval(t,n,rows)
        print(t,n,sum(r['top1'] for r in rows),sum(r['top5'] for r in rows),'of 640')

if __name__=='__main__':
    sweep()
    decoder()
    audit()
    states()
