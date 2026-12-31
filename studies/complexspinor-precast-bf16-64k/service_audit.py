"""Integer performance tests, paired byte streams, and GPU operation inventory."""
from collections import Counter
from decimal import Decimal as D
from statistics import median
import struct
from auditlib import loss_pair,probe_count,check,sha,read,packed,power,wins,stats,MIB
from design import SEEDS,BATCHES,REF

ARMS=('A','Ap','C','Cp','unfused','fused','np','cal','cp2')
HEAD={'unfused':'nl5','fused':'nl5','np':'nl5','cal':'cal','cp2':'cal'}
PRE={'Ap':'A','Cp':'C','np':'fused','cp2':'cal'}
EXTRA=2*(4*(256*768+768+256*256+256+256*512+512+512*256+256)+256*256+256)

def profile(tables):
    rows=packed('profile')
    check(len(rows)==45 and [(x['b'],x['arm']) for x in rows]==[(b,k) for b in BATCHES for k in ARMS],'profile grid')
    for row in rows:
        r={k:row[k] for k in ('b','arm','term')}
        reps=row['replays']
        check(len(reps)==3 and len({len(p) for p in reps})==1 and min(len(p) for p in reps)>0,'profile')
        per=[sum(v for k,v in p) for p in reps]
        fused=[v for p in reps for k,v in p if 'nl5_step' in k]
        check(len(fused)==(3 if r['arm'] in ('fused','np','cal','cp2') else 0),'one kernel per graph')
        tables['PROFILE'].append(dict(**r,operations=len(reps[0]),mean_device_ns=D(sum(per))/3,
             mean_router_ns=D(sum(fused))/3 if fused else ''))
        for name,count,ns in row['aten']:
            tables['ATEN'].append(dict(**r,op=name,calls=count,self_device_ns=ns))
        for j,ops in enumerate(zip(*reps)):
            check(len({k for k,v in ops})==1,'stable operation sequence')
            tables['DEVICE_OPS'].append(dict(**r,index=j,kernel=ops[0][0],
                                            mean_ns=D(sum(v for k,v in ops))/3))

def differences(a,b):
    check(len(a)==len(b),'stream dimensions')
    if a==b:
        return 0
    return sum(x!=y for x,y in zip(a,b))

def probe(a):
    actual,bulk=[bytes.fromhex(a[k]) for k in ('actual','bulk')]
    check(a['steps']==160 and len(actual)==len(bulk)==5120 and
          sha(struct.pack('<5120q',*actual))==a['pin'] and
          a['writes']==actual[2560:].count(1) and a['queries']==actual[2560:].count(2) and
          a['copies']==2560-actual[:2560].count(0) and
          a['mismatches']==differences(actual,bulk),'probe consistency')
    probe_count(actual,bulk,a["mismatches"])
    return actual

def steps(actual,bulk,b,claimed):
    check(len(actual)==len(bulk)==96*b,'32 times 3')
    counts=[0,0,0]
    if actual!=bulk:
        for j,(x,y) in enumerate(zip(actual,bulk)):
            counts[(j%96)//32]+=int(x!=y)
    check(claimed==counts,'greedy/copy/action reconciliation')
    return counts

def f32(bits):
    check(0<=bits<2139095040,'finite absolute delta')
    e=bits>>23
    return D(bits%8388608+(8388608 if e else 0))*D(2)**(max(1,e)-150)

def rates(rows,b):
    for arm,r in rows.items():
        r['us']=D(r['ns'])*b/r['tokens']/1000
    for arm,r in rows.items():
        r['overhead_us']=r['us']-rows['Cp']['us']
        r['speedup']=rows[PRE.get(arm,arm)]['us']/r['us']
        r['peak_MiB']=D(r['peak'])/MIB
        for ref in ['A','Ap']:
            r['beat_'+ref]=wins(r,rows[ref])
        r['both']=int(r['beat_A'] and r['beat_Ap'])

def serving(plan,seed,tables,service,sources):
    d=packed('D'+str(seed))
    sensitivity=packed('FP'+str(seed))
    check([(r['arm'],r['b']) for r in sensitivity]==[(k,b) for k in ('np','cp2') for b in BATCHES],
          'FP32 paired grid')
    fp={(r['arm'],r['b']):bytes.fromhex(r['stream']) for r in sensitivity}
    check(seed==d['seed'] and not d['reduced'] and not d['tf32'] and d['tiling']==['qkv',64],'serving policy')
    met=power('serving_'+str(seed),True,tables)
    check(len(met)==len(d['cells'])==45 and set(d['probes'])=={'fused','np','cal','cp2'},'serving coverage')
    for mode,test in d['probes'].items():
        ref=probe(test['reference'])
        got=probe(test['fused'])
        if mode in PRE:
            check(test==d['probes'][PRE[mode]],'probe precast parity')
        tables['PROBES'].append(dict(seed=seed,arm=mode,positions=2560,online=differences(got,ref),
                **{k:test['fused'][k] for k in ('mismatches','writes','queries','copies')}))
    previous={}
    for i,b in enumerate(BATCHES):
        cells=d['cells'][i*9:(i+1)*9]
        start=(i+SEEDS.index(seed))%9
        check(tuple(r['arm'] for r in cells)==ARMS[start:]+ARMS[:start],'rotation')
        index={c['arm']:c for c in cells}
        rows={}

        for arm in ARMS:
            c=index[arm]
            core='A' if arm in ('A','Ap') else 'C'
            check(c['batch']==b and c['core']==plan['cores'][core+str(seed)]['final'] and
                c['head']==sources.get(HEAD.get(arm)),'serving weight')
            check('oom' not in c,'OOM counts as nonwin, needs reporting')
            stream=bytes.fromhex(c['stream'])
            check(len(stream)==b*(96 if arm in HEAD else 32) and
                  c['prefix']==sha(b''.join(u['raw'] for u in service[:b])) and
                  c['eager']==c['warm']==sha(stream),'capture consistency')
            check(0<c['cache']<=c['peak']<6656*MIB and c['reserved']>=c['peak'],'live peak')
            check(c['extra']==(EXTRA if arm in PRE else 0),'symmetric cache')
            if arm in PRE:
                old=bytes.fromhex(index[PRE[arm]]['stream'])
                tables['PRECAST'].append(dict(seed=seed,B=b,arm=arm,extra=c['extra'],bytes=len(stream),
                    differences=differences(stream,old),**{k:int(c[k]!=index[PRE[arm]][k]) for k in ('hidden','logits','terminal')}))
            if arm in ('np','cp2'):
                other=fp[arm,b]
                check(len(stream)==len(other),'fp32 shape')
                n=[0,0,0]
                for j in range(b):
                    x,y=[s[96*j:96*(j+1)] for s in (stream,other)]
                    check(max(y[64:])<=2 and all(not v or v==y[t] for t,v in enumerate(y[32:64])),
                          'FP32 action and copy binding')
                    diffs=[[t for t in range(32) if x[i+t]!=y[i+t]] for i in (0,32,64)]
                    for channel,offsets in enumerate(diffs):
                        n[channel]+=len(offsets)
                    # Store each compared batch row, including completely identical rollouts.
                    tables['FP32_ROWS'].append(dict(seed=seed,B=b,arm=arm,row=j,
                        initial_span_diff=int(x[32:39]!=y[32:39]),
                        **{key:' '.join(map(str,offsets)) for key,offsets in
                           zip(('greedy_steps','copy_steps','action_steps'),diffs)}))
                tables['FP32'].append(dict(seed=seed,B=b,arm=arm,positions=b*32,greedy=n[0],copy=n[1],action=n[2]))
            if arm in HEAD:
                gr,cp,ac=steps(stream,bytes.fromhex(c['bulk']),b,c['diffs'])
                other=index['unfused']['stream'] if arm in ('fused','np','unfused') else index['cp2']['reference']
                init=0
                for j,u in enumerate(service[:b]):
                    chunk=stream[j*96:j*96+96]
                    check(max(chunk[64:])<=2 and all(not v or v==chunk[k] for k,v in enumerate(chunk[32:64])),'copy override')
                    init+=int(chunk[32:39]!=u[HEAD[arm]].ljust(7,b'\0'))
                bits=struct.unpack(f'<{b*32}I',bytes.fromhex(c['deltas']))
                dense=max(v for j,v in enumerate(bits) if not stream[j//32*96+32+j%32])
                check(f32(max(bits))==c['max_abs'] and f32(dense)==c['max_dense'],'logit summaries')
                overlap=previous.get(arm,b'')
                cross=sum(overlap[j:j+96]!=stream[j:j+96] for j in range(0,len(overlap),96))
                previous[arm]=stream
                tables['PARITY'].append(dict(seed=seed,B=b,arm=arm,positions=32*b,greedy=gr,copy=cp,action=ac,
                    initial=init,reference=differences(stream,bytes.fromhex(other)),shared=len(overlap)//96,
                    cross=cross,max_abs=c['max_abs'],max_dense=c['max_dense'],changed_vectors=sum(v!=0 for v in bits)))
            m=met[arm+'/'+str(b)]
            rows[arm]=dict(seed=seed,B=b,arm=arm,peak=c['peak'],cache=c['cache'],state=c['aux'],**m)
        rates(rows,b)
        tables['SERVING'].extend(rows.values())

def pool(tables):
    for b in BATCHES:
        rows={}
        for arm in ARMS:
            data=[r for r in tables['SERVING'] if r['arm']==arm and r['B']==b]
            check(len(data)==3,'three seeds')
            info=stats(*(sum(r[k] for r in data) for k in ('ns','twice_mw_ns','tokens')))
            rows[arm]=dict(B=b,arm=arm,peak=max(r['peak'] for r in data),wins=sum(r['both'] for r in data),**info)
        rates(rows,b)
        tables['POOLED'].extend(rows.values())
    results={}
    for arm in ('fused','np','cal','cp2'):
        r=[x for x in tables['PARITY'] if x['arm']==arm]
        p=[x for x in tables['PROBES'] if x['arm']==arm]
        n={k:sum(x[k] for x in r) for k in ('greedy','copy','action','initial','reference','cross')}
        n['probes']=sum(x['mismatches']+x['online'] for x in p)
        check(sum(x['positions'] for x in p)==7680 and sum(x['positions'] for x in r)==22368 and
              sum(x['shared'] for x in r)==315,'coverage')
        results[arm]=dict(mismatch=n,wins=[x['wins'] for x in tables['POOLED'] if x['arm']==arm])
    return results
