"""Independently reconstruct byte tapes and counterfactuals from raw event logs."""
from collections import Counter,defaultdict
from statistics import median
from decimal import Decimal as D
import hashlib
from auditlib import check,replay,match,bind_target,packed,sha,MIB
from service_audit import EXTRA
from design import TASKS,LONG,SEEDS,split,generate,names,PAIRS
import prose,lengths

ARMS=('A','C','nl5','cal')
HORIZONS=(2048,4096,8192,*LONG)

def score(ev,raw,meta,answer):
    fifo={}
    allwrites={}
    facts={}
    count=Counter(no_write=0,swapped=0,other_wrong=0,off=0,evictions=0)
    positions={e[0] for e in meta['gold'][:-1]}
    # Descriptive error taxonomy. It never participates in inference.
    committed={j:(x,r,y) for j,x,r,y in ev if y}
    for j,x,r,y in meta['gold'][:-1]:
        if j not in committed:
            count['no_write']+=1
        elif committed[j]==(y,r,x):
            count['swapped']+=1
        elif committed[j]!=(x,r,y):
            count['other_wrong']+=1
    prev=-1
    for j,x,r,y in ev:
        check(prev<j<len(raw) and raw[j] in b'.?!\n' and 1<=len(x)<=7 and x.isalpha() and
              1<=len(r)<=4 and set(r)<={0,1,2},'long event')
        prev=j
        if y:
            check(len(r)==1 and len(y)<=7 and y.isalpha(),'write')
            key=x,r[0]
            if key not in fifo and len(fifo)==32:
                del fifo[next(iter(fifo))]
                count['evictions']+=1
            fifo[key]=allwrites[key]=y
            if j in positions:
                facts[key]=y
            else:
                count['off']+=1
    def lookup(table):
        if not ev or ev[-1][0]!=len(raw)-1 or ev[-1][-1]:
            return ''
        node=ev[-1][1]
        for rel in ev[-1][2]:
            node=table.get((node,rel),'')
        return node
    span=lookup(fifo)
    check(span==replay(ev).get(len(raw)-1,'') and answer.startswith(span.encode()),'span binding')
    hit=answer.startswith(meta['target'].encode())
    missed=not hit and lookup(allwrites)==meta['target']
    count.update(total=1,hits=int(hit),fifo_miss=int(missed),strict_miss=int(missed and lookup(facts)==meta['target']),
                 evicted_rows=int(count['evictions']>0),gold_edges=sum(e in ev for e in meta['gold'][:-1]),
                 queries=int(meta['gold'][-1] in ev))
    check(sum(count[x] for x in ('gold_edges','no_write','swapped','other_wrong'))==16,'fact accounting')
    return count

def sparse(tape,t,rows=1):
    out=bytearray(2*t*rows)
    prev=-1
    for point in tape:
        i,j,copy,action=point if rows>1 else [0,*point]
        pos=i*t+j
        check(prev<pos<rows*t and 0<=j<t and (copy or action) and 0<=action<=2,'tape position')
        out[2*pos:2*pos+2]=bytes([copy,action])
        prev=pos
    return out

def event_tape(ev,t):
    out=bytearray(2*t)
    for j,x,r,y in ev:
        out[2*j+1]=1 if y else 2
    for j,s in replay(ev).items():
        for i,x in enumerate(s.encode()):
            if i+j<t:
                out[2*(i+j)]=x
    return out

def compare(a,b):
    check(len(a)==len(b) and len(a)%2==0,'tape length')
    if a==b:
        return [0,0]
    return [sum(x!=y for x,y in zip(a[j::2],b[j::2])) for j in range(2)]

def decisions(c,t):
    tape=sparse(c['nonzero'],t)
    ref=event_tape(c['bulk'],t)
    check(c['fused']==sha(tape) and c['expected']==sha(ref) and event_tape(c['events'],t)==tape,'tape replay')
    diff=compare(tape,ref)
    check(diff==c['differences'],'tape differences')
    return Counter(copy=diff[0],action=diff[1],operand_rows=int(c['events']!=c['bulk']),positions=t)

def online(row,raw,t,tables):
    check(row['inputs']==sha(b''.join(raw)),'online inputs')
    n=t+7
    streams={}
    for k in ['fused','bulk','online']:
        d=row[k]
        streams[k]=sparse(d['sparse'],n,len(TASKS))
        match(streams[k],d['pin'],'online tape')
    check(streams['bulk']==b''.join(event_tape(ev,n) for ev in row['events']),'bulk replay')
    a,b=compare(streams['fused'],streams['online'])
    c,d=compare(streams['fused'],streams['bulk'])
    tables['ONLINE'].append(dict(seed=row['seed'],T=t,arm=row['arm'],positions=n*6,copy=a,action=b,bulk_copy=c,bulk_action=d))

def timing(tables,seed,t,arm,timer):
    check(len(timer['ns'])==5 and min(timer['ns'])>0 and 0<timer['peak']<=timer['reserved']<7200*MIB,'long timing')
    ns=median(timer['ns'])
    tables['TIMING'].append(dict(seed=seed,T=t,arm=arm,B=1,median_ns=ns,ms=D(ns)/10**6,
        tok_s=D(t+7)*10**9/ns,peak=timer['peak'],MiB=D(timer['peak'])/MIB,reserved=timer['reserved']))

def reduce_long(plan,tables,sources):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    total=defaultdict(Counter)
    h=hashlib.sha256()
    records=packed('online')
    audit={(r['seed'],r['t'],r['arm']):r for r in records}
    check(len(audit)==len(records)==18,'independent online coverage')
    for seed in SEEDS:
        for t in HORIZONS:
            a,s=[packed(f'{z}{seed}-{t}') for z in 'AS']
            for core,data in [('A',a),('C',s)]:
                check(data['seed']==seed and data['t']==t and data['core']==plan['cores'][core+str(seed)]['final']
                   and data['extra']==EXTRA and len(data['cells'])==(6 if t in LONG else 0),'scaling checkpoint')
            check(s['heads']=={k:sources[seed][k] for k in ('nl5','cal')},'long heads')
            timing(tables,seed,t,'A',a['timing'])
            for arm in ARMS[1:]:
                timing(tables,seed,t,arm,s['timing'][arm])
            if t not in LONG:
                continue
            samples=[]
            for i,task in enumerate(TASKS):
                ac,sc=a['cells'][i],s['cells'][i]
                check(ac['task']==sc['task']==task and len(ac['answers'])==len(ac['pins'])==len(sc['rows'])==2*PAIRS and
                      0<ac['peak']<7200*MIB and 0<sc['audit_peak']<7200*MIB,'paired groups')
                counts=defaultdict(Counter)
                for j,(raw,m) in enumerate(generate(seed+580000,t,task,pool,vocab)):
                    h.update(raw)
                    if not j:
                        samples.append(raw+b' '*7)
                    bind_target(m['gold'],t,m['target'])
                    r=sc['rows'][j]
                    check(ac['pins'][j]==r['pin']==m['pin'],'long prompt')
                    if j%2:
                        edits=[p for p,(x,y) in enumerate(zip(prev,raw)) if x!=y]
                        check(edits and max(edits)-min(edits)<7 and target!=m['target'],'edit')
                    else:
                        prev=raw
                        target=m['target']
                    for arm in ARMS:
                        code=ac['answers'][j] if arm=='A' else r['out'][arm]
                        answer=bytes.fromhex(code)
                        check(len(answer)==7,'feedback')
                        if arm in ('A','C'):
                            counts[arm].update(total=1,hits=int(answer.startswith(m['target'].encode())))
                        else:
                            c=r['checks'][arm]
                            q=score(c['events'],raw,m,answer)
                            q.update(decisions(c,t))
                            q['hidden_rows']=int(r['hidden']!=r['bulk_hidden'])
                            if arm=='nl5':
                                base=q
                            else:
                                q.update(gained=int(q['hits']>base['hits']),lost=int(q['hits']<base['hits']),
                                    fifo_rescued=base['fifo_miss']*q['hits'])
                            counts[arm].update(q)
                for arm in ARMS:
                    tables['LONG_SEEDS'].append(dict(seed=seed,T=t,task=task,arm=arm,**counts[arm]))
                    for key in [task,'all']:
                        total[t,arm,key].update(counts[arm])
            for arm in ('nl5','cal'):
                online(audit[seed,t,arm],samples,t,tables)
    for (t,arm,task),c in total.items():
        check(c['total']==(1152 if task=='all' else 192),'suite coverage')
        tables['LONG'].append(dict(T=t,task=task,arm=arm,**c))
    return h.hexdigest()
