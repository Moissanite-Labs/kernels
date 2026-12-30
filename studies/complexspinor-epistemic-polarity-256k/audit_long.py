"""Reconstruct native events, online state, counterfactuals, and empirical tails."""
from collections import Counter,defaultdict
from statistics import mean,pstdev
import math
from design import SEEDS,TASKS,LONG,names,generate,split,sha
from margin import margin,score_events
from policies import ARMS,EPI,select
from clauses import poison
from context import OLD
import json,gzip
from replay import replay,emitted,table
from storage import read,check
import prose

def compare_event(seed,x,e,native=True):
    j,src,rels,dst,s=e[:5]
    check(0<=j<len(x) and x[j] in b'.!?\n' and 1<=len(src)<=7 and src.isalpha()
          and 1<=len(rels)<=4 and set(rels)<={0,1,2},'event domain')
    if dst:
        check(1<=len(dst)<=7 and dst.isalpha() and len(rels)==1 and math.isfinite(s) and
              (not native or abs(s-margin(seed,rels[0],x[j]))<3e-6),'write margin')
    else: check(s==0,'query margin')

def eventcheck(seed,x,ev,native=True):
    prev=-1
    for e in ev:
        check(e[0]>prev,'monotonic event')
        compare_event(seed,x,e,native)
        prev=e[0]


def check_epi(row,x,delta):
    check(row['pin']==sha(x) and set(row['out'])==set(row['spans'])==set(ARMS),'prompt')
    events=row['events']
    check(all(len(e)==7 and math.isfinite(e[6]) for e in events),'gate scores')
    ev=select(events,EPI,delta,x)
    tab,reads,slots=replay(ev,EPI)
    check(slots==[e[5] for e in ev] and table(tab,EPI)==row['table'],'terminal memory')
    tape=bytearray(len(x)*2)
    for j,a,c,b,*_ in ev:tape[2*j+1]=1 if b else 2
    for j,s in reads.items():
        for k,z in enumerate(s.encode()[:len(x)-j]):tape[2*(j+k)]=z
    check(sha(tape)==row['tape'] and reads.get(len(x)-1,'')==row['spans'][EPI],'dense tape')
    return ev

def compare_bulk(raw,row,delta,x):
    check(raw['pin']==row['pin'] and len(raw['native'])==len(raw['scores']),'bulk pin')
    ev=row['events']
    native=sum(a[:4]!=b[:4] for a,b in zip(ev,raw['native']))+abs(len(ev)-len(raw['native']))
    epi=select(ev,EPI,delta,x)
    changed=sum(a[:4]!=b[:4] for a,b in zip(epi,raw['epi']))+abs(len(epi)-len(raw['epi']))
    check(raw['epi']==[z for z,s in zip(raw['native'],raw['scores']) if not z[3] or s>=delta['threshold']],'bulk filter')
    a,b,c=replay(raw['epi'],EPI)
    return dict(events=len(ev),writes=sum(bool(e[3]) for e in ev),native_diffs=native,epi_diffs=changed,
        slot_diffs=sum(a!=b[5] for a,b in zip(c,epi))+abs(len(c)-len(epi)),read_diffs=int(b.get(len(x)-1,'')!=row['spans'][EPI]),
        s5_max=max((abs(u[4]-v[4]) for u,v in zip(ev,raw['native'])),default=0),
        logit_max=max((abs(u[6]-v) for u,v in zip(ev,raw['scores']) if u[3]),default=0))

def long(ctx,tables,seeds=SEEDS,diagnostic=True):
    vocab=ctx.test_names
    pool=prose.pool(split(ctx.plan,'test'))
    totals=defaultdict(Counter)
    for seed in seeds:
        delta=ctx.delta[seed]
        if diagnostic:refs=iter(read(f'X{seed}')['cells'])
        for t,pairs in zip(LONG,ctx.plan['long']['pairs']):
            data=read(f'L{seed}-{t}')
            ctx.model(data,seed,EPI)
            old=json.loads(gzip.decompress((OLD/f'raw/L{seed}-{t}.gz').read_bytes()))
            check(data['seed']==seed and data['t']==t and len(data['cells'])==6,'ladder')
            for cell,prior,task in zip(data['cells'],old['cells'],TASKS,strict=True):
                check(cell['task']==task==prior['task'] and len(cell['data'])==1+(t!=32768),'task')
                examples=list(generate(seed+580000,t,task,pool,vocab,count=pairs))
                baseline=[]
                for branch,rows in enumerate(cell['data']):
                    kind='poison' if branch else 'clean'
                    for i,((x,m),row,previous) in enumerate(zip(examples,rows,prior['rows'],strict=True)):
                        check(sha(x)==previous['pin']==m['pin'],'parent prompt')
                        labels=[]
                        if branch:
                            x,labels=poison(x,m,vocab,i//2)
                            check(all(x[e[0]]==46 and e[1:3]==[m['gold'][-1][1],m['gold'][-1][2][:1]] and e[3]!=m['target'] for e in labels),'decoy key')
                        ctx.test.add(row['pin'])
                        eventcheck(seed,x,row['events'],False)
                        epi=check_epi(row,x,delta)
                        if not i and diagnostic:
                            z=next(refs)
                            check((z['t'],z['task'])==(t,task),'bulk order')
                            tables['BULK'].append(dict(seed=seed,T=t,task=task,condition=kind,**compare_bulk(z,row,delta,x)))
                        if not branch:
                            baseline.append({})
                            check([e[:5] for e in row['events']]==[e[:5] for e in previous['checks']['SPANCONF-32']['events']],'native continuity')
                        hops=len(m['gold'][-1][2])
                        groups=['all',task]+(['multi'] if hops>=2 else [])
                        intended={e[0]:e for e in labels}
                        native={e[0] for e in row['events'] if e[0] in intended and e[:4]==intended[e[0]][:4]}
                        for k in ARMS:
                            ev=epi if k==EPI else select(row['events'],k,delta,x)
                            tab,rd,slots=replay(ev,k)
                            span=rd.get(t-1,'')
                            out=bytes.fromhex(row['out'][k])
                            check(len(out)==7 and out.startswith(span.encode()) and span==row['spans'][k],'lookup')
                            hit=int(out.startswith(m['target'].encode()))
                            if not branch:
                                baseline[i][k]=hit
                                if k in ARMS[:4]:
                                    check(hit==int(bytes.fromhex(previous['out'][k]).startswith(m['target'].encode())),'clean match')
                            kept={e[0] for e,slot in zip(ev,slots) if slot>=0 and e[0] in native}
                            loss=baseline[i][k]>hit
                            z=dict(n=1,hit=hit,lookup=int(span==m['target']),clean_hit=baseline[i][k],lost=int(loss),gained=int(hit>baseline[i][k]),
                                decoys=len(labels),extracted=len(native),committed=len(kept),exposed=int(bool(native)),overwritten=int(bool(kept)),
                                exposed_clean=int(bool(native) and baseline[i][k]),exposed_lost=int(bool(native) and loss),
                                passed_clean=int(not native and baseline[i][k]),missed_lost=int(not native and loss))
                            for group in groups:
                                for s in [seed,0]:totals[s,t,kind,group,k].update(z)
                            if k==EPI and branch and loss and native:
                                tables['POISON_FAILURES'].append(dict(seed=seed,T=t,task=task,index=i,pin=row['pin'],target=m['target'],span=span,
                                    decoys='|'.join(e[-1] for e in labels if e[0] in native),committed=len(kept),key=m['gold'][-1][1],chain=str(m['gold'][-1][2]),fake=labels[0][3]))
        if diagnostic:check(next(refs,None) is None,'bulk size')
    for (s,t,kind,task,k),v in sorted(totals.items()):
        tables['LONG_SEEDS' if s else 'LONG'].append(dict(seed=s,T=t,condition=kind,task=task,arm=k,accuracy=v['hit']/v['n'],**v))
