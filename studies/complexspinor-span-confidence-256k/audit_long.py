"""Reconstruct native events, online state, counterfactuals, and empirical tails."""
from collections import Counter,defaultdict
from statistics import mean,pstdev
import math
from design import SEEDS,TASKS,LONG,names,generate,split,sha
from margin import margin,score_events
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

def parity(c,expected,k,t):
    ev=c['events']
    check([e[:5] for e in ev]==expected,'matched event operands')
    history=[]
    tab,reads,slots=replay(ev,k,history=history)
    check(slots==[e[5] for e in ev],'online slot')
    check(table(tab,k)==c['table'],'terminal table')
    # Sparse GPU tape is backed by an independently captured dense hash.
    tape=bytearray(2*t)
    for p,x,r,y,*_ in ev:
        tape[2*p+1]=1 if y else 2
    for j,v in reads.items():
        for i,z in enumerate(v.encode()[:t-j]):
            tape[2*(j+i)]=z
    check(sha(tape)==c['pin'],'copy/action positions')
    actual=bytearray(2*t)
    prev=-1
    for j,v,op in c['sparse']:
        check(prev<j<t and (v or op) and op in (0,1,2),'sparse order')
        prev=j
        actual[2*j]=v
        actual[2*j+1]=op
    check(actual==tape,'sparse copy/action')
    return history,tab,reads

from lock import metrics
from context42 import OLD
import gzip,json
from pathlib import Path

def filter_events(events,tau):
    return [e for e in events if not e[3] or e[4]>=tau]

def evidence(seed,x,r,delta):
    a=r['checks']
    fifo,span,gate=([e[:5] for e in a[k]['events']] for k in ('FIFO-32','SPANCONF-32','CONTGATE-32'))
    eventcheck(seed,x,fifo)
    eventcheck(seed,x,span,False)
    eventcheck(seed,x,r['candidates'],False)
    check([e[:4] for e in fifo]==[e[:4] for e in span],'priority must preserve events')
    check([e for e in gate if e[3]]==[e for e in r['candidates'] if e[3] and e[4]>=delta['gate_tau']],'gate threshold')
    all_queries={e[0]:e for e in r['candidates'] if not e[3]}
    check(all(e[3] or e==all_queries.get(e[0]) for e in gate),'gate reads')
    return {'FIFO-32':fifo,'FIFO-128':fifo,'SPANCONF-32':span,'SPANCONF-128':span,
            'TAU-SPANCONF-32':filter_events(span,delta['tau']),'CONTGATE-32':gate,'CONTGATE-128':gate}

def attribution(k,ev,gold,target,code,history,tab,reads):
    q=gold[-1][0]
    answer=bytes.fromhex(code)
    check(len(answer)==7 and answer.startswith(reads.get(q,'').encode()),'greedy span')
    hit=int(answer.startswith(target.encode()))
    facts={e[0]:e for e in gold[:-1]}
    writes={e[0]:e for e in ev if e[3]}
    good={p for p,e in writes.items() if e[:4]==facts.get(p)}
    off=set(writes)-set(facts)
    inf=replay(ev,'infinite')[1].get(q,'')
    unlimited=inf==target
    c=Counter(total=1,hits=hit,exact=len(good),off=len(off),queries=int(any(e[:4]==gold[-1] for e in ev)),
          bad=len(writes)-len(good)-len(off),missing=16-len(writes)+len(off),lookup=int(reads.get(q)==target),
          unlimited=int(unlimited),rescued=int(not hit and unlimited),distinct=len({(e[1],e[2][0]) for e in writes.values()}),
          reject=0,reject_off=0,reject_true=0,evictions=0,true_evicted=0,by_off=0,overwrites=0,gold_lower=0,lower=0)
    for pos,key,old,victim,slot in history:
        if old:
            lower=writes[pos][4]<old[1]
            c.update(overwrites=1,lower=int(lower),gold_lower=int(pos in good and old[2] in good and lower))
        if slot==-1:
            c.update(reject=1,reject_off=int(pos in off),reject_true=int(pos in good))
        elif victim:
            c.update(evictions=1,true_evicted=int(victim[2] in good),by_off=int(victim[2] in good and pos in off))
    c.update(admitted_off=len(off)-c['reject_off'],admitted_exact=len(good)-c['reject_true'])
    return c

def independent(r,k,delta,ref,reads,slots):
    ev=r['bulk']['gate' if k.startswith('CONT') else 'native']
    if k.startswith('TAU'):ev=filter_events(ev,delta['tau'])
    same=[e[:4] for e in ref]==[e[:4] for e in ev]
    _,out,indices=replay(ev,k)
    err=max((abs(e[4]-a[4]) for e,a in zip(ev,ref)),default=0.) if same and 'FIFO' not in k else 0.
    return int(not same),int(out!=reads),int(indices!=slots),err

def distribution(tables,samples,tails,all_scores,period):
    for (t,seed,name),groups in samples.items():
        a,b=groups
        z=metrics(a,b)
        v=tails[t,seed,name]
        del z['tau'],z['kept'],z['admitted']
        tables['SCORES'].append(dict(T=t,seed=seed,name=name,**z,**v,all_support=len(all_scores[t,seed,name]),period_support=len(period[t,seed,name])))
        for label,xs in zip(('fact','prose'),groups):
            for index,n in sorted(Counter(2*x if name=='MINMARG' else math.floor(x*2) for x in xs).items()):
                tables['HISTOGRAM'].append(dict(T=t,seed=seed,name=name,kind=label,left=index/2,count=n))

def reduce_long(ctx,tables,seeds=SEEDS):
    pool=prose.pool(split(ctx.plan,'test'))
    vocab=ctx.test_names
    counts=defaultdict(Counter); samples=defaultdict(lambda:[[],[]]);tails=defaultdict(Counter)
    loads=defaultdict(list)
    all_scores=defaultdict(set);period=defaultdict(set)
    losses=defaultdict(Counter)
    for seed in seeds:
        delta=ctx.delta[seed]
        for t,pairs in zip(LONG,ctx.plan['long']['pairs']):
            data=read(f'L{seed}-{t}')
            ctx.model(data,seed,ctx.readers[0])
            check((data['seed'],data['t'],len(data['cells']))==(seed,t,6),'ladder schedule')
            old=None
            if t<262144:
                old=json.loads(gzip.decompress((OLD/f'raw/L{seed}-{t}.gz').read_bytes()))
            diffs=defaultdict(Counter);worst=defaultdict(float)
            agreement=Counter()
            for u,task in enumerate(TASKS):
                cell=data['cells'][u]
                check(cell['task']==task and len(cell['rows'])==pairs*2,'ladder group')
                group=defaultdict(Counter)
                outcomes=defaultdict(list)
                for j,(x,m) in enumerate(generate(seed+580000,t,task,pool,vocab,count=pairs)):
                    r=cell['rows'][j]
                    check(r['pin']==m['pin'] and set(r['checks'])==set(ctx.readers) and set(r['out'])==set(ctx.arms[1:]),'ladder prompt')
                    ctx.test.add(r['pin'])
                    if old:
                        base=old['cells'][u]['rows'][j]
                        check(base['pin']==r['pin'],'prior pairing')
                        for arm in ('FIFO-32','FIFO-128'):
                            agreement[arm]+=int(base['checks'][arm]==r['checks'][arm] and base['out'][arm]==r['out'][arm])
                    meta=m['gold']
                    facts={e[0]:e for e in meta[:-1]}
                    refs=evidence(seed,x,r,delta)
                    for name,events in [('MINMARG',refs['FIFO-32']),('SPANCONF',refs['SPANCONF-32']),('CONTGATE',r['candidates'])]:
                        exact=[e[4] for e in events if e[3] and e[:4]==facts.get(e[0])]
                        prose_scores=[e[4] for e in events if e[3] and e[0] not in facts]
                        for scope in (seed,'all'):
                            all_scores[t,scope,name].update(e[4] for e in events if e[3])
                            period[t,scope,name].update(e[4] for e in events if e[3] and x[e[0]]==46)
                            a,b=samples[t,scope,name]
                            a.extend(exact);b.extend(prose_scores)
                            both=bool(exact and prose_scores)
                            tails[t,scope,name].update(prompts=1,both=int(both),higher=int(both and max(prose_scores)>min(exact)),
                                                      equal=int(both and max(prose_scores)==min(exact)))
                    scores={}
                    for k in ctx.readers:
                        ref=refs[k]
                        c=r['checks'][k]
                        hist,tab,reads=parity(c,ref,k,t)
                        if j==0:
                            u1,u2,u3,err=independent(r,k,delta,ref,reads,[e[-1] for e in c['events']])
                            diffs[k].update(detector_diffs=u1,bulk_read_diffs=u2,bulk_slot_diffs=u3)
                            worst[k]=max(worst[k],err)
                        v=attribution(k,ref,meta,m['target'],r['out'][k],hist,tab,reads)
                        loads[t,k].append(v['distinct'])
                        if k=='FIFO-128': ceiling=v['unlimited']
                        scores[k]=v
                    for k in ctx.readers:
                        hit=scores[k]['hits']
                        v=losses[t,k]
                        v.update(n=1,hits=hit,ceiling=ceiling)
                        if not hit:
                            d=scores[k]
                            if d['unlimited']:reason='capacity'
                            elif not d['queries']:reason='query'
                            else:
                                truth=replay([e+[0] for e in meta],'infinite')[0]
                                full=replay(refs[k],'infinite')[0]
                                node=meta[-1][1]
                                reason='other'
                                for rel in meta[-1][2]:
                                    y,_,offset,_=truth[node,rel]
                                    if full.get((node,rel),[''])[0]!=y:
                                        actual=next((e for e in refs[k] if e[0]==offset),None)
                                        native=next((e for e in refs['FIFO-32'] if e[0]==offset),None)
                                        if actual and actual[:4]==facts[offset]:reason='later_overwrite'
                                        elif native and native[:4]==facts[offset]:reason='suppressed_exact'
                                        elif actual:reason='wrong_fact'
                                        else:reason='missing_fact'
                                        break
                                    node=y
                            v.update({reason:1})
                    for name,key in [('Unlimited NL5','FIFO-32'),('Unlimited CONTGATE','CONTGATE-32')]:
                        scores[name]=Counter(total=1,hits=scores[key]['unlimited'])
                    for k,v in scores.items():
                        v.update(gained=int(v['hits']>ceiling),lost=int(v['hits']<ceiling))
                        group[k].update(v)
                        outcomes[k].append(v['hits'])
                        if len(meta[-1][2])>1:counts[t,'multi',k].update(v)
                        if j<32:counts[t,'paired16',k].update(v)
                    if hasattr(ctx,'shared') and ctx.shared:
                        common=0
                        for s in ctx.shared:
                            if s in x:common+=x.count(s)
                        for k in ('CONTGATE-32','SPANCONF-32','FIFO-128'):
                            counts[t,'without_shared' if not common else 'with_shared',k].update(scores[k])
                for k,v in group.items():
                    pair_scores=[a+b for a,b in zip(outcomes[k][::2],outcomes[k][1::2])]
                    check(len(pair_scores)==pairs and sum(pair_scores)==v['hits'],'pair outcomes')
                    tables['LONG_SEEDS'].append(dict(seed=seed,T=t,task=task,arm=k,pairs=pairs,
                         both=pair_scores.count(2),one=pair_scores.count(1),neither=pair_scores.count(0),**v))
                    for scope in (task,'all'):counts[t,scope,k].update(v)
            for k in ctx.readers:
                tables['ONLINE'].append(dict(seed=seed,T=t,arm=k,positions=12*pairs*t,independent_detector_positions=6*t,
                    copy_diffs=0,action_diffs=0,slot_diffs=0,table_diffs=0,max_score_delta=worst[k],**diffs[k]))
            if old:
                for k in ('FIFO-32','FIFO-128'):
                    tables['CONTINUITY'].append(dict(seed=seed,T=t,arm=k,prompts=12*pairs,identical=agreement[k]))
                    check(agreement[k]==12*pairs,'historical FIFO drift')
    for (t,task,k),v in counts.items():
        tables['LONG'].append(dict(T=t,task=task,arm=k,accuracy=v['hits']/v['total'],**v))
    for (t,k),v in losses.items():
        check(sum(v[q] for q in v if q not in ('n','ceiling'))==v['n'],'miss categories')
        tables['DECOMPOSITION'].append(dict(T=t,arm=k,**v))
    for t in LONG:
        baseline=counts[t,'all','FIFO-32']['off']
        for k in ctx.readers:
            v=counts[t,'all',k]
            tables['SUPPRESSION'].append(dict(T=t,arm=k,n=v['total'],baseline=baseline,emitted=v['off'],admitted=v['admitted_off'],
               emitted_fold=baseline/v['off'] if v['off'] else 'infinity',admitted_fold=baseline/v['admitted_off'] if v['admitted_off'] else 'infinity',
               writes_per_prompt=v['off']/v['total'],admitted_per_prompt=v['admitted_off']/v['total']))
    distribution(tables,samples,tails,all_scores,period)
    for (t,k),xs in loads.items():
        tables['OCCUPANCY'].append(dict(T=t,arm=k,n=len(xs),mean=mean(xs),min=min(xs),max=max(xs),
            over32=sum(v>32 for v in xs),over128=sum(v>128 for v in xs)))
    return counts
