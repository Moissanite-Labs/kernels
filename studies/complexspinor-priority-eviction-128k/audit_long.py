"""Reconstruct native events, online state, counterfactuals, and empirical tails."""
from collections import Counter,defaultdict
from statistics import mean,pstdev
import math
from design import SEEDS,TASKS,LONG,names,generate,split,sha
from margin import margin,score_events
from replay import replay,emitted,table
from storage import read,check
import prose

def compare_event(seed,x,e):
    j,src,rels,dst,s=e[:5]
    check(0<=j<len(x) and x[j] in b'.!?\n' and 1<=len(src)<=7 and src.isalpha()
          and 1<=len(rels)<=4 and set(rels)<={0,1,2},'event domain')
    if dst:
        check(1<=len(dst)<=7 and dst.isalpha() and len(rels)==1 and s>=0 and
              abs(s-margin(seed,rels[0],x[j]))<3e-6,'write margin')
    else: check(s==0,'query margin')

def eventcheck(seed,x,ev):
    prev=-1
    for e in ev:
        check(e[0]>prev,'monotonic event')
        compare_event(seed,x,e)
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

def attribution(k,ev,gold,target,code,history,tab,reads):
    answer=bytes.fromhex(code)
    q=gold[-1][0]
    hit=int(answer.startswith(target.encode()))
    check(len(answer)==7 and answer.startswith(reads.get(q,'').encode()),'greedy span')
    facts={e[0]:e for e in gold[:-1]}
    writes={e[0]:e for e in ev if e[3]}
    good={p for p,e in writes.items() if e[:4]==facts.get(p)}
    off=set(writes)-set(facts)
    full,inf,_=replay(ev,'infinite')
    unlimited=inf.get(q)==target
    rescue=not hit and unlimited
    filtered=[e for e in ev if e[0] not in off]
    clean=replay(filtered,k)[1].get(q)==target
    c=Counter(total=1,hits=hit,exact=len(good),off=len(off),queries=int(any(e[:4]==gold[-1] for e in ev)),
              bad=len(writes)-len(good)-len(off),missing=16-len(writes)+len(off),
              unlimited=int(unlimited),rescued=int(rescue),no_prose=int(clean),
              rescued_clean=int(rescue and clean),unrescued=int(not hit and not unlimited))
    loss={}
    for pos,key,old,victim,slot in history:
        if old:
            c['overwrites']+=1
            c['lower']+=int(writes[pos][4]<old[1])
            c['gold_pair']+=int(pos in good and old[2] in good)
            c['gold_lower']+=int(pos in good and old[2] in good and writes[pos][4]<old[1])
        if slot==-1:
            c['reject']+=1
            c['reject_off']+=int(pos in off)
            c['reject_true']+=int(pos in good)
            loss[pos]='gate'
        elif victim:
            c['evictions']+=1
            if victim[2] in good:
                c['true_evicted']+=1
                c['by_off']+=int(pos in off)
                c['by_equal']+=int(writes[pos][4]==victim[1])
            typ='prose' if pos in off else 'fact'
            loss[victim[2]]=typ+('_tie' if writes[pos][4]==victim[1] else '_higher' if writes[pos][4]>victim[1] else '_lower')
    # First unavailable edge along the final unbounded answer path, a disjoint
    # attribution even when more than one required link disappeared.
    if rescue:
        x=ev[-1][1]
        for r in ev[-1][2]:
            row=full[x,r]
            if (x,r) not in tab or tab[x,r][0]!=row[0]:
                c['loss_'+loss[row[2]]]+=1
                break
            x=row[0]
    elif not hit:
        if not c['queries']: c['query_error']+=1
        else:
            truth=replay([e+[0] for e in gold],'infinite')[0]
            node=gold[-1][1]
            for rel in gold[-1][2]:
                y,_,j,_=truth[node,rel]
                if full.get((node,rel),[''])[0]!=y:
                    c['absent_link' if j not in writes else 'wrong_link' if j not in good else 'overwritten_link']+=1
                    break
                node=y
    if 'MINMARG' in k:
        alt=replay(ev,k,keep=True)[1].get(q,'')
        c['max_changed']+=int(alt!=reads.get(q,''))
        c['max_hit']+=int(alt==target)
    check(c['hits']+sum(v for u,v in c.items() if u.startswith('loss_'))+c['absent_link']+c['wrong_link']+
          c['overwritten_link']+c['query_error']==1,'miss partition')
    return c

def quantiles(xs):
    values=sorted(xs)
    def q(p):
        n=(len(values)-1)*p/100
        v=values[int(n)]
        return v+(n-int(n))*(values[math.ceil(n)]-v)
    return dict(n=len(xs),distinct=len(set(xs)),mean=mean(xs),std=pstdev(xs),min=min(xs),
                **{f'p{p:02d}':q(p) for p in (1,5,10,25,50,75,90,95,99)},max=max(xs))

def reduce_long(ctx,tables,seeds=SEEDS):
    pool=prose.pool(split(ctx.plan,'test'))
    vocab=names(ctx.plan)
    counts=defaultdict(Counter)
    samples=defaultdict(list)
    tails=defaultdict(Counter)
    loads=defaultdict(list)
    drift=defaultdict(Counter)
    survival=defaultdict(Counter)
    for seed in seeds:
        for t in LONG:
            data=read(f'L{seed}-{t}')
            ctx.model(data,seed,ctx.readers[0])
            check((data['seed'],data['t'],len(data['cells']))==(seed,t,6),'ladder schedule')
            if t<131072:
                prior=ctx.prior(f'raw/A{seed}-{t}.gz')
                check(prior['core']==ctx.plan['cores'][f'A{seed}']['final'] and prior['extra']==4340224,'A identity')
            for u,task in enumerate(TASKS):
                cell=data['cells'][u]
                check(cell['task']==task and len(cell['rows'])==64,'ladder group')
                if t<131072:
                    base=prior['cells'][u]
                    check(base['task']==task and len(base['answers'])==64,'A schedule')
                group=defaultdict(Counter)
                for j,(x,m) in enumerate(generate(seed+580000,t,task,pool,vocab)):
                    r=cell['rows'][j]
                    check(r['pin']==m['pin'] and set(r['checks'])==set(ctx.readers) and set(r['out'])==set(ctx.arms[1:]),'ladder prompt')
                    if t<131072:
                        check(base['pins'][j]==r['pin'],'A prompt')
                        r['out'][ctx.arms[0]]=base['answers'][j]
                    for k in ctx.arms[:2]:
                        if k in r['out']:
                            y=bytes.fromhex(r['out'][k])
                            check(len(y)==7,'dense rollout')
                            group[k].update(total=1,hits=int(y.startswith(m['target'].encode())))
                    native=[e[:5] for e in r['checks']['FIFO-32']['events']]
                    eventcheck(seed,x,native)
                    if not j:
                        check([e[:4] for e in native]==r['bulk'],'bulk independent detection')
                    positions={e[0]:e for e in m['gold'][:-1]}
                    a=[e[4] for e in native if e[3] and e[:4]==positions.get(e[0])]
                    b=[e[4] for e in native if e[3] and e[0] not in positions]
                    loads[t].append(len({(e[1],e[2][0]) for e in native if e[3]}))
                    for candidate,baseline,cap in [('MINMARG-32','FIFO-32',32),('MINMARG-128','FIFO-128',128)]:
                        if loads[t][-1]<=cap:
                            drift[t,candidate].update(prompts=1,positions=t,decode_bytes=7,
                                tape_changes=int(r['checks'][candidate]['pin']!=r['checks'][baseline]['pin']),
                                decode_changes=int(r['out'][candidate]!=r['out'][baseline]))
                    for scope in ('all',seed):
                        samples[t,scope,'exact']+=a
                        samples[t,scope,'prose']+=b
                        tails[t,scope].update(n=1,both=int(bool(a and b)),higher=int(bool(a and b and max(b)>min(a))),
                                              equal=int(bool(a and b and max(b)==min(a))))
                    for k in ctx.readers:
                        ref=emitted(native,ctx.delta if k.startswith('TAU') else 0)
                        c=r['checks'][k]
                        hist,tab,reads=parity(c,ref,k,t)
                        if not j:
                            independent=emitted(score_events(seed,x,r['bulk']),ctx.delta if k.startswith('TAU') else 0)
                            _,out,slots=replay(independent,k)
                            check(out==reads and slots==[e[-1] for e in c['events']],'bulk decision')
                        score=attribution(k,ref,m['gold'],m['target'],r['out'][k],hist,tab,reads)
                        if k=='MINMARG-32':
                            # Descriptive only. Use latest gold per key to avoid treating
                            # an intended overwrite as a retention failure.
                            latest={(x0,rr[0]):(p0,y0) for p0,x0,rr,y0 in m['gold'][:-1]}
                            native_at={e[0]:e[:4] for e in native}
                            for (x0,rel),(p0,y0) in latest.items():
                                correct=native_at.get(p0)==positions[p0]
                                survival[t,rel].update(expected=1,extracted=int(correct),
                                    retained=int(correct and tab.get((x0,rel),[''])[0]==y0))
                            for e in native:
                                if e[3] and e[0] not in positions:
                                    survival[t,e[2][0]].update(prose=1)
                        if k=='FIFO-32': orig=score['hits']
                        score.update(gained=int(score['hits']>orig),lost=int(score['hits']<orig))
                        group[k].update(score)
                for k,v in group.items():
                    tables['LONG_SEEDS'].append(dict(seed=seed,T=t,task=task,arm=k,**v))
                    for scope in (task,'all'):
                        counts[t,scope,k].update(v)
            for k in ctx.readers:
                tables['ONLINE'].append(dict(seed=seed,T=t,arm=k,positions=384*t,independent_detector_positions=6*t,
                    copy_diffs=0,action_diffs=0,slot_diffs=0,table_diffs=0,bulk_diffs=0))
    for (t,task,k),v in counts.items():
        tables['LONG'].append(dict(T=t,task=task,arm=k,accuracy=v['hits']/v['total'],**v))
    for (t,scope,kind),xs in samples.items():
        tables['MARGINS'].append(dict(T=t,seed=scope,kind=kind,**quantiles(xs)))
        for s,n in sorted(Counter(xs).items()):
            tables['HISTOGRAM'].append(dict(T=t,seed=scope,kind=kind,margin=s,count=n))
    for (t,scope),v in tails.items():
        tables['TAIL'].append(dict(T=t,seed=scope,**v,crossover=v['higher']/v['n']))
    for (t,k),v in drift.items():
        check(not v['tape_changes'] and not v['decode_changes'],'clean no-overflow parity')
        tables['NO_DRIFT'].append(dict(T=t,arm=k,**v))
    for t,xs in loads.items():
        tables['OCCUPANCY'].append(dict(T=t,n=len(xs),mean=mean(xs),min=min(xs),max=max(xs),
            over32=sum(v>32 for v in xs),over128=sum(v>128 for v in xs)))
    for (t,r),v in sorted(survival.items()):
        tables['RELATIONS'].append(dict(T=t,relation=prose.REL[r],**v,survival=v['retained']/v['extracted']))
    return counts

def replicate(ctx,tables):
    pool=prose.pool(split(ctx.plan,'test'))
    vocab=names(ctx.plan)
    for seed in SEEDS:
        for t in LONG[:3]:
            data=read(f'A{seed}-{t}')
            ctx.model(data,seed,ctx.arms[0])
            prior=ctx.prior(f'raw/A{seed}-{t}.gz')
            check(data['seed']==seed and data['t']==t and len(data['cells'])==6,'replica identity')
            for i,task in enumerate(TASKS):
                new,old=data['cells'][i],prior['cells'][i]
                check(new['pins']==old['pins'] and new['task']==old['task']==task and len(new['answers'])==64,'A pairing')
                hits=changes=diffs=0
                for j,(x,m) in enumerate(generate(seed+580000,t,task,pool,vocab)):
                    y=bytes.fromhex(new['answers'][j])
                    a=bytes.fromhex(old['answers'][j])
                    check(len(y)==len(a)==7 and new['pins'][j]==m['pin'],'replica answer')
                    ok=y.startswith(m['target'].encode())
                    hits+=ok
                    changes+=ok!=a.startswith(m['target'].encode())
                    diffs+=sum(u!=v for u,v in zip(y,a))
                tables['A_REPLICATION'].append(dict(seed=seed,T=t,task=task,n=64,hits=hits,score_changes=changes,byte_diffs=diffs))
