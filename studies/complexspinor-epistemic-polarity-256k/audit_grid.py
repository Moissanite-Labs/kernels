"""Regenerate exact archive prompts, bind historical controls and score both grids."""
import csv,hashlib,random
from collections import Counter,defaultdict
from design import REF,SEEDS,split,sha
import prose,lengths
from audit_long import eventcheck
from replay import replay,emitted
from storage import check,read

def grid_checks(rows):
    check(len(rows)==10,'grid count')
    controls={}
    def gain(k,multi=False):
        return sum(r['hit']-r[k] for r in rows if not multi or r['task'] in ('two','three'))
    for r in rows:
        name=str(r['T'])+'/'+r['task']
        controls['bare/'+name]=r['hit']>r['bare']
        if r['task'] in ('two','three','passive'):
            controls['isolated/'+name]=r['hit']-r['isolated']>=77
        if r['task']=='overwrite':
            controls['first/'+name]=r['first']<=115 and r['stale']>=653
    for arm in ('nl4','matched','combined'):
        controls[arm]=gain(arm)>0
    controls['window']=gain('window')>=0 or gain('window',True)>0
    check(len(controls)==22,'control count')
    return controls

def cut(c,x,i,meta,keys):
    pos=[len(x)-1,meta['gold'][0][0],len(x)//2,len(x)-1][i%4]
    x+=b' A sunny day followed.'
    y=x[:pos+1]+bytes(32+(v-32+31)%95 for v in x[pos+1:])
    check(c['offset']==pos and c['inputs']==[sha(x),sha(y)] and set(c['outputs'])==set(keys),'suffix binding')
    ok={}
    for k,(a,b,gap) in c['outputs'].items():
        check(len(bytes.fromhex(a))==len(bytes.fromhex(b))==32 and gap>=0 and (a==b)==(gap==0),'suffix logits')
        ok[k]=int(a==b)
    return ok

def control(out,lookup,target,stale):
    values=[bytes.fromhex(v) for v in out]
    check(len(values)==3 and all(len(v)==7 and v.startswith(s.encode()) for v,s in zip(values,lookup)),'archive overrides')
    result={name:int(v.startswith(target.encode())) for name,v in zip(('hit','first','shuffle'),values)}
    result['stale']=int(bool(stale) and values[1].startswith(stale.encode()))
    return result

def grid(ctx,tables):
    pool=prose.pool(split(ctx.plan,'test'))
    counts=defaultdict(Counter)
    pins=[hashlib.sha256(),hashlib.sha256()]
    with (REF/'PREDICTIONS.csv').open(newline='') as f:
        history=list(csv.DictReader(f))
    n=0
    for seed in SEEDS:
        data=read(f'G{seed}')
        ctx.model(data,seed,ctx.readers[0])
        check(data['seed']==seed and len(data['cells'])==15,'archive size')
        for i,cell in enumerate(data['cells']):
            t,d=ctx.plan['distances'][i//5]
            task=prose.SUITES[i%5]
            check((cell['t'],cell['task'],len(cell['rows']),len(cell['cuts']))==(t,task,256,8),'archive grid')
            for j,(x,m) in enumerate(lengths.generate(seed,t,d,task,pool)):
                pins[t==2048].update(x)
                r=cell['rows'][j]
                ref=history[n]
                n+=1
                check(r['pin']==m['pin']==ref['prompt_sha'] and m['target']==ref['target'] and
                      m['stale']==ref['stale'] and set(r['answers'])==set(ctx.readers),'archived labels')
                ctx.test.add(m['pin'])
                native=r['FIFO-32']
                check([e[:4] for e in native]==[e[:4] for e in r['SPANCONF-32']],'archive native')
                for key in ('SPANCONF-32','EPIGATE-SPAN-32'):eventcheck(seed,x,r[key],False)
                eventcheck(seed,x,native)
                if j<8:
                    c=cell['cuts'][j]
                    ok=cut(c,x,j,m,ctx.arms[1:])
                    for k in ctx.arms[1:]:
                        a,b,gap=c['outputs'][k]
                        tables['CUTS'].append(dict(seed=seed,T=t,task=task,index=j,arm=k,offset=c['offset'],
                                                   original=a,alternate=b,max_abs=gap,exact=ok[k]))
                rng=seed*10**6+t*100+(i%5)*1000+j
                old={k:int(bytes.fromhex(ref['greedy_'+k]).startswith(m['target'].encode()))
                     for k in ('A','C','nl5','nl4','window','matched','isolated','combined','bare','local')}
                for k in ctx.readers:
                    ev=r[k]
                    if k=='EPIGATE-SPAN-32':
                        prior={e[0]:e for e in r['SPANCONF-32']}
                        check(all(prior.get(e[0])==e for e in ev) and [e for e in ev if not e[3]]==[e for e in prior.values() if not e[3]],'residual subset')

                    spans=[replay(ev,k,**kw)[1].get(t-1,'') for kw in ({},{'first':True},{'shuffle':rng})]
                    z=control(r['answers'][k],spans,m['target'],m['stale'])
                    v=counts[t,task,k]
                    v.update(z)
                    v.update(old)
                    v.update(total=1,lost=int(z['hit']<old['nl5']),gained=int(z['hit']>old['nl5']),changed=int(z['hit']!=old['nl5']),
                             span_changed=int(spans[0]!=ref['span_nl5']),removed=len(native)-len(ev),
                             seven_changed=int(r['answers'][k][0]!=r['answers']['FIFO-32'][0]))
                    if z['hit']<old['nl5']:
                        tables['LOSSES'].append(dict(seed=seed,T=t,task=task,arm=k,index=j,pin=m['pin'],target=m['target'],old=ref['greedy_nl5'],new=r['answers'][k][0],removed=str([e[:4] for e in r['SPANCONF-32'] if e not in ev])))
                        if not any(e[:4]==m['gold'][-1] for e in ev):
                            v.update(lost_query=1)
                        else:
                            truth=replay([e+[0] for e in m['gold']],'infinite')[0]
                            node=m['gold'][-1][1]
                            for rel in m['gold'][-1][2]:
                                y,_,loc,_=truth[node,rel]
                                need=[loc,node,[rel],y]
                                if any(e[:4]==need for e in native) and not any(e[:4]==need for e in ev):
                                    v.update(lost_write=1)
                                    break
                                node=y
                            else:v.update(lost_other=1)
                    if j<8:v.update(cuts=ok[k]*ok['C-precast'])
    check(n==len(history)==11520 and [p.hexdigest() for p in pins]==[ctx.plan['nl']['corpus_sha256'],
            ctx.plan['short_sha256']],'grid fingerprint')
    for (t,task,k),v in counts.items():
        check(v['total']==768,'pooled archive')
        passed=v['hit']>=692 and v['A']==v['C']==0 and v['hit']-max(v['A'],v['C'])>=576 and v['shuffle']<=76 and v['cuts']==24
        tables['ARCHIVE'].append(dict(T=t,task=task,arm=k,G2=int(passed),**v))
    for k in ctx.readers:
        for low in (2048,4096):
            rows=[r for r in tables['ARCHIVE'] if r['arm']==k and r['T'] in (low,2*low)]
            controls=grid_checks(rows)
            for name,passed in controls.items():
                tables['G5'].append(dict(arm=k,grid=low,control=name,passed=int(passed)))
            tables['GRIDS'].append(dict(arm=k,grid=low,G2=sum(r['G2'] for r in rows),G5=sum(controls.values()),
                **{z:sum(r.get(z,0) for r in rows) for z in ('total','hit','lost','gained','lost_write','lost_query','lost_other','changed','span_changed','removed','cuts','seven_changed')}))
