"""Reconstruct the forced and text-level adversaries without device libraries."""
from collections import Counter,defaultdict
from challenges import overflow,probes,challenges
from design import SEEDS,names,sha
from storage import read,check
from audit_long import eventcheck
from replay import replay,table,lookup

def intervention(z,ev,k,keep=False):
    tab,_,slots=replay(ev,k,keep=keep)
    check(z['slots']==slots and z['table']==table(tab,k),'injected state')
    return tab

def actual(seed,z,text,k):
    check(z['pin']==sha(text),'challenge bytes')
    ev=z['events']
    eventcheck(seed,text,ev)
    tab,rd,slots=replay(ev,k)
    check(slots==[e[5] for e in ev] and table(tab,k)==z['table'],'real state')
    q=rd.get(len(text)-1,'')
    check(z['last']==(ord(q[0]) if q else 0),'query first byte')
    return tab,ev,q

def stress(ctx,tables):
    vocab=names(ctx.plan)
    data=read('stress')
    arms=ctx.readers[:4]
    check([z['seed'] for z in data]==list(SEEDS),'stress seeds')
    for z in data:
        seed=z['seed']
        ctx.model(z,seed,arms[0])
        for kind,ev in probes(vocab):
            for arm in [*arms,'keep']:
                k=arm if arm!='keep' else 'MINMARG-32'
                raw=z['probes'][kind][arm]
                tab=intervention(raw,ev,k,arm=='keep')
                dest=lookup(tab,vocab[0],[0])
                check(raw['slots'][32]==0,'in-place overwrite')
                if k=='MINMARG-32':
                    check((dest==vocab[37])==(kind!='lower' or arm=='keep'),'overwrite state')
                    if kind=='tie':check(raw['slots'][-1]==1,'refresh on equality')
                    if kind=='reject':check(raw['slots'][-1]==-1,'strict rejection')
                tables['PROBES'].append(dict(seed=seed,kind=kind,arm=arm,overwrite_slot=raw['slots'][32],
                    last_slot=raw['slots'][-1],updated_retained=int(dest==vocab[37]),size=len(tab)))
        check(len(z['pairs'])==64,'challenge count')
        c=Counter()
        for i,((text,(x,r,old,new)),raw) in enumerate(zip(challenges(seed,vocab),z['pairs'])):
            tab,events,answer=actual(seed,raw,text,'MINMARG-32')
            ep=[e for e in events if e[1]==x and e[2]==[r] and e[3]]
            both=[e[3] for e in ep]==[old,new]
            lower=both and ep[1][4]<ep[0][4]
            if lower:check(ep[0][5]==ep[1][5] and tab[x,r][:2]==(new,ep[1][4]),'real lower refresh')
            c.update(total=1,both=int(both),lower=int(lower),updated=int(lower and tab[x,r][0]==new),
                     query_hit=int(answer==new),lower_hit=int(lower and answer==new))
        tables['OVERWRITE'].append(dict(seed=seed,**c))
        check([(v['n'],v['arm']) for v in z['overflow']]==[(n,k) for n in (40,48) for k in arms],'overflow sweep')
        for rec in z['overflow']:
            n,k=rec['n'],rec['arm']
            blob,gold=overflow(seed,n,vocab)
            check(len(set((x,c[0]) for _,x,c,y,s in gold))==n,'distinct facts')
            forced=intervention(rec['forced'],gold,k)
            real,events,_=actual(seed,rec['real'],blob,k)
            for test,tab,ev in [('injected',forced,gold),('text',real,events)]:
                found={tuple([e[0],e[1],e[2][0],e[3]]) for e in ev if e[3]}
                present=[lookup(tab,x,c)==y for j,x,c,y,s in gold]
                exact=sum((j,x,c[0],y) in found for j,x,c,y,s in gold)
                tables['OVERFLOW'].append(dict(seed=seed,n=n,arm=k,mode=test,extracted=exact,retained=sum(present),
                    first_half=sum(present[:n//2]),last_half=sum(present[n//2:]),retained_fraction=sum(present)/n))
                if test=='injected':check(sum(present)==min(n,int(k.split('-')[-1])),'capacity bound')
