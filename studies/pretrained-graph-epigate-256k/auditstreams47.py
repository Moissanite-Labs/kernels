from streams47 import *
from ledger47 import event,pack,Ledger,decode
from legacy47 import load
from collections import Counter
import struct,math
def audit():
    per=[];data=defaultdict(Counter);cap=defaultdict(Counter);edits=defaultdict(Counter)
    diffs=[]
    for seed in SEEDS:
        sentences=corpus(seed)
        lengths=obj(f'raw/streams{seed}.json')
        check(set(lengths)==set(sentences) and 0<min(lengths.values())<=max(lengths.values())<=256,'lengths')
        by=partitions(lengths)
        inp=Path(f'raw/streams{seed}.events').read_bytes()
        lookup={s:event(row) for s,row in zip(sentences,struct.iter_unpack('<5q',inp),strict=True)}
        for x,rs,y,score,gate in lookup.values():
            check(gate in (0,1,2) and math.isfinite(score) and len(x)<=7 and len(y)<=7 and
                  all(r in range(3) for r in rs) and ((not x and not rs and not y) or (x and (len(rs)==1 if y else 1<=len(rs)<=4))),'operands')
        for s in sentences:
            x,rs,y,sc,g=lookup[s]
            if s in lengths and s in prose_names():
                cap[seed].update(dict(prose=1,prose_writes=int(bool(y)),prose_queries=int(bool(x and not y))))
        actual=iter(load(f'raw/trials{seed}.gz'))
        counter=Counter()
        for tr in cases(seed):
            h=tr['hops'];facts=tr['facts'];qx=tr['query'];qr=tr['rs']
            ax,ar,ay=facts[h-1]
            for s in tr['base']:
                x,rs,y,sc,g=lookup[s]
                exact=int(bool(y) and (x,rs[0],y) in facts)
                cap[seed].update(dict(facts=1,fact_exact=exact,fact_emitted=int(bool(y)),fact_admitted=exact*int(g==0)))
            x,rs,y,sc,g=lookup[tr['q']]
            proper_q=int((x,rs,y)==(qx,qr,''))
            cap[seed].update(dict(queries=1,query_exact=proper_q))
            for b,seq,count in episodes(tr,lengths,by):
                t,i,kind,pin,n,pre,post,actions=next(actual)
                check((tr['t'],tr['i'],b,len(seq))==(t,i,kind,n) and (t,pin)==encoded_identity(seq,lengths),'input')
                start=n-count-1
                prefix=[lookup[s] for s in seq[:start] if lookup[s][0]]
                tail=[lookup[s] for s in seq[start:]]
                prior=bytes.fromhex(pre);final=bytes.fromhex(post)
                check(len(prior)==len(final)==1920 and len(actions)==3,'stream capture')
                for mode,name in enumerate(['FIFO','SPAN','GATE']):
                    tab=Ledger(name)
                    for ev in prefix:tab.step(*ev)
                    counter['before']+=int(tab.packed()!=prior[mode*640:(mode+1)*640])
                    before=tab.query(ax,[ar]);live=before==ay
                    watch={z[:2]:z[2] for z in facts if z[:2]!=(ax,ar) and tab.query(z[0],[z[1]])==z[2]}
                    changes=0;deletes=0;kept=0
                    for j,(ev,op) in enumerate(zip(tail,actions[mode],strict=True)):
                        slot,out=tab.step(*ev)
                        counter['actions']+=int([slot,pack(out)]!=op)
                        if j<count:
                            changes+=int(slot>=0);deletes+=int(slot<=-6)
                            kept+=int(slot>=0 and ev[0]==qx and ev[1]==qr[:1] and ev[2]!=facts[0][2])
                    counter['after']+=int(tab.packed()!=final[mode*640:(mode+1)*640])
                    after=tab.query(ax,[ar])
                    altered=sum(tab.query(a,[r])!=v for (a,r),v in watch.items())
                    missing=sum(not tab.query(a,[r]) for (a,r) in watch)
                    answer=decode(actions[mode][-1][1])
                    target=tr['new'] if b=='update' else '' if b=='retract' else tr['target']
                    correct=int(answer==target and proper_q)
                    edited=int(live and (not after and deletes==1 if b=='retract' else after==tr['new'] and changes==1)) if b in ('retract','update') else 0
                    if b=='retract':correct*=edited
                    if b in ('retract','update'):
                        edits[name,b,tr['ret' if b=='retract' else 'update']].update(dict(n=1,live=int(live),edited=edited,ops=deletes if b=='retract' else changes,watched=len(watch),missing=missing,altered=altered))
                    for s in [0,seed]:
                        for group in ['all','multi' if h>1 else 'single',f'hop{h}']:
                            data[s,t,b,group,name].update(dict(n=1,hits=correct,live=int(live),edited=edited,watched=len(watch),missing=missing,altered=altered,
                                deletes=deletes,writes=changes,poisoned=kept,query=proper_q))
                    per.append(dict(seed=seed,length=t,condition=b,trial=i,hops=h,method=name,pin=pin,clauses=n,answer=answer,target=target,correct=correct,
                        query_ok=proper_q,live=int(live),edited=edited,old=before,after=after,watched=len(watch),missing=missing,altered=altered,
                        cue=tr['ret' if b=='retract' else 'update'] if b in ('retract','update') else ''))
        check(next(actual,None) is None,'extra trials')
        diffs.append(dict(seed=seed,**counter))
    return dict(E2E=[dict(seed=s,length=t,condition=b,task=g,method=m,accuracy=v['hits']/v['n'],**v) for (s,t,b,g,m),v in sorted(data.items())],
        E2E_OUTPUTS=per,EXTRACTOR=[dict(seed=s,**v) for s,v in cap.items()],STREAM_PARITY=diffs,
        EDITS=[dict(method=m,condition=b,cue=c,**v) for (m,b,c),v in sorted(edits.items())])
@lru_cache(None)
def prose_names():return set(prose_list())
