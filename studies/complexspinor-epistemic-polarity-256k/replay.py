"""Independent online transition, using an ordered dictionary and absolute time."""
import random

def emitted(events,delta):
    return [e for e in events if not e[3] or not delta or e[4]+delta>0]

def lookup(table,x,chain):
    for r in chain:
        rec=table.get((x,r))
        if rec is None:
            return ''
        x=rec[0]
    return x

def replay(events,arm,first=False,shuffle=None,keep=False,history=None):
    cap=int(arm.split('-')[-1]) if arm!='infinite' else 10**12
    priority=('SPANCONF' in arm or 'CONTGATE' in arm or 'EPIGATE-SPAN' in arm)
    entries={}
    reads={}
    slots=[]
    for t,x,c,y,s,*_ in events:
        if not y:
            tab=entries
            if shuffle is not None:
                values=list(entries.values())
                random.Random(shuffle+t).shuffle(values)
                tab=dict(zip(entries,values))
            answer=lookup(tab,x,c)
            if answer: reads[t]=answer
            slots.append(-2)
            continue
        key=(x,c[0])
        prior=entries.get(key)
        slot=len(entries)
        victim=None
        if prior:
            slot=prior[3]
            if keep: s=max(s,prior[1])
        elif slot==cap:
            least=min(entries,key=lambda k:entries[k][1:3]) if priority else next(iter(entries))
            victim=entries[least]
            if priority and (s,t)<=victim[1:3]:
                slot=-1
            else:
                slot=victim[3]
                del entries[least]
        if history is not None:
            history.append((t,key,prior,victim,slot))
        if slot>=0 and not (prior and first):
            entries[key]=(y,s,t,slot)
        slots.append(slot)
    return entries,reads,slots

def table(entries,arm):
    order={t:i for i,t in enumerate(sorted(row[2] for row in entries.values()))}
    pri=('SPANCONF' in arm or 'CONTGATE' in arm or 'EPIGATE-SPAN' in arm)
    return [[x,r,y,s if pri else 0,order[t] if pri else 0]
            for (x,r),(y,s,t,slot) in sorted(entries.items(),key=lambda p:p[1][-1])]
