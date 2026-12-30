import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from legacy47 import *
from metrics47 import *
from ledger47 import Ledger
def audit(regen=False):
    results=defaultdict(Counter);attack=defaultdict(Counter);outputs=[]
    for seed in SEEDS:
        ss=obj(f'raw/old{seed}.json')
        scores=list(struct.iter_unpack('<fff',Path(f'raw/old{seed}.logits').read_bytes()))
        check(len(ss)==len(scores),'legacy logits')
        gates=decisions(raw(scores),obj('LOCK.json')['choices']['smol'+str(seed)])
        gt=history(seed) if regen else None
        for t,task,i,branch,pin,target,h,parent,ev in load(f'raw/old{seed}.gz'):
            if regen:
                z=next(gt)
                for a in ev:
                    a.append(ss[a[5]] if a[5]>=0 else '')
                check(z==[t,task,i,branch,pin,target,h,parent,[a[:5]+[a[-1],a[6]] for a in ev]],'legacy tape')
            kind=['clean','poison'][branch]
            answer={};hits={}
            for tag in ('FIFO','SPAN','GATE','STUDY44'):
                deployed={'FIFO':'FIFO-32','SPAN':'SPANCONF-32','STUDY44':'EPIGATE-SPAN-32'}.get(tag)
                if tag=='STUDY44':ans,hit=parent[deployed]
                else:
                    tab=Ledger(tag);ans=''
                    for j,x,rs,y,s,ix,cue,*_ in ev:
                        action=gates[ix] if y else 0
                        slot,out=tab.step(x,rs,y,s,action)
                        if j==t-1:ans=out
                        if tag=='GATE' and cue:
                            attack[seed,t,cue].update(dict(n=1,admit=int(action==0),commit=int(slot>=0),veto=int(action==1),retract=int(action==2),delete=int(slot<=-6)))
                    hit=int(ans==target)
                    if deployed:check(ans==parent[deployed][0],'historical span continuity')
                answer[tag]=ans;hits[tag]=hit
            outputs.append(dict(seed=seed,length=t,task=task,index=i,condition=kind,hops=h,pin=pin,target=target,**answer))
            for tag,hit in hits.items():
                for group in ['all',task]+(['multi'] if h>=2 else []):
                    for seedkey in (0,seed):
                        results[seedkey,t,kind,group,tag].update(dict(n=1,hits=hit,lookup=int(answer[tag]==target),
                            old=hits['STUDY44'],gain=int(hit>hits['STUDY44']),loss=int(hit<hits['STUDY44'])))
        if regen:check(next(gt,None) is None,'native count')
    return dict(SHARED=[dict(seed=s,length=t,condition=k,task=g,method=m,accuracy=v['hits']/v['n'],**v) for (s,t,k,g,m),v in sorted(results.items())],
        DECOYS=[dict(seed=s,length=t,cue=c,**v) for (s,t,c),v in sorted(attack.items())],SHARED_OUTPUTS=outputs)
if __name__=='__main__':
    for k,v in audit().items():table(k+'.csv',v)
