"""Separate post-lock worker for bulk parity and state transition tests."""
import numpy as np,torch
from design import SEEDS,TASKS,LONG,generate,names,split,sha
from inference import tensor,load,release
from models import require,digest
from lock import verify_lock
from clauses import poison,examples
from changes import issues
from splits import pools
from fused import Reader,extract
from precast import install
from policies import EPI
from storage import save,read
import bulk,prose

def revisions(net,head,seed,delta):
    data=list(issues(seed))
    out=[]
    for i in range(0,len(data),64):
        group=data[i:i+64]
        ids=tensor(np.stack([np.frombuffer(x,'u1') for x,m in group]))
        h=net(ids).contiguous()
        results=[dict(pin=sha(x)) for x,m in group]
        for k in ('SPANCONF-32',EPI):
            g=Reader(head,len(group),k,delta)
            tape,ops=g.scan(ids,h,True)
            events=[[] for _ in group]
            extract(tape,ops,events)
            for r,ev,tab,cp,m in zip(results,events,g.tables(),tape[:,-1,0].tolist(),g.meta[:,73].tolist()):
                r[k]=dict(events=ev,table=tab,answer=((m<<8)|cp).to_bytes(7,'little').rstrip(b'\0').decode())
        out+=results
    return out

@torch.no_grad()
def run(stage,plan,board):
    q,_=pools(plan)
    vocab=names(plan)
    for seed in SEEDS:
        delta=verify_lock(seed)
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        head=heads['nl5']
        cells=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            updates=revisions(net,head,seed,delta)
            # A fixed sampled subset for an independent stdlib implementation from h.
            sample=[]
            for part in ('id','ood'):
                data=list(examples(part,q[part]))
                idx=[i for i,logits in read(part+str(seed))['trace']][::12]
                group=[data[i][0] for i in idx]
                ids=tensor(np.stack([np.frombuffer(x,'u1') for x in group]))
                h=net(ids).contiguous()
                g=Reader(head,len(idx),EPI,delta)
                tape,ops=g.scan(ids,h,True)
                ev=[[] for _ in group]
                extract(tape,ops,ev)
                for j,(i,x) in enumerate(zip(idx,group)):
                    begin=max(x.rfind(bytes([c]),0,255) for c in b'.?!\n')+1
                    sample.append(dict(part=part,i=i,begin=begin,states=h[j,begin-7:].cpu().numpy().tobytes().hex(),
                         events=[r for r in ev[j] if r[0]==255]))
                del h,g,ops,tape
            for t in LONG:
                for task in TASKS:
                    x,m=next(generate(seed+580000,t,task,q['ood'],vocab))
                    group=[x]
                    if t!=32768:group.append(poison(x,m,vocab,0)[0])
                    for text in group:
                        ids=tensor(np.frombuffer(text,'u1').copy()[None,:])
                        h=net(ids)
                        base=bulk.detect(head,ids,h,delta)[0]
                        cells.append(dict(t=t,task=task,pin=sha(text),**base))
                        del ids,h
                print(seed,t,len(cells),flush=True)
        require(digest(net)==src['core'] and digest(head)==src['heads']['nl5'],'frozen')
        save(f'X{seed}',dict(seed=seed,src=src,extra=extra,cells=cells,updates=updates,sample=sample))
        del net,head,heads
        release()
