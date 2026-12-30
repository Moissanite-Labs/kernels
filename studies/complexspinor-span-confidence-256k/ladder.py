"""Uninterrupted 4096-byte reader. Only the audit path keeps sparse traces."""
import time,bulk
from pathlib import Path
import numpy as np
import torch
from design import SEEDS,TASKS,LONG,generate,names,split,sha
from inference import load,parse,tensor,release
from models import require,digest
from storage import save
from lock import verify_lock
from precast import install
from fused import Reader,extract,unpack
import prose

SLAB=4096

def drive(net,head,raw,arms,delta,trace=False):
    b,t=raw.shape
    cache=net.allocate(b,SLAB)
    readers={k:Reader(head,b,k,delta) for k in arms if k!='C-precast'}
    if trace:
        events={k:[[] for _ in range(b)] for k in readers}
        candidates=[[] for _ in range(b)]
        tapes={k:np.empty((b,t,2),'u1') for k in readers}
    for j in range(0,t,SLAB):
        ids=tensor(raw[:,j:j+SLAB].copy())
        h=net(ids,cache,j).contiguous()
        copies={}
        for k,g in readers.items():
            tape,ops=g.scan(ids,h,trace)
            copies[k]=tape[:,-1:,0].long()
            if trace:
                tapes[k][:,j:j+SLAB]=tape[:,:,:2].contiguous().cpu().numpy()
                extract(tape,ops,events[k],j)
                if k=='CONTGATE-32':
                    ii,jj=torch.nonzero(tape[:,:,2],as_tuple=True)
                    for a,pos,v in zip(ii.tolist(),jj.tolist(),ops[ii,jj].tolist()):
                        candidates[a].append([pos+j,*unpack(v)[:4]])
            del tape,ops
        if j+ids.size(1)==t:
            last=h[:,-1:].contiguous()
        del h,ids
    if trace:
        tables={k:g.tables() for k,g in readers.items()}
        for g in readers.values():
            require(g.meta[:,76].tolist()==[t]*b,'clock')
    if 'C-precast' in arms:
        copies['C-precast']=torch.zeros(b,1,dtype=torch.long,device='cuda')
    out={}
    for k,cp in copies.items():
        c=cache if len(copies)==1 else [(v.clone(),) for v, in cache]
        x=torch.where(cp>0,cp,net.head(last).argmax(-1))
        answer=[]
        for j in range(7):
            answer.append(x)
            z=net(x,c,t+j)
            scores=net.head(z)
            if k in readers:
                scores,_,_=readers[k].step(x,z,scores)
            x=scores.argmax(-1)
        out[k]=[r.tobytes().hex() for r in torch.cat(answer,1).byte().cpu().numpy()]
    if not trace:
        return out
    rows=[]
    for i in range(b):
        checks={}
        for k in readers:
            tape=tapes[k][i]
            events_i=events[k][i]
            checks[k]=dict(events=events_i,table=tables[k][i],pin=sha(tape.tobytes()),
                           sparse=[[int(p),*tape[p].tolist()] for p in np.flatnonzero(tape[:,0]|tape[:,1])])
        rows.append(dict(candidates=candidates[i],pin=sha(raw[i].tobytes()),out={k:v[i] for k,v in out.items()},checks=checks))
    return rows

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    for seed in SEEDS:
        delta=verify_lock(seed)
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for t in LONG:
                if stage!='all' and Path(f'raw/L{seed}-{t}.gz').exists():continue
                cells=[]
                for task in TASKS:
                    start=time.monotonic()
                    examples=list(generate(seed+580000,t,task,pool,vocab,count=plan["long"]["pairs"][LONG.index(t)]))
                    raw=np.stack([np.frombuffer(x,'u1') for x,m in examples])
                    rows=drive(net,heads['nl5'],raw,plan['arms'][1:],delta,True)
                    ids=tensor(raw[:1])
                    rows[0]['bulk']=bulk.detect(heads['nl5'],ids,net(ids),delta)[0]
                    del ids
                    cells.append(dict(task=task,rows=rows))
                    print(seed,t,task,round(time.monotonic()-start,2),
                          [sum(bytes.fromhex(r['out'][k]).startswith(m['target'].encode()) for r,(_,m) in zip(rows,examples))
                           for k in plan['arms'][1:]],flush=True)
                require(digest(net)==src['core'] and digest(heads['nl5'])==src['heads']['nl5'],'drift')
                save(f'L{seed}-{t}',dict(seed=seed,t=t,src=src,extra=extra,cells=cells))
        del net,heads
        release()
