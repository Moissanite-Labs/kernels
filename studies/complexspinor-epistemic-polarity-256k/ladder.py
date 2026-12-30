"""One recurrent pass, fork the cache and reader just before the final slab.
The native pre-veto stream drives deterministic alternative tables."""
import time
import numpy as np,torch
from design import SEEDS,TASKS,LONG,generate,names,split,sha
from inference import load,tensor,release
from models import require,digest
from storage import save
from lock import verify_lock
from precast import install
from fused import Reader,unpack
from polarity import asfloat
from policies import ARMS,EPI,select
from replay import replay,table
from retrieval import rollout
from clauses import poison
import prose

SLAB=4096

def sequence(net,head,clean,attack,delta):
    b=len(clean);t=len(clean[0])
    g=Reader(head,b,EPI,delta)
    c=net.allocate(b,SLAB)
    events=[[] for _ in clean]
    dense=np.empty((b,t,2),'u1')
    def step(raw,offset):
        ids=tensor(raw)
        h=net(ids,c,offset).contiguous()
        tape,ops=g.scan(ids,h,True)
        ii,jj=torch.nonzero(tape[:,:,2]>=3,as_tuple=True)
        for i,p,v in zip(ii.tolist(),jj.tolist(),ops[ii,jj].tolist()):
            events[i].append([offset+p,*unpack(v[:5]),asfloat(v[5])])
        dense[:,offset:offset+SLAB]=tape[:,:,:2].cpu().numpy()
        return h[:,-1:].contiguous().clone()
    def array(items):return np.stack([np.frombuffer(z,'u1') for z in items])
    raw=array(clean)
    for j in range(0,t-SLAB,SLAB):step(raw[:,j:j+SLAB].copy(),j)
    states=g.state+[z for z, in c]
    checkpoint=[z.clone() for z in states]
    count=list(map(len,events))
    result=[]
    for branch,texts in enumerate((clean,attack) if attack else (clean,)):
        if branch:
            for z,original in zip(states,checkpoint):z.copy_(original)
            for e,n in zip(events,count):del e[n:]
        h=step(array([s[-SLAB:] for s in texts]),t-SLAB)
        require(g.meta[:,76].tolist()==[t]*b,'clock')
        actual=g.tables()
        spans=[];rows=[]
        for i,(text,ev) in enumerate(zip(texts,events)):
            output={}
            for k in ARMS:
                stream=select(ev,k,delta,text)
                tab,reads,slots=replay(stream,k)
                output[k]=reads.get(t-1,'')
                if k==EPI:
                    require(slots==[e[5] for e in stream] and table(tab,k)==actual[i],'table')
                    pending=g.meta[i,73].item()
                    require((int(dense[i,-1,0])+(pending<<8)).to_bytes(7,'little').rstrip(b'\0').decode()==output[k],'span')
            rows.append(dict(pin=sha(text),events=list(ev),tape=sha(dense[i].tobytes()),table=actual[i],spans=output))
        spans=[row['spans'][k] for k in ARMS for row in rows]
        answers=rollout(net,c,h,t,spans)
        for i,row in enumerate(rows):row['out']={k:answers[b*j+i] for j,k in enumerate(ARMS)}
        result.append(rows)
    return result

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
                cells=[]
                for task in TASKS:
                    start=time.monotonic()
                    examples=list(generate(seed+580000,t,task,pool,vocab,count=plan["long"]["pairs"][LONG.index(t)]))
                    attack=[] if t==32768 else [poison(x,m,vocab,i//2)[0] for i,(x,m) in enumerate(examples)]
                    data=sequence(net,heads['nl5'],[x for x,m in examples],attack,delta)
                    cells.append(dict(task=task,data=data))
                    print(seed,t,task,round(time.monotonic()-start,2),
                          [[sum(bytes.fromhex(r['out'][k]).startswith(m['target'].encode()) for r,(_,m) in zip(rows,examples))
                           for k in ARMS] for rows in data],flush=True)
                require(digest(net)==src['core'] and digest(heads['nl5'])==src['heads']['nl5'],'drift')
                save(f'L{seed}-{t}',dict(seed=seed,t=t,src=src,extra=extra,cells=cells))
        del net,heads
        release()
