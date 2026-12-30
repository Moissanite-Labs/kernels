"""Real bounded prefill, device feedback, and separate full-prefix decision audits."""
import time,hashlib
import torch
import numpy as np
from design import SEEDS,TASKS,LONG,generate,names,split,sha
from inference import load,parse,tensor,release
from models import require,digest
from storage import calibrated,save
from lock import verify_lock
from attention import benchmark,first
from precast import install
from fused import Stream
import memory,prose

SLAB=4096

def read_events(index,data,events,offset):
    for (i,p),(x,y,r) in zip(index,data):
        chain=[]
        while r:
            chain.append(int(r%4)-1)
            r//=4
        def word(v):
            return int(v).to_bytes(7,'little').rstrip(b'\0').decode('ascii')
        events[i].append([int(p)+offset,word(x),chain,word(y)])

def drive(net,heads,raw,trace=False,bare=True):
    """With trace disabled, only one input slab and the fixed caches live on GPU."""
    b,t=raw.shape
    cache=net.allocate(b,SLAB)
    streams={k:Stream(net,h,b) for k,h in heads.items()}
    if trace:
        events={k:[[] for i in range(b)] for k in heads}
        tapes={k:np.empty((b,t,2),'u1') for k in heads}
        hidden=[hashlib.sha256() for _ in range(b)]
    for j in range(0,t,SLAB):
        ids=tensor(raw[:,j:j+SLAB].copy())
        h=net(ids,cache,j).contiguous()
        if trace:
            for acc,block in zip(hidden,h.cpu().numpy()):
                acc.update(block)
        copies={}
        for k,g in streams.items():
            tape,operands=g.scan(ids,h,trace)
            copies[k]=tape[:,-1:,0].long()
            if trace:
                tapes[k][:,j:j+ids.size(1)]=tape.cpu().numpy()
                idx=torch.nonzero(tape[:,:,1])
                data=operands[idx[:,0],idx[:,1]]
                read_events(idx.tolist(),data.tolist(),events[k],j)
                del operands,idx,data
            del tape
        if j+ids.size(1)==t:
            last=h[:,-1:].contiguous()
        del h,ids
    out={}
    if bare:
        copies['C']=torch.zeros(b,1,dtype=torch.long,device='cuda')
    for key,cp in copies.items():
        c=cache if len(copies)==1 else [(v.clone(),) for v, in cache]
        scores=net.head(last)
        x=torch.where(cp>0,cp,scores.argmax(-1))
        answer=[]
        for j in range(7):
            answer.append(x)
            z=net(x,c,t+j)
            scores=net.head(z)
            if key in streams:
                scores,_,_=streams[key].step(x,z,scores)
            x=scores.argmax(-1)
        out[key]=[r.tobytes().hex() for r in torch.cat(answer,1).byte().cpu().numpy()]
    if trace:
        return out,events,tapes,[acc.hexdigest() for acc in hidden]
    return out

def decision_matrix(rows,t):
    exp=np.zeros((len(rows),t,2),'u1')
    for j,ev in enumerate(rows):
        for p,_,_,y in ev:
            exp[j,p,1]=1 if y else 2
        for p,ch in memory.patches(memory.replay(ev)[1],t).items():
            exp[j,p,0]=ch
    return exp

def batch(net,heads,examples):
    raw=np.stack([np.frombuffer(x,'u1') for x,m in examples])
    b,t=raw.shape
    out,events,tapes,hidden=drive(net,heads,raw,True)
    rows=[dict(pin=m['pin'],out={k:answers[j] for k,answers in out.items()},checks={}) for j,(x,m) in enumerate(examples)]
    # Independent, non-chunked backbone and PyTorch bulk router. Separate
    # allocator peak from the production workload and keep reference B*T bounded.
    bs=131072//t
    for i in range(0,b,bs):
        ids=tensor(raw[i:i+bs])
        h=net(ids)
        ref=parse(net,heads,ids,h,max_hops=4)
        bulk_h=h.cpu().numpy()
        for u,row in enumerate(rows[i:i+bs]):
            row['hidden']=hidden[i+u]
            row['bulk_hidden']=sha(bulk_h[u].tobytes())
        for k in heads:
            expected=decision_matrix(ref[k],t)
            for u,row in enumerate(rows[i:i+bs]):
                actual=tapes[k][i+u]
                diffs=(expected[u]!=actual).sum(0).tolist()
                ev=events[k][i+u]
                row['checks'][k]=dict(events=ev,bulk=ref[k][u],differences=diffs,
                    fused=sha(actual.tobytes()),expected=sha(expected[u].tobytes()),
                    # Sparse trace includes every nonzero decision including copied values.
                    nonzero=[[int(p),int(actual[p,0]),int(actual[p,1])] for p in np.flatnonzero(actual.any(1))])
        del h,ids,bulk_h
    return rows

def horizon(seed,t,pool,vocab,plan,winner):
    timings={}
    sample=first(seed,t,pool,vocab)
    raw=np.frombuffer(sample[0],'u1')[None]
    for arm in ['C','nl5','cal']:
        net,heads,src=load(seed,'C',plan,[] if arm=='C' else ['nl5'])
        extra=install(net)
        if arm=='cal':
            heads={'cal':calibrated(seed,heads['nl5'],winner)}
        timings[arm]=benchmark(lambda:drive(net,heads,raw,bare=not heads))
        print('stream',seed,t,arm,timings[arm],flush=True)
        del net,heads
        release()
    cells=[]
    net,heads,src=load(seed,'C',plan,['nl5'])
    install(net)
    heads['cal']=calibrated(seed,heads['nl5'],winner)
    if t in LONG:
        for task in TASKS:
            examples=list(generate(seed+580000,t,task,pool,vocab))
            start=time.perf_counter_ns()
            torch.cuda.reset_peak_memory_stats()
            rows=[]
            for i in range(0,len(examples),16):
                rows.extend(batch(net,heads,examples[i:i+16]))
            ns=time.perf_counter_ns()-start
            peak=torch.cuda.max_memory_allocated()
            cells.append(dict(task=task,rows=rows,ns=ns,audit_peak=peak))
            print(seed,t,task,round(ns/1e9,2),sum(r['hidden']!=r['bulk_hidden'] for r in rows),
                  {k:[sum(bytes.fromhex(r['out'][k]).startswith(m['target'].encode()) for r,(_,m) in zip(rows,examples)),
                      sum(sum(r['checks'][k]['differences']) for r in rows)] for k in heads},flush=True)
    require(digest(net)==src['core'],'core drift')
    save(f'S{seed}-{t}',dict(seed=seed,t=t,core=src['core'],heads={k:digest(v) for k,v in heads.items()},
                   extra=extra,timing=timings,cells=cells))

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    winner=verify_lock()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for seed in SEEDS:
            for t in (2048,4096,8192,*LONG):
                horizon(seed,t,pool,vocab,plan,winner)
                release()
