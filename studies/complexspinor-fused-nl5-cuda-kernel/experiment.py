"""Paired stress evaluation. The unmodified reader is the ≤3 subset of the extended tape."""
import gzip
import json
from pathlib import Path
import time
import numpy as np
import torch
from models import require,digest,sdpa_kernel,SDPBackend
from inference import load,tensor,parse,release
from retrieval import rollout
from design import LONG,TASKS,SEEDS,generate,names,split,sha
import memory
import prose

def save(path,data):
    Path('raw/'+path+'.gz').write_bytes(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),5,mtime=0))

def read(path):
    return json.loads(gzip.decompress(Path('raw/'+path+'.gz').read_bytes()))

def calibrated(seed,r,prefix="cal"):
    path=Path(f'weights/{prefix}{seed}.npz')
    info=json.loads(Path(f'raw/{prefix}fit{seed}.json' if prefix=='prose' else f'raw/fit{seed}.json').read_text())
    require(sha(path.read_bytes())==info['file'],'calibration transport')
    with torch.no_grad(),np.load(path) as weights:
        for k,v in r.named_parameters():
            v.copy_(torch.from_numpy(weights[k]))
    require(digest(r)==info['final'],'calibration digest')
    return r

def extend(net,t):
    angles=torch.outer(torch.arange(t+32),10000.**(-torch.arange(32)/32.))
    table=torch.polar(torch.ones_like(angles),angles)[:,None,None,:].cuda()
    require(torch.equal(table[:len(net.rope)],net.rope),'RoPE overlap')
    net.rope=table

def predict(net,heads,rows,kind):
    raw=np.stack([np.frombuffer(row[0],'u1') for row in rows])
    ids=tensor(raw)
    b,t=ids.shape
    cache=net.allocate(b,t+7)
    h=net(ids,cache)
    records=[dict(pin=m['pin']) for _,m in rows]
    spans={'dense':['']*b}
    if heads:
        events=parse(net,heads,ids,h,max_hops=4)['nl5']
        for row,ev in zip(records,events):
            row['ev']=ev
        for k in (3,4):
            spans[str(k)]=[memory.replay([e for e in ev if len(e[2])<=k])[1].get(t-1,'') for ev in events]
    pred=rollout(net,cache,h,t,sum(spans.values(),[]))
    for j,k in enumerate(spans):
        for row,y in zip(records,pred[b*j:b*(j+1)]):
            row[k]=y
    return records

def elapsed(net,heads,example):
    ids=tensor(np.frombuffer(example[0],dtype='u1').copy()[None])
    t=ids.shape[1]
    def task():
        cache=net.allocate(1,t+7)
        h=net(ids,cache)
        span=''
        if heads:
            ev=parse(net,heads,ids,h,max_hops=4)['nl5'][0]
            span=memory.replay(ev)[1].get(t-1,'')
        return rollout(net,cache,h,t,[span])
    task()
    times=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        t0=time.perf_counter_ns()
        task()
        torch.cuda.synchronize()
        times.append(time.perf_counter_ns()-t0)
    return dict(ns=times,peak=torch.cuda.max_memory_allocated())

@torch.no_grad()
def run(stage,plan,board):
    vocab=names(plan)
    pool=prose.pool(split(plan,'test'))
    for seed in SEEDS:
        arm='A' if stage=='a' else 'C'
        net,heads,src=load(seed,arm,plan,['nl5'] if stage in ('base','cal','prose') else [])
        if stage in ('cal','prose'):
            calibrated(seed,heads['nl5'],stage)
        if arm=='A':
            extend(net,max(LONG))
        cells=[]
        timing={}
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            for t in LONG:
                for suite in TASKS:
                    examples=list(generate(seed,t,suite,pool,vocab))
                    if suite=='one':
                        timing[t]=elapsed(net,heads,examples[0])
                        print(stage,seed,t,timing[t])
                    if stage=='c':
                        break
                    bs=131072//t
                    rows=[]
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    for i in range(0,len(examples),bs):
                        rows.extend(predict(net,heads,examples[i:i+bs],stage))
                    ns=time.perf_counter_ns()-start
                    peak=torch.cuda.max_memory_allocated()
                    cells.append(dict(t=t,suite=suite,rows=rows,ns=ns,peak=peak))
                    print(stage,seed,t,suite,round(ns*1e-9,2),peak,[
                        sum(bytes.fromhex(row[k]).startswith(m['target'].encode()) for row,(_,m) in zip(rows,examples))
                        for k in rows[0] if k in ('dense','3','4')])
        require(digest(net)==src['core'],'core drift')
        save(stage+str(seed),dict(seed=seed,core=src['core'],router=digest(heads['nl5']) if heads else None,
                                  cells=cells,vocab=vocab,timing=timing))
        del net,heads
        release()
