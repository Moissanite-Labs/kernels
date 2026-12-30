"""Dense flash attention, same seven-byte feedback and paired data as the streaming arms."""
import time,traceback
import torch
import numpy as np
from design import SEEDS,LONG,TASKS,names,generate,split
from storage import save
from inference import tensor,load,release
from models import digest,require,sdpa_kernel,SDPBackend
from retrieval import rollout
from precast import install
import lengths,prose

def extend(net,t):
    angles=torch.outer(torch.arange(t+32),10000.**(-torch.arange(32)/32.))
    table=torch.polar(torch.ones_like(angles),angles)[:,None,None,:].cuda()
    require(torch.equal(table[:len(net.rope)],net.rope),'RoPE overlap')
    net.rope=table

def predict(net,rows):
    ids=tensor(np.stack([np.frombuffer(x,'u1') for x,m in rows]))
    b,t=ids.shape
    cache=net.allocate(b,t+7)
    h=net(ids,cache)
    return rollout(net,cache,h,t,['']*b)

def benchmark(fn):
    gold=fn()
    ns=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        start=time.perf_counter_ns()
        current=fn()
        torch.cuda.synchronize()
        ns.append(time.perf_counter_ns()-start)
        require(current==gold,'timing stability')
    return dict(ns=ns,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),answer=gold)

def first(seed,t,pool,vocab):
    if t in LONG:
        return next(generate(seed+580000,t,'one',pool,vocab))
    return next(lengths.generate(seed,t,{2048:1952,4096:4000,8192:8000}[t],'one',pool))

def horizon(seed,t,pool,vocab,plan):
    net,_,src=load(seed,'A',plan)
    extra=install(net)
    if t in LONG:
        extend(net,t)
    sample=first(seed,t,pool,vocab)
    start=time.perf_counter_ns()
    timing=benchmark(lambda:predict(net,[sample]))
    print('Ap',seed,t,timing,flush=True)
    cells=[]
    if t in LONG:
        for task in TASKS:
            rows=list(generate(seed+580000,t,task,pool,vocab))
            answers=[]
            bs=131072//t
            torch.cuda.reset_peak_memory_stats()
            a=time.perf_counter_ns()
            for i in range(0,len(rows),bs):
                answers.extend(predict(net,rows[i:i+bs]))
            cells.append(dict(task=task,pins=[m['pin'] for _,m in rows],answers=answers,ns=time.perf_counter_ns()-a,peak=torch.cuda.max_memory_allocated()))
            print(seed,t,task,round(cells[-1]['ns']/1e9,2),cells[-1]['peak'],flush=True)
    require(digest(net)==src['core'],'core drift')
    return dict(seed=seed,t=t,extra=extra,core=src['core'],timing=timing,cells=cells,elapsed=time.perf_counter_ns()-start)

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for seed in SEEDS:
            for t in (2048,4096,8192,*LONG):
                start=time.perf_counter_ns()
                torch.cuda.reset_peak_memory_stats()
                try:
                    row=horizon(seed,t,pool,vocab,plan)
                except (torch.cuda.OutOfMemoryError,RuntimeError) as exc:
                    if not isinstance(exc,torch.cuda.OutOfMemoryError) and not any(x in str(exc).lower() for x in ('memory','sequence length','context length')):
                        raise
                    row=dict(seed=seed,t=t,error=str(exc),peak=torch.cuda.max_memory_allocated(),elapsed=time.perf_counter_ns()-start)
                    traceback.clear_frames(exc.__traceback__)
                    torch.cuda.empty_cache()
                save(f'A{seed}-{t}',row)
                release()
