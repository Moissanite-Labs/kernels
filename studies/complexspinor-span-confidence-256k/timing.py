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
    for _ in range(3):
        start=time.perf_counter_ns()
        current=fn()
        torch.cuda.synchronize()
        ns.append(time.perf_counter_ns()-start)
        require(current==gold,'timing stability')
    return dict(ns=ns,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),answer=gold)
from lock import verify_lock
from ladder import drive

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    result=[]
    board_bytes=torch.cuda.get_device_properties(0).total_memory
    for seed in SEEDS:
        delta=verify_lock(seed)
        for t in LONG:
            pair=next(generate(seed+580000,t,'one',pool,vocab))
            raw=np.frombuffer(pair[0],'u1')[None]
            for arm in plan['arms']:
                a=arm=='A-precast'
                if a:
                    if 32768*(t+7)+256*2**20>=min(5.5*2**30,board_bytes*.73):continue
                net,heads,src=load(seed,'A' if a else 'C',plan,['nl5'] if arm in plan['arms'][2:] else [])
                extra=install(net)
                if a: extend(net,t)
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                    z=benchmark(lambda:predict(net,[pair]) if a else drive(net,heads.get('nl5'),raw,[arm],delta))
                require(digest(net)==src['core'],'core')
                result.append(dict(seed=seed,t=t,arm=arm,src=src,extra=extra,board=board_bytes,pin=pair[1]['pin'],**z))
                print(seed,t,arm,z['peak'],sorted(z['ns'])[1],flush=True)
                del net,heads
                release()
    save('timing',result)
