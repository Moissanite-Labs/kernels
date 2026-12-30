"""Supplementary repeat of the pinned A accuracy controls through 64K."""
import time
import torch
import prose
from design import SEEDS,TASKS,LONG,names,split,generate
from models import require,digest,sdpa_kernel,SDPBackend
from timing import extend,predict
from inference import load,release
from precast import install
from storage import save

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for seed in SEEDS:
            for t in LONG[:3]:
                net,_,src=load(seed,'A',plan)
                extra=install(net)
                extend(net,t)
                cells=[]
                b=131072//t
                require(32768*b*(t+7)+256*2**20<.73*torch.cuda.get_device_properties(0).total_memory,'conservative A bound')
                for task in TASKS:
                    samples=list(generate(seed+580000,t,task,pool,vocab))
                    start=time.monotonic_ns()
                    out=[]
                    for i in range(0,len(samples),b):
                        out.extend(predict(net,samples[i:i+b]))
                    cells.append(dict(task=task,pins=[m['pin'] for x,m in samples],answers=out,ns=time.monotonic_ns()-start))
                    print(seed,t,task,sum(bytes.fromhex(y).startswith(m['target'].encode()) for y,(x,m) in zip(out,samples)),flush=True)
                require(digest(net)==src['core'],'frozen')
                save(f'A{seed}-{t}',dict(seed=seed,t=t,src=src,extra=extra,cells=cells))
                del net
                release()
