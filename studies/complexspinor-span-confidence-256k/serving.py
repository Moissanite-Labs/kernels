"""Seed-paired synchronized production runs with CUPTI outside timing."""
import torch
from decode import measure,prompts
from design import BATCHES,SEEDS
from storage import save
from lock import verify_lock
from inference import load,release
from models import SDPBackend,sdpa_kernel,digest,require
from precast import install

@torch.no_grad()
def run(stage,plan,board):
    seed=int(stage)
    delta=verify_lock(seed)
    test=prompts(seed,plan)
    cells=[]
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    arms=plan['arms']
    with torch.cuda.stream(stream),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for i,b in enumerate(BATCHES):
            j=(i+SEEDS.index(seed))%len(arms)
            for arm in arms[j:]+arms[:j]:
                net,heads,src=load(seed,'A' if arm==arms[0] else 'C',plan,['nl5'] if arm in arms[2:] else [])
                extra=install(net)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    info=measure(arm,b,net,heads,test,board,seed,delta)
                info.update(src=src,extra=extra)
                require(digest(net)==src['core'] and (not heads or digest(heads['nl5'])==src['heads']['nl5']),'drift')
                cells.append(info)
                print(seed,arm,b,info['peak'],len(info['ops']),flush=True)
                del net,heads
                release()
    save('D'+stage,dict(seed=seed,cells=cells,tiling=['qkv',64],
         reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
         tf32=torch.backends.cuda.matmul.allow_tf32))
