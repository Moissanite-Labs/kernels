"""Paired benchmark of the six captured arms. Never select the fastest trial."""
import torch
from decode import check_online,measure,prompts
from design import BATCHES,SEEDS
from experiment import calibrated,save
from fused import Fused
from inference import load,release
from models import SDPBackend,sdpa_kernel,digest,require
from online import Online
from precision import tile_64

ARMS=('A','C','unfused','fused','cal','lf')

def test_probe(net,r,seed):
    a=check_online(net,r,seed)
    f=check_online(net,r,seed,Fused)
    print('probes',seed,a['mismatches'],f['mismatches'])
    return dict(reference=a,fused=f)

@torch.no_grad()
def run(stage,plan,board):
    seed=int(stage)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    test=prompts(seed,plan)
    cells=[]
    probes={}
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        net,heads,_=load(seed,'C',plan,['nl5'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            probes['fused']=test_probe(net,heads['nl5'],seed)
            probes['lf']=test_probe(net,calibrated(seed,heads['nl5']),seed)
            probes['cal']=test_probe(net,calibrated(seed,heads['nl5'],'prose'),seed)
        del net,heads
        release()
        for i,b in enumerate(BATCHES):
            j=(i+SEEDS.index(seed))%len(ARMS)
            for arm in ARMS[j:]+ARMS[:j]:
                core='A' if arm=='A' else 'C'
                net,heads,src=load(seed,core,plan,[] if arm in ('A','C') else ['nl5'])
                if arm in ('cal','lf'):
                    calibrated(seed,heads['nl5'],'prose' if arm=='cal' else 'cal')
                tile_64(net,['qkv'])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    engine=Fused if arm in ('fused','cal','lf') else Online
                    try:
                        info=measure(arm,b,net,heads,test,board,engine)
                        if arm in ('cal','lf'):
                            info['reference']=measure('check',b,net,heads,test,None)
                    except torch.cuda.OutOfMemoryError as exc:
                        info=dict(arm=arm,batch=b,oom=str(exc))
                info.update(core=digest(net),head=digest(heads['nl5']) if heads else None)
                require(info['core']==src['core'],'core drift')
                cells.append(info)
                print(seed,arm,b,info.get('peak',info.get('oom')))
                del net,heads
                release()
    save('D'+stage,dict(seed=seed,cells=cells,probes=probes,tiling=['qkv',64],
         reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
         tf32=torch.backends.cuda.matmul.allow_tf32))
