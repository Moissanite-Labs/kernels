"""Paired, rotated, synchronized benchmark. FP32 master checkpoint never replaced."""
import torch,traceback
from decode import check_online,measure,prompts
from design import BATCHES,SEEDS
from storage import calibrated,save
from lock import verify_lock
from fused import Fused
from inference import load,release
from models import SDPBackend,sdpa_kernel,digest,require
from online import Online
from precast import install

PRE=('Ap','Cp','np','cp2')
DENSE=('A','C','Ap','Cp')
CAL=('cal','cp2')

def setup(seed,arm,plan,winner):
    core='A' if arm in ('A','Ap') else 'C'
    net,heads,src=load(seed,core,plan,[] if arm in DENSE else ['nl5'])
    if arm in CAL:
        heads['nl5']=calibrated(seed,heads['nl5'],winner)
    extra=install(net,arm in PRE)
    return net,heads,src,extra

def test_probe(net,r,seed):
    a=check_online(net,r,seed)
    f=check_online(net,r,seed,Fused)
    print('probes',seed,a['mismatches'],f['mismatches'])
    return dict(reference=a,fused=f)

@torch.no_grad()
def run(stage,plan,board):
    seed=int(stage)
    winner=verify_lock()
    test=prompts(seed,plan)
    cells=[]
    probes={}
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    arms=plan['arms']
    with torch.cuda.stream(stream),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in ['fused','np','cal','cp2']:
            net,heads,_,_=setup(seed,arm,plan,winner)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                probes[arm]=test_probe(net,heads['nl5'],seed)
            del net,heads
            release()
        for i,b in enumerate(BATCHES):
            j=(i+SEEDS.index(seed))%len(arms)
            for arm in arms[j:]+arms[:j]:
                net,heads,src,extra=setup(seed,arm,plan,winner)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    try:
                        info=measure(arm,b,net,heads,test,board,Online if arm=='unfused' else Fused)
                        if arm=='cp2':
                            info['reference']=measure('check',b,net,heads,test,None,Online)
                    except torch.cuda.OutOfMemoryError as exc:
                        info=dict(arm=arm,batch=b,oom=str(exc),peak=torch.cuda.max_memory_allocated())
                        traceback.clear_frames(exc.__traceback__)
                        torch.cuda.empty_cache()
                info.update(core=digest(net),head=digest(heads['nl5']) if heads else None,extra=extra)
                require(info['core']==src['core'],'core drift')
                cells.append(info)
                print(seed,arm,b,info.get('peak'),info.get('oom',''),flush=True)
                del net,heads
                release()
    save('D'+stage,dict(seed=seed,cells=cells,probes=probes,tiling=['qkv',64],
         reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
         tf32=torch.backends.cuda.matmul.allow_tf32))
