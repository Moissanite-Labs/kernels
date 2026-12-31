"""Separate arithmetic change. FP32 core compute on C instead of autocast."""
import torch
from design import BATCHES,SEEDS
from inference import load,release
from decode import measure,prompts
from fused import Fused
from lock import verify_lock
from storage import calibrated,save
from precast import install

@torch.no_grad()
def run(stage,plan,board):
    winner=verify_lock()
    for seed in SEEDS:
        net,heads,_=load(seed,'C',plan,['nl5'])
        install(net,False)
        test=prompts(seed,plan)
        cells=[]
        for arm in ('np','cp2'):
            if arm=='cp2':
                heads['nl5']=calibrated(seed,heads['nl5'],winner)
            for b in BATCHES:
                cells.append(dict(arm=arm,b=b,stream=measure('fp32',b,net,heads,test,None,Fused)))
        save('FP'+str(seed),cells)
        del net,heads
        release()
