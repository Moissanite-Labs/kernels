"""Only validation bytes and pre-existing frozen checkpoints."""
import numpy as np
import torch
from inference import load,release,tensor
from design import SEEDS,split,sha
from storage import save
from models import digest,require
from precast import install
from fused import Reader,extract
import samples,prose

@torch.no_grad()
def run(stage,plan,board):
    raw=split(plan,'validation')
    pool=prose.pool(raw,exclude=prose.TRAIN)
    for seed in SEEDS:
        net,heads,src=load(seed,'C',plan,['nl5'])
        install(net)
        records=[]
        def detect(group,task):
            x=tensor(np.stack([np.frombuffer(b,'u1') for b,m in group]))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=net(x).contiguous()
            g=Reader(heads['nl5'],len(group),'MINMARG-32')
            tape,ops=g.scan(x,h,True)
            events=[[] for _ in group]
            extract(tape,ops,events)
            for (b,m),ev in zip(group,events):
                records.append(dict(pin=sha(b),task=task,T=len(b),ev=ev,gold=m.get('gold',[]),target=m.get('target','')))
        wiki=[(raw[i:i+8192],{}) for i in range(0,len(raw),8192)]
        for i in range(0,len(wiki)-1,24):
            detect(wiki[i:min(i+24,len(wiki)-1)],'wiki')
        detect(wiki[-1:],'wiki')
        for t,task,examples in samples.validation(seed,pool,samples.validation_names(seed,raw)):
            for i in range(0,len(examples),32):
                detect(examples[i:i+32],task)
        require(digest(net)==src['core'],'frozen')
        save(f'V{seed}',dict(seed=seed,validation=sha(raw),src=src,rows=records))
        print('validation',seed,len(records))
        del heads,net
        release()
