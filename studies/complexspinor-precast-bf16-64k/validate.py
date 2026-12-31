"""No test access. Save individual validation decisions for CPU-only selection."""
import numpy as np
import torch
from inference import load,parse,release,tensor
from design import SEEDS,split,sha
from storage import recipes,calibrated,save
from models import digest,require
import samples,prose

@torch.no_grad()
def run(stage,plan,board):
    raw=split(plan,'validation')
    pool=prose.pool(raw,exclude=prose.TRAIN)
    for seed in SEEDS:
        net,heads,src=load(seed,'C',plan,['nl5'])
        heads.update({name:calibrated(seed,heads['nl5'],name) for name in recipes()})
        def detect(blobs):
            x=tensor(np.stack([np.frombuffer(b,'u1') for b in blobs]))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=net(x)
            return parse(net,heads,x,h,max_hops=4)
        wiki=[]
        for i in range(0,len(raw),8192):
            b=raw[i:i+8192]
            wiki.append(dict(pin=sha(b),ev={k:v[0] for k,v in detect([b]).items()}))
        cells=[]
        vocab=samples.validation_names(seed,raw)
        for t,task,examples in samples.validation(seed,pool,vocab):
            rows=[]
            for i in range(0,len(examples),8):
                group=examples[i:i+8]
                ev=detect([b for b,m in group])
                rows.extend(dict(pin=m['pin'],target=m['target'],ev={k:v[j] for k,v in ev.items()}) for j,(_,m) in enumerate(group))
            cells.append(dict(t=t,task=task,rows=rows))
            print('validation',seed,t,task,len(rows))
        require(digest(net)==src['core'],'frozen')
        save(f'V{seed}',dict(seed=seed,validation=sha(raw),core=src['core'],heads={k:digest(r) for k,r in heads.items()},wiki=wiki,cells=cells))
        del heads,net
        release()
