"""CPU-only quantized MLP fit. No held-out features, labels or prompt generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import numpy as np
from graph import windows,WIDTH,HIDDEN,CLASSES
from prompts import short
from stimuli import pin

def fit(seed):
    x,_,y=short(seed,1024)
    rng=np.random.default_rng(seed+26)
    a=windows(x).reshape(-1,WIDTH)
    y=y.ravel()
    idx=[np.flatnonzero(y==i) for i in range(5)]
    params=[rng.normal(0,.15,(WIDTH*CLASSES,HIDDEN)),np.zeros(HIDDEN),
            rng.normal(0,.15,(HIDDEN,5)),np.zeros(5)]
    m=[0.]*4
    v=[0.]*4
    eye=np.eye(CLASSES)
    for step in range(1,601):
        ix=np.concatenate([rng.choice(group,n) for group,n in zip(idx,[256,64,64,64,64])])
        z=eye[a[ix]].reshape(len(ix),-1)
        w,b,u,c=params
        h=np.maximum(z@w+b,0.)
        logits=h@u+c
        ex=np.exp(logits-logits.max(1,keepdims=True))
        d=(ex/ex.sum(1,keepdims=True)-np.eye(5)[y[ix]])/len(ix)
        g=(d@u.T)*(h>0)
        for j,grad in enumerate([z.T@g,g.sum(0),h.T@d,d.sum(0)]):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            params[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    weights=[np.rint(z*scale).astype(int).tolist() for z,scale in zip(params,[64,64,64,4096])]
    return dict(train=pin(x),labels=pin(y),steps=step,weights=weights)

if __name__=='__main__':
    plan=json.loads(Path('PREREGISTRATION.json').read_text())
    records={s:fit(s) for s in plan['seeds']}
    Path('detectors.json').write_text(json.dumps(records,separators=(',',':'))+'\n')
