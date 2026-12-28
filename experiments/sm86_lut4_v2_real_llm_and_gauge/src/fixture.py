import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from books import _fit,gain,H,levels,panels,signs

def packet(k,adaptive):
    rng=np.random.default_rng(137)
    w=rng.normal(0,.02,(512,64))
    d=np.tile(signs(512),(64,1))
    _,m,ids=_fit(w,4,d,9,(0,1,2,3) if adaptive else (0,),None,(1.,))
    def wide(a):
        return np.ascontiguousarray(np.tile(a.reshape(64,8,-1),(1,(k+511)//512,1))[:,:k//64].reshape(64,-1))
    ids=wide(ids)
    data=ids[:,::2]+16*ids[:,1::2]
    m=wide(m)
    rot=((m>>14)&1).astype('u1')
    tab=np.r_[levels(4),panels(4).astype('e').ravel()].astype('f')
    z=tab[ids].reshape(-1,64)
    mask=(m>=32768).ravel()
    z[mask]=tab[16:].reshape(-1,2)[data.reshape(-1,32)[mask]].reshape(-1,64)
    z=(z*gain(m.ravel()&16383,9).astype('f')[:,None]).copy()
    sign=np.tile(signs(512).ravel(),(k+511)//512)[:k].astype('f')
    dense=z.astype(float)
    sel=rot.ravel()>0
    dense[sel]=(dense[sel]@H)*np.tile(sign.reshape(-1,64),(64,1))[sel]
    if not adaptive:
        m=m<<1
    return data,m,rot,z,sign,dense.reshape(64,k)

