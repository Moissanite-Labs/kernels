"""Orthogonal changes of basis. Use a final 64-point tile at odd multiples of 64."""
import functools
import numpy as np
from common import SHAPES, check

SOURCES = dict(q='q',k='q',v='q',o='o',gate='gate',up='gate',down='down')

@functools.cache
def signs(layer, name, output=False):
    key = name if output else SOURCES[name]
    seed = 20261211 + 16*layer + 8*int(output) + list(SHAPES).index(key)
    g = np.random.Generator(np.random.PCG64(seed))
    v = (2*g.integers(2, size=SHAPES[name][0 if output else 1])-1).astype('f4')
    v.setflags(write=False)
    return v

def hadamard(x, block):
    """Normalized Sylvester butterflies along the last axis."""
    n=x.shape[-1]
    check(n%64==0 and block in (64,128),'unsupported dimension')
    y=np.array(x, order='C', copy=True)
    for start,end,b in [(0,n//block*block,block),(n//block*block,n,64)]:
        if start==end:
            continue
        tile=y[...,start:end]
        d=1
        while d<b:
            z=tile.reshape(*y.shape[:-1],-1,2,d)
            plus=z[...,0,:]+z[...,1,:]
            z[...,1,:]=z[...,0,:]-z[...,1,:]
            z[...,0,:]=plus
            d*=2
        tile *= b**-0.5
    return y

def change(x, s, block, inverse=False):
    return hadamard(x,block)*s if inverse else hadamard(x*s,block)

def basis(w,l,n,side,b,inverse=False):
    if side=='i':
        return w
    if side=='d':
        w=change(w.T,signs(l,n,True),b,inverse).T
    return change(w,signs(l,n),b,inverse)

def gram(g,l,n,side,b):
    if side=='i':
        return g
    s=signs(l,n)
    return change(change(g,s,b).T,s,b).T
