"""Test the algebra on every raw matrix and the FP32 inference implementation."""
import sys, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ctypes as ct
from common import SHAPES, RESULTS, ROOT, check, rss, np, original, writejson
from rotation import basis, signs, change, SOURCES
from model import transform

def run():
    lib=ct.CDLL(str(ROOT/'build/batch.so'))
    data={}
    digest=hashlib.sha256()
    for side in 'rd':
        for b in (64,128):
            rng=np.random.default_rng(20261211)
            d64=d32=0.
            count=0
            for l in range(30):
                for n,(m,k) in SHAPES.items():
                    w=original(l,n)
                    x=rng.standard_normal((3,k))
                    x/=np.linalg.norm(x,axis=1,keepdims=True)
                    si=signs(l,n)
                    so=signs(l,n,True)
                    check(np.array_equal(si,signs(l,SOURCES[n])),'shared sign schedule')
                    digest.update(si)
                    if side=='d': digest.update(so)
                    expected=x@w.astype('f8').T
                    u=change(x,si,b)
                    z=u@basis(w.astype('f8'),l,n,side,b).T
                    if side=='d': z=change(z,so,b,True)
                    d64=max(d64,float(abs(expected-z).max()))
                    x=x.astype('f4')
                    u=transform(lib,x,si,b)
                    check(np.array_equal(u,change(x,si,b)),'native input transform')
                    z=u@basis(w,l,n,side,b).T
                    if side=='d': z=transform(lib,z,so,b,True)
                    d32=max(d32,float(abs(x@w.T-z).max()))
                    count+=1
            check(max(d64,d32)<1e-5 and count==210,('orthogonality',side,b,d64,d32))
            data[side+str(b)]=dict(matrices=count,probes=3,max_abs_f64=d64,max_abs_f32=d32)
            print(side,b,d64,d32,flush=True)
    writejson(RESULTS/'orthogonal.json',dict(rotations=data,rss_kib=rss(),signs_sha256=digest.hexdigest()))

if __name__=='__main__': run()
