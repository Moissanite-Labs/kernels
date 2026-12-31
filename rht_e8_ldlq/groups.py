"""Two scale groups per output row at the same four bytes as one FP32 scale."""
import sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (check, np, path, projection, original, CACHE, RESULTS, SHAPES,
                    rss, writejson, sha)
from rotation import basis, gram, SOURCES
from codec import unpack_codes, settings

GROUPED=[f'e{bits}zero_{side}64{mode}' for bits in (15,12) for side in 'rd' for mode in 'GP']
WIDE=[m.replace('64','128') for m in GROUPED]
# G freezes D codes (LDLQ), P freezes N codes (nearest).
def solve(w,y,h):
    """Minimize the positive definite calibration loss over two positive scales."""
    m,k=w.shape
    n=k//2
    a=y[:,:n].astype('f8')
    b=y[:,n:].astype('f8')
    dot=lambda v,z:np.einsum('ij,ij->i',v,z)
    ah=a@h[:n]
    bh=b@h[n:]
    aa=dot(a,ah[:,:n])
    bb=dot(b,bh[:,n:])
    ab=dot(a,bh[:,:n])
    aw=dot(ah,w)
    bw=dot(bh,w)
    det=aa*bb-ab*ab
    check((det>0).all(),'singular calibration scale fit')
    s=(aw*bb-bw*ab)/det
    t=(bw*aa-aw*ab)/det
    lo=2.**-29
    # Interior, both edges and their intersection cover the constrained optimum.
    ss=np.stack((np.maximum(s,lo),np.full(m,lo),np.maximum((aw-ab*lo)/aa,lo)))
    tt=np.stack((np.maximum(t,lo),np.maximum((bw-ab*lo)/bb,lo),np.full(m,lo)))
    cost=aa*ss*ss+2*ab*ss*tt+bb*tt*tt-2*(aw*ss+bw*tt)
    idx=cost.argmin(axis=0),np.arange(m)
    opt=np.stack((ss[idx],tt[idx]),axis=1)
    out=(opt*32).astype('<f2')
    check(np.isfinite(out).all() and out.min()>0,'group scale range')
    return out

def fit(width):
    methods=GROUPED if width==64 else WIDE
    label='grouped' if width==64 else 'widegroups'
    for side in 'rd':
        names=[m for m in methods if settings(m)[1]==side]
        files={m:path(m).with_suffix('.partial').open('wb') for m in names}
        start=time.monotonic()
        for l in range(30):
            last=None
            for n,(m,k) in SHAPES.items():
                w=basis(original(l,n),l,n,side,width)
                if SOURCES[n]!=last:
                    last=SOURCES[n]
                    h=gram(np.load(CACHE/'grams'/f'cal.{l}.{last}.npy')[:-1].astype('f8'),l,n,side,width)
                    h=(h+h.T)/2
                    h.flat[::k+1]+=1e-4
                for name,file in files.items():
                    base=name[:-1]+('D' if name[-1]=='G' else 'N')
                    data,_,_=projection(base,l,n)
                    y=unpack_codes(int(name[1:3]),data,k)
                    s=solve(w,y,h)
                    data.tofile(file)
                    s.tofile(file)
            print(side,l,round(time.monotonic()-start,1),rss(),flush=True)
        for name,file in files.items():
            file.close()
            Path(file.name).replace(path(name))
    fits={m:dict(sha256=sha(path(m)),size=path(m).stat().st_size) for m in methods}
    writejson(RESULTS/f'fit-{label}.json',dict(fits=fits,ridge=1e-4,rss_kib=rss()))

if __name__=='__main__':
    for width in map(int,sys.argv[1:] or [64,128]):
        check(width in (64,128),'transform block')
        fit(width)
