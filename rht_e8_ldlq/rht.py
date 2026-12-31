"""One-pass full-Gram block LDLQ and per-row scale fits. No test input."""
import sys, ctypes as ct, functools, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (ROOT, CACHE, RESULTS, original, np, ptr, check, sha, writejson,
                    rss, path, SHAPES)
from rotation import basis, gram, SOURCES
from codec import pack, formats, settings, unpack_codes

E=('e12zero','e15zero')
SCALAR=('int2','trit','mix12','mix15')
# N fixed, S scale, D feedback, L feedback+scale. X repeats L at zero ridge.
GROUPS={
    'main':[f'{fmt}_r64{mode}' for fmt in E for mode in 'LDNS'],
    'double':[f'{fmt}_d64{mode}' for fmt in E for mode in 'LDNS'],
    'wide':[f'{fmt}_r128{mode}' for fmt in E for mode in 'LDNS'],
    'both':[f'{fmt}_d128{mode}' for fmt in E for mode in 'LDNS'],
    'control':[f'{fmt}_r64{mode}' for fmt in SCALAR for mode in 'LS'],
    'axis':[f'{fmt}_i64{mode}' for fmt in E for mode in 'LS'],
    'exact':['e15zero_r64X'],
    'exact_double':['e15zero_d64X'],
}
METHODS=sum(GROUPS.values(),[])
RIDGE=1e-4

@functools.cache
def kernel():
    dll=ct.CDLL(str(ROOT/'build/quant.so'))
    check(dll.init_book()==1,'quantizer dictionary')
    return dll

def feedback(h):
    """H=C C^T=(I+F) blockdiag(C_jj C_jj^T) (I+F)^T with strict lower F."""
    k=len(h)
    c=np.linalg.cholesky(h)
    v=c.reshape(k//8,8,k//8,8)
    idx=np.arange(k//8)
    inv=np.linalg.inv(v[idx,:,idx,:])
    out=np.empty((k//8,k,8),'f4')
    for j in idx:
        out[j]=c[:,j*8:j*8+8]@inv[j]
        out[j,8*j:8*j+8]=0
    return out

def encode(w,bits,f):
    # Fixed RMS multipliers, common to raw and feedback arms.
    m,k=w.shape
    mul=np.array([0,.8,.5,1.22]+[0]*8+[.82,0,0,.64])
    s=(np.sqrt((w*w).mean(axis=1,dtype='f8'))*mul[bits]).astype('f4')
    y=np.empty_like(w,dtype='i1')
    ids=np.empty((m,k//8),'u2')
    check(s.min()>0,'empty row')
    ok=kernel().encode(m,k,ptr(w),ptr(s),ptr(f) if f is not None else None,
                       ptr(bits),ptr(y),ptr(ids))
    check(ok==1,'finite quantization')
    return y,ids,s

def refine(w,y,initial):
    # Conditional row least squares, FP32 products and binary64 reductions.
    num=np.sum(w*y,axis=1,dtype='f8')
    den=np.sum(y*y,axis=1,dtype='f8')
    use=(den>0)&(num>0)
    s=np.divide(num,den,where=use,out=initial.astype('f8')).astype('f4')
    check(np.all((s-initial)*((s.astype('f8')+initial)*den-2*num)<=1.e-10),'scale loss')
    return s

def fit(group,methods=None):
    if methods is None: methods=GROUPS[group]
    _,side,b,_=settings(methods[0])
    check(all(settings(m)[1:3]==(side,b) for m in methods),'mixed transform batch')
    a=0. if group.startswith('exact') or group.startswith('undamped') else RIDGE
    tmp={key:path(key).with_suffix('.partial') for key in methods}
    files={key:file.open('wb') for key,file in tmp.items()}
    start=time.monotonic()
    for l in range(30):
        last=None
        for n in SHAPES:
            w=basis(original(l,n),l,n,side,b)
            if last!=SOURCES[n]:
                last=SOURCES[n]
                g=np.load(CACHE/'grams'/f'cal.{l}.{last}.npy')[:-1].astype('f8')
                h=gram(g,l,n,side,b)
                h=(h+h.T)*.5
                h.flat[::len(h)+1]+=a
                f=feedback(h)
                del g,h
            cache={}
            for method,out in files.items():
                fmt,_,_,mode=settings(method)
                bits=formats(fmt,n)
                key=(fmt,mode in 'DLXZ')
                if key not in cache:
                    y,ids,s=encode(w,bits,f if key[1] else None)
                    data=[]
                    for width in np.unique(bits):
                        sel=bits==width
                        width=int(width)
                        buf=pack(width,y[sel],ids[sel])
                        check(np.array_equal(unpack_codes(width,buf,w.shape[1]),y[sel]),'round trip')
                        data.append((width,sel,buf))
                    cache[key]=sorted(data,reverse=True),s,refine(w,y,s)
                data,s,opt=cache[key]
                for _,sel,buf in data:
                    buf.tofile(out)
                    ((opt if mode in 'LSX' else s)[sel]*32).tofile(out)
        print(group,l,round(time.monotonic()-start,1),rss(),flush=True)
    results={}
    for method,out in files.items():
        out.close()
        check(not path(method).is_symlink(),'immutable cache')
        tmp[method].replace(path(method))
        results[method]=dict(sha256=sha(path(method)),size=path(method).stat().st_size)
    writejson(RESULTS/f'fit-{group}.json',dict(fits=results,ridge=a,rss_kib=rss()))

if __name__=='__main__':
    for group in sys.argv[1:] or GROUPS:
        fit(group)
