"""Independent small-batch oracle, including two FP16 scales and 128/64 tails."""
import sys, ctypes as ct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import np, ptr, ROOT, RESULTS, check, original, writejson, rss, SHAPES
from codec import read
from rotation import change, signs
import rht

def run(san=False):
    dll=ct.CDLL(str(ROOT/('build/batch_san.so' if san else 'build/batch.so')))
    qlib=ct.CDLL(str(ROOT/('build/quant_san.so' if san else 'build/quant.so')))
    check(qlib.init_book()==1,'dictionary')
    rng=np.random.default_rng(31361)
    outputs=0
    cases=0
    for l in range(30):
        for n,(m,k) in SHAPES.items():
            method='e15zero_d64G' if l%2 else 'e12zero_r128D'
            b=64 if l%2 else 128
            y,s,c=read(method,l,n)
            x=rng.standard_normal((8,k),dtype='f4')
            x[0]=0
            tick=np.empty(x.shape,'i1')
            bias=np.empty(8,'i4')
            step=np.empty(8,'f8')
            check(dll.activate(8,k,b,ptr(x),ptr(signs(l,n)),ptr(tick),ptr(bias),ptr(step))==1,'activate')
            a=change(x,signs(l,n),b).astype('f8')
            ref=abs(a).max(axis=1)/127
            ref[ref==0]=1
            check(step.tobytes()==ref.tobytes() and np.array_equal(tick,np.rint(a/ref[:,None])),'ticks')
            wt=np.ascontiguousarray((y+8).reshape(m//16,16,k//4,4).transpose(0,2,1,3))
            out=np.empty((8,m),'f4')
            dll.multiply(8,k,m,b if l%2 else 0,ptr(tick),ptr(bias),ptr(step),ptr(wt),
                         ptr(s),len(c),ptr(c),ptr(signs(l,n,True)),ptr(out),s.ndim)
            if s.ndim==2:
                w=y*np.repeat(s.astype('f8'),k//2,axis=1)/32
            else:
                w=y*(s[:,None].astype('f8')/32)
            expected=((tick.astype('f8')@w.T)*ref[:,None]).astype('f4')
            if l%2: expected=change(expected,signs(l,n,True),b,True)
            check(out.tobytes()==expected.tobytes(),('batch parity',l,n))
            outputs+=out.size
            # Exercise running feedback and the full-width boundary in instrumented C.
            w=original(l,n)[:16]
            f=np.zeros((k//8,k,8),'f4')
            f[:,k-8:]=np.eye(8)*.1
            scale=np.full(16,.1,'f4')
            ids=np.empty((16,k//8),'u2')
            dst=np.empty((16,k),'i1')
            modes=np.resize(np.array([1,2,3,12,15],'u1'),16)
            check(qlib.encode(16,k,ptr(w),ptr(scale),ptr(f),ptr(modes),ptr(dst),ptr(ids))==1,'encode')
            cases+=1
    return dict(projections=cases,outputs=outputs,mismatches=0,asan_ubsan=san,rss_kib=rss())

if __name__=='__main__':
    info=run('--san' in sys.argv)
    print(info)
    writejson(RESULTS/('batch_san.json' if info['asan_ubsan'] else 'batch_check.json'),info)
