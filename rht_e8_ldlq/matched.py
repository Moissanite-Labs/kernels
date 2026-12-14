"""Match the right-side two-scale experiments at exactly the same bytes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, SHAPES, check, original, path, np, rss, sha, writejson
from groups import solve
from grouped_metrics import table
from codec import formats, read, pack, MIX
from rotation import basis, gram, SOURCES

MATCH=[f'mix{bits}_r{b}G' for b in (128,64) for bits in (15,12)]

def fit():
    for b in (128,64):
        files={m:path(m).with_suffix('.partial').open('wb') for m in MATCH if f'r{b}' in m}
        for l in range(30):
            last=None
            for n,(m,k) in SHAPES.items():
                w=basis(original(l,n),l,n,'r',b)
                if SOURCES[n]!=last:
                    last=SOURCES[n]
                    h=gram(np.load(CACHE/'grams'/f'cal.{l}.{last}.npy')[:-1].astype('f8'),l,n,'r',b)
                    h=(h+h.T)/2
                    h.flat[::k+1]+=1e-4
                for method,out in files.items():
                    y,_,_=read(method[:-1]+'D',l,n)
                    scales=solve(w,y,h)
                    fmt=method.split('_')[0]
                    for bits in (3,MIX[fmt][0]):
                        sel=formats(fmt,n)==bits
                        pack(bits,y[sel],None).tofile(out)
                        scales[sel].tofile(out)
            print(b,l,rss(),flush=True)
        for method,out in files.items():
            out.close()
            Path(out.name).replace(path(method))
            for l in range(30):
                for n in SHAPES:
                    check(np.array_equal(read(method,l,n)[0],read(method[:-1]+'D',l,n)[0]),'scalar codes')
    fits={m:dict(sha256=sha(path(m)),size=path(m).stat().st_size) for m in MATCH}
    writejson(RESULTS/'fit-matched.json',dict(fits=fits,ridge=1e-4,rss_kib=rss()))
if __name__=='__main__':
    if sys.argv[1]=='fit': fit()
    elif sys.argv[1]=='measure': table('matched',MATCH)
    else: raise ValueError('fit or measure')
