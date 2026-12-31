"""Full undamped error on unseen FP32 teacher states. Fitting is separate."""
import csv, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (np, SHAPES, CACHE, RESULTS, original, rss, check, sha, writejson, path)
from model import unpack
from rht import GROUPS, METHODS
from rotation import basis, SOURCES
from codec import settings

def measure(method):
    _,side,b,_=settings(method)
    for l in range(30):
        last=None
        for n,(m,k) in SHAPES.items():
            if last!=SOURCES[n]:
                last=SOURCES[n]
                h=np.load(CACHE/'grams'/f'eval.{l}.{last}.npy')[:-1]
            # Map the quantized projection back before contracting the full test Gram.
            decoded=unpack(method,l,n)
            w=basis(decoded,l,n,side,b,True)
            e=original(l,n)-w
            f=float(np.sum(e*e,dtype='f8'))
            ood=float(np.sum((e@h)*e,dtype='f8'))
            check(np.isfinite([f,ood]).all() and min(f,ood)>=0,method)
            yield dict(method=method,layer=l,proj=n,m=m,k=k,f=f,ood=ood)

def aggregate(rows):
    sums={method:dict(f_mse=0.,ood_mse=0.) for method in METHODS}
    wanted={(method,l,n) for method in METHODS for l in range(30) for n in SHAPES}
    for r in rows:
        key=r['method']
        n=r['proj']
        wanted.remove((key,int(r['layer']),n))
        check((int(r['m']),int(r['k']))==SHAPES[n],'shape')
        sums[key]['f_mse']+=float(r['f'])/106168320
        sums[key]['ood_mse']+=float(r['ood'])/155520
    check(not wanted,'missing OOD observation')
    return sums

def run(wait):
    allrows=[]
    start=time.monotonic()
    for method in METHODS:
        if wait:
            while not path(method).exists(): time.sleep(2)
        rows=list(measure(method))
        allrows.extend(rows)
        print(method,sum(r['ood'] for r in rows)/155520,round(time.monotonic()-start,2),rss(),flush=True)
    file=RESULTS/'ood.csv'
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(allrows)
    writejson(RESULTS/'ood.json',dict(metrics=aggregate(allrows),sha256=sha(file),rss_kib=rss()))

if __name__=='__main__':
    run('--wait' in sys.argv)
