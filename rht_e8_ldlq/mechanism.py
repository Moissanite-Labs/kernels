"""On the two the unrotated baseline down projections, separate changed scale from changed codes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import np, CACHE, RESULTS, check, original, projection, rss, writejson
from model import unpack
from rotation import basis

def evaluate():
    allrows=[]
    for l,j in [(11,1229),(28,678)]:
        w=original(l,'down').astype('f8')
        h=np.load(CACHE/'grams'/f'eval.{l}.down.npy')[:-1].astype('f8')
        check(int(np.diag(h).argmax())==j,'unexpected channel')
        for side in 'rd':
            base='e15zero_'+side+'64'
            data=projection(base+'D',l,'down')[0]
            prev=None
            for mode in 'DLG':
                method=base+mode
                check(np.array_equal(data,projection(method,l,'down')[0]),'code change')
                e=w-basis(unpack(method,l,'down').astype('f8'),l,'down',side,64,True)
                main=e[:,j]@e[:,j]*h[j,j]
                total=float(np.sum((e@h)*e))
                row=dict(method=method,layer=l,channel=j,trace_fraction=h[j,j]/np.trace(h),
                         channel_weight_sse=float(e[:,j]@e[:,j]),total_weight_sse=float(np.sum(e*e)),
                         diagonal_contribution=main,sse=total)
                if prev is None:
                    prev=e
                else:
                    shift=e-prev
                    z=shift@h
                    row.update(delta_cross=2*np.sum(z*prev),delta_quadratic=np.sum(z*shift))
                    check(abs(total-(initial+row['delta_cross']+row['delta_quadratic']))<
                          1.e-8*max(1.,total),'scale decomposition')
                if mode=='D':
                    initial=total
                allrows.append(row)
    return allrows

if __name__=='__main__':
    rows=evaluate()
    writejson(RESULTS/'mechanism.json',dict(observations=rows,rss_kib=rss()))
