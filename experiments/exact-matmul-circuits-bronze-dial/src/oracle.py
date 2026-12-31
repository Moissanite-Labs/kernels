"""Independent coefficient, residual and clock checks. Standard library only."""
from pathlib import Path
import csv
import gzip
import itertools as it
import math

import sys
from functools import reduce
from operator import xor

def check(condition, reason="mismatch"):
    if not condition:
        raise ValueError(reason)

def rows(path):
    return [list(map(int,s.split())) for s in path.read_text().splitlines()]

def factors(path):
    head,*data=rows(path)
    m,k,n,s,p,r,q,d=head
    check(len(data)==r and all(len(v)==(36 if s else 48) for v in data))
    a=10 if s else 16
    return [[v[i:j] for v in data] for i,j in [(0,a),(a,2*a),(2*a,None)]]

def circuit(path, noisy=True):
    head,*data=rows(path)
    m,k,n,s,p,r,q,d=head
    check(1<=m<=4 and 1<=k<=4 and 1<=n<=4 and p in (0,2) and s in (0,1))
    check(q in (1,2) and d in (1,4) and (not p or q==d==1) and 0<r<=64)
    a,b=(10,10) if s else (m*k,k*n)
    def stage(sz,num,scale):
        tab=[[scale*int(i==j) for j in range(sz)] for i in range(sz)]
        def get(j):
            check(0<abs(j)<=len(tab),"wire")
            return tab[j-1] if j>0 else [-x for x in tab[-j-1]]
        count,=data.pop(0)
        check(0<=count<=1024)
        for _ in range(count):
            u,v,z=data.pop(0)
            check(z==1 or (z==2 and q==2 and sz!=r and not p))
            w=[x+y for x,y in zip(get(u),get(v))]
            check(all(x%z==0 for x in w),"inexact half")
            tab.append([x%2 if p else x//z for x in w])
        picks=data.pop(0)
        check(len(picks)==num)
        return [[v%2 if p else v for v in get(x)] for x in picks],count
    u,la=stage(a,r,q)
    v,lb=stage(b,r,q)
    w,lc=stage(r,m*n,1)
    check(not data)
    tri=list(it.combinations_with_replacement(range(4),2))
    def pos(i,j,stride):
        return tri.index(tuple(sorted((i,j)))) if s else i*stride+j
    # Expand every ordered bilinear monomial, then compare whole slices.
    for z,row in enumerate(w):
        mat=[[0]*b for _ in range(a)]
        for t,f in enumerate(row):
            if f:
                for i,g in enumerate(u[t]):
                    if g:
                        for j,h in enumerate(v[t]):
                            mat[i][j]+=f*g*h
        for t in range(k):
            mat[pos(z//n,t,k)][pos(t,z%n,n)]-=d
        check(all((x%2==0 if p else x==0) for L in mat for x in L),str(path))
    if noisy:
        print(path.stem,"products",r,"sums",la,lb,lc,"total",la+lb+lc,"coefficients",a*b*m*n)
    return [u,v,list(map(list,zip(*w)))]

def fixed_lower(maps):
    def cost(mat):
        inputs={1<<i for i in range(len(mat[0]))}
        target={sum((x%2)<<i for i,x in enumerate(row)) for row in mat}
        check(0 not in target)
        def pairs(av):
            return {x^y for x,y in it.combinations(av,2)}
        def close(av):
            while (new:=(target-av)&pairs(av)):
                av=av|new
            return av
        got=close(inputs)
        mandatory=len(target-inputs)
        if target<=got:
            return mandatory
        for h in pairs(got)-got:
            if target<=close(got|{h}):
                return mandatory+1
        return mandatory+2
    return sum(map(cost,maps))+len(maps[2])-len(maps[2][0])

def obstruction(root):
    # Transpose the bit matrix. Bit j is the j-th separating functional.
    with gzip.open(root/'results/envelope.bits.gz','rt',encoding='ascii') as f:
        masks=f.read().splitlines()
    check(len(masks)>0 and all(len(t)==4096 and set(t)<={'0','1'} for t in masks))
    lone=['0']*4096
    ids=(root/'results/mod4.rows').read_text().splitlines()
    check(len(ids)==len(set(ids)) and all(0<=int(i)<4096 for i in ids))
    for i in ids:
        lone[4095-int(i)]='1'
    masks.append(''.join(lone))
    words=[int(''.join(t),2) for t in zip(*masks)][::-1]
    allbits=(1<<len(masks))-1
    u=factors(root/'seeds/at47.fac')
    residue=0
    for a,b,c in it.product(range(16),repeat=3):
        err=sum(x[a]*y[b]*z[c] for x,y,z in zip(*u))-int(a//4==c//4 and a%4==b//4 and b%4==c%4)
        check(err%2==0)
        if err%4:
            residue^=words[256*a+16*b+c]
    check(residue==allbits,"even certificate")
    supp=[[[i for i,v in enumerate(t) if v] for t in side]+[[i] for i in range(16)] for side in u]
    strides=[256,16,1]
    # Pair (x,y) fixes two axes and leaves the other completely free.
    def bits(d,x,y):
        i,j=(d+1)%3,(d+2)%3
        starts=[a*strides[i]+b*strides[j] for a in supp[i][x] for b in supp[j][y]]
        bad=0
        for off in range(0,16*strides[d],strides[d]):
            bad|=reduce(xor,(words[off+q] for q in starts))
        return allbits^bad
    pairs={}
    for i in range(47):
        check(all(bits(d,i,i)==allbits for d in range(3)),"Jacobian")
        for j in range(i):
            pairs[j,i]=reduce(int.__and__,(bits(d,x,y) for d in range(3) for x,y in ((i,j),(j,i))))
    for a,b,c in it.combinations(range(47),3):
        check(pairs[a,b]&pairs[b,c]&pairs[a,c]&~1,"uncovered triple")
    for i,d in it.product(range(47),range(3)):
        choices=allbits&~1
        for e in range(47,63):
            choices&=bits((d+1)%3,i,e)&bits((d+2)%3,e,i)
        check(choices,"uncovered split")
    print("mod4 rows",len(ids),"witnesses",len(masks)-1,"triples",math.comb(47,3),"split_families",141)

def clock(rows,cols,pack,layout,latency,shared,tiles=8,lut=2,mma=4,write=1,
          stride=13,metallic=1,age=14):
    a,b=0,1
    for _ in range(age-1):
        a,b=b,metallic*b+a
    g=math.gcd(b,a-1)
    w=cols//pack
    costs=[]
    for r in range(0,rows,32):
        for j in range(w):
            banks=[0]*32
            for i in range(r,min(r+32,rows)):
                address=i*w+j
                tag=address//max(32,w)
                if layout=="xor":
                    bank=(address^tag)%32
                else:
                    angle=48*tag-math.isqrt(1280*tag*tag)-int(tag>0)
                    off={"raw":angle,"coprime":stride*tag,"even":12*tag,"linear":0}[layout]
                    bank=(address+off)%32  # Common phase does not change occupancy.
                banks[bank]+=1
            costs.append(max(banks))
    # Independent tick simulation. True means this cycle uses the read port.
    busy=[v for cost in costs for v in ([True]*cost+[False]*(lut+mma))]
    trace=[]
    blocked=bubbles=issue=end=0
    for t in range(tiles):
        debt=write*(rows*w//32)
        ready=issue+latency
        lost=0
        while debt:
            if shared and t and ready<end and busy[ready-issue]:
                lost+=1
            else:
                debt-=1
            ready+=1
        start=max(ready,end)
        gap=(start-end) if t else 0
        blocked+=lost
        bubbles+=gap
        end=start+len(busy)
        trace.append([t,t%2,(t%g)*32//g,issue,ready,start,end,lost,gap,sum(costs)-len(costs)])
        if t>=2:
            check(trace[-3][6]<=issue)
        issue=start
    return [tiles,g,len(costs),max(costs),tiles*(sum(costs)-len(costs)),0,blocked,bubbles,end,8*rows*w],trace

def schedules(root):
    with (root/'results/banks.csv').open() as f:
        data=list(csv.reader(f))[1:]
    seen=set()
    for target,r,n,p,l,prof,*metrics in data:
        r,n,p=int(r),int(n),int(p)
        expected,_=clock(r,n,p,l,2048 if prof=="slow" else 6,prof=="shared")
        check(list(map(int,metrics))==expected)
        seen.add((target,r,n,p,l,prof))
    check(len(seen)==len(data)==450)
    for name,args in [('sonogram',(16,16,8,'coprime',3,False,4,0,1)),('tight',(32,32,8,'coprime',24,True))]:
        with (root/f'results/{name}.csv').open() as f:
            records=[list(map(int,row)) for row in list(csv.reader(f))[1:]]
        check(records==clock(*args)[1])
    print("cycle traces",len(seen),"sonogram and tight matched")

def lookup():
    for x in range(-128,128):
        b=x+x
        c=x+b
        d=b+b
        tab=[0,x,b,c,d,d+x,c+c,d+c,d+d]
        for q in range(16):
            check((tab[q-8] if q>=8 else -tab[8-q])==x*(q-8))
    print("LUT entries",256*16)

if __name__=='__main__':
    root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
    results={f.stem:circuit(f) for f in sorted((root/'circuits').glob('*.slp'))}
    check(results['f444']==factors(root/'seeds/at47.fac'))
    check([M[3][i] for M,i in zip(results["q444"],[9,0,1])]==[-1,1,1],"denominator")
    for tag in ["333","244","344"]:
        check(results["f"+tag]==[[[x%2 for x in row] for row in mat] for mat in results["m"+tag]])
    for key in ['sym30','sym32']:
        check(results[key]==factors(root/f'seeds/{key}.fac'))
    for name,floor in [('m333',55),('m244',77),('m344',116),('m444',155)]:
        check(fixed_lower(results[name])==floor,name)
        print('fixed lower',name,floor)
    lookup()
    obstruction(root)
    schedules(root)
