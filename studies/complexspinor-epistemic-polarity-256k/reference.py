"""Stdlib CPU implementation of the event transition from six-way pointer logits."""
import re,math
from design import SEEDS,LONG,TASKS,sha,generate,split
from storage import check,read
from lock import f32
import prose
from margin import weights

def mlp(features,a,b,c,d):
    h=[]
    for i,y in enumerate(b):
        for j,v in enumerate(features):y=f32(v*a[len(features)*i+j]+y)
        h.append(f32(y/f32(1+f32(math.exp(-y)))))
    z=[]
    for j in range(3):
        lanes=[0.]*32
        for i,v in enumerate(h):lanes[i%32]=f32(v*c[len(h)*j+i]+lanes[i%32])
        for step in (16,8,4,2,1):lanes=[f32(x+y) for x,y in zip(lanes[:step],lanes[step:])]
        z.append(f32(lanes[0]+d[j]))
    return z

def features(text,t,vector):
    start=max(0,t-95)
    segment=text[max(0,start-1):t]
    clause=re.split(rb'[.!?\n]',segment)[-1]
    words=[(t-len(clause)+m.start(),m[0]) for m in re.finditer(rb'[A-Za-z]+',clause) if t-len(clause)+m.start()>=start][-24:]
    check(len(words)*6==len(vector) and words,'tokenization')
    z=[vector[i:i+6] for i in range(0,len(vector),6)]
    tags=[row.index(max(row)) for row in z]
    pair=[i for i,g in enumerate(tags) if g in (1,2)]
    if len(pair)==2:
        i,j=pair
        a,b=[f32(z[k][1]-z[k][2]) for k in pair]
        check(a!=b,'entity tie')
        tags[i],tags[j]=(1,2) if a>b else (2,1)
    x=[tags.count(i) for i in range(1,6)]+[int(text[t]==c) for c in b'.!?\n']
    src=words[tags.index(1)][1].decode()
    dst=words[tags.index(2)][1].decode() if 2 in tags else ''
    chain=[v-3 for v in reversed(tags) if v>=3]
    u=[0.,0.,0.];lens=[0,0,0];spans=[]
    total=square=0.;lo=math.inf;amb=0
    for (p,word),r,row in zip(words,tags,z):
        if not r:continue
        winner,second=sorted(row,reverse=True)[:2]
        v=f32(winner-second)
        m=min(len(word),8)
        spans.append((p,p+m))
        i=min(r-1,2)
        u[i]=f32(u[i]+v);lens[i]+=m
        amb+=m*int(v<1)
        total=f32(total+f32(m*v))
        square=f32(square+f32(m*f32(v*v)))
        lo=min(lo,v)
    count=sum(lens)
    avg=f32(total/count)
    sd=f32(math.sqrt(max(0,f32(f32(square/count)-f32(avg*avg)))))
    extent=t-words[0][0]+1
    gaps=([b[0]-a[1] for a,b in zip(spans,spans[1:])]+[0,0])[:2]
    penalty=.5*(max(0,extent-48)+sum(max(0,g-24) for g in gaps))+3*sum(max(0,4-n) for n in lens)
    scores=[lo,avg,f32(f32(f32(u[0]+u[1])+u[2])/3),f32(avg-sd),f32(lo-penalty)]
    x+=[u[0]/10,u[1]/10,u[2]/(10*len(chain))]+[n/8 for n in lens]
    x+=[lo/10,avg/10,sd/10,extent/96,(extent-count)/extent,gaps[0]/32,gaps[1]/32,len(words)/24,
        (spans[0][0]-words[0][0])/32,(t-spans[-1][1])/32,amb/count]
    return [src,chain,dst],list(map(f32,x)),scores

import struct,zipfile
from functools import lru_cache
from design import REF
def silu(x):
    return x/(1+math.exp(-x))
def score(x,w):
    if len(w)==641:return math.sumprod(x,w[:-1])+w[-1]
    h=[silu(math.sumprod(x,w[640*j:640*(j+1)])+w[15360+j]) for j in range(24)]
    return math.sumprod(h,w[15384:-1])+w[-1]

@lru_cache(None)
def arrays(seed):
    def parse(s):
        raw=z.read('nl5/'+s+'.npy')
        offset=10+int.from_bytes(raw[8:10],'little')
        return struct.unpack_from('<%df'%((len(raw)-offset)//4),raw,offset)
    with zipfile.ZipFile(REF/f'router{seed}.npz') as z:
        return {k:(parse(k+'.weight'),parse(k+'.bias') if k!='W_mem' else [0.]*24)
                for k in ('W_mem','local','refine','pointer')}

def from_hidden(seed,text,sample,delta):
    """Reimplement the entire clause reader from seven prior and all current h vectors."""
    t=len(text)-1
    start=max(text.rfind(bytes([c]),0,t) for c in b'.?!\n')+1
    h=list(struct.iter_unpack('<256f',bytes.fromhex(sample['states'])))
    check(start==sample['begin'] and len(h)==len(text)-start+7,'state context')
    v=[[col[-1]-sum(col)/8 for col in zip(*h[i:i+8])] for i in range(len(h)-7)]
    layers=arrays(seed)
    def affine(name,row):
        w,b=layers[name];n=len(row)
        check(len(w)==len(b)*n,'shape')
        return [math.sumprod(row,w[i*n:i*n+n])+u for i,u in enumerate(b)]
    z=[]
    for m in re.finditer(rb'[a-zA-Z]+',text[start:t]):
        a=m.start()
        word=[sum(col)+2*col[0] for col in zip(*v[a:min(a+7,m.end())])]
        projected=affine('W_mem',word)
        den=max(1.e-12,math.hypot(*projected))
        z.append([u/den for u in projected])
    def context(x,i):
        return [x[j] if 0<=j<len(x) else [0.]*len(x[0]) for j in range(i-2,i+3)]
    local=[[silu(u) for u in affine('local',sum(context(z,i),[]))] for i in range(len(z))]
    ref=[]
    for i,row in enumerate(local):
        y=[a-b for xs in context(local,i) for a,b in zip(xs,row)]
        ref.append([a+silu(b) for a,b in zip(row,affine('refine',y))])
    logits=sum([affine('pointer',u) for u in ref],[])
    args,inputs,s5=features(text,t,logits)
    action=mlp(inputs[:9],*weights(seed))
    pooled=[]
    for a in (v,z,ref):
        pooled.extend(sum(col)/len(a) for col in zip(*a))
        pooled.extend(max(col) for col in zip(*a))
    logit=score(pooled,delta['weights'])
    op=int(action.index(max(action))==1 and logit>=delta['threshold'])
    return args,logit,op,s5[4]
