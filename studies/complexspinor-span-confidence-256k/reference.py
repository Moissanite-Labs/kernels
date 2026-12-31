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

def audit(ctx,tables,seeds=SEEDS):
    pool=prose.pool(split(ctx.plan,'test'))
    for seed in seeds:
        data=read('X'+str(seed))
        ctx.model(data,seed,ctx.readers[0])
        delta=ctx.delta[seed]
        p=delta['weights']
        gate=p[:1664],p[1664:1728],p[1728:1920],p[1920:]
        check(data['seed']==seed and [c['t'] for c in data['cells']]==list(LONG),'trace grid')
        for cell in data['cells']:
            t=cell['t']
            check(len(cell['rows'])==len(TASKS)==len(cell['pins']),'probe size')
            n=wr=fd=sd=od=ad=gd=0
            gap=0.
            for task,pin,events in zip(TASKS,cell['pins'],cell['rows']):
                text=next(generate(seed+580000,t,task,pool,ctx.test_names))[0]
                check(pin==sha(text) and len(events)>0,'probe binding')
                for row in events:
                    j,a,r,b,s,act,op,trace,logits=row
                    args,f,scores=features(text,j,logits)
                    n+=1;wr+=int(bool(b))
                    od+=int(args!=[a,r,b]);fd+=int(f!=trace[:26])
                    if b:sd+=int(scores!=trace[26:])
                    base=mlp(f[:9],*weights(seed))
                    mode=1 if b else 2
                    ad+=int(act!=(mode if base.index(max(base))==mode else 0))
                    v=mlp(f,*gate)
                    score=f32(v[1]-max(v[0],v[2]))
                    if b:gap=max(gap,abs(score-s))
                    keep=score>=delta['gate_tau'] if b else v.index(max(v))==2
                    gd+=int(op!=(mode if keep else 0))
            tables['CPU_REFERENCE'].append(dict(seed=seed,T=t,candidates=n,writes=wr,operand_diffs=od,feature_diffs=fd,
                score_vector_diffs=sd,native_diffs=ad,gate_diffs=gd,max_gate_abs=gap))

def verify_gate(rows,margins,delta):
    """Verify held-out logits from checkpoint bytes, independently of PyTorch."""
    w=delta['weights']
    gate=w[:1664],w[1664:1728],w[1728:1920],w[1920:]
    max_abs=0.
    diffs=0
    for row,score in zip(rows,margins,strict=True):
        a,b,c=mlp(row[6:32],*gate)
        gap=b-max(a,c)
        max_abs=max(max_abs,abs(score-gap))
        diffs+=int(row[5] and (score>=delta['gate_tau'])!=(gap>=delta['gate_tau']))
    check(max_abs<.0001 and diffs==0,'validation MLP decision')
    return dict(rows=len(rows),max_abs=max_abs,decision_diffs=diffs)
