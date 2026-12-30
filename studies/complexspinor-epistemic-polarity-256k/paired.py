"""Supplementary diagnostic only. Freeze a name pair and filler while varying existing frames."""
from clauses import forms,vocabulary
from design import SEEDS,sha
import prose,random

def cases(seed):
    rng=random.Random(seed+445000)
    for i in range(96):
        x,y=rng.sample(vocabulary('ood'),2)
        r=i%3
        for j in (1,19,27,2,23,17,8):
            kind,cue,s=forms('ood')[j]
            clause=s.format(x=x,y=y,r=prose.REL[r])
            text=(' '*128+'. '+clause).ljust(224).encode()
            yield text,[i,j,kind,cue,clause,x,r,y,129+len(clause)]
def run(stage,plan,board):
    import torch,numpy as np,struct
    from inference import load,release,tensor
    from precast import install
    from fused import Reader,unpack
    from lock import verify_lock
    from models import require,digest
    from policies import EPI
    from storage import save
    for seed in SEEDS:
        delta=verify_lock(seed)
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        items=list(cases(seed));records=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for k in range(0,len(items),112):
                group=items[k:k+112]
                ids=tensor(np.stack([np.frombuffer(x,'u1') for x,m in group]))
                g=Reader(heads['nl5'],len(group),EPI,delta)
                tape,ops=g.scan(ids,net(ids).contiguous(),True)
                ix=tensor([m[-1] for x,m in group])
                i=torch.arange(len(group),device='cuda')
                for (x,m),v,w in zip(group,tape[i,ix].tolist(),ops[i,ix].tolist()):
                    native=v[2]//2==1
                    records.append([sha(x),unpack(w[:5])[:3] if native else None,v[1],struct.unpack('f',struct.pack('i',w[5]))[0] if native else None])
        require(digest(net)==src['core'] and digest(heads['nl5'])==src['heads']['nl5'],'freeze')
        save('P'+str(seed),dict(rows=records,src=src,extra=extra))
        print(seed,len(records))
        del net,heads,g,ids,tape,ops,i,ix
        release()

def audit(ctx,tables):
    from storage import read,check
    from policies import EPI
    for seed in SEEDS:
        d=read('P'+str(seed))
        ctx.model(d,seed,EPI)
        aligned={}
        for (x,m),(pin,ev,op,s) in zip(cases(seed),d['rows'],strict=True):
            i,j,kind,cue,sentence,a,r,b,end=m
            check(x[end]==46 and sha(x)==pin and (s is None)==(ev is None),'pair input')
            check((s!=None and s>=ctx.delta[seed]['threshold'])==(op==1),'pair veto')
            aligned[i,j]=(ev==[a,[r],b],op==1,s,sentence)
        for ref,other in [(1,19),(1,27),(2,23),(2,17),(2,8)]:
            pairs=[(aligned[i,ref],aligned[i,other]) for i in range(96)]
            both=[(a,b) for a,b in pairs if a[0] and b[0]]
            failed=[(a,b) for a,b in both if a[1] and b[1]]
            u,v=min(failed,key=lambda p:len(p[1][3]),default=(['','','',''],['','','','']))
            tables['PAIRS'].append(dict(seed=seed,plain=ref,variant=other,cue=forms('ood')[other][1],n=len(pairs),
                parsed_both=len(both),written_both=len(failed),plain_only=sum(a[1] and not b[1] for a,b in both),
                higher_plain=sum(a[2]>b[2] for a,b in both),sentence=u[3],other=v[3],logit=u[2],variant_logit=v[2]))
