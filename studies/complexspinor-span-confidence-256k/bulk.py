"""Independent PyTorch word logits and CPU feature construction and event gate."""
import numpy as np
import torch
from torch.nn import functional as F
from inference import layout,tensor
from router import detrend

def features(tags,starts,lengths,z,end,ch):
    x=[tags.count(k) for k in range(1,6)]+[int(ch==k) for k in b'.!?\n']
    u=[0.,0.,0.]
    lens=[0,0,0]
    margins=[]
    tagged=[]
    for tag,a,n,logits in zip(tags,starts,lengths,z):
        if not tag: continue
        best,runner=sorted(logits,reverse=True)[:2]
        v=float(np.float32(best-runner))
        r=min(tag-1,2)
        u[r]+=v
        n=min(int(n),8)
        lens[r]+=n
        margins.extend([v]*n)
        tagged.append((int(a),int(a)+n))
    nr=sum(x[2:5])
    u[2]/=nr
    mn=min(margins)
    avg=float(np.mean(margins))
    sd=float(np.std(margins))
    gaps=([b[0]-a[1] for a,b in zip(tagged,tagged[1:])]+[0,0])[:2]
    extent=end-int(starts[0])+1
    penalty=.5*(max(0,extent-48)+sum(max(0,g-24) for g in gaps))+3*sum(max(0,4-n) for n in lens)
    scores=[mn,avg,sum(u)/3,avg-sd,mn-penalty]
    x.extend([v/10 for v in u]+[n/8 for n in lens]+[mn/10,avg/10,sd/10,extent/96,1-len(margins)/extent,
        gaps[0]/32,gaps[1]/32,len(tags)/24,(tagged[0][0]-starts[0])/32,(end-tagged[-1][1])/32,
        sum(m<1 for m in margins)/len(margins)])
    return x,scores

def gate(inputs,delta):
    a,b,c,d=torch.tensor(delta['weights']).split([1664,64,192,3])
    h=F.silu(F.linear(torch.tensor(inputs,dtype=torch.float32),a.view(64,26),b))
    return F.linear(h,c.view(3,64),d)

@torch.no_grad()
def detect(head,ids,h,delta,limit=4):
    raw=ids.byte().cpu().numpy()
    rows,cols,starts,sizes=layout(raw)
    b,t=raw.shape
    out=[dict(native=[],gate=[]) for _ in range(b)]
    if not len(rows):return out
    with torch.autocast('cuda',enabled=False):
        idx=tensor(starts)
        size=tensor(sizes)
        offsets=torch.arange(7,device='cuda')
        loc=(idx[...,None]+offsets).clamp_max(ids.numel()-1)
        w=((offsets<size[...,None])*(1+2*(offsets==0))).unsqueeze(-1)
        pooled=(detrend(h).reshape(-1,256)[loc]*w).sum(-2)
        z=head.tag(head.norm(head.W_mem(pooled))*(size>0).unsqueeze(-1))
        tags,act=head.decide(z,size,tensor(raw[rows,cols]))
        tags=tags.cpu().numpy()
        act=act.tolist()
        logits=z.cpu().numpy()
    candidates=[]
    inputs=[]
    for k in np.flatnonzero((tags==1).sum(1)==1):
        n=int((sizes[k]>0).sum())
        ta=tags[k,:n].tolist()
        a,j=int(rows[k]),int(cols[k])
        ix=starts[k,:n]%t
        lengths=sizes[k,:n]
        if any(l>7 and g in (1,2) for l,g in zip(lengths,ta)):continue
        rel=[v-3 for v in ta if v>=3][::-1]
        wr=ta.count(2)==1 and len(rel)==1
        if not wr and not (2 not in ta and 1<=len(rel)<=limit):continue
        def word(tag):
            i=ta.index(tag)
            return raw[a,ix[i]:ix[i]+lengths[i]].tobytes().decode()
        x,s=features(ta,ix,lengths,logits[k,:n].tolist(),j,raw[a,j])
        event=[j,word(1),rel,word(2) if wr else '']
        inputs.append(x)
        candidates.append((a,event))
        if act[k]==(1 if wr else 2):
            out[a]['native'].append(event+[s[delta['mode']-1] if wr else 0])
    if inputs:
        for (i,e),v in zip(candidates,gate(inputs,delta).tolist()):
            score=v[1]-max(v[0],v[2])
            if (score>=delta['gate_tau'] if e[3] else v[2]>max(v[:2])):
                out[i]['gate'].append(e+[score if e[3] else 0])
    return out

def events(row,k,delta):
    if 'CONTGATE' in k:return row['gate']
    return [e for e in row['native'] if not k.startswith('TAU') or not e[3] or e[4]>=delta['tau']]
