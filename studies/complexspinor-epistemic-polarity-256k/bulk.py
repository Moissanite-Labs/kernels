"""Independent PyTorch implementation of terminal detection and filtering."""
import numpy as np,torch
from inference import layout,tensor
from router import detrend
from features import aggregate,vectors,eval_weights

def s5(tags,starts,sizes,logits,j):
    active=[i for i,q in enumerate(tags) if q]
    v=[]
    spans=[]
    for i in active:
        a,b=sorted(logits[i],reverse=True)[:2]
        v.append(float(np.float32(a-b)))
        spans.append((int(starts[i]),min(int(sizes[i]),8)))
    gaps=sum(max(0,z-x-n-24) for (x,n),(z,_) in zip(spans,spans[1:]))
    return min(v)-.5*(max(0,j-int(starts[0])+1-48)+gaps)-3*sum(max(0,4-n) for _,n in spans)

@torch.no_grad()
def detect(head,ids,h,delta,limit=4):
    raw=ids.byte().cpu().numpy()
    rows,cols,starts,sizes=layout(raw)
    b,t=raw.shape
    out=[dict(native=[],epi=[],scores=[]) for _ in range(b)]
    if not len(rows):return out
    with torch.autocast('cuda',enabled=False):
        v=detrend(h)
        size=tensor(sizes)
        z,ref,logits=vectors(head,v,tensor(starts),size)
        tags,actions=head.decide(logits,size,tensor(raw[rows,cols]))
        tags=tags.cpu().numpy();actions=actions.tolist()
        observed=logits.cpu().numpy()
        found=[]
        for k in np.flatnonzero((tags==1).sum(1)==1):
            n=int((sizes[k]>0).sum())
            ta=tags[k,:n].tolist()
            a,j=int(rows[k]),int(cols[k])
            ix=starts[k,:n]%t
            lengths=sizes[k,:n]
            if any(l>7 and g in (1,2) for l,g in zip(lengths,ta)):continue
            rel=[q-3 for q in ta if q>=3][::-1]
            wr=ta.count(2)==1 and len(rel)==1 and actions[k]==1
            if not wr and not (2 not in ta and 1<=len(rel)<=limit and actions[k]==2):continue
            def word(tag):
                i=ta.index(tag)
                return raw[a,ix[i]:ix[i]+lengths[i]].tobytes().decode()
            score=s5(ta,ix,lengths,observed[k,:n].tolist(),j) if wr else 0
            event=[j,word(1),rel,word(2) if wr else '',score]
            out[a]['native'].append(event)
            found.append((int(k),a,event))
        if found:
            weights=torch.tensor(delta['weights'],device='cuda')
            for off in range(0,len(found),128):
                sub=found[off:off+128]
                ks=np.array([k for k,a,e in sub])
                lo=rows[ks]*t+np.where((ks>0)&(rows[ks-1]==rows[ks]),cols[ks-1]+1,0)
                ix=tensor(ks)
                inputs=aggregate(v,z[ix],ref[ix],size[ix],tensor(rows[ks]*t+cols[ks]),tensor(lo))
                for (k,a,e),score in zip(sub,eval_weights(inputs,weights).tolist()):
                    out[a]['scores'].append(score if e[3] else 0.)
                    if not e[3] or score>=delta['threshold']:out[a]['epi'].append(e)
    return out

def events(row,k,delta):
    if k.startswith('EPI'):return row['epi']
    return [e for e in row['native'] if not k.startswith('TAU') or not e[3] or e[4]>=delta['tau']]
