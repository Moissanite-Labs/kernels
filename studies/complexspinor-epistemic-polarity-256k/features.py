"""Vectorized PyTorch path. Compute continuous features before any candidate filter."""
import numpy as np
import torch
from torch.nn import functional as F
from router import detrend
from inference import layout,tensor
from models import require

def vectors(head,v,starts,size):
    offsets=torch.arange(7,device='cuda')
    loc=(starts[...,None]+offsets).clamp_max(v.numel()//256-1)
    w=((offsets<size[...,None])*(1+2*(offsets==0))).unsqueeze(-1)
    pooled=(v.reshape(-1,256)[loc]*w).sum(-2)
    z=head.norm(head.W_mem(pooled))*(size>0).unsqueeze(-1)
    mid=F.silu(head.local(head.context(z)))*(z!=0).any(-1,keepdim=True)
    ref=mid+F.silu(head.refine((head.context(mid,True).unflatten(-1,(5,40))-mid.unsqueeze(-2)).flatten(-2)))
    return z,ref,head.pointer(ref)

def aggregate(v,z,ref,size,ends,lo):
    n=ends-lo+1
    j=torch.arange(int(n.max()),device='cuda')
    loc=(lo[:,None]+j).clamp_max(v.numel()//256-1)
    live=(j<n[:,None]).unsqueeze(-1)
    def pool(x,mask):
        return [(x*mask).sum(1)/mask.sum(1).clamp_min(1),x.masked_fill(~mask,-torch.inf).amax(1).nan_to_num(neginf=0.)]
    ok=(size>0).unsqueeze(-1)
    return torch.cat(pool(v.reshape(-1,256)[loc],live)+pool(z,ok)+pool(ref,ok),1)

def last(head,raw,h,detail=False):
    rows,cols,ix,sz=layout(raw)
    k=np.where(cols==raw.shape[1]-1)[0]
    require(len(k)==len(raw),'terminal count')
    lo=np.where((k>0)&(rows[k-1]==rows[k]),cols[k-1]+1,0)
    with torch.autocast('cuda',enabled=False):
        v=detrend(h)
        size=tensor(sz[k])
        z,ref,logits=vectors(head,v,tensor(ix[k]),size)
        x=aggregate(v,z,ref,size,tensor(rows[k]*raw.shape[1]+cols[k]),tensor(rows[k]*raw.shape[1]+lo))
    if detail:return x,logits,size,v,z,ref,lo
    return x

def eval_weights(x,w):
    if len(w)==641:return x@w[:640]+w[-1]
    return F.silu(F.linear(x,w[:15360].reshape(24,640),w[15360:15384]))@w[15384:-1]+w[-1]
