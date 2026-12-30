"""One fixed last-iterate fine tune. Only train split bytes enter this worker."""
import json
import math
from pathlib import Path
import random
import re
import numpy as np
import torch
from torch.nn import functional as F
from inference import layout,load,release,tensor
from design import SEEDS,sha,split
from models import require,digest
from router import detrend
import prose
from fitdata import examples,prose_examples

def annotations(batch,natural=False):
    raw=np.stack([np.frombuffer(x,'u1') for x,_ in batch])
    rows,cols,starts,lens=layout(raw)
    keep=[]
    roles=[]
    actions=[]
    for k,(i,j) in enumerate(zip(rows,cols)):
        label=batch[i][1].get(j)
        if not lens[k,0]:
            continue
        if label:
            x,y,act=label
            words=[batch[i][0][int(p%1024):int(p%1024)+int(n)].decode() for p,n in zip(starts[k],lens[k]) if n]
            tags=[1 if w==x else 2 if w==y else 3+prose.REL.index(w) if w in prose.REL else 0 for w in words]
        else:
            # Skip the injected separator and the first fragment of each 192-byte slice.
            if not natural and (not k or rows[k-1]!=i or cols[k-1] in batch[i][1]):
                continue
            if not natural and k+1<len(rows) and rows[k+1]==i and cols[k+1] in batch[i][1]:
                continue
            act=0
            tags=[0]*int(np.count_nonzero(lens[k]))
        roles.append(tags+[-100]*(24-len(tags)))
        actions.append([tags.count(a) for a in range(1,6)]+[int(raw[i,j]==c) for c in b'.!?\n']+[act])
        keep.append(k)
    return raw,starts[keep],lens[keep],np.array(roles),np.array(actions)

@torch.no_grad()
def features(seed,train,net,natural):
    rows=list((prose_examples if natural else examples)(seed,train))
    items=[]
    off=torch.arange(7,device='cuda')
    for i in range(0,len(rows),32):
        raw,loc,length,tags,ev=annotations(rows[i:i+32],natural)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=net(tensor(raw))
        v=detrend(h).reshape(-1,256)
        idx=(tensor(loc)[...,None]+off).clamp_max(len(v)-1)
        weights=(off<tensor(length)[...,None])*(1+2*(off==0))
        items.append(((v[idx]*weights[...,None]).sum(-2),tensor(tags),tensor(ev)))
    return [torch.cat(a) for a in zip(*items)],sha(b''.join(x for x,_ in rows))

def fit(seed,train,plan,natural):
    net,heads,src=load(seed,'C',plan,['nl5'])
    r=heads['nl5'].train()
    n=sum(p.numel() for p in r.parameters())
    require(n==19689 and all(p.dtype==torch.float32 for p in r.parameters()),'head')
    (v,tags,events),pin=features(seed,train,net,natural)
    pos=torch.where(events[:,-1]>0)[0]
    neg=torch.where(events[:,-1]==0)[0]
    require(len(pos)==12288 and len(neg)>4096,'supervision')
    print(seed,'positive and negative clauses',len(pos),len(neg))
    torch.manual_seed(seed+36500)
    draws=torch.cat([a[torch.randint(len(a),(1024,b),device='cuda')] for a,b in ((pos,96),(neg,32))],1)
    opt=torch.optim.AdamW(r.parameters(),lr=.0008,weight_decay=.01,fused=True)
    losses=[]
    for j,ix in enumerate(draws):
        opt.param_groups[0]['lr']=.00004+.00038*(1+math.cos(math.pi*j/1023))
        opt.zero_grad(set_to_none=True)
        labels=tags[ix]
        e=events[ix]
        z=r.norm(r.W_mem(v[ix]))*(labels!=-100).unsqueeze(-1)
        logits=r.tag(z)
        margin=logits[...,1]-logits[...,2]
        gap=(margin*((labels==1).float()-(labels==2).float())).sum(1)
        rank=(F.softplus(-gap)*(e[:,-1]==1)).mean()
        loss=(F.cross_entropy(logits.flatten(0,1),labels.flatten())+
              F.cross_entropy(r.event(e[:,:-1].float()),e[:,-1])+.25*rank)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    require(digest(net)==src['core'] and all(p.grad is None and not p.requires_grad for p in net.parameters()),'core changed')
    prefix='prose' if natural else 'cal'
    dest=Path(f'weights/{prefix}{seed}.npz')
    np.savez(dest,**{k:p.detach().cpu().numpy() for k,p in r.named_parameters()})
    info=dict(seed=seed,params=n,initial=src['heads']['nl5'],core=src['core'],core_after=digest(net),gradients=0,
              final=digest(r),file=sha(dest.read_bytes()),train=sha(train),episodes=pin,pos=len(pos),neg=len(neg),
              draws=sha(draws.cpu().numpy().tobytes()),losses=torch.stack(losses).tolist())
    Path(f'raw/{prefix}fit{seed}.json' if natural else f'raw/fit{seed}.json').write_text(json.dumps(info,allow_nan=False)+'\n')
    print(seed,'final',info['final'],info['losses'][-1])

def run(stage,plan,board):
    train=split(plan,'train')
    for seed in SEEDS:
        fit(seed,train,plan,stage=='prose')
        release()
