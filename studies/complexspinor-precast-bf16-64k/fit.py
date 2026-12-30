"""Controlled sweep with common random numbers and an independent negative pool."""
import json,math
from pathlib import Path
from copy import deepcopy
import torch
import numpy as np
from torch.nn import functional as F
import prose,samples
from design import sha,split,SEEDS
from inference import layout,load,tensor,release
from models import digest,require
from router import detrend

@torch.no_grad()
def features(net,examples,natural=False):
    rows=list(examples)
    parts=[]
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        raw=np.stack([np.frombuffer(x,'u1') for x,_ in batch])
        rb,rc,loc,lens=layout(raw)
        keep=[]; tags=[]; actions=[]; groups=[]
        for k,(u,v) in enumerate(zip(rb,rc)):
            label=batch[u][1].get(v)
            if not lens[k,0] or (not natural and label is None):
                continue
            x,y,act,reverse=label or ('','',0,False)
            words=[batch[u][0][int(p%1024):int(p%1024+n)] for p,n in zip(loc[k],lens[k]) if n]
            a=[1 if w==x.encode() else 2 if w==y.encode() else 3+prose.REL.index(w.decode()) if w.decode() in prose.REL else 0 for w in words] if act else [0]*len(words)
            keep.append(k)
            tags.append(a+[-100]*(24-len(a)))
            actions.append([a.count(q) for q in range(1,6)]+[int(raw[u,v]==c) for c in b'.!?\n']+[act])
            groups.append(3 if reverse else act)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=net(tensor(raw))
        z=detrend(h).reshape(-1,256)
        off=torch.arange(7,device='cuda')
        idx=(tensor(loc[keep])[...,None]+off).clamp_max(len(z)-1)
        weights=(off<tensor(lens[keep])[...,None])*(1+2*(off==0))
        parts.append(((z[idx]*weights[...,None]).sum(-2),tensor(tags),tensor(actions),tensor(groups)))
    return [torch.cat(a) for a in zip(*parts)],sha(b''.join(x for x,_ in rows))

def optimize(seed,base,positive,negative,w):
    r=deepcopy(base).train()
    torch.manual_seed(seed+385000)
    groups=positive[-1]
    require(all((groups==k).sum().item()==4096 for k in range(4)),'balance')
    picks=[]
    for k,n in [(1,24),(3,48),(2,24),(0,8)]:
        pool=torch.where(groups==k)[0]
        picks.append(pool[torch.randint(len(pool),(768,n),device='cuda')])
    picks.append(torch.randint(len(negative[0]),(768,32),device='cuda')+len(groups))
    draws=torch.cat(picks,1)
    v,tags,events=[torch.cat((a,b)) for a,b in zip(positive[:3],negative[:3])]
    opt=torch.optim.AdamW(r.parameters(),lr=.0004,weight_decay=.01,fused=True)
    losses=[]
    for j,idx in enumerate(draws):
        opt.param_groups[0]['lr']=.00002+.00019*(1+math.cos(math.pi*j/767))
        opt.zero_grad(set_to_none=True)
        labels=tags[idx]
        e=events[idx]
        z=r.norm(r.W_mem(v[idx]))*(labels!=-100).unsqueeze(-1)
        logits=r.tag(z)
        margin=logits[...,1]-logits[...,2]
        gap=(margin*((labels==1).float()-(labels==2).float())).sum(1)
        rank=(F.softplus(-gap[:104])*(e[:104,-1]==1)).mean()
        event=r.event(e[:,:-1].float())
        def ce(s):
            return F.cross_entropy(logits[s].flatten(0,1),labels[s].flatten())+F.cross_entropy(event[s],e[s,-1])
        loss=ce(slice(104))+.25*rank+(w/100)*ce(slice(104,None))
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    return r,sha(draws.cpu().numpy().tobytes()),torch.stack(losses).tolist()

def run(stage,plan,board):
    train=split(plan,'train')
    pool=prose.pool(train,exclude=prose.TRAIN)
    lex=samples.lex(train)
    for seed in SEEDS:
        net,heads,src=load(seed,'C',plan,['nl5'])
        negative,negpin=features(net,samples.ordinary(seed,pool),True)
        for title in (0,1):
            positive,ppin=features(net,samples.episodes(seed,pool,lex,title))
            for w in [*plan['factorial']['weights'],0]:
                name=f'w{w}d{title}'
                r,draws,losses=optimize(seed,heads['nl5'],positive,negative,w)
                dest=Path(f'weights/{name}-{seed}.npz')
                np.savez(dest,**{k:p.detach().cpu().numpy() for k,p in r.named_parameters()})
                require(digest(net)==src['core'] and all(p.grad is None and not p.requires_grad for p in net.parameters()),'frozen core')
                info=dict(seed=seed,arm=name,params=sum(p.numel() for p in r.parameters()),initial=src['heads']['nl5'],
                          core=src['core'],core_after=digest(net),gradients=0,final=digest(r),file=sha(dest.read_bytes()),
                          train=sha(train),episodes=ppin,ordinary=negpin,pos=12288,synthetic_neg=4096,
                          neg=len(negative[0]),draws=draws,losses=losses)
                Path(f'raw/fit-{name}-{seed}.json').write_text(json.dumps(info,allow_nan=False)+'\n')
                print(seed,name,losses[-1],info['final'],flush=True)
                del r
            del positive
        del net,heads,negative
        release()
