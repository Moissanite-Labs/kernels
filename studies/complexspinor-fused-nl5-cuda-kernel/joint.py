"""Fit only the router on short annotated text after freezing the inherited joint core."""
import hashlib
import math
import re
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

import prose
from models import digest,require
from inference import load,corpus,tensor
from router import Router,MODES,centered,detrend


def supervision(seed):
    starts,widths,tags,events,strings=[],[],[],[],[]
    for i,(text,fields) in enumerate(prose.training_rows(seed)):
        strings.append(text.encode().ljust(256))
        off=0
        for s,x,y,action in fields:
            row=[]
            for m in re.finditer('[a-zA-Z]+',s):
                w=m.group()
                role=1 if w==x else 2 if w==y else 3+prose.REL.index(w) if w in prose.REL else 0
                row.append(role)
                starts.append(i*256+off+m.start())
                widths.append(min(7,len(w)))
            tags.append(row)
            events.append([row.count(j) for j in range(1,6)]+[int(s[-1]==c) for c in '.!?\n']+[action])
            off+=len(s)+1
    size=max(map(len,tags))
    index=np.zeros((len(tags),size),dtype='i8')
    target=np.full_like(index,-100)
    at=1
    for i,r in enumerate(tags):
        index[i,:len(r)]=np.arange(at,at+len(r))
        target[i,:len(r)]=r
        at+=len(r)
    raw=b''.join(strings)
    ids=tensor(np.frombuffer(bytearray(raw),dtype='u1').reshape(-1,256))
    return ids,tensor(starts),tensor(widths),tensor(index),tensor(target),tensor(events),hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def cache(net,ids,starts,widths):
    h=torch.empty((*ids.shape,256),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(ids),32):
            h[i:i+32]=detrend(net(ids[i:i+32]))
    u=centered(net)
    v=h.flatten(0,1)
    features=torch.zeros(len(starts)+1,512,device='cuda')
    # Fixed weighted sum commutes with the biasless linear projection.
    for i in range(0,len(starts),4096):
        loc=starts[i:i+4096,None]
        end=widths[i:i+4096,None]
        off=torch.arange(7,device='cuda')
        ix=(loc+off).clamp_max(len(v)-1)
        w=((off<end)*(1+2*(off==0))).unsqueeze(-1)
        features[i+1:i+1+len(loc)]=torch.cat(((u[ids.flatten()[ix]]*w).sum(1),(v[ix]*w).sum(1)),1)
    return features


def fit(seed,mode,features,index,target,events,board):
    torch.manual_seed(seed+9000)
    r=Router(mode).cuda()
    n=sum(p.numel() for p in r.parameters())
    require(n<=25000 and n*10000<115*2240256 and (mode!='nl4' or n<=24000),'size cap')
    wd=.01*256/r.W_mem.in_features
    opt=torch.optim.AdamW([dict(params=r.W_mem.parameters(),weight_decay=wd),
                      dict(params=[p for k,p in r.named_parameters() if not k.startswith('W_mem.')])],
                      lr=.003,fused=True)
    g=torch.Generator(device='cuda').manual_seed(seed+301)
    draws=torch.randint(len(index),(1024,128),generator=g,device='cuda')
    draw_pin=hashlib.sha256(draws.cpu().numpy().tobytes()).hexdigest()
    nt=int((target[draws]!=-100).sum())
    def updates():
        losses=[]
        for step,ix in enumerate(draws):
            if mode!='window':
                rate=.0003+.00285*(1+math.cos(math.pi*step/1023))
                for group in opt.param_groups:
                    group['lr']=rate
            opt.zero_grad(set_to_none=True)
            labels=target[ix]
            u,v=features[index[ix]].chunk(2,-1)
            z=r.norm(r.project(u,v))*(labels!=-100).unsqueeze(-1)
            logits=r.tag(z)
            e=events[ix]
            margin=logits[:,:,1]-logits[:,:,2]
            gap=(margin*((labels==1).float()-(labels==2).float())).sum(1)
            ranking=(F.softplus(-gap)*(e[:,-1]==1)).mean()
            loss=(F.cross_entropy(logits.flatten(0,1),labels.flatten())+
                  F.cross_entropy(r.event(e[:,:-1].float()),e[:,-1])+.25*ranking)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses)
    torch.cuda.reset_peak_memory_stats()
    losses=board.measure(mode,nt,updates)
    require(torch.isfinite(losses).all().item(),'loss')
    print(mode,n,losses[-1].item())
    return r,dict(params=n,draws=draw_pin,final=digest(r),peak=torch.cuda.max_memory_allocated(),
                  losses=losses.tolist(),wd_q=wd,tokens=nt)


def run(name,plan,board):
    seed=int(name[1:])
    prose.check_train(corpus(plan)['train'])
    net,_,source=load(seed,'C',plan)
    net.requires_grad_(False)
    ids,a,b,index,target,events,pin=supervision(seed)
    features=board.measure('cache',ids.numel(),lambda:cache(net,ids,a,b))
    cache_peak=torch.cuda.max_memory_allocated()
    records={}
    arrays={}
    for mode in MODES:
        r,records[mode]=fit(seed,mode,features,index,target,events,board)
        require(records[mode]['params']==plan['router']['counts'][mode],'sealed count')
        arrays.update({mode+'/'+k:v.detach().cpu().numpy() for k,v in r.named_parameters()})
    require(digest(net)==source['core'] and all(p.grad is None for p in net.parameters()),'frozen')
    path=Path(f'weights/router{seed}.npz')
    np.savez(path,**arrays)
    return dict(seed=seed,source=source,heads=records,file=hashlib.sha256(path.read_bytes()).hexdigest(),
                frozen_after=digest(net),cache_peak=cache_peak,corpus=pin,words=len(a),clauses=len(events),gradients=0)
