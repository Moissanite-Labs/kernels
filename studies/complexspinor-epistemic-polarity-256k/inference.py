"""Bulk clause commit. No lexicon, sentence matcher, or gold offsets are inputs."""
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from models import Model,digest,require,dataset
import memory
from router import Router,centered,detrend
import stimuli


def release():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def load(seed,arm,plan,modes=()):
    info=plan['cores'][arm+str(seed)]
    path=Path(f"../prior_precast_pareto_64k/inputs/{arm}{seed}.npz")
    require(hashlib.sha256(path.read_bytes()).hexdigest()==info['file'],'transport')
    net=Model(arm,plan['banks'])
    with np.load(path) as weights,torch.no_grad():
        for k,v in net.named_parameters():
            v.copy_(torch.from_numpy(weights[k]))
    require(digest(net)==info['final'],'core digest')
    routers={}
    if modes:
        fit=json.loads(Path(f'../prior_precast_pareto_64k/inputs/J{seed}.json').read_text())
        path=Path(f'../prior_precast_pareto_64k/inputs/router{seed}.npz')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==fit['file'] and
                fit['source']['core']==info['final'],'head transport')
        with np.load(path) as weights,torch.no_grad():
            for mode in modes:
                r=Router(mode)
                for k,v in r.named_parameters():
                    v.copy_(torch.from_numpy(weights[mode+'/'+k]))
                require(digest(r)==fit['heads'][mode]['final'],'router digest')
                routers[mode]=r.requires_grad_(False).cuda().eval()
    return net.requires_grad_(False).cuda().eval(),routers,dict(core=info['final'],heads={k:digest(r) for k,r in routers.items()})


def corpus(plan):
    data=dataset(plan)
    require({k:stimuli.pin(v) for k,v in data.items()}==plan['expected_corpus']['corpus'],'pin')
    return data


def tensor(a):
    return torch.as_tensor(a,dtype=torch.long,device='cuda')


def layout(raw):
    """Map completed word starts to the first following commit, never across a boundary."""
    alpha=((raw>=65)&(raw<=90))|((raw>=97)&(raw<=122))
    ends=np.isin(raw,list(memory.ENDS))
    rows,cols=np.nonzero(ends)
    b,t=raw.shape
    pos=np.arange(t)
    def next_pos(mask):
        return np.minimum.accumulate(np.where(mask,pos,t)[:,::-1],1)[:,::-1]
    i,j=np.nonzero(alpha&~np.pad(alpha[:,:-1],((0,0),(1,0))))
    boundary=next_pos(ends)[i,j]
    ok=(boundary<t)&(boundary-j<memory.WINDOW)
    i,j=i[ok],j[ok]
    width=next_pos(~alpha)[i,j]-j
    cid=np.searchsorted(rows*t+cols,i*t+boundary[ok])
    counts=np.bincount(cid,minlength=len(rows))
    slot=np.arange(len(i))-(np.cumsum(counts)-counts)[cid]
    slot-=np.maximum(0,counts[cid]-24)
    retain=slot>=0
    loc=np.zeros((len(rows),24),dtype='i8')
    lengths=np.zeros_like(loc)
    loc[cid[retain],slot[retain]]=(i*t+j)[retain]
    lengths[cid[retain],slot[retain]]=width[retain]
    return rows,cols,loc,lengths


def parse(net,heads,ids,h,keep=False,tapes=None,max_hops=3):
    raw=ids.byte().cpu().numpy()
    rows,cols,starts,lengths=layout(raw)
    t=raw.shape[1]
    ix=tensor(starts)
    size=tensor(lengths)
    off=torch.arange(7,device='cuda')
    loc=(ix[...,None]+off).clamp_max(ids.numel()-1)
    w=((off<size[...,None])*(1+2*(off==0))).unsqueeze(-1)
    end=tensor(raw[rows,cols])
    results={}
    with torch.autocast('cuda',enabled=False):
        v=detrend(h)
        if len(rows)==0:
            empty=[[] for _ in raw]
            if keep:
                return empty,(v[:,-95:].contiguous(),h[:,-7:].contiguous())
            if tapes is not None:
                tapes.update({k:empty for k in heads})
            return {k:empty for k in heads}
        # Frozen features are pooled once. Only the two lexical controls need embeddings.
        def pool(x):
            return (x.reshape(-1,256)[loc]*w).sum(-2)
        pooled_v=pool(v)
        pooled_u=pool(centered(net)[ids]) if {'bare','combined'}.intersection(heads) else None
        for mode,r in heads.items():
            vectors=r.norm(r.project(pooled_u,pooled_v))*(size>0).unsqueeze(-1)
            tags,actions=r.detect(vectors,size,end)
            events=[[] for _ in raw]
            trace=[[] for _ in raw]
            tags=tags.cpu().numpy()
            actions=actions.cpu().numpy()
            for k in np.flatnonzero(actions):
                i,j,act=int(rows[k]),int(cols[k]),int(actions[k])
                pointers=[]
                roles=[[],[],[]]
                for p in np.flatnonzero(tags[k]):
                    a,n,role=int(starts[k,p]%t),int(lengths[k,p]),int(tags[k,p])
                    pointers.append([a,n,role])
                    if role<=2:
                        roles[role-1].append(raw[i,a:a+n].tobytes().decode('ascii'))
                    else:
                        roles[2].append(role-3)
                if tapes is not None:
                    trace[i].append([j,act,pointers])
                subjects,objects,relations=roles
                if len(subjects)!=1 or any(len(s)>7 for s in subjects+objects):
                    continue
                if act==1 and len(objects)==1 and len(relations)==1:
                    events[i].append([j,subjects[0],relations,objects[0]])
                if act==2 and not objects and 1<=len(relations)<=max_hops:
                    events[i].append([j,subjects[0],relations[::-1],''])
            results[mode]=events
            if tapes is not None:
                tapes[mode]=trace
            if keep:
                return events,(v[:,-95:].contiguous(),h[:,-7:].contiguous())
    return results


def inject(logits,reads):
    scores=logits.float().clone()
    for i,d in enumerate(reads):
        for j,v in memory.patches(d,scores.shape[1]).items():
            scores[i,j].zero_()
            scores[i,j,v]=32.
    return scores
