"""Paired Wiki training and frozen cartridge evaluation."""
import gc
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from models import (Model, require, dataset, digest, project, train, wiki_eval,
                    sdpa_kernel, SDPBackend)
from graph import Detector,apply
import stimuli

def ckpt(seed,rows,plan,board):
    def fresh():
        torch.manual_seed(seed)
        net=Model('C',plan['banks']).cuda()
        return net,torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    def updates(net,opt,n):
        losses=[]
        for x in rows['train'][:n].split(1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=net.emb(x[:,:-1])
                for layer in net.layers:
                    h=checkpoint(layer,h,None,None,0,use_reentrant=True,preserve_rng_state=False)
                loss=project(net,net.norm(h),x[:,1:]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses)
    updates(*fresh(),6)
    gc.collect()
    net,opt=fresh()
    info=dict(initial=digest(net),params=sum(p.numel() for p in net.parameters()))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n=plan['wiki_steps']
    losses=board.measure('C-ckpt',n*8192,lambda:updates(net,opt,n))
    info.update(peak=torch.cuda.max_memory_allocated(),losses=losses.tolist(),final=digest(net))
    require(torch.isfinite(losses).all().item(),'nonfinite')
    return net.eval(),info

def paired(net,rows,raw,det):
    events=det.predict(raw[:,:-1])
    counts=np.bincount(events.ravel(),minlength=5).tolist()
    base,aug,hits=[],[],[]
    for i,x in enumerate(rows.split(1)):
        _,reads=apply(raw[i,:-1],events[i])
        h=net(x[:,:-1])
        plain=project(net,h,x[:,1:])
        patched=plain.clone()
        for t,v in reads.items():
            logits=torch.zeros(1,256,device=x.device)
            logits[0,v]=32.
            patched[0,t]=torch.nn.functional.cross_entropy(logits,x[:,t+1])
            hits.append([i,t,v,int(x[0,t+1])])
        base.append(plain.mean().item())
        aug.append(patched.mean().item())
    return dict(test=base,augmented=aug,counts=counts,hits=hits,events=stimuli.pin(events))

def run(name,plan,board):
    seed=int(name[1:])
    corpus=dataset(plan)
    sizes={k:len(v) for k,v in corpus.items()}
    offsets,data=stimuli.wiki(seed,8192,plan,sizes,corpus)
    rows={k:torch.from_numpy(v).long().cuda() for k,v in data.items()}
    det=Detector(seed)
    out={}
    order=['A','C','C-ckpt']
    j=plan['seeds'].index(seed)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in order[j:]+order[:j]:
            print('wiki',seed,arm)
            if arm=='C-ckpt':
                net,info=ckpt(seed,rows,plan,board)
            else:
                net,info=train(seed,arm,rows,plan,board,arm,False)
                # Local transport only. Weight digests travel in the portable evidence.
                np.savez(f'weights/{arm}{seed}.npz',**{k:v.detach().cpu().numpy() for k,v in net.named_parameters()})
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                info['valid']=wiki_eval(net,rows['validation'],8192)
                if arm=='C':
                    info.update(paired(net,rows['test'],data['test'],det))
                else:
                    info['test']=wiki_eval(net,rows['test'],8192)
            print(arm,info['peak']/2**20,sum(info['test'])/64)
            out[arm]=info
            del net
            gc.collect()
            torch.cuda.empty_cache()
    return dict(seed=seed,arms=out,data={k:stimuli.pin(v) for k,v in data.items()},
                offsets=offsets,sizes=sizes,corpus={k:stimuli.pin(v) for k,v in corpus.items()})
