"""G1 work is isolated from all joint checkpoints."""
import gc

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import stimuli
from models import Model, dataset, digest, project, require, SDPBackend, sdpa_kernel


def fresh(seed, arm, plan):
    torch.manual_seed(seed)
    net=Model(arm[0],plan['banks']).cuda()
    require(sum(p.numel() for p in net.parameters())==plan['params'][arm],'params')
    return net,torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)


def selective(net,ids):
    def branch(x,layer):
        return layer.mix(layer.recurrent(layer.qkv(layer.pre(x)), None, 0))

    x=net.emb(ids)
    for layer in net.layers:
        x=x+checkpoint(branch,x,layer,use_reentrant=True,preserve_rng_state=False)
        x=x+layer.down(F.silu(layer.up(layer.mid(x))))
    return net.norm(x)


def update(net,opt,loss):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    return loss.detach()


def fit(seed,arm,plan,board,tokens,steps,updates):
    updates(*fresh(seed,arm,plan),6)
    gc.collect()
    net,opt=fresh(seed,arm,plan)
    info=dict(initial=digest(net),params=sum(p.numel() for p in net.parameters()))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses=board.measure(arm,tokens*steps,lambda:updates(net,opt,steps))
    info.update(peak=torch.cuda.max_memory_allocated(),losses=losses.tolist(),final=digest(net))
    require(torch.isfinite(losses).all().item(),'finite')
    print(arm,info['peak']/2**20,info['losses'][-1],info['final'])
    return net.eval(),info


def run(name,plan,board):
    seed=int(name[1:])
    corpus=dataset(plan)
    expected=plan['expected_corpus']
    require({k:stimuli.pin(v) for k,v in corpus.items()}==expected['corpus'],'corpus')
    offsets,data=stimuli.wiki(seed,8192,plan,expected['sizes'],corpus)
    pins={k:stimuli.pin(v) for k,v in data.items()}
    require(pins==expected['windows'][f'8192/{seed}'],'windows')
    rows={k:torch.from_numpy(v).long().cuda() for k,v in data.items()}
    order=plan['train_order'][str(seed)]
    out={}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in order:
            def updates(net,opt,n):
                losses=[]
                for x in rows['train'][:n].split(1):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        ids=x[:,:-1]
                        h=selective(net,ids) if arm=='C-selckpt' else net(ids)
                        loss=project(net,h,x[:,1:]).mean()
                    losses.append(update(net,opt,loss))
                return torch.stack(losses)

            net,out[arm]=fit(seed,arm,plan,board,8192,128,updates)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    return dict(seed=seed,arms=out,offsets=offsets,data=pins,corpus=expected['corpus'])
