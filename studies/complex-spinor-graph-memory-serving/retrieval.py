"""Matched training for the structured language. Dense logits and graph routing."""
import gc
import random
import numpy as np
import torch
from models import Model, F, digest, require, sdpa_kernel, SDPBackend
from graph import Detector, apply, diagnostics
from stimuli import pin
import prompts

def fit(seed,arm,plan,x,y,meter):
    def fresh():
        torch.manual_seed(seed)
        net=Model(arm,plan['banks']).cuda()
        return net,torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    def update(net,opt,n):
        losses=[]
        for a,b in zip(x[:64*n].split(64),y[:64*n].split(64)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(net.head(net(a)[:,-1]).float(),b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses)
    update(*fresh(),6)
    gc.collect()
    net,opt=fresh()
    info=dict(params=sum(p.numel() for p in net.parameters()),initial=digest(net))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n=plan['graph_steps']
    losses=meter.measure(arm,n*8192,lambda:update(net,opt,n))
    info.update(peak=torch.cuda.max_memory_allocated(),losses=losses.tolist(),final=digest(net))
    return net.eval(),info

def causal(net,det,row,cut,seed):
    rng=np.random.default_rng(seed+cut)
    orig=np.concatenate([row,rng.integers(0,256,size=32,dtype='u1')])
    alt=orig.copy()
    alt[cut+1:]+=rng.integers(1,256,size=len(alt)-cut-1,dtype='u1')
    both=np.stack([orig,alt])
    events=det.predict(both)
    routes=[apply(a,b)[1].get(cut,-1) for a,b in zip(both,events)]
    logits=net.head(net(torch.from_numpy(both).long().cuda())[:,cut]).float().cpu().numpy()
    patched=logits.copy()
    for j,hit in enumerate(routes):
        if hit>=0:
            patched[j]=0
            patched[j,hit]=32
    return dict(cut=cut,changed=int((orig!=alt).sum()),inputs=[pin(x) for x in both],
                events=[pin(x[:cut+1]) for x in events],routes=routes,
                dense=[pin(x) for x in logits],augmented=[pin(x) for x in patched],
                max_error=max(float(abs(a[0]-a[1]).max()) for a in (logits,patched)))

def evaluate(net,examples,arm,seed,det):
    pred=[]
    for cell,x,labels in examples:
        t,h=cell['t'],cell['h']
        answers=[]
        for batch in torch.from_numpy(x).long().cuda().split(32768//t):
            answers.extend(net.head(net(batch)[:,-1]).argmax(-1).tolist())
        cell[arm]=answers
        if arm!='C':
            continue
        cell['G-off']=answers.copy()
        events=det.predict(x)
        cell['trigger']=pin(events)
        cell['confusion']=np.bincount((5*labels+events).ravel(),minlength=25).reshape(5,5).tolist()
        hits,shuffle=[],[]
        for i,(a,b) in enumerate(zip(x,events)):
            _,primary=apply(a,b)
            _,null=apply(a,b,random.Random(seed*10**8+t*1000+h*200+i))
            hits.append(primary.get(t-1,-1))
            shuffle.append(null.get(t-1,-1))
        cell.update(routes=hits,shuffled=shuffle)
        for key,read in [('C+G',hits),('C+G_scrambled',shuffle)]:
            cell[key]=[a if v<0 else v for a,v in zip(answers,read)]
        cell['causal']=[causal(net,det,x[i],cut,seed+i) for i,cut in enumerate((t-1,t//2,t-1,t-1-cell['d']+1))]
        print(t,h,'positive',sum(a==b for a,b in zip(cell['C+G'],cell['target'])),
              'scrambled',sum(a==b for a,b in zip(cell['C+G_scrambled'],cell['target'])))

def run(name,plan,meter):
    seed=int(name[1:])
    n=plan['graph_steps']*64
    x,y,_=prompts.short(seed,n)
    inputs=torch.from_numpy(x).long().cuda(),torch.from_numpy(y).long().cuda()
    det=Detector(seed)
    examples=[]
    for t,d in plan['distances']:
        for h in plan['hops']:
            a,b,l=prompts.long(seed,t,h,d,plan['probes'])
            examples.append((dict(t=t,d=d,h=h,input=pin(a),target=b.tolist(),labels=pin(l)),a,l))
    out={}
    order=['ACH','CHA','HAC'][plan['seeds'].index(seed)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in order:
            print('train',seed,arm)
            net,out[arm]=fit(seed,arm,plan,*inputs,meter)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                evaluate(net,examples,arm,seed,det)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    return dict(seed=seed,train=[pin(x),pin(y)],detector_params=det.count,arms=out,
                cells=[a for a,_,_ in examples],checks=diagnostics())
