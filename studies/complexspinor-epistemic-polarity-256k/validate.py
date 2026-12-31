"""Only training and validation rows reach optimization or model selection."""
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from models import digest,require
from inference import load,release,tensor
from design import SEEDS,sha
from clauses import examples,POS
from splits import pools
from features import last,eval_weights
from precast import install
from storage import save,filehash

def freeze(net,head):
    parts=[head.W_mem,head.local,head.refine,head.pointer]
    require(all(not p.requires_grad for m in (net,head) for p in m.parameters()),'not frozen')
    require(sum(p.numel() for p in net.parameters())==2240256 and sum(p.numel() for m in parts for p in m.parameters())==19270,'parameter counts')
    return dict(core=digest(net),nl5=digest(head),prefix=digest(nn.ModuleList(parts)),**{k:digest(getattr(head,k)) for k in ('W_mem','local','refine','pointer','event')})

@torch.no_grad()
def extract(net,head,items):
    out=[]
    for i in range(0,len(items),128):
        raw=np.stack([np.frombuffer(t,'u1') for t,m in items[i:i+128]])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=net(tensor(raw))
        out.append(last(head,raw,h).cpu())
    return torch.cat(out)

def fit(seed,kind,x,y,v,t):
    torch.manual_seed(seed+44000+int(kind=='mlp'))
    model=nn.Sequential(nn.Linear(640,24),nn.SiLU(),nn.Linear(24,1)) if kind=='mlp' else nn.Sequential(nn.Linear(640,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    u=x.mean(0);sd=x.std(0).clamp_min(1e-4)
    a=(x-u)/sd;b=(v-u)/sd
    def loss(data,label):
        z=F.binary_cross_entropy_with_logits(model(data).flatten(),label,reduction='none')
        return .5*(z[label==0].mean()+z[label==1].mean())
    curve=[]
    best=float('inf')
    for i in range(1,121):
        opt.zero_grad()
        L=loss(a,y);L.backward();opt.step()
        if i%5==0:
            with torch.no_grad():
                e=float(loss(b,t))
                curve.append([i,float(L.detach()),e])
                if e<best:
                    best=e
                    w=model[0].weight/sd
                    bias=model[0].bias-w@u
                    weights=torch.cat([w.flatten(),bias]+[p.flatten() for p in list(model.parameters())[2:]])
    path=f'raw/{kind}{seed}.f32'
    Path(path).write_bytes(weights.numpy().tobytes())
    return dict(curve=curve,epoch=min(curve,key=lambda row:row[2])[0],sha=filehash(path),logit=eval_weights(v,weights).tolist())

def run(stage,plan,board):
    import json
    require(not Path('TEST_OPEN.json').exists() and not Path('LOCK.json').exists(),'validation closed')
    torch.set_num_threads(1)
    q,s=pools(plan)
    require(s==json.loads(Path('SPLITS.json').read_bytes()),'quarantine')
    data=[list(examples(k,q[k])) for k in ('train','validation')]
    labels=[torch.tensor([float(m[1] in POS) for _,m in group]) for group in data]
    for seed in SEEDS:
        net,h,src=load(seed,'C',plan,['nl5'])
        head=h['nl5']
        extra=install(net)
        before=freeze(net,head)
        x,v=[extract(net,head,items) for items in data]
        print(seed,x.shape,v.shape,flush=True)
        paths={}
        for k,z in zip(('train','validation'),(x,v)):
            p=f'raw/{k}{seed}.f32'
            Path(p).write_bytes(z.numpy().tobytes());paths[p]=filehash(p)
        fits={k:fit(seed,k,x,labels[0],v,labels[1]) for k in ('linear','mlp')}
        after=freeze(net,head)
        require(before==after,'freeze')
        save('V'+str(seed),dict(seed=seed,extra=extra,before=before,after=after,features=paths,
             pins=[[sha(t) for t,_ in group] for group in data],fit=fits))
        print(seed,[(k,z['epoch']) for k,z in fits.items()])
        del net,head,h
        release()
