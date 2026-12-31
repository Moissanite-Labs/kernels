"""Extract structurally eligible candidates with frozen networks, then fit only the replacement event layer."""
import hashlib,copy
import torch,numpy as np
from torch import nn
from design import sha,SEEDS
from devdata import dev,pools,lexicon
from inference import load,release,tensor
from models import digest,require
from precast import install
from fused import Reader,unpack
from storage import save

def signatures(net,head):
    params=lambda m:sum(p.numel() for p in m.parameters())
    layers=[head.W_mem,head.local,head.refine,head.pointer]
    require(not any(x.requires_grad for m in (net,head) for x in m.parameters()),'freeze')
    require((params(net),params(head),params(head.event))==(2240256,19689,419),'architecture')
    return dict(core=digest(net),nl5=digest(head),prefix=sha(b''.join(p.detach().cpu().numpy().tobytes() for l in layers for p in l.parameters())),
                **{k:digest(getattr(head,k)) for k in ('W_mem','local','refine','pointer','event')})

@torch.no_grad()
def detect(net,head,seed,val,pool):
    docs=list(dev(seed,val,pool))
    pins=[sha(b) for b,m in docs]
    rows=[]
    for start in range(0,len(docs),48):
        group=docs[start:start+48]
        x=tensor(np.stack([np.frombuffer(b,'u1') for b,m in group]))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=net(x).contiguous()
        g=Reader(head,len(group),'DEV-32')
        tape,ops=g.scan(x,h,True)
        i,j=torch.nonzero(tape[:,:,2],as_tuple=True)
        for a,pos,op,v in zip(i.tolist(),j.tolist(),tape[i,j,1].tolist(),ops[i,j].cpu().numpy()):
            gold=group[a][1].get(pos)
            e=unpack(v[:5].tolist())
            label=0 if not gold else 1 if gold[2] else 2
            rows.append([start+a,pos,label,int(e[:3]==gold),op,int(bool(e[2])),*v[5:].view('f4')[:31].tolist()])
        del g,tape,ops,h,x
    print(seed,'validation' if val else 'train',len(rows),'eligible',flush=True)
    return pins,rows

def train(seed,training,validation):
    torch.manual_seed(seed+42000)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    def pack(rows):
        x=torch.tensor([r[6:32] for r in rows])
        y=torch.tensor([r[2] for r in rows],dtype=torch.long)
        return x,y,nn.CrossEntropyLoss(weight=1./torch.bincount(y).float())
    x,y,loss=pack(training)
    a,b,vloss=pack(validation)
    m=nn.Sequential(nn.Linear(26,64),nn.SiLU(),nn.Linear(64,3))
    opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.01)
    best=1e30
    curve=[]
    for epoch in range(1,241):
        opt.zero_grad()
        l=loss(m(x),y)
        l.backward()
        opt.step()
        if epoch%5==0:
            with torch.no_grad():
                v=float(vloss(m(a),b))
                curve.append([epoch,l.item(),v])
                if v<best:
                    best,stop,chosen=v,epoch,copy.deepcopy(m.state_dict())
                if epoch-stop>=40: break
    m.load_state_dict(chosen)
    with torch.no_grad():
        z=m(a)
        gate=(z[:,1]-z[:,[0,2]].amax(1)).tolist()
        params=torch.cat([p.flatten() for p in m.parameters()]).numpy()
        require(len(params)==1923,'gate parameters')
        params.tofile(f'raw/gate{seed}.f32')
    return dict(curve=curve,chosen=stop,gate=gate,weight_sha=sha(params.tobytes()),train_classes=torch.bincount(y).tolist(),
                val_classes=torch.bincount(b).tolist())

def run(stage,plan,board):
    corpus=pools(plan)
    for seed in SEEDS:
        net,heads,src=load(seed,'C',plan,['nl5'])
        install(net)
        r=heads['nl5']
        before=signatures(net,r)
        (tp,tr),(vp,va)=[detect(net,r,seed,i,pool) for i,pool in enumerate(corpus)]
        require(len(set(tp+vp))==len(tp+vp),'split overlap')
        fit=train(seed,tr,va)
        after=signatures(net,r)
        require(before==after and before['core']==src['core'] and before['nl5']==src['heads']['nl5'],'drift')
        save('V'+str(seed),dict(seed=seed,train=tp,validation=vp,before=before,after=after,fit=fit,rows=va))
        save('Train'+str(seed),tr)
        print(seed,fit['chosen'],fit['train_classes'],fit['val_classes'])
        del net,r,heads
        release()
