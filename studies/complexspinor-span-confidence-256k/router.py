"""Role and action heads over completed words. All lexical inputs are frozen activations."""
import torch
from torch import nn
from torch.nn import functional as F

MODES=('nl5','nl4','window','matched','isolated','combined','bare','local')
CANDIDATES=('dil','conv','unit','contrast')
def chosen():
    from pathlib import Path
    import json
    return json.loads(Path('PREREGISTRATION.json').read_text())['router']['family']


def centered(net):
    e=net.emb.weight.detach()
    return e-e.mean(0)


def detrend(h):
    slow=F.avg_pool1d(F.pad(h.float().transpose(1,2),(7,0)),8,1)
    return h.float()-slow.transpose(1,2)


class UnitNorm(nn.Module):
    def forward(self,x):
        return F.normalize(x,p=2,dim=-1,eps=1e-12)


class Router(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode not in MODES+CANDIDATES:
            raise ValueError(mode)
        self.family=mode if mode in CANDIDATES else mode if mode in ('nl4','window') else chosen()
        self.stack=self.family in ('conv','unit','contrast')
        self.radius={'window':1,'nl4':2,'local':2,'matched':1,'isolated':0}.get(mode,4)
        self.W_mem=nn.Linear(256,24,bias=False)
        self.norm=nn.LayerNorm(24) if mode=='window' else UnitNorm()
        if self.stack:
            self.local=nn.Linear(120,40)
            self.refine=nn.Linear(200,40)
            self.pointer=nn.Linear(40,6)
        else:
            width,hidden={'window':(72,128),'nl4':(120,128),'dil':(168,96)}[self.family]
            self.pointer=nn.Sequential(nn.Linear(width,hidden),nn.SiLU(),nn.Linear(hidden,6))
        self.event=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,3))

    def project(self,u,v):
        if self.mode=='bare':
            return self.W_mem(u)
        if self.mode=='combined':
            a,b=self.W_mem.weight.chunk(2,0)
            return torch.cat((F.linear(u,a),F.linear(v,b)),-1)
        return self.W_mem(v)

    def context(self,z,second=False):
        n=z.size(-2)
        offsets={'dil':(-4,-2,-1,0,1,2,4),'window':(-1,0,1)}.get(self.family,(-2,-1,0,1,2))
        rad=0 if second and self.radius<4 else self.radius
        span=offsets[-1]
        padded=F.pad(z,(0,0,span,span))
        blocks=[]
        for j in offsets:
            if abs(j)>rad:
                blocks.append(torch.zeros_like(z))
                continue
            word=padded[...,span+j:span+j+n,:]
            if self.training and j and self.mode!='window':
                word=word*F.dropout(torch.ones_like(word[...,:1]),p=0.10)
            blocks.append(word)
        return torch.cat(blocks,-1)

    def tag(self,z):
        x=self.context(z)
        if not self.stack:
            return self.pointer(x)
        live=(z!=0).any(-1,keepdim=True)
        h=F.silu(self.local(x))*live
        if self.family=='unit':
            h=F.normalize(h,dim=-1)
        y=self.context(h,True)
        if self.family=='contrast':
            y=(y.unflatten(-1,(5,40))-h.unsqueeze(-2)).flatten(-2)
        return self.pointer(h+F.silu(self.refine(y)))

    def decide(self,logits,lengths,end):
        tags=logits.argmax(-1)*(lengths>0)
        entity=(tags==1)|(tags==2)
        margins=logits[...,1]-logits[...,2]
        hi=torch.where(entity,margins,-torch.inf).amax(-1,keepdim=True)
        lo=torch.where(entity,margins,torch.inf).amin(-1,keepdim=True)
        pair=(entity.sum(-1,keepdim=True)==2)&entity
        roles=(margins==hi).long()+2*(margins==lo).long()
        tags=torch.where(pair,roles*(hi>lo),tags)
        features=torch.stack([(tags==i).sum(-1) for i in range(1,6)]+
                             [end==c for c in (46,33,63,10)],-1)
        action=self.event(features.float()).argmax(-1)
        return tags,action

    def detect(self,z,lengths,end):
        return self.decide(self.tag(z),lengths,end)
