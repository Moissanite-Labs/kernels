"""Fixed-shape CUDA-graph implementation. Local word windows on completed clauses."""
import torch
from torch.nn import functional as F

import memory
from inference import tensor,parse
def bind(head,buf,loc,length,end):
    b=len(buf)
    # Padded slots contribute zero, including for clauses with no words.
    off=torch.arange(7,device=buf.device)
    index=(loc[...,None]+off).clamp_max(95)
    weight=((off<length[...,None])*(1+2*(off==0))).unsqueeze(-1)
    base=96*torch.arange(b,device=buf.device)[:,None,None]
    pooled=(buf.reshape(-1,256)[base+index]*weight).sum(-2)
    return head.detect(head.norm(head.W_mem(pooled)),length,end)


def alphabet(x):
    return ((x|32)>=97)&((x|32)<=122)


def boundary(x):
    return (x==46)|(x==33)|(x==63)|(x==10)


class Online:
    def __init__(self,net,head,limit=3):
        self.limit=limit
        self.r=head
        self.i8=torch.arange(8,device='cuda')
        self.pos=torch.arange(96,device='cuda')
        self.slot=torch.arange(memory.CAP,device='cuda')
        self.vocab=torch.arange(256,device='cuda')
        self.parts=[]

    def prime(self,net,ids,h):
        events,(z,hist)=parse(net,{'nl5':self.r},ids,h,True,max_hops=getattr(self,"limit",3))
        b,t=ids.shape
        state=[]
        pending=[]
        for i in range(b):
            tab,reads=memory.replay(events[i])
            state.append(tab.arrays())
            rest=b''
            for j,v in reads.items():
                rest=v.encode()[t-j:]
            pending.append([int.from_bytes(rest,'little')])
        keys,values,ptr=zip(*state)
        # Previous 95 bytes plus one guard byte solely to detect a clipped word.
        prev=F.pad(ids[:,-96:],(max(0,96-t),0))
        self.parts.append([prev,z.new_zeros(b,95,256),hist.clone(),
                           tensor(keys),tensor(values),tensor(ptr).view(-1,1),tensor(pending)])
        self.parts[-1][1][:,-z.shape[1]:]=z

    def finish(self):
        self.state=[torch.cat(a) for a in zip(*self.parts)]
        self.parts.clear()

    def step(self,x,h,logits):
        with torch.autocast('cuda',enabled=False):
            return self._step(x,h.float(),logits.float())

    def _step(self,x,h,logits):
        prev,features,hidden,keys,values,ptr,pending=self.state
        full=torch.cat((hidden,h),1)
        z=h-F.avg_pool1d(full.transpose(1,2),8,1).transpose(1,2)
        raw=torch.cat((prev[:,1:],x),1)
        buf=torch.cat((features,z),1)
        b=len(x)
        # Only words after the most recent earlier boundary belong to this clause.
        last=torch.where(boundary(prev),self.pos,-1).amax(1,keepdim=True)
        starts=alphabet(raw)&~alphabet(prev)&(self.pos>=last)
        # Prefer recent starts, then restore their original reading order.
        recent=torch.where(starts&boundary(x),self.pos,-1).sort(1,descending=True).values[:,:24]
        loc=torch.where(recent>=0,recent,96).sort(1).values.contiguous()
        idx=(loc.unsqueeze(-1)+self.i8).clamp_max(95)
        letters=raw.gather(1,idx.flatten(1)).reshape(b,24,8)
        length=torch.where(alphabet(letters),8,self.i8).amin(2)*(loc<96)
        off=self.i8[:7]
        active=off<length.unsqueeze(-1)
        tags,action=bind(self.r,buf,loc,length,x[:,0])
        action=action[:,None]
        words=((letters[:,:,:7]*active)<<(8*off)).sum(2)
        subject=tags==1
        obj=tags==2
        relation=tags>=3
        ns=subject.sum(1,keepdim=True)
        no=obj.sum(1,keepdim=True)
        nr=relation.sum(1,keepdim=True)
        legal=boundary(x)&(ns==1)&~((subject|obj)&(length>7)).any(1,keepdim=True)
        write=legal&(action==1)&(no==1)&(nr==1)
        query=legal&(action==2)&(no==0)&(nr>=1)&(nr<=self.limit)
        node=torch.where(subject,words,0).amax(1,keepdim=True)
        dest=torch.where(obj,words,0).amax(1,keepdim=True)
        rank=relation.long().cumsum(1)
        for j in range(self.limit):
            rel=torch.where(relation&(rank==nr-j),tags-3,0).sum(1,keepdim=True)
            code=node*4+rel
            if j==0:
                firstkey=code
            match=(keys==code)&(node>0)
            target=torch.where(match,values,0).amax(1,keepdim=True)
            node=torch.where(nr>j,target,node)
        same=keys==firstkey
        exists=same.any(1,keepdim=True)
        select=write&torch.where(exists,same,self.slot==ptr)
        keys.copy_(torch.where(select,firstkey,keys))
        values.copy_(torch.where(select,dest,values))
        ptr.copy_((ptr+(write&~exists))%memory.CAP)
        payload=torch.where(query&(node>0),node,pending)
        byte=payload&255
        pending.copy_(payload>>8)
        prev.copy_(raw)
        features.copy_(buf[:,1:])
        hidden.copy_(full[:,1:])
        scores=torch.where((byte>0).unsqueeze(-1),32.*(self.vocab==byte.unsqueeze(-1)),logits)
        return scores,byte,write.long()+query.long()*2
