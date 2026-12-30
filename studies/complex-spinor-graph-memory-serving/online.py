"""CUDA-capturable, per-sequence online implementation of graph.py."""
import numpy as np
import torch
from graph import LUT,WIDTH,CAP,Detector,apply

class Online:
    def __init__(self,seed,raw):
        det=Detector(seed)
        def tensor(x):
            return torch.as_tensor(x,device='cuda')
        self.lut=tensor(LUT.astype('i8'))
        self.table=tensor(det.table.reshape(-1,32))
        self.offset=tensor(np.arange(WIDTH)*6)
        _,bias,v,c=det.weights
        self.bias,self.v,self.c=tensor(bias),tensor(v),tensor(c)
        self.slots=tensor(np.arange(CAP))
        b,t=raw.shape
        events=det.predict(raw)
        history=np.pad(LUT[raw],((0,0),(WIDTH-1,0)))[:,-(WIDTH-1):].astype('i8')
        buf=np.zeros((b,4),'i8')
        keys=np.full((b,CAP),-1,'i8')
        payload=np.zeros_like(keys)
        stamp=np.full_like(keys,-1)
        ptr=np.zeros((b,1),'i8')
        for i,(a,e) in enumerate(zip(raw,events)):
            live=a[(LUT[a]==1)|(LUT[a]==2)][-4:]
            buf[i,4-len(live):]=live
            mem,_=apply(a,e)
            n=int((e==1).sum())
            ptr[i,0]=n%CAP
            for j,(end,k,r,val) in enumerate(mem.edges,n-len(mem.edges)):
                keys[i,j%CAP]=256*k+r
                payload[i,j%CAP]=val
                stamp[i,j%CAP]=end
        self.state=[tensor(a) for a in (history,buf,keys,payload,stamp,ptr)]

    def step(self,x,pos):
        history,buf,keys,values,stamp,ptr=self.state
        cat=self.lut[x]
        window=torch.cat((history,cat),dim=1)
        with torch.autocast('cuda',enabled=False):
            hidden=(self.table[window+self.offset].sum(1)+self.bias).relu()
            event=(hidden@self.v+self.c).argmax(1,keepdim=True)
        history.copy_(window[:,1:])
        buf.copy_(torch.where((cat==1)|(cat==2),torch.cat((buf[:,1:],x),1),buf))
        # Read from prior commits only. An invalid intermediate stays invalid.
        node=buf.gather(1,(4-event).clamp(max=3))
        for i in range(1,4):
            code=node*256+buf[:,i:i+1]
            match=(keys==code)&(stamp<pos)&(node>=0)
            time,ix=torch.where(match,stamp,-1).max(1,keepdim=True)
            value=torch.where(time>=0,values.gather(1,ix),-1)
            node=torch.where(event>=5-i,value,node)
        write=event==1
        select=write&(self.slots==ptr)
        keys.copy_(torch.where(select,buf[:,1:2]*256+buf[:,2:3],keys))
        values.copy_(torch.where(select,buf[:,3:4],values))
        stamp.masked_fill_(select,pos)
        ptr.copy_((ptr+write)%CAP)
        return torch.where(event>=2,node,-1),event

def check(seed):
    import prompts
    # Real held-out queries at both distances and short writes inside a replay.
    rows=[]
    for t,d in ((4096,4000),(8192,8000)):
        for h in (1,2,3):
            a,_,_=prompts.long(seed,t,h,d,2)
            rows.append(a)
    short=prompts.short(seed,8)[0]
    det=Detector(seed)
    runs=[]
    for x in (np.vstack(rows[:3]),np.vstack(rows[3:]),short):
        n=32
        g=Online(seed,x[:,:-n])
        inputs=torch.from_numpy(x[:,-n:].astype('i8')).cuda()
        before=[s.clone() for s in g.state]
        def stream():
            outputs=[g.step(inputs[:,j:j+1],x.shape[1]-n+j) for j in range(n)]
            return [torch.cat(a,1) for a in zip(*outputs)]
        stream()
        for s,z in zip(g.state,before):
            s.copy_(z)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            pair=stream()
        graph.replay()
        reads,events=[a.cpu().numpy() for a in pair]
        ref=det.predict(x)
        ideal=np.full_like(reads,-1)
        for i,(a,e) in enumerate(zip(x,ref)):
            for j,v in apply(a,e)[1].items():
                if j>=len(a)-n:
                    ideal[i,j+n-len(a)]=v
        runs.append(dict(t=x.shape[1],mismatches=int((reads!=ideal).sum()+(events!=ref[:,-n:]).sum()),
                         writes=int((events==1).sum()),hits=int((reads>=0).sum()),last=reads[:,-1].tolist()))
    return runs
