"""Thin launch wrapper for the streaming CUDA step. Prime outside capture."""
import ctypes as ct
from pathlib import Path
import torch
from online import Online,alphabet,boundary
from models import require

lib=ct.CDLL(str(Path('build/nl5.so').resolve()))
P,I=ct.c_void_p,ct.c_int
lib.launch.argtypes=[P,I,P,I,P,P,I,P,P,P,P,P,P,I]
lib.launch.restype=I

class Fused(Online):
    def __init__(self,net,head,limit=3):
        super().__init__(net,head)
        require(limit in (3,4) and head.family=='contrast' and not head.training,'fused router')
        self.limit=limit
        layers=(head.W_mem,head.local,head.refine,head.pointer,head.event[0],head.event[2])
        self.p=torch.cat([x.detach().flatten() for layer in layers for x in layer.parameters()])
        require(self.p.dtype==torch.float32 and self.p.numel()==19689 and self.p.is_cuda,'ABI')

    def finish(self):
        super().finish()
        prev,z,hist,keys,values,ptr,pending=self.state
        b=len(prev)
        with torch.autocast('cuda',enabled=False):
            # Reconstruct the unfinished clause from the guarded 95-byte prefix.
            # Slot timestamps are relative to the first cached step.
            pos=self.pos[1:]
            last=torch.where(boundary(prev),self.pos,-1).amax(1,keepdim=True)
            starts=alphabet(prev[:,1:])&~alphabet(prev[:,:-1])&(pos>last)
            recent=torch.where(starts,pos,0).topk(24,dim=1).values
            loc=torch.where(recent==0,96,recent).sort(1).values
            ix=loc[...,None]+self.i8
            batch=torch.arange(b,device=prev.device)[:,None,None]
            letters=prev[batch,ix.clamp_max(95)]
            lengths=torch.where(alphabet(letters)&(ix<96),8,self.i8).amin(-1)
            j=self.i8[:7]
            active=j<lengths[...,None]
            words=((letters[:,:,:7]*active)<<(8*j)).sum(-1)
            wt=active*(1+2*(j==0))
            pool=(z[batch,(ix[:,:,:7]-1).clamp_max(94)]*wt[...,None]).sum(-2)
            ring=torch.nn.functional.pad(hist.float(),(0,0,7-hist.size(1),0))
            state=torch.cat((ring,pool),1).contiguous()
            count=(loc<96).sum(1,keepdim=True)
            meta=torch.cat((words,lengths,loc-96,keys,values,ptr,pending,count,
                            alphabet(prev[:,-1:]).long(),torch.zeros_like(ptr)),1).contiguous()
            require(state.shape==(b,31,256) and meta.shape==(b,141),'state layout')
            self.state=[state,meta]

    def step(self,x,h,logits):
        b=len(x)
        state,meta=self.state
        require(x.shape==(b,1) and x.dtype==torch.int64 and h.dtype==torch.float32 and
                h.shape==logits.shape==(b,1,256) and logits.dtype in (torch.bfloat16,torch.float32)
                and len(meta)==b and x.device==h.device==logits.device==state.device,'step ABI')
        h=h.contiguous()
        logits=logits.contiguous()
        out=torch.empty_like(h)
        copy=torch.empty_like(x,memory_format=torch.contiguous_format)
        event=torch.empty_like(copy)
        rc=lib.launch(torch.cuda.current_stream().cuda_stream,b,x.data_ptr(),x.stride(0),
                      h.data_ptr(),logits.data_ptr(),int(logits.dtype==torch.bfloat16),self.p.data_ptr(),
                      state.data_ptr(),meta.data_ptr(),out.data_ptr(),copy.data_ptr(),event.data_ptr(),self.limit)
        require(rc==0,'CUDA launch '+str(rc))
        return out,copy,event

lib.scan.argtypes=[P,I,I,P,P,P,P,P,P,P]
lib.scan.restype=I

class Stream(Fused):
    def __init__(self,net,head,b):
        super().__init__(net,head,4)
        self.state=[torch.zeros(b,31,256,device='cuda'),
                    torch.zeros(b,141,dtype=torch.long,device='cuda')]
        self.state[1][:,72:104]=-1

    def scan(self,ids,h,trace=False):
        b,t=ids.shape
        require(ids.is_contiguous() and ids.dtype==torch.long and h.shape==(b,t,256)
            and h.is_contiguous() and h.dtype==torch.float32 and len(self.state[1])==b,'scan ABI')
        out=torch.empty((b,t,2),device='cuda',dtype=torch.uint8)
        operands=torch.empty((b,t,3),device='cuda',dtype=torch.long) if trace else None
        rc=lib.scan(torch.cuda.current_stream().cuda_stream,b,t,ids.data_ptr(),h.data_ptr(),
                    self.p.data_ptr(),self.state[0].data_ptr(),self.state[1].data_ptr(),
                    out.data_ptr(),operands.data_ptr() if trace else None)
        require(rc==0,'scan launch '+str(rc))
        return out,operands
