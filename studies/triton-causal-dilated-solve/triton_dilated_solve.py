"""FP32, contiguous [lanes,time] (or any contiguous leading dimensions).

The affine map on each link is u -> w*u + v. One warp owns one
residue class. Warp scans and the carry across tiles stay in registers.
Only the original inputs, saved solution, and requested outputs touch HBM.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _compose(w0,v0,w1,v1):
    return w1*w0, w1*v0+v1

@triton.jit
def _solve(Y,A,B,X,O,DA,DB,C:tl.constexpr,T:tl.constexpr,D:tl.constexpr,
           BLOCK:tl.constexpr,ADJ:tl.constexpr,VJP:tl.constexpr,CN:tl.constexpr):
    pid=tl.program_id(0)
    lane=pid//D
    res=pid%D
    length=(T-1-res)//D+1
    index=tl.arange(0,BLOCK)
    carry=0.0
    for base in range(0,tl.cdiv(T,D),BLOCK):
        step=base+index
        live=step<length
        t=res+(length-1-step if ADJ else step)*D
        addr=lane*T+t
        a=tl.load(A+addr,live,0.)
        b=tl.load(B+addr+(D if ADJ else 0),live & (step>0),0.)
        y=tl.load(Y+addr,live,0.)
        if CN:
            old=tl.load(X+addr,live,0.)
            y=2.0*old+(2.0*C)*y
        inv=1.0/(1.0+C*a)
        w=C*b*inv
        v=y*inv+tl.where(index==0,w*carry,0.)
        _,z=tl.associative_scan((w,v),0,_compose)
        carry=tl.sum(tl.where(index==BLOCK-1,z,0.),axis=0)
        if VJP:
            x=tl.load(X+addr,live,0.)
            prev=tl.load(X+addr-D,live & (t>=D),0.)
            tl.store(DA+addr,-C*z*x,live)
            tl.store(DB+addr,C*z*prev,live)
        if CN:
            z=z-old
        tl.store(O+addr,z,live)

def launch(y,a,b,c,d,adj=False,x=None,cn=False,stats=None):
    t=y.shape[-1]
    block=min(128,max(32,triton.next_power_of_2(triton.cdiv(t,d))))
    vjp=x is not None and not cn
    o=torch.empty_like(y)
    da=torch.empty_like(a) if vjp else None
    db=torch.empty_like(b) if vjp else None
    fn=_solve[(y.numel()//t*d,)](y,a,b,x,o,da,db,c,t,d,block,adj,vjp,cn,num_warps=1,num_stages=1)
    if stats is not None:
        stats.append(dict(registers=fn.n_regs,spills=fn.n_spills,shared=fn.metadata.shared))
    return (o,da,db) if vjp else o

class DilatedSolve(torch.autograd.Function):
    """c and d are fixed scalars. Inputs y, a, b are same-shaped FP32 CUDA tensors."""
    @staticmethod
    def forward(ctx,y,a,b,c,d,stats):
        if not (y.shape==a.shape==b.shape and y.numel() and d in (1,2,4,8,16,32)
                and all(v.is_cuda and v.device==y.device and v.dtype==torch.float32 and v.is_contiguous() for v in (y,a,b))):
            raise ValueError("expected contiguous co-located FP32 CUDA inputs and a supported dilation")
        with torch.cuda.device(y.device):
            x=launch(y,a,b,c,d,stats=stats)
        ctx.save_for_backward(x,a,b)
        ctx.args=c,d,stats
        return x
    @staticmethod
    def backward(ctx,g):
        x,a,b=ctx.saved_tensors
        c,d,stats=ctx.args
        with torch.cuda.device(x.device):
            z,da,db=launch(g.contiguous(),a,b,c,d,True,x,stats=stats)
        return z,da,db,None,None,None

def dilated_solve(y,a,b,c=.325,d=1,stats=None):
    return DilatedSolve.apply(y,a,b,float(c),d,stats)
