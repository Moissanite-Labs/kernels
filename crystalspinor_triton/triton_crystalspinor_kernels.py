"""FP32 projective PCS and delta memory. One Triton launch per direction.

The SL(2,C) action is represented in the bounded gauge I-beta*u*u^H.
The omitted scalar 1/sqrt(det) cancels in Hopf. Keeping this gauge also
preserves the final unit spinor phase convention.
"""
import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


LSB = 2 ** -15
FEEDBACK = "error_feedback"
Q411 = 2**-11
NEAREST = "round_half_even"
TRUNCATE = "truncate"


def q115(x, mode=NEAREST):
    if mode not in (NEAREST, TRUNCATE, FEEDBACK):
        raise ValueError(f"Unknown Q1.15 rounding {mode!r}")
    scale = x * 32768
    code = scale.round() if mode != TRUNCATE else scale.trunc()
    return code.clamp(-32768, 32767) * LSB


def q411(x):
    return (x * 2048).round().clamp(-16384, 16383) * Q411


def pow2_q115(x, dim=None):
    """Round to Q1.15 using a covering power-of-two scale per reduction."""
    positive = x.amax(dim=dim, keepdim=True).clamp_min(0)
    negative = -x.amin(dim=dim, keepdim=True).clamp_max(0)
    peak = torch.maximum(positive, negative)
    mantissa, exponent = torch.frexp(peak.clamp_min(torch.finfo(x.dtype).tiny))
    scale = torch.ldexp(torch.ones_like(peak), exponent - (mantissa == 0.5).to(exponent.dtype))
    outside = (positive > scale - scale * LSB) | (negative > scale)
    scale = torch.where(peak == 0, 1.0, torch.where(outside, 2 * scale, scale))
    return q115(x / scale) * scale, scale


@triton.jit
def _q115_row_scale(candidate):
    # Round the exponent up exactly, then compare the asymmetric endpoints.
    positive = tl.max(candidate, 0)
    negative = -tl.min(candidate, 0)
    peak = tl.maximum(positive, negative)
    bits = tl.maximum(peak, 1.e-30).to(tl.int32, bitcast=True)
    scale = ((bits + 0x007fffff) & 0x7f800000).to(tl.float32, bitcast=True)
    outside = (positive > scale - scale / 32768.) | (negative > scale)
    return tl.where(outside, 2. * scale, scale)


@triton.jit
def _q411_store(candidate):
    return tl.maximum(-8., tl.minimum(8. - 1. / 2048., libdevice.rint(candidate * 2048.) * (1. / 2048.)))


@triton.jit
def _compose(a,b,c,d,e,f,g,h, A,B,C,D,E,F,G,H):
    # right event times accumulated left events, interleaved real and imag
    return (A*a-B*b+C*e-D*f, A*b+B*a+C*f+D*e,
            A*c-B*d+C*g-D*h, A*d+B*c+C*h+D*g,
            E*a-F*b+G*e-H*f, E*b+F*a+G*f+H*e,
            E*c-F*d+G*g-H*h, E*d+F*c+G*h+H*g)


@triton.jit
def _unit(a,b,c,d):
    n = a*a+b*b+c*c+d*d
    inv = 1.0 / tl.sqrt(tl.maximum(n, 1.e-30))
    ok = n > 1.e-30
    return (tl.where(ok,a*inv,1.), tl.where(ok,b*inv,0.),
            tl.where(ok,c*inv,0.), tl.where(ok,d*inv,0.),tl.where(ok,inv,0.))


@triton.jit
def _pcs_fwd(U,B,P,Y,F,Raw,T,M:tl.constexpr,C:tl.constexpr):
    s = tl.program_id(0)
    base = (s//M)*T*M + s%M
    a,b = tl.load(P+4*s), tl.load(P+4*s+1)
    c,d = tl.load(P+4*s+2), tl.load(P+4*s+3)
    lane = tl.arange(0,C)
    for start in range(0,T,C):
        idx = base + (start+lane)*M
        ok = start+lane<T
        x,y = tl.load(U+4*idx,ok,0.), tl.load(U+4*idx+1,ok,0.)
        z,w = tl.load(U+4*idx+2,ok,0.), tl.load(U+4*idx+3,ok,0.)
        r,i = tl.load(B+2*idx,ok,0.), tl.load(B+2*idx+1,ok,0.)
        l,m,p,q = x*x+y*y,z*z+w*w,x*z+y*w,y*z-x*w
        mat = (1.-r*l,-i*l,-r*p+i*q,-r*q-i*p,-r*p-i*q,r*q-i*p,1.-r*m,-i*m)
        aa,ab,ac,ad,ba,bb,bc,bd = tl.associative_scan(mat,0,_compose)
        h = aa*a-ab*b+ac*c-ad*d
        j = aa*b+ab*a+ac*d+ad*c
        k = ba*a-bb*b+bc*c-bd*d
        v = ba*b+bb*a+bc*d+bd*c
        tl.store(Raw+idx*4,h,ok)
        tl.store(Raw+idx*4+1,j,ok)
        tl.store(Raw+idx*4+2,k,ok)
        tl.store(Raw+idx*4+3,v,ok)
        h,j,k,v,_ = _unit(h,j,k,v)
        tl.store(Y+idx*3,2.*(h*k+j*v),ok)
        tl.store(Y+idx*3+1,2.*(h*v-j*k),ok)
        tl.store(Y+idx*3+2,h*h+j*j-k*k-v*v,ok)
        last = lane==tl.minimum(C-1,T-start-1)
        a = tl.sum(tl.where(last,h,0.),0)
        b = tl.sum(tl.where(last,j,0.),0)
        c = tl.sum(tl.where(last,k,0.),0)
        d = tl.sum(tl.where(last,v,0.),0)
    tl.store(F+4*s,a)
    tl.store(F+4*s+1,b)
    tl.store(F+4*s+2,c)
    tl.store(F+4*s+3,d)


@triton.jit
def _load4(ptr,idx,ok):
    return (tl.load(ptr+4*idx,ok,0.),tl.load(ptr+4*idx+1,ok,0.),
            tl.load(ptr+4*idx+2,ok,0.),tl.load(ptr+4*idx+3,ok,0.))


@triton.jit
def _pcs_bwd(U,B,P,Raw,DY,DF,DU,DB,DP,T,M:tl.constexpr,C:tl.constexpr,S:tl.constexpr):
    s = tl.program_id(0)*32 + tl.arange(0,32)
    ok = s<S
    base = (s//M)*T*M + s%M
    ga,gb,gc,gd = _load4(DF,s,ok)
    for step in range(T):
        t = T-1-step
        n = base + t*M
        x,y,z,w = _load4(U,n,ok)
        r,i = tl.load(B+2*n,ok,0.),tl.load(B+2*n+1,ok,0.)
        h,j,k,v = _load4(Raw,n,ok)
        h,j,k,v,inv = _unit(h,j,k,v)
        l,m,o = tl.load(DY+3*n,ok,0.),tl.load(DY+3*n+1,ok,0.),tl.load(DY+3*n+2,ok,0.)
        # VJP of normalization at the end of a chunk and of Hopf at every tick.
        end = ((t+1)%C==0) | (step==0)
        dot = (ga*h+gb*j+gc*k+gd*v)
        dx = 2.*(l*k+m*v+o*h)
        dy = 2.*(l*v-m*k+o*j)
        dz = 2.*(l*h-m*j-o*k)
        dw = 2.*(l*j+m*h-o*v)
        proj = dx*h+dy*j+dz*k+dw*v
        ga = tl.where(end,(ga-dot*h)*inv,ga)+(dx-proj*h)*inv
        gb = tl.where(end,(gb-dot*j)*inv,gb)+(dy-proj*j)*inv
        gc = tl.where(end,(gc-dot*k)*inv,gc)+(dz-proj*k)*inv
        gd = tl.where(end,(gd-dot*v)*inv,gd)+(dw-proj*v)*inv
        if t==0:
            a,b,c,d = _load4(P,s,ok)
        else:
            a,b,c,d = _load4(Raw,n-M,ok)
            if t%C==0:
                a,b,c,d,_ = _unit(a,b,c,d)
        # p=u^H input, q=u^H adjoint. Differentiate both occurrences of u.
        pr,pi = x*a+y*b+z*c+w*d,x*b-y*a+z*d-w*c
        qr,qi = x*ga+y*gb+z*gc+w*gd,x*gb-y*ga+z*gd-w*gc
        tl.store(DB+2*n,-qr*pr-qi*pi,ok)
        tl.store(DB+2*n+1,qr*pi-qi*pr,ok)
        er,ei = r*pr-i*pi,r*pi+i*pr
        fr,fi = r*qr+i*qi,r*qi-i*qr
        tl.store(DU+4*n,-ga*er-gb*ei-a*fr-b*fi,ok)
        tl.store(DU+4*n+1,ga*ei-gb*er+a*fi-b*fr,ok)
        tl.store(DU+4*n+2,-gc*er-gd*ei-c*fr-d*fi,ok)
        tl.store(DU+4*n+3,gc*ei-gd*er+c*fi-d*fr,ok)
        ga,gb = ga-x*fr+y*fi,gb-x*fi-y*fr
        gc,gd = gc-z*fr+w*fi,gd-z*fi-w*fr
    tl.store(DP+4*s,ga,ok)
    tl.store(DP+4*s+1,gb,ok)
    tl.store(DP+4*s+2,gc,ok)
    tl.store(DP+4*s+3,gd,ok)


class _PCS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,b,p,chunk):
        batch,t,m = u.shape[:3]
        y = u.new_empty(batch,t,m,3)
        f,raw = torch.empty_like(p),torch.empty_like(u)
        _pcs_fwd[(batch*m,)](u,b,p,y,f,raw,t,m,chunk,num_warps=1)
        ctx.save_for_backward(u,b,p,raw)
        ctx.chunk = chunk
        return y,f

    @staticmethod
    def backward(ctx,dy,df):
        u,b,p,raw = ctx.saved_tensors
        batch,t,m = u.shape[:3]
        du,db,dp = map(torch.empty_like,(u,b,p))
        _pcs_bwd[(triton.cdiv(batch*m,32),)](
            u,b,p,raw,dy.contiguous(),df.contiguous(),du,db,dp,t,m,ctx.chunk,batch*m,num_warps=1)
        return du,db,dp,None


def _validate(*args):
    if any(x.device != args[0].device or not x.is_cuda or x.dtype != torch.float32 or
           not x.numel() for x in args):
        raise ValueError("Expected nonempty CUDA float32 tensors on the same device")


def pcs_wy_scan_triton(u,beta,psi0,chunk_size=16):
    _validate(u,beta,psi0)
    b,t,m = u.shape[:3]
    if (u.shape != (b,t,m,2,2) or beta.shape != (b,t,m,2) or psi0.shape != (b,m,2,2)
            or chunk_size not in (4,8,16,32)):
        raise ValueError("Invalid PCS geometry")
    return _PCS.apply(u.contiguous(),beta.contiguous(),psi0.contiguous(),chunk_size)


@triton.jit
def _ewald(K,Q,V,G,I,Y,F,E,Ends,DY,DF,DK,DQ,DV,DG,DI,T,H:tl.constexpr,
           D:tl.constexpr,R:tl.constexpr,W:tl.constexpr,N:tl.constexpr,
           C:tl.constexpr,alpha:tl.constexpr,BACK:tl.constexpr):
    s = tl.program_id(0)
    row,col = tl.arange(0,N),tl.arange(0,W)
    mask = (row[:,None]<R) & (col[None,:]<D)
    off = (s*R+row[:,None])*D+col[None,:]
    bank = tl.zeros((N,W),tl.float32) if BACK else tl.load(I+off,mask,0.)
    if BACK:
        adj = tl.load(DF+off,mask,0.)
    for step in range(T):
        t = T-1-step if BACK else step
        pos = (s//H*T+t)*H+s%H
        k = tl.load(K+pos*D+col,col<D,0.)
        q = tl.load(Q+pos*D+col,col<D,0.)
        g = tl.load(G+pos)
        boundary = ((t+1)%C==0) | (t==T-1)
        ptr = Ends+off+(t//C)*tl.num_programs(0)*R*D
        if BACK:
            # Reconstruct from the additive innovation (no inverse of I-gkk').
            # Reload a chunk endpoint every C steps to bound cancellation.
            if boundary:
                bank = tl.load(ptr,mask,0.)
            e = tl.load(E+pos*R+row,row<R,0.)
            dy = tl.load(DY+pos*R+row,row<R,0.)
            tl.store(DQ+pos*D+col,tl.sum(bank*dy[:,None],0),col<D)
            adj += dy[:,None]*q[None,:]
            du = tl.sum(adj*k[None,:],1)
            de = g*du
            prior = bank-(g*e)[:,None]*k[None,:]
            dk = tl.sum(adj*(g*e)[:,None]-prior*de[:,None],0)
            tl.store(DG+pos,tl.sum(du*e,0))
            tl.store(DV+pos*R+row,de,row<R)
            tl.store(DK+pos*D+col,dk,col<D)
            adj = alpha*(adj-de[:,None]*k[None,:])
            bank = prior/alpha
        else:
            v = tl.load(V+pos*R+row,row<R,0.)
            prior = alpha*bank
            e = v-tl.sum(prior*k[None,:],1)
            bank = prior+(g*e)[:,None]*k[None,:]
            tl.store(E+pos*R+row,e,row<R)
            tl.store(Y+pos*R+row,tl.sum(bank*q[None,:],1),row<R)
            if boundary:
                tl.store(ptr,bank,mask)
    if BACK:
        tl.store(DI+off,adj,mask)
    else:
        tl.store(F+off,bank,mask)


class _Ewald(torch.autograd.Function):
    @staticmethod
    def forward(ctx,k,q,v,g,i,c,alpha):
        b,t,h,d = k.shape
        r = v.shape[-1]
        # Very strong decay requires a shorter reconstruction interval.
        c = min(c, max(1,int(2 / -math.log(alpha)))) if alpha < 1 else c
        ctx.args = (t,h,d,r,triton.next_power_of_2(d),triton.next_power_of_2(r),c,alpha)
        y,f,e = map(torch.empty_like,(v,i,v))
        ends = i.new_empty(triton.cdiv(t,c),*i.shape)
        _ewald[(b*h,)](k,q,v,g,i,y,f,e,ends,None,None,None,None,None,None,None,
                        *ctx.args,False,num_warps=4)
        ctx.save_for_backward(k,q,g,e,ends)
        return y,f

    @staticmethod
    def backward(ctx,dy,df):
        k,q,g,e,ends = ctx.saved_tensors
        dk,dq,dv,dg,di = map(torch.empty_like,(k,q,e,g,ends[0]))
        _ewald[(k.shape[0]*k.shape[2],)](
            k,q,None,g,di,None,None,e,ends,dy.contiguous(),df.contiguous(),dk,dq,dv,dg,di,
            *ctx.args,True,num_warps=4)
        return dk,dq,dv,dg,di,None,None


def ewald_delta_triton(key,query,value,beta,chunk_size=16,m0=None,alpha_recip=1.):
    b,t,h,d = key.shape
    r = value.shape[-1]
    if m0 is None:
        m0 = key.new_zeros(b,h,r,d)
    args = key,query,value,beta,m0
    _validate(*args)
    if (query.shape != key.shape or value.shape != (b,t,h,r) or beta.shape != (b,t,h)
            or m0.shape != (b,h,r,d) or not 0 < alpha_recip <= 1 or not 1 <= chunk_size <= 16
            or d>32 or r>64):
        raise ValueError("Invalid Ewald geometry or decay")
    return _Ewald.apply(*(x.contiguous() for x in args),chunk_size,float(alpha_recip))
