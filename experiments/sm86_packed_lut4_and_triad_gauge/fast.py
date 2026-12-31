"""Packed projection sweep. All transformations of X run inside the event pair."""
import ctypes as c
import os
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.nn.functional import linear
from runtime import check, now, save
from weights import sm, sp, tensors, tile

SHAPES = [(4096,4096),(4096,11008),(11008,4096),(4096,14336),(14336,4096)]
BATCH = [1,2,4,8,16]
NAMES = ['Scalar-4','W80','LUT-4']


class Params(c.Structure):
    _fields_ = [(n,c.c_void_p) for n in 'codes meta x sign table planes y'.split()] + [
        ('n',c.c_size_t),('k',c.c_size_t)]


def source():
    it = tensors()
    next(it)
    raw = tile(next(it)[1])
    return (raw.astype('<u4')<<16).view('<f4').astype(float)


def packet(w,mode):
    if mode==1:
        d = np.tile(sm.signs(512),(64,1))
        meta, data = sp._w80_fit(w.reshape(-1,64),4,d)
        ref = sp._read(meta,data,'W80',4,d,None).reshape(w.shape)
        book = (sp.W80[None,:,:]*sp._RADII[:,None,None]).ravel()
        table = np.r_[sp._RESIDUAL[2],np.zeros(12),book]
        data = data.reshape(-1,2,2,8).transpose(0,2,1,3).copy()
    else:
        p = sm.quantize(w,modes=(0,) if mode==0 else (0,1,2,3))
        meta, data, ref = p.meta,p.data,sm.dequantize(p)
        table = np.r_[sm.levels(4),sm.panels(4).ravel()]
    return data.reshape(64,-1),meta.reshape(64,-1),ref,table


def measure(meter,fn,flush,b,timing_only=False):
    sync = torch.cuda.synchronize
    for _ in range(50):
        fn()
    sync()
    def event():
        return torch.cuda.Event(enable_timing=True)
    pairs = [(event(),event()) for _ in range(256)]
    for left,right in pairs:
        if flush is not None:
            flush.add_(1)
        left.record()
        fn()
        right.record()
    sync()
    times = np.array([a.elapsed_time(z)*1000 for a,z in pairs])
    us = float(np.median(times))
    check(us>0,'CUDA events')
    if timing_only:
        return dict(us=us,p10_us=float(np.percentile(times,10)),
                    p90_us=float(np.percentile(times,90)),units=256*b)
    # Repeated windows reduce dilution by the board sensor averaging period.
    repeats = max(8,min(1024,int(50000/us)))
    t0 = now()
    n = 0
    while True:
        for _ in range(repeats):
            if flush is not None:
                flush.add_(1)
            fn()
        sync()
        n += repeats
        t1 = now()
        if t1-t0 >= 1.12:
            break
    energy = meter.window(t0,t1,n*b)
    return dict(us=us,p10_us=float(np.percentile(times,10)),p90_us=float(np.percentile(times,90)),
                event_mj_per_vec=us*energy['nvml_avg_power_w']/1000/b,**energy)


def errors(out,ref):
    diff = (out.float()-ref).abs()
    return dict(max_abs=diff.max().item(),relative_inf=(diff.max()/ref.abs().max()).item(),
                max_pointwise=(diff/ref.abs().clamp_min(1e-30)).max().item(),
                max_vector_l2=(diff.norm(dim=1)/ref.norm(dim=1)).max().item())


def sweep(meter, launch, data, mode, n,k,flush,rows,intermediate=False):
    def repeat(a):
        block = torch.as_tensor(a.copy(),device='cuda')
        return block.repeat(n//64,(k+511)//512)[:,:k*a.shape[1]//512].contiguous()
    codes,meta,ref,tab = data
    raw,headers,dense = repeat(codes),repeat(meta),repeat(ref.astype('f'))
    sign = torch.tensor(np.tile(sm.signs(512).ravel(),(k+511)//512)[:k],device='cuda',dtype=torch.float)
    table = torch.tensor(tab,device='cuda',dtype=torch.float)
    fp16 = dense.half()
    stream = torch.cuda.current_stream().cuda_stream
    for b in ([3,5,6,7] if intermediate else BATCH):
        torch.manual_seed(42+b)
        x = torch.randn((b,k),device='cuda',dtype=torch.half)
        y = torch.empty((b,n),device='cuda')
        planes = torch.empty((2,b,k),device='cuda')
        target = x.float()@dense.T
        args = Params(*(a.data_ptr() for a in (raw,headers,x,sign,table,planes,y)),n,k)
        def packed():
            check(launch(args,b,mode,stream)==0,'kernel dispatch')
            return y
        methods = dict(packed=packed,matmul=lambda:torch.matmul(x,fp16.T),linear=lambda:linear(x,fp16))
        errs = {name:errors(fn(),target) for name,fn in methods.items()}
        check(errs['packed']['relative_inf']<1e-4 and errs['packed']['max_vector_l2']<1e-4,
              str(errs))
        for cache in os.environ.get('CACHE_MODES','hot,flush').split(','):
            check(cache in ('hot','flush'),'cache mode')
            names = list(methods)
            random.Random(n*k+b+mode).shuffle(names)
            stats = {name:measure(meter,methods[name],None if cache=='hot' else flush,b,intermediate) for name in names}
            for name,r in stats.items():
                size = n*k*(34/64 if name=='packed' else 2)+b*(2*k+n*(4 if name=='packed' else 2))
                rows.append(dict(n=n,k=k,batch=b,codec=NAMES[mode],cache=cache,method=name,
                    **r,**errs[name],GB_s=size/r['us']/1000,
                    vs_matmul=stats['matmul']['us']/r['us'],vs_linear=stats['linear']['us']/r['us'],
                    energy_ratio='' if intermediate else min(stats[t]['energy_mj_per_vec'] for t in ('matmul','linear'))/r['energy_mj_per_vec']))
            save('boundary.csv' if intermediate else 'fast.csv',rows)
            print(n,k,b,NAMES[mode],cache,stats['packed']['us'],errs['packed'],flush=True)


def run(meter,lib,intermediate=False):
    launch = c.CDLL(lib).launch
    launch.argtypes = [Params,c.c_int,c.c_int,c.c_void_p]
    flush = torch.zeros(8*1024*1024,device='cuda')
    rows = []
    w = source()
    for mode in (0,1,2):
        data = packet(w,mode)
        for n,k in SHAPES:
            sweep(meter,launch,data,mode,n,k,flush,rows,intermediate)
    return sum(r['units'] for r in rows)
