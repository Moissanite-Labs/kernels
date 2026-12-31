"""Projection microbenchmark cells. These timings never stand in for an integrated step."""
import math
import statistics

import torch
from torch.nn import functional as F

from data import require
from runtime import now
from triton_z21_block_gemm import rotate, z21_lut4
from z21_octonion_linear import (dense_zorn, pack_lut4, rotate_blocks, scheme,
                                 unpack_lut4, zorn)

WARM, REPS = 5, 21


def _error(y, ref, limit):
    require(y.shape == ref.shape, "microbenchmark shape mismatch")
    delta = (y.detach().float() - ref.detach().float()).norm()
    rel = float(delta / ref.detach().float().norm().clamp_min(1.e-20))
    require(math.isfinite(rel) and rel <= limit, f"microbenchmark relative L2 {rel} > {limit}")
    return rel


def _paired(run, calls, candidate, baseline):
    """Rotate queue order, synchronize once per queue, retain every timed output."""
    names = list(calls)
    depth = len(calls[candidate])
    require(depth > 0 and all(len(calls[key]) == depth for key in names), "unequal queues")
    info = dict(candidate=candidate, baseline=baseline, depth=depth,
                warmup_rounds=0, rounds=0, median_paired_speedup=None, wins=None,
                wall_us=None, cuda_us=None, median_wall_us=None, paired_ratios=None)
    if not run.gpu:
        return info
    wall, events = ({key: [] for key in names} for _ in range(2))
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for trial in range(-WARM, REPS):
        offset = trial % len(names)
        for key in names[offset:]+names[:offset]:
            queue = calls[key]
            run.sync()
            t0 = now()
            start.record()
            outputs = [fn() for fn in queue]
            stop.record()
            run.sync()
            dt = now()-t0
            if trial >= 0:
                wall[key].append(dt*1.e6/depth)
                events[key].append(start.elapsed_time(stop)*1.e3/depth)
            del outputs
        run.check()
    require(all(len(values) == REPS and all(math.isfinite(v) and v > 0 for v in values)
                for series in (wall, events) for values in series.values()), "microbenchmark samples")
    ratios = [b/c for b,c in zip(wall[baseline], wall[candidate], strict=True)]
    info.update(warmup_rounds=WARM, rounds=REPS, wall_us=wall, cuda_us=events,
                median_wall_us={key: statistics.median(values) for key,values in wall.items()},
                median_paired_speedup=statistics.median(ratios), wins=sum(r > 1 for r in ratios),
                paired_ratios=ratios)
    return info


def _decode_pair(run, cpu_x, cpu_w):
    """Retain only packed data, inputs and one FP16 dense expansion in each queue slot."""
    q, scales, lut, signs = pack_lut4(cpu_w, seed=28)
    wr = unpack_lut4(q, scales, lut)
    xr = rotate_blocks(cpu_x, signs)
    dr = dense_zorn(wr.float()).half()
    target = F.linear(xr.float(), dr.float())
    raw = F.linear(cpu_x.float(), dense_zorn(cpu_w.float()))
    drift = _error(target, raw, math.inf)
    x, q, scales, lut, signs, xr, dr = [
        t.contiguous().to(run.device) for t in (cpu_x,q,scales,lut,signs,xr,dr)]
    if run.gpu:
        def direct():
            return z21_lut4(rotate(x, signs), q, scales, lut, direct=True)
    else:
        def direct():
            # Independent component-wise PyTorch reduction. No CPU timing or GPU claims.
            rotated = rotate_blocks(x, signs).float().reshape(len(x), 1, -1, 8)
            w = unpack_lut4(q, scales, lut).float()
            return zorn(w, rotated).sum(2).flatten(1).half()
    def dense():
        return F.linear(xr, dr)
    pair = dict(dense_q_core=dense, zorn_q=direct)
    errors = {}
    for key, call in pair.items():
        y = call()
        require(y.dtype == torch.float16, "expected FP16 projection")
        errors[key] = _error(y.cpu(), target, .003)
    return pair, errors, drift


@torch.no_grad()
def _projection(run, m, k, depth):
    rng = torch.Generator(device="cpu").manual_seed(28)
    x = torch.randn(m,k,generator=rng).half()
    calls, errors, drift = {}, [], []
    for _ in range(depth):
        w = (torch.randn(k//8,k//8,8,generator=rng)*(2/k)**.5).half()
        pair, err, delta = _decode_pair(run, x, w)
        for name, call in pair.items():
            calls.setdefault(name, []).append(call)
        errors.append(err)
        drift.append(delta)
        run.check()
    return dict(m=m, k=k, n=k, seed=28, errors=errors, quantization_relative_l2_vs_raw=drift,
                **_paired(run, calls, "zorn_q", "dense_q_core"))


def _training(run, k):
    """FP32 masters and FP16 product GEMMs. Time forward and both VJPs."""
    m, device = 1024, run.device
    rng = torch.Generator(device="cpu").manual_seed(285)
    x = torch.randn(m,k,generator=rng).to(device).requires_grad_()
    w = (torch.randn(k//8,k//8,8,generator=rng)*(2/k)**.5).to(device).requires_grad_()
    d = dense_zorn(w.detach()).requires_grad_()
    g = torch.randn(m,k,generator=rng).to(device)
    eye = torch.eye(8,device=device)
    table = zorn(eye[:, None],eye[None]).reshape(8,64)
    u,v,out = [torch.tensor(scheme("Z21")[key],dtype=torch.float,device=device) for key in "UVW"]

    def rank():
        a = (w @ u).permute(2,1,0).half().contiguous()
        b = (x.view(m,-1,8) @ v).permute(2,0,1).half().contiguous()
        p = torch.bmm(b, a).permute(1,2,0).float()
        return (p @ out.T).reshape(m,k)

    def expanded():
        dense = (w @ table).view(k//8,k//8,8,8).permute(0,3,1,2).reshape(k,k)
        return F.linear(x.half(),dense.half()).float()

    def vjp(y, weight):
        return y.detach(), *torch.autograd.grad(y, (x,weight), g)

    calls = dict(free=[lambda: vjp(F.linear(x.half(), d.half()).float(), d)],
                 tied_expand=[lambda: vjp(expanded(), w)],
                 rank_bmm=[lambda: vjp(rank(), w)])
    free = vjp(F.linear(x,d), d)
    tied = vjp(F.linear(x,dense_zorn(w)), w)
    errors = {}
    for key, queue in calls.items():
        values = queue[0]()
        require(all(t.dtype == torch.float32 for t in values), "expected FP32 masters and outputs")
        errors[key] = [_error(y,ref,.01) for y,ref in
                       zip(values,free if key == "free" else tied,strict=True)]
    del free, tied, values
    run.check()
    return dict(m=m,k=k,n=k,seed=285,y_dx_dw=errors,**_paired(run,calls,"rank_bmm","free"))


def run_micro(run):
    k = 4096 if run.gpu else 512
    result = dict(m1=_projection(run,1,k,8), m16=_projection(run,16,k,1),
                  train=_training(run,k))
    run.check()
    return result
