"""Capture Triton outputs and gradients for independent CPU replay."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from kernel_scan import dilated_scan, ring_step


def fixture(t,d):
    rng = np.random.default_rng(210000+100*t+d)
    v = rng.uniform(-.2,.2,(4,t,2))
    radius = rng.uniform(.05,.999,(4,t))
    angle = rng.uniform(-np.pi,np.pi,(4,t))
    g = rng.uniform(-1,1,(4,t,2))
    radius[-1] = .999
    angle[-1] = 2*np.pi/32
    w = radius[...,None]*np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    return [u.astype(np.float32) for u in (v,w,g)]


def execute(inputs,ds,real):
    t = inputs[0].shape[1]
    v,w,g = [torch.from_numpy(a).transpose(1,2).contiguous().view(1,8,t).cuda() for a in inputs]
    trace = []
    z = dilated_scan(v.requires_grad_(),w.requires_grad_(),ds,real,trace)
    dv,dw = torch.autograd.grad(z,(v,w),g)
    got = torch.stack([z.detach(),dv,dw]).view(3,4,2,t).transpose(2,3).cpu().numpy()
    state = torch.zeros((1,8,max(ds)),device='cuda')
    a,b = [x.detach().permute(2,0,1).contiguous() for x in (v,w)]
    rollout = torch.stack([ring_step(a[j],b[j],state,j,ds,real) for j in range(t)])
    ring = rollout.view(t,4,2).transpose(0,1).cpu().numpy()
    return got,ring,trace


def run(name,plan,board):
    rows = []
    arrays = {}
    for t in plan['lengths'][-2:]:
        for ds in plan['banks']:
            for real in (False, True):
                got,ring,trace = execute(fixture(t,ds[0]),ds,real)
                idx = str(len(rows))
                arrays['out'+idx] = got
                arrays['ring'+idx] = ring
                info = dict(t=t,delays=ds,real=real,kernels=trace,
                            ring_abs=float(np.abs(got[0]-ring).max()))
                rows.append(info)
                print(info)
    file=Path('scan_arrays.npz')
    np.savez(file,**arrays)
    return dict(cases=rows,arrays=hashlib.sha256(file.read_bytes()).hexdigest())
