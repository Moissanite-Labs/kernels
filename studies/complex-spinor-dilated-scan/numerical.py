"""Compare Triton to a dense CPU double-precision differentiable system."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from triton_complex_dilated_scan import dilated_scan, ring_step


def dense(v,w,g,d):
    v,w = [torch.from_numpy(x).double().requires_grad_() for x in (v,w)]
    rhs,coef = map(torch.view_as_complex,(v,w))
    matrix = torch.eye(v.size(1),dtype=torch.complex128)-torch.diag_embed(coef[:,d:],offset=-d)
    sol = torch.linalg.solve_triangular(matrix,rhs.unsqueeze(-1),upper=False).squeeze(-1)
    z = torch.view_as_real(sol)
    dv,dw = torch.autograd.grad(z,(v,w),torch.from_numpy(g).double())
    return torch.stack([z,dv,dw]).detach().numpy()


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
    for t in plan['lengths']:
        cases = [((d,d),False) for d in plan['delays']]
        cases += [(pair,r) for pair in [(1,2),(4,8),(16,32),(1,1)] for r in (True,False)
                  if r or pair[0]!=pair[1]]
        for ds,real in cases:
            data = fixture(t,ds[0])
            got,ring,trace = execute(data,ds,real)
            idx = str(len(rows))
            arrays['out'+idx] = got
            arrays['ring'+idx] = ring
            info = dict(t=t,delays=ds,real=real,kernels=trace,
                        ring_abs=float(np.abs(got[0]-ring).max()))
            if not real and ds[0]==ds[1]:
                ref = dense(*data,ds[0])
                arrays['dense'+idx] = ref
                err = np.max(abs(got-ref),axis=2)/np.maximum(np.max(abs(ref),axis=2),1e-30)
                info['dense_rel'] = err.tolist()
                print(t,ds,err.max(),info['ring_abs'])
            rows.append(info)
    file=Path('scan_arrays.npz')
    np.savez(file,**arrays)
    return dict(cases=rows,arrays=hashlib.sha256(file.read_bytes()).hexdigest())
