"""Deterministic R4 CPU receipt. Live CUDA checks are callable only by the runner."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

import torch
import torch.nn.functional as F
import triton_kalman_csp1_scan as k
import models as models
from data import require
from exact import exact_checks
from groups import S4Words, TetraWords


def sequential(rho, q, r, u, z, probe=None):
    """Independent dense left matrices, textbook predict/update, no scan helper."""
    w, x, y, t = u.unbind(-1)
    a = torch.stack((w,-x,-y,-t, x,w,-t,y, y,t,w,-x, t,-y,x,w), -1).unflatten(-1, (4,4))
    p = torch.zeros_like(q[:, 0])
    m = torch.zeros_like(z[:, 0])
    ps, bs, ms = [], [], []
    data = (v.unbind(1) for v in (rho, q, r, a, z))
    for f, noise, obs, rot, val in zip(*data, strict=True):
        v = f.square()*p + noise
        gain = v/(v+obs)
        p = (1-gain)*v
        m = (f*(1-gain))[...,None]*(rot @ m.unsqueeze(-1)).squeeze(-1) + gain[...,None]*val
        ms.append(m)
        ps.append(p)
        bs.append(gain)
    out = torch.stack(ms, 1)
    if probe is not None:
        # Independent vector cross-product expansion of the readout.
        s, v = out[..., :1], out[..., 1:]
        t, w = probe[..., :1], probe[..., 1:]
        n = out.square().sum(-1, True)
        cross = torch.linalg.cross(v, w)
        out = torch.cat((n*t, n*w+2*(s*cross + torch.linalg.cross(v, cross))), -1)/(n+k.EPS)
    return out, torch.stack(ps, 1), torch.stack(bs, 1)


def draw_inputs(n, h, probe):
    g = torch.Generator().manual_seed(30000+n)
    def rand(*shape):
        return torch.randn(1 if h == 16 else 2, n, h, *shape, generator=g)
    xs = [.1+.85*rand().sigmoid(), .25+rand().sigmoid(), .2+rand().sigmoid(),
          F.normalize(rand(4), dim=-1), rand(4)]
    if probe:
        xs.append(rand(4))
    # Fixed, bounded per-position test cotangents for all three outputs.
    return xs, [rand(4)*.1, rand()*.1, rand()*.1]


def evaluate(fn, xs, seed):
    inputs = [x.detach().requires_grad_() for x in xs]
    out = fn(*inputs)
    grads = torch.autograd.grad(out, inputs, seed)
    return tuple(t.detach() for t in out), grads


def error(a, b):
    delta = (a.detach().cpu().double()-b.detach().cpu().double()).abs().max().item()
    require(delta < float('inf'), 'nonfinite numerical result')
    return delta


def errors(left, right):
    return max(error(a,b) for a,b in zip(left, right, strict=True))


def causality(fn, xs, split):
    changed = [x.clone() for x in xs]
    for i, x in enumerate(changed):
        if i < 3:
            x[:, split:] *= .5
        else:
            x[:, split:] *= -1
    base, alt = fn(*xs), fn(*changed)
    leak = max(error(a[:, :split], b[:, :split]) for a,b in zip(base, alt, strict=True))
    require(leak == 0., 'future input leaked')
    return leak


def reject_peek():
    def peek(*xs):
        y, p, b = k.kalman_scan(*xs)
        return y+xs[4].roll(-1, 1), p, b
    try:
        causality(peek, draw_inputs(17, 2, True)[0], 8)
    except ValueError as exc:
        if str(exc) == 'future input leaked':
            return True
        raise
    raise ValueError('causal corruption escaped')


def parity(gpu=False):
    high = dict(riccati=0., forward64=0., autograd64=0., analytic64=0.,
                forward32=0., gradient32=0., leak=0.)
    lengths = (1, 4, 63, 127, 128, 129, 256, 1024, 2048, 4097) if gpu else (1, 4, 31, 128, 131, 257)
    for n in lengths:
        for probe in (False, True):
            xs, g = draw_inputs(n, 16 if gpu else 3, probe)
            xd, gd = [[t.double() for t in row] for row in (xs,g)]
            ref, grad = evaluate(k.kalman_ref if gpu else sequential, xd, gd)
            if gpu:
                xs, g = [[t.cuda() for t in row] for row in (xs,g)]
            else:
                tree, autograd = evaluate(k.kalman_scan, xd, gd)
                analytic = k.analytic_vjp(*xd, *([] if probe else [None]), *gd)
                high['riccati'] = max(high['riccati'], errors(tree[1:], ref[1:]))
                high['forward64'] = max(high['forward64'], errors(tree, ref))
                high['autograd64'] = max(high['autograd64'], errors(autograd, grad))
                high['analytic64'] = max(high['analytic64'], errors(analytic, grad), errors(analytic,autograd))
            out, grads = evaluate(k.kalman_scan, xs, g)
            high['forward32'] = max(high['forward32'], errors(out, ref))
            high['gradient32'] = max(high['gradient32'], errors(grads, grad))
            if not gpu:
                rev = k.analytic_vjp(*xs, *([] if probe else [None]), *g)
                high['gradient32'] = max(high['gradient32'], errors(rev,grad))
            if n > 1:
                high['leak'] = max(high['leak'], causality(k.kalman_scan, xs, n//2))
                # Backpropagating prefix-only losses must never reach later parameters.
                inputs = [x.detach().requires_grad_() for x in xs]
                outputs = k.kalman_scan(*inputs)
                dx = torch.autograd.grad(sum(t[:, :n//2].sum() for t in outputs), inputs)
                require(all(torch.count_nonzero(t[:, n//2:]).item() == 0 for t in dx), 'reverse leak')
    require(high['riccati'] < 1e-12 and
            max(high['forward64'], high['autograd64'], high['analytic64']) < 1e-11 and
            max(high['forward32'], high['gradient32']) < 1e-4, f'parity failure {high}')
    if gpu:
        high = {key:high[key] for key in ('forward32','gradient32','leak')}
    return dict(lengths=lengths, maxima=high)


def stability():
    n = 8193
    g = torch.Generator().manual_seed(300)
    rho = torch.rand(1,n,4,generator=g)*.95+.05
    q, r = (torch.rand(1,n,4,generator=g)+.05 for _ in range(2))
    p, beta = k.riccati_ref(rho.double(), q.double(), r.double())
    value = torch.zeros_like(p[:,0])
    trace = []
    for f, process, obs in zip(*(v.double().unbind(1) for v in (rho,q,r)), strict=True):
        v = f*f*value+process
        value = v*(1-v/(v+obs))
        trace.append(value)
    err = error(p, torch.stack(trace,1))
    require(err < 1e-12 and bool((beta > 0).all()), 'long variance mismatch')
    rho[..., :2] = 1./32
    rho[..., 2:] = 1.
    q[:] = torch.tensor([2.**-20, 1024., 2.**-20, 1024.])
    r[:] = torch.tensor([1024., 2.**-20, 2.**-20, 1024.])
    for x in (q, r):
        x[:, 1::2] = x[:, 1::2].flip(-1)
    f = rho.square()
    mat = k._tree(k._normalize(torch.stack((r*f, r*q, f, q+r), -1)))
    require(bool(torch.isfinite(mat).all() and (mat >= torch.finfo(mat.dtype).tiny).all()
                 and (mat.amax(-1) >= 1).all() and (mat.amax(-1) < 2).all()), 'projective range')
    return dict(length=n, max_fp64_error=err, min_fp32_entry=mat.min().item())


@torch.no_grad()
def sign_checks(device):
    q = S4Words().atoms
    lifts = torch.cat((TetraWords().atoms,q,-q)).to(device)
    basis = torch.eye(4, device=device)
    x = lifts[:,None].expand(-1,4,-1)
    v = basis.expand_as(x)
    require(torch.equal(k.adjoint(x,v),k.adjoint(-x,v)), 'floating double cover')
    right = x.roll(1,0)
    require(torch.equal(k.so4(x,v,right), k.so4(-x,v,-right)), 'Spin(4) sign')
    # Flip every observation in a stream. This also checks the fused sandwich.
    xs, _ = draw_inputs(259,16,True)
    args = [a.to(device) for a in xs]
    positive = k.kalman_scan(*args)[0]
    args[4] = -args[4]
    require(torch.equal(positive, k.kalman_scan(*args)[0]), 'observer sign')
    return dict(signed_lifts=len(lifts), basis_directions=4, max_error=0.)


@torch.no_grad()
def model_checks(device):
    tokens = torch.randint(256, (2,137), generator=torch.Generator().manual_seed(518)).to(device)
    leaks = {}
    for arm in (*models.ARMS, models.NO_BETA):
        model = models.fresh(arm,2303,device).eval()
        base = model(tokens)
        leaks[arm] = 0.
        for cut in (1,31,64,128,136):
            alt = tokens.clone()
            alt[:,cut:] = (alt[:,cut:]+1)%256
            leaks[arm] = max(leaks[arm], error(base[:,:cut],model(alt)[:,:cut]))
    require(max(leaks.values()) == 0., 'byte model leak')
    return leaks


def controls():
    # Independent reference CPU state fixtures, including the original registration order.
    sums = {}
    for task, seed, expected in (
        (False,2303,'66dd4bafab821ba103113a71e46957649081552d6c0936241362ad5b046720f2'),
        ('S4',811,'c1267dc50838d24a54d6246e61f419f61106424f157896a4d1e1231c18207498')):
        model = models.fresh(models.OPEN,seed,group=task)
        data = torch.cat([x.flatten() for x in model.state_dict().values()]).numpy().tobytes()
        actual = hashlib.sha256(data).hexdigest()
        require(actual == expected, 'reference state changed')
        sums[task or 'LM'] = actual
    return sums


def verify():
    files = sorted(ROOT.glob('*.py'))
    for f in files:
        tree = ast.parse(f.read_text())
        require(not any(isinstance(x,ast.Assert) for x in ast.walk(tree)), f'assertion in {f.name}')
    exact = exact_checks()
    exact['rejected']['causal_peek'] = reject_peek()
    return dict(exact=exact, parity=parity(), stability=stability(), sign=sign_checks('cpu'),
                baseline_sha256=controls(), model_leak=model_checks('cpu'),
                architectures=models.architecture_table(), bare_assertions=0, result='PASS')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = verify()
    require(not torch.cuda.is_initialized(), 'CUDA was initialized')
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
