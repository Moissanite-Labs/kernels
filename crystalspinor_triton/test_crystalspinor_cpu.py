"""fused benchmark numerical oracles, launch trace and guarded training benchmark."""
import json
import math
import os
from pathlib import Path
import sys
import time
from fractions import Fraction as Q

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import torch
import crystalspinor_model_v1c as m
import triton_crystalspinor_kernels as kernels


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def reference_pcs(u,b,p):
    path = []
    for t,(x,r) in enumerate(zip(u.unbind(1),b.unbind(1)),1):
        p = m.capply(m.pcs_matrices(x,r),p)
        path.append(m.hopf(p))
        if t%16 == 0:
            p = m.unit_spinor(p)
    return torch.stack(path,1), m.unit_spinor(p)


def reference_bank(k,q,v,g,i,decay):
    path = []
    for args in zip(*[x.unbind(1) for x in (k,q,v,g)]):
        y,i = m.ewald_write(*args,i,decay)
        path.append(y)
    return torch.stack(path,1),i


def parity(device):
    torch.random.default_generator.manual_seed(113)
    gpu = device.type == "cuda"
    errors = {}
    def record(key,err):
        errors[key] = float(err)
        check(errors[key]<1e-4, f"{key} max error {err}")
    for t in (5,32,37):
        def random(*shape):
            return torch.randn(*shape).to(device)
        u = m.unit_spinor(random(2,t,5,2,2))
        beta = m.stable_beta(random(2,t,5).abs()*.2, random(2,t,5)*.2)
        p = m.unit_spinor(random(2,5,2,2))
        for name,inputs in (("pcs",(u,beta,p)),("ewald",(m.project_unit_sphere(random(2,t,2,32)),
                            m.project_unit_sphere(random(2,t,2,32)),random(2,t,2,48)*.25,
                            random(2,t,2).sigmoid(),random(2,2,48,32)*.1))):
            decay = .85 if t==37 else 1.
            def reference(*xs):
                return reference_pcs(*xs) if name=="pcs" else reference_bank(*xs,decay)
            def scan(*xs):
                if name=="pcs":
                    return (kernels.pcs_wy_scan_triton if gpu else m.pcs_wy_scan_chunked)(*xs)
                return (kernels.ewald_delta_triton if gpu else m.ewald_delta_chunked)(
                    *xs[:4],m0=xs[4],alpha_recip=decay)
            inputs = [a.detach().requires_grad_() for a in inputs]
            out = scan(*inputs)
            grad = [random(*a.shape)*.125 for a in out]
            vjp = torch.autograd.grad(out,inputs,grad)
            for dtype in (torch.float32,torch.float64):
                xs = [x.detach().to(dtype).requires_grad_() for x in inputs]
                expected = reference(*xs)
                expected_grad = torch.autograd.grad(expected,xs,[a.to(dtype) for a in grad])
                for side,got,want in (("fwd",out,expected),("bwd",vjp,expected_grad)):
                    for j,(a,b) in enumerate(zip(got,want)):
                        record(f"{name}/{t}/{dtype}/{side}/{j}",(a.double()-b.double()).abs().max().item())
            if t==5:
                with torch.no_grad():
                    for j,g in enumerate(vjp):
                        direction = torch.randn_like(g)
                        direction /= direction.norm()
                        def loss(h):
                            ys = reference(*(x.detach().double()+(h*direction.double() if n==j else 0.)
                                             for n,x in enumerate(inputs)))
                            return sum((y*a.double()).sum() for y,a in zip(ys,grad))
                        slope = (loss(1e-5)-loss(-1e-5))/2e-5
                        record(f"{name}/finite_diff/{j}",abs((g.double()*direction).sum()-slope).item())
        matrix = m.pcs_matrices(m.unit_spinor(u.double()),beta.double())
        mat = torch.complex(*matrix.unbind(-3))
        det = torch.linalg.det(mat)
        record(f"det_raw/{t}",(det-(1-torch.view_as_complex(beta.double()))).abs().amax().item())
        record(f"det_SL/{t}",(torch.linalg.det(mat/det.sqrt()[...,None,None])-1).abs().amax().item())
    if gpu:
        zero = torch.zeros_like(p,requires_grad=True)
        y,f = kernels.pcs_wy_scan_triton(u,beta,zero)
        check(y.isfinite().all() and f.isfinite().all() and
              torch.autograd.grad(y.sum()+f.sum(),zero)[0].isfinite().all(), "zero PCS")
        mats = m.pcs_matrices(u,beta)
        for mode in (m.NEAREST,m.TRUNCATE,m.FEEDBACK):
            path,_ = m.pcs_recurrent(mats,zero.detach(),mode,16)
            check(path.isfinite().all() and (path[:,15,...,0,0]==1-m.LSB).all(), "zero store")
    return errors




def cpu():
    import run_stage1c_rtx3080 as run

    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","disable CUDA for CPU checks")
    torch.set_num_threads(2)
    errors = parity(torch.device("cpu"))
    a,b = (Q(3,5),Q(4,5)),(Q(4,5),Q(-3,5))
    check(sum(x*y for x,y in zip(a,b))==0 and a[0]+b[0]==Q(7,5),"orthogonal witness")
    check((Q(8)-Q(1,2048))**2>32 and Q(7,5)>1,"Cauchy bound")
    # Rational determinant-one gauge for the exact pole with q=9/16.
    check(Q(4,3)*Q(3,4)==1 and Q(3,4)/Q(4,3)==Q(9,16),"SL lift")
    x = torch.linspace(-math.sqrt(32),math.sqrt(32),4096).reshape(128,32)
    check((m.q411(x)-x).abs().max()<=m.Q411/2,"Q4.11 range")
    y,s = kernels.pow2_q115(x,-1)
    check(((y-x).abs()<=s*m.LSB/2).all(),"row dyadic")
    check(1e-30>torch.finfo(torch.float32).tiny,"FTZ")
    zero = torch.zeros(3,2,2,requires_grad=True)
    for raw in (zero,zero+1e-21):
        psi = m.unit_spinor(raw)
        check((psi[:,0,0]==1).all() and torch.autograd.grad(psi.sum(),zero)[0].isfinite().all(),"pole")
    fit = run.bracket(-1.735,lambda state_gain,dt: -3+state_gain*dt)
    check(fit["brackets"] and abs(fit["selected"]["fit_lambda"]+1.735)<.002,"bisection")
    check(not run.bracket(-1,lambda state_gain,dt:-3)["brackets"],"ceiling")
    track = {}
    run.replay_checks(torch.device("cpu"),True,track,lambda:None)
    check(all(t["passed"] for t in track.values()) and len(track)==6,"track E")
    check(len(errors) == 86, "parity count")
    return dict(parity=len(errors), max_error=max(errors.values()), replay_checks=len(track))


def cases(device):
    # Both poles and immediate FP32 neighbours for all plausible bank exponents.
    scales = torch.arange(-70,4,device=device,dtype=torch.float32).exp2()
    poles = torch.cat((-scales,scales*(1-m.LSB)))
    return torch.cat((poles,torch.nextafter(poles,torch.full_like(poles,math.inf)),
                      torch.nextafter(poles,torch.full_like(poles,-math.inf))))


def endpoint_cpu():
    values = cases("cpu")
    need = torch.maximum(values * (32768. / 32767.), -values)
    old_scale = need.log2().ceil().exp2()
    old_scale = torch.where(need > old_scale, 2 * old_scale, old_scale)
    old_misses = (values > old_scale - old_scale * m.LSB) | (values < -old_scale)
    rows = values[:, None]
    quantized, scale = kernels.pow2_q115(rows, -1)

    # Independent exponent selection in binary64, exact for these FP32 inputs.
    expected = []
    for value in values.tolist():
        step_scale = math.ldexp(1., math.frexp(abs(value))[1] - 1)
        while not -step_scale <= value <= step_scale * (1 - m.LSB):
            step_scale *= 2
        expected.append(step_scale)
    check(len(values) == 444 and old_misses.any(), "endpoint coverage")
    expected = torch.tensor(expected)
    check(torch.equal(scale.flatten(), expected), "endpoint scale")
    # Mirror the Triton bitcast and compare it with the independent exponent oracle.
    bits = values.abs().clamp_min(1e-30).view(torch.int32)
    dyadic = ((bits + 0x007fffff) & 0x7f800000).view(torch.float32)
    outside = (values > dyadic - dyadic * m.LSB) | (values < -dyadic)
    check(torch.equal(torch.where(outside, 2 * dyadic, dyadic), expected), "Triton endpoint scale")
    check(((rows >= -scale) & (rows <= scale * (1 - m.LSB))).all(), "endpoint range")
    check(((rows - quantized).abs() <= scale * m.LSB / 2).all(), "endpoint rounding")
    return dict(cases=len(values), old_misses=old_misses.sum().item(), corrected_misses=0)


def exact_checks():
    import ast
    import exact_rational as exact

    oracle = exact.Oracle()
    exact.verify_all(oracle)
    source = (ROOT / "exact_rational.py").read_text()
    tree = ast.parse(source)
    check(not any(isinstance(n, ast.Assert) or
                  (isinstance(n, ast.Constant) and isinstance(n.value, float))
                  for n in ast.walk(tree)), "exact oracle contains inexact values or bare assertions")
    mutations = (
        ("az_mag = rho_scale * x0 * gamma_h", "az_mag = q(0)"),
        ("recip_f32 = round_fp32_pos(q(32768, 32767))", "recip_f32 = q(32768, 32767)"),
        ("surv_sparse = q(2047, 2048) ** 960", "surv_sparse = q(127, 128) ** 960"),
        ("n32_quantum = q(1, 32)", "n32_quantum = q(1, 64)"),
        ("speedup = q(21124888, 265088)", "speedup = q(1)"),
        ("Q_exit = [[I3[i][j] + q(1, 2)", "Q_exit = [[I3[i][j] + q(1, 3)"),
    )
    check(len(oracle.checks) == len(mutations) == 6, "exact coverage")
    for (before, after), witness in zip(mutations, oracle.checks):
        check(source.count(before) == 1, "mutation must change one expression")
        scope = {}
        exec(compile(source.replace(before, after), "<exact oracle mutation>", "exec"), scope)
        try:
            scope["verify_all"](scope["Oracle"]())
        except RuntimeError as error:
            check(str(error).startswith(f"CHECK FAILED: {witness['name']} "), str(error))
        else:
            raise RuntimeError(f"Undetected mutation in {witness['name']}")
    return dict(theorems=len(oracle.checks), mutants_killed=len(mutations), witnesses=oracle.checks)


if __name__ == "__main__":
    check(len(sys.argv) == 1, "This entry point runs CPU checks only")
    print(json.dumps(dict(numerical=cpu(), endpoints=endpoint_cpu(), exact=exact_checks()),
                     sort_keys=True))
