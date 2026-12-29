"""Causal 8-byte contexts. Trainable state occupies a single FP32 vector."""
import math
import time
import torch
from torch.nn import functional as F

DEVICE = 'cuda:0'
STAGES = (48, 64, 96)
BATCH = 2048
PEAK = 0.003
RHO = 0.35


def views(vec, c):
    d = c * 4
    return tuple(t.view(a, b) for t, (a, b) in zip(
        vec.split((8192, d * 256, d * d, 256 * d)),
        ((256, 32), (d, 256), (d, d), (256, d))))


def initialize(c):
    d = c * 4
    w = torch.empty(8192 + d * 512 + d * d, device=DEVICE)
    for t, scale in zip(views(w, c), (0.5, 1/16, 0.55 / math.sqrt(d), 1/math.sqrt(d))):
        t.normal_(std=scale)
    return w


def embed(dst, c, src, old_c):
    for b, a in zip(views(dst, c), views(src, old_c)):
        b[:a.shape[0], :a.shape[1]] = a


def constants(c):
    p = torch.tensor([0., 0., 0., 1.], device=DEVICE)
    rows, coeffs, idx = [], [], []
    prev = 0
    for i, j in enumerate(STAGES):
        if j > c:
            break
        rows.append([float(k < j) for k in range(c)])
        coeffs.append([0.6 * c / j, 0.4 * c / j])
        idx += [i] * (j - prev)
        prev = j
    return (p, torch.tensor(rows, device=DEVICE).T.contiguous(),
            torch.tensor(coeffs, device=DEVICE), torch.tensor(idx, device=DEVICE))


def dynamics(w, c, const, context, evaluate=False):
    p, masks, gain, idx = const
    emb, inp, cross, out = views(w, c)
    n = context.shape[0]
    field = F.linear(F.embedding(context, emb).reshape(n, -1), inp)
    zero = torch.zeros_like(field).view(n, c, 4)

    def advance(x, v):
        stats = torch.stack((x.square().sum(-1), v.square().sum(-1)), 1)
        pulses = (((stats @ masks) / c) * gain.T).sum(1).sub(0.1).sigmoid()
        beta = pulses.index_select(1, idx).unsqueeze(-1)
        q = (field + F.linear(x.flatten(1), cross)).tanh().view(n, c, 4)
        new = F.normalize(p + 0.20*x + beta*q, dim=-1) - p
        return new, new - x

    x, v = zero, zero
    for _ in range(3):
        x, v = advance(x, v)
    logits = F.linear(x.flatten(1), out)
    eq = v.square().sum(-1).mean()
    if not evaluate:
        return logits, eq, x
    kick = F.normalize(x + p + 0.1 * p.roll(1), dim=-1) - p
    vk = v
    start = (kick - x).square().mean()
    for _ in range(3):
        x, v = advance(x, v)
        kick, vk = advance(kick, vk)
    return logits, eq, F.linear(x.flatten(1), out), (kick - x).square().mean(), start


@torch.no_grad()
def expand(model, next_c, probe):
    old_c, w, m, v, age, _, base, grad = model
    d = old_c * 4
    c = next_c
    ww = initialize(c)
    _, inp, cross, out = views(ww, c)
    cross[:d, d:] = 0
    out[:, d:] = 0
    embed(ww, c, w, old_c)
    cc = constants(c)
    inactive = ww.clone()
    _, wi, xo, _ = views(inactive, c)
    wi[d:] *= 0.001
    xo[d:] *= 0.001
    old_loss = F.cross_entropy(dynamics(w, old_c, base, probe[:, :8])[0], probe[:, 8])
    inherited = torch.zeros_like(ww)
    embed(inherited, c, torch.ones_like(w), old_c)
    fresh = 1 - inherited

    def diagnose(params):
        with torch.enable_grad():
            params.requires_grad_(True)
            logits, _, x = dynamics(params, c, cc, probe[:, :8])
            ce = F.cross_entropy(logits, probe[:, 8])
            dg, = torch.autograd.grad(ce, params)
        return ce.item(), ((x + cc[0]).norm(dim=-1)-1).abs().max().item(), (dg*fresh).norm().item()

    a, norm, grad_a = diagnose(ww)
    _, _, grad_p = diagnose(inactive)
    energy = torch.stack([g.square().sum() for g in views(grad, old_c)]) * 100
    stiffness = torch.special.i1e(energy) / torch.special.i0e(energy)
    damp = torch.zeros_like(ww)
    for dest, origin, k in zip(views(damp, c), views(w, old_c), stiffness):
        dest[:origin.shape[0], :origin.shape[1]] = 1 / (1 + RHO*k)
    diag = dict(old=old_c, new=c, shock_bpb=abs(a-old_loss.item())/math.log(2),
                norm_error=norm, active_grad=grad_a, passive_grad=grad_p,
                stiffness=stiffness.tolist())
    states = []
    for src in (m, v, age):
        dest = torch.zeros_like(ww)
        embed(dest, c, src, old_c)
        states.append(dest)
    return (c, ww, *states, (fresh, damp), cc, None), diag


@torch.no_grad()
def evaluate(w, c, cc, valid):
    nll, double, ood, residuals, kicks, initial = [], [], [], [], [], []
    for chunk in valid.split(BATCH):
        logits, eq, l2, k, i = dynamics(w, c, cc, chunk[:, :8], True)
        nll.append(F.cross_entropy(logits, chunk[:, 8], reduction='none'))
        double.append(F.cross_entropy(l2, chunk[:, 8], reduction='none'))
        corrupted = chunk[:, :8].clone()
        corrupted[:, 5:8] = corrupted[:, 5:8].flip(1)
        ood.append(F.cross_entropy(dynamics(w, c, cc, corrupted)[0], chunk[:, 8], reduction='none'))
        residuals.append(eq)
        kicks.append(k)
        initial.append(i)
    nll, double = torch.cat(nll), torch.cat(double)
    clean = nll.view(-1, 64).mean(1)
    anomaly = torch.cat(ood).view(-1, 64).mean(1)
    delta = anomaly[:, None] - clean
    return dict(bpb=nll.mean().item()/math.log(2), bpb2=double.mean().item()/math.log(2),
                drift_bpb=abs((double.mean()-nll.mean()).item())/math.log(2),
                fp=torch.stack(residuals).mean().sqrt().item(),
                auroc=((delta > 0).float() + .5*(delta == 0)).mean().item(),
                kick_ratio=(torch.stack(kicks).sum()/torch.stack(initial).sum()).sqrt().item())


def run(seed, arm, seconds, meter, corpus):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 9090)
    raw = torch.frombuffer(bytearray(corpus), dtype=torch.uint8).to(device=DEVICE, dtype=torch.long)
    train = raw[:2000000].unfold(0, 9, 1)
    valid = raw[2100000:2612000].view(512, 1000)[:, :72].contiguous().unfold(1, 9, 1).reshape(-1, 9)
    c = 96 if arm == 0 else 48
    w = initialize(c).requires_grad_()
    cc = constants(c)
    m, v, age = (torch.zeros_like(w) for _ in range(3))
    masks = grad = None
    warm = train[:BATCH].contiguous()
    logits, eq, _ = dynamics(w, c, cc, warm[:, :8])
    (F.cross_entropy(logits, warm[:, 8]) + .05*eq).backward()
    w.grad = None
    del logits, eq, _
    steps = 0
    events = []
    budget = [0., 0., 0.]
    phase_steps = [0, 0, 0]
    birth = 0.
    start = meter.start()
    while True:
        u = (time.perf_counter() - start) / seconds
        if u >= 1:
            break
        if c < 96 and u >= (0.30 if c == 48 else 0.55):
            state, e = expand((c, w, m, v, age, masks, cc, grad),
                              64 if c == 48 else 96, warm[:512])
            c, w, m, v, age, masks, cc, grad = state
            birth = (time.perf_counter() - start) / seconds
            e.update(step=steps, fraction=birth)
            events.append(e)
            u = birth
        stage = STAGES.index(c)
        global_lr = PEAK * .5 * (1 + math.cos(math.pi*u))
        new_lr = global_lr
        old_lr = 0. if arm == 1 else global_lr
        if arm == 3 and events:
            new_lr = PEAK*math.cos(math.pi*.5*(u-birth)/(1-birth))
            old_lr = PEAK*0.35
        lam = 1.2 if arm in (2, 3) and events and u-birth < .08 else .05
        batch = train.index_select(0, torch.randint(len(train), (BATCH,), device=DEVICE, generator=gen))
        logits, eq, _ = dynamics(w, c, cc, batch[:, :8])
        loss = F.cross_entropy(logits, batch[:, 8]) + lam*eq
        loss.backward()
        with torch.no_grad():
            grad = w.grad
            m.lerp_(grad, 0.1)
            v.mul_(.99).addcmul_(grad, grad, value=.01)
            age.add_(1)
            delta = (m / (1 - torch.pow(.9, age))) / ((v / (1 - torch.pow(.99, age))).sqrt() + 1e-8)
            rate = new_lr if masks is None else new_lr*masks[0] + old_lr*masks[1]
            w.sub_((delta + .01*w)*rate)
            w.grad = None
        steps += 1
        budget[stage] += new_lr
        phase_steps[stage] += 1
        torch.cuda.synchronize()
    elapsed = meter.stop()
    if c != 96 or steps < 50:
        raise RuntimeError('byte model training incomplete')
    return dict(steps=steps, tokens=steps*BATCH, train_seconds=elapsed, births=events,
                fresh_lr_sums=budget, phase_steps=phase_steps, **evaluate(w, c, cc, valid))
