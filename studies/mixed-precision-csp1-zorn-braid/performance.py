"""Synchronized model measurements. Resolve composition only on common work."""
import copy
import math
import statistics
import torch
from torch import nn
import torch.nn.functional as F

from braid import (ADJ, DIAG, ROPE, MIX, FULL, RANK, RANKQ, RQ, relative)
from projections import RankLinear, PackedLinear
from scan import prefill, step
from data import require
from runtime import now, windows, rates
from training import forward_backward, finite_model

DECODE = (ROPE, RQ, DIAG, ADJ, MIX, FULL, 'rank_expanded', RANKQ)
CONTEXT = (256, 1024, 2048)
WIDE = (ROPE, RQ, ADJ, FULL)


def pairs(run, calls):
    times = {key:[] for key in calls}
    if run.gpu:
        names = list(calls)
        for i in range(-3, 21):
            n = i % len(names)
            for key in names[n:]+names[:n]:
                run.sync()
                start = now()
                value = calls[key]()
                run.sync()
                elapsed = (now()-start)*1e6
                del value
                if i >= 0:
                    times[key].append(elapsed)
            run.check()
    return times


def comparison(times, base, new):
    paired = [a/b for a,b in zip(times[base], times[new], strict=True)]
    return (dict(median=statistics.median(paired), wins=sum(x>1 for x in paired),
                 ratios=paired) if paired else None)


def measured(run, calls, units):
    times = pairs(run, calls)
    records = windows(run, calls, units)
    return dict(wall_us=times, tokens_per_call=units, windows=records, rates=rates(records))


def composition(r, main):
    """Multiplicative identity on the same denominator, plus a 2x2 interaction."""
    out = {}
    for metric in ('tok_s', 'tok_j'):
        rope, dense, q, rq = (r[k][metric] for k in (ROPE, ADJ, main, RQ))
        out[metric] = dict(core=dense/rope, incremental=q/dense, joint=q/rope,
                           rope_all_q=rq/rope, full_factorial_interaction=(r[FULL][metric]/dense)/(rq/rope))
        require(math.isclose((dense/rope)*(q/dense), q/rope, rel_tol=1.e-12), 'ratio identity')
    return out


def greedy(model, initial):
    logits, cache, _ = initial
    return step(model, logits.argmax(-1, keepdim=True), cache)


@torch.no_grad()
def decode(run, models, val, wide=False):
    result = {}
    for n in CONTEXT:
        prompt = val[:1, :n].contiguous()
        initial = {name:prefill(model, prompt) for name, model in models.items()}
        probes = {}
        for name, model in models.items():
            logits, cache, _ = initial[name]
            first = logits.argmax(-1, keepdim=True)
            continuation = torch.cat([prompt, first], dim=1)
            new, after, stats = greedy(model, initial[name])
            truth = prefill(model, continuation)[0]
            error = relative(new, truth)
            require(after.n == n+1 and error < .025, (name, n, 'one-step cache mismatch', error))
            generated = [first]
            state = (new, after, stats)
            for _ in range(7):
                generated.append(state[0].argmax(-1, keepdim=True))
                state = greedy(model, state)
            require(bool(torch.isfinite(state[0]).all()) and state[1].n == n+8, 'decode chain')
            probes[name] = dict(cache_bytes=cache.nbytes(), step_vs_reprefill_rel=error,
                                generated=torch.cat(generated, -1).flatten().tolist(),
                                first_step_p=None if stats is None else float(stats['p'].item()))
        row = result[str(n)] = dict(probes=probes)
        calls = {
            'prefill': {key: (lambda m=m: prefill(m, prompt)) for key,m in models.items()},
            'cached': {key: (lambda m=m, i=initial[key]: greedy(m, i)) for key,m in models.items()},
            'combined': {key: (lambda m=m: greedy(m, prefill(m, prompt))) for key,m in models.items()}}
        if wide:
            del calls['prefill']
        for kind, fns in calls.items():
            units = {'prefill':n, 'cached':1, 'combined':n+1}[kind]
            r = row[kind] = measured(run, fns, units)
            arms = (FULL,) if wide else (MIX, FULL, RANKQ)
            r['paired'] = {arm:{ref:comparison(r['wall_us'], ref, arm) for ref in
                                 (ROPE, ADJ) + (('rank_expanded',) if arm == RANKQ else ())}
                           for arm in arms}
            r['composition'] = {arm:composition(r['rates'], arm) for arm in arms} if run.gpu else {}
        run.check()
    return result


class SquareProbe(nn.Module):
    """Common synthetic residual after the mixer. Only the square map changes backend."""
    def __init__(self, width, device):
        super().__init__()
        self.up = nn.Linear(64, width, bias=False).to(device)
        self.down = nn.Linear(width, 64, bias=False).to(device)
        self.square = PackedLinear.from_rank(RankLinear(width, width).to(device))
        self.register_buffer('dr', self.square.expanded_rotated())
        self.direct = False

    def forward(self, y):
        x = F.silu(self.up(y))
        if not self.direct and x.is_cuda and x.numel()//x.shape[-1] == 1:
            z = F.linear(self.square.rotated_input(x), self.dr).float()
        else:
            z = self.square(x)
        return y + self.down(z)


@torch.no_grad()
def wide_task(run, models, val):
    torch.random.default_generator.manual_seed(40409)
    width = 4096 if run.gpu else 512
    variants = {}
    for base, quantized in ((ADJ, FULL), (ROPE, RQ)):
        torch.random.default_generator.manual_seed(40409)
        original = copy.deepcopy(models[base])
        for block in original.blocks:
            holder = block if base == ADJ else block.attention
            holder.out = nn.Sequential(holder.out, SquareProbe(width, run.device))
        packed = copy.deepcopy(original)
        for layer in packed.modules():
            if isinstance(layer, SquareProbe):
                layer.direct = True
                layer.dr = None
        variants[base], variants[quantized] = original, packed
    grid = decode(run, variants, val, wide=True)
    return dict(width=width, grid=grid)


def train_task(run, models, train):
    data = train[:8].long().to(run.device)
    x, y = data[:, :-1].contiguous(), data[:, 1:].contiguous()
    require(x.numel() == 1024, 'm=1024 required')
    calls = {}
    for key in (ADJ, RANK, ROPE):
        model = models[key]
        loss = forward_backward(model, x, y)
        require(math.isfinite(loss.item()), 'invalid training loss')
        finite_model(model)
        calls[key] = lambda m=model: forward_backward(m, x, y)
    r = measured(run, calls, x.numel())
    r['rank_vs_free'] = comparison(r['wall_us'], ADJ, RANK)
    for key in calls:
        finite_model(models[key])
        models[key].zero_grad(set_to_none=True)
    return r


@torch.no_grad()
def cached_quality(run, models, val):
    """Same held-out real suffixes for actual packed M=16 or singleton CPU reference."""
    rows = {}
    length = 32 if run.gpu else 3
    for n in CONTEXT:
        # Hold the final suffix back from the context even at the 2049-byte boundary.
        stream = val[:16 if run.gpu else 1, :n+1]
        start = n-length
        scores = {}
        for arm in (ADJ, MIX, FULL, ROPE, RQ, 'rank_expanded', RANKQ):
            model = models[arm]
            _, cache, _ = prefill(model, stream[:,:start])
            out = []
            for i in range(start,n):
                logits, cache, stats = step(model, stream[:,i:i+1], cache)
                out.append(logits)
            x = torch.stack(out, 1)
            loss = F.cross_entropy(x.flatten(0,1), stream[:,start+1:].reshape(-1))/math.log(2)
            scores[arm] = float(loss.item())
            require(math.isfinite(scores[arm]) and cache.n == n, 'invalid cached score')
            run.check()
        rows[str(n)] = dict(batch=len(stream), steps=length, bpb=scores)
    return rows
