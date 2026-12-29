"""Paired Door 30 throughput, byte prediction and prefix curriculum trials."""
import math

import torch
import torch.nn.functional as F

from door30_data import require
from door30_models import fresh

LM_SEEDS, WORD_SEEDS = (2303, 2311, 2333), (811, 823, 827)
CURRICULUM = ((4, 64), (8, 48), (16, 32), (32, 32), (64, 16), (256, 16))


def rotate(arms, i):
    k = i % len(arms)
    return arms[k:] + arms[:k]


def forward_backward(model, ids, targets):
    model.zero_grad(set_to_none=True)
    logits = model(ids)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    loss.backward()
    return loss.detach()


def finite_model(model):
    params = list(model.parameters())
    grads = [p.grad for p in params if p.requires_grad]
    require(grads and all(g is not None for g in grads), 'missing gradient')
    values = torch.cat([p.detach().flatten() for p in params + grads])
    require(bool(torch.isfinite(values).all()), 'nonfinite parameters or gradients')


def fit(run, arm, seed, stages, group=False, model=None, terminal=False):
    """Keep one model, AdamW state and cosine schedule across all lengths."""
    if model is None:
        model = fresh(arm, seed, run.device, group)
    peak, wd, beta2 = (.004, 0., .999) if group else (.003, .01, .95)
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=wd, betas=(.9, beta2),
                            fused=run.gpu)
    steps = sum(len(x) for x, _ in stages)
    receipts = []
    offset = 0
    for x, y in stages:
        history = []
        for i, (ids, labels) in enumerate(zip(x, y, strict=True)):
            lr = peak*.5*(1 + math.cos(math.pi*(offset+i)/steps))
            opt.param_groups[0]['lr'] = lr
            if terminal:
                model.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(ids)[:, -1], labels)
                loss.backward()
                loss = loss.detach()
            else:
                loss = forward_backward(model, ids, labels)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            history.append(torch.stack((loss, norm.detach())))
            if i % 16 == 0:
                run.check()
        finite_model(model)
        hist = torch.stack(history).cpu()
        require(bool(torch.isfinite(hist).all()), 'nonfinite loss or gradient')
        length, batch = x.size(2), x.size(1)
        tokens = length*batch*len(x)
        receipts.append(dict(length=length, steps=len(x), batch=batch, tokens=tokens,
                             first_loss_nats=hist[0, 0].item(), last_loss_nats=hist[-1, 0].item(),
                             max_grad_norm=hist[:, 1].max().item()))
        offset += len(x)
        run.tokens += tokens
        run.check()
    model.zero_grad(set_to_none=True)
    return model.eval(), dict(steps=steps, batch=receipts[0]['batch'], stages=receipts,
                              tokens=sum(r['tokens'] for r in receipts))


@torch.no_grad()
def bpb(run, model, val, n):
    # Identical target bytes per article at every independent context reset length.
    x, y = val[:, :1024].reshape(-1, n), val[:, 1:1025].reshape(-1, n)
    total = torch.zeros((), dtype=torch.float64, device=run.device)
    for a, b in zip(x.split(8192//n), y.split(8192//n), strict=True):
        total += F.cross_entropy(model(a).flatten(0, 1), b.flatten(), reduction='sum').double()
    run.tokens += x.numel()
    score = total.item() / (x.numel()*math.log(2))
    require(math.isfinite(score), 'nonfinite bpb')
    run.check()
    return score


@torch.no_grad()
def score_words(run, model, x, null, labels):
    def hits(inputs):
        logits = torch.cat([model(batch) for batch in inputs.split(16384//x.size(1))])
        require(bool(torch.isfinite(logits).all()), 'nonfinite group output')
        run.check()
        return int((logits.argmax(1) == labels).sum())
    correct, other = hits(x), hits(null)
    run.tokens += 2*len(labels)*x.size(1)
    return dict(examples=len(labels), correct=correct, null_correct=other,
                accuracy=correct/len(labels), null_accuracy=other/len(labels))


