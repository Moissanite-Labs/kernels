"""Paired throughput, byte prediction and prefix curriculum trials."""
import math

import torch
import torch.nn.functional as F

from data import lm_stream, require
from groups import S4Words, TetraWords, NTEST
from meter import ALLOC_LIMIT, energy, now
from models import ADJ, ARMS, DIAG, NO_ADJ, NO_BETA, OPEN, ROPE, fresh

LM_SEEDS, WORD_SEEDS = (2303, 2311, 2333), (811, 823, 827)
LM_ARMS = (*ARMS, NO_BETA)
GROUPS = ('S4', '2T')
EVAL, LONG = (128, 512, 1024), (256, 1024)
LM_STEPS, SPEED_LENGTH = 192, 2048
CURRICULUM = ((4, 64), (8, 48), (16, 32), (32, 32), (64, 16), (256, 16))


def group_arms(group):
    require(group in GROUPS, 'unknown group')
    return (*ARMS, NO_ADJ) if group == 'S4' else ARMS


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


def measure(run, arm, sample):
    """Synchronized byte forward, CE and backward with resident inputs."""
    model = fresh(arm, LM_SEEDS[0], run.device)
    x, y = sample[:, :-1].contiguous(), sample[:, 1:].contiguous()
    loss = forward_backward(model, x, y)
    require(bool(torch.isfinite(loss)), 'nonfinite speed loss')
    finite_model(model)
    if not run.gpu:
        return dict(tokens=x.numel(), iterations=1, loss_nats=loss.item(), tok_s=None,
                    nvml_avg_power_w=None, energy_j_per_tok=None, energy_tok_per_j=None,
                    energy_wh_run=None, wall_s=None, peak_allocated_bytes=None, power_samples=0)
    run.sync()
    run.check()
    torch.cuda.reset_peak_memory_stats()
    warm = now()
    while now()-warm < .5:
        for _ in range(4):
            forward_backward(model, x, y)
        run.sync()
        run.check()
    loops = 0
    start = now()-run.start
    while True:
        for _ in range(4):
            last = forward_backward(model, x, y)
        run.sync()
        loops += 4
        end = now()-run.start
        if end-start >= 1.5:
            break
    require(bool(torch.isfinite(last)), 'nonfinite timing loss')
    finite_model(model)
    tokens = loops*x.numel()
    run.check()
    run.tokens += tokens
    return dict(**energy(run.meter.samples.copy(), start, end, tokens), iterations=loops,
                tok_s=tokens/(end-start), loss_nats=last.item(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


def speed_task(run, val):
    sample = val[:8 if run.gpu else 1, :SPEED_LENGTH+1]
    return {str(SPEED_LENGTH): {arm: measure(run, arm, sample) for arm in ARMS}}


def speed_ratios(speed):
    return {n: {metric: cells[ADJ][metric]/cells[ROPE][metric]
                for metric in ('tok_s', 'energy_tok_per_j')} for n, cells in speed.items()}


def fit(run, arm, seed, stages, group=False):
    """Keep one model, AdamW state and cosine schedule across all lengths."""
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


def lm_task(run, train, val):
    result = {}
    if not run.gpu:
        val = val[:2]
    for i, seed in enumerate(LM_SEEDS):
        batches = lm_stream(train, seed+10000, LM_STEPS if run.gpu else 2,
                            16 if run.gpu else 2).to(run.device)
        stages = [(batches[:, :, :-1], batches[:, :, 1:])]
        cells = result[str(seed)] = {}
        for arm in rotate(LM_ARMS, 2*i):
            model, hist = fit(run, arm, seed, stages)
            cells[arm] = dict(train=hist, validation_bytes=len(val)*1024,
                              bpb={str(n): bpb(run, model, val, n) for n in EVAL})
            del model
    return result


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


def group_task(run, group):
    arms = group_arms(group)
    words = S4Words() if group == 'S4' else TetraWords()
    result = {}
    for i, seed in enumerate(WORD_SEEDS):
        stages = [words.train(seed+10000+100*j, steps if run.gpu else 1, length,
                              64 if run.gpu else 2, run.device)
                  for j, (length, steps) in enumerate(CURRICULUM)]
        tests = {n: words.test(seed+20000+10*n, n, run.device) for n in LONG}
        if not run.gpu:
            tests = {n: tuple(t[:4] for t in data) for n, data in tests.items()}
        cells = result[str(seed)] = {}
        for arm in rotate(arms, 2*i+1):
            model, hist = fit(run, arm, seed, stages, group)
            cells[arm] = dict(train=hist, scores={str(n): score_words(run, model, *tests[n])
                                                 for n in LONG})
            del model
    return result


def check_train(receipt, budget, batch):
    require(receipt['steps'] == sum(k for _, k in budget) and receipt['batch'] == batch
            and receipt['tokens'] == sum(n*k*batch for n, k in budget), 'training budget')
    for row, (n, k) in zip(receipt['stages'], budget, strict=True):
        require((row['length'], row['steps'], row['batch'], row['tokens']) ==
                (n, k, batch, n*k*batch), 'stage budget')
        require(all(0 <= row[key] < math.inf
                    for key in ('first_loss_nats', 'last_loss_nats', 'max_grad_norm')),
                'invalid training statistics')


def check_grid(d, gpu):
    require(set(d['speed']) == {str(SPEED_LENGTH)}, 'missing speed length')
    speed = d['speed'][str(SPEED_LENGTH)]
    require(set(speed) == set(ARMS), 'missing speed arm')
    for row in speed.values():
        require(row['iterations'] >= 1 and row['tokens'] ==
                row['iterations'] * SPEED_LENGTH * (8 if gpu else 1), 'token count')
        require(0 <= row['loss_nats'] < math.inf, 'invalid speed loss')
        if gpu:
            require(row['wall_s'] >= 1.5 and row['tok_s'] == row['tokens']/row['wall_s']
                    and 0 < row['peak_allocated_bytes'] <= ALLOC_LIMIT, 'invalid speed window')
            replay = energy(d['resources']['raw_s_w_bytes'], row['start_s'], row['end_s'],
                            row['tokens'])
            require(all(row[k] == v for k, v in replay.items()), 'energy replay mismatch')
        else:
            require(row['tok_s'] is None and row['energy_tok_per_j'] is None, 'unexpected CPU rate')
    require(set(d['lm']) == set(map(str, LM_SEEDS)), 'missing LM seed')
    for cells in d['lm'].values():
        require(set(cells) == set(LM_ARMS), 'missing LM arm')
        for row in cells.values():
            check_train(row['train'], [(128, LM_STEPS if gpu else 2)], 16 if gpu else 2)
            require(row['validation_bytes'] == (60 if gpu else 2)*1024, 'LM validation budget')
            require(set(row['bpb']) == set(map(str, EVAL)) and
                    all(0 < x < math.inf for x in row['bpb'].values()), 'LM scores')
    require(set(d['groups']) == set(GROUPS), 'missing group')
    budget = [(n, k if gpu else 1) for n, k in CURRICULUM]
    for group, seeds in d['groups'].items():
        require(set(seeds) == set(map(str, WORD_SEEDS)), 'missing group seed')
        for cells in seeds.values():
            require(set(cells) == set(group_arms(group)), 'missing group arm')
            for row in cells.values():
                check_train(row['train'], budget, 64 if gpu else 2)
                require(set(row['scores']) == set(map(str, LONG)), 'missing group length')
                for v in row['scores'].values():
                    require(v['examples'] == (NTEST if gpu else 4), 'group count')
                    for key in ('', 'null_'):
                        count = v[key+'correct']
                        require(type(count) is int and
                                0 <= v[key+'accuracy'] == count/v['examples'] <= 1,
                                'group scores')


def comparisons(d):
    """Use the preregistered main arm in every cell. No cross-seed averaging."""
    lm, groups = {}, {}
    kg3 = kg4 = beta_loss = adj_loss = True
    for seed in map(str, LM_SEEDS):
        scores = {arm: row['bpb'] for arm, row in d['lm'][seed].items()}
        end = {arm: row['1024'] for arm, row in scores.items()}
        drift = {arm: max(0., end[arm]-row['128']) for arm, row in scores.items()}
        ref = drift[OPEN]
        cut = ref > 0 and drift[ADJ] <= .5*ref
        close = end[ADJ] <= end[DIAG]+.02
        worse = end[NO_BETA] >= end[ADJ]+.02
        lm[seed] = dict(positive_drift_bpb=drift, drift_cut_fraction=1-drift[ADJ]/ref if ref else None,
                        adj_minus_diag_1024=end[ADJ]-end[DIAG],
                        adj_minus_open_1024=end[ADJ]-end[OPEN], kg3=cut and close,
                        no_beta_minus_adj_1024=end[NO_BETA]-end[ADJ],
                        no_beta_minus_adj_drift=drift[NO_BETA]-drift[ADJ], beta_loss=worse)
        kg3 &= cut and close
        beta_loss &= worse
    for group in GROUPS:
        by_seed = groups[group] = {}
        for seed in map(str, WORD_SEEDS):
            by_length = by_seed[seed] = {}
            cells = d['groups'][group][seed]
            for n in LONG:
                scores = {arm: row['scores'][str(n)] for arm, row in cells.items()}
                main = scores[ADJ]
                total = main['examples']
                margins = {k: main['correct']-scores[k]['correct'] for k in (DIAG, ROPE)}
                # Compare integer hit counts to preserve exact threshold equalities.
                ok = (100*main['correct'] >= (90 if n == 256 else 75)*total
                      and 10*main['null_correct'] <= total and 2*min(margins.values()) >= total)
                row = by_length[str(n)] = dict(kg4=ok,
                    adj_margin_pp={k: 100*v/total for k, v in margins.items()})
                kg4 &= ok
                if group == 'S4':
                    delta = main['correct']-scores[NO_ADJ]['correct']
                    row['adj_minus_no_adj_pp'] = 100*delta/total
                    if n == 1024:
                        row['adj_loss'] = 5*delta >= total
                        adj_loss &= row['adj_loss']
    details = dict(lm=lm, groups=groups, no_adj_loss_all_seeds=adj_loss,
                   no_beta_loss_all_seeds=beta_loss)
    return details, (kg3, kg4, adj_loss or beta_loss)
