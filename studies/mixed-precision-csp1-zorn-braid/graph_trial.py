"""Matched controls. Labels enter training and scoring, never the router."""
from hashlib import sha256
from random import Random
from statistics import median

import torch
from data import require
from braid import ADJ, DIAG, ROPE, MIX, ONLY, BASES, convert, structured, RANK, RANKQ
from training import fit
from graph_cases import cases, KINDS
from routing import read_prefixes, online, commit
from runtime import windows, rates

GRAPH_L = (256, 1024, 2048, 4096)
RG = 'Control_RoPE_Plus_GraphSidecar'
KG = 'Kalman_Plus_GraphSidecar'
QG = 'Kalman_FFN_Output_Q_Plus_GraphSidecar'
TG = 'Kalman_rank_to_zorn_q_Plus_GraphSidecar'
SIGNAL = {ROPE:'entropy', DIAG:'entropy', ADJ:'nis', MIX:'nis', RANKQ:'nis'}
GRAPH_ARMS = {ROPE:RG, ADJ:KG, MIX:QG, DIAG:'Diag_Plus_GraphSidecar', RANKQ:TG}


def shuffled(seed, n, pairs):
    samples = cases(seed, n, pairs)
    Random(91+seed+n).shuffle(samples)
    return samples


def training(run):
    steps, batch = (100, 14) if run.gpu else (2, 14)
    samples = shuffled(401001, 128, steps)
    ids = torch.tensor([list(c.tokens) for c in samples], dtype=torch.long)
    labels = torch.tensor([c.label for c in samples])
    stages = [(ids.view(steps,batch,128).to(run.device), labels.view(steps,batch).to(run.device))]
    models, rows = {}, {}
    for name in BASES:
        models[name], rows[name] = fit(run, name, 4011, stages, terminal=True)
    models[MIX], rows[MIX] = convert(models[ADJ], MIX)
    rank, rows[RANK] = fit(run, RANK, 4011, stages, terminal=True,
                           model=structured(4011, run.device))
    models[RANKQ], rows[RANKQ] = convert(rank, RANKQ)
    return models, rows, {c.tokens for c in samples}


def stats(answer, labels, kinds):
    correct = [a == b for a,b in zip(answer['answers'], labels, strict=True)]
    return dict(**answer, correct=sum(correct), accuracy=sum(correct)/len(labels),
                by_kind={k:sum(v for v,t in zip(correct,kinds,strict=True) if t == k)
                         for k in KINDS})


def budget(prefixes, neural, scores):
    # Cross-example ordering is a diagnostic with a fixed batch quota, never the online policy.
    order = sorted(range(len(scores)), key=lambda i:-scores[i])
    take = set(order[:len(order)//2])
    return commit(prefixes, neural, [i in take for i in range(len(order))])


def assess(prefixes, neural, signal, threshold, labels, kinds):
    scores = [v[signal] for v in neural]
    select = [s >= threshold for s in scores]
    strict = commit(prefixes, neural, select, verify=True)
    routed = commit(prefixes, neural, select)
    random = list(range(len(scores)))
    Random(405003).shuffle(random)
    plans = {key:[v[key] for v in neural] for key in ('entropy', 'nis', 'p') if key in neural[0]}
    plans.update(random=random, reversed_signal=[-v for v in scores])
    row = dict(raw=neural, signal=signal, threshold=threshold,
               plain=stats(commit(prefixes, neural, [False]*len(scores)), labels, kinds),
               strict=stats(strict, labels, kinds), online=stats(routed, labels, kinds),
               budget={k:stats(budget(prefixes, neural, v), labels, kinds) for k,v in plans.items()})
    require(row['strict']['correct'] == row['strict']['calls'] == len(labels), 'oracle disagreement')
    row['rescued'] = row['online']['correct']-row['plain']['correct']
    row['unverified_errors'] = row['strict']['corrections']
    require(row['unverified_errors'] == len(labels)-row['online']['correct'], 'verification gap')
    return row


def graph_task(run):
    models, training_rows, seen = training(run)
    calibration = [v.tokens for v in shuffled(402001, 256, 5)]
    require(not seen.intersection(calibration), 'calibration overlap')
    seen.update(calibration)
    signals = {k:[v[SIGNAL[k]] for v in read_prefixes(m, calibration)] for k,m in models.items()}
    cut = {k:median(v) for k,v in signals.items()}
    result = {}
    for n in GRAPH_L:
        cases_n = shuffled(403001, n, 5 if run.gpu else 1)
        prompts = [v.tokens for v in cases_n]
        require(len(set(prompts)) == len(prompts) and not seen.intersection(prompts), 'prefix split')
        seen.update(prompts)
        labels = [v.label for v in cases_n]
        kinds = [v.kind for v in cases_n]
        rows = {}
        for arm, model in models.items():
            neural = read_prefixes(model, prompts)
            row = assess(prompts, neural, SIGNAL[arm], cut[arm], labels, kinds)
            rows[GRAPH_ARMS[arm]] = row
            rows[ONLY if arm == ADJ else arm] = row['plain']
            run.check()
        # Replay the identical 14 requests in all windows, including host-side parse and transfers.
        subset = prompts[:14]
        calls = {GRAPH_ARMS[k]:(lambda k=k: online(models[k], subset, SIGNAL[k], cut[k]))
                 for k in (ROPE, ADJ, MIX, RANKQ)}
        for k in (ROPE, ADJ, MIX, RANKQ):
            calls[GRAPH_ARMS[k]+'_strict'] = lambda k=k: online(models[k], subset, SIGNAL[k], cut[k], True)
        for name, fn in (calls.items() if run.gpu or n == 256 else []):
            strict = name.endswith('_strict')
            reference = rows[name.removesuffix('_strict')]['strict' if strict else 'online']
            check = fn()
            require(check['answers'] == reference['answers'][:14], 'routing replay')
        records = windows(run, calls, 14*n) if run.gpu else {key:[] for key in calls}
        result[str(n)] = dict(examples=len(labels), labels=labels, kinds=kinds, rows=rows,
                              sha256=sha256(b''.join(prompts)).hexdigest(),
                              tokens_per_call=14*n, windows=records, rates=rates(records))
    return dict(train=training_rows, calibration=cut, signals=signals, grid=result)
