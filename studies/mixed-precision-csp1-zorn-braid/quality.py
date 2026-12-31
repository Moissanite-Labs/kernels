"""Matched byte and 2T curricula, including the destructive-interference matrix."""
import torch

from braid import (ADJ, ROPE, OPEN, RANK, RANKQ, RQ, LM_MODES, WORD_MODES, BASES,
                     TokenLocal2T, structured, convert, expanded, perturbation, relative)
from training import fit, score_words, bpb, rotate, LM_SEEDS, WORD_SEEDS, CURRICULUM
from groups import TetraWords
from data import lm_stream
from scan import byte_diagnostics, word_diagnostics

LM_GRID = (*BASES, OPEN, *LM_MODES, RQ, RANK, RANKQ)
WORD_GRID = (*BASES, *WORD_MODES)
LENGTHS = (128, 512, 1024)


def language(run, train, val, seed, short=False, pilot=False):
    val = val[:2] if short else val
    batches = lm_stream(train, seed+10000, 2 if short else 192,
                        2 if short else 16).to(run.device)
    stages = [(batches[:, :, :-1], batches[:, :, 1:])]
    probe = val[:2, :1024]
    models, result = {}, {}

    def evaluate(name, model, **extra):
        scores = {str(n): bpb(run, model, val, n) for n in LENGTHS}
        models[name] = model
        result[name] = dict(bpb=scores, drift=max(0., scores['1024']-scores['128']),
                            targets=1024*len(val), **extra)

    arms = (ADJ,) if pilot else rotate((*BASES, OPEN, RANK), LM_SEEDS.index(seed))
    for arm in arms:
        initial = structured(seed, run.device) if arm == RANK else None
        model, hist = fit(run, arm, seed, stages, model=initial)
        evaluate(arm, model, train=hist)
        modes = LM_MODES if arm == ADJ else (RQ,) if arm == ROPE else (RANKQ,) if arm == RANK else ()
        for mode in modes:
            new, proof = convert(model, mode)
            extra = dict(conversion=proof, source=arm)
            if arm in (ADJ, RANK):
                extra['delta'] = perturbation(byte_diagnostics(new, probe),
                                              byte_diagnostics(model, probe))
            if arm == RANK:
                with torch.no_grad():
                    ref = expanded(model)
                    extra['pre_lut_logit_rel'] = relative(model(probe), ref(probe))
                    models['rank_expanded'] = ref
            evaluate(mode, new, **extra)
            result[mode]['delta_bpb'] = result[mode]['bpb']['1024']-result[arm]['bpb']['1024']
    return result, models


def words(run, seed, short=False, pilot=False):
    data = TetraWords()
    stages = [data.train(seed+10000+100*j, 1 if short else k, n,
                         2 if short else 64, run.device)
              for j, (n, k) in enumerate(CURRICULUM)]
    tests = {n: data.test(seed+20000+10*n, n, run.device) for n in (256, 1024)}
    if short:
        tests = {n: tuple(a[:4] for a in vals) for n, vals in tests.items()}
    result = {}
    alphabet = torch.unique(data.atoms, dim=0).to(run.device)
    arms = (ADJ,) if pilot else rotate(BASES, WORD_SEEDS.index(seed))
    for arm in arms:
        model, hist = fit(run, arm, seed, stages, '2T')
        result[arm] = dict(train=hist, scores={str(n):score_words(run, model, *args)
                                              for n, args in tests.items()})
        if arm != ADJ:
            continue
        probe = tests[1024][0][:16]
        local = TokenLocal2T(model, alphabet)
        ref = local.diagnostic(probe)
        result[ADJ]['local_delta'] = perturbation(ref, word_diagnostics(model, probe))
        result[ADJ]['local_scores'] = {str(n):score_words(run, local, *args)
                                       for n, args in tests.items()}
        for mode in WORD_MODES:
            packed, proof = convert(model, mode)
            decoded = TokenLocal2T(packed, alphabet)
            result[mode] = dict(conversion=proof, delta=perturbation(decoded.diagnostic(probe), ref),
                                scores={str(n):score_words(run, decoded, *args)
                                        for n, args in tests.items()})
    return result
