"""Door 45 graph benchmark and replay. Execute predictions before scoring labels."""
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from braid40 import ADJ, ROPE, MIX, convert
from door30_data import require, tensorize
from door30_models import fresh
from graph45 import read_fields, execute
from graph_cases45 import prompts, CAL, HELD, KINDS
from graph_router45 import Trigger, read, gate, dispatch, calibrate
from scan40 import prefill

ASSETS = Path(__file__).resolve().parent / 'graph_assets'
CONTROL_R = 'Control_RoPE_Only'
CONTROL_K = 'Control_Kalman_Only'
CONTROL_Q = 'Control_Kalman_Zorn8D_Only'
INNOVATION = 'Control_Innovation_Only_Router'
CANDIDATE = 'Kalman_Zorn8D_Plus_SymbolicGraph'
SWAP = 'Control_Matched_Twin_Swap'
NULL = 'Control_Decoy_Syntax_Null'


def training():
    return json.loads((ASSETS/'training.json').read_text())


def load(name):
    net = Trigger() if name == 'trigger' else fresh(name, 4511)
    data = bytearray((ASSETS/f'{name}.f32').read_bytes())
    spec = training()['models'][name]
    require(len(data) == 4*sum(p.numel() for p in net.parameters()) == 4*spec['params']
            and sha256(data).hexdigest() == spec['sha256'], 'graph checkpoint mismatch')
    torch.nn.utils.vector_to_parameters(torch.frombuffer(data, dtype=torch.float32), net.parameters())
    return net.eval()


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def corpus(seed, n, pairs):
    data = prompts(seed, n, pairs)
    text = [x.tokens for x in data]
    decoy = [x.negative for x in data]
    prose = [x.prose for x in data]
    require(len(set(text+decoy)) == 2*len(text), 'duplicate graph requests')
    meta = dict(seed=seed, length=n, examples=len(text), kinds=[x.kind for x in data],
                labels=[x.label for x in data], sha256=sha256(b''.join(text+decoy+prose)).hexdigest())
    return text, decoy, prose, meta


@torch.no_grad()
def run_graph(device):
    rope = load(ROPE).to(device)
    base = load(ADJ).to(device)
    mixed = convert(base, MIX)[0]
    head = load('trigger').to(device)

    def plain(net, batch):
        predictions = []
        ids = tensorize(batch).to(device=device, dtype=torch.long)
        for part in ids.split(8):
            logits = prefill(net, part)[0]
            require(bool(torch.isfinite(logits).all()), 'nonfinite control logits')
            predictions.extend(logits.argmax(-1).tolist())
        return predictions

    texts, _, _, meta = corpus(CAL, 192, 10)
    cal = read(mixed, head, texts, 8)
    threshold = calibrate(cal)
    result = dict(training=training(), calibration=dict(meta=meta, rows=cal, threshold=threshold),
                  grid={})
    for n, seed in HELD.items():
        text, decoy, prose, info = corpus(seed, n, 5)
        raw = dict(rope=plain(rope, text), kalman=plain(base, text),
                   positive=read(mixed, head, text, 8), syntax=read(mixed, head, decoy, 8),
                   prose=read(mixed, head, prose, 8))
        arms = score(text, info, raw, threshold)
        result['grid'][str(n)] = dict(meta=info, raw=raw, arms=arms, summary=summary(arms))
    result['sha256'] = digest(result)
    return result


def predict(text, raw, threshold):
    rows = raw['positive']
    decisions, pointers, replies, baseline = [], [], [], []
    count = 0
    for x, r in zip(text, rows, strict=True):
        ask = gate(r, threshold)
        ptr = [max(range(4), key=r['roles'][i:i+4].__getitem__) for i in range(0, 16, 4)]
        decisions.append(ask)
        pointers.append(ptr)
        replies.append(dispatch(x, ptr, r['pred']) if ask else r['pred'])
        # Give NIS the perfect field extractor when it asks. It uses the same
        # frozen observer and the same domain of trial prompts.
        if r['nis'] >= threshold['nis'][0]:
            count += 1
            baseline.append(execute(x, read_fields(x)))
        else:
            baseline.append(r['pred'])
    outcomes = {CONTROL_R: raw['rope'], CONTROL_K: raw['kalman'],
                CONTROL_Q: [r['pred'] for r in rows], INNOVATION: baseline,
                CANDIDATE: replies, SWAP: [replies[i ^ 1] for i in range(len(text))]}
    return outcomes, count, decisions, pointers


def score(text, meta, raw, threshold):
    n = len(text)
    rows = raw['positive']
    require(set(raw) == {'positive', 'syntax', 'prose', 'rope', 'kalman'} and
            all(len(raw[k]) == n for k in raw), 'graph trials missing')
    outcomes, count, decisions, pointers = predict(text, raw, threshold)
    require(all(type(x) is int and 0 <= x <= 255 for a in outcomes.values() for x in a),
            'invalid graph answer')
    labels = meta['labels']
    arms = {}
    for key, answers in outcomes.items():
        correct = [a == b for a, b in zip(answers, labels, strict=True)]
        arms[key] = dict(answers=answers, hits=sum(correct), accuracy=sum(correct)/n,
                         hits_by_task={k: sum(ok for ok, t in zip(correct, meta['kinds'], strict=True)
                                              if t == k) for k in KINDS})
    arms[INNOVATION]['calls'] = count
    # Descriptive upper bound only. Give the scalar router hindsight and either
    # polarity, subject to <5% FPR on EACH matched negative population.
    limit = math.ceil(.05*n)-1
    ceiling = {}
    for sign, mode in ((1, 'high'), (-1, 'low')):
        boundary = max(sorted((sign*r['nis'] for r in raw[k]), reverse=True)[limit]
                       for k in ('syntax', 'prose'))
        ceiling[mode] = sum(sign*r['nis'] > boundary for r in rows)
    arms[INNOVATION]['max_positive_calls_at_strict_fpr'] = ceiling
    positive = arms[CANDIDATE]
    positive.update(calls=sum(decisions), decisions=decisions, pointers=pointers,
                    unverified_calls=sum(r['logit'] >= 0 for r in rows),
                    zero_mean_calls=sum(r['zero_mean_logit'] >= 0 for r in rows),
                    extracted=sum(sorted(ptr) == list(range(4)) and
                                  tuple(x[-10:-2:2][ptr.index(k)] for k in range(4)) == read_fields(x)
                                  for x, ptr in zip(text, pointers, strict=True)))
    arms[NULL] = {}
    for key in ('syntax', 'prose'):
        part = raw[key]
        calls = [gate(r, threshold) for r in part]
        arms[NULL][key] = dict(decisions=calls, calls=sum(calls), trials=n, rate=sum(calls)/n,
                               innovation_calls=sum(r['nis'] >= threshold['nis'][0] for r in part),
                               unverified_calls=sum(r['logit'] >= 0 for r in part),
                               zero_mean_calls=sum(r['zero_mean_logit'] >= 0 for r in part))
    return arms


def summary(arms):
    a, b = arms[CANDIDATE]['accuracy'], arms[INNOVATION]['accuracy']
    return dict(accuracy=a, innovation=b, gain_pp=100*(a-b), swap=arms[SWAP]['accuracy'],
                false_trigger=max(x['rate'] for x in arms[NULL].values()),
                rope=arms[CONTROL_R]['accuracy'], kalman=arms[CONTROL_K]['accuracy'],
                mixed_only=arms[CONTROL_Q]['accuracy'], calls=arms[CANDIDATE]['calls'],
                innovation_calls=arms[INNOVATION]['calls'], extracted=arms[CANDIDATE]['extracted'],
                verifier_vetoes=arms[CANDIDATE]['unverified_calls']-arms[CANDIDATE]['calls'])


def _check_rows(tokens, rows, embedding, head):
    """CPU replay of all head scores from saved FP32 means and public bytes."""
    require(len(tokens) == len(rows), 'missing hidden rows')
    for r in rows:
        require(set(r) == {'pred','p','nis','logit','roles','zero_mean_logit','mean_fp32'}
                and type(r['pred']) is int and 0 <= r['pred'] <= 255
                and 0 < r['p'] < 1.01 and 0 <= r['nis'] and math.isfinite(r['nis'])
                and len(r['roles']) == 16 and len(r['mean_fp32']) == 64*8,
                'invalid raw observer data')
    stream = torch.tensor([[x[-12], *x[-11:-3:2]] for x in tokens], dtype=torch.long)
    means = bytearray.fromhex(''.join(r['mean_fp32'] for r in rows))
    h = torch.frombuffer(means, dtype=torch.float32).reshape(len(tokens), 64)
    require(bool(torch.isfinite(h).all()), 'invalid hidden means')
    x = torch.cat((embedding(stream), torch.zeros(len(tokens), 5, 64)), -1)
    zero = head(x)[0]
    x[:, 0, 64:] = h
    scores, pointers = head(x)
    observed = torch.tensor([[r['logit'], r['zero_mean_logit'], *r['roles']] for r in rows])
    ref = torch.cat((scores[:, None], zero[:, None], pointers.flatten(1)), 1)
    require(torch.allclose(observed, ref, rtol=1e-5, atol=2e-4), 'invalid learned head outputs')


@torch.no_grad()
def replay_graph(result):
    require(set(result) == {'training', 'calibration', 'grid', 'sha256'}
            and result['training'] == training()
            and result['sha256'] == digest({k: v for k, v in result.items() if k != 'sha256'}),
            'inconsistent graph evidence')
    state = torch.random.default_generator.get_state()
    try:
        embedding, head = load(ADJ).embed, load('trigger')
        load(ROPE)
    finally:
        torch.random.default_generator.set_state(state)
    text, _, _, meta = corpus(CAL, 192, 10)
    cal = result['calibration']
    require(set(cal) == {'rows','threshold','meta'} and cal['meta'] == meta, 'calibration split')
    _check_rows(text, cal['rows'], embedding, head)
    threshold = calibrate(cal['rows'])
    require(cal['threshold'] == threshold and set(result['grid']) == set(map(str, HELD)),
            'graph calibration or length grid')
    # The verifier must reject an outlying posterior or innovation even when
    # the trigger is strongly positive. These probes never enter test counts.
    typical = dict(logit=1., **{k: v[1] for k, v in threshold.items()})
    require(gate(typical, threshold) and not gate(dict(typical, logit=-1.), threshold),
            'trigger polarity')
    for key, (_, center, scale) in threshold.items():
        require(not gate(dict(typical, **{key: center+4*scale}), threshold), 'missing risk veto')
    out = {}
    for n, seed in HELD.items():
        record = result['grid'][str(n)]
        text, decoy, prose, meta = corpus(seed, n, 5)
        require(set(record) == {'meta', 'raw', 'arms', 'summary'} and record['meta'] == meta,
                'incorrect graph split, targets or corpus')
        require(all(execute(x, read_fields(x)) == label
                    for x, label in zip(text, meta['labels'], strict=True)), 'executor disagreement')
        for k, tokens in (('positive', text), ('syntax', decoy), ('prose', prose)):
            _check_rows(tokens, record['raw'][k], embedding, head)
        arms = score(text, meta, record['raw'], threshold)
        out[str(n)] = summary(arms)
        require(record['arms'] == arms and record['summary'] == out[str(n)], 'graph replay')
    return out
