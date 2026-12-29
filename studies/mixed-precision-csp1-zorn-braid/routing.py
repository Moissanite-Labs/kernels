"""Causal inference only. No evaluator or training imports."""
import math
import torch
from graph import GraphSidecar, is_query
from scan import prefill, step
from data import require


@torch.no_grad()
def read_prefixes(model, prefixes):
    """Input transfer, causal prefill, entropy and observer extraction. No task mask."""
    device = next(model.parameters()).device
    rows = []
    batch = 1 if device.type == 'cuda' else 4
    for start in range(0, len(prefixes), batch):
        inputs = prefixes[start:start+batch]
        ids = torch.frombuffer(bytearray(b''.join(inputs)), dtype=torch.uint8)
        ids = ids.view(len(inputs), len(inputs[0])).to(device=device, dtype=torch.long)
        _, state, _ = prefill(model, ids[:,:-1])
        logits, _, stats = step(model, ids[:,-1:], state)
        logp = logits.log_softmax(-1)
        entropy = -(logp.exp()*logp).sum(-1)
        fields = dict(pred=logits.argmax(-1).float(), entropy=entropy)
        if stats is not None:
            fields.update(stats)
        for row in torch.stack(tuple(fields.values()), dim=1).tolist():
            require(all(math.isfinite(v) for v in row), 'nonfinite router')
            entry = dict(zip(fields, row, strict=True))
            entry['pred'] = int(entry['pred'])
            rows.append(entry)
    return rows


def commit(prefixes, neural, ask, verify=False):
    """Selective mode consults only on abstention. Strict mode verifies other proposals too."""
    engine = GraphSidecar()
    answers, calls, corrections = [], 0, 0
    for x, result, abstain in zip(prefixes, neural, ask, strict=True):
        pred = result['pred']
        if is_query(x) and (abstain or verify):
            exact = engine.answer(x)
            calls += 1
            corrections += int(not abstain and pred != exact)
            pred = exact
        answers.append(pred)
    return dict(answers=answers, calls=calls, corrections=corrections)


def online(model, prefixes, signal, threshold, verify=False):
    neural = read_prefixes(model, prefixes)
    decisions = [v[signal] >= threshold for v in neural]
    return commit(prefixes, neural, decisions, verify=verify)
