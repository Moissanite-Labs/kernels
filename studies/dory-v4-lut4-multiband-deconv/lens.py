import torch
import torch.nn.functional as F
from data import check


def extract(m, sets, teacher):
    check(len(m.model.layers) == 52, "stack")
    states, logits = {}, {}
    for key, y in sets.items():
        inputs = F.pad(y[:, :-1], (1, 0), value=1)
        h = torch.cat(
            [
                m.model(input_ids=x.cuda(), num_loops=4)[0].flatten(0, 1).cpu()
                for x in inputs.split(4)
            ]
        )
        states[key] = h
        if teacher:
            logits[key] = torch.cat([m.lm_head(t.cuda()).cpu() for t in h.split(32)])
        print("hidden", key, h.shape, teacher)
    return states, logits


def apply(h, params):
    if not params:
        return h
    bias = params[0]
    if len(params) == 1:
        return (h.float() + bias).to(h.dtype)
    if len(params) == 2:
        return (h.float() * params[1] + bias).to(h.dtype)
    return (h.float() + bias + (h.float() @ params[1]) @ params[2].T).to(h.dtype)


def project(h, w):
    return torch.cat([F.linear(h, block) for block in w.split(8192)], -1)


def predict(h, params, w):
    return torch.cat([project(apply(q.cuda(), params), w).cpu() for q in h.split(32)])
