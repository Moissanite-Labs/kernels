"""Causal, rank-16 trigger and four learned argument pointers. No task labels."""
from statistics import median, mean, pstdev
import math
import torch
from torch import nn

from scan40 import prefill
from graph45 import TAIL, execute
from door30_data import require, tensorize

RANK = 16


class Trigger(nn.Module):
    """One shared rank-r bottleneck. Only the observer sees the action modifier."""
    def __init__(self, d=64):
        super().__init__()
        self.down = nn.Linear(2*d, RANK)
        self.up = nn.Linear(RANK, 5)

    def forward(self, x):
        y = self.up(self.down(x).tanh())
        # The four scores at each field point to its value in the immutable wire.
        return y[:, 0, 0], y[:, 1:, 1:]


@torch.no_grad()
def features(model, inputs):
    logits, state, stats = prefill(model, inputs)
    # The last raw mean follows both the penultimate command and punctuation.
    m = state.layers[-1][0].flatten(1)
    tokens = torch.cat((inputs[:, -TAIL:-TAIL+1], inputs[:, -11:-3:2]), 1)
    stream = model.embed(tokens)
    # [opener, final mean] tests intent. The four role tokens share the same
    # bottleneck and never see names or answers when learning where to point.
    h = torch.cat((m[:, None], torch.zeros_like(stream[:, 1:])), 1)
    return torch.cat((stream, h), -1), logits.argmax(-1), stats


def calibrate(rows):
    """Empirical dispersion envelope on valid requests only. Retain legacy NIS median."""
    def center_scale(key):
        values = [r[key] for r in rows]
        sd = pstdev(values)
        require(sd > 0 and math.isfinite(sd), 'degenerate router calibration')
        return [median(values), mean(values), sd]

    return {key: center_scale(key) for key in ('nis', 'p')}


def risk(row, calibration):
    return max(abs(row[key]-center)/scale for key, (_, center, scale) in calibration.items())


def gate(row, calibration):
    return row['logit'] >= 0 and risk(row, calibration) <= 3.


def dispatch(tokens, pointers, fallback):
    """Exact execution only after the learned gate. Invalid extraction abstains."""
    if set(pointers) != set(range(4)):
        return fallback
    vals = tokens[-10:-2:2]
    fields = tuple(vals[pointers.index(k)] for k in range(4))
    try:
        return execute(tokens, fields)
    except ValueError:
        return fallback


@torch.no_grad()
def read(model, head, prefixes, batch):
    """Measure final-token FP32 observer state from a complete causal prefill."""
    out = []
    device = model.embed.weight.device
    for part in range(0, len(prefixes), batch):
        ids = tensorize(prefixes[part:part+batch]).to(device=device, dtype=torch.long)
        x, pred, stats = features(model, ids)
        logit, roles = head(x)
        null = x.clone()
        null[:, 0, x.shape[-1]//2:] = 0.
        zero = head(null)[0]
        data = torch.cat((torch.stack((pred, stats['p'], stats['nis'], logit, zero), 1),
                          roles.flatten(1)), 1)
        means = x[:, 0, x.shape[-1]//2:].cpu().numpy()
        for values, h in zip(data.tolist(), means, strict=True):
            require(all(math.isfinite(v) for v in values), 'nonfinite router data')
            out.append(dict(pred=int(values[0]), p=values[1], nis=values[2],
                            logit=values[3], zero_mean_logit=values[4], roles=values[5:],
                            mean_fp32=h.astype('<f4').tobytes().hex()))
    return out
