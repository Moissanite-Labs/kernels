"""Door 30 matched byte and word arms. No group table or label access."""
import torch
from torch import nn
import torch.nn.functional as F
import door30_controls as old
from door30_controls import (OPEN, DIAG, ROPE, TARGET, D, HEADS, DEPTH, VOCAB,
                             Attention, Dense, count, unit)
from triton_kalman_csp1_scan import adjoint, kalman_scan, conj, hamilton
from triton_csp1_scan import csp1_scan

ADJ = 'Kalman_CSp1_Adjoint'
HYBRID = 'Kalman_CSp1_Hybrid'
NO_BETA = 'Ablation_No_Kalman_Beta'
NO_ADJ = 'Ablation_No_Adjoint'
ARMS = (ADJ, HYBRID, OPEN, DIAG, ROPE)


def norm():
    return nn.RMSNorm(D, eps=1.e-5)


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = norm()
        self.up, self.down = Dense(D, 2*width), Dense(width, D)

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(a)*b)


class ByteBlock(nn.Module):
    def __init__(self, local, calibrated):
        super().__init__()
        self.calibrated = calibrated
        self.norm = norm()
        # Unit transport, observation, probe and three variance channels per head.
        self.inp = nn.Linear(D, 3*D+3*HEADS)
        self.out = Dense(D, D)
        with torch.no_grad():
            self.inp.bias.zero_()
            self.inp.weight[:D].mul_(.35)
            self.inp.bias[:D:4].fill_(1.)
            self.inp.bias[D:2*D:4].fill_(1.)
            self.inp.bias[2*D+1:3*D:4].fill_(1.)
            self.inp.bias[3*D:3*D+HEADS].fill_(1.5)
        self.attention = Attention(True) if local else None
        self.ff = FeedForward(175-64*local)

    def forward(self, x):
        t = self.norm(x)
        a, b, v, rates = self.inp(t).split((D, D, D, 3*HEADS), -1)
        u = unit(a.unflatten(-1, (HEADS, 4)))
        z = b.unflatten(-1, (HEADS, 4))
        probe = v.unflatten(-1, (HEADS, 4))
        rho, q, r = rates.sigmoid().chunk(3, -1)
        rho = .05+.95*rho
        if self.calibrated:
            y = kalman_scan(rho, q+.01, r+.01, u, z, probe)[0]
        else:
            # Same projections, widths and initial state. Remove only gain calibration.
            m = csp1_scan(rho[..., None]*u, z)
            y = adjoint(m, probe)
        mix = self.out(y.flatten(-2))
        if self.attention is not None:
            mix = mix + self.attention(t)
        return self.ff(x+mix)


class ByteModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D)
        self.blocks = nn.Sequential(*(ByteBlock(arm == HYBRID and i == 0, arm != NO_BETA)
                                      for i in range(DEPTH)))
        self.norm, self.output = norm(), Dense(D, VOCAB)

    def forward(self, ids):
        return self.output(self.norm(self.blocks(self.embed(ids))))


class WordModel(nn.Module):
    """Learn the observation, transport and decoder from labeled prefixes.

    Tokens denote *right* factors. Initialize unconstrained transition matrices
    near conjugation to use a left scan. The first observation is learned from
    scratch. Later letters are transports with weaker absolute observations.
    """
    def __init__(self, arm, group):
        super().__init__()
        self.quotient = group == 'S4' and arm != NO_ADJ
        self.embed = Dense(4, D)
        self.transition = Dense(4, D)
        with torch.no_grad():
            prior = torch.diag(torch.tensor([1., -1., -1., -1.])).repeat(HEADS, 1)
            self.transition.weight.normal_(0, .05).add_(prior)
        self.frame = nn.Parameter(torch.randn(HEADS, 4))
        self.attention = Attention(True) if arm == HYBRID else None
        width = 339-32*(arm == HYBRID)
        self.encoder = nn.Sequential(FeedForward(width), FeedForward(width), norm())
        self.observe = Dense(D, D+3*HEADS)
        self.norm, self.output = norm(), Dense(D, 24)

    def forward(self, letters):
        x = self.embed(letters)
        if self.attention is not None:
            x = x + self.attention(x)
        values = self.observe(self.encoder(x))
        z, gates = values.split((D, 3*HEADS), -1)
        z = unit(z.unflatten(-1, (HEADS, 4)))
        u = unit(self.transition(letters).unflatten(-1, (HEADS, 4)))
        a, b, c = gates.sigmoid().chunk(3, -1)
        first = (torch.arange(x.size(1), device=x.device) == 0)[None, :, None]
        rho = 1.-.0002*a
        q = torch.where(first, .5+b, (1.+b)*2.**-20)
        r = torch.where(first, (1.+c)*2.**-12, 2.+4.*c)
        frame = unit(self.frame)
        probe = frame.expand_as(u) if self.quotient else None
        y = kalman_scan(rho, q, r, u, z, probe)[0][:, -1]
        if not self.quotient:
            # Signed Spin(4) action on 1. A learned right frame retains the 2T center.
            y = hamilton(y, conj(frame))
        return self.output(self.norm(y.flatten(-2)))


def fresh(arm, seed, device='cpu', group=False):
    if group not in (False, 'S4', '2T'):
        raise ValueError('group must be False, S4 or 2T')
    if arm in old.ARMS:
        return old.fresh(arm, seed, device, bool(group))
    if arm not in (ADJ, HYBRID) and (arm, group) not in ((NO_BETA, False), (NO_ADJ, 'S4')):
        raise ValueError('unknown arm or ablation outside its task')
    torch.random.default_generator.manual_seed(seed)
    return (WordModel(arm, group) if group else ByteModel(arm)).to(device)


def architecture_table():
    table = {}
    for task in (False, 'S4', '2T'):
        arms = ARMS + ((NO_ADJ,) if task == 'S4' else () if task else (NO_BETA,))
        row = table[task or 'LM'] = {}
        for arm in arms:
            model = fresh(arm, 2303, group=task)
            row[arm] = count(model)
            if sum(isinstance(m, Attention) and m.local for m in model.modules()) != int(arm == HYBRID):
                raise ValueError('wrong local attention depth')
    sizes = [n for row in table.values() for n in row.values()]
    if max(abs(n-TARGET) for n in sizes) > .005*TARGET or max(sizes)/min(sizes) > 1.005:
        raise ValueError('parameter matching failed')
    return table
