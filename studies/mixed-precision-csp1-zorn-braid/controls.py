"""Baseline control arms, including the affine recurrence primitives used in FP32 mode."""
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

from triton_csp1_scan import csp1_scan, diag_scan

OPEN, DIAG, ROPE = ARMS = (
    'Control_Door26_OpenLoop_CSp1', 'Control_DiagLinearSSM', 'Control_RoPE_Transformer')
TARGET = 139584
D, DEPTH, VOCAB, WINDOW = 64, 2, 256, 32
LOCAL, HEADS = 48, D // 4


def width(arm, group):
    return 192 + 81*group - 5*(arm == OPEN)


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def unit(q):
    norm = q.norm(dim=-1, keepdim=True)
    identity = F.pad(torch.ones_like(norm), (0, 3))
    return torch.where(norm > 0, q / norm.masked_fill(norm == 0, 1), identity)


def gauge(weight):
    """Rows of weight are grouped in fours. Return A and W such that WW^T=A^-1."""
    blocks = weight.unflatten(0, (-1, 4))
    eye = torch.eye(4, device=weight.device, dtype=weight.dtype)
    a = blocks @ blocks.mT + 1e-3 * eye
    # No device sync for error status. A is SPD by construction. Invalids fail the run.
    c = torch.linalg.cholesky_ex(a).L
    return a, torch.linalg.solve_triangular(c.mT, eye.expand_as(c), upper=True)


def calibrate(weight):
    _, w = gauge(weight)
    return (w.mT @ weight.unflatten(0, (-1, 4))).flatten(0, 1)


class Dense(nn.Linear):
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, bias=False)


def rope(x):
    n, d = x.shape[-2:]
    angles = torch.outer(torch.arange(n, device=x.device, dtype=x.dtype),
                         10000. ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype)/d))
    a, b = x[..., ::2], x[..., 1::2]
    c, s = angles.cos(), angles.sin()
    return torch.stack((a*c - b*s, b*c + a*s), -1).flatten(-2)


def sliding(q, k, v):
    """Each 32-query tile sees a 63-key slab with an exact causal band mask."""
    w, n = WINDOW, q.size(-2)
    extra = (-n) % w
    def slab(t):
        return F.pad(t, (0, 0, w-1, extra)).unfold(-2, 2*w-1, w).transpose(-1, -2)
    qt = F.pad(q, (0, 0, 0, extra)).unflatten(-2, (-1, w))
    i = torch.arange(n + extra, device=q.device).view(-1,w,1)
    j = torch.arange(1-w, w, device=q.device) + i[:, :1]
    mask = (j >= 0) & (j <= i) & (j > i-w)
    out = F.scaled_dot_product_attention(qt, slab(k), slab(v), attn_mask=mask)
    return out.flatten(-3, -2)[..., :n, :]


class Attention(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.local = local
        channels = LOCAL if local else D
        self.qkv = Dense(D, 3 * channels)
        self.out = Dense(channels, D)

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (-1, 16)).transpose(1,2)
                   for t in self.qkv(x).chunk(3, -1))
        if self.local:
            y = sliding(q, k, v)
        else:
            y = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        return self.out(y.transpose(1,2).flatten(-2))


class Transport(nn.Module):
    """The open-loop arm uses h_t = h_{t-1} q_t + v_t. Scan its conjugate.

    Fold conjugation into the two small weight matrices. The incoming
    calibration is identical to the open-loop arm and never sees a sequence statistic.
    """
    def __init__(self):
        super().__init__()
        self.incoming = Dense(D, 12 * HEADS)
        self.outgoing = Dense(4 * HEADS, D)
        self.register_buffer('sign', torch.tensor([1., -1., -1., -1.]).repeat(HEADS),
                             persistent=False)
        self.alpha = nn.Linear(D, HEADS)
        nn.init.constant_(self.alpha.bias, 2.)

    def forward(self, x):
        q, v, r = self.incoming.weight.chunk(3)
        s = self.sign[:, None]
        weight = torch.cat((calibrate(q)*s, v*s, r))
        q, v, r = F.linear(x, weight).chunk(3, -1)
        a = unit(q.unflatten(-1, (HEADS, 4)))
        a = a * self.alpha(x).sigmoid().unsqueeze(-1)
        h = csp1_scan(a, v.unflatten(-1, (HEADS, 4))).flatten(-2)
        scale = torch.arange(1, x.size(1)+1, device=x.device, dtype=x.dtype).rsqrt()
        return F.linear(h * scale[None, :, None] * r.sigmoid(), self.outgoing.weight*self.sign)


class Block(nn.Module):
    def __init__(self, arm, group):
        super().__init__()
        self.arm = arm
        self.norm1, self.norm2 = nn.RMSNorm(D, eps=1e-5), nn.RMSNorm(D, eps=1e-5)
        if arm == OPEN:
            self.banks = nn.ModuleList([Transport()])
        if arm == ROPE:
            self.attention = Attention(False)
        if arm == DIAG:
            self.inp, self.out = Dense(D, 3*D), Dense(D, D)
        f = width(arm, group)
        self.up, self.down = Dense(D, 2*f), Dense(f, D)

    def forward(self, x):
        t = self.norm1(x)
        if self.arm == ROPE:
            mix = self.attention(t)
        elif self.arm == DIAG:
            a, b, r = self.inp(t).chunk(3, -1)
            mix = self.out(diag_scan(a.sigmoid(), b) * r.sigmoid())
        else:
            mix = self.banks[0](t)
        x = x + mix
        u, v = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(u)*v)


class Model(nn.Module):
    """Same two-block core for bytes and words. Only adapters and FF budgets differ."""
    def __init__(self, arm, group=False):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('unknown arm')
        self.arm, self.group = arm, group
        self.embed = Dense(4, D) if group else nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList(Block(arm, group) for _ in range(DEPTH))
        self.norm = nn.RMSNorm(D, eps=1e-5)
        self.output = Dense(D, 24 if group else VOCAB)

    def forward(self, inputs):
        x = self.embed(inputs)
        if self.arm == ROPE and x.is_cuda:
            # No quadratic math-SDPA fallback in the timed control.
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
                for block in self.blocks:
                    x = block(x)
        else:
            for block in self.blocks:
                x = block(x)
        if self.group:
            x = x[:, -1]
        return self.output(self.norm(x))


def fresh(arm, seed, device='cpu', group=False):
    torch.random.default_generator.manual_seed(seed)
    return Model(arm, group).to(device)
