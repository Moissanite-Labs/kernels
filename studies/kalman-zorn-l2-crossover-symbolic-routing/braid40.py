"""Frozen interventions. Model construction and inference never take labels."""
import copy
import math
import torch
from torch import nn
from door30_models import ADJ, ROPE, DIAG, OPEN, fresh, count
from door30_data import require
from projections40 import RankLinear, PackedLinear

ONLY = 'Control_Kalman_CSp1_Only'
MIX = 'Kalman_FFN_Output_Q'
HEAD = 'Kalman_Readout_Q'
GATE = 'Kalman_Gates_Q'
FULL = 'Kalman_All_Q'
TRANS = 'Kalman_Transport_Q'
RQ = 'RoPE_All_Q'
RANK, RANKQ = 'Kalman_rank_bmm', 'Kalman_rank_to_zorn_q'
BASES = (ADJ, DIAG, ROPE)
LM_MODES = (HEAD, MIX, GATE, FULL)
WORD_MODES = (*LM_MODES, TRANS)


def structured(seed, device):
    model = fresh(ADJ, seed)
    for name, m in list(model.named_modules()):
        if isinstance(m, nn.Linear) and ('.ff.' in name or name == 'output'):
            model.set_submodule(name, RankLinear(m.in_features, m.out_features))
    return model.to(device)


def select(name, mode):
    if mode == MIX:
        return '.ff.' in name or name.startswith('encoder.') or name == 'output'
    if mode == GATE:
        return name.endswith('.inp') or name in ('transition', 'observe')
    if mode == TRANS:
        return name == 'transition'
    if mode == HEAD:
        return name == 'output'
    require(mode in (FULL, RQ), 'unknown intervention')
    return True


def relative(a, b):
    require(a.shape == b.shape, 'incompatible tensors')
    error = ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-20)).item()
    require(math.isfinite(error), 'nonfinite relative error')
    return error


@torch.no_grad()
def convert(model, mode):
    new = copy.deepcopy(model).eval()
    proof = {}
    for name, old in model.named_modules():
        if isinstance(old, RankLinear) and mode == RANKQ:
            orig, packed = old.dense_weight(), PackedLinear.from_rank(old)
        elif mode != RANKQ and isinstance(old, nn.Linear) and select(name, mode):
            orig, packed = old.weight, PackedLinear.from_dense(old)
        else:
            continue
        new.set_submodule(name, packed)
        w = packed.dense_weight()
        proof[name] = dict(relative_frobenius=relative(w, orig),
                           max_abs=(w-orig).abs().max().item(),
                           packed_bytes=packed.wire_bytes(),
                           fp32_weight_bytes=4*orig.numel(),
                           prefill_matrix_bytes=w.numel()*w.element_size(),
                           encoding='lift' if packed.scalar else 'native')
    require(proof and (mode not in (FULL, RQ, RANKQ) or
                       not any(isinstance(m, RankLinear if mode == RANKQ else nn.Linear)
                               for m in new.modules())), 'incomplete conversion')
    return new, proof


@torch.no_grad()
def expanded(model):
    new = copy.deepcopy(model).eval()
    for name, layer in model.named_modules():
        if isinstance(layer, RankLinear):
            d = nn.Linear(layer.in_features, layer.out_features, bias=False)
            d.weight = nn.Parameter(layer.dense_weight().clone(), requires_grad=False)
            new.set_submodule(name, d)
    return new


def parameter_table():
    rows = {arm:count(fresh(arm, 2303)) for arm in (*BASES, OPEN)}
    require(max(rows.values())/min(rows.values()) <= 1.005 and
            max(abs(v-139584) for v in rows.values()) <= .005*139584, 'unmatched controls')
    return dict(matched=rows, auxiliary_rank=count(structured(2303, 'cpu')))


def perturbation(got, ref):
    out = {}
    for key, v, b in zip(('logits', 'p', 'beta'), got, ref, strict=True):
        diff = (v-b).abs()
        out[key] = dict(max_abs=diff.max().item(), mean_abs=diff.mean().item(),
                        relative_l2=relative(v, b))
        if diff.ndim == 4:
            out[key]['by_layer_max_abs'] = diff.amax((0, 1, 3)).tolist()
    require(bool((got[1] >= 0).all() and (got[2] >= 0).all() and (got[2] <= 1).all()),
            'nonphysical covariance or gain')
    return out


class TokenLocal2T:
    """Compute token-local features at M=1. No product or answer lookup."""
    @torch.no_grad()
    def __init__(self, model, alphabet):
        require(not model.quotient and model.attention is None, 'needs signed local encoder')
        self.model = model
        self.alphabet = alphabet
        self.u = torch.cat([model.transition(x) for x in alphabet.split(1)])
        self.v = torch.cat([model.observe(model.encoder(model.embed(x))) for x in alphabet.split(1)])

    @torch.no_grad()
    def diagnostic(self, letters):
        from door30_models import unit, D, HEADS, hamilton, conj, kalman_scan
        eq = (letters.unsqueeze(-2) == self.alphabet).all(-1)
        require(bool((eq.sum(-1) == 1).all()), 'unseen input letter')
        idx = eq.to(torch.int32).argmax(-1)
        z, gates = self.v[idx].split((D, 3*HEADS), -1)
        u = unit(self.u[idx].unflatten(-1, (HEADS, 4)))
        z = unit(z.unflatten(-1, (HEADS, 4)))
        a, b, c = gates.sigmoid().chunk(3, -1)
        first = (torch.arange(letters.size(1), device=letters.device) == 0)[None,:,None]
        q = torch.where(first, .5+b, (1.+b)*2.**-20)
        r = torch.where(first, (1.+c)*2.**-12, 2.+4.*c)
        y, p, beta = kalman_scan(1.-.0002*a, q, r, u, z)
        signed = hamilton(y[:, -1], conj(unit(self.model.frame)))
        logits = self.model.output(self.model.norm(signed.flatten(-2)))
        return logits, p, beta

    def __call__(self, letters):
        return self.diagnostic(letters)[0]
