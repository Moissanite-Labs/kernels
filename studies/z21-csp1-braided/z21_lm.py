"""Causal byte LM using Z21 transport and tied Z21 SwiGLU layers.

Use model.loss(bytes_2d) for next-byte training. For inference use
model.pack().prefill(ids), then pass each new byte and the returned cache
to step. Rebuild the cache after changing parameters, packing or growing.
All positions in a batch are live. Start a new cache at a document boundary.
"""
import copy
import importlib.util
import os
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch import nn
from torch.nn import functional as F

from braided_stack import BraidedBlock, PEAK, SCAN_FILE
from z21_octonion_linear import PackedZ21Linear, Z21Linear


class _Layer(nn.Module):
    def __init__(self, width, heads, hidden, backend, **factory):
        super().__init__()
        self.mix = BraidedBlock(width, heads, backend, **factory)
        self.norm = nn.RMSNorm(width, eps=1e-5, **factory)
        self.up = Z21Linear(width, 2*hidden, **factory)
        self.down = Z21Linear(hidden, width, **factory)

    def forward(self, x, cache):
        if x.ndim == 3:
            x, cache = self.mix.prefill(x)
        else:
            x, cache = self.mix.step(x, cache)
        gate, value = self.up(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate)*value), cache


class Z21LM(nn.Module):
    """Two independent kinds of tying. Left-action maps and one shared byte table."""
    def __init__(self, width=512, heads=128, hidden=512, depth=2, backend="csp1",
                 *, device=None, dtype=None):
        super().__init__()
        if depth < 1 or width < 1:
            raise ValueError("need positive width and depth")
        factory = dict(device=device, dtype=dtype)
        self.embed = nn.Embedding(256, width, **factory)
        nn.init.normal_(self.embed.weight, std=width**-0.5)
        self.layers = nn.ModuleList(_Layer(width, heads, hidden, backend, **factory)
                                    for _ in range(depth))
        self.norm = nn.RMSNorm(width, eps=1e-5, **factory)

    def _run(self, ids, cache):
        if ids.dtype not in (torch.uint8, torch.int32, torch.int64) or ids.numel() == 0:
            raise ValueError("expected nonempty integer byte IDs")
        if cache is None:
            cache = (None,)*len(self.layers)
        elif len(cache) != len(self.layers) or len({n for n, _ in cache}) != 1:
            raise ValueError("inconsistent lengths in layer caches")
        x, updated = self.embed(ids.long()), []
        for layer, state in zip(self.layers, cache, strict=True):
            x, state = layer(x, state)
            updated.append(state)
        return F.linear(self.norm(x), self.embed.weight), tuple(updated)

    def prefill(self, ids):
        """[B,L] -> all next-byte logits [B,L,256] and per-layer caches."""
        if ids.ndim != 2:
            raise ValueError("expected a [B,L] prefix")
        return self._run(ids, None)

    def step(self, ids, cache=None):
        """[B] -> next-byte logits [B,256] and updated per-layer caches."""
        if ids.ndim != 1:
            raise ValueError("expected one byte per batch row")
        return self._run(ids, cache)

    def forward(self, ids):
        return self.prefill(ids)[0]

    def loss(self, ids):
        """Mean next-byte cross entropy in nats, without crossing batch rows."""
        if ids.ndim != 2 or ids.size(1) < 2:
            raise ValueError("need at least two bytes per row")
        return F.cross_entropy(self(ids[:, :-1]).flatten(0, 1), ids[:, 1:].long().flatten())

    def grow(self, optimizer, heads=128, peak=PEAK):
        """Call at the growth boundary. Each layer gets an independent bank."""
        old = len(optimizer.param_groups)
        born = [layer.mix.grow(optimizer, heads, peak) for layer in self.layers]
        # Set rates at model scope, including old groups with no transport
        # parameters (embedding, feed-forward and final normalization).
        for i, group in enumerate(optimizer.param_groups):
            group["lr"] = 0.35*peak if i < old else peak
        return born

    @torch.no_grad()
    def pack(self):
        """Snapshot all Z21 projections. Keep norms, alpha and the byte table floating."""
        packed = copy.deepcopy(self)
        for src, dst in zip(self.layers, packed.layers, strict=True):
            dst.mix = src.mix.pack()
            dst.up = PackedZ21Linear.from_linear(src.up)
            dst.down = PackedZ21Linear.from_linear(src.down)
        return packed.eval().requires_grad_(False)


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _train_probe(backend):
    model = Z21LM(32, 8, 64, 2, backend, dtype=torch.float64, device="cpu")
    # Two old groups with distinct settings make accidental re-creation observable.
    table = model.embed.weight
    opt = torch.optim.AdamW([dict(params=[table], weight_decay=0.0),
                             dict(params=[p for p in model.parameters() if p is not table])],
                            lr=PEAK, betas=(0.9, 0.95), weight_decay=0.01)
    ids = torch.randint(256, (2, 13), dtype=torch.uint8)
    model.loss(ids).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        before, cache = model.prefill(ids[:, :-1])
        baseline = model.loss(ids)
    states = {p: {k: v.clone() for k, v in s.items()} for p, s in opt.state.items()}
    old_groups = tuple(opt.param_groups)
    born = model.grow(opt, heads=8)
    rates = [g["lr"] for g in opt.param_groups]
    _check(rates == [0.35*PEAK]*2 + [PEAK]*2, "inconsistent per-layer growth rates")
    _check(all(a is b for a, b in zip(old_groups, opt.param_groups[:2], strict=True))
           and [g["weight_decay"] for g in old_groups] == [0., 0.01], "old groups changed")
    _check(all(torch.equal(opt.state[p][k], v)
               for p, s in states.items() for k, v in s.items()), "Adam history changed")
    for bank, group in zip(born, opt.param_groups[2:], strict=True):
        _check(set(group["params"]) == set(bank.parameters())
               and all(p not in opt.state for p in group["params"]), "new optimizer groups")
    loss = model.loss(ids)
    shock = float((loss.detach() - baseline).abs())
    with torch.no_grad():
        full = model(ids[:, :-1])
        delta = float((full - before).abs().max())
        _check(shock == delta == 0, "LM birth shock")
        changed = ids.clone()
        changed[:, 7:] ^= 255
        _check(torch.equal(full[:, :7], model(changed[:, :-1])[:, :7]), "noncausal logits")
        try:
            model.step(ids[:, -1], cache)
        except ValueError as exc:
            _check("stale cache" in str(exc), "unexpected cache error")
        else:
            raise ValueError("accepted pre-growth cache")
    loss.backward()
    _check(all(b.out.weight.grad.norm() > 0 and b.q.weight.grad.count_nonzero() == 0
               for b in born), "wrong birth gradients")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.loss(ids).backward()
    _check(all(b.q.weight.grad.norm() > 0 for b in born)
           and all(torch.isfinite(p.grad).all() for p in model.parameters()), "dead bank")
    return dict(depth=2, heads_per_layer=[8, 16], loss_shock_nats=shock,
                max_logit_shock=delta, old_adam_states=len(states), rates=rates,
                stale_cache_rejected=True, causal=True, new_inputs_active=True)


@torch.no_grad()
def _packed_probe(backend):
    teacher = Z21LM(512, 128, 512, 2, backend, dtype=torch.float32, device="cpu")
    ids = torch.randint(256, (1, 7), dtype=torch.uint8)
    packed = teacher.pack()
    _check(sum(isinstance(m, PackedZ21Linear) for m in packed.modules()) == 12
           and not any(isinstance(m, Z21Linear) for m in packed.modules()), "incomplete pack")
    full = packed(ids)
    prefix, cache = packed.prefill(ids[:, :3])
    parts = [prefix]
    for token in ids[:, 3:].unbind(1):
        logits, cache = packed.step(token, cache)
        parts.append(logits[:, None])
    error = float((full - torch.cat(parts, 1)).abs().max())
    _check(error < 0.01, f"packed cached logits disagree by {error}")
    cells = sum(t.numel() for _, banks in cache for t in banks)
    _check(cells == 2*128*4 and all(n == 7 for n, _ in cache), "wrong decode state size")
    opt = torch.optim.AdamW(teacher.parameters(), lr=PEAK)
    teacher.grow(opt, heads=128)
    grown = teacher.pack()
    delta = float((full - grown(ids)).abs().max())
    _check(delta == 0.0, "packed birth shock")
    return dict(depth=2, width=512, hidden=512, heads_per_layer=128, packed_maps=12,
                state_dict_bytes=sum(t.numel()*t.element_size() for t in packed.state_dict().values()),
                cache_fp32_scalars=cells, prefill_step_max_abs=error,
                repacked_growth_max_logit_shock=delta)


def verify_lm():
    """Synthetic inputs for integration checks only."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(28028)
        backend = ("csp1" if SCAN_FILE.is_file() and importlib.util.find_spec("triton")
                   is not None else "torch")
        return dict(backend=backend, training=_train_probe(backend), packed=_packed_probe(backend))


if __name__ == "__main__":
    import json
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(verify_lm(), indent=2, sort_keys=True, allow_nan=False))
