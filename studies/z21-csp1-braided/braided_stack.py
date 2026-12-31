"""Z21 residual transport block and CPU integration checks.

The four tied maps are q, v, read gate and output. The per-head contraction
gate stays dense. Public state is a right-action quaternion per batch/head.
An earlier fused scan folds calibration and conjugation into dense weights. Here those
operations act on projected values, so no folding can break the Z21 tie.
Only the scan uses the fused kernel. Each packed projection rotates its own
input and invokes the tied kernel separately on CUDA. No rotation reuse or
cross-layer fusion is assumed in this integration reference.
Training runs in FP32 or FP64. pack() snapshots a separate inference model.
"""
import copy
from functools import lru_cache
import importlib.util
import math
import os
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch import nn
from torch.nn import functional as F

from z21_octonion_linear import PackedZ21Linear, Z21Linear


SCAN_FILE = Path(__file__).with_name("csp1_scan.py")
PEAK = 0.003


@lru_cache(maxsize=1)
def _csp1_scan():
    spec = importlib.util.spec_from_file_location("csp1_external_scan", SCAN_FILE)
    mod = importlib.util.module_from_spec(spec)
    # The fused scan sets a process-wide compile option on import. Its own launches
    # already specify enable_fp_fusion=False, so keep other kernels independent.
    key = "TRITON_DEFAULT_FP_FUSION"
    previous = os.environ.get(key)
    try:
        spec.loader.exec_module(mod)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    return mod.csp1_scan


def _mul(a, b):
    s, v = a[..., :1], a[..., 1:]
    t, w = b[..., :1], b[..., 1:]
    return torch.cat((s*t - (v*w).sum(-1, keepdim=True),
                      s*w + t*v + torch.linalg.cross(v, w)), -1)


def _conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def _scan(a, b, backend):
    """Inclusive left-action prefix, zero initial state, [B,L,H,4]."""
    if backend == "csp1":
        return _csp1_scan()(a, b)
    if backend != "torch":
        raise ValueError("choose torch or csp1")
    # Portable parallel reference. The later map acts on the left.
    step = 1
    while step < a.shape[1]:
        right = a[:, step:]
        b = torch.cat((b[:, :step], _mul(right, b[:, :-step]) + b[:, step:]), 1)
        a = torch.cat((a[:, :step], _mul(right, a[:, :-step])), 1)
        step *= 2
    return b + 0*a


def _gram_map():
    """Signed one-based weight indices of the left Zorn action, zero for holes."""
    idx = torch.tensor([
        [1, 0, 0, 3, 0, 5, 0, 7], [0, 2, 4, 0, 6, 0, 8, 0],
        [0, 3, 1, 0, 0, 8, 0,-6], [4, 0, 0, 2,-7, 0, 5, 0],
        [0, 5, 0,-8, 1, 0, 0, 4], [6, 0, 7, 0, 0, 2,-3, 0],
        [0, 7, 0, 6, 0,-4, 1, 0], [8, 0,-5, 0, 3, 0, 0, 2],
    ])
    t = F.one_hot(idx.abs(), 9)[..., 1:] * idx.sign()[..., None]
    t = t.reshape(2, 4, 8, 8).float()
    return torch.einsum("hica,hjcb->abhij", t, t).reshape(64, 32)


class TransportBank(nn.Module):
    def __init__(self, width, heads, backend, **factory):
        super().__init__()
        if width <= 0 or width % 8 or heads <= 0 or heads % 2:
            raise ValueError("width must be a positive multiple of 8, heads positive and even")
        self.heads, self.backend = heads, backend
        self.q = Z21Linear(width, 4*heads, **factory)
        self.v = Z21Linear(width, 4*heads, **factory)
        self.read = Z21Linear(width, 4*heads, **factory)
        self.out = Z21Linear(4*heads, width, **factory)
        self.alpha = nn.Linear(width, heads, **factory)
        nn.init.constant_(self.alpha.bias, 2.0)
        self.register_buffer("gram_map", _gram_map().to(self.alpha.weight), persistent=False)
        self.register_buffer("frozen", None)

    def calibration(self):
        if self.frozen is not None:
            return self.frozen
        # For weight row-block n form S[a,b] = sum_k w[n,k,a] w[n,k,b].
        # Contract with sum_c T[h,i,c,a] T[h,j,c,b] once per pair of heads.
        # This is exactly the dense per-head row Gram, without expanding q.
        w = self.q.weight
        cov = (w.mT @ w).flatten(1)
        gram = (cov @ self.gram_map).reshape(self.heads, 4, 4)
        eye = torch.eye(4, device=w.device, dtype=w.dtype)
        chol = torch.linalg.cholesky(gram + 1e-3*eye)
        return torch.linalg.solve_triangular(chol, eye.expand_as(chol), upper=False)

    def project(self, x):
        q = self.q(x).unflatten(-1, (self.heads, 4))
        # Apply C^{-1} after q projection. Folding into q weights would generally
        # take them outside the tied family of left multiplications.
        q = torch.einsum("hij,...hj->...hi", self.calibration(), q)
        length = q.norm(dim=-1, keepdim=True)
        identity = F.pad(torch.ones_like(length), (0, 3))
        unit = torch.where(length == 0, identity, q / length.masked_fill(length == 0, 1))
        a = unit * self.alpha(x).sigmoid().unsqueeze(-1)
        return a, self.v(x).unflatten(-1, (self.heads, 4)), self.read(x).sigmoid()

    def features(self, x, cache=None):
        a, v, read = self.project(x)
        if cache is None:
            # The fused scan computes left products. Conjugate for h_t=h_{t-1}a_t+v_t.
            h = _conj(_scan(_conj(a), _conj(v), self.backend))
            scale = torch.arange(1, x.size(1)+1, device=x.device, dtype=x.dtype).rsqrt()
            scale = scale[None, :, None]
        else:
            n, prev = cache
            if x.size(1) != 1 or prev.shape != a[:, 0].shape:
                raise ValueError("decode expects one token and a matching cache")
            h = _mul(prev[:, None], a) + v
            scale = 1/math.sqrt(n+1)
        return h.flatten(-2) * scale * read, h[:, -1].clone()

    def forward(self, x, cache=None):
        features, state = self.features(x, cache)
        return self.out(features), state


class BraidedBlock(nn.Module):
    """One RMSNorm, parallel transport banks, residual. No FFN or LM head."""
    def __init__(self, width=512, heads=128, backend="torch", *, device=None, dtype=None):
        super().__init__()
        if dtype not in (None, torch.float32, torch.float64):
            raise ValueError("use FP32 or FP64 for calibration and state")
        self.width, self.backend = width, backend
        self.norm = nn.RMSNorm(width, eps=1e-5, device=device, dtype=dtype)
        self.banks = nn.ModuleList([TransportBank(width, heads, backend, device=device, dtype=dtype)])

    def _run(self, x, cache):
        if x.ndim != 3 or min(x.shape) <= 0 or x.size(-1) != self.width:
            raise ValueError("expected nonempty [batch, time, width]")
        if x.dtype not in (torch.float32, torch.float64) or x.dtype != self.norm.weight.dtype:
            raise TypeError("match the FP32/64 residual and block dtype")
        if torch.is_autocast_enabled(x.device.type):
            raise ValueError("disable autocast around transport and calibration")
        n, states = (0, ()) if cache is None else cache
        if cache is not None and (n < 0 or len(states) != len(self.banks)):
            raise ValueError("stale cache, prefill again after growth")
        z, y, updated = self.norm(x), x, []
        for i, bank in enumerate(self.banks):
            delta, state = bank(z, None if cache is None else (n, states[i]))
            y = y + delta
            updated.append(state)
        return y, (n + x.size(1), tuple(updated))

    def forward(self, x):
        return self.prefill(x)[0]

    def prefill(self, x):
        return self._run(x, None)

    def step(self, x, cache=None):
        """Consume [B,D], returning [B,D] and (elapsed tokens, per-bank state)."""
        if cache is None:
            cache = (0, tuple(x.new_zeros(x.size(0), b.heads, 4) for b in self.banks))
        y, cache = self._run(x.unsqueeze(1), cache)
        return y[:, 0], cache

    def grow(self, optimizer, heads, peak=PEAK):
        """Call at the growth wall split. Leave old AdamW moments in place."""
        if self.banks[0].frozen is not None:
            raise ValueError("grow before packing")
        w = self.norm.weight
        bank = TransportBank(self.width, heads, self.backend, device=w.device, dtype=w.dtype)
        bank.train(self.training)
        nn.init.zeros_(bank.out.weight)
        optimizer.add_param_group(dict(params=list(bank.parameters()), lr=peak))
        # Touch old groups belonging to this block, leaving sibling births alone.
        old = set(self.parameters())
        for group in optimizer.param_groups[:-1]:
            if old.intersection(group["params"]):
                group["lr"] = 0.35*peak
        self.banks.append(bank)
        return bank

    @torch.no_grad()
    def pack(self, calibration=None):
        """K multiple of 512 for each map. Optional offline CPU scale refit.

        Use disjoint calibration [B,L,D] hidden states. Fit each input map to
        its teacher, then fit output on the *decoded* trajectory against the
        original bank output. Leave the original q whitening metric frozen.
        """
        if self.banks[0].frozen is not None:
            raise ValueError("already packed")
        if torch.is_autocast_enabled(self.norm.weight.device.type):
            raise ValueError("disable autocast during calibration")
        if calibration is not None:
            if (calibration.ndim != 3 or calibration.device.type != "cpu"
                    or calibration.shape[-1] != self.width or min(calibration.shape) < 1):
                raise ValueError("need nonempty CPU [B,L,D] calibration")
            z = self.norm(calibration)
        result = copy.deepcopy(self).eval().requires_grad_(False)
        for source, bank in zip(self.banks, result.banks):
            bank.frozen = bank.calibration()
            bank.gram_map = None
            for key in ("q", "v", "read", "out"):
                layer = getattr(source, key)
                packed = PackedZ21Linear.from_linear(layer)
                if calibration is not None:
                    if key == "out":
                        features, _ = bank.features(z)
                        packed.refit_scales(features, source(z)[0])
                    else:
                        packed.refit_scales(z, layer(z))
                setattr(bank, key, packed)
        return result


def _check(test, why):
    if not test:
        raise ValueError(why)


def _error(x, y, tol=1e-12):
    value = float((x.detach() - y.detach()).abs().max())
    _check(value < tol, f"maximum discrepancy {value} exceeds tolerance {tol}")
    return value


def _verify_scan():
    a = torch.randn(2, 129, 3, 4, dtype=torch.float64)
    a = (F.normalize(a, dim=-1) * torch.rand_like(a[..., :1])).requires_grad_()
    b = torch.randn_like(a, requires_grad=True)
    grad = torch.randn_like(a)
    h = _scan(a, b, "torch")
    ga, gb = torch.autograd.grad(h, (a, b), grad)
    # Independent serial left action, including a non-power-of-two tail.
    w, x, y, z = a.unbind(-1)
    matrix = torch.stack((w,-x,-y,-z, x,w,-z,y, y,z,w,-x, z,-y,x,w), -1)
    state, history = torch.zeros_like(b[:, 0]), []
    for mul, add in zip(matrix.unflatten(-1, (4, 4)).unbind(1), b.unbind(1)):
        state = (mul @ state.unsqueeze(-1)).squeeze(-1) + add
        history.append(state)
    expected = torch.stack(history, 1)
    da, db = torch.autograd.grad(expected, (a, b), grad)
    result = dict(steps=129, forward=_error(h, expected), da=_error(ga, da), db=_error(gb, db))
    if SCAN_FILE.is_file() and importlib.util.find_spec("triton") is not None:
        ext = _scan(a, b, "csp1")
        ea, eb = torch.autograd.grad(ext, (a, b), grad)
        result["csp1_cpu_max"] = max(_error(ext, expected), _error(ea, da), _error(eb, db))
    else:
        result["csp1_cpu_max"] = None
    return result


def _verify_growth(backend):
    block = BraidedBlock(32, 8, backend, dtype=torch.float64, device="cpu")
    opt = torch.optim.AdamW(block.parameters(), lr=PEAK, betas=(0.9, 0.95), weight_decay=0.01)
    x = torch.randn(2, 11, 32, dtype=torch.float64)
    target = torch.randint(32, (22,))
    def loss(y):
        return F.cross_entropy(y.flatten(0, 1), target)
    def update():
        opt.zero_grad(set_to_none=True)
        loss(block(x)).backward()
        torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    for i in range(2):
        opt.param_groups[0]["lr"] = PEAK*(1 + math.cos(math.pi*i/5))/2
        update()

    old = {p: (p.detach().clone(), {k: v.clone() for k, v in opt.state[p].items()})
           for p in block.parameters()}
    before = block(x).detach()
    born = block.grow(opt, heads=8)
    after = block(x)
    shock = float((loss(after.detach()) - loss(before)).abs())
    logit_shock = float((after.detach() - before).abs().max())
    _check(shock == 0 and logit_shock == 0, "nonzero birth shock")
    for p, (w, moments) in old.items():
        _check(torch.equal(p, w) and opt.state[p].keys() == moments.keys()
               and all(torch.equal(opt.state[p][k], v) for k, v in moments.items()),
               "old parameter or optimizer history changed")
    _check(all(p not in opt.state for p in born.parameters()), "nonfresh Adam state")
    rates = [g["lr"] for g in opt.param_groups]
    _check(rates == [0.35*PEAK, PEAK], "wrong differential LR")
    others = [p for p in born.parameters() if p is not born.out.weight]
    opt.zero_grad(set_to_none=True)
    loss(after).backward()
    _check(all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in others),
           "unexpected gradient into new inputs at birth")
    # Each tied output input-block spans a pair of quaternion heads.
    out_min = born.out.weight.grad.norm(dim=(0, 2)).min().item()
    _check(out_min > 0, "dead output block")
    torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss(block(x)).backward()
    in_min = min(p.grad.norm().item() for p in others)
    _check(in_min > 0 and all(torch.isfinite(p.grad).all() for p in others),
           "dead input after one update")

    with torch.no_grad():
        q = born.q.dense_weight().reshape(born.heads, 4, -1)
        chol = torch.linalg.cholesky(q @ q.mT + 1e-3*torch.eye(4, dtype=q.dtype))
        cal_error = _error(born.calibration() @ chol, torch.eye(4, dtype=q.dtype))
        full = block(x)
        prefix, cache = block.prefill(x[:, :4])
        outputs = [prefix]
        for token in x[:, 4:].unbind(1):
            y, cache = block.step(token, cache)
            outputs.append(y[:, None])
        stream = _error(full, torch.cat(outputs, dim=1))
        changed = x.clone()
        changed[:, 6:] *= -1
        _check(torch.equal(full[:, :6], block(changed)[:, :6]), "future leakage")
    return dict(loss_shock=shock, logit_shock=logit_shock, old_adam_states=len(old), lr=rates,
                birth_min_output_grad=out_min, next_min_input_grad=in_min,
                heads_before=8, heads_after=16, gram_error=cal_error,
                prefill_step_error=stream, causal=True)


@torch.no_grad()
def _verify_packed(backend):
    block = BraidedBlock(512, 128, backend, device="cpu", dtype=torch.float32).eval()
    x = torch.randn(1, 5, 512, dtype=torch.float32)
    packed = block.pack()
    full = packed(x)
    _check(torch.isfinite(full).all(), "packed output nonfinite")
    # Half-rounded projections can move by a few ulps under reassociation.
    cache, steps = None, []
    for token in x.unbind(1):
        out, cache = packed.step(token, cache)
        steps.append(out)
    err = _error(full, torch.stack(steps, 1), tol=0.005)
    _check(cache[0] == x.size(1) and cache[1][0].shape == (1, 128, 4), "cache shape")
    target = block(x)
    fitted = block.pack(calibration=torch.randn(2, 16, 512, dtype=x.dtype))
    adjusted = fitted(x)
    _check(torch.isfinite(adjusted).all(), "nonfinite refit")
    changes = sum(int((getattr(packed.banks[0], name).scales !=
                       getattr(fitted.banks[0], name).scales).count_nonzero())
                  for name in ("q", "v", "read", "out"))
    _check(changes > 0, "no fitted scales changed")
    return dict(prefill_step_error=err, state_scalars=cache[1][0].numel(),
                vs_fp_max_abs=float((full - target).abs().max()),
                heldout_mse=float((full - target).square().mean()),
                refit_heldout_mse=float((adjusted - target).square().mean()),
                refit_changed_scales=changes)


def verify_stack():
    """Portable correctness probe. All inputs are synthetic, no GPU timings."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(28026)
        scan = _verify_scan()
        backend = "csp1" if scan["csp1_cpu_max"] is not None else "torch"
        return dict(scan=scan, backend=backend, growth=_verify_growth(backend),
                    packed=_verify_packed(backend))


if __name__ == "__main__":
    import json
    print(json.dumps(verify_stack(), indent=2, sort_keys=True, allow_nan=False))
