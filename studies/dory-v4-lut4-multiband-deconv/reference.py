"""Calibrate one row multiplier per physical layer and channel. No checkpoint IO."""

from contextlib import ExitStack
import torch


def require(ok, message):
    if not ok:
        raise ValueError(message)


def projection(layer):
    name = dict(linear_attention="out_proj", full_attention="o_proj", mlp="down_proj")
    return getattr(layer.mixer, name[layer.layer_type])


def folded(scale, gain):
    require(scale.ndim == 2 and gain.shape == scale.shape[:1], "wrong gain axis")
    require(scale.dtype == torch.float16, "scale storage")
    out = (scale.float() * gain.float()[:, None]).half()
    require(torch.isfinite(out).all().item(), "scale overflow")
    return out


def install(layer, base, gain=None):
    s = projection(layer).parts[1]
    require(s.is_cuda and s.data_ptr() != base.data_ptr(), "never write to input")
    s.copy_(base if gain is None else folded(base, gain))


def estimate(x, target, bias=False):
    """Window jackknife and empirical Wiener factor. x and target are [B,T,D]."""
    n, length, width = x.shape
    require(n >= 3 and x.shape == target.shape, "window pairs")
    x = x.double()
    e = target.double() - x
    # Fit the increment over identity. Centring is only for the bias ablation.
    stats = torch.stack([x.sum(1), e.sum(1), (x * x).sum(1), (x * e).sum(1)])
    total = stats.sum(1, keepdim=True)

    def solve(values, count):
        sx, se, xx, xe = values.unbind()
        if bias:
            xx, xe = xx - sx * sx / count, xe - sx * se / count
        return torch.where(xx > 1e-18, xe / xx.clamp_min(1e-18), 0.0), xx

    delta, energy = solve(total, n * length)
    delta = delta[0]
    loo, _ = solve(total - stats, (n - 1) * length)
    noise = (loo - loo.mean(0)).square().sum(0) * ((n - 1) / n)
    # Pool similar regression energies to avoid sharing the weak channels'
    # prior variance with well-excited channels.
    order = energy[0].argsort(stable=True)
    prior = torch.empty_like(delta)
    for idx in order.chunk(min(16, max(1, width // 192))):
        prior[idx] = (delta[idx].square() - noise[idx]).mean().clamp_min(0)
    weight = prior / (prior + noise).clamp_min(1e-30)
    change = weight * delta
    offset = (
        ((total[1, 0] - change * total[0, 0]) / (n * length)).float() if bias else None
    )
    return (1 + delta).float(), (1 + change).float(), offset, weight


def trace_teacher(model, ids):
    inputs, outputs = {}, []

    def capture(layer, args, out):
        i = layer.layer_idx
        if i not in inputs:
            inputs[i] = args[0].cpu()
        outputs.append((i, out.cpu()))

    with ExitStack() as stack:
        for layer in model.layers:
            stack.enter_context(layer.register_forward_hook(capture))
        model(input_ids=ids, num_loops=4)
    require(len(inputs) == 52 and len(outputs) == 124, "teacher trace")
    return inputs, outputs


def branch(layer, x, kw):
    """Evaluate the gated residual update before the BF16 skip addition."""
    h = layer.norm(x)
    cond = kw.get("cond")
    if cond is None:
        return layer.mixer(h)
    h, g = layer.loop_conditioning.modulate(h, cond)
    return (
        layer.mixer(h, loop_idx=kw.get("loop_idx", 0), num_loops=kw.get("num_loops", 1))
        * g
    )
