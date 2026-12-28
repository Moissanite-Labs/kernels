"""Width-eight target verification with scalar recurrent updates."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from . import native
from .native import check


@contextmanager
def chunked(net, cache, width, hist):
    """Batch packed weights. Keep the scalar recurrent and attention operations."""
    linear = torch.nn.Linear.forward
    adapters = {
        mod
        for name, mod in net.named_modules()
        if name.endswith(
            (
                "loop_conditioning.down_proj",
                "loop_conditioning.up_proj",
                "state_update.proj",
            )
        )
    }
    check(len(adapters) == 77, "adapter count")
    attention_type = type(
        next(t.mixer for t in net.layers if t.layer_type == "full_attention")
    )
    delta_type = type(
        next(t.mixer for t in net.layers if t.layer_type == "linear_attention")
    )
    saved = delta_type.forward

    def packed(layer, x):
        if layer in adapters and x.ndim == 3 and x.size(1) == width:
            return native.linear(x, layer.weight, layer.bias)
        return linear(layer, x)

    def attend(layer, x, *, slot, **kw):
        def project(p, n):
            return p(x).view(1, width, n, layer.head_dim).transpose(1, 2)

        q = project(layer.q_proj, layer.num_heads)
        k = project(layer.k_proj, layer.num_kv_heads)
        v = project(layer.v_proj, layer.num_kv_heads)
        out = []
        for i in range(width):
            index = cache.position + i
            keys, values = cache.key_cache[slot], cache.value_cache[slot]
            keys.index_copy_(2, index, k[:, :, i : i + 1])
            values.index_copy_(2, index, v[:, :, i : i + 1])
            mask = (cache.axis <= index).view(1, 1, 1, -1)
            out.append(
                F.scaled_dot_product_attention(
                    q[:, :, i : i + 1].contiguous(),
                    keys,
                    values,
                    attn_mask=mask,
                    scale=layer.scale,
                    enable_gqa=True,
                )
            )
        return layer.o_proj(torch.cat(out, 2).transpose(1, 2).reshape(1, width, -1))

    # Keep the exact scalar execution shapes for reductions and nonlinearities.
    norm_type = type(net.norm_f)
    norm = norm_type.forward

    def row_norm(layer, x):
        if x.ndim == 3 and x.shape[1] == width:
            return torch.cat([norm(layer, t) for t in x.split(1, dim=1)], 1)
        return norm(layer, x)

    def row_delta(layer, x, *, slot, **kw):
        # Project all positions together. Run the original cache code on one row
        # at a time, then batch the output projection across all rows.
        names = ("z_proj", "v_proj", "k_proj", "q_proj", "b_proj", "a_proj")
        mapped = [getattr(layer, k) for k in names]
        originals = [proj.forward for proj in [*mapped, layer.out_proj]]
        projections = [proj(x) for proj in mapped]
        result = []
        try:
            layer.out_proj.forward = lambda t: t
            for i, t in enumerate(x.split(1, dim=1)):
                for proj, values in zip(mapped, projections):
                    proj.forward = lambda unused, value=values[:, i : i + 1]: value
                z = saved(layer, t, slot=slot, **kw)
                result.append(z)
                hist[0, slot][i + 1].copy_(cache.conv_states[slot])
                hist[1, slot][i + 1].copy_(cache.recurrent_states[slot])
        finally:
            for proj, fn in zip([*mapped, layer.out_proj], originals):
                proj.forward = fn
        return layer.out_proj(torch.cat(result, 1))

    # Only change this model's instances during capture.
    changed = []
    try:
        for layer in net.modules():
            fn = (
                packed
                if layer in adapters
                else {
                    attention_type: attend,
                    norm_type: row_norm,
                    delta_type: row_delta,
                }.get(type(layer))
            )
            if fn is not None:
                layer.forward = fn.__get__(layer)
                changed.append(layer)
        yield
    finally:
        for layer in changed:
            del layer.forward
