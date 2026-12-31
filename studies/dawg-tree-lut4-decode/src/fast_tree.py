"""Fixed-width acceleration. All projections, arithmetic and search stay on the
release's greedy path. Only parent-dependent recurrent work remains serial in GDP.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from live_gpu import b, require
from contextlib import contextmanager
import torch
import torch.nn.functional as F
import tree_runtime as tree
from dawg_tree import Tree


Original = tree.Branches


def squares(x, mean):
    # Preserve T=1 reduction shapes. The CUDA reduction grid depends on
    # output count even when the reduction dimension itself stays fixed.
    parts = x.square().split(1, dim=1)
    op = torch.mean if mean else torch.sum
    return torch.cat([op(t, dim=-1, keepdim=True) for t in parts], dim=1)


def rms(layer, x):
    xf = x.float()
    return (xf * torch.rsqrt(squares(xf, True) + layer.eps)).to(
        x.dtype
    ) * layer.weight.to(x.dtype)


class BatchedGDP(Original):
    def __init__(self, cache, width):
        super().__init__(cache, width)
        # Pack the entire proposal in one pinned transfer per verification.
        payload = self.inputs.new_zeros((width, self.cols + 7))
        self.host = torch.empty_like(payload, device="cpu", pin_memory=True)
        self.layout = payload
        # Use contiguous segments to retain the original view/stride rules.
        ids, self.parents, depth, paths, self.taps = payload.flatten().split(
            [width, width, width, width * self.cols, width * 4]
        )
        self.inputs = ids.view(1, width)
        self.depth = depth
        self.paths = paths.view(width, self.cols)

    def stage(self, proposal):
        k = self.width
        pad = k - len(proposal)
        if pad < 0 or max(proposal.depth) >= self.cols:
            raise ValueError("tree exceeds graph")
        paths, taps = [], []
        for i in range(k):
            path = (
                [j for j, v in enumerate(proposal.tree_mask[i]) if v]
                if i < len(proposal)
                else [i]
            )
            paths.extend(
                (path if i < len(proposal) else [0]) + [0] * (self.cols - len(path))
            )
            # The three committed columns precede all proposed mixer inputs.
            # Each node sees only the last four entries on its own path.
            # Padding uses parent zero in the sealed recurrence, even though
            # it is excluded from the walk and the attention mask is root-only.
            ancestry = path if i < len(proposal) else [0, i]
            taps.extend(([0, 1, 2] + [3 + j for j in ancestry])[-4:])
        host = self.host.numpy().reshape(-1)
        host[:k] = proposal.tokens + (proposal.tokens[0],) * pad
        host[k : 2 * k] = (0,) + proposal.parent[1:] + (0,) * pad
        host[2 * k : 3 * k] = proposal.pos_delta + (0,) * pad
        host[3 * k : 3 * k + self.cols * k] = paths
        host[-4 * k :] = taps
        # verified.tolist() is the mandatory fence before the next reuse.
        self.layout.copy_(self.host, non_blocking=True)

    def delta(self, layer, x, slot, original, kwargs):
        fns = original.__func__.__globals__
        k = self.width
        hv, hk, dk, dv, m = (
            layer.num_value_heads,
            layer.num_key_heads,
            layer.key_head_dim,
            layer.value_head_dim,
            layer.num_householder,
        )
        gate = layer.z_proj(x)
        mixed = torch.cat([layer.v_proj(x), layer.k_proj(x), layer.q_proj(x)], dim=-1)
        beta_in, a = layer.b_proj(x), layer.a_proj(x)
        source = torch.cat((self.cache.conv_states[slot].transpose(1, 2), mixed), dim=1)
        windows = (
            source[0]
            .index_select(0, self.taps)
            .view(k, 4, -1)
            .transpose(1, 2)
            .contiguous()
        )
        self.hist[0, slot][:, 0].copy_(windows[..., 1:])
        conv = F.silu(
            (windows.float() * layer.conv1d.weight.squeeze(1).float()).sum(-1)
        ).to(x.dtype)
        v, key, query = conv.split(layer.conv_blocks, dim=-1)
        log_decay, beta = fns["_gdp_gates"](a, beta_in, layer.A_log, layer.dt_bias)
        norm = fns["_l2_normalize"]
        q = query.view(1, k, hk, dk).float()
        q = (
            q * torch.rsqrt(squares(q, False) + fns["_L2_EPS"]) * (dk**-0.5)
        ).contiguous()
        keys = norm(key.view(1, k, m, hk, dk).float()).contiguous()
        values = v.view(1, k, m, hv, dv).float().contiguous()
        dec = log_decay.float().exp().contiguous()
        beta = beta.view(1, k, m, hv).float().contiguous()
        out = torch.empty((1, k, hv, dv), device=x.device, dtype=torch.float32)
        state = self.cache.recurrent_states[slot]
        hist = self.hist[1, slot]
        kernel = fns["_get_triton_gdp_kernel"]()
        # Keep the release's own T=1 Triton recurrence and reduction layout.
        # Read the actual parent and store the result straight to that node.
        for i in range(k):
            if i:
                state = hist.index_select(0, self.parents[i : i + 1])[0]
            local = [v[:, i : i + 1] for v in (q, keys, values, dec, beta)]
            result = out[:, i : i + 1]
            kernel[(1, hv)](
                *local,
                state,
                result,
                hist[i],
                1,
                *(s for v in local for s in v.stride()),
                *state.stride(),
                *result.stride(),
                GROUPS=hv // hk,
                M_STEPS=m,
                DK=dk,
                DV=dv,
                HAS_INIT=True,
                OUT_FINAL=True,
                num_warps=4,
            )
        gated = out.to(x.dtype).reshape(1, k, layer.value_dim).float() * F.silu(
            gate.float()
        )
        grouped = gated.view(1, k, -1, layer.norm_group)
        grouped = grouped * torch.rsqrt(squares(grouped, True) + layer.eps)
        outputs = (grouped.view_as(gated) * layer.norm.weight.float()).to(x.dtype)
        return layer.out_proj(outputs)


def probe(model, runtime, lib, k):
    """Check all lanes, including siblings and a shortened padded tree."""
    layer = next(
        block.mixer
        for block in model.model.layers
        if block.layer_type == "linear_attention"
    )
    c = layer.conv1d.weight.size(0)
    baseconv = torch.randn(1, c, 3, device="cuda", dtype=torch.bfloat16)
    basestate = torch.randn(1, 96, 64, 32, device="cuda", dtype=torch.float32)

    def trial(cls, proposal, x):
        cache = SimpleNamespace(
            axis=torch.arange(64, device="cuda"),
            position=torch.zeros(1, device="cuda", dtype=torch.long),
            conv_states={0: baseconv.clone()},
            recurrent_states={0: basestate.clone()},
            tokens=10,
            key_cache={},
            value_cache={},
        )
        buf = cls(cache, k)
        buf.stage(proposal)
        with tree.patches() as patch:
            for op in layer.modules():
                if type(op) is runtime.PackedLinear:
                    patch(op, lambda t, l=op: tree.project(lib, l, t))
            y = buf.delta(layer, x, 0, layer.forward, dict(cache=cache))
        return [y, buf.hist[0, 0], buf.hist[1, 0]]

    counts = []
    for live in (k, k - 3):
        parent = (-1,) + tuple((j - 1) // 2 for j in range(1, live))
        depths, masks = [], []
        for j, p in enumerate(parent):
            mask = list(masks[p]) if j else [False] * live
            mask[j] = True
            masks.append(tuple(mask))
            depths.append(sum(mask) - 1)
        d = tuple(depths)
        proposal = Tree(tuple(range(live)), parent, d, d, tuple(masks))
        x = torch.randn(1, k, 3072, device="cuda", dtype=torch.bfloat16)
        refnorm = torch.cat([model.model.norm_f(v) for v in x.split(1, dim=1)], dim=1)
        require(
            torch.equal(
                refnorm.view(torch.uint8), rms(model.model.norm_f, x).view(torch.uint8)
            ),
            "RMS parity",
        )
        before = trial(Original, proposal, x)
        after = trial(BatchedGDP, proposal, x)
        diffs = [
            (t.contiguous().view(torch.uint8) != v.contiguous().view(torch.uint8))
            .sum()
            .item()
            for t, v in zip(before, after)
        ]
        require(not any(diffs), f"GDP {k} {live} byte differences {diffs}")
        counts.append(
            dict(k=k, live=live, diffs=diffs, bytes=[t.nbytes for t in before])
        )
    return counts


def install(module, model, runtime, native, lib, torch, out):
    torch.manual_seed(71)
    probes = [test for k in (8, 12, 16) for test in probe(model, runtime, lib, k)]
    (out / "gdp.json").write_text(
        json.dumps(dict(probes=probes, source=b.sha(Path(__file__))))
    )
    module.Branches = BatchedGDP
    # Pull pointwise work outside the row loop, preserving every mean reduction.
    base_batch = module.batched

    @contextmanager
    def normalized(net, buf, native, runtime, lib):
        with base_batch(net, buf, native, runtime, lib), module.patches() as patch:
            for op in net.modules():
                if type(op) is type(net.model.norm_f):
                    patch(
                        op,
                        lambda x, l=op, f=op.forward: (
                            rms(l, x)
                            if x.ndim == 3 and x.size(1) == buf.width
                            else f(x)
                        ),
                    )
            yield

    module.batched = normalized
