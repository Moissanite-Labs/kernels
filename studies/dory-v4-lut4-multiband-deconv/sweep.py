"""Run a layer at a time so all eight folds and recurrent visits fit on the board."""

import time
import torch
import torch.nn.functional as F
from experiment import ids, check, branch, projection
from traces import trace as all_visits
from ridge import diverse, fold
from packing import Linear


def prepared(layer, x, k):
    v = layer.norm(x)
    if "cond" in k:
        v = layer.loop_conditioning.modulate(v, k["cond"])[0]
    return v


def fit(src, layer, visits, regularized, audit, deltas, indices):
    i = layer.layer_idx
    teacher = [(a[indices], b[indices]) for a, b in all_visits(i)]
    output = projection(layer)
    check(len(teacher) == len(visits), "teacher visits")

    def apply(name, mod, x, target, gate=None):
        path = f"model.layers.{i}.mixer.{name}"
        check(mod.bias is None, "bias")
        gain, a = diverse(mod, x, target, gate, regularized)
        s = mod.parts[1]
        new = fold(s, gain)
        a.update(
            groups=s.size(1),
            rows=len(s),
            changed=(s != new).sum().item(),
            rms_delta=(gain - 1).square().mean().sqrt().item(),
        )
        s.copy_(new)
        audit[path] = a
        deltas[path] = (gain - 1).cpu()

    def inputs(use_teacher):
        x = torch.empty(
            (64, 256 * len(visits), 3072), device="cuda", dtype=torch.bfloat16
        )
        for j, (v, k) in enumerate(visits):
            h = teacher[j][0] if use_teacher else v
            x[:, 256 * j : 256 * (j + 1)] = prepared(layer, h.cuda(), k)
        return x

    x, tx = inputs(False), inputs(True)
    for name, mod in layer.mixer.named_children():
        if not isinstance(mod, Linear) or mod is output:
            continue
        w = src.base[f"model.layers.{i}.mixer.{name}.weight"].cuda()
        target = F.linear(tx, w)
        del w
        apply(name, mod, x, target)
        del target
    del x, tx
    # Capture inputs after all predecessor projections have been rounded.
    x = torch.empty(
        (64, 256 * len(visits), output.k), device="cuda", dtype=torch.bfloat16
    )

    def capture(mod, args):
        x[start : start + 8, j * 256 : (j + 1) * 256].copy_(args[0])

    with output.register_forward_pre_hook(capture):
        for j, (v, k) in enumerate(visits):
            for start in range(0, 64, 8):
                branch(layer, v[start : start + 8].cuda(), k)
    target = torch.empty((64, 256 * len(visits), 3072), device="cuda")
    for j, (v, k) in enumerate(visits):
        sl = target[:, j * 256 : (j + 1) * 256]
        sl.copy_(teacher[j][1])
        sl.sub_(v.cuda())
    gate = None
    if "cond" in visits[0][1]:
        gate = torch.stack(
            [1 + layer.loop_conditioning.gate_head(k["cond"]) for v, k in visits]
        )
    name = next(n for n, m in layer.mixer.named_children() if m is output)
    apply(name, output, x, target, gate)


def sweep(src, model, y, indices):
    regularized = False
    m = model.model
    start = time.monotonic()
    audit, deltas = {}, {}
    cond = m.loop_conditions(4)

    def advance(i, visits):
        layer = m.layers[i]
        fit(src, layer, visits, regularized, audit, deltas, indices)
        result = [
            (torch.cat([layer(b.cuda(), **k).cpu() for b in v.split(8)]), k)
            for v, k in visits
        ]
        print(
            "fit",
            int(regularized) + 1,
            "layer",
            i + 1,
            "elapsed",
            round(time.monotonic() - start, 2),
            "peak MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        return result

    prefix = m.embed_tokens(ids(y)).cpu()
    for i in range(14):
        prefix = advance(i, [(prefix, {})])[0][0]

    # Use the model's own seam, update and exit for the seed and the replay.
    def cavity(collect):
        entries = [[] for _ in range(4)]
        outputs = []
        for b in prefix.split(8):
            h = state = b.cuda()
            for p in range(4):
                inp = state + h
                x = inp if p == 0 else m.loop_seam.entry(inp, h, cond[p])
                if collect:
                    entries[p].append(x.cpu())
                for layer in m.layers[14:38]:
                    x = layer(x, **kwargs[p])
                state = m.loop_seam.exit(
                    state, m.state_update(state, x, inp), cond[p], p
                )
            outputs.append(state.cpu())
        if collect:
            return [(torch.cat(v), kwargs[p]) for p, v in enumerate(entries)]
        return torch.cat(outputs)

    kwargs = [
        dict(cond=cond[p], loop_idx=p, num_loops=4, slot=p * 52) for p in range(4)
    ]
    visits = cavity(True)
    for i in range(14, 38):
        visits = advance(i, visits)
    del visits
    tail = cavity(False)
    for i in range(38, 52):
        tail = advance(i, [(tail, dict(cond=cond[4]))])[0][0]
    check(len(audit) == 231, "projection count")
    return audit, deltas, tail
