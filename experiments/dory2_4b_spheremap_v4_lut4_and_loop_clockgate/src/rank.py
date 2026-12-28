"""One real W8 intervention per batch row. Every shared application changes together."""

import torch
import torch.nn.functional as F

import dory_lut4_v4 as runtime
from common import Source, bf16, check, load, read, save
from evaluate import scores, windows
from launch import release
from quantize import projections, protect


def intervention(model, source, path, row):
    layer = model.get_submodule(path)
    w = source[path + ".weight"].cuda().float()
    q, s = protect(w)
    alt = runtime.PackedLinear(q, s, None, layer.levels, torch.bfloat16, layer.bias)

    def swap(module, args, out):
        x = args[0]
        check(x.ndim == 3 and x.shape[0] == 8, "batch layout")
        out[row : row + 1] = alt(x[row : row + 1])

    return layer.register_forward_hook(swap), q.numel() // 2


def teacher(inputs):
    m = bf16(True)
    ref = m(input_ids=inputs, use_cache=False, num_loops=4).logits[0].cpu()
    del m
    return ref


def run(s, arm):
    check(arm == "validation", "validation only")
    ids, meta = windows("validation", 128)
    inp = F.pad(ids[:-1], (1, 0), value=1).view(1, -1)
    ref = teacher(inp)
    del inp, ids
    release()
    ids, _ = windows("validation", 128)
    inp = F.pad(ids[:-1], (1, 0), value=1).view(1, -1)
    ref = ref.cuda()
    model = load("pure_adaptive")
    source = Source()
    paths = [path for _, path, _ in projections(source)]
    rows = {}

    def measure(model=model, inp=inp, ref=ref, ids=ids):
        h = model.model(input_ids=inp.repeat(8, 1), num_loops=4)[0]
        values = []
        for v in h:
            z = model.lm_head(v)
            values.append(scores(z, ref, ids)[:, 2].mean().item())
            del z
        return values

    control = measure()
    check(max(control) == min(control), "batch inconsistency")
    for start in range(0, len(paths), 8):
        subset = paths[start : start + 8]
        handles = []
        for i, path in enumerate(subset):
            hook, cost = intervention(model, source, path, i)
            handles.append(hook)
            rows[path] = dict(bytes=cost)
        values = measure()
        for handle in handles:
            handle.remove()
        for path, kl in zip(subset, values):
            gain = control[0] - kl
            rows[path].update(kl=kl, gain=gain, gain_per_byte=gain / rows[path]["bytes"])
        print(start, values, torch.cuda.max_memory_allocated() / 2**20)
    budget = 2950000000 - read("build-pure_adaptive.json")["model_bytes"] - 4096
    pins = []
    for p in sorted(paths, key=lambda p: -rows[p]["gain_per_byte"]):
        if rows[p]["gain"] > 0 and rows[p]["bytes"] <= budget:
            pins.append(p)
            budget -= rows[p]["bytes"]
    check(len(rows) == 231 and pins, "ranking incomplete")
    save("ranking.json", dict(**meta, control_kl=control[0], isolated=rows, pins=pins))
    print(pins)
    del measure, model, ref, ids, inp
