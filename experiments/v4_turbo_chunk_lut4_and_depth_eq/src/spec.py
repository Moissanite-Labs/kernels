"""One cached prefix and one verification graph. Only the host proposes tokens."""

from contextlib import contextmanager
import time
import hashlib
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from data import check, save, timed
from models import Source
from profile_run import forward
from quality import free
from prompts import SUITES
from lookup import index, draft
import turbo, gemv

WIDTH = 8
STORES = ("conv_states", "recurrent_states", "key_cache", "value_cache")


def fingerprint(cache):
    h = hashlib.sha256()
    for name in STORES:
        for _, t in sorted(getattr(cache, name).items()):
            h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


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
    attention = attention_type.forward
    saved = delta_type.forward

    def packed(layer, x):
        if layer in adapters and x.ndim == 3 and x.size(1) == width:
            return gemv.linear(x, layer.weight, layer.bias)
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

    torch.nn.Linear.forward = packed
    attention_type.forward = attend

    norm_type.forward = row_norm
    delta_type.forward = row_delta
    try:
        yield
    finally:
        torch.nn.Linear.forward = linear
        attention_type.forward = attention
        delta_type.forward = saved
        norm_type.forward = norm


def play(s, src, report, rep, ref, stream, mode):
    prompts = report["prompts"]
    model, _ = src.load("v4", True)
    net = model.model
    # Keep only one live device cache, regardless of prompt count.
    snapshots = []
    for ids in prompts[: 3 if ref else 6]:
        cache = forward(model, torch.tensor([ids[:-1]], device="cuda")).past_key_values
        snapshots.append(
            {
                (name, k): t.cpu()
                for name in STORES
                for k, t in getattr(cache, name).items()
            }
        )
    capacity = max(map(len, prompts)) + 128
    cache.axis = torch.arange(capacity, device="cuda")
    for store in (cache.key_cache, cache.value_cache):
        for key, v in store.items():
            store[key] = F.pad(v, (0, 0, 0, capacity - v.size(2)))
    pos = cache.position = torch.zeros(1, dtype=torch.long, device="cuda")
    current = pos.new_zeros((1, 1))

    def reset(j):
        for (name, k), v in snapshots[j].items():
            dst = getattr(cache, name)[k]
            if name in ("key_cache", "value_cache"):
                dst.zero_()
                dst = dst[:, :, : v.size(2)]
            dst.copy_(v)
        pos.fill_(len(prompts[j]) - 1)
        current.fill_(prompts[j][-1])

    if not ref:
        turbo.install(model)
        net.precompute_loop_conditioning(4)
    conditions = net.loop_conditions(4)
    net.loop_conditions = lambda count: conditions

    def top(ids):
        hidden = net(input_ids=ids, past_key_values=cache, num_loops=4)[0]
        return model.lm_head(hidden)[0].argmax(-1)

    def scalar():
        current.copy_(top(current).view(1, 1))
        pos.add_(1)

    def capture(call):
        reset(0)
        call()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            call()
        reset(0)
        g.replay()
        stream.synchronize()
        return g

    full = capture(scalar)
    if not ref:
        states = {
            (i, k): t
            for i, name in enumerate(STORES[:2])
            for k, t in getattr(cache, name).items()
        }
        hist = {key: t.new_empty(WIDTH + 1, *t.shape) for key, t in states.items()}
        report["snapshot_bytes"] = sum(t.nbytes for t in hist.values())
        inputs = pos.new_zeros((1, WIDTH))
        verified = pos.new_empty(WIDTH)
        count = pos.new_ones(1)

        def verify():
            with chunked(net, cache, WIDTH, hist):
                verified.copy_(top(inputs))

        def commit():
            for key, t in states.items():
                t.copy_(hist[key].index_select(0, count)[0])
            pos.add_(count)
            future = (cache.axis >= pos).view(1, 1, -1, 1)
            for store in (cache.key_cache, cache.value_cache):
                for t in store.values():
                    t.masked_fill_(future, 0)
            current.copy_(verified.index_select(0, count - 1).view(1, 1))

        block = capture(verify)
        restore = capture(commit)

    def measure(j, name):
        reset(j)
        ids = prompts[j]
        history = ids.copy()
        cycles = []
        costs = []

        def generate():
            start = time.perf_counter_ns()
            table = index(ids, WIDTH) if name == "lookup" else None
            setup.append(time.perf_counter_ns() - start)
            while len(history) < len(ids) + 128:
                p = None
                if table is not None and len(history) + WIDTH <= len(ids) + 128:
                    start = time.perf_counter_ns()
                    p = draft(table, history)
                    costs.append(time.perf_counter_ns() - start)
                if p is None:
                    full.replay()
                    history.append(current.item())
                    continue
                inputs.copy_(torch.tensor([[history[-1], *p]], dtype=torch.long))
                block.replay()
                v = verified.tolist()
                n = next((i + 1 for i, a in enumerate(p) if a != v[i]), WIDTH)
                count.fill_(n)
                if n == WIDTH:
                    current.copy_(verified[-1:])
                    pos.add_(WIDTH)
                else:
                    restore.replay()
                cycles.append([len(history) - len(ids), p, v, n])
                history.extend(v[:n])

        setup = []
        row = timed(s, 128, generate)
        check(pos.item() == len(ids) + 127, "position")
        row.update(
            ids=history[len(ids) :],
            state=fingerprint(cache),
            arm=name,
            round=rep,
            prompt=j,
            cycles=cycles,
            lookup_ns=sum(costs),
            calls=len(costs),
            setup_ns=setup[0],
        )
        report["runs"].append(row)
        print(
            rep,
            j,
            name,
            row["tps"],
            row["energy_tok_per_j"],
            len(cycles),
            sum(c[-1] for c in cycles),
            row["state"][:12],
        )
        save("spec-" + mode + ".json", report)

    for j in range(len(snapshots)):
        order = ["fixed", "lookup"] if (rep + j) % 2 == 0 else ["lookup", "fixed"]
        for arm in ["ref"] if ref else order:
            measure(j, arm)
    stream.synchronize()


def run(s, mode):
    src = Source("hybrid")
    tok = Tokenizer.from_file(str(src.root / "tokenizer.json"))

    def encode(text):
        msg = (
            "<|im_start|>user\n"
            + text
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        return [1] + tok.encode(msg, add_special_tokens=False).ids

    report = dict(
        width=WIDTH,
        prompts=[encode(p) for suite in SUITES.values() for p in suite],
        runs=[],
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rep in range(3):
            for ref in (True, False) if rep % 2 == 0 else (False, True):
                play(s, src, report, rep, ref, stream, mode)
                free()
    stream.synchronize()
