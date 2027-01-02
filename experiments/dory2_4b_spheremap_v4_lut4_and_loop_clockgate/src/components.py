"""Attribute one warmed token by nested stream events and separate host submission time."""

import statistics as stats
import time
from collections import defaultdict

import torch

import dory_lut4_v4 as runtime
from common import check, load, save, tokenizer
from decode import encode, forward, timing, warmed
from launch import release


def measure(arm):
    m = load("v4" if arm == "graph" else arm)
    x, c = warmed(m, encode(tokenizer(), timing))
    handles = []
    spans = []
    stack = []

    def event():
        a = torch.cuda.Event(enable_timing=True, external=arm == "graph")
        a.record()
        return a

    def pre(category):
        def start(mod, args):
            parent = stack[-1] if stack else None
            stack.append(len(spans))
            spans.append([category, parent, event(), None])

        return start

    def finish(mod, args, out):
        spans[stack.pop()][3] = event()

    for name, mod in m.named_modules():
        category = None
        if name == "lm_head":
            category = "head"
        elif name.endswith(".mixer"):
            kind = m.config.layer_types[int(name.split(".")[2])]
            category = {"linear_attention": "householder", "full_attention": "attention_kv"}.get(kind)
        elif ".mixer." in name and name.endswith("_proj"):
            category = "projection"
        if category:
            handles.extend(
                [mod.register_forward_pre_hook(pre(category)), mod.register_forward_hook(finish)]
            )
    g = runtime.GraphDecode(m, x, c, 1) if arm == "graph" else None
    torch.cuda.synchronize()
    start = event()
    if g is None:
        forward(m, x, c)
    else:
        g.step()
    end = event()
    torch.cuda.synchronize()
    for handle in handles:
        handle.remove()
    total = start.elapsed_time(end)
    result = defaultdict(float)
    for name, parent, a, b in spans:
        duration = a.elapsed_time(b)
        result[name] += duration
        if parent is not None:
            result[spans[parent][0]] -= duration
    result["other_and_gaps"] = total - sum(result.values())
    result["event_total"] = total
    check(len(spans) > 400, "insufficient instrumentation")
    spans.clear()
    del g, x, c
    # Separately time CPU submission without a per-token synchronisation.
    x, c = warmed(m, encode(tokenizer(), timing))
    g = runtime.GraphDecode(m, x, c, 4) if arm == "graph" else None
    host = []
    for _ in range(4):
        torch.cuda.synchronize()
        t = time.perf_counter()
        if g is not None:
            g.graph.replay()
        else:
            z = m(
                input_ids=x,
                past_key_values=c,
                use_cache=True,
                num_loops=4,
                kv_cache_mode="per_loop",
                logits_to_keep=1,
            ).logits
            x = z[0, -1].argmax().view(1, 1)
        host.append((time.perf_counter() - t) * 1000)
    torch.cuda.synchronize()
    result["host_submit_ms"] = host
    result["median_host_ms"] = stats.median(host)
    del m, c, g, x
    return dict(result)


def run(s, mode):
    records = {}
    for arm in ("v4", "graph", "v3", "bf16"):
        records[arm] = measure(arm)
        print(arm, records[arm])
        release()
        save("components.json", records)
