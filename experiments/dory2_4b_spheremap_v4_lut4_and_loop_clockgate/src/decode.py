import statistics as stats
import time

import torch

import dory_lut4_v4 as runtime
from common import check, load, save, tokenizer
from launch import release
from telemetry import energy

timing = "In the first chapter of the history of astronomy, we learn that"


def forward(m, ids, cache):
    out = m(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        kv_cache_mode="per_loop",
        num_loops=4,
        logits_to_keep=1,
    )
    logits = out.logits[0, -1]
    check(torch.isfinite(logits).all().item(), "invalid logits")
    return logits.argmax().reshape(1, 1), out.past_key_values


def encode(tok, p):
    return torch.tensor([[1] + tok.encode(p, add_special_tokens=False).ids], device="cuda")



ORDERS = [["bf16", "v3", "v4", "graph"], ["v4", "graph", "bf16", "v3"], ["graph", "v3", "v4", "bf16"]]


def warmed(m, ids):
    x, cache = forward(m, ids, None)
    for _ in range(8):
        x, cache = forward(m, x, cache)
    return x, cache


def repeat(s, arm, ids, n=128):
    m = load("v4" if arm == "graph" else arm)
    x, cache = warmed(m, ids)
    graph = runtime.GraphDecode(m, x, cache, n) if arm == "graph" else None
    torch.cuda.synchronize()
    s.peak = max(getattr(s, "peak", 0), torch.cuda.max_memory_allocated() / 2**20)
    torch.cuda.reset_peak_memory_stats(0)
    tokens = []
    start = time.monotonic()
    for _ in range(n):
        if graph is None:
            x, cache = forward(m, x, cache)
        else:
            x = graph.step()
        tokens.append(x)
    torch.cuda.synchronize()
    end = time.monotonic()
    peak = torch.cuda.max_memory_allocated() / 2**20
    s.through(end)
    samples = list(s.samples)
    data = energy(samples, start, end, n, s.source)
    data.update(
        seconds=end - start,
        tok_s=n / (end - start),
        start=start,
        end=end,
        pytorch_peak_mib=peak,
        nvml_peak_mib=max(a.memory_mib for a in samples if start <= a.t <= end),
        tokens=torch.cat(tokens).view(-1).tolist(),
    )
    print(arm, data["tok_s"], data["energy_j_per_tok"], data["measured_hz"], peak, data["nvml_peak_mib"])
    if graph is not None:
        check(cache.position.item() == ids.numel() + 8 + n, "wrong replay position")
    del tokens, graph, x, cache, m
    return data


def trial(s, arm, n=128):
    return repeat(s, arm, encode(tokenizer(), timing), n)


def run(s, mode):
    if mode == "smoke":
        a = trial(s, "v4", 16)
        release()
        b = trial(s, "graph", 16)
        check(a["tokens"] == b["tokens"], "graph diverges")
        return
    out = {key: dict(repeats=[]) for key in ORDERS[0]}
    for order in ORDERS:
        for key in order:
            out[key]["repeats"].append(trial(s, key))
            release()
            save("interleaved.json", out)
    for data in out.values():
        rr = data["repeats"]
        med = {
            k: stats.median(r[k] for r in rr)
            for k in (
                "tok_s",
                "nvml_avg_power_w",
                "energy_j_per_tok",
                "energy_tok_per_j",
                "energy_wh_run",
                "measured_hz",
            )
        }
        for k in ("nvml_peak_mib", "pytorch_peak_mib", "gpu_temp_c"):
            med[k] = max(r[k] for r in rr)
        data.update(summary=med, same_trajectory=all(r["tokens"] == rr[0]["tokens"] for r in rr))
    diffs = sum(
        a != b for a, b in zip(out["v4"]["repeats"][0]["tokens"], out["graph"]["repeats"][0]["tokens"])
    )
    save("interleaved.json", dict(prompt=timing, orders=ORDERS, runs=out, graph_token_differences=diffs))
    print("graph token differences", diffs)
