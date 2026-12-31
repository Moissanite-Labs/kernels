"""One fresh load and one 128-step cached decoding trial, with direct NVML sampling."""

import subprocess
import time
import torch
from cold import packed, WIN
from common import BASE, OLD, RES, BOS, check, read, sha
from telemetry import Sampler, Sample, energy


def trial(label, pair):
    uuid = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    path = BASE if label == "A" else WIN
    check(
        sha(path)
        == read(RES / "storage.json")[
            "base_sha256" if label == "A" else "winner_sha256"
        ],
        "file",
    )
    m = packed(path)
    ids = [BOS] + read(OLD / "cal.json")[0][:63]
    prompt = torch.tensor([ids], device="cuda")

    def step(ids, cache=None):
        y = m(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
        z = y.logits[:, -1]
        check(torch.isfinite(z).all().item(), "decode")
        return z.argmax(1, keepdim=True), y.cache

    token, cache = step(prompt)
    for _ in range(16):
        token, cache = step(token, cache)
    del cache
    token, cache = step(prompt)
    out = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with Sampler(uuid) as s:
        start = time.monotonic()
        for _ in range(128):
            token, cache = step(token, cache)
            out.append(token.item())
        torch.cuda.synchronize()
        end = time.monotonic()
        s.through(end)
    lo = max(j for j, r in enumerate(s.samples) if r.t <= start)
    hi = next(j for j, r in enumerate(s.samples) if r.t >= end)
    trace = s.samples[lo : hi + 1]
    r = energy(trace, start, end, 128, s.source)
    r.update(
        pair=int(pair),
        label=label,
        tok_s=128 / (end - start),
        pytorch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_vram_mib=max(row.memory_mib for row in trace),
        nvml_peak_mib=max(row.memory_mib for row in trace),
        token_ids=out,
        start=start,
        end=end,
        trace_columns=Sample._fields,
        trace=trace,
    )
    print(label, pair, r["tok_s"], r["nvml_peak_mib"], r["measured_hz"])
    return r
