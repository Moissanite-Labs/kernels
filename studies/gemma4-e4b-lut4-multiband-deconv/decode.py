from engine import *
from telemetry import Sampler, Sample, energy
import time, subprocess


def run(data, label, pair):
    uuid = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    folder = A if label == "A" else TMP / "winner"
    m = rt.load_packed(folder, "cuda")
    ids = reference["prompt_protocol"]["benchmark_ids"]
    d = rt.ShortDecoder(m, len(ids) + 128, capture=True)
    token = int(d.prefill(ids).argmax())
    out = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with Sampler(uuid) as s:
        start = time.monotonic()
        for _ in range(128):
            z = d.step(token)
            check(torch.isfinite(z).all().item(), "decode")
            token = int(z.argmax())
            out.append(token)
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
        nvml_peak_mib=max(row.memory_mib for row in trace),
        token_ids=out,
        start=start,
        end=end,
        trace_columns=Sample._fields,
        trace=trace,
    )
    print(label, pair, r["tok_s"], r["nvml_peak_mib"], r["measured_hz"])
    return r
