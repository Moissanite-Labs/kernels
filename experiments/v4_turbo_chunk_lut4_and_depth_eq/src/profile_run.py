import torch
from data import timed, save
from models import Source
from quality import split, free
from collections import Counter


def prompt_for(src):
    ids = split(src, {}, "test", 180224, 256)[0, :32]
    return torch.cat((torch.tensor([1]), ids)).cuda()[None]


def forward(m, prompt):
    return m(
        input_ids=prompt,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    )


def setup(src, model, prompt, n):
    warm = forward(model, prompt)
    model(
        input_ids=warm.logits[0, -1].argmax().view(1, 1),
        past_key_values=warm.past_key_values,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    )
    del warm
    pre = forward(model, prompt)
    return src.rt.GraphDecode(
        model, pre.logits[0, -1].argmax().view(1, 1), pre.past_key_values, n
    )


def profile(s, src, key):
    m, _ = src.load(key, True)
    runner = setup(src, m, prompt_for(src), 40)
    for _ in range(4):
        runner.step()
    row = timed(s, 12, lambda: [runner.step() for _ in range(12)])
    queued = timed(s, 12, lambda: [runner.graph.replay() for _ in range(12)])
    trace = Counter()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(4):
            runner.step()
        torch.cuda.synchronize()
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            trace[e.name] += e.time_range.elapsed_us() / 4000
    print(
        key,
        row["tps"],
        queued["tps"],
        sum(trace.values()),
        [(k[:70], v) for k, v in trace.most_common(10)],
    )
    return dict(step=row, queued=queued, kernel_ms=trace)


def run(s, mode):
    src = Source("hybrid")
    src.convert("nf", 0, dict.fromkeys(src.seeds))
    report = {}
    for key in ("v4", "nf", "bnb"):
        report[key] = profile(s, src, key)
        free()
        save("profile_run-" + mode + ".json", report)
