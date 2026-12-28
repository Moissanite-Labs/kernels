import torch, hashlib, time, turbo
from data import check
from meter import integrate


def trial(src, sampler, prompt, name, rep, gains):
    model, _ = src.load("v4", True)
    if gains is not None:
        gains(model)

    return measure(model, src.rt, turbo.install, sampler, prompt, name, rep)


def measure(model, runtime, install, sampler, prompt, name, rep):
    def prefill():
        return model(
            input_ids=prompt,
            use_cache=True,
            num_loops=4,
            kv_cache_mode="per_loop",
            logits_to_keep=1,
        )

    warm, pre = prefill(), prefill()
    install(model)
    model(
        input_ids=warm.logits[0, -1].argmax().view(1, 1),
        past_key_values=warm.past_key_values,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    )
    del warm
    model.model.precompute_loop_conditioning(4)
    scores = []
    with model.lm_head.register_forward_hook(
        lambda mod, args, out: scores.append(out.clone())
    ):
        runner = runtime.GraphDecode(
            model, pre.logits[0, -1].argmax().view(1, 1), pre.past_key_values, 72
        )
    check(len(scores) == 1, "capture")
    z = scores[0].flatten()
    buf = z.new_empty(64, z.numel())
    for _ in range(8):
        runner.step()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    generated = []
    torch.cuda.synchronize()
    a = time.monotonic()
    start.record()
    for dest in buf.unbind():
        generated.append(runner.step())
        dest.copy_(z)
    end.record()
    end.synchronize()
    b = time.monotonic()
    ms = start.elapsed_time(end)
    sampler.through(b)
    result = integrate(sampler.samples, a, b, 64)
    sequence = torch.cat(generated).flatten()
    check(torch.equal(sequence, buf.argmax(1)), "decode mismatch")
    result.update(
        arm=name,
        rep=rep,
        event_ms=ms,
        event_tps=64000 / ms,
        tokens_sha256=hashlib.sha256(sequence.cpu().numpy().tobytes()).hexdigest(),
    )
    print("timed", rep, name, result["event_tps"], flush=True)
    return result
