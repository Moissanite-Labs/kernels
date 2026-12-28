import torch
import turbo
from data import check, digest, timed, save
from quality import split, free
from profile_run import forward
from models import Source


def trial(s, src, key, prompt, mode):
    model, _ = src.load("v4" if key == "turbo" else key.removesuffix("_cached"), True)
    warm = forward(model, prompt)
    pre = forward(model, prompt)
    if key == "turbo":
        turbo.install(model)
    model(
        input_ids=warm.logits[0, -1].argmax().view(1, 1),
        past_key_values=warm.past_key_values,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    )
    del warm
    if mode == "final" and key in ("turbo", "bnb_cached"):
        model.model.precompute_loop_conditioning(4)
    logits = []

    def hook(layer, args, out):
        logits.append(out.clone())

    handle = model.lm_head.register_forward_hook(hook)
    runner = src.rt.GraphDecode(
        model, pre.logits[0, -1].argmax().view(1, 1), pre.past_key_values, 64
    )
    handle.remove()
    check(len(logits) == 1, "logit capture")
    z = logits[0].flatten()
    buf = z.new_empty(64, z.numel())
    ids = []

    def generate():
        for dest in buf.unbind():
            ids.append(runner.step())
            dest.copy_(z)

    row = timed(s, 64, generate)
    tokens = torch.cat(ids).flatten()
    check(torch.equal(tokens, buf.argmax(1)), "tokens")
    host = buf.cpu()
    row.update(
        arm=key,
        ids=tokens.tolist(),
        logit_hash=digest(host.view(torch.uint8).numpy().tobytes()),
    )
    return row, host


def run(s, mode):
    src = Source("hybrid")
    report = dict(runs=[])
    windows = split(src, report, "test", 180224, 2048)
    arms = ("v4", "nf", "turbo", "bnb")
    if mode == "final":
        arms += ("bnb_cached",)
    for rep in range(6):
        prompt = torch.cat((torch.tensor([1]), windows[rep, :32])).cuda()[None]
        obs = {}
        for key in arms[rep % len(arms) :] + arms[: rep % len(arms)]:
            row, obs[key] = trial(s, src, key, prompt, mode)
            row.update(round=rep, prompt=prompt.flatten().tolist())
            report["runs"].append(row)
            print(rep, key, row["tps"], row["energy_tok_per_j"])
            free()
        delta = (obs["v4"].float() - obs["turbo"].float()).abs().max().item()
        print("max_abs", delta)
        report.setdefault("max_abs", []).append(delta)
        save("decode-" + mode + ".json", report)
