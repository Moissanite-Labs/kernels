"""Score all targets with the release head and cap. Greedy tokens use independent cached histories."""

from engine import *
from freeze import delta
import math, hashlib
from contextlib import nullcontext


def streamed():
    # The active layer alone is on device in addition to the tied head and small shared modules.
    m = teacher()
    c = m.model
    for mod in (
        c.embed_tokens,
        c.rotary_emb,
        c.per_layer_model_projection,
        c.per_layer_projection_norm,
        c.norm,
    ):
        push(mod)
    m.lm_head.weight = c.embed_tokens.weight

    class Host(torch.nn.Module):
        def __init__(self, emb):
            super().__init__()
            self.emb = emb

        def forward(self, idx):
            return (
                F.embedding(idx.cpu(), self.emb.weight).cuda()
                * self.emb.embed_scale.cuda()
            )

    c.embed_tokens_per_layer = Host(c.embed_tokens_per_layer)

    def register(layer):
        state = layer.state_dict()

        def up(mod, args):
            mod.load_state_dict(
                {k: v.cuda() for k, v in state.items()}, assign=True, strict=True
            )

        def drop(mod, args, y):
            mod.load_state_dict(state, assign=True, strict=True)

        layer.register_forward_pre_hook(up)
        layer.register_forward_hook(drop, always_call=True)

    for layer in c.layers:
        register(layer)
    return m


def greedy(m, prompts):
    qs = prompts["math"] + prompts["arc"]
    maximum = max(map(len, qs))
    check(maximum + 16 <= 512, "prompt length")
    ids = torch.tensor([[0] * (maximum - len(x)) + x for x in qs], device="cuda")
    mask = (
        torch.arange(maximum, device="cuda")[None, :]
        >= torch.tensor([maximum - len(x) for x in qs], device="cuda")[:, None]
    )
    tokens = []
    cache = None
    for j in range(16):
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)[:, -ids.size(1) :]
        out = m(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        check(torch.isfinite(out.logits).all(), "greedy")
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(ids)
        cache = out.cache
        mask = F.pad(mask, (0, 1), value=True)
    seq = torch.cat(tokens, 1).tolist()
    return dict(math=seq[:8], arc=seq[8:])


def batches(data, key):
    windows = data["eval"][key]
    if key == "long":
        # Match release batches including the extra context-independent row in the last batch.
        extra = next(iter(data["eval"]["wiki"]))
        windows = windows + [extra + data["eval"]["wiki"][1]]
        yield (*batch(windows[:1]), 512)
        for j in range(1, 32, 4):
            yield (*batch(windows[j : j + 4]), min(4, 32 - j) * 512)
    else:
        yield (*batch(windows), 2048)


def hidden(m, data, key):
    items = []
    for ids, _, n in batches(data, key):
        h = m.model(input_ids=ids.cuda(), use_cache=False).last_hidden_state
        items.append(h.flatten(0, 1)[:n].cpu())
    return torch.cat(items)


def scores(m, head, ref, h, y, width, stream):
    digest_all = hashlib.sha256()
    sums = []
    hashes = []
    for x, t, label in zip(h.split(128), ref.split(128), y.split(128), strict=True):
        z = capped(m.lm_head, x.cuda())
        check(torch.isfinite(z).all(), "nonfinite")
        raw = z.contiguous().cpu().view(torch.uint8).numpy()
        digest_all.update(raw)
        hashes.append(digest(raw))
        if stream is not None:
            stream.write(raw)
        r = capped(head, t.cuda())
        lp = r.float().log_softmax(-1)
        lq = z.float().log_softmax(-1)
        kl = (lp.exp() * (lp - lq)).sum(1, dtype=torch.float64)
        nll = -lq.gather(1, label.cuda()[:, None]).flatten()
        top = z.argmax(1) == r.argmax(1)
        sums.append(torch.stack([kl, nll, top], 1))

    def row(s):
        kl, nll, top = s.mean(0).tolist()
        return dict(kl=kl, ppl=math.exp(nll), top1_pct=100 * top, targets=len(s))

    s = torch.cat(sums)
    check(torch.isfinite(s).all(), "scores")
    return dict(
        **row(s),
        logit_sha256=digest_all.hexdigest(),
        windows=[row(w) for w in s.split(width)],
        logit_sha256_128=hashes,
    )


def run(data, arm):
    sel = read(RES / "selection.json")
    check(sel["data_sha256"] == sha(TMP / "data.json"), "freeze")
    winner = sel["winner"]
    keys = ("wiki", "math", "arc", "long")
    if arm == "teacher":
        m = streamed()
        continuations = greedy(m, data["prompts"])
        states = {}
        for k in keys:
            states[k] = hidden(m, data, k)
            print(k, states[k].shape)
        save_file(states, str(TMP / "reference.safetensors"))
        return dict(
            greedy=continuations, hashes={k: hash_tensor(v) for k, v in states.items()}
        )
    if arm == "reload":
        check(
            sha(TMP / "winner" / FILE) == read(RES / "storage.json")["model_sha256"],
            "file",
        )
    m = rt.load_packed(TMP / "winner" if arm == "reload" else A, "cuda")
    if arm not in ("reload", "A"):
        install(m, delta(arm))
    check(
        m.model.embed_tokens_per_layer.data.is_pinned()
        and m.lm_head.data is m.model.embed_tokens.data,
        "residency",
    )
    if arm == "reload":
        warm = read(RES / ("evaluate_" + winner + ".json"))["result"]
        proof = {}
        for k in keys:
            h = hidden(m, data, k)
            hashes = []
            maxdiff = 0.0
            digest_all = hashlib.sha256()
            with (TMP / (k + ".logits")).open("rb") as f:
                for j, x in enumerate(h.split(128)):
                    z = capped(m.lm_head, x.cuda())
                    raw = z.contiguous().cpu().view(torch.uint8).numpy()
                    digest_all.update(raw)
                    hashes.append(digest(raw))
                    buf = bytearray(raw.nbytes)
                    check(f.readinto(buf) == len(buf), "short logits")
                    original = torch.frombuffer(buf, dtype=z.dtype).view_as(z)
                    diff = (original.cuda().float() - z.float()).abs().amax().item()
                    check(math.isfinite(diff), "nonfinite difference")
                    maxdiff = max(maxdiff, diff)
                    check(
                        digest(buf) == warm[k]["logit_sha256_128"][j], f"warm {k} {j}"
                    )
                check(not f.read(1), "extra logits")
            check(len(hashes) == len(warm[k]["logit_sha256_128"]), "coverage")
            proof[k] = dict(
                logit_sha256_128=hashes,
                logit_sha256=digest_all.hexdigest(),
                targets=len(h),
                max_abs_logit_diff=maxdiff,
            )
            print(k, proof[k]["logit_sha256"], maxdiff)
        return proof
    continuations = greedy(m, data["prompts"])
    tf = read(RES / "evaluate_teacher.json")["result"]
    refs = changes("reference")
    head = teacher().lm_head.cuda()
    results = {}
    for k in keys:
        y = torch.tensor(data["eval"][k])
        check(hash_tensor(refs[k]) == tf["hashes"][k], "reference")
        with (
            (TMP / (k + ".logits")).open("wb") if arm == winner else nullcontext()
        ) as stream:
            result = scores(
                m, head, refs[k], hidden(m, data, k), y.flatten(), y.size(1), stream
            )
        if k in continuations:
            result.update(
                greedy=continuations[k],
                exact16=sum(
                    a == b
                    for a, b in zip(continuations[k], tf["greedy"][k], strict=True)
                ),
            )
        print(
            arm,
            k,
            result["kl"],
            result["ppl"],
            result["top1_pct"],
            result.get("exact16"),
        )
        results[k] = result
    return results
