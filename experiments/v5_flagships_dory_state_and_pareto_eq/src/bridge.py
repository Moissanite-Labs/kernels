"""Fit three maps at the third pass. The backbone stays frozen throughout."""

import hashlib
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from data import check, digest, save, timed, wiki
from tokenizers import Tokenizer

ROOT = Path(os.environ["HYBRID_ROOT"])
sys.path.append(str(ROOT))
import importlib

runtime = importlib.import_module(os.environ["HYBRID_RUNTIME"])


def tail(net, x):
    c = net.loop_conditions(4)[4]
    check(len(net.layers[38:]) == 14, "output depth")
    for layer in net.layers[38:]:
        x = layer(x, cond=c, slot=layer.layer_idx)
    return net.norm_f(x)


def capture(net, y):
    states = []
    seam = net.loop_seam
    original = seam.exit

    def hook(x, *args):
        if not states:
            states.append(x.cpu())
        z = original(x, *args)
        states.append(z.cpu())
        return z

    seam.exit = hook
    try:
        h = net(input_ids=F.pad(y[:-1], (1, 0), value=1)[None].cuda(), num_loops=4)[0]
    finally:
        del seam.exit
    check(
        len(states) == 5 and torch.equal(tail(net, states[-1].cuda()), h), "tail replay"
    )
    base, state = states[0].cuda(), states[3].cuda()
    c = net.loop_conditions(4)[3]
    u = state + base
    z = seam.entry(u, base, c)
    for layer in net.layers[14:38]:
        if layer.layer_type != "mlp":
            z = layer(z, cond=c, loop_idx=3, num_loops=4)
    short = original(state, net.state_update(state, z, u), c, 3)
    return torch.cat([*states, short.cpu()], dim=0).float(), h[0].cpu()


def fit(x, y):
    a, b = x.mean(0), y.mean(0)
    X, Y = x - a, y - b
    u, d, vt = torch.linalg.svd(X, full_matrices=False)
    lam = 0.01 * d.square().mean()
    projected = u.T @ (Y - X)
    basis = torch.linalg.svd(
        projected * (d / (d.square() + lam).sqrt())[:, None], full_matrices=False
    ).Vh
    v = basis[:256].contiguous()
    left = vt.T @ ((d / (d.square() + lam))[:, None] * (projected @ v.T))
    return tuple(z.float().contiguous().cuda() for z in (a, b, left, v)), lam.item()


def predict(fit, x):
    if fit is None:
        return x
    a, b, *weights = fit
    z = x.float() - a
    residual = (z @ weights[0]) @ weights[1]
    return (z + b + residual).bfloat16()


def compare(m, x, ref, y):
    parts = []
    for i in range(0, 512, 32):
        sl = slice(i, i + 32)
        z = m.lm_head(x[sl].cuda()).float()
        p = m.lm_head(ref[sl].cuda()).float().log_softmax(-1)
        q = z.log_softmax(-1)
        top = z.topk(2).values
        parts.append(
            torch.stack(
                (
                    z.argmax(-1),
                    top[:, 0] - top[:, 1],
                    (p.exp() * (p - q)).sum(-1, dtype=torch.double),
                    -q.gather(1, y[sl, None].cuda()).flatten(),
                )
            ).cpu()
        )
        del z, p, q
    return dict(zip(("top", "margin", "kl", "nll"), torch.cat(parts, dim=1).numpy()))


def probes(m, states, h, y, fits):
    ref = compare(m, h, h, y)
    rows = {}
    for key, fit in {"identity": None, **fits}.items():
        z = predict(fit, states[5 if key == "short" else 3].cuda().bfloat16())
        out = tail(m.model, z[None])[0].cpu()
        row = compare(m, out, h, y)
        rows[key] = dict(
            ppl=math.exp(float(row["nll"].mean())),
            kl=float(row["kl"].mean()),
            matches=int((row["top"] == ref["top"]).sum()),
        )
        if key == "256":
            data = dict(
                margin=row["margin"].tolist(),
                cosine=F.cosine_similarity(states[2], states[3], dim=-1).tolist(),
                flip=(row["top"] != ref["top"]).tolist(),
                nll=row["nll"].tolist(),
                kl=row["kl"].tolist(),
                ref_nll=ref["nll"].tolist(),
            )
    return dict(
        bridges=rows, reference=math.exp(float(ref["nll"].mean())), positions=data
    )


def cuts(p):
    result = {}
    for name in ("cosine", "margin"):
        # Strict comparison handles ties at the third validation error.
        bad = sorted((x for x, f in zip(p[name], p["flip"]) if f), reverse=True)
        result[name] = bad[2] if len(bad) > 2 else -1.0e9
    result["stress"] = sorted(p["cosine"])[255]
    return result


def prefill(m, ids):
    return m(
        input_ids=ids,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    ).past_key_values


def live(s, m, fits, thresholds, ids, report):
    fit = fits["256"]
    # One fixed-capacity cache. Repopulate every slot from a fresh prefill per run.
    prompts = [
        torch.cat((ids.new_tensor([1]), ids[j : j + 32])) for j in (512, 1024, 1536)
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        net = m.model
        cond = net.loop_conditions(4)
        pos = torch.tensor([32], device="cuda")
        tok = prompts[0][-1:].view(1, 1).clone()
        cache = prefill(m, prompts[0][None, :32])
        # Warm the single-vector path before any capture.
        prefill_warm = prefill(m, prompts[0][None, :32])
        m(
            input_ids=tok,
            past_key_values=prefill_warm,
            use_cache=True,
            num_loops=4,
            kv_cache_mode="per_loop",
            logits_to_keep=1,
        )
        del prefill_warm
        cache.position = pos
        cache.axis = torch.arange(160, device="cuda")
        for store in (cache.key_cache, cache.value_cache):
            for key, v in store.items():
                store[key] = F.pad(v, (0, 0, 0, 128))

        def reset(prompt):
            fresh = prefill(m, prompt[None, :32])
            for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
                for key, t in getattr(cache, attr).items():
                    source = getattr(fresh, attr)[key]
                    if attr in ("key_cache", "value_cache"):
                        t.zero_()
                        t[:, :, :32].copy_(source)
                    else:
                        t.copy_(source)
            pos.fill_(32)
            tok.copy_(prompt[-1:])

        # Reuse pass three's projected writes with pass four's own accumulator.
        ops = sys.modules[type(net).__module__]
        recur = ops.gdp_recurrence
        writes = {}

        def round_k(state, base, k, short=False, record=False):
            u = state + base
            x = u if k == 0 else net.loop_seam.entry(u, base, cond[k])
            for layer in net.layers[14:38]:
                if short and layer.layer_type == "mlp":
                    continue

                def tapped(*args, **kw):
                    slot = layer.layer_idx + 156
                    if slot not in writes:
                        writes[slot] = [torch.empty_like(a) for a in args]
                    for buf, a in zip(writes[slot], args):
                        buf.copy_(a)
                    return recur(*args, **kw)

                if record:
                    ops.gdp_recurrence = tapped
                x = layer(
                    x,
                    cond=cond[k],
                    cache=cache,
                    slot=layer.layer_idx + 52 * k,
                    loop_idx=k,
                    num_loops=4,
                )
                ops.gdp_recurrence = recur
            return net.loop_seam.exit(state, net.state_update(state, x, u), cond[k], k)

        def first(record=False):
            x = net.embed_tokens(tok)
            for layer in net.layers[:14]:
                x = layer(x, cache=cache, slot=layer.layer_idx)
            h = round_k(x, x, 0)
            h2 = round_k(h, x, 1)
            return x, h2, round_k(h2, x, 2, record=record)

        def head(h):
            for layer in net.layers[38:]:
                h = layer(h, cond=cond[4], cache=cache, slot=layer.layer_idx)
            return m.lm_head(net.norm_f(h))[0, 0].float()

        logits = torch.zeros(131072, device="cuda")
        score = torch.zeros((), device="cuda")
        base = torch.zeros(1, 1, 3072, dtype=torch.bfloat16, device="cuda")
        h3 = torch.zeros_like(base)

        def commit(z):
            logits.copy_(z)
            tok.copy_(z.argmax().reshape(1, 1))
            pos.add_(1)

        def fixed():
            x, _, h = first()
            commit(head(round_k(h, x, 3)))

        def begin():
            x, h2, h = first(True)
            base.copy_(x)
            h3.copy_(h)
            score.copy_(F.cosine_similarity(h2.float(), h.float(), dim=-1).squeeze())

        def fourth():
            commit(head(round_k(h3, base, 3)))

        def copy_kv():
            for store in (cache.key_cache, cache.value_cache):
                for key, t in store.items():
                    if key >= 156:
                        t.index_copy_(2, pos, store[key - 52].index_select(2, pos))

        def advance():
            copy_kv()
            for slot, args in writes.items():
                ring = cache.conv_states[slot]
                ring.copy_(
                    torch.cat(
                        [ring[..., 1:], cache.conv_states[slot - 52][..., -1:]], -1
                    )
                )
                old = cache.recurrent_states[slot]
                _, updated = recur(*args, initial_state=old, output_final_state=True)
                old.copy_(updated)

        def transfer():
            advance()
            tok.copy_(logits.argmax().reshape(1, 1))
            pos.add_(1)

        def keep():
            for t, b in suffix:
                t.copy_(b)
            short = round_k(h3, base, 3, True)
            commit(head(predict(fits["short"], short)))

        def snapshots(test):
            return [
                (t, torch.empty_like(t))
                for store in (cache.conv_states, cache.recurrent_states)
                for key, t in store.items()
                if test(key)
            ]

        suffix = snapshots(lambda k: 38 <= k < 52)
        last = snapshots(lambda k: k >= 156)
        report["cache"] = dict(
            kv_pairs=sum(k >= 156 for k in cache.key_cache),
            dynamic_tensors=len(last),
            tail_tensors=len(suffix),
        )
        check(last and suffix and report["cache"]["kv_pairs"], "cache inventory")

        def speculate():
            for t, b in suffix:
                b.copy_(t)
            logits.copy_(head(predict(fit, h3)))
            pair = logits.topk(2).values
            score.copy_(pair[0] - pair[1])

        def accept():
            copy_kv()
            tok.copy_(logits.argmax().reshape(1, 1))
            pos.add_(1)

        def reject():
            # The fallback overwrites speculative KV at the current position.
            for t, b in suffix:
                t.copy_(b)
            fourth()

        def graph(fn):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn()
            return g

        full, early, late, trial, yes, no, keep_graph, transfer_graph = [
            graph(fn)
            for fn in (fixed, begin, fourth, speculate, accept, reject, keep, transfer)
        ]
        reset(prompts[0])
        full.replay()
        gold = logits.clone()
        reset(prompts[0])
        ref = (
            m(
                input_ids=prompts[0][-1:].view(1, 1),
                past_key_values=cache,
                use_cache=True,
                num_loops=4,
                kv_cache_mode="per_loop",
                logits_to_keep=1,
            )
            .logits[0, 0]
            .float()
        )
        check(torch.equal(gold, ref), "baseline parity")
        for reject_margin in (True, False):
            reset(prompts[0])
            early.replay()
            if reject_margin:
                trial.replay()
                no.replay()
            else:
                late.replay()
            check(torch.equal(gold, logits), "fallback parity")

        def step(name):
            if name == "fixed":
                full.replay()
                return False
            early.replay()
            trial.replay()
            take = score.item() > thresholds["margin"]
            (routes[name] if take else no).replay()
            return take

        check(len(writes) * 2 == len(last), "projected writes")
        routes = {"skip": yes, "keep": keep_graph, "transfer": transfer_graph}
        names = ["fixed", *routes]
        print(report["cache"], flush=True)
        runs = report["live"] = []
        for j, prompt in enumerate([] if report["isolate"] else prompts):
            for name in names[j:] + names[:j]:
                reset(prompt)
                output = torch.empty(128, dtype=torch.long, device="cuda")
                flags = []

                def generate(output=output, flags=flags, name=name):
                    for dest in output.unbind():
                        flags.append(step(name))
                        dest.copy_(tok[0, 0])

                row = timed(s, 128, generate)
                check(pos.item() == 160, "position")
                row.update(
                    name=name,
                    prompt=j,
                    ids=output.tolist(),
                    exit=flags,
                    peak_mib=max(
                        a.memory_mib
                        for a in s.samples
                        if row["start"] <= a.t <= row["end"]
                    ),
                )
                runs.append(row)
                print(j, name, sum(flags), row["tps"], flush=True)
            save("isolate.json" if report["isolate"] else "hybrid.json", report)

        # Condition on identical held-out text. Retain each policy's own state.
        def forced(name, prompt, seq, labels, teacher=None):
            reset(prompt)
            flags = []
            zs = []
            for i, t in enumerate(seq):
                tok.copy_(t)
                if name not in names:
                    early.replay()
                    take = i % 2 == 0
                    if take:

                        def selected(every=False):
                            for attr, tag in (
                                ("conv_states", "ring"),
                                ("recurrent_states", "delta"),
                                ("key_cache", "kv"),
                                ("value_cache", "kv"),
                            ):
                                if every or tag in name or "all" in name:
                                    for key, t in getattr(cache, attr).items():
                                        if key >= 156:
                                            yield t

                        saved = [(t, t.clone()) for t in selected(True)]
                        if name.startswith("short"):
                            short = round_k(h3, base, 3, True)
                        elif name.startswith("transfer"):
                            advance()
                        elif name == "copy-kv":
                            copy_kv()
                        changed = [(t, t.clone()) for t in selected()]
                        for state_tensor, v in saved:
                            state_tensor.copy_(v)
                        round_k(h3, base, 3)
                        for state_tensor, v in changed:
                            state_tensor.copy_(v)
                        h = (
                            predict(fits["short"], short)
                            if name == "short-read"
                            else predict(fit, h3)
                        )
                        commit(head(h))
                    else:
                        late.replay()
                else:
                    take = step(name)
                flags.append(take)
                zs.append(logits.clone())
            lp = torch.stack(zs).log_softmax(-1)
            ref = lp if teacher is None else teacher
            s.tokens += len(seq)
            return lp, dict(
                exit=flags,
                top=lp.argmax(-1).tolist(),
                kl=(ref.exp() * (ref - lp)).sum(-1).tolist(),
                nll=(-lp.gather(1, labels[:, None])).flatten().tolist(),
            )

        report["forced"] = {}
        for j in range(0 if report["isolate"] else 4):
            prefix = ids[2048 + j * 160 : 2048 + (j + 1) * 160]
            prompt = torch.cat((ids.new_tensor([1]), prefix[:32]))
            teacher = None
            for name in names:
                lp, row = forced(name, prompt, prefix[31:159], prefix[32:160], teacher)
                if teacher is None:
                    teacher = lp
                report["forced"].setdefault(name, []).append(row)
            del teacher, lp
        # Replay exactly the baseline's generated prefix to isolate feedback.
        report["feedback"] = {}
        for j, prompt in enumerate([] if report["isolate"] else prompts):
            gold = next(
                r["ids"] for r in runs if r["name"] == "fixed" and r["prompt"] == j
            )
            labels = ids.new_tensor(gold)
            seq = torch.cat([prompt[-1:], labels[:-1]])
            for name in names[1:]:
                reset(prompt)
                output = []
                flags = []
                for t in seq:
                    tok.copy_(t)
                    flags.append(step(name))
                    output.append(tok.clone())
                s.tokens += len(seq)
                report["feedback"].setdefault(name, []).append(
                    dict(ids=torch.cat(output).flatten().tolist(), exit=flags)
                )
        save("isolate.json" if report["isolate"] else "hybrid.json", report)
        if report["isolate"]:
            report["ablation"] = {}
            args = (prompts[0], ids[543:671], ids[544:672])
            repair, row = forced("repair", *args)
            report["ablation"]["repair"] = row
            for name in (
                "copy-kv",
                "freeze-ring",
                "freeze-delta",
                "freeze-ring-delta",
                "short-ring",
                "short-delta",
                "short-kv",
                "short-all",
                "short-read",
                "transfer-ring",
                "transfer-delta",
                "transfer-all",
            ):
                _, row = forced(name, *args, repair)
                report["ablation"][name] = row
            save("isolate.json" if report["isolate"] else "hybrid.json", report)
    stream.synchronize()


def run(s, mode):
    check(mode in ("hybrid", "isolate"), "mode")
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with (ROOT / "model.safetensors").open("rb") as fp:
        sha = hashlib.file_digest(fp, "sha256").hexdigest()
    check(
        sha == "58042494b1ed744d2aa2bf0e50cb095127e6d30e18afe3cb06068e13ecdfccee",
        "frozen model",
    )
    report = dict(isolate=mode == "isolate", weights_sha=sha, splits={})
    m = runtime.load_packed(ROOT, "cuda")

    def corpus(split, n):
        text, sha = wiki(split)
        ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids[:n])
        report["splits"][split] = dict(
            sha=sha, ids_sha=digest(ids.numpy().tobytes()), count=n
        )
        return ids

    val = corpus("validation", 2560)
    train = torch.cat(
        [capture(m.model, y)[0][3:6] for y in val[:2048].split(512)], 1
    ).double()
    fits = {}
    for key, i in (("256", 0), ("short", 2)):
        fits[key], report["lambda_" + key] = fit(train[i], train[1])
    report["validation"] = probes(m, *capture(m.model, val[2048:]), val[2048:], fits)
    thresholds = report["thresholds"] = cuts(report["validation"]["positions"])
    test = corpus("test", 2688)
    report["test"] = probes(m, *capture(m.model, test[:512]), test[:512], fits)
    print(report["test"]["bridges"], thresholds, flush=True)
    save("isolate.json" if report["isolate"] else "hybrid.json", report)
    s.tokens = 3072
    torch.cuda.empty_cache()
    live(s, m, fits, thresholds, test.cuda(), report)
