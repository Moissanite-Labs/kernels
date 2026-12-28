import hashlib
import sys

import torch
import torch.nn.functional as F
from data import check, save, timed

import gc
import time
from contextlib import contextmanager
from packing import kernel
from bridge import prepare, predict, runtime, prefill


def fingerprint_prefix(cache, length):
    h = hashlib.sha256()
    for store in (
        cache.conv_states,
        cache.recurrent_states,
        cache.key_cache,
        cache.value_cache,
    ):
        for k, t in sorted(store.items()):
            if store is cache.key_cache or store is cache.value_cache:
                t = t[:, :, :length]
            h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def live(s, m, fits, report, ids, validation, mode):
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
                if record:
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
            return m.lm_head(net.norm_f(h))[0].float()

        logits = torch.zeros(131072, device="cuda")

        def commit(z):
            logits.copy_(z)
            tok.copy_(z.argmax().reshape(1, 1))
            pos.add_(1)

        def fixed():
            x, _, h = first()
            commit(head(round_k(h, x, 3))[0])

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

        def graph(fn):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn()
            return g

        full = graph(fixed)
        reset(prompts[0])
        full.replay()
        gold = logits.clone()
        reset(prompts[0])
        ref = (
            m(
                input_ids=tok,
                past_key_values=cache,
                use_cache=True,
                num_loops=4,
                kv_cache_mode="per_loop",
                logits_to_keep=1,
            )
            .logits[0, 0]
            .float()
        )
        check(torch.equal(gold, ref), "fixed logits")
        stores = (cache.conv_states, cache.recurrent_states)
        dynamic = [
            (kind, key, t)
            for kind, store in enumerate(stores)
            for key, t in store.items()
        ]
        report["state_bytes"] = sum(t.nbytes for _, _, t in dynamic)
        report["prompts"] = [p.tolist() for p in prompts]
        path = f"ssclv-{mode}.json"
        runs = report["runs"] = []

        def fingerprint():
            h = hashlib.sha256()
            for store in (*stores, cache.key_cache, cache.value_cache):
                for k, t in sorted(store.items()):
                    h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            return h.hexdigest()

        def fixed_run(j, rep):
            reset(prompts[j])
            output = torch.empty(128, dtype=torch.long, device="cuda")

            def generate():
                for dest in output.unbind():
                    full.replay()
                    dest.copy_(tok[0, 0])

            row = timed(s, 128, generate)
            check(pos.item() == 160, "fixed position")
            row.update(
                name="fixed",
                prompt=j,
                rep=rep,
                ids=output.tolist(),
                state=fingerprint(),
            )
            runs.append(row)
            print("fixed", j, rep, row["tps"])
            save(path, report)

        def experiment(depth, gamma, calibration=False):
            width = gamma + 1
            name = f"p{depth}g{gamma}"
            # Slots 1..width are post-input states. Slot zero is the clean prefix.
            hist = {
                (kind, k): t.new_empty(width + 1, *t.shape) for kind, k, t in dynamic
            }
            bases = torch.empty(1, width, 3072, dtype=torch.bfloat16, device="cuda")
            states = torch.empty_like(bases)
            proposed = pos.new_empty(gamma)
            verified = pos.new_empty(width)
            start = pos.clone()
            cursor = pos.clone()

            def early(k):
                return k < 38 or 52 <= k < 52 * depth

            def snapshot():
                start.copy_(pos)
                cursor.zero_()
                for kind, k, t in dynamic:
                    hist[kind, k][0].copy_(t)

            def shallow(bonus):
                x = net.embed_tokens(tok)
                for layer in net.layers[:14]:
                    x = layer(x, cache=cache, slot=layer.layer_idx)
                h = x
                for k in range(depth):
                    h = round_k(h, x, k, record=depth == 3 and k == 2 and not bonus)
                bases.index_copy_(1, cursor, x)
                states.index_copy_(1, cursor, h)
                if not bonus:
                    z = head(predict(fits[depth], h))[0]
                    if depth == 3:
                        advance()
                    tok.copy_(z.argmax().reshape(1, 1))
                    proposed.index_copy_(0, cursor, tok.view(1))
                pos.add_(1)
                cursor.add_(1)
                for kind, k, t in dynamic:
                    if early(k):
                        hist[kind, k].index_copy_(0, cursor, t.unsqueeze(0))

            def restore():
                pos.copy_(start)
                if mode == "scalar":
                    ids = start + torch.arange(width, device="cuda")
                    for store in (cache.key_cache, cache.value_cache):
                        for k, t in store.items():
                            if not early(k):
                                t.index_fill_(2, ids, 0)
                for kind, k, t in dynamic:
                    if not early(k):
                        t.copy_(hist[kind, k][0])

            # Append-only KV slots are invisible above the logical position.
            # Reprocess the tail from the clean prefix, overwriting draft KV.
            def verify(scalar=mode == "scalar"):
                with chunked(net, ops, cache, width, hist, scalar):
                    h = states
                    for k in range(depth, 4):
                        h = round_k(h, bases, k)
                    verified.copy_(head(h).argmax(-1))

            def commit_prefix():
                for kind, k, t in dynamic:
                    t.copy_(hist[kind, k].index_select(0, cursor)[0])
                pos.copy_(start + cursor)
                if mode == "scalar":
                    future = (cache.axis >= pos).view(1, 1, -1, 1)
                    for store in (cache.key_cache, cache.value_cache):
                        for t in store.values():
                            t.masked_fill_(future, 0)
                tok.copy_(verified.index_select(0, cursor - 1).view(1, 1))

            reset(prompts[0])
            snapshot()
            for _ in range(gamma):
                shallow(False)
            shallow(True)
            restore()
            verify()
            cursor.fill_(1)
            commit_prefix()
            stream.synchronize()
            trial = fingerprint_prefix(cache, 33)
            reset(prompts[0])
            full.replay()
            parity = trial == fingerprint_prefix(cache, 33)
            report.setdefault("first_commit", {})[name] = parity
            print("first commit", name, parity, flush=True)
            check(depth != 3 or len(writes) == 11, "write count")
            pre = graph(snapshot)
            draft = graph(lambda: shallow(False))
            bonus = graph(lambda: shallow(True))
            rollback = graph(restore)
            late = graph(verify)
            commit_graph = graph(commit_prefix)
            print("captured", name, torch.cuda.memory_allocated() // 2**20, flush=True)

            def measure(prompt, j, rep, length):
                reset(prompt)
                output = torch.empty(length, dtype=torch.long, device="cuda")
                cycles = []
                stamps = []

                # Disjoint synchronized wall intervals include all host decisions.
                def mark():
                    stream.synchronize()
                    return time.monotonic()

                def generate():
                    used = 0
                    while used + width <= length:
                        a = mark()
                        pre.replay()
                        b = mark()
                        for _ in range(gamma):
                            draft.replay()
                        bonus.replay()
                        c = mark()
                        rollback.replay()
                        d = mark()
                        late.replay()
                        e = mark()
                        p = proposed.tolist()
                        v = verified.tolist()
                        accept = next((i for i in range(gamma) if p[i] != v[i]), gamma)
                        count = accept + 1
                        cursor.fill_(count)
                        commit_graph.replay()
                        output[used : used + count].copy_(verified[:count])
                        used += count
                        f = mark()
                        cycles.append(
                            dict(
                                draft=p,
                                verify=v,
                                accepted=accept,
                                ms=[
                                    (y - x) * 1000
                                    for x, y in zip((a, b, c, d, e), (b, c, d, e, f))
                                ],
                            )
                        )
                    a = mark()
                    for dest in output[used:].unbind():
                        full.replay()
                        dest.copy_(tok[0, 0])
                    stamps.extend([length - used, (mark() - a) * 1000])

                row = timed(s, length, generate)
                check(pos.item() == 32 + length, "commit position")
                row.update(
                    name=name,
                    depth=depth,
                    gamma=gamma,
                    prompt=j,
                    rep=rep,
                    ids=output.tolist(),
                    state=fingerprint(),
                    cycles=cycles,
                    flush=stamps,
                )
                rate = sum(t["accepted"] for t in cycles) / (gamma * len(cycles))
                print(
                    name,
                    j,
                    rep,
                    len(cycles),
                    rate,
                    row["tps"],
                    row["state"][:12],
                    flush=True,
                )
                return row, rate

            if mode == "scalar" and name == "p3g3":
                # Compare the restored state to a fresh reference after every
                # commit. The shadow run never supplies data to timed decoding.
                def tensors():
                    for field in (
                        "conv_states",
                        "recurrent_states",
                        "key_cache",
                        "value_cache",
                    ):
                        for k, t in sorted(getattr(cache, field).items()):
                            yield field + "." + str(k), t

                def audit(verifier):
                    reset(prompts[0])
                    used = 0
                    cuts = []
                    while used + width <= 128:
                        pre.replay()
                        for _ in range(gamma):
                            draft.replay()
                        bonus.replay()
                        rollback.replay()
                        verifier.replay()
                        p, v = proposed.tolist(), verified.tolist()
                        size = next(
                            (i + 1 for i in range(gamma) if p[i] != v[i]), width
                        )
                        cursor.fill_(size)
                        commit_graph.replay()
                        used += size
                        cuts.append((size, fingerprint_prefix(cache, 32 + used)))
                    for _ in range(128 - used):
                        full.replay()
                    actual = {k: t.clone() for k, t in tensors()}
                    reset(prompts[0])
                    parity = []
                    total = 0
                    for size, sha in cuts:
                        for _ in range(size):
                            full.replay()
                        total += size
                        parity.append(sha == fingerprint_prefix(cache, 32 + total))
                    for _ in range(128 - used):
                        full.replay()
                    diff = {}
                    for k, t in tensors():
                        z = actual[k]
                        if not torch.equal(t.view(torch.uint8), z.view(torch.uint8)):
                            diff[k] = [
                                int((t != z).sum()),
                                (t.float() - z.float()).abs().max().item(),
                            ]
                    s.tokens += 256
                    return dict(parity=parity, diff=diff)

                vector = graph(lambda: verify(False))
                report["audit"] = {"vector": audit(vector), "scalar": audit(late)}
                print(
                    "state differences",
                    [
                        (k, len(v["diff"]), sum(v["parity"]))
                        for k, v in report["audit"].items()
                    ],
                    flush=True,
                )
                del vector
                save(path, report)

            if calibration:
                prompt = torch.cat((validation.new_tensor([1]), validation[:32]))
                row, rate = measure(prompt, -1, 0, 128)
                report["screen"] = row
                save(path, report)
                return rate
            for rep in range(3):
                for j in range(3):
                    row, _ = measure(prompts[j], j, rep, 128)
                    runs.append(row)
                    ref = next(
                        z for z in runs if z["name"] == "fixed" and z["prompt"] == j
                    )
                    print(
                        "state parity",
                        ref["state"] == row["state"],
                        "tokens",
                        sum(a == b for a, b in zip(ref["ids"], row["ids"])),
                    )
                    save(path, report)
            stream.synchronize()

        for rep in range(3):
            for j in range(3):
                fixed_run(j, rep)
        rate = experiment(2, 4, True)
        for depth in [3, 2] if rate >= 0.70 else [3]:
            for gamma in (3, 4, 6, 8):
                gc.collect()
                torch.cuda.empty_cache()
                experiment(depth, gamma)
    stream.synchronize()


@contextmanager
def chunked(net, ops, cache, width, hist, scalar):
    """Batch packed weights. Keep the scalar recurrent and attention operations."""
    linear = runtime.PackedLinear.forward
    fp = torch.nn.Linear.forward
    attention_type = type(
        next(t.mixer for t in net.layers if t.layer_type == "full_attention")
    )
    delta_type = type(
        next(t.mixer for t in net.layers if t.layer_type == "linear_attention")
    )
    attention = attention_type.forward
    conv = ops.causal_conv1d_step
    recur = ops.gdp_recurrence
    saved = delta_type.forward
    current = []

    def packed(layer, x):
        x = x.contiguous()
        check(x.shape[:2] == (1, width), "chunk rank")
        y = x.new_empty(1, width, layer.out_features)
        rc = kernel()(
            *(
                z.data_ptr() if z is not None else None
                for z in (x, layer.signs, layer.data, layer.scales, layer.levels, y)
            ),
            layer.out_features,
            layer.in_features,
            width,
            torch.cuda.current_stream().cuda_stream,
        )
        check(rc == 0, "chunk launch")
        return y if layer.bias is None else y + layer.bias

    def fp_linear(layer, x):
        # Preserve the reference GEMV rounding of unfused conditioning adapters.
        if x.ndim == 3 and x.shape[1] == width:
            return torch.cat([fp(layer, t) for t in x.split(1, dim=1)], 1)
        return fp(layer, x)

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

    def delta(layer, x, *, slot, **kw):
        current[:] = [slot, 0]
        return saved(layer, x, slot=slot, **kw)

    def ring(*args):
        z, state = conv(*args)
        current[1] += 1
        hist[0, current[0]][current[1]].copy_(state)
        return z, state

    def sequential(*args, initial_state, **kw):
        out = []
        state = initial_state
        for i in range(width):
            z, state = recur(
                *(a[:, i : i + 1].contiguous() for a in args), initial_state=state, **kw
            )
            hist[1, current[0]][i + 1].copy_(state)
            out.append(z)
        return torch.cat(out, 1), state

    # Keep the exact scalar execution shapes for reductions and nonlinearities.
    norm_type = type(net.norm_f)
    norm = norm_type.forward
    update_type = type(net.state_update)
    update = update_type.forward

    def row_norm(layer, x):
        if x.ndim == 3 and x.shape[1] == width:
            return torch.cat([norm(layer, t) for t in x.split(1, dim=1)], 1)
        return norm(layer, x)

    def row_update(layer, *xs):
        return torch.cat(
            [update(layer, *items) for items in zip(*(x.split(1, 1) for x in xs))], 1
        )

    def row_delta(layer, x, *, slot, **kw):
        # Project all positions together. Run the original cache code on one row
        # at a time, then batch the output projection across all rows.
        names = ("z_proj", "v_proj", "k_proj", "q_proj", "b_proj", "a_proj")
        mapped = [getattr(layer, k) for k in names]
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
            for proj in [*mapped, layer.out_proj]:
                del proj.forward
        return layer.out_proj(torch.cat(result, 1))

    runtime.PackedLinear.forward = packed
    torch.nn.Linear.forward = fp_linear
    attention_type.forward = attend
    if scalar:
        norm_type.forward = row_norm
        update_type.forward = row_update
        delta_type.forward = row_delta
    else:
        delta_type.forward = delta
        ops.causal_conv1d_step = ring
        ops.gdp_recurrence = sequential
    try:
        yield
    finally:
        runtime.PackedLinear.forward = linear
        torch.nn.Linear.forward = fp
        attention_type.forward = attention
        delta_type.forward = saved
        norm_type.forward = norm
        update_type.forward = update
        ops.causal_conv1d_step = conv
        ops.gdp_recurrence = recur


def run(s, mode):
    m, fits, report, ids, val = prepare(s)
    torch.cuda.empty_cache()
    live(s, m, fits, report, ids, val, mode)
