"""Prefill once per cell, capture eight greedy tokens, replay an immutable prefix."""
import gc
import torch
import torch.nn.functional as F

from spec45 import ARMS, ROPE, KALMAN, ZORN, STEPS, require
import mixers45 as mix
import zorn45


def layout(d, depth, length):
    # One common embedding. Dense controls reference the *same* expansion.
    matrices = (depth*9+1)*d*d
    dense, packed = matrices*2, matrices//16 + (2*depth+1)*32
    emb = 2*d*d
    obs = depth * 4*(d//16)*(27*d//4)
    mha = depth * 8*d*d
    cap = length+STEPS
    weights = {ROPE:emb+dense+mha, KALMAN:emb+dense+obs, ZORN:emb+packed+obs}
    caches = {ROPE:(depth*4*d+64*4)*cap, KALMAN:depth*5*d, ZORN:depth*5*d}
    return dict(d=d, layers=depth, L=length, m=1, steps=STEPS, ffn_width=3*d,
                matrix_bytes={'dense':dense, 'packed':packed}, weight_bytes=weights,
                cache_bytes=caches, resident_weight_bytes=emb+dense+packed+obs+mha)


def norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1.e-5)


def ffn(x, up, down):
    a, b = F.linear(norm(x), up).chunk(2, -1)
    return x + F.linear(F.silu(a)*b, down)


class Stack:
    def __init__(self, d, depth, device):
        self.d, self.depth, self.gpu = d, depth, device == 'cuda'
        gen = torch.Generator(device=device).manual_seed(45117+d)
        def weight(n, k, dtype):
            return torch.empty((n,k), device=device, dtype=dtype).uniform_(
                -k**-.5, k**-.5, generator=gen)
        # Allocate largest arrays first and keep both representations resident.
        self.maps = [(zorn45.make(d, 6*d, device, 45000+i*2),
                      zorn45.make(3*d, d, device, 45001+i*2)) for i in range(depth)]
        self.head = zorn45.make(d, d, device, 45999)
        self.full = [(a.dense(), b.dense()) for a,b in self.maps]
        self.out = self.head.dense()
        self.embed = torch.empty((d,d), device=device, dtype=torch.float16).normal_(generator=gen)
        # Equal head width (64) in RoPE across all four widths.
        self.rope = [(weight(3*d, d, torch.float16), weight(d, d, torch.float16))
                     for _ in range(depth)]
        # Low-rank projections on both sides of the full d/4-head observer.
        # Parameters, GEMVs, state, gains, rates and adjoint stay FP32.
        r = d//16
        self.kalman = [tuple(weight(n, k, torch.float32) for n,k in
                              ((r,d), (15*d//4,r), (r,d), (d,r))) for _ in range(depth)]
        self.bytes = sum(z.nbytes for rows in (self.maps, self.full, self.kalman, self.rope)
                         for pair in rows for z in pair) + sum(
                             z.nbytes for z in (self.head, self.out, self.embed))

    def observer(self, x, state, i, prefill):
        a, b, c, d = self.kalman[i]
        projected = F.linear(F.linear(norm(x.float()), a), b)
        y, state = (mix.advance(projected, state) if self.gpu
                    else mix.reference(projected, state, prefill))
        return x + F.linear(F.linear(y, c), d).half(), state

    def prefill(self, prompt, rope, logits_only=False):
        x = self.embed.index_select(0, prompt)
        cap = len(prompt)+STEPS
        table = mix.angles(cap, x.device) if rope else None
        states = []
        for i in range(self.depth):
            if rope:
                a, b = self.rope[i]
                kv = x.new_empty(2, self.d//64, cap, 64)
                y = mix.attention(F.linear(norm(x), a), table, kv, 0, False)
                x = x + F.linear(y, b)
                del y
                states.append(kv)
            else:
                state = mix.zeros(self.d, x.device)
                for chunk in x.split(128 if self.gpu else len(x)):
                    out, state = self.observer(chunk, state, i, True)
                    chunk.copy_(out)
                states.append(state)
            for chunk in x.split(128):
                chunk.copy_(ffn(chunk, *self.full[i]))
        logits = F.linear(norm(x[-1:]), self.out)
        if logits_only:
            return logits[0]
        token = logits.argmax(-1)
        return token, table, states, len(prompt)

    def step(self, token, table, states, pos, arm):
        x = self.embed.index_select(0, token)
        for i in range(self.depth):
            if arm == ROPE:
                a, b = self.rope[i]
                y = mix.attention(F.linear(norm(x), a), table, states[i], pos, self.gpu)
                x = x + F.linear(y, b)
            else:
                x, states[i] = self.observer(x, states[i], i, False)
            if arm == ZORN:
                up, down = self.maps[i]
                act = up.apply(norm(x)[0], 'up')
                x = down.apply(act, 'down', x[0])[None]
            else:
                x = ffn(x, *self.full[i])
        if arm == ZORN:
            return self.head.apply(norm(x)[0], 'out')
        return F.linear(norm(x), self.out)[0]

    def chain(self, prefix, arm, forced=None):
        # Initial state tensors are immutable. Each graph invocation overwrites
        # all RoPE tail slots before reading them. Reads stop at pos inclusive.
        token, table, initial, pos = prefix
        states = list(initial)
        logits, ids = [], []
        for t in range(STEPS):
            if forced is not None and t:
                token = forced[t-1]
            y = self.step(token, table, states, pos+t, arm)
            token = y.argmax().reshape(1)
            logits.append(y)
            ids.append(token)
        return logits, ids


def compare(a, b):
    x, y = torch.stack(a).float(), torch.stack(b).float()
    return float(((x-y).norm(dim=-1)/y.norm(dim=-1).clamp_min(1e-8)).max())


def capture(model, prefix, arm):
    eager, ids = model.chain(prefix, arm)
    generated = torch.cat(ids).tolist()
    require(bool(torch.isfinite(torch.stack(eager)).all()), 'nonfinite logits')
    probe = dict(generated=generated, first=int(prefix[0].item()), graph=False)
    if model.gpu:
        # Warm all paths on this same non-default stream before capture.
        model.chain(prefix, arm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs, next_ids = model.chain(prefix, arm)
        graph.replay()
        graph.replay()
        diff = compare(outputs, eager)
        require(diff < .001 and torch.cat(next_ids).tolist() == generated,
                f'graph replay mismatch {arm} {diff}')
        probe.update(graph=True, replay_max_relative=diff)
        return graph, probe, (outputs, next_ids)
    return None, probe, (eager, ids)


def cell(model, length, run, order):
    d, z = model.d, model.depth
    record = layout(d, z, length)
    require(record['resident_weight_bytes'] == model.bytes, 'weight footprint mismatch')
    prompt = torch.randint(d, (length,), generator=torch.Generator().manual_seed(4550)).to(run.device)
    if run.gpu:
        torch.cuda.reset_peak_memory_stats()
    r = model.prefill(prompt, True)
    k = model.prefill(prompt, False)
    for arm, pre in [(ROPE, r), (KALMAN, k)]:
        table = pre[1]
        actual = sum(t.nbytes for group in pre[2] for t in group)
        require(record['cache_bytes'][arm] == actual+(table.nbytes if table is not None else 0),
                'cache footprint mismatch')
    ref, ids = model.chain(k, KALMAN)
    packed, _ = model.chain(k, ZORN, ids)
    err = compare(packed, ref)
    require(err < .03, f'packed vs expanded logits {err}')
    record['matched_input_max_relative'] = err
    if length == 256:
        # Verify append semantics against a complete new causal evaluation.
        reprefill = {}
        for arm, prefix in ((ROPE,r), (KALMAN,k), (ZORN,k)):
            truth = model.prefill(torch.cat((prompt, prefix[0])), arm == ROPE, logits_only=True)
            actual = model.step(prefix[0], prefix[1], list(prefix[2]), length, arm)
            reprefill[arm] = compare([actual], [truth])
        require(all(0 <= v < .03 for v in reprefill.values()), f'cache mismatch {reprefill}')
        record['step_vs_reprefill'] = reprefill
    probes, graphs, keep = {}, {}, {}
    for arm in ARMS:
        graphs[arm], probes[arm], keep[arm] = capture(model, r if arm == ROPE else k, arm)
        run.check()
    record['probes'] = probes
    if run.gpu:
        from runtime45 import measure
        record['windows'] = measure(run, graphs, order, d)
        record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        for graph in graphs.values():
            graph.reset()
        run.check()
    return record


@torch.no_grad()
def sweep(run, cells, phase, dest):
    previous = None
    for order, (d, depth, length) in enumerate(cells):
        from spec45 import key
        name = key(d, depth, length)
        phase(name)
        if (d, depth) != previous:
            if previous:
                del model
                gc.collect()
                if run.gpu:
                    torch.cuda.empty_cache()
            model = Stack(d, depth, run.device)
            previous = (d, depth)
            run.check()
        dest[name] = cell(model, length, run, order)
        run.sync()
        run.check()
