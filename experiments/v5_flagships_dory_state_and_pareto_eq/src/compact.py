"""Throughput with mixed batches. Route only unresolved examples to the extra passes."""

import json
import torch
from pathlib import Path
from loops import train, examples, change, THRESHOLD, evaluate
from data import save, check, timed

import triton
import triton.language as tl


@triton.jit
def _active(A, H, OUT, N: tl.constexpr, LIMIT: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 8192)
    i = row * N + lane
    a = tl.load(A + i, lane < N, other=0).to(tl.float32)
    h = tl.load(H + i, lane < N, other=0).to(tl.float32)
    d = h - a
    tl.store(OUT + row, tl.sum(d * d, axis=0) >= LIMIT * N)


def packed_predict(m, x, adaptive):
    args = m.encode(x)
    a = m.step(torch.zeros_like(args[1]), *args)
    h = m.step(a, *args)
    if adaptive:
        # Compute one flag per query. Only the final answer state needs scattering.
        flags = torch.empty(len(x), device=x.device, dtype=torch.bool)
        _active[(len(x),)](
            a.contiguous(), h.contiguous(), flags, h.size(1) * h.size(2), THRESHOLD**2
        )
        active = torch.nonzero(flags).flatten()
        final = h[:, -1].contiguous()
        if len(active):
            # Recreate the parent indices as a view instead of gathering expanded int64 data.
            partial = m.encode(x.index_select(0, active))
            z = h.index_select(0, active)
            z = m.step(m.step(z, *partial), *partial)
            final.index_copy_(0, active, z[:, -1])
        depth = flags.to(torch.long) * 2 + 2
    else:
        final = m.step(m.step(h, *args), *args)[:, -1].contiguous()
        depth = torch.full((len(x),), 4, device=x.device, dtype=torch.long)
    return m.read(final), depth


BATCH = 512
REPEATS = 16


def predict(m, x, adaptive):
    args = m.encode(x)
    a = m.step(torch.zeros_like(args[1]), *args)
    h = m.step(a, *args)
    if adaptive:
        active = torch.nonzero(change(h, a) >= THRESHOLD**2).flatten()
        if len(active):
            partial = tuple(t.index_select(0, active) for t in args)
            z = h.index_select(0, active)
            z = m.step(m.step(z, *partial), *partial)
            h.index_copy_(0, active, z)
        depth = torch.full((len(x),), 2, device=x.device, dtype=torch.long)
        depth.index_fill_(0, active, 4)
    else:
        h = m.step(m.step(h, *args), *args)
        depth = torch.full((len(x),), 4, device=x.device, dtype=torch.long)
    return m.read(h[:, -1]), depth


def bench(s, m, test, seed, optimized):
    fn = packed_predict if optimized else predict
    size = len(test) if optimized else BATCH
    # Shuffle the order once. No route reads a label or batch index.
    perm = torch.randperm(
        len(test), generator=torch.Generator().manual_seed(4000 + seed)
    ).cuda()
    batches = test[perm, :9].split(size)
    result = dict(
        seed=seed, batch=size, permutation=perm.tolist(), repeats=REPEATS, runs=[]
    )
    for active in (False, True):
        for x in batches:
            fn(m, x, active)
    for j in range(5):
        for adaptive in (False, True)[:: 1 if j % 2 == 0 else -1]:
            predictions = []
            depths = []

            def generate():
                for _ in range(REPEATS):
                    for x in batches:
                        z, d = fn(m, x, adaptive)
                        predictions.append(z.argmax(-1))
                        depths.append(d)

            row = timed(s, len(test) * REPEATS, generate)

            def restore(values):
                stacked = torch.cat(values).view(REPEATS, -1)
                check(
                    torch.equal(stacked, stacked[:1].expand_as(stacked)),
                    "repeat equality",
                )
                return stacked[0, perm.argsort()].tolist()

            row.update(
                name="adaptive" if adaptive else "fixed",
                pred=restore(predictions),
                passes=restore(depths),
            )
            result["runs"].append(row)
            print(seed, j, row["name"], row["tps"], row["energy_tok_per_j"], flush=True)
    return result


def run(s, mode):
    optimized = mode == "fused"
    dataset, test, _ = examples()
    s.tokens = 0
    for seed in (11, 22, 33):
        ref = json.loads(Path(f"tasks-{seed}.json").read_text())["arms"]["B"]
        m = train("B", seed, dataset)
        s.tokens += len(dataset) * 4
        with torch.inference_mode():
            q = evaluate(m, test, "B")
            s.tokens += len(test)
            check(q == ref["quality"], "training replay changed")
            out = bench(s, m, test, seed, optimized)
            out["quality"] = q
        prefix = "fused" if optimized else "compact"
        save(f"{prefix}-{seed}.json", out)
        del m
