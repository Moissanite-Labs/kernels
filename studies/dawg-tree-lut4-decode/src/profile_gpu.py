"""Guarded profiling on a real committed prefix, separate from scored trials."""

from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import live_gpu
from live_gpu import b, require, instrument

clock = time.monotonic


def pytorch_rows(layer, inputs, torch):
    """Four rows per shape. Preserve the v4 pair order and warp reductions.
    Use double for one multiply-add then cast to float after every addition.
    """
    k = layer.in_features
    rows = 4
    mat = inputs.reshape(-1, k).float()
    scales = layer.scales[:rows].repeat_interleave(64, 1)
    if layer.signs is not None:
        x = (mat * layer.signs.float()).reshape(-1, 64)
        for bit in [1, 2, 4, 8, 16, 32]:
            p, q = x.view(-1, 2, bit).unbind(1)
            x = torch.stack([p + q, p - q], dim=1)
        x = x.view(-1, k) * 0.125
        raw = layer.data[:1].permute(0, 4, 1, 3, 2).contiguous().view(rows, -1)
        indices = torch.stack([raw & 15, raw >> 4], dim=-1).long().view(rows, k)
        weights = (layer.levels[indices].float() * scales.float()).half()
        lanes, pair = 128, 2
    else:
        x = mat
        weights = (layer.data[:rows].float() * scales.float()).half().float().bfloat16()
        lanes, pair = 32, 4
    x = x.double().view(len(mat), -1, lanes, pair)
    w = weights.double().view(rows, -1, lanes, pair)
    acc = torch.zeros((len(mat), rows, lanes), dtype=torch.float32, device=x.device)
    for i in range(x.size(1)):
        for j in range(pair):
            acc = (acc.double() + x[:, i, None, :, j] * w[None, :, i, :, j]).float()
    z = acc.view(len(mat), rows, -1, 32)
    for shift in (16, 8, 4, 2, 1):
        z = z[..., :shift] + z[..., shift:]
    z = z[..., 0]
    result = (
        z[..., 0] if lanes == 32 else (z[..., 0] + z[..., 2]) + (z[..., 1] + z[..., 3])
    )
    result = result.bfloat16()
    if layer.bias is not None:
        result = result + layer.bias[:rows]
    return result


def event_series(torch, call, repeats, n):
    stream = torch.cuda.current_stream()
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(n):
            call()
    graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    events[0].record()
    for e in events[1:]:
        graph.replay()
        e.record()
    stream.synchronize()
    return [x.elapsed_time(y) for x, y in zip(events, events[1:])]


def micro(model, runtime, tree, lib, torch, out):
    records = []
    seen = set()
    torch.manual_seed(71)
    for layer in model.modules():
        if type(layer) is not runtime.PackedLinear:
            continue
        key = (layer.signs is None, layer.in_features, layer.out_features)
        if key in seen:
            continue
        seen.add(key)
        x = torch.randn((1, 16, key[1]), device="cuda", dtype=torch.bfloat16)
        ref = pytorch_rows(layer, x, torch)
        baseline = torch.cat([layer(t) for t in x.split(1, dim=1)], dim=1)[0]
        record = dict(shape=key, trials={})
        for k in (1, 2, 4, 8, 12, 16):
            y = tree.project(lib, layer, x[:, :k])[0]
            diff = (y.view(torch.uint8) != baseline[:k].view(torch.uint8)).sum().item()
            torch_diff = (
                (
                    y[:, :4].contiguous().view(torch.uint8)
                    != ref[:k].contiguous().view(torch.uint8)
                )
                .sum()
                .item()
            )
            require(
                diff == torch_diff == 0,
                f"projection mismatch {key} {k} {diff} {torch_diff}",
            )
            trial = dict(
                v4_bytes=y.nbytes,
                torch_bytes=ref[:k].nbytes,
                v4_diff=diff,
                torch_diff=torch_diff,
            )
            if k in (1, 8, 12, 16):
                # Repeat smaller matrices inside the graph to amortize launch.
                n = 16 if key[2] * key[1] < 40_000_000 else 2
                trial.update(
                    calls=n,
                    ms=event_series(
                        torch, lambda: tree.project(lib, layer, x[:, :k]), 5, n
                    ),
                )
                if k == 1:
                    trial["scalar_ms"] = event_series(
                        torch, lambda: layer(x[:, :1]), 5, n
                    )
            record["trials"][k] = trial
        records.append(record)
        print("micro", key, flush=True)
        (out / "micro.json").write_text(json.dumps(records))


class Sections:
    """Record transitions by external device events inside a diagnostic graph."""

    def __init__(self, torch):
        self.torch = torch
        self.points = None
        self.label = None

    def switch(self, name):
        prior = self.label
        if self.points is not None:
            e = self.torch.cuda.Event(enable_timing=True, external=True)
            e.record()
            self.points.append((name, e))
            self.label = name
        return prior

    def wrap(self, fn, label):
        def tracked(*args, **kwargs):
            key = label(*args) if callable(label) else label
            prior = self.switch(key)
            result = fn(*args, **kwargs)
            self.switch(prior)
            return result

        return tracked

    @contextmanager
    def scopes(self, tree):
        # Projection intervals include rotate, lookup, ordered dot, and bias.
        owner = tree.Branches
        old = (tree.project, owner.attend, owner._write_path, owner.delta, owner.commit)

        def fmt(lib, layer, x):
            return "lut4" if layer.signs is not None else "w8"

        tree.project = self.wrap(tree.project, fmt)
        att = instrument(
            owner.attend,
            [
                ("mask = (", 'switch("mask")\n        mask = ('),
                ("out.append(", 'switch("sdpa")\n        out.append('),
                (
                    "return layer.o_proj(",
                    'switch("attention_other")\n    return layer.o_proj(',
                ),
            ],
            switch=self.switch,
        )
        owner.attend = self.wrap(att, "attention_other")
        owner._write_path = self.wrap(owner._write_path, "kv")
        owner.delta = self.wrap(owner.delta, "gdp")
        owner.commit = self.wrap(owner.commit, "restore")
        try:
            yield
        finally:
            tree.project, owner.attend, owner._write_path, owner.delta, owner.commit = (
                old
            )


def capture(s, fn, torch, sections, captures, points):
    stream = torch.cuda.current_stream()
    a = clock()
    s.reset()
    fn()
    s.reset()
    stream.synchronize()
    mid = clock()
    graph = torch.cuda.CUDAGraph()
    if sections:
        sections.points = []
    with torch.cuda.graph(graph, stream=stream):
        if sections:
            sections.switch("other")
        fn()
        if sections:
            sections.switch("end")
    t = clock()
    if sections:
        points.append(sections.points)
        sections.points = None
    s.reset()
    graph.replay()
    stream.synchronize()
    captures.append([fn.__name__, a, mid, t, clock()])
    return graph


def diagnostic(s, k, native, runtime, tree, lib, torch, observed, marked):
    from contextlib import nullcontext
    from dawg_tree import DAWG, walk
    from workloads import POLICY, EOS

    captures, points = [], []
    sections = Sections(torch) if marked else None
    s.capture = lambda fn: capture(s, fn, torch, sections, captures, points)
    with sections.scopes(tree) if marked else nullcontext():
        buf, graph, restore = tree.capture_tree(s, k, native, runtime, lib)
    del s.capture
    times, devices = [], []
    for j in range(1 + (3 if marked else 7)):
        s.reset()
        dawg = DAWG(s.ids)
        begin, verified, chosen, done = [
            torch.cuda.Event(enable_timing=True) for _ in range(4)
        ]
        torch.cuda.synchronize()
        t0 = clock()
        prop = dawg.draft_tree(max_nodes=k, **POLICY)
        t1 = clock()
        buf.stage(prop)
        t2 = clock()
        begin.record()
        graph.replay()
        verified.record()
        t3 = clock()
        preds = buf.verified.tolist()
        t4 = clock()
        result = walk(prop, preds.__getitem__, EOS)
        buf.selected.fill_(result.accepted_node_indices[-1])
        chosen.record()
        restore.replay()
        done.record()
        for token in result.emitted:
            dawg.extend(token)
        t5 = clock()
        torch.cuda.synchronize()
        t6 = clock()
        require(
            preds == observed[3]
            and list(result.emitted) == observed[1]
            and list(result.accepted_node_indices) == observed[2][2],
            "diagnostic diverged",
        )
        if j:
            times.append(
                dict(
                    wall=[t0, t1, t2, t3, t4, t5, t6],
                    verify_ms=begin.elapsed_time(verified),
                    commit_ms=chosen.elapsed_time(done),
                )
            )
            if marked:
                devices.append(
                    [
                        [
                            [a, ev.elapsed_time(stop)]
                            for (a, ev), (_, stop) in zip(seq, seq[1:])
                        ]
                        for seq in points
                    ]
                )
    return dict(captures=captures, times=times, devices=devices)


def profiles(model, s, native, runtime, tree, lib, torch, raw, out, mode):
    from v4_turbo import decode

    s.full = s.capture(s.scalar)
    for k in (8, 12, 16):
        trace = raw["runs"]["tree" + str(k)]["trace"]
        prefix = []
        for idx, entry in enumerate(trace):
            d = entry[2]
            if d and len(set(d[1])) < len(d[1]):
                break
            prefix.extend(entry[1])
        else:
            raise RuntimeError("select a task with branched verification")
        s.reset()
        for target in prefix:
            s.full.replay()
            require(s.current.item() == target, "diagnostic prefix")
        ids, initial = s.ids, s.initial
        s.ids = ids + prefix
        s.initial = [(t, t.clone()) for t, _ in initial]
        try:
            record = dict(
                mode=mode,
                width=k,
                task=raw["name"],
                step=idx,
                prefix=len(prefix),
                nodes=len(d[0]),
                position=len(s.ids) - 1,
                emitted=entry[1],
            )
            for marked, key in [(False, "control"), (True, "instrumented")]:
                record[key] = diagnostic(
                    s, k, native, runtime, tree, lib, torch, entry, marked
                )
                gc.collect()
                torch.cuda.empty_cache()
                print(mode, k, key, record[key]["times"][0], flush=True)
            (out / f"{mode}-{k}.json").write_text(json.dumps(record))
        finally:
            s.ids, s.initial = ids, initial
    del s.full


def execute(tasks, out, uid, torch):
    import tree_runtime as tree
    from v4_turbo import decode, native

    lib = tree.kernels()
    runtime = decode.load_runtime(b.RELEASE)
    native.library()
    model = runtime.load_packed(b.RELEASE, "cuda")
    native.prepare(model, runtime)
    # Use the first structured prompt with real multi-branch steps at all K.
    for name, family, ids, _ in tasks:
        if family == "structured":
            raw = json.loads(
                (Path(os.environ["INITIAL_RUN"]) / (name + ".json")).read_text()
            )
            if all(raw["runs"]["tree" + str(k)]["branched"] for k in (8, 12, 16)):
                break
    else:
        raise RuntimeError("no structured forks in traces")
    s = decode.Session(model, ids, b.LIMIT)
    native.install(model, runtime)
    stage = os.environ["STAGE"]
    if stage == "profile":
        micro(model, runtime, tree, lib, torch, out)
    elif stage == "profile_opt":
        import fast_tree

        fast_tree.install(tree, model, runtime, native, lib, torch, out)
    else:
        raise RuntimeError("unknown stage")
    profiles(model, s, native, runtime, tree, lib, torch, raw, out, stage)


def worker(out, uid):
    require(
        os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") == "1", "missing host guard"
    )
    tasks = b.validate()
    os.environ.update(
        TRITON_DEFAULT_FP_FUSION="1", CUDA_ARCH="86", CUDA_VISIBLE_DEVICES=uid
    )
    import torch

    props = torch.cuda.get_device_properties(0)
    require("3080" in props.name and (props.major, props.minor) == (8, 6), "GPU")
    sys.path.insert(0, str(b.RELEASE))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        execute(tasks, out, uid, torch)
    stream.synchronize()
    gc.collect()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    receipt = dict(
        gpu=props.name,
        plan_sha256=b.sha(b.PLAN),
        source=b.sha(HERE),
        allocated_after=torch.cuda.memory_allocated(),
        reserved_after=torch.cuda.memory_reserved(),
    )
    (out / "summary.json").write_text(json.dumps(receipt, indent=2))
    require(
        receipt["allocated_after"] == 0 and receipt["reserved_after"] < 50 * 2**20,
        "profile teardown",
    )


if __name__ == "__main__":
    live_gpu.HERE = HERE
    b.worker = worker
    live_gpu.main()
