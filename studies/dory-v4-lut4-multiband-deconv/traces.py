"""Temporary teacher activations. Never serialise any parameters."""

import os
from pathlib import Path
from contextlib import ExitStack
import torch
import torch.nn.functional as F
from experiment import SPLITS, ids, check, read, save
from corpus import build

TMP = Path(os.environ["TMPDIR"]) / "activations"


def path(key):
    return TMP / (key + ".act")


def put(key, x):
    with path(key).open("ab") as f:
        x.contiguous().view(torch.int16).cpu().numpy().tofile(f)


def get(key, n=128):
    size = n * 256 * 3072
    check(path(key).stat().st_size == size * 2, key)
    return (
        torch.from_file(str(path(key)), dtype=torch.int16, size=size)
        .view(torch.bfloat16)
        .reshape(n, 256, 3072)
    )


def tag(i, p):
    return f"{i}_{p if 14 <= i < 38 else 0}"


def trace(i):
    return [
        (
            get("entry" + tag(i, p) if i in (0, 14, 38) else tag(i - 1, p)),
            get(tag(i, p)),
        )
        for p in range(4 if 14 <= i < 38 else 1)
    ]


def record(model, y):
    def hook(layer, args, kw, out):
        i = layer.layer_idx
        name = tag(i, kw.get("loop_idx", 0))
        if i in (0, 14, 38):
            put("entry" + name, args[0])
        put(name, out)

    with ExitStack() as stack:
        for layer in model.model.layers:
            stack.enter_context(layer.register_forward_hook(hook, with_kwargs=True))
        for j, batch in enumerate(y.split(8)):
            h = model.model(input_ids=ids(batch), num_loops=4)[0]
            put("teacher", h)
            print("recorded fold", j)
    for i in range(52):
        trace(i)


def greedy(model, data):
    # A fresh per-loop cache and independent greedy continuation for each prompt.
    pairs = ["eval_ood", "arc"]
    x = F.pad(torch.cat([data[k][:, :32] for k in pairs]), (1, 0), value=1).cuda()
    cache = None
    seq = []
    for _ in range(16):
        pred = model(
            input_ids=x,
            past_key_values=cache,
            use_cache=True,
            num_loops=4,
            kv_cache_mode="per_loop",
            logits_to_keep=1,
        )
        cache = pred.past_key_values
        x = pred.logits[:, -1].argmax(1, keepdim=True)
        seq.append(x)
    return {k: v.tolist() for k, v in zip(pairs, torch.cat(seq, 1).cpu().chunk(2))}


def run(src, data, report, out, sampler):
    y, manifest = build()
    if (out / "corpus.json").exists():
        check(read(out / "corpus.json") == manifest, "corpus drift")
    save(out / "corpus.json", manifest)
    TMP.mkdir(exist_ok=True)
    for f in TMP.glob("*.act"):
        f.unlink()
    model, _ = src.load("bf16")
    record(model, y)
    report["calibration"] = manifest["sha256"]
    report["greedy"] = greedy(model, data)
    print("greedy complete")

    def hook(layer, args, out):
        put("test" + key + str(len(outputs)), out)
        outputs.append(1)

    with model.model.layers[37].register_forward_hook(hook):
        for key in SPLITS:
            outputs = []
            model.model(input_ids=ids(data[key]), num_loops=4)
            check(len(outputs) == 4, key)
    from lens import extract

    hidden, _ = extract(model, {k: data[k] for k in SPLITS}, False)
    for k, v in hidden.items():
        put("hidden" + k, v)
    report["files"] = {p.name: p.stat().st_size for p in TMP.glob("*.act")}
