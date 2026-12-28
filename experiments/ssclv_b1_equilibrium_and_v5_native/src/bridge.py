"""Reduced rank draft heads and cached four-pass reference."""

import hashlib
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from data import check, digest, wiki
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
    return torch.cat(states, dim=0).float()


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


def prefill(m, ids):
    return m(
        input_ids=ids,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    ).past_key_values


def prepare(s):
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with (ROOT / "model.safetensors").open("rb") as fp:
        sha = hashlib.file_digest(fp, "sha256").hexdigest()
    check(
        sha == "58042494b1ed744d2aa2bf0e50cb095127e6d30e18afe3cb06068e13ecdfccee",
        "frozen model",
    )
    report = dict(weights_sha=sha, splits={})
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
        [capture(m.model, y)[2:5] for y in val[:2048].split(512)], 1
    ).double()
    fits = {}
    for depth in (2, 3):
        fits[depth], report["lambda_" + str(depth)] = fit(train[depth - 2], train[2])
    s.tokens = 2048
    return m, fits, report, corpus("test", 2688).cuda(), val[2048:].cuda()
