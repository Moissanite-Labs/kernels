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


from safetensors.torch import load_file


def prefill(m, ids):
    return m(
        input_ids=ids,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    ).past_key_values


def load():
    with (ROOT / "model.safetensors").open("rb") as fp:
        sha = hashlib.file_digest(fp, "sha256").hexdigest()
    check(
        sha == "58042494b1ed744d2aa2bf0e50cb095127e6d30e18afe3cb06068e13ecdfccee",
        "frozen model",
    )
    return runtime.load_packed(ROOT, "cuda")


def corpus(split, n):
    text, sha = wiki(split)
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids[:n])
    check(len(ids) == n, "length")
    return ids, dict(sha=sha, ids_sha=digest(ids.numpy().tobytes()), count=n)


def path(depth):
    return str(Path(os.environ["BLOCK_CACHE"]) / f"head{depth}.safetensors")


def prepare(s, depth):
    ids, info = corpus("test", 151552)
    fit = load_file(path(depth), device="cuda:0")
    return (
        load(),
        {depth: fit},
        dict(test=info, head_bytes=sum(v.nbytes for v in fit.values())),
        ids.cuda(),
    )


def predict(fit, x):
    z = F.layer_norm(x, (3072,))
    y = F.gelu(F.linear(z, fit["0.weight"], fit["0.bias"]))
    p = F.linear(y, fit["2.weight"], fit["2.bias"])
    return fit["vocab"].index_select(0, p.argmax().view(1)).reshape(1, 1)
