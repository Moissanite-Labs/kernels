import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn

home = Path.home()
hub = home / ".cache/huggingface/hub"
rev = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
src = Path(os.environ["SOURCE"])
base = Path(os.environ["PREVIOUS"])
root = Path(os.environ["STAGE"])
tmp = root / ".work"
sys.path.append(str(base))
import dory_lut4 as v3


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_text())


def save(p, data):
    Path(p).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenizer():
    return Tokenizer.from_file(str(src / "tokenizer.json"))


def corpus(split):
    import pyarrow.parquet as pq

    p = next(
        (
            hub
            / "datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1"
        ).glob(split + "-*.parquet")
    )
    data = "\n\n".join(pq.read_table(p, columns=["text"])["text"].to_pylist())
    ids = tokenizer().encode(data, add_special_tokens=False).ids
    return torch.tensor(ids), digest(p)


class Source:
    def __init__(self):
        self.keys = read(src / "model.safetensors.index.json")["weight_map"]
        self.shards = {p: safe_open(src / p, framework="pt") for p in set(self.keys.values())}

    def __getitem__(self, name):
        return self.shards[self.keys[name]].get_tensor(name)


class CPUEmbedding(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w

    def forward(self, ids):
        return self.w[ids.cpu()].to(ids.device)


class Stream(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w.pin_memory()

    def forward(self, x):
        return F.linear(x, self.w.to(x.device, non_blocking=True))


def bf16(evaluation=False):
    source = Source()
    model = v3.architecture(base, read(src / "config.json"))
    check(set(source.keys) == set(dict(model.named_parameters())), "BF16 inventory mismatch")
    streamed = [i for i in range(52) if i < 14 or i >= 38] + [15, 17, 20, 22, 24, 27, 29, 31, 34, 36]
    if not evaluation:
        streamed = [i for i in range(52) if i < 14 or i >= 38]
    suffixes = (
        ("up_proj", "down_proj")
        if evaluation
        else ("up_proj", "down_proj", "v_proj", "out_proj", "z_proj")
    )
    moved = 0
    for name, param in list(model.named_parameters()):
        w = source[name]
        check(w.shape == param.shape and w.dtype == torch.bfloat16, name)
        path, leaf = name.rsplit(".", 1)
        module = model.get_submodule(path)
        if name == "model.embed_tokens.weight":
            model.model.embed_tokens = CPUEmbedding(w)
        elif (
            any(path.startswith(f"model.layers.{i}.mixer.") for i in streamed)
            and path.endswith(suffixes)
            and leaf == "weight"
        ):
            parent, child = path.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, Stream(w))
            moved += w.nbytes
        else:
            module.register_parameter(leaf, nn.Parameter(w.cuda(), requires_grad=False))
    print("streamed MiB", moved / 2**20, "resident MiB", torch.cuda.memory_allocated() / 2**20)
    return model.eval()


def load(arm, evaluation=False):
    if arm == "bf16":
        return bf16(evaluation)
    if arm == "v3":
        return v3.load_packed(base, "cuda")
    import dory_lut4_v4 as runtime

    return runtime.load_packed(root if arm == "v4" else tmp / arm, "cuda")
