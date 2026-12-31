"""Shared task encoding and locked decode policy, no model imports."""

import hashlib
import importlib.util
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path.home() / "hf-releases/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv"
CORPUS = ROOT / "bench/real_workloads.json"
POLICY = dict(max_depth=8, max_branch=3, min_match=3)
LIMIT = 512
EOS = (2, 11)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_lookup():
    path = RELEASE / "v4_turbo/lookup.py"
    if sha(path) != "269d888f439d877de0d276cee56709658c9607c86f6a83158c43cf2a11a05dc4":
        raise ValueError("unrecognized PLD")
    spec = importlib.util.spec_from_file_location("release_lookup", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cases(offline=False):
    path = RELEASE / "tokenizer.json"
    if sha(path) != "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7":
        raise ValueError("tokenizer changed")
    codec = Tokenizer.from_file(str(path))
    for row in json.loads(CORPUS.read_text()):
        msg = (
            "<|im_start|>user\n"
            + row["prompt"]
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        ids = [1] + codec.encode(msg, add_special_tokens=False).ids
        entry = (row["name"], row["regime"], ids)
        if offline:
            target = codec.encode(row["reference"], add_special_tokens=False).ids
            if any(t in EOS for t in target):
                raise ValueError("unexpected EOS")
            yield (*entry, (target + [11])[:LIMIT])
        else:
            yield entry
