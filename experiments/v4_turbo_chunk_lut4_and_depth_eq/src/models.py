"""Local checkpoint interfaces. Temporary blocks live outside the results tree."""

import os, sys, json, importlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from data import hub, check
from packing import Linear, compress, had, GAUSS


def read(f):
    return json.loads(f.read_text())


class Store:
    def __init__(self, root):
        index = root / "model.safetensors.index.json"
        self.paths = read(index)["weight_map"] if index.exists() else {}
        self.root = root
        self.open = {}

    def __getitem__(self, key):
        path = self.root / self.paths.get(key, "model.safetensors")
        if path not in self.open:
            self.open[path] = safe_open(path, framework="pt", device="cpu")
        return self.open[path].get_tensor(key)


class Fetch(nn.Module):
    def __init__(self, weight, embedding=False):
        super().__init__()
        self.table = weight
        self.embedding = embedding
        self.register_buffer(
            "weight", torch.empty(0, device="cuda", dtype=torch.bfloat16)
        )

    def forward(self, x):
        return (
            self.table[x.cpu()].cuda()
            if self.embedding
            else F.linear(x, self.table.cuda(non_blocking=True))
        )


class Source:
    def __init__(self, mode):
        self.hybrid = mode == "hybrid"
        self.revision = (
            "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
            if self.hybrid
            else "cb83b363e8cbef0b2345a5f656eee0c5fc820146"
        )
        (root,) = hub.glob("models--*/snapshots/" + self.revision)
        self.base = Store(root)
        self.root = Path(os.environ[mode.upper() + "_ROOT"])
        self.release = Store(self.root)
        self.recipe = read(self.root / "config.json")["lut4_config"]
        self.seeds = self.recipe["diagonal_seeds"]
        self.pins = set(self.recipe.get("w8", []))
        self.extra = (
            set(read(Path(__file__).with_name("inventory.json")))
            if self.hybrid
            else set()
        )
        self.extended = self.extra | self.seeds.keys() | self.pins
        self.cache = Path(os.environ["BLOCK_CACHE"]) / mode
        self.cache.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(self.root))
        self.rt = importlib.import_module(os.environ[mode.upper() + "_RUNTIME"])
        self.base_arm = "v4" if self.hybrid else "v3"
        check(
            len(self.seeds) + len(self.pins) == (231 if self.hybrid else 238),
            "projection count",
        )

    def convert(self, arm, alpha, rms, skip=()):
        h = had()
        paths = sorted(self.extended if arm.startswith("all") else self.seeds)
        print("pack", arm, len(paths), flush=True)
        for j, p in enumerate(paths):
            if p in skip:
                continue
            nf = (
                arm.endswith("nf")
                or p == "model.layers.51.loop_conditioning.adapter_gate"
            )
            seed = None if nf else self.seeds.get(p, 200001 + j)
            levels = self.recipe.get("books", {}).get(p, GAUSS)
            parts = compress(
                self.base[p + ".weight"],
                rms[p],
                alpha[p] if isinstance(alpha, dict) else alpha,
                seed,
                levels,
                h,
                self.hybrid,
            )
            save_file(
                {k: t for k, t in zip("qsdv", parts) if t is not None},
                str(self.cache / (arm + "-" + p + ".safetensors")),
            )

    def packed(self, arm, p):
        if (
            p == "model.embed_tokens"
            or arm == self.base_arm
            or (not arm.startswith("all") and p not in self.seeds)
        ):
            w8 = p not in self.seeds
            q = self.release[p + (".qweight_i8" if w8 else ".qindices_u4")]
            s = self.release[p + ".scales_f16"]
            d = (
                None
                if w8
                else self.rt.diagonal(q.shape[1] * 2, self.seeds[p], "cpu").half()
            )
            v = torch.tensor(
                [0.0] if w8 else self.recipe.get("books", {}).get(p, GAUSS),
                dtype=torch.float16,
            )
            return q, s, d, v
        with safe_open(
            self.cache / (arm + "-" + p + ".safetensors"), framework="pt"
        ) as ck:
            return tuple(ck.get_tensor(k) if k in ck.keys() else None for k in "qsdv")

    def load(self, arm, decode=False, causal=True):
        if self.hybrid:
            m = self.rt.architecture(self.root, read(self.base.root / "config.json"))
        else:
            m = self.rt.architecture(self.root, "cuda")
            m.model.config.is_causal = causal
            for layer in m.model.layers:
                layer.self_attn.is_causal = causal
        packed = arm != "bf16"
        mapped = set(
            self.extended if arm.startswith("all") else self.seeds.keys() | self.pins
        )
        if self.hybrid:
            mapped.update(("lm_head", "model.embed_tokens"))
        params = dict(m.named_parameters())
        check(params.keys() == self.base.paths.keys(), "parameter names")
        total = sum(x.numel() for x in params.values())
        size = 0
        moved = 0
        # Prefer shared recurrent weights for residency. BF16 singleton
        # projections are copied from their host views at each use.
        for name, param in params.items():
            p, leaf = name.rsplit(".", 1)
            mod = m.get_submodule(p)
            if packed and p in mapped and leaf == "weight":
                continue
            w = self.base[name]
            check(w.shape == param.shape and w.dtype == torch.bfloat16, name)
            size += w.nbytes
            stream = False
            if (
                not packed
                and leaf == "weight"
                and p.startswith("model.layers.")
                and p.endswith("_proj")
            ):
                i = int(p.split(".")[2])
                if self.hybrid:
                    stream = ".mixer." in p and (
                        not 14 <= i < 38
                        or (not decode and p.endswith(("up_proj", "down_proj")))
                    )
                else:
                    stream = i >= (8 if decode else 0)
            if p == "model.embed_tokens" or stream:
                parent, child = p.rsplit(".", 1)
                if decode and self.hybrid and stream:
                    w = w.pin_memory()
                setattr(
                    m.get_submodule(parent), child, Fetch(w, p == "model.embed_tokens")
                )
                moved += w.nbytes
            else:
                mod.register_parameter(
                    leaf, nn.Parameter(w.cuda(), requires_grad=False)
                )
        if packed:
            for p in sorted(mapped):
                if arm == "bnb" and p in self.seeds:
                    if (
                        "BNB_PATH" in os.environ
                        and os.environ["BNB_PATH"] not in sys.path
                    ):
                        sys.path.append(os.environ["BNB_PATH"])
                    import bitsandbytes as bnb

                    w = self.base[p + ".weight"]
                    parent, _, leaf = p.rpartition(".")
                    bias = getattr(m.get_submodule(p), "bias", None)
                    with torch.device("meta"):
                        layer = bnb.nn.Linear4bit(
                            w.size(1),
                            w.size(0),
                            bias=False,
                            compute_dtype=torch.bfloat16,
                            compress_statistics=False,
                            quant_type="nf4",
                        )
                    layer.weight = bnb.nn.Params4bit(
                        w,
                        requires_grad=False,
                        compress_statistics=False,
                        quant_type="nf4",
                        blocksize=64,
                        module=layer,
                    )
                    layer.cuda()
                    layer.bias = bias
                    size += layer.weight.nbytes + layer.weight.quant_state.absmax.nbytes
                    setattr(m.get_submodule(parent), leaf, layer)
                    continue
                q, sc, d, book = self.packed(arm, p)
                check(params[p + ".weight"].shape == (len(q), sc.shape[1] * 64), p)
                size += (
                    q.nbytes
                    + sc.nbytes
                    + (book.nbytes if q.dtype != torch.int8 else 0)
                    + (d.nbytes if d is not None else 0)
                )
                parent, _, leaf = p.rpartition(".")
                if p == "model.embed_tokens":
                    layer = self.rt.PackedEmbedding(
                        q.cuda(), sc.cuda(), None, book.cuda(), torch.bfloat16
                    )
                else:
                    layer = Linear(
                        (q, sc, d, book),
                        getattr(m.get_submodule(p), "bias", None),
                        self.rt.expand,
                        decode,
                    )
                setattr(m.get_submodule(parent) if parent else m, leaf, layer)
        check(not any(t.is_meta for t in m.parameters()), "incomplete weights")
        print(
            "loaded",
            arm,
            "MiB",
            round(torch.cuda.memory_allocated() / 2**20),
            "offloaded",
            moved // 2**20,
            flush=True,
        )
        return m.train(False), dict(
            params=total,
            bytes=size,
            bits=8 * size / total,
            coverage=len(self.extra & mapped) if packed else 0,
        )
