"""Dory 2.0 packed adaptive LUT4 inference, group size 64.

CUDA decodes one token with a single warp-local Walsh transform and packed
dot product per tile. CPU and MPS use PyTorch with bounded dense tiles.
"""

import ctypes as ct
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F


@lru_cache(None)
def library():
    # Compile from the adjacent source. Never load a shared object from the release.
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "project.so"
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-arch=sm_86",
                "-O3",
                "--shared",
                "-Xcompiler=-fPIC,-Wall,-Wextra,-Werror",
                "-Werror",
                "all-warnings",
                str(Path(__file__).with_name("project.cu")),
                "-o",
                str(dest),
            ],
            check=True,
        )
        lib = ct.CDLL(str(dest))
        lib.launch.argtypes = [ct.c_void_p] * 6 + [ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_void_p]
        lib.launch.restype = ct.c_int
        return lib


def fused(x, layer, raw=False):
    x = x.contiguous()
    n, k = layer.out_features, layer.in_features
    if x.numel() != k or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("Expected one BF16 device vector")
    mode = 2 + int(raw) if layer.signs is None else int(raw)
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32 if raw else x.dtype)
    args = (x, layer.signs, layer.data, layer.scales, layer.levels, y)
    with torch.cuda.device(x.device):
        rc = library().launch(
            *(a.data_ptr() if a is not None else None for a in args),
            n,
            k,
            mode,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    if rc:
        raise RuntimeError(f"Device launch error {rc}")
    return y


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _expand(Q, S, D, LUT, W, K: tl.constexpr, W8: tl.constexpr, ROTATE: tl.constexpr):
        group = tl.program_id(0) * 8 + tl.arange(0, 8)
        lane = tl.arange(0, 64)
        idx = group[:, None] * 64 + lane[None, :]
        s = tl.load(S + group).to(tl.float32)
        if W8:
            value = tl.load(Q + idx).to(tl.float32)
        else:
            byte = tl.load(Q + idx // 2).to(tl.int32)
            code = (byte >> ((lane[None, :] & 1) * 4)) & 15
            value = tl.load(LUT + code).to(tl.float32)
        y = (value * s[:, None]).to(tl.float16).to(tl.float32)
        if ROTATE:
            for h in tl.static_range(6):
                bit = 1 << h
                pair = tl.gather(y, tl.broadcast_to((lane ^ bit)[None, :], (8, 64)), 1)
                y = tl.where((lane[None, :] & bit) == 0, y, -y) + pair
            y *= 0.125 * tl.load(D + idx % K).to(tl.float32)
        tl.store(W + idx, y)


def diagonal(width, seed, device):
    """Recreate the fixed column signs without storing a per-weight overhead."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (width,), generator=generator)
    return (bits * 2 - 1).to(device=device, dtype=torch.int8)


def expand(data, scales, signs, levels, dtype, accelerated=True):
    rows, groups = scales.shape
    cols = 64 * groups
    w8 = data.dtype == torch.int8
    if accelerated and data.is_cuda and triton is not None and scales.numel() % 8 == 0:
        w = torch.empty((rows, cols), device=data.device, dtype=dtype)
        _expand[(scales.numel() // 8,)](
            data,
            scales,
            signs if signs is not None else data,
            levels,
            w,
            cols,
            w8,
            signs is not None,
            num_warps=4,
        )
        return w
    if w8:
        v = data.float()
    else:
        ix = torch.stack((data & 15, data >> 4), -1).long()
        v = levels[ix].float()
    w = (v.reshape(-1, 64) * scales.reshape(-1, 1).float()).half().float()
    if signs is not None:
        for step in (1, 2, 4, 8, 16, 32):
            a, b = w.reshape(-1, 2, step).unbind(1)
            w = torch.stack((a + b, a - b), dim=1)
        w = w.reshape(rows, cols) * (signs.float() / 8)
    return w.reshape(rows, cols).to(dtype)


class PackedLinear(nn.Module):
    def __init__(self, data, scales, signs, levels, dtype, bias=None, accelerated=True):
        super().__init__()
        self.register_buffer("data", data)
        self.register_buffer("scales", scales)
        self.register_buffer("signs", signs)
        self.register_buffer("levels", levels)
        self.register_parameter("bias", bias)
        self.out_features, groups = scales.shape
        self.in_features = 64 * groups
        self.dtype = dtype
        self.accelerated = accelerated and data.is_cuda and triton is not None
        self.fused = (
            accelerated
            and data.is_cuda
            and dtype == torch.bfloat16
            and torch.cuda.get_device_capability(data.device) == (8, 6)
        )

    def rows(self, start, end, dtype):
        return expand(
            self.data[start:end],
            self.scales[start:end],
            self.signs,
            self.levels,
            dtype,
            self.accelerated,
        )

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("Input width mismatch")
        if self.fused and x.numel() == self.in_features:
            y = fused(x, self)
        else:
            tile = (
                (8192 if self.data.dtype == torch.int8 else self.out_features)
                if self.accelerated
                else 512
            )
            out = []
            for start in range(0, self.out_features, tile):
                w = self.rows(start, start + tile, x.dtype)
                out.append(F.linear(x, w))
                del w
            y = out[0] if len(out) == 1 else torch.cat(out, -1)
        return y if self.bias is None else y + self.bias


class PackedEmbedding(PackedLinear):
    def forward(self, ids):
        flat = ids.reshape(-1)
        out = expand(self.data[flat], self.scales[flat], None, self.levels, self.dtype, self.accelerated)
        return out.reshape(*ids.shape, self.in_features)


def architecture(folder, config):
    name = "_dory_" + hashlib.sha256(str(folder).encode()).hexdigest()
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    cfg = importlib.import_module(f"{name}.configuration_dory2").Dory2Config
    cls = importlib.import_module(f"{name}.modeling_dory2").Dory2ForCausalLM
    c = cfg.from_dict(config)
    c.validate_layer_type()
    c.validate_architecture()
    default = cfg()
    if any(getattr(c, k) != getattr(default, k) for k in cfg.__annotations__):
        raise ValueError("Unexpected Dory architecture")
    with torch.device("meta"):
        return cls(c)


def load_packed(folder, device="cpu", dtype=None, *, accelerated=True):
    folder = Path(folder).resolve()
    device = torch.device(device)
    dtype = dtype or (torch.float32 if device.type == "mps" else torch.bfloat16)
    cfg = json.loads((folder / "config.json").read_text())
    recipe = cfg.pop("lut4_config")
    if (
        cfg.get("architectures") != ["Dory2ForCausalLM"]
        or cfg.get("model_type") != "dory2"
        or recipe["group_size"] != 64
        or cfg.get("crystalspec_quant_config")
    ):
        raise ValueError("Incompatible packed Dory model")
    model = architecture(folder, cfg)
    pins = set(recipe["w8"])
    books = recipe["books"]
    seeds = recipe["diagonal_seeds"]
    projections = sorted(
        n[:-7] for n, _ in model.named_parameters() if ".mixer." in n and n.endswith("_proj.weight")
    )
    expected = {}
    for i in range(52):
        group = [p for p in projections if p.startswith(f"model.layers.{i}.")]
        for j, path in enumerate(group):
            if path not in pins:
                expected[path] = 20261227 + 23 * i + j
    if (
        not pins <= set(projections)
        or set(books) != set(expected)
        or seeds != expected
        or len(projections) != 231
    ):
        raise ValueError("Unexpected projection seeds")
    if not accelerated or triton is None:
        for module in model.modules():
            if hasattr(module, "use_triton_gdp"):
                module.use_triton_gdp = False
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as ckpt:
        pending = set(ckpt.keys())

        def fetch(name, shape, expected):
            pending.remove(name)
            t = ckpt.get_tensor(name)
            if t.shape != shape or t.dtype != expected or not t.is_contiguous():
                raise ValueError(f"Invalid tensor {name}")
            return t.to(device)

        key = fetch("lut4.digest", (32,), torch.uint8)
        msg = json.dumps(books, sort_keys=True, separators=(",", ":")).encode()
        if bytes(key.tolist()) != hashlib.sha256(msg).digest():
            raise ValueError("Centroid digest mismatch")
        for name, p in list(model.named_parameters()):
            path, leaf = name.rsplit(".", 1)
            mod = model.get_submodule(path)
            pinned = path in ("lm_head", "model.embed_tokens") or path in pins
            if leaf != "weight" or p.ndim != 2 or (not pinned and ".mixer." not in name):
                t = fetch(name, p.shape, torch.bfloat16).to(dtype)
                mod.register_parameter(leaf, nn.Parameter(t, requires_grad=False))
                continue
            n, k = p.shape
            if n % 8 or k % 256:
                raise ValueError("Unsupported row or column alignment")
            scales = fetch(path + ".scales_f16", (n, k // 64), torch.float16)
            levels = torch.tensor([0.0] if pinned else books[path], dtype=torch.float16)
            if not pinned and (
                levels.shape != (16,)
                or not levels.isfinite().all()
                or not (levels[1:] > levels[:-1]).all()
            ):
                raise ValueError("Invalid centroids")
            levels = levels.to(device)
            if pinned:
                q = fetch(path + ".qweight_i8", (n, k), torch.int8)
                d = None
            else:
                q = fetch(path + ".qindices_u4", (n, k // 2), torch.uint8)
                d = diagonal(k, seeds[path], device)
            typ = PackedEmbedding if isinstance(mod, nn.Embedding) else PackedLinear
            parent, _, child = path.rpartition(".")
            layer = typ(q, scales, d, levels, dtype, getattr(mod, "bias", None), accelerated)
            setattr(model.get_submodule(parent) if parent else model, child, layer)
        if pending or any(p.is_meta for p in model.parameters()):
            raise ValueError("Inventory mismatch")
    return model.eval()


@torch.inference_mode()
def generate(model, ids, max_new_tokens=48):
    cache = None
    for _ in range(max_new_tokens):
        result = model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            num_loops=4,
            kv_cache_mode="per_loop",
            logits_to_keep=1,
        )
        if not torch.isfinite(result.logits).all().item():
            raise ArithmeticError("Nonfinite logits")
        ids = result.logits[0, -1].argmax().reshape(1, 1)
        if ids.item() in (2, 11):
            return
        yield ids.item()
        cache = result.past_key_values


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--chat", action="store_true", help="Use the bundled template with thinking disabled"
    )
    parser.add_argument("--torch-only", action="store_true")
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.folder / "tokenizer.json"))
    model = load_packed(args.folder, args.device, accelerated=not args.torch_only)
    text = args.prompt
    if args.chat:
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        template = ImmutableSandboxedEnvironment().from_string(
            (args.folder / "chat_template.jinja").read_text(encoding="utf-8")
        )
        text = template.render(
            messages=[dict(role="user", content=text)], add_generation_prompt=True, enable_thinking=False
        )
    prompt = [1] + tok.encode(text, add_special_tokens=False).ids
    ids = torch.tensor([prompt], device=args.device)
    print(tok.decode(list(generate(model, ids, args.max_new_tokens))))


class GraphDecode:
    """Single-stream replay from an already populated four-loop cache.

    One replay consumes the current ID, appends to every cache slot and writes
    the next ID. Capacity counts new steps, excluding the prefilled prefix.
    """

    def __init__(self, model, ids, cache, capacity):
        if capacity < 1 or not cache.tokens or cache.kv_cache_mode != "per_loop":
            raise ValueError("Expected positive capacity and populated per-loop cache")
        self.remaining = capacity
        self.model = model
        self.ids = ids.clone()
        self.cache = cache
        length = cache.tokens + capacity
        cache.position = torch.full((1,), cache.tokens, device=ids.device, dtype=torch.long)
        cache.axis = torch.arange(length, device=ids.device)
        for store in (cache.key_cache, cache.value_cache):
            for key, v in store.items():
                store[key] = F.pad(v, (0, 0, 0, capacity))
        cond = model.model.loop_conditions(4)
        original = model.model.loop_conditions
        model.model.loop_conditions = lambda count: cond
        self.cond = cond
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(self.graph):
                z = model(
                    input_ids=self.ids,
                    past_key_values=cache,
                    use_cache=True,
                    kv_cache_mode="per_loop",
                    num_loops=4,
                    logits_to_keep=1,
                ).logits
                self.finite = z.isfinite().all()
                self.ids.copy_(z[0, -1].argmax().view(1, 1))
                cache.position.add_(1)
        finally:
            del model.model.loop_conditions
            del original

    def step(self):
        if self.remaining <= 0:
            raise ValueError("Cache capacity exhausted")
        self.graph.replay()
        self.remaining -= 1
        if not self.finite.item():
            raise ArithmeticError("Nonfinite logits")
        return self.ids.clone()
