"""Packed Gemma 4 E4B text inference. Use load_packed under inference_mode.
The tied head lives on device and per-layer lookup stays on the host.
"""
import math
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open

GAUSSIAN = (-2.732421875, -2.068359375, -1.6181640625, -1.255859375,
            -0.9423828125, -0.65673828125, -0.387939453125, -0.12841796875,
             0.12841796875, 0.387939453125, 0.65673828125, 0.9423828125,
             1.255859375, 1.6181640625, 2.068359375, 2.732421875)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _pair(x, j, mask: tl.constexpr):
        y = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0,$1,$2,31,0xffffffff;",
            constraints="=f,f,r", args=[x,tl.full(x.shape, mask, tl.int32)],
            dtype=tl.float32, is_pure=True, pack=1)
        return tl.where((j & mask) == 0, x, -x) + y

    @triton.jit
    def lut4_h64_d64(
        X, D, Q, S, LUT, Y, K: tl.constexpr, B: tl.constexpr, R: tl.constexpr
    ):
        # Each lane owns two adjacent coordinates. Reuse the transformed
        # activation across R rows, accumulating into FP32 registers.
        row = tl.program_id(0) * R + tl.arange(0, R)
        j = tl.arange(0, B)
        acc = tl.zeros((R, B), tl.float32)
        for start in range(0, K // 2, B):
            i = start + j
            a = tl.load(X + tl.program_id(1)*K + 2*i).to(tl.float32) * tl.load(D + 2*i).to(tl.float32)
            b = tl.load(X + tl.program_id(1)*K + 2*i+1).to(tl.float32) * tl.load(D + 2*i+1).to(tl.float32)
            u, v = a+b, a-b
            for h in tl.static_range(5):
                u = _pair(u, j, 1 << h)
                v = _pair(v, j, 1 << h)
            idx = row[:, None] * (K//2) + i[None, :]
            byte = tl.load(Q + idx).to(tl.int32)
            scale = tl.load(S + idx//32).to(tl.float32)
            lo = tl.load(LUT + (byte & 15)).to(tl.float32)
            hi = tl.load(LUT + (byte >> 4)).to(tl.float32)
            lo = (lo * scale).to(tl.float16).to(tl.float32)
            hi = (hi * scale).to(tl.float16).to(tl.float32)
            acc += lo*u[None, :]
            acc += hi*v[None, :]
        tl.store(Y + tl.program_id(1)*tl.num_programs(0)*R + row, tl.sum(acc, 1) * 0.125)

    @triton.jit
    def _expand(Q, S, D, LUT, W, K: tl.constexpr, W8: tl.constexpr, ROTATE: tl.constexpr):
        group = tl.program_id(0)*8 + tl.arange(0, 8)
        lane = tl.arange(0, 64)
        idx = group[:, None]*64 + lane[None, :]
        s = tl.load(S + group).to(tl.float32)
        if W8:
            value = tl.load(Q + idx).to(tl.float32)
        else:
            byte = tl.load(Q + idx//2).to(tl.int32)
            code = (byte >> ((lane[None, :] & 1)*4)) & 15
            value = tl.load(LUT + code).to(tl.float32)
        y = (value*s[:, None]).to(tl.float16).to(tl.float32)
        if ROTATE:
            for h in tl.static_range(6):
                bit = 1 << h
                pair = tl.gather(y, tl.broadcast_to((lane ^ bit)[None, :], (8, 64)), 1)
                y = tl.where((lane[None, :] & bit) == 0, y, -y) + pair
            y *= 0.125*tl.load(D + idx%K).to(tl.float32)
        tl.store(W + idx, y)


def diagonal(width, seed, device):
    """Recreate the fixed column signs without storing a per-weight overhead."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    bits = torch.randint(0, 2, (width,), generator=generator)
    return (bits*2 - 1).to(device=device, dtype=torch.int8)


def expand(data, scales, signs, levels, dtype, accelerated=True):
    rows, groups = scales.shape
    cols = 64*groups
    w8 = data.dtype == torch.int8
    if accelerated and data.is_cuda and triton is not None and scales.numel() % 8 == 0:
        w = torch.empty((rows, cols), device=data.device, dtype=dtype)
        _expand[(scales.numel()//8,)](data, scales, signs if signs is not None else data,
                                       levels if w8 else levels.contiguous(), w, cols,
                                       w8, signs is not None, num_warps=4)
        return w
    if w8:
        v = data.float()
    else:
        ix = torch.stack((data & 15, data >> 4), -1).long()
        v = levels[ix].float()
    w = (v.reshape(-1, 64)*scales.reshape(-1, 1).float()).half().float()
    if signs is not None:
        for step in (1, 2, 4, 8, 16, 32):
            a, b = w.reshape(-1, 2, step).unbind(1)
            w = torch.stack((a+b, a-b), dim=1)
        w = w.reshape(rows, cols)*(signs.float()/8)
    return w.reshape(rows, cols).to(dtype)



if triton is not None:
    @triton.jit
    def w8_mv(X, Q, S, Y, K: tl.constexpr, ROWWISE: tl.constexpr):
        row = tl.program_id(0)
        m = tl.program_id(1)
        acc = tl.zeros((256,), tl.float32)
        if ROWWISE:
            scale = tl.load(S + row).to(tl.float32)
        for start in range(0, K, 256):
            j = start + tl.arange(0, 256)
            pos = row * K + j
            v = tl.load(Q + pos).to(tl.float32)
            if ROWWISE:
                w = (v*scale).to(X.dtype.element_ty)
            else:
                w = (v*tl.load(S + pos//64).to(tl.float32)).to(tl.float16)
            x = tl.load(X + m*K + j).to(tl.float32)
            acc += x*w.to(tl.float32)
        tl.store(Y + m*tl.num_programs(0) + row, tl.sum(acc, 0))

    @triton.jit
    def head_mm(X, DATA, SCALE, OUT, BIAS, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        # Multi-token BF16 reference GEMMs use tensor cores. Decode one
        # chunk per row into a 16x64 tile, shared across the input tokens.
        rows = tl.program_id(0) * 16 + tl.arange(0, 16)
        tokens = tl.program_id(1) * 16 + tl.arange(0, 16)
        acc = tl.zeros((16, 16), tl.float32)
        for start in range(0, K, 64):
            j = start + tl.arange(0, 64)
            s = tl.load(SCALE + rows, rows < N, 0).to(tl.float32)
            q = tl.load(DATA + rows[:, None] * K + j[None, :], rows[:, None] < N, 0)
            w = (q.to(tl.float32) * tl.where(s > 0, s, 0.0)[:, None])
            x = tl.load(X + tokens[:, None] * K + j[None, :], tokens[:, None] < M, 0)
            acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
        if BIAS is not None:
            acc += tl.load(BIAS + rows, rows < N, 0).to(tl.float32)[None, :]
        tl.store(OUT + tokens[:, None] * N + rows[None, :], acc,
                 (tokens[:, None] < M) & (rows[None, :] < N))

def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

EMBED = "model.embed_tokens"
PLE = EMBED + "_per_layer"


def architecture(folder, device="cpu"):
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    raw = read_json(Path(folder) / "config.json")
    raw.pop("lut4_config", None)
    cfg = Gemma4TextConfig(**raw.get("text_config", raw))
    cfg._attn_implementation = "sdpa"
    require(cfg.layer_types == (["sliding_attention"] * 5 + ["full_attention"]) * 7
            and cfg.num_kv_shared_layers == 18 and cfg.tie_word_embeddings, "E4B architecture")
    with torch.device("meta"):
        model = Gemma4ForCausalLM(cfg)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
    for emb in (model.model.embed_tokens, model.model.embed_tokens_per_layer):
        emb.embed_scale = torch.tensor(emb.scalar_embed_scale, device=device, dtype=torch.bfloat16)
    return model.eval()



class PackedLinear(nn.Module):
    """For decode and short batches, accumulate directly from packed matrices.
    Larger batches reuse decoded weights for the duration of one projection.
    """
    def __init__(self, data, scales, signs, levels, dtype, accelerated):
        super().__init__()
        self.out_features = data.size(0)
        self.in_features = data.size(1)*(2 if data.dtype == torch.uint8 else 1)
        self.register_buffer('data', data)
        self.register_buffer('scales', scales)
        self.register_buffer('signs', signs)
        self.register_buffer('levels', levels)
        self.register_buffer('weight', data.new_empty(0, dtype=dtype), persistent=False)
        self.dtype = dtype
        self.rowwise = scales.ndim == 1
        self.fast = accelerated and data.is_cuda and triton is not None
        self.register_parameter('bias', None)

    def rows(self, start, end, dtype):
        if self.rowwise:
            return (self.data[start:end].float()*self.scales[start:end, None].float()).to(dtype)
        return expand(self.data[start:end], self.scales[start:end], self.signs,
                      self.levels, dtype, self.fast)

    def forward(self, x):
        k, n = self.in_features, self.out_features
        require(x.shape[-1] == k and x.device == self.data.device, "Input layout")
        m = x.numel()//k
        if self.fast and 0 < m <= 4:
            if self.signs is not None and self.data.dtype == torch.uint8 and n % 8 == 0 and k % 256 == 0:
                y = x.new_empty((*x.shape[:-1], n))
                lut4_h64_d64[(n//8, m)](x.contiguous(), self.signs, self.data, self.scales,
                                         self.levels.contiguous(), y, k, 128, 8, num_warps=4)
                return y
            if self.signs is None and self.data.dtype == torch.int8:
                y = x.new_empty((*x.shape[:-1], n))
                w8_mv[(n, m)](x.contiguous(), self.data, self.scales, y, k, self.rowwise,
                               num_warps=4)
                return y
        if self.fast and self.rowwise and x.dtype == torch.bfloat16:
            if m > 32768:
                ys = [self(arg) for arg in x.reshape(-1, k).split(32768)]
                return torch.cat(ys).view(*x.shape[:-1], n)
            y = x.new_empty((*x.shape[:-1], n))
            head_mm[(n//16, math.ceil(m/16))](x.contiguous(), self.data, self.scales,
                                               y, None, m, n, k, num_warps=1)
            return y
        tile = (4096 if self.rowwise else n) if self.fast else 512
        ys = [F.linear(x, self.rows(i, i+tile, x.dtype)) for i in range(0, n, tile)]
        return ys[0] if len(ys) == 1 else torch.cat(ys, -1)


class PackedEmbedding(PackedLinear):
    def __init__(self, data, scales, dtype, device, ple):
        super().__init__(data, scales, None, None, dtype, False)
        self.embedding_dim = self.in_features
        self.num_embeddings = self.out_features
        self.register_buffer("embed_scale", torch.tensor(
            math.sqrt(256 if ple else self.in_features), device=device, dtype=dtype))

    def forward(self, ids):
        idx = ids.to(self.data.device).reshape(-1)
        device = self.embed_scale.device
        q = self.data.index_select(0, idx).to(device)
        s = self.scales.index_select(0, idx).to(device)
        rows = (q.float() * s.float()[:, None]).to(self.dtype)
        return rows.view(*ids.shape, self.in_features) * self.embed_scale


def load_packed(folder, device="cuda", *, accelerated=True):
    """Load local packed weights for text-only inference. Do not call model.to()."""
    folder, device = Path(folder), torch.device(device)
    dtype = torch.float32 if device.type == "mps" else torch.bfloat16
    recipe = read_json(folder / "config.json")["lut4_config"]
    require(recipe["group_size"] == 64 and recipe["codebook"] == "normal-lloyd-max-f16"
            and recipe["transform"] in ("D64 then H64", "identity"), "Unknown format")
    model = architecture(folder, device)
    state = model.state_dict()
    projections = sorted(k[:-7] for k, w in state.items()
                         if w.ndim == 2 and k[:-7] not in (EMBED, PLE, "lm_head"))
    pins, seeds = set(recipe["w8"]), recipe["diagonal_seeds"]
    expected = {key: 20261227+i for i, key in enumerate(projections)
                if key not in pins and recipe["transform"] != "identity"}
    require(len(projections) == 343 and pins <= set(projections) and seeds == expected,
            "Invalid protection list or transform seeds")
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as ck:
        pending = set(ck.keys())

        def fetch(key, shape, kind, host=False):
            pending.remove(key)
            t = ck.get_tensor(key)
            require(t.shape == shape and t.dtype == kind and t.is_contiguous(), key)
            if host:
                return t.pin_memory() if device.type == "cuda" else t
            return t.to(device)

        lut = fetch("lut4.levels", (16,), torch.float16)
        require(tuple(lut.tolist()) == GAUSSIAN, "Wrong codebook")
        for key, tensor in state.items():
            if key == "lm_head.weight":
                continue
            shape = tensor.shape
            if len(shape) != 2:
                parent, attr = key.rsplit(".", 1)
                obj = fetch(key, shape, torch.bfloat16).to(dtype)
                if attr != "layer_scalar":
                    obj = nn.Parameter(obj, requires_grad=False)
            else:
                n, k = shape
                path = key.removesuffix(".weight")
                parent, attr = path.rsplit(".", 1)
                require(n%8 == 0 and k%256 == 0, path)
                row = path in (EMBED, PLE)
                host = path == PLE
                scales = fetch(path+".scales_f16", (n,) if row else (n,k//64), torch.float16, host)
                if row or path in pins:
                    data = fetch(path+".qweight_i8", (n,k), torch.int8, host)
                else:
                    data = fetch(path+".qindices_u4", (n,k//2), torch.uint8)
                if row:
                    obj = PackedEmbedding(data, scales, dtype, device, host)
                    if path == EMBED:
                        model.lm_head = PackedLinear(data, scales, None, None, dtype, accelerated)
                else:
                    d = diagonal(k, seeds[path], device) if path in seeds else None
                    obj = PackedLinear(data, scales, d, lut, dtype, accelerated)
            setattr(model.get_submodule(parent), attr, obj)
        require(not pending, "Unexpected tensors")
    for name, t in (*model.named_parameters(), *model.named_buffers()):
        host = name in (PLE+".data", PLE+".scales", PLE+".weight")
        require(t.device.type == ("cpu" if host else device.type), name)
    return model.eval()


class ShortDecoder:
    """Single-sequence greedy decode within one sliding window, no padding.

    Construct under torch.inference_mode(). prefill() returns the first logits.
    step(token_id) consumes one Python integer and returns the next logits.
    With capture=True each step reuses the same output storage. The CPU PLE
    gather and its row transfer happen outside the graph on every step.
    """
    def __init__(self, model, capacity, capture=False):
        from transformers import StaticCache
        require(1 < capacity <= model.config.sliding_window, "short decode capacity")
        self.model = model
        self.capacity = capacity
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.positions = torch.arange(capacity, device="cuda")
        self.graph = None
        self.capture = capture
        self.length = 0

    def _forward(self, x, ple, pos):
        mask = (self.positions[None, :] <= pos.reshape(-1, 1))[None, None]
        return self.model(inputs_embeds=x, per_layer_inputs=ple,
                          cache=self.cache, position_ids=pos, use_cache=True,
                          attention_mask={key: mask for key in self.model.model.unique_layer_types},
                          logits_to_keep=1).logits[0, -1]

    def _inputs(self, ids):
        core = self.model.model
        idx = torch.tensor([ids], dtype=torch.long)
        ple = core.embed_tokens_per_layer(idx).view(1, len(ids), 42, 256)
        return core.embed_tokens(idx.cuda()), ple

    def prefill(self, ids):
        require(self.length == 0 and 0 < len(ids) < self.capacity, "prefill length")
        self.length = len(ids)
        logits = self._forward(*self._inputs(ids), self.positions[:self.length][None])
        if self.capture:
            self.x, self.ple = self._inputs([ids[-1]])
            self.pos = self.positions[self.length:self.length+1].clone().view(1, 1)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._forward(self.x, self.ple, self.pos)
            torch.cuda.current_stream().wait_stream(stream)
            # Restore the write position after warming the fixed-shape kernels.
            # The next step overwrites the warmup entry before attention.
            for layer in self.cache.layers:
                if layer.is_initialized and hasattr(layer, "cumulative_length"):
                    layer.cumulative_length.fill_(self.length)
                    if hasattr(layer, "cumulative_length_int"):
                        layer.cumulative_length_int = self.length
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.logits = self._forward(self.x, self.ple, self.pos)
        return logits

    def step(self, token_id):
        require(0 < self.length < self.capacity, "outside decode window")
        x, ple = self._inputs([token_id])
        pos = self.positions[self.length:self.length+1].view(1, 1)
        self.length += 1
        if self.graph is None:
            return self._forward(x, ple, pos)
        self.x.copy_(x)
        self.ple.copy_(ple)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.logits
