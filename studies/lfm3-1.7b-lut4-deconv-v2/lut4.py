"""LFM3 SphereMap packing with groups of 64 columns."""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

GAUSSIAN = (
    -2.732421875,
    -2.068359375,
    -1.6181640625,
    -1.255859375,
    -0.9423828125,
    -0.65673828125,
    -0.387939453125,
    -0.12841796875,
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)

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
            constraints="=f,f,r",
            args=[x, tl.full(x.shape, mask, tl.int32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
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
            a = tl.load(X + tl.program_id(1) * K + 2 * i).to(tl.float32) * tl.load(
                D + 2 * i
            ).to(tl.float32)
            b = tl.load(X + tl.program_id(1) * K + 2 * i + 1).to(tl.float32) * tl.load(
                D + 2 * i + 1
            ).to(tl.float32)
            u, v = a + b, a - b
            for h in tl.static_range(5):
                u = _pair(u, j, 1 << h)
                v = _pair(v, j, 1 << h)
            idx = row[:, None] * (K // 2) + i[None, :]
            byte = tl.load(Q + idx).to(tl.int32)
            scale = tl.load(S + idx // 32).to(tl.float32)
            lo = (
                (tl.load(LUT + (byte & 15)).to(tl.float32) * scale)
                .to(tl.float16)
                .to(tl.float32)
            )
            hi = (
                (tl.load(LUT + (byte >> 4)).to(tl.float32) * scale)
                .to(tl.float16)
                .to(tl.float32)
            )
            acc += lo * u[None, :]
            acc += hi * v[None, :]
        tl.store(
            Y + tl.program_id(1) * tl.num_programs(0) * R + row, tl.sum(acc, 1) * 0.125
        )

    @triton.jit
    def _expand(
        Q, S, D, LUT, W, K: tl.constexpr, W8: tl.constexpr, ROTATE: tl.constexpr
    ):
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


NORM = "model.embedding_norm.weight"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fwht(w):
    for width in (1, 2, 4, 8, 16, 32):
        a, b = w.reshape(-1, 2, width).unbind(1)
        w = torch.stack((a + b, a - b), dim=1)
    return w.reshape(-1, 64) / 8


class Packed(nn.Module):
    def __init__(self, rows, width, seed, device):
        super().__init__()
        check(width % 64 == 0, "group width")
        self.in_features, self.out_features = width, rows
        self.register_buffer(
            "packed", torch.empty(rows, width // 2, dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "scales_f16",
            torch.empty(rows, width // 64, dtype=torch.float16, device=device),
        )
        self.register_buffer("signs", diagonal(width, seed, device), persistent=False)
        self.register_buffer(
            "lut",
            torch.tensor(GAUSSIAN, dtype=torch.float16, device=device),
            persistent=False,
        )

    @property
    def scales(self):
        return self.scales_f16

    @torch.no_grad()
    def quantize(self, weight):
        levels = self.lut.float()
        edges = (levels[:-1] + levels[1:]) / 2
        for start in range(0, self.out_features, 256):
            sl = slice(start, start + 256)
            x = fwht(weight[sl].float() * self.signs)
            rms = x.square().mean(-1, keepdim=True).sqrt()
            indices = torch.bucketize(x / rms.clamp_min(1e-20), edges)
            c = levels[indices]
            scale = (c * x).sum(1) / c.square().sum(1)
            self.scales[sl].copy_(scale.reshape_as(self.scales[sl]))
            self.packed[sl].copy_(
                (indices[:, ::2] | (indices[:, 1::2] << 4)).reshape_as(self.packed[sl])
            )
        check(
            torch.isfinite(self.scales).all() and (self.scales >= 0).all(), "bad scales"
        )

    def rows(self, start, end, dtype):
        return expand(
            self.packed[start:end], self.scales[start:end], self.signs, self.lut, dtype
        )

    def forward(self, x):
        k, n = self.in_features, self.out_features
        m = x.numel() // k
        if x.is_cuda and triton is not None and m <= 4 and n % 8 == 0 and k % 256 == 0:
            y = x.new_empty((*x.shape[:-1], n))
            lut4_h64_d64[(n // 8, m)](
                x.contiguous(),
                self.signs,
                self.packed,
                self.scales,
                self.lut,
                y,
                k,
                128,
                8,
                num_warps=4,
            )
            return y
        return F.linear(x, self.rows(0, n, x.dtype))


def replace(model, quantize):
    # Sort by module name so that the seed is independent of registration order.
    layers = sorted(
        (n, m) for n, m in model.model.named_modules() if isinstance(m, nn.Linear)
    )
    for i, (name, linear) in enumerate(layers):
        check(linear.bias is None, name)
        layer = Packed(
            linear.out_features, linear.in_features, 18000 + i, linear.weight.device
        )
        if quantize:
            layer.quantize(linear.weight)
        model.model.set_submodule(name, layer)
    check(NORM in model.state_dict(), "wrong readout")
    return model


def serialize(model, path):
    state = model.state_dict()
    check(model.lm_head.weight is model.model.embed_tokens.weight, "untied head")
    del state["lm_head.weight"]
    save_file(state, str(path))


def load_packed(config, path):
    from transformers import AutoModelForCausalLM

    # Initialize derived rotary buffers on CPU. Never allocate a BF16 teacher on GPU.
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.bfloat16, trust_remote_code=False
    )
    replace(model, False)
    state = load_file(str(path))
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    for name, t in model.state_dict().items():
        check(state[name].dtype == t.dtype, name)
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    return model.eval()


def groups(kind):
    head = (
        [["conv.in_proj"], ["conv.out_proj"]]
        if kind == "conv"
        else [["self_attn." + p + "_proj" for p in "qkvg"], ["self_attn.o_proj"]]
    )
    return head + [["feed_forward.w1", "feed_forward.w3"], ["feed_forward.w2"]]


def fold_pair(old, d):
    # Around a power of two the two sides can have different FP16 spacings.
    # Round the offset once on the coarser grid, inward at the 25% boundary.
    check(
        old.dtype == torch.float16 and torch.isfinite(old).all() and (old >= 0).all(),
        "base",
    )
    check(torch.isfinite(d).all(), "gain")
    a = old.double()
    target = a * d.double().clamp(-0.25, 0.25)
    _, exponent = torch.frexp(a + target.abs())
    unit = torch.exp2((exponent - 11).clamp_min(-24).double())
    # Near a binade boundary a is not necessarily on the coarser grid.
    # Round the upper endpoint, then mirror it onto the finer grid.
    hi = ((a + target.abs()) / unit).round() * unit
    hi = torch.minimum(hi, (a * 1.25 / unit).floor() * unit)
    hi = torch.maximum(hi, a).clamp_max(torch.finfo(old.dtype).max)
    shift = (hi - a) * target.sign()
    s, null = (a + shift).half(), (a - shift).half()
    check(torch.isfinite(s).all() and torch.isfinite(null).all(), "nonfinite")
    check(torch.equal(s.double() - a, a - null.double()), "inexact mirror")
    check(((s.double() - a).abs() <= a / 4).all(), "bounds")
    return s, null


def table_bytes(d):
    """Per-projection sidecar in lexicographic order, no padding or header."""
    return b"".join(
        d[k].cpu().contiguous().numpy().tobytes()
        for k in sorted(d)
        if k.endswith(".lut")
    )


def unpack_tables(model, raw):
    names = sorted(k for k, p in model.named_modules() if isinstance(p, Packed))
    check(len(raw) == 32 * len(names), "centroid sidecar size")
    levels = torch.frombuffer(bytearray(raw), dtype=torch.float16).view(-1, 16)
    check(torch.isfinite(levels).all(), "nonfinite centroids")
    for name, row in zip(names, levels):
        model.get_submodule(name).lut.copy_(row)


def verify_lookup():
    # Each row contains one code. Its inverse transform is 8*c in lane zero.
    p = Packed(16, 256, 19, "cuda")
    p.packed.copy_((torch.arange(16, device="cuda") * 17)[:, None])
    p.scales.fill_(1.0)
    p.signs.fill_(1)
    x = torch.zeros(1, 256, dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 0.125
    for table in [GAUSSIAN, [i * 0.125 - 0.5 for i in range(16)]]:
        p.lut.copy_(torch.tensor(table))
        target = p.lut.to(x.dtype)
        check(torch.equal(p(x)[0], target), "decode levels")
        check(torch.equal(p(x.expand(5, -1))[0], target), "expanded levels")
    return dict(tables=2, codes=16, decode_and_prefill=True)
