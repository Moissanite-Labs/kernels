"""Door 28. Left weights, interleaved coordinates. Train in floating point, pack for inference."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
LIVE = (HERE.parent.parent / "portals_dec29_gln_pnp/shtuka_legs_door/"
        "door25_octonion_fano_record_hunt/schemes_door25.json")
PIN = "30a83c0805c450c73cd021c774f50593a3a8f6e6c422bf38318d027f566acf3b"


@lru_cache(None)
def scheme(name):
    """The live witness takes priority. Never silently accept a changed original."""
    raw = (LIVE if LIVE.is_file() else HERE / "schemes_door25.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Door 25 witness drift")
    return json.loads(raw)["schemes"][name]


def zorn(w, x):
    """Broadcastable direct 32-product Zorn control, independent of low rank factors."""
    a, b, p, s, q, t, r, u = w.unbind(-1)
    c, d, i, l, j, m, k, n = x.unbind(-1)
    return torch.stack((
        a*c + p*l + q*m + r*n, b*d + s*i + t*j + u*k,
        a*i + d*p - t*n + u*m, c*s + b*l + q*k - r*j,
        a*j + d*q - u*l + s*n, c*t + b*m + r*i - p*k,
        a*k + d*r - s*m + t*l, c*u + b*n + p*j - q*i,
    ), -1)


def dense_zorn(w):
    """Materialize L(w) for a dense library baseline. Every nonzero is a signed copy."""
    j, i, n = w.shape
    if n != 8:
        raise ValueError("expected [J,I,8]")
    eye = torch.eye(8, dtype=w.dtype, device=w.device)
    # Contract the sparse basis table. Avoid constructing a huge broadcast product tensor.
    units = zorn(eye[:, None], eye[None, :])
    return (w.reshape(-1, 8) @ units.reshape(8, 64)).view(
        j, i, 8, 8).permute(0, 3, 1, 2).reshape(j*8, i*8)


class SchemeLinear(nn.Module):
    """Bias-free left action. Training reference uses r GEMMs batched over rank.

    This PyTorch path materializes transforms. Only the specialized kernel implements
    the ternary CSE and fused reduction. Coefficients stay integral across dtype casts.
    """
    def __init__(self, in_features, out_features, name, *, dtype=None, device=None):
        super().__init__()
        desc = scheme(name)
        n = len(desc["U"])
        if min(in_features, out_features) <= 0 or in_features % n or out_features % n:
            raise ValueError(f"widths must be positive multiples of {n}")
        self.in_features, self.out_features = in_features, out_features
        self.name, self.n = name, n
        self.weight = nn.Parameter(torch.empty(out_features//n, in_features//n, n,
                                               dtype=dtype, device=device))
        for key in ("U", "V", "W", "d"):
            self.register_buffer(key, torch.tensor(desc[key], dtype=torch.int64,
                                                   device=device), persistent=False)
        fan = in_features * (0.5 if name == "Z21" else (6/7 if n == 7 else 1))
        nn.init.normal_(self.weight, std=1/math.sqrt(fan))

    def forward(self, x):
        if not x.is_floating_point():
            raise TypeError("floating point activations required")
        if x.shape[-1] != self.in_features:
            raise ValueError("wrong input width")
        with torch.autocast(x.device.type, enabled=False):
            return self._reference(x)

    def _reference(self, x):
        # Accumulate small rational decompositions at least in FP32.
        dtype = torch.float64 if self.weight.dtype == torch.float64 else torch.float32
        w = self.weight.to(dtype)
        a = w @ self.U.to(dtype)                          # [J,I,r]
        b = x.reshape(-1, w.shape[1], self.n).to(dtype) @ self.V.to(dtype)
        p = torch.bmm(b.permute(2, 0, 1), a.permute(2, 1, 0)).permute(1, 2, 0)
        if self.name not in ("Z21", "F21T", "O28T"):
            p = p / self.d.to(dtype)
        y = p @ self.W.to(dtype).T
        return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)

    def dense_weight(self):
        if self.name == "Z21":
            return dense_zorn(self.weight)
        a = self.weight @ self.U.to(self.weight)
        p = a / self.d.to(self.weight)
        blocks = torch.einsum("jir,or,kr->joik", p, self.W.to(p), self.V.to(p))
        return blocks.reshape(self.out_features, self.in_features)


class Z21Linear(SchemeLinear):
    def __init__(self, in_features, out_features, *, device=None, dtype=None):
        super().__init__(in_features, out_features, "Z21", device=device, dtype=dtype)


class O24Linear(SchemeLinear):
    def __init__(self, in_features, out_features, *, device=None, dtype=None):
        super().__init__(in_features, out_features, "O24", device=device, dtype=dtype)


class FanoLinear(SchemeLinear):
    def __init__(self, in_features, out_features, *, ternary=False, device=None, dtype=None):
        super().__init__(in_features, out_features, "F21T" if ternary else "F20",
                         device=device, dtype=dtype)


# Strike 21 LFM3 Gaussian centroids. Here the transform mixes block indices only.
POS = (0.12841796875, 0.387939453125, 0.65673828125, 0.9423828125,
       1.255859375, 1.6181640625, 2.068359375, 2.732421875)
GAUSSIAN = tuple(-v for v in reversed(POS)) + POS


def rotate_blocks(x, signs):
    """(H64 D) tensor I8, six butterflies and normalization. H64 here is orthogonal."""
    if x.shape[-1] % 512 or tuple(signs.shape) != (x.shape[-1]//8,):
        raise ValueError("rotation requires K=512*g, D=[K/8]")
    y = x.reshape(-1, signs.numel(), 8).to(
        torch.float64 if x.dtype == torch.float64 else torch.float32) * signs[:, None]
    for stride in (1, 2, 4, 8, 16, 32):
        a, b = y.reshape(-1, 2, stride, 8).unbind(1)
        y = torch.stack((a+b, a-b), 1)
    return (y.reshape_as(x) * 0.125).to(x.dtype).contiguous()


@torch.no_grad()
def pack_lut4(w, seed=28):
    """One FP16 scale per (output block, group of 64 input blocks, component)."""
    j, i, n = w.shape
    if n != 8 or i % 64 or not i or not j or not torch.isfinite(w).all():
        raise ValueError("need finite [J,64*g,8] weights")
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (i,), generator=g)*2-1).to(device=w.device, dtype=torch.int8)
    lut = torch.tensor(GAUSSIAN, device=w.device, dtype=torch.float16)
    v = rotate_blocks(w.float().reshape(j, -1), signs).view(j, i//64, 64, 8)
    rms = v.square().mean(2, keepdim=True).sqrt().clamp_min(1e-20)
    edges = (lut[1:].float() + lut[:-1].float()) * 0.5
    code = torch.bucketize(v/rms, edges)
    c = lut[code].float()
    scales = ((c*v).sum(2) / c.square().sum(2)).half().contiguous()
    if not torch.isfinite(scales).all() or not torch.isfinite((scales.float()*max(POS)).half()).all():
        raise ValueError("scale or decoded weight overflows fp16")
    code = code.view(j, i, 8)
    q = (code[..., ::2] | (code[..., 1::2] << 4)).byte().contiguous()
    return q, scales, lut, signs


def unpack_lut4(q, scales, lut):
    """Return rounded *rotated* weights. Rotate inputs too."""
    j, i, n = q.shape
    if (i % 64 or n != 4 or scales.shape != (j, i//64, 8) or lut.shape != (16,)
            or q.dtype != torch.uint8 or scales.dtype != torch.half or lut.dtype != torch.half):
        raise ValueError("invalid packed projection")
    code = torch.stack((q & 15, q >> 4), -1).reshape(j, i//64, 64, 8)
    return (lut[code.long()].float() * scales[:, :, None].float()).half().view(j, i, 8)


class PackedZ21Linear(nn.Module):
    """Packed inference. FP32 accumulation, FP16 operands and kernel output."""
    def __init__(self, q, scales, lut, signs):
        super().__init__()
        self.out_features, self.in_features = q.shape[0]*8, q.shape[1]*8
        for key, value in zip(("q", "scales", "lut", "signs"), (q, scales, lut, signs)):
            self.register_buffer(key, value)

    def _apply(self, fn, recurse=True):
        # Keep the wire format stable even if a parent module requests a dtype cast.
        for name, value in self._buffers.items():
            moved = fn(value)
            self._buffers[name] = moved if moved.dtype == value.dtype else value.to(moved.device)
        return self

    @classmethod
    def from_linear(cls, layer, seed=28):
        if not isinstance(layer, Z21Linear):
            raise TypeError("only Z21 is supported")
        return cls(*pack_lut4(layer.weight, seed))

    @torch.no_grad()
    def forward(self, x):
        if not x.is_floating_point():
            raise TypeError("floating point activations required")
        if x.shape[-1] != self.in_features:
            raise ValueError("wrong input width")
        flat = x.reshape(-1, self.in_features).half().contiguous()
        if x.is_cuda:
            from triton_z21_block_gemm import rotate, z21_lut4
            y = z21_lut4(rotate(flat, self.signs), self.q, self.scales, self.lut)
        else:
            xr = rotate_blocks(flat, self.signs)
            w = unpack_lut4(self.q, self.scales, self.lut)
            with torch.autocast(x.device.type, enabled=False):
                y = (xr.float() @ dense_zorn(w.float()).T).half()
        return y.view(*x.shape[:-1], self.out_features).to(x.dtype)

    @torch.no_grad()
    def refit_scales(self, x, target, ridge=0.01):
        """Small CPU calibration. Solve relative gain ridge on tied outputs, codes fixed.

        Mutates scales only. Fit on separate calibration data, then score held-out.
        Each feature is the output contribution of one (64 blocks, component) scale.
        """
        if x.device.type != "cpu" or self.q.device.type != "cpu" or ridge <= 0:
            raise ValueError("reference refit requires CPU inputs and positive ridge")
        if (target.shape != (*x.shape[:-1], self.out_features) or x.shape[-1] != self.in_features
                or not torch.isfinite(x).all() or not torch.isfinite(target).all()):
            raise ValueError("invalid calibration data")
        g = self.in_features//512
        xr = rotate_blocks(x.half(), self.signs).double().reshape(-1, g, 64, 8)
        teacher = target.double().reshape(-1, self.out_features//8, 8)
        units = torch.eye(8, dtype=torch.double)
        table = zorn(units[:, None], units[None])  # [weight coord,input coord,output coord]
        proposed = self.scales.clone()
        for j, q in enumerate(self.q):
            ids = torch.stack((q & 15, q >> 4), -1).reshape(g, 64, 8).long()
            base = self.scales[j].double()
            w = self.lut[ids].double() * base[:, None]
            features = torch.einsum("gic,mgiu,cuo->mogc", w, xr, table).reshape(-1, g*8)
            h = features.T @ features
            penalty = ridge * h.diagonal().mean().clamp_min(1e-20)
            h.diagonal().add_(penalty)
            residual = teacher[:, j].reshape(-1) - features.sum(1)
            delta = torch.linalg.solve(h, features.T @ residual).view_as(base)
            proposed[j] = (base * (1 + delta.clamp(-0.25, 0.25))).half()
        if not torch.isfinite(unpack_lut4(self.q, proposed, self.lut)).all():
            raise ValueError("invalid refit")
        self.scales.copy_(proposed)
        return self
