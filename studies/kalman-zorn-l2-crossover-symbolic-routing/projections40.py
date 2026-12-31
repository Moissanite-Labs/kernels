"""Door 40. Rank-21 training and *direct* Zorn LUT4 decode.

RankLinear ties each 8x8 block to a left multiplication. PackedLinear may
instead encode a free matrix by embedding each scalar in the Zorn unit.
Only the former has eight coefficients per *block*. No rank transforms
are used at decode. The two Door 28 modules are unmodified snapshots.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

import triton_z21_block_gemm as kernels
from z21_octonion_linear import (dense_zorn, pack_lut4, rotate_blocks, scheme,
                                 unpack_lut4, zorn)


def _round(width, grain):
    return ((width + grain - 1) // grain) * grain


def _pad(x, width):
    return x if width == x.shape[-1] else F.pad(x, (0, width - x.shape[-1]))


def _bias(layer):
    return None if layer.bias is None else layer.bias.detach().float().clone()


class RankLinear(nn.Module):
    """FP32 masters with Door 28's transformed FP16 batched products on CUDA.

    CPU and double run the real-valued reference with no FP16 casts.
    Edge rows/columns are cropped/zero-padded consistently in both paths.
    """
    def __init__(self, in_features, out_features, bias=False, *, device=None, dtype=None):
        super().__init__()
        if min(in_features, out_features) <= 0:
            raise ValueError("positive widths required")
        self.in_features, self.out_features = in_features, out_features
        i, j = _round(in_features, 8)//8, _round(out_features, 8)//8
        self.weight = nn.Parameter(torch.empty(j, i, 8, device=device, dtype=dtype))
        self.bias = (nn.Parameter(self.weight.new_zeros(out_features)) if bias else None)
        # Four nonzeros per full eight-input row. Match nn.Linear's 1/3 output variance.
        nn.init.normal_(self.weight, std=math.sqrt(2/(3*in_features)))
        desc = scheme("Z21")
        if desc["d"] != [1]*21:
            raise ValueError("rank coefficients need unit divisors")
        for key in ("U", "V", "W"):
            self.register_buffer(key, self.weight.new_tensor(desc[key]), persistent=False)

    def dense_weight(self):
        return dense_zorn(self.weight)[:self.out_features, :self.in_features]

    @classmethod
    @torch.no_grad()
    def from_dense(cls, layer):
        """Frobenius projection, including occurrence counts in truncated blocks."""
        w = layer.weight.detach()
        n, k = w.shape
        out = cls(k, n, layer.bias is not None, device=w.device, dtype=w.dtype)
        j, i, _ = out.weight.shape
        eye = torch.eye(8, device=w.device, dtype=w.dtype)
        basis = zorn(eye[:, None], eye[None]).transpose(1, 2).reshape(8, 64)

        def blocks(t):
            p = F.pad(t, (0, i*8-k, 0, j*8-n))
            return p.view(j, 8, i, 8).transpose(1, 2).reshape(j, i, 64)
        count = blocks(torch.ones_like(w)) @ basis.abs().T
        out.weight.copy_((blocks(w) @ basis.T) / count.clamp_min(1))
        if layer.bias is not None:
            out.bias.copy_(layer.bias)
        return out

    def forward(self, x):
        if x.shape[-1] != self.in_features or x.dtype != self.weight.dtype:
            raise ValueError("match RankLinear input width and master dtype")
        j, i, _ = self.weight.shape
        a = (self.weight @ self.U).permute(2, 1, 0)
        b = (_pad(x, 8*i).reshape(-1, i, 8) @ self.V).permute(2, 0, 1)
        if x.is_cuda and x.dtype == torch.float32:
            a, b = a.half(), b.half()
        p = torch.bmm(b.contiguous(), a.contiguous()).permute(1, 2, 0).to(x.dtype)
        y = (p @ self.W.T).reshape(*x.shape[:-1], 8*j)[..., :self.out_features]
        return y if self.bias is None else y + self.bias


def _scalar_coefficients(weight):
    n, k = weight.shape
    return F.pad(weight, (0, 0, 0, _round(n, 8)-n)).reshape(-1, 8, k).transpose(1, 2)


def _scalar_lift(x):
    # For e=(1,1,0,...,0), w*e = w. Free dense matrices need no tying.
    return F.pad(x.unsqueeze(-1).expand(*x.shape, 2), (0, 6)).flatten(-2)


class PackedLinear(nn.Module):
    """Frozen inference snapshot. The prefill matrix is a charged FP32 cache.

    For CUDA M=1,16 use Door 28's signed rotation and direct packed kernel.
    All other calls use the unrotated, dequantized FP32 prefill matrix.
    The explicit fused() method supports CPU testing under TRITON_INTERPRET=1.
    """
    def __init__(self, layer, scalar, seed):
        super().__init__()
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.scalar = scalar
        coeff = _scalar_coefficients(layer.weight) if scalar else layer.weight
        pad_i = _round(coeff.size(1), 64) - coeff.size(1)
        wire = pack_lut4(F.pad(coeff, (0, 0, 0, pad_i)), seed)
        for key, value in zip(("q", "scales", "lut", "signs"), wire, strict=True):
            self.register_buffer(key, value)
        self.register_buffer("bias", _bias(layer))
        self.register_buffer("prefill_weight", self._reconstruct().contiguous(), persistent=False)

    @classmethod
    @torch.no_grad()
    def from_rank(cls, layer, seed=28):
        if not isinstance(layer, RankLinear):
            raise TypeError("expected RankLinear")
        return cls(layer, False, seed)

    @classmethod
    @torch.no_grad()
    def from_dense(cls, layer, seed=28):
        if not isinstance(layer, nn.Linear):
            raise TypeError("expected nn.Linear")
        return cls(layer, True, seed)

    def wire_bytes(self):
        """Codes, signs, scales, LUT and bias only. Excludes prefill_weight."""
        return sum(t.numel()*t.element_size() for t in
                   (self.q, self.signs, self.scales, self.lut, self.bias) if t is not None)

    def _reconstruct(self):
        # If R = H D acts on activations, effective coefficients use R^T = D H.
        w = unpack_lut4(self.q, self.scales, self.lut).float()
        h = rotate_blocks(w.flatten(1), torch.ones_like(self.signs))
        c = h.view_as(w) * self.signs[:, None]
        if self.scalar:
            weight = c.transpose(1, 2).flatten(0, 1)
        else:
            weight = dense_zorn(c[:, :_round(self.in_features, 8)//8])
        return weight[:self.out_features, :self.in_features].clone()

    def dense_weight(self):
        return self.prefill_weight

    def expanded_rotated(self):
        """FP16 dequantized dense baseline. Build outside timed decode loops."""
        return dense_zorn(unpack_lut4(self.q, self.scales, self.lut).float()).half()

    def rotated_input(self, x):
        if x.size(-1) != self.in_features or not x.is_floating_point():
            raise ValueError("wrong projection input")
        flat = x.reshape(-1, self.in_features).half()
        lifted = _scalar_lift(flat) if self.scalar else flat
        padded = _pad(lifted, self.signs.numel()*8).contiguous()
        if x.is_cuda or isinstance(kernels._kernel, kernels.InterpretedFunction):
            return kernels.rotate(padded, self.signs)
        return rotate_blocks(padded, self.signs)

    @torch.no_grad()
    def fused(self, x):
        xr = self.rotated_input(x)
        # DIRECT is a compile-time constant. No rank-21 arithmetic in this binary.
        y = kernels.z21_lut4(xr, self.q, self.scales, self.lut, direct=True)
        y = y[:, :self.out_features].reshape(*x.shape[:-1], self.out_features)
        return (y if self.bias is None else y.float() + self.bias).to(x.dtype)

    @torch.no_grad()
    def forward(self, x):
        if x.is_cuda and x.numel()//self.in_features in (1, 16):
            return self.fused(x)
        return F.linear(x.float(), self.prefill_weight, self.bias).to(x.dtype)
