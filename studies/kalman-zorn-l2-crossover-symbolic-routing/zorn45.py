"""Door 45 native Zorn m=1 inference. All matrices have eight tied
coefficients per 8x8 block and a nonuniform FP16 codebook per projection.
Only prefill and dense controls materialize the expanded weight matrix.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction

from z21_octonion_linear import GAUSSIAN, dense_zorn, zorn

# Signed 1-based coefficient on each edge of the left action. 0 means zero.
# Used only by GPU dense expansion, checked separately against basis products.
_EDGES = (
    (1, 0, 0, 3, 0, 5, 0, 7),
    (0, 2, 4, 0, 6, 0, 8, 0),
    (0, 3, 1, 0, 0, 8, 0, -6),
    (4, 0, 0, 2, -7, 0, 5, 0),
    (0, 5, 0, -8, 1, 0, 0, 4),
    (6, 0, 7, 0, 0, 2, -3, 0),
    (0, 7, 0, 6, 0, -4, 1, 0),
    (8, 0, -5, 0, 3, 0, 0, 2),
)


@triton.jit
def _expand(Q, Table, Edges, Dense, K: tl.constexpr):
    p = tl.program_id(0) * 256 + tl.arange(0, 256)
    row, col = p // K, p % K
    edge = tl.load(Edges + (row & 7)*8 + (col & 7)).to(tl.int32)
    word = tl.load(Q + (row // 8)*(K // 8) + col // 8)
    shift = ((tl.abs(edge)-1) & 7) * 4
    value = tl.load(Table + ((word >> shift) & 15))
    tl.store(Dense + p, tl.where(edge == 0, 0., tl.where(edge < 0, -value, value)))


@triton.jit
def _activate(X, base, B: tl.constexpr):
    # A single contiguous vector of eight FP16 values per thread.
    vals = tl.load(X + base*8 + tl.arange(0, B*8))
    even, odd = tl.split(tl.reshape(vals, (B, 2, 2, 2)))
    ae, cg = tl.split(even)
    bf, dh = tl.split(odd)
    a, e = tl.split(ae)
    c, g = tl.split(cg)
    b, f = tl.split(bf)
    d, h = tl.split(dh)
    return (a.to(tl.float32), b.to(tl.float32), c.to(tl.float32), d.to(tl.float32),
            e.to(tl.float32), f.to(tl.float32), g.to(tl.float32), h.to(tl.float32))


@triton.jit
def _accumulate(prior, x, words, lut, B: tl.constexpr):
    octets = tl.reshape(words, (B//32, 32))
    w = ()
    for s in tl.static_range(0, 32, 4):
        code = (octets >> s) & 15
        w += (tl.reshape(tl.gather(lut, code, axis=1), (B,)),)
    a, b, u1, v1, u2, v2, u3, v3 = w
    c, d, x1, y1, x2, y2, x3, y3 = x
    return (prior[0] + a*c + u1*y1 + u2*y2 + u3*y3,
            prior[1] + b*d + v1*x1 + v2*x2 + v3*x3,
            prior[2] + a*x1 + u1*d - v2*y3 + v3*y2,
            prior[3] + v1*c + b*y1 + u2*x3 - u3*x2,
            prior[4] + a*x2 + u2*d - v3*y1 + v1*y3,
            prior[5] + v2*c + b*y2 + u3*x1 - u1*x3,
            prior[6] + a*x3 + u3*d - v1*y2 + v2*y1,
            prior[7] + v3*c + b*y3 + u1*x2 - u2*x1)


@triton.jit
def _sum8(accs, B: tl.constexpr):
    a, b, c, d, e, f, g, h = accs
    even = tl.join(tl.join(a, e), tl.join(c, g))
    odd = tl.join(tl.join(b, f), tl.join(d, h))
    return tl.sum(tl.reshape(tl.join(even, odd), (B, 8)), 0).to(tl.float16)


@triton.jit
def _gemv(X, Q, Table, Residual, Y, I: tl.constexpr, J: tl.constexpr,
          KIND: tl.constexpr, B: tl.constexpr):
    # One CTA per eight outputs, one 32-coefficient-block stripe per warp.
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    lut = tl.reshape(tl.load(Table + (lane & 15)).to(tl.float32), (B//32, 32))
    zero = tl.full((B,), 0., tl.float32)
    acc = (zero, zero, zero, zero, zero, zero, zero, zero)
    value = acc
    for base in range(0, I, B):
        x = _activate(X, base, B)
        pos = row*I + base + lane
        acc = _accumulate(acc, x, tl.load(Q + pos), lut, B)
        if KIND == 'up':
            value = _accumulate(value, x, tl.load(Q + pos + J*I), lut, B)
    p = row*8 + tl.arange(0, 8)
    y = _sum8(acc, B)
    if KIND == 'up':
        a = y.to(tl.float32)
        y = (a*tl.sigmoid(a)).to(tl.float16) * _sum8(value, B)
    elif KIND == 'down':
        y = y + tl.load(Residual + p)
    tl.store(Y + p, y)


def tile(k):
    return 4 if k % 1024 == 0 else (2 if k % 512 == 0 else 1)


@dataclass(frozen=True)
class Packed:
    words: torch.Tensor
    lut: torch.Tensor

    @property
    def nbytes(self):
        return self.words.nbytes + self.lut.nbytes

    @property
    def shape(self):
        return (self.words.shape[0]*8, self.words.shape[1]*8)

    def dense(self):
        """Expand before timing. The GPU path writes directly into the FP16 control."""
        n, k = self.shape
        if self.words.is_cuda or isinstance(_expand, InterpretedFunction):
            edges = torch.tensor(_EDGES, dtype=torch.int8, device=self.words.device)
            out = torch.empty((n, k), dtype=torch.float16, device=self.words.device)
            _expand[(n*k//256,)](self.words, self.lut, edges, out, k, num_warps=4, num_stages=1,
                                  enable_fp_fusion=True)
            return out
        # Slice for bounded temporary memory even on the widest CPU controls.
        out = torch.empty((n, k), dtype=torch.float16)
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        for start in range(0, n, 256):
            w = self.words[start//8:start//8+32]
            codes = ((w[..., None] >> shifts) & 15).long()
            out[start:start+256].copy_(dense_zorn(self.lut[codes]))
        return out

    def _cpu_linear(self, x):
        # Use the 32-product action without materializing an expanded map.
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        blocks = x.float().reshape(-1, 8)
        sums = []
        for words in self.words.split(64):
            codes = ((words[..., None] >> shifts) & 15).long()
            partials = zorn(self.lut[codes].float(), blocks)
            sums.append(partials.sum(dim=1).half())
        return torch.cat(sums).flatten()

    def apply(self, x, kind, residual=None):
        """Forward-only FP16 vector [k] -> [n] (or [n/2] on a fused up/gate)."""
        n, k = self.shape
        if (x.shape != (k,) or x.dtype != torch.float16 or not x.is_contiguous()
                or x.device != self.words.device or kind not in ('up', 'down', 'out')
                or kind == 'up' and n % 16):
            raise ValueError('invalid activation vector or mode')
        if kind == 'down':
            if (residual is None or residual.shape != (n,) or residual.dtype != torch.float16
                    or residual.device != x.device or not residual.is_contiguous()):
                raise ValueError('expected matching residual')
        elif residual is not None:
            raise ValueError('unexpected residual')
        if not (x.is_cuda or isinstance(_gemv, InterpretedFunction)):
            linear = self._cpu_linear(x)
            if kind == 'up':
                a, b = linear.chunk(2)
                return F.silu(a) * b
            return linear + residual if kind == 'down' else linear
        w = tile(k)
        rows = n//2 if kind == 'up' else n
        out = torch.empty(rows, dtype=torch.float16, device=x.device)
        _gemv[(rows//8,)](x, self.words, self.lut, residual, out, k//8, rows//8,
                          kind, w*32, num_warps=w, num_stages=1, enable_fp_fusion=True)
        return out


def make(k, n, device, seed):
    """Seeded native compressed weights. Each code is uniform in [0,16).
    A map-wide scale is folded into the nonuniform codebook before storage.
    Each output row has k/2 nonzero entries with expected squared norm 1/3.
    """
    if k < 256 or k % 256 or n < 8 or n % 8:
        raise ValueError('expected input multiple of 256 and output multiple of 8')
    gen = torch.Generator(device=device).manual_seed(seed)
    words = torch.randint(-2**31, 2**31, (n//8, k//8), device=device,
                          dtype=torch.int32, generator=gen)
    scale = math.sqrt(2.0 * len(GAUSSIAN) / (3*k*sum(v*v for v in GAUSSIAN)))
    lut = torch.tensor([scale*v for v in GAUSSIAN], device=device, dtype=torch.float16)
    return Packed(words, lut)
