"""Group scale fitting and single-vector dispatch."""

import os
import ctypes as ct
import torch
from torch import nn
import torch.nn.functional as F
from data import check
from functools import lru_cache


POS = [
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
]
GAUSS = [-v for v in reversed(POS)] + POS


@lru_cache(None)
def kernel():
    launch = ct.CDLL(os.environ["NATIVE_LIB"]).launch
    launch.argtypes = [ct.c_void_p] * 6 + [
        ct.c_size_t,
        ct.c_size_t,
        ct.c_int,
        ct.c_void_p,
    ]
    launch.restype = ct.c_int
    return launch


class Linear(nn.Module):
    def __init__(self, parts, bias, expand, resident):
        super().__init__()
        q, s, d, lut = parts
        self.parts = tuple(x.cuda() if resident and x is not None else x for x in parts)
        self.bias = bias
        self.expand = expand
        self.mode = 2 if q.dtype == torch.int8 else (4 if d is None else 0)
        self.n, self.k = len(q), s.shape[1] * 64
        self.register_buffer(
            "weight", torch.empty(0, device="cuda", dtype=torch.bfloat16)
        )

    def forward(self, x):
        q, s, d, lut = (t.cuda() if t is not None else None for t in self.parts)
        if x.numel() == self.k:
            x = x.contiguous()
            y = x.new_empty((*x.shape[:-1], self.n))
            rc = kernel()(
                *(
                    t.data_ptr() if t is not None else None
                    for t in (x, d, q, s, lut, y)
                ),
                self.n,
                self.k,
                self.mode,
                torch.cuda.current_stream().cuda_stream,
            )
            check(rc == 0, "projection launch")
        else:
            outs = []
            tile = 2048 if self.k >= 14336 and self.parts[0].is_cuda else 8192
            for i in range(0, self.n, tile):
                w = self.expand(q[i : i + tile], s[i : i + tile], d, lut, x.dtype)
                outs.append(F.linear(x, w))
                del w
            y = outs[0] if len(outs) == 1 else torch.cat(outs, -1)
        return y if self.bias is None else y + self.bias
