import ctypes as ct
import torch
import gemv
from data import check
from packing import Linear
from functools import lru_cache


@lru_cache(None)
def library():
    lib = gemv.library()
    lib.rotate_inputs.argtypes = [ct.c_void_p] * 3 + [ct.c_uint] * 2 + [ct.c_void_p]
    lib.multi.argtypes = [ct.c_void_p] * 5 + [ct.c_uint] * 3 + [ct.c_void_p]
    return lib


def packed(layer, x):
    x = x.contiguous()
    n, k = layer.n, layer.k
    width = x.numel() // k
    check(x.dtype == torch.bfloat16 and x.size(-1) == k and x.is_cuda, "vector")
    y = x.new_empty((*x.shape[:-1], n))
    q, s, d, lut = layer.parts
    stream = torch.cuda.current_stream().cuda_stream
    if d is not None:
        temp = x.new_empty(x.shape, dtype=torch.float32)
        check(
            library().rotate_inputs(
                x.data_ptr(), d.data_ptr(), temp.data_ptr(), k, width, stream
            )
            == 0,
            "rotate",
        )
        x = temp
    check(
        library().multi(
            x.data_ptr(),
            q.data_ptr(),
            s.data_ptr(),
            lut.data_ptr() if d is not None else None,
            y.data_ptr(),
            n,
            k,
            width,
            stream,
        )
        == 0,
        "multi",
    )
    return y if layer.bias is None else y + layer.bias


def install(model):
    for mod in model.modules():
        if not isinstance(mod, Linear):
            continue
        q, s, d, lut = mod.parts
        if d is not None:
            check(mod.mode == 0 and mod.k % 1024 == 0, "packed layout")
            q = (
                q.view(mod.n // 4, 4, mod.k // 1024, 4, 128)
                .permute(0, 2, 4, 3, 1)
                .contiguous()
            )
            mod.parts = (q, s, d, lut)
        mod.forward = packed.__get__(mod)
