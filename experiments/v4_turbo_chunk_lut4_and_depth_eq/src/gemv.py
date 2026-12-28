from functools import lru_cache
import ctypes as ct
import os
import torch
from data import check


@lru_cache(None)
def library():
    lib = ct.CDLL(os.environ["NATIVE_LIB"])
    lib.gemv.argtypes = [ct.c_void_p] * 4 + [
        ct.c_size_t,
        ct.c_size_t,
        ct.c_int,
        ct.c_void_p,
    ]
    lib.kernels.argtypes = [ct.c_void_p]
    return lib


def linear(x, w, b):
    check(
        x.dtype == w.dtype == torch.bfloat16
        and w.is_contiguous()
        and (b is None or b.dtype == x.dtype),
        "bf16",
    )
    x = x.contiguous()
    n, k = w.shape
    check(x.shape[-1] == k, "inner dimension")
    y = x.new_empty((*x.shape[:-1], n))
    rc = library().gemv(
        x.data_ptr(),
        w.data_ptr(),
        None if b is None else b.data_ptr(),
        y.data_ptr(),
        n,
        k,
        x.numel() // k,
        torch.cuda.current_stream().cuda_stream,
    )
    check(rc == 0, "gemv launch")
    return y
