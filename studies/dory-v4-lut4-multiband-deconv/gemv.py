from functools import lru_cache
import ctypes as ct
import os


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
