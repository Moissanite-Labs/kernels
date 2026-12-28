import ctypes as c
import os
from pathlib import Path

import numpy as np
import torch

from books import NF4, levels, panels

R = Path(".")
P = c.c_void_p
S = c.c_size_t


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Args(c.Structure):
    _fields_ = [(n, P) for n in "codes meta x sign table planes y".split()] + [
        ("n", S),
        ("k", S),
    ]


def library(path=None):
    lib = c.CDLL(path or os.environ["NATIVE_LIB"])
    lib.launch.argtypes = [Args, S, S, P]
    lib.w8.argtypes = [P] * 4 + [S] * 3 + [P]
    return lib


def book(kind):
    if kind == "uniform":
        return np.arange(-7, 9, dtype="f")
    if kind == "nf4":
        return NF4.astype("f")
    return np.r_[levels(4), panels(4).astype("e").ravel()].astype("f")


def device(x):
    return torch.as_tensor(x, device="cuda")
