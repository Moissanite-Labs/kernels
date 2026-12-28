"""Build from source and bind the packed projections to the active stream."""

import ctypes as ct
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "kernels.so"
        env = os.environ.copy()
        env.setdefault(
            "CUDA_ARCH", "".join(map(str, torch.cuda.get_device_capability()))
        )
        subprocess.run(
            ["bash", str(Path(__file__).with_name("build.sh")), str(path)],
            env=env,
            check=True,
        )
        lib = ct.CDLL(str(path))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.launch.argtypes = [ptr] * 6 + [size, size, ct.c_int, ptr]
    lib.gemv.argtypes = [ptr] * 4 + [size, size, ct.c_int, ptr]
    lib.rotate_inputs.argtypes = [ptr] * 3 + [ct.c_uint] * 2 + [ptr]
    lib.multi.argtypes = [ptr] * 5 + [ct.c_uint] * 3 + [ptr]
    return lib


def reference(layer, x):
    if x.numel() != layer.in_features:
        return type(layer).forward(layer, x)
    x = x.contiguous()
    check(x.is_cuda and x.dtype == torch.bfloat16, "Expected BF16 CUDA input")
    y = x.new_empty((*x.shape[:-1], layer.out_features))
    parts = (x, layer.signs, layer.data, layer.scales, layer.levels, y)
    rc = library().launch(
        *(t.data_ptr() if t is not None else None for t in parts),
        layer.out_features,
        layer.in_features,
        2 if layer.signs is None else 0,
        torch.cuda.current_stream().cuda_stream,
    )
    check(rc == 0, "Reference projection failed")
    return y if layer.bias is None else y + layer.bias


def prepare(model, runtime):
    for layer in model.modules():
        if type(layer) is runtime.PackedLinear:
            if layer.signs is not None:
                layer.signs = layer.signs.half()
            layer.forward = reference.__get__(layer)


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


def packed(layer, x):
    x = x.contiguous()
    n, k = layer.out_features, layer.in_features
    width = x.numel() // k
    check(x.dtype == torch.bfloat16 and x.size(-1) == k and x.is_cuda, "vector")
    y = x.new_empty((*x.shape[:-1], n))
    q, s, d, lut = layer.data, layer.scales, layer.signs, layer.levels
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


def install(model, runtime):
    """Reorder complete code bytes once, after prefill. No requantisation."""
    for layer in model.modules():
        if type(layer) is not runtime.PackedLinear:
            continue
        n, k = layer.out_features, layer.in_features
        check(k % 1024 == 0 and n % 4 == 0, "Unexpected packed layout")
        if layer.signs is not None:
            layer.data = (
                layer.data.view(n // 4, 4, k // 1024, 4, 128)
                .permute(0, 2, 4, 3, 1)
                .contiguous()
            )
        layer.forward = packed.__get__(layer)
    model.model.precompute_loop_conditioning(4)
