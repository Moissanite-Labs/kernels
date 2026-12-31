#!/usr/bin/env python3
"""Compile WD-CSD to SM86 PTX and cubin on CPU. Never create a driver or launch a kernel."""

from __future__ import annotations

import io
import os
import re
import sys
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory


STRIDES = ("skb", "skh", "skn", "skd", "svb", "svh", "svn", "svd")
KV_TYPES = (("bf16", 0), ("fp16", 0), ("i8", 1), ("i8", 2))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def source(kernel, constants, dtype="fp32", strided=False):
    """Match the JIT signature, including unit inner strides and alignment for packed K/V."""
    from triton.compiler import ASTSource

    types = dict.fromkeys("Q Mu Radius Box UB LB KS VS Part Out M Z".split(), "*fp32")
    types.update(dict.fromkeys(("Lengths", "Ids", "Counts", "Pivot"), "*i32"))
    types.update(K="*" + dtype, V="*" + dtype, scale="fp32", margin="fp32")
    types.update(dict.fromkeys(STRIDES, "i32"))
    expected = {p.name for p in kernel.params if p.is_constexpr}
    require(expected == constants.keys(), f"{kernel.__name__} constexpr mismatch {expected ^ constants.keys()}")
    constants = constants.copy()
    if "skd" in kernel.arg_names and not strided:
        constants.update(skd=1, svd=1)

    sig, attrs = {}, {}
    for i, key in enumerate(kernel.arg_names):
        if key in constants:
            sig[key] = "constexpr"
            continue
        sig[key] = types[key]
        if strided and key in ("K", "V", *STRIDES):
            continue
        if sig[key].startswith("*") or key in STRIDES:
            attrs[(i,)] = [["tt.divisibility", 16]]
    return ASTSource(kernel, signature=sig, constexprs=constants, attrs=attrs)


def cases(kernels):
    for d, bc in product((128, 64), (64, 32)):
        dims = dict(H=32, G=4, D=d, BC=bc, N=131072, C=131072 // bc)
        for dtype, mode in KV_TYPES:
            for splits in (1, 4):
                args = dict(**dims, MODE=mode, MASKED=False, SPLITS=splits)
                yield source(kernels._wd_csd_sparse_flash_decode_kernel, args, dtype)
        for boxed, audit in product((False, True), repeat=2):
            args = dict(**dims, BOXED=boxed, MASKED=audit, AUDIT=audit, TILE=16, PACK=128)
            yield source(kernels._wd_csd_screen_kernel, args)

    # Also cover a masked packed decode at the low end and a partial final cluster
    # with arbitrary K/V strides. Exercise MASKED and AUDIT independently.
    short = dict(H=32, G=4, D=64, BC=32, N=2048, C=64)
    tail = dict(H=32, G=4, D=128, BC=64, N=8193, C=129)
    for dims, masked in ((short, False), (tail, True)):
        args = dict(**dims, BOXED=True, MASKED=masked, AUDIT=not masked, TILE=16, PACK=128)
        yield source(kernels._wd_csd_screen_kernel, args)
    for dtype, mode in KV_TYPES:
        args = dict(**short, MODE=mode, MASKED=True, SPLITS=1)
        yield source(kernels._wd_csd_sparse_flash_decode_kernel, args, dtype)
        for splits in (1, 4):
            args = dict(**tail, MODE=mode, MASKED=True, SPLITS=splits)
            yield source(kernels._wd_csd_sparse_flash_decode_kernel, args, dtype, strided=True)
    # Reproduce the pending guarded benchmark including both audit and timed paths.
    for n in (8192, 32768, 65536, 131072):
        dims = dict(H=32, G=4, D=128, BC=32, N=n, C=n // 32)
        for audit in (False, True):
            if n != 131072 or audit:
                args = dict(**dims, BOXED=True, MASKED=False, AUDIT=audit, TILE=16, PACK=128)
                yield source(kernels._wd_csd_screen_kernel, args)
        for dtype, mode in (("bf16", 0), ("i8", 1), ("i8", 2)):
            args = dict(**dims, MODE=mode, MASKED=False, SPLITS=8)
            yield source(kernels._wd_csd_sparse_flash_decode_kernel, args, dtype)
    for d, splits in product((64, 128), (2, 4, 8, 16)):
        yield source(kernels._wd_csd_splitk_reduce_kernel, dict(D=d, SPLITS=splits))


def resources(kernel, log, warps):
    """Use the actual assembler output. PTX virtual registers do not measure allocation."""
    name = kernel.name
    ptx = kernel.asm["ptx"]
    require(kernel.module is None, f"{name} unexpectedly loaded a device module")
    require(kernel.asm["cubin"].startswith(b"\x7fELF"), f"{name} cubin missing")
    require(re.findall(r"(?m)^\.target\s+(\w+)", ptx) == ["sm_86"], f"{name} PTX target")
    require(re.findall(r"\.visible\s+\.entry\s+(\w+)", ptx) == [name], f"{name} PTX entry")
    require(re.search(rf"\.reqntid\s+{warps * 32}\b", ptx), f"{name} thread count")
    require("ld.global" in ptx and "st.global" in ptx, f"{name} missing global I/O")
    require(re.search(r"\bmul(?:\.rn)?\.f32\b", ptx), f"{name} missing FP32 arithmetic")
    require(not re.search(r"\b(?:w?mma|tf32)\b|\b(?:add|sub|mul|fma)\S*\.(?:bf16|f16)", ptx),
            f"{name} reduced-precision arithmetic in PTX")

    require(f"Compiling entry function '{name}' for 'sm_86'" in log, f"{name} ptxas target")
    used = re.findall(r"Used (\d+) registers\b", log)
    spills = re.findall(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", log)
    require(len(used) == len(spills) == 1, f"{name} incomplete ptxas report\n{log}")
    regs = int(used[0])
    require(0 < regs <= 255, f"{name} registers/thread={regs}")
    require(((regs + 7) // 8 * 8) * 32 * warps <= 65536, f"{name} registers/block")
    require(spills == [("0", "0")], f"{name} spill stores/loads={spills} bytes")
    # Triton reports dynamic shared memory. ptxas additionally reports any static bytes.
    static = sum(map(int, re.findall(r"(\d+) bytes smem\b", log)))
    shared = kernel.metadata.shared + static
    require(0 <= shared <= 99 * 1024, f"{name} shared={shared} bytes")
    return regs, shared


def run():
    import triton
    from triton.backends.compiler import GPUTarget

    # Block accidental driver discovery, including during the kernel module import.
    triton.runtime.driver.set_active(object())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fused_wd_csd_decode as kernels

    target = GPUTarget("cuda", 86, 32)
    assembler = triton.knobs.nvidia.ptxas
    bundled = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
    require(Path(assembler.path).samefile(bundled), "expected Triton's bundled ptxas")
    print(f"offline sm_86 triton={triton.__version__} ptxas={assembler.version} stages={kernels._LAUNCH['num_stages']}")
    results = []
    for src in cases(kernels):
        params = {src.fn.arg_names[i]: int(v) for (i,), v in src.constants.items()}
        config = " ".join(f"{k}={v}" for k, v in params.items())
        warps = kernels._LAUNCH["num_warps"]
        if "K" in src.signature:
            layout = "packed" if "skd" in params else "strided"
            config += f" KV={src.signature['K'][1:]} layout={layout}"
            warps = kernels._decode_warps(params["D"], params["BC"])
        label = f"{src.name} {config} warps={warps}"
        # The NVIDIA backend runs ptxas -v. Capture that exact invocation and drop its timing.
        log = io.StringIO()
        try:
            with redirect_stdout(log):
                compiled = triton.compile(src, target=target, options=dict(kernels._LAUNCH, num_warps=warps))
            require(compiled.metadata.target == target and compiled.name == src.name, "wrong kernel")
            require(not compiled.metadata.enable_fp_fusion, "unexpected floating point contraction")
            regs, shared = resources(compiled, log.getvalue(), warps)
        except Exception as exc:
            raise RuntimeError(f"offline compilation failed for {label}") from exc
        print(f"{label} regs={regs} shared_B={shared} spill_store_B=0 spill_load_B=0")
        results.append((regs, shared))
    require(len(results) == 89, "expected 25 screen, 56 sparse and 8 reduction specializations")
    print(f"SM86 PASS variants={len(results)} max_regs={max(r for r, _ in results)} "
          f"max_shared_B={max(s for _, s in results)} spills=0")


if __name__ == "__main__":
    # An isolated cache forces fresh compiler and assembler output even after earlier runs.
    with TemporaryDirectory(prefix="wd-csd-") as cache:
        os.environ.pop("TRITON_INTERPRET", None)
        os.environ.pop("TRITON_PTXAS_PATH", None)
        os.environ.update(CUDA_VISIBLE_DEVICES="", FLA_TILELANG="0", TRITON_CACHE_DIR=cache,
                          TRITON_DUMP_PTXAS_LOG="1", TRITON_ALWAYS_COMPILE="1",
                          TRITON_KERNEL_DUMP="0", TRITON_STORE_BINARY_ONLY="0",
                          TRITON_KERNEL_OVERRIDE="0", TRITON_BACKENDS_IN_TREE="1")
        run()
