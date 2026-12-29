"""Forward-only Door 28 kernels. Left weights, right activations, Zorn basis.

Run this file with CUDA_VISIBLE_DEVICES="" to check the literal CSE and lower
to target-independent IR. Set TRITON_INTERPRET=1 in a fresh process to test
the actual kernels on CPU tensors. Optional --offline-sm86 uses the toolkit
as a cross-compiler only. None of these tests executes GPU code.
"""
if __name__ == "__main__":
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ast
import inspect
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction


@triton.jit
def _z21(w, x):
    # Straight-line expansion of Door 25 Z21 signed_pairs in wire order.
    # w8..14, x8..14 and p21..27 are shared wires for U^T, V^T and W.
    w0, w1, w2, w3, w4, w5, w6, w7 = w
    x0, x1, x2, x3, x4, x5, x6, x7 = x
    w8 = w3 - w5
    w9 = w0 + w2
    w10 = w1 - w7
    w11 = w6 - w8
    w12 = w2 + w4
    w13 = w5 + w6
    w14 = w8 - w9
    x8 = x0 - x4
    x9 = x1 - x5
    x10 = x3 - x6
    x11 = x2 + x7
    x12 = x0 - x2
    x13 = x4 + x6
    x14 = x1 - x10

    p0 = (w5 + w9) * (x6 - x8)
    p1 = (w7 + w9) * x12
    p2 = w3 * x7
    p3 = (-w1 - w8) * x11
    p4 = (w10 + w11 + w12) * (-x6)
    p5 = w7 * (-x3)
    p6 = (w12 + w13) * (-x9)
    p7 = (-w0) * x4
    p8 = (w11 - w1) * (x5 - x11)
    p9 = (w2 + w7) * (x5 + x12 - x3)
    p10 = (-w10) * (-x10)
    p11 = w5 * (x4 + x14)
    p12 = (-w8) * (x7 + x8)
    p13 = w11 * (x7 - x5 - x13)
    p14 = (-w4 - w10 - w14) * (-x2)
    p15 = w4 * x1
    p16 = (-w14) * (-x8)
    p17 = w2 * (x8 - x3 - x9)
    p18 = w13 * (x7 + x9)
    p19 = (w6 - w0 - w3) * x13
    p20 = (w5 - w1) * (x14 - x11)

    p21 = p7 + p16
    p22 = p12 + p21
    p23 = p2 + p5
    p24 = p0 + p19
    p25 = p17 + p22
    p26 = p2 - p18
    p27 = p3 - p22
    return (p6 + p15 - p25 - p26,
            p10 + p11 - p3 - p20 - p23,
            p9 - p1 - p23 - p25,
            p10 + p21 - p4 - p5 - p24,
            p15 + p23 - p7,
            -p8 - p13 - p24 - p27,
            p7 - p11 - p13 - p19 - p26,
            p1 - p14 - p27)


@triton.jit
def _zorn(w, x):
    a, b, u1, v1, u2, v2, u3, v3 = w
    c, d, x1, y1, x2, y2, x3, y3 = x
    return (a*c + u1*y1 + u2*y2 + u3*y3,
            b*d + v1*x1 + v2*x2 + v3*x3,
            a*x1 + u1*d - v2*y3 + v3*y2,
            v1*c + b*y1 + u2*x3 - u3*x2,
            a*x2 + u2*d - v3*y1 + v1*y3,
            v2*c + b*y2 + u3*x1 - u1*x3,
            a*x3 + u3*d - v1*y2 + v2*y1,
            v3*c + b*y3 + u1*x2 - u2*x1)


@triton.jit
def _octets(ptr, row, row_ok, base, I: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    k = base * 8 + tl.arange(0, B * 8)[None, :]
    mask = k < I * 8
    if row_ok is not None:
        mask = row_ok & mask
    t = tl.load(ptr + row * (I * 8) + k, mask, 0.)
    even, odd = tl.split(tl.reshape(t, (R, B, 2, 2, 2)).to(tl.float32))
    ae, cg = tl.split(even)
    bf, dh = tl.split(odd)
    a, e = tl.split(ae)
    c, g = tl.split(cg)
    b, f = tl.split(bf)
    d, h = tl.split(dh)
    return a, b, c, d, e, f, g, h


@triton.jit
def _unpack_pair(q, s, lut, ok):
    # Match the rounded FP16 reconstructed weight, then form sums in FP32.
    lo = tl.load(lut + (q & 15)).to(tl.float32)
    hi = tl.load(lut + (q >> 4)).to(tl.float32)
    a = lo * tl.load(s, ok, 0.).to(tl.float32)
    b = hi * tl.load(s + 1, ok, 0.).to(tl.float32)
    return a.to(tl.float16).to(tl.float32), b.to(tl.float16).to(tl.float32)


@triton.jit
def _packed(Q, S, LUT, j, base, I: tl.constexpr, B: tl.constexpr):
    p = base * 4 + tl.arange(0, B * 4)
    q = tl.load(Q + j * (I * 4) + p, p < 4 * I, 0).to(tl.int32)
    even, odd = tl.split(tl.reshape(q, (1, B, 2, 2)))
    q0, q2 = tl.split(even)
    q1, q3 = tl.split(odd)
    i = base + tl.arange(0, B)[None, :]
    s = S + (j * (I // 64) + i // 64) * 8
    a, b = _unpack_pair(q0, s, LUT, i < I)
    c, d = _unpack_pair(q1, s + 2, LUT, i < I)
    e, f = _unpack_pair(q2, s + 4, LUT, i < I)
    g, h = _unpack_pair(q3, s + 6, LUT, i < I)
    return a, b, c, d, e, f, g, h


@triton.jit
def _kernel(X, W, S, LUT, Y, M: tl.constexpr, I: tl.constexpr, J: tl.constexpr,
            R: tl.constexpr, B: tl.constexpr, PACKED: tl.constexpr, DIRECT: tl.constexpr):
    j = tl.program_id(0)
    m = tl.program_id(1) * R + tl.arange(0, R)
    a = tl.zeros((R, B), tl.float32)
    b, c, d, e, f, g, h = a, a, a, a, a, a, a
    for base in range(0, I, B):
        x = _octets(X, m[:, None], m[:, None] < M, base, I, R, B)
        if PACKED:
            w = _packed(W, S, LUT, j, base, I, B)
        else:
            w = _octets(W, j, None, base, I, 1, B)
        if DIRECT:
            ya, yb, yc, yd, ye, yf, yg, yh = _zorn(w, x)
        else:
            ya, yb, yc, yd, ye, yf, yg, yh = _z21(w, x)
        a += ya
        b += yb
        c += yc
        d += yd
        e += ye
        f += yf
        g += yg
        h += yh
    dest = Y + (m * J + j) * 8
    tl.store(dest, tl.sum(a, 1), m < M)
    tl.store(dest + 1, tl.sum(b, 1), m < M)
    tl.store(dest + 2, tl.sum(c, 1), m < M)
    tl.store(dest + 3, tl.sum(d, 1), m < M)
    tl.store(dest + 4, tl.sum(e, 1), m < M)
    tl.store(dest + 5, tl.sum(f, 1), m < M)
    tl.store(dest + 6, tl.sum(g, 1), m < M)
    tl.store(dest + 7, tl.sum(h, 1), m < M)


@triton.jit
def _rotate(X, Signs, Out, I: tl.constexpr):
    # One warp per group of 64 octets. Split each butterfly across the
    # block axis, independently for all eight component streams.
    g = tl.program_id(0)
    k = tl.arange(0, 512)
    pos = g * 512 + k
    sign = tl.load(Signs + (g * 64 + k // 8) % I)
    x = tl.load(X + pos).to(tl.float32) * sign.to(tl.float32)
    for h in tl.static_range(6):
        pairs = tl.reshape(x, (32 >> h, 2, 8 << h))
        u, v = tl.split(tl.permute(pairs, (0, 2, 1)))
        x = tl.reshape(tl.permute(tl.join(u + v, u - v), (0, 2, 1)), (512,))
    tl.store(Out + pos, x * 0.125)


def _check(x, *args):
    if x.ndim != 2 or min(x.shape) == 0 or x.shape[1] % 8:
        raise ValueError("expected nonempty X[M,8I]")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("expected FP16, BF16 or FP32")
    interpreter = isinstance(_kernel, InterpretedFunction)
    if x.device.type != ("cpu" if interpreter else "cuda"):
        raise ValueError("use CPU tensors with TRITON_INTERPRET=1 or CUDA with compiled Triton")
    for t in (x, *args):
        if t.device != x.device or not t.is_contiguous() or t.numel() >= 2**31:
            raise ValueError("require contiguous tensors on one device and int32 offsets")
        if t.requires_grad and torch.is_grad_enabled():
            raise ValueError("forward only, detach inputs or use inference_mode")
    return x.shape[0], x.shape[1] // 8


def rotate(x, signs):
    """Apply (H64 / 8) diag(signs) to each group, signs int8 [I] in {±1}."""
    m, i = _check(x, signs)
    if i % 64 or signs.shape != (i,) or signs.dtype != torch.int8:
        raise ValueError("need I divisible by 64 and int8 signs[I]")
    out = torch.empty_like(x)
    _rotate[(m * (i // 64),)](x, signs, out, i, num_warps=1, num_stages=1, enable_fp_fusion=True)
    return out


def _tile(m):
    return (1, 128, 4) if m == 1 else (4, 32, 1)


def _apply(x, w, scales, lut, direct):
    packed = scales is not None
    m, i = _check(x, w, scales, lut) if packed else _check(x, w)
    j = w.shape[0] if w.ndim == 3 else 0
    if j < 1 or m * j * 8 >= 2**31 or w.shape != (j, i, 4 if packed else 8):
        raise ValueError("invalid block geometry")
    if packed:
        if i % 64 or scales.shape != (j, i // 64, 8) or lut.shape != (16,):
            raise ValueError("expected scales[J,I//64,8] and lut[16], 64 divides I")
        if w.dtype != torch.uint8 or x.dtype != scales.dtype or x.dtype != lut.dtype or x.dtype != torch.float16:
            raise TypeError("packed path requires uint8 codes and FP16 x, scales, lut")
    elif w.dtype != x.dtype:
        raise TypeError("match activation and weight dtypes")
    r, b, warps = _tile(m)
    if triton.cdiv(m, r) > 65535:
        raise ValueError("row grid exceeds 65535 programs")
    out = torch.empty((m, j * 8), device=x.device, dtype=x.dtype)
    _kernel[(j, triton.cdiv(m, r))](x, w, scales, lut, out, m, i, j, r, b, packed, direct,
                                   num_warps=warps, num_stages=1, enable_fp_fusion=True)
    return out


def z21(x, w, *, direct=False):
    """X[M,8I], weights[J,I,8] -> Y[M,8J]. direct=True uses Zorn-32."""
    return _apply(x, w, None, None, direct)


def z21_lut4(xr, q, scales, lut, *, direct=False):
    """Rotated X[M,8I], codes[J,I,4] in low-even order. No weight workspace."""
    if scales is None or lut is None:
        raise ValueError("packed path requires scales and LUT")
    return _apply(xr, q, scales, lut, direct)


def check_arithmetic():
    """Check the exact Python expressions fed to Triton on all basis pairs."""
    path = Path(__file__).with_name("schemes_door25.json")
    scheme = json.loads(path.read_text())["schemes"]["Z21"]
    if scheme["d"] != [1] * 21:
        raise ValueError("Z21 needs unit divisors")
    eye = [[int(i == j) for i in range(8)] for j in range(8)]
    for i, a in enumerate(eye):
        for j, b in enumerate(eye):
            terms = [u * v for u, v in zip(scheme["U"][i], scheme["V"][j], strict=True)]
            ref = tuple(sum(x * t for x, t in zip(row, terms, strict=True)) for row in scheme["W"])
            if _z21.fn(a, b) != ref or _zorn.fn(a, b) != ref:
                raise ValueError(f"wrong expression at basis pair ({i}, {j})")
    for fn, muls, adds in ((_z21, 21, 71), (_zorn, 32, 24)):
        tree = ast.parse(inspect.getsource(fn.fn))
        if (sum(isinstance(op, ast.Mult) for op in ast.walk(tree)) != muls or
                sum(isinstance(op, (ast.Add, ast.Sub)) for op in ast.walk(tree)) != adds):
            raise ValueError("operation count changed")
        if fn is _z21:
            assigns = {n.targets[0].id: n.value for n in ast.walk(tree)
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
            for prefix, first, moves in zip("wxp", [8, 8, 21], scheme["signed_pairs"], strict=True):
                for dest, (i, j, s) in enumerate(moves, start=first):
                    expr = f"{prefix}{i} {'+' if s == 1 else '-'} {prefix}{j}"
                    if ast.unparse(assigns[f"{prefix}{dest}"]) != expr:
                        raise ValueError("shared wire changed")
    return {"basis_entries": 512, "Z21_mul_add": [21, 71], "Zorn_mul_add": [32, 24]}


def _sources():
    """Same 16-byte pointer alignments as fresh PyTorch allocations in the suite."""
    from triton.compiler import ASTSource

    def source(fn, sig, cfg):
        sig.update(dict.fromkeys(cfg, "constexpr"))
        attrs = {(i,): [["tt.divisibility", 16]]
                 for i, ty in enumerate(sig.values()) if ty.startswith("*")}
        return ASTSource(fn, sig, cfg, attrs)

    sig = dict(X="*fp16", Signs="*i8", Out="*fp16")
    yield "rotate", 1, source(_rotate, sig, dict(I=512))
    for m in (1, 16, 256, 1024):
        r, b, warps = _tile(m)
        for packed in (False, True):
            for direct in (False, True):
                sig = dict(X="*fp16", W="*u8" if packed else "*fp16", S="*fp16", LUT="*fp16", Y="*fp16")
                cfg = dict(M=m, I=512, J=512, R=r, B=b, PACKED=packed, DIRECT=direct)
                if not packed:
                    cfg.update(S=None, LUT=None)
                name = f"{'lut4' if packed else 'fp16'}_{'direct' if direct else 'z21'}_m{m}"
                yield name, warps, source(_kernel, sig, cfg)


def _cross_compile(src, warps):
    """Collect assembler resource counts only. Exclude paths, binary hashes and time."""
    from contextlib import redirect_stdout
    import io
    import re
    from triton.backends.compiler import GPUTarget

    log = io.StringIO()
    with redirect_stdout(log):
        compiled = triton.compile(src, target=GPUTarget("cuda", 86, 32),
                                  options={"num_warps": warps, "num_stages": 1,
                                           "enable_fp_fusion": True})
    if not compiled.asm["cubin"] or compiled.module is not None:
        raise ValueError("expected an unloaded offline binary")
    stats = {"shared_bytes": compiled.metadata.shared}
    for k, pattern in (("regs", r"Used ([0-9]+) registers"),
                       ("stack_bytes", r"([0-9]+) bytes stack frame"),
                       ("spill_load_bytes", r"([0-9]+) bytes spill loads"),
                       ("spill_store_bytes", r"([0-9]+) bytes spill stores")):
        matches = re.findall(pattern, log.getvalue())
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous ptxas field {k}")
        stats[k] = int(matches[0])
    return stats


def check_ir(offline=False):
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch
    from triton._C.libtriton import ir
    from triton.runtime.driver import driver

    variants = {}
    # Fail closed on runtime driver access. Use an isolated cache to force the
    # optional cross-compiler to produce a fresh verbose assembler report.
    with (patch.object(driver, "_active", object()), TemporaryDirectory() as tmp,
          triton.knobs.cache.scope(), triton.knobs.nvidia.scope()):
        triton.knobs.cache.dir = tmp
        triton.knobs.nvidia.dump_ptxas_log = True
        for name, warps, src in _sources():
            context = ir.context()
            ir.load_dialects(context)
            opts = SimpleNamespace(debug=False, sanitize_overflow=False)
            mod = src.make_ir(None, opts, {}, {}, context)
            if not mod.verify() or "tt.store" not in str(mod):
                raise ValueError(f"invalid TTIR: {name}")
            variants[name] = _cross_compile(src, warps) if offline else "TTIR"
    return variants


def check_interpreter():
    """Exercise masks, multiple groups, nibble order and FP16 dequant rounding."""
    if not isinstance(_kernel, InterpretedFunction):
        raise ValueError("requires TRITON_INTERPRET=1 before importing Triton")
    gen = torch.Generator(device="cpu").manual_seed(2801)
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    for _ in range(6):
        h = torch.kron(h, h.new_tensor([[1., 1.], [1., -1.]]))
    errs = {}

    def compare(name, got, expected):
        torch.testing.assert_close(got, expected, atol=0., rtol=0.)
        errs[name] = (got.float() - expected.float()).abs().max().item()

    def rand(shape, high):
        return torch.randint(high, shape, device="cpu", generator=gen)

    for m, i in ((1, 131), (5, 35), (1, 192), (5, 128)):
        j = 3
        x = ((rand((m, i * 8), 17) - 8) / 16).half()
        if i % 64:
            w = ((rand((j, i, 8), 17) - 8) / 16).half()
            inp = x
        else:
            signs = (2 * rand((i,), 2) - 1).to(torch.int8)
            inp = rotate(x, signs)
            signed = x.view(m, i, 8).float() * signs[None, :, None]
            ref = (h @ signed.reshape(-1, 64, 8) / 8).half().reshape_as(x)
            compare(f"rotate_{m}_{i}", inp, ref)
            q = rand((j, i, 4), 256).to(torch.uint8)
            lut = torch.linspace(-1.7, 2.2, 16, device="cpu").half()
            scales = ((rand((j, i // 64, 8), 51) + 1) / 73.).half()
            codes = torch.stack([q & 15, q >> 4], -1).reshape(j, i, 8).long()
            w = (lut[codes].float() * scales.float().repeat_interleave(64, 1)).half()
        ref = _zorn.fn(w.double().unbind(-1), inp.double().view(m, 1, i, 8).unbind(-1))
        expected = torch.stack(ref, -1).sum(2).reshape(m, j * 8).half()
        for direct in (False, True):
            if i % 64:
                got = z21(inp, w, direct=direct)
            else:
                got = z21_lut4(inp, q, scales, lut, direct=direct)
            compare(f"{'direct' if direct else 'z21'}_{m}_{i}", got, expected)
    return errs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-sm86", action="store_true")
    opts = parser.parse_args()
    receipt = check_arithmetic()
    if isinstance(_kernel, InterpretedFunction):
        if opts.offline_sm86:
            parser.error("unset TRITON_INTERPRET for offline compilation")
        receipt["cpu_interpreter_max_abs"] = check_interpreter()
    else:
        receipt["sm86_offline_K4096_N4096" if opts.offline_sm86 else "ir"] = check_ir(opts.offline_sm86)
    print(json.dumps(receipt, sort_keys=True))
