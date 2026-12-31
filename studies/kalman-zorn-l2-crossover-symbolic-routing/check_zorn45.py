"""Door 45 packed decoder. Run under TRITON_INTERPRET=1, or use --offline-sm86."""
import io
import json
import os
from pathlib import Path
import re
import resource
import sys
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.driver import driver
import zorn45 as z
from spec45 import WIDTHS, CPU_RSS_KIB, require

GRID = [(kind, k, n) for d in WIDTHS
        for kind, k, n in (('up', d, 6*d), ('down', 3*d, d), ('out', d, d))]
KS = sorted({k for _, k, _ in GRID})


def compile_one(fn, signature, constants, warps):
    signature.update(dict.fromkeys(constants, 'constexpr'))
    attrs = {(i,): [['tt.divisibility', 16]] for i, t in enumerate(signature.values())
             if t.startswith('*')}
    src = ASTSource(fn, signature, constants, attrs)
    log = io.StringIO()
    with redirect_stdout(log):
        binary = triton.compile(src, target=GPUTarget('cuda', 86, 32),
                                options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=True))
    require(binary.module is None and binary.asm['cubin'], 'missing or loaded cubin')
    report = log.getvalue()
    stats = dict(warps=warps, shared_bytes=binary.metadata.shared)
    for field, expr in (('registers', r'Used (\d+) registers'),
                        ('stack_bytes', r'(\d+) bytes stack frame'),
                        ('spill_stores', r'(\d+) bytes spill stores'),
                        ('spill_loads', r'(\d+) bytes spill loads')):
        match = re.findall(expr, report)
        require(len(match) == 1, f'ptxas missing or ambiguous {field}')
        stats[field] = int(match[0])
    require(stats['spill_stores'] == stats['spill_loads'] == stats['stack_bytes'] == 0
            and stats['registers'] <= 64 and stats['shared_bytes'] <= 2048, 'SM86 resource budget')
    if fn is z._gemv:
        ptx = binary.asm['ptx']
        count = ptx.count('shfl.sync.idx.b32')
        require(count >= (16 if constants['KIND'] == 'up' else 8) and
                'ld.global.v4.b32' in ptx and 'ld.global.b32' in ptx,
                'expected warp LUT shuffle, vector FP16 loads and int32 code loads')
        stats.update(lut_shuffles_ptx=count, vector_x_load=True)
    return stats


def offline():
    result = {}
    with (patch.object(driver, '_active', object()), TemporaryDirectory() as tmp,
          triton.knobs.cache.scope(), triton.knobs.nvidia.scope()):
        triton.knobs.cache.dir = tmp
        triton.knobs.nvidia.dump_ptxas_log = True
        for k in KS:
            result[f'expand_{k}'] = compile_one(
                z._expand, dict(Q='*i32', Table='*fp16', Edges='*i8', Dense='*fp16'), dict(K=k), 4)
        for kind, k, n in GRID:
            w = z.tile(k)
            signature = dict(X='*fp16', Q='*i32', Table='*fp16', Residual='*fp16', Y='*fp16')
            constants = dict(I=k//8, J=n//(16 if kind == 'up' else 8), KIND=kind, B=32*w)
            if kind != 'down':
                constants['Residual'] = None
            result[f'{kind}_{k}_{n}'] = compile_one(z._gemv, signature, constants, w)
    return result


def reference(words, lut):
    # Independent nibble unpacking and FP64 application to basis vectors.
    raw = words.view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), -1).reshape(*words.shape, 8)
    return z.dense_zorn(lut[codes.long()].double())


def finish(values, kind, residual):
    y = values.half()
    if kind == 'up':
        a, b = y.chunk(2)
        return torch.nn.functional.silu(a.double()).half() * b
    if kind == 'down':
        return y + residual
    return y


@torch.no_grad()
def interpreter():
    result = {}
    gen = torch.Generator().manual_seed(4511)
    for k in KS:
        packed = z.make(k, 16, 'cpu', 4540+k)
        expected = reference(packed.words, packed.lut).half()
        actual = packed.dense()
        require(torch.equal(expected, actual), 'dense expansion coefficient mismatch')
        result[f'expand_{k}'] = dict(exact_elements=actual.numel())
    for kind, k, n in GRID:
        packed = z.make(k, n, 'cpu', 4517+k+n)
        require(packed.nbytes == 32+n*k//16, 'wire accounting')
        x = torch.randn(k, generator=gen).half()
        residual = torch.randn(8, generator=gen).half() if kind == 'down' else None
        j = n//(16 if kind == 'up' else 8)
        # Check every CPU linear output against a bounded-workspace dense
        # FP64 oracle. Measure FP16 rounding separately from arithmetic.
        exact = torch.cat([reference(w, packed.lut) @ x.double()
                           for w in packed.words.split(32)])
        direct = packed._cpu_linear(x)
        torch.testing.assert_close(direct, exact.half(), atol=2e-6, rtol=.001)
        rel = float((direct - exact).norm() / exact.norm())
        require(rel < .0003, 'full CPU linear relative error')
        errs = []
        # Actual K, J, row stride and gate/value offsets. Only the requested
        # output octet is launched, by advancing the packed-row base pointer.
        for row in (0, j//2, j-1):
            ys = exact.reshape(-1, j, 8)[:, row].flatten()
            expected = finish(ys, kind, residual)
            got = torch.empty(8, dtype=torch.float16)
            w = z.tile(k)
            z._gemv[(1,)](x, packed.words[row:], packed.lut, residual, got,
                          k//8, j, kind, w*32, num_warps=w, num_stages=1, enable_fp_fusion=True)
            errs.append((got.double()-expected.double()).abs().max().item())
            torch.testing.assert_close(got, expected, atol=.001, rtol=.002)
        # A dyadic fixture tests nibble positions, including high-bit signed
        # words, with the public wrapper on two complete output octets.
        tiny = z.make(k, 32 if kind == 'up' else 16, 'cpu', 4522+k)
        tiny.lut.copy_(torch.arange(-8, 8)/16)
        a = torch.randint(-2, 3, (k,), generator=gen).half() / 8
        skip = torch.ones(16, dtype=torch.float16) if kind == 'down' else None
        expected = finish(reference(tiny.words, tiny.lut) @ a.double(), kind, skip)
        actual = tiny.apply(a, kind, skip)
        torch.testing.assert_close(actual, expected, atol=.0002 if kind == 'up' else 0., rtol=0.)
        result[f'{kind}_{k}_{n}'] = dict(
            full_width_probed_outputs=len(errs)*8, max_abs=max(errs),
            full_cpu_outputs=n, cpu_relative_to_fp64=rel,
            dyadic_max_abs=(actual-expected).abs().max().item(), wire_bytes=packed.nbytes)
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    literal = os.environ.get('TRITON_INTERPRET') == '1'
    require(sys.argv[1:] == ([] if literal else ['--offline-sm86']),
            'set TRITON_INTERPRET=1 or specify --offline-sm86 separately')
    variants = interpreter() if literal else offline()
    require(not torch.cuda.is_initialized(), 'unexpected CUDA initialization')
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < CPU_RSS_KIB, 'CPU RSS')
    print(json.dumps(dict(result='PASS', mode='interpreter' if literal else 'offline-sm86',
                          cuda_initialized=False, count=len(variants), variants=variants),
                     indent=2, sort_keys=True, allow_nan=False))
