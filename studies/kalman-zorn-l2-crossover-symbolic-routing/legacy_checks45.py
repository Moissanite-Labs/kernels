"""Execute inherited observer and direct lifted Zorn kernels on CPU, or cross-compile.

No CUDA driver is needed. Every binary is built in a fresh cache so ptxas
resource reports are collected even when earlier checks used the same host.
"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import resource
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import triton

from door30_data import require
from projections40 import PackedLinear
import scan40 as scan
import triton_csp1_scan as c
import triton_kalman_csp1_scan as k
import triton_z21_block_gemm as z

# M,K,N. The observer's 24 letters use singleton encoder and transition maps.
# A 16-row batch uses the direct classifier. Also check both eligible graph
# readout batch sizes in case the final partial chunk activates dispatch.
DIRECT = ((1, 64, 678), (1, 339, 64), (1, 4, 64), (16, 64, 24),
          (1, 64, 256), (16, 64, 256))


def _scans():
    # All inherited scan phases, both readouts, and the unused VJPs as regression checks.
    for kind in (2, 4, 8):
        yield f'spine_{kind}', k._spine, dict(K=kind, C=k.TILE), 4
    for fn in (k._variance, k._mean, k._mean_back, k._variance_back):
        for phase in range(3):
            meta = dict(H=16, C=k.TILE, PHASE=phase)
            if not phase:
                meta.update(T=None, S=None)
            if 'V' in fn.arg_names:
                meta.update(EPSILON=k.EPS)
            for signed in ((False, True) if 'V' in fn.arg_names else (False,)):
                for aux in ((False, True) if 'DP' in fn.arg_names or 'DBETA' in fn.arg_names else (False,)):
                    nulls = (('V','DV') if signed else ()) + (() if aux else ('DP','DBETA'))
                    name = f'{fn.__name__}_phase{phase}_signed{int(signed)}_aux{int(aux)}'
                    yield name, fn, {**meta, **{x:None for x in nulls if x in fn.arg_names}}, 4
    for report in (False, True):
        yield f'step_{int(report)}', scan._step, dict(
            H=16, EPSILON=k.EPS, **({} if report else dict(BETA=None, NIS=None))), 1
    for fn in (c._scan, c._diag):
        for back in (False, True):
            yield f'{fn.__name__}_back{int(back)}', fn, dict(
                D=64, C=c.CHUNK, BACK=back, **({} if back else dict(H=None, DA=None))), 4


def offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.driver import driver

    sizes = {}

    def build(name, fn, constants, warps, pointers=None):
        sig = {a: ('constexpr' if a in constants else 'i32' if a == 'L'
                   else pointers[a] if pointers else '*fp32') for a in fn.arg_names}
        # Contiguous allocated arguments and all task lengths are 16-aligned.
        attrs = {(j,): [['tt.divisibility', 16]] for j,t in enumerate(sig.values()) if t != 'constexpr'}
        src = ASTSource(fn, sig, constants, attrs)
        opts = dict(num_warps=warps, enable_fp_fusion=pointers is not None)
        if pointers:
            opts.update(num_stages=1)
        log = io.StringIO()
        with redirect_stdout(log):
            binary = triton.compile(src, target=GPUTarget('cuda', 86, 32), options=opts)
        asm = binary.asm
        require(binary.module is None and asm['cubin'] and 'sm_86' in asm['ptx'] and
                'tt.store' in asm['ttir'] and '_z21__' not in asm['ttir'], f'bad lowering {name}')
        if 'PHASE' in constants:
            require(('tt.scan' in asm['ttir']) == (constants['PHASE'] != 2), 'wrong scan lowering')
        regs = re.search(r'Used (\d+) registers', log.getvalue())
        spill = re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',
                          log.getvalue())
        require(regs and spill, 'missing ptxas resource stats')
        stack, writes, reads = map(int, spill.groups())
        require(max(stack, writes, reads) == 0 and 0 < int(regs[1]) <= 255 and
                binary.metadata.shared <= 48*1024, f'{name} resource issue {log.getvalue()}')
        sizes[name] = dict(registers=int(regs[1]), shared_bytes=binary.metadata.shared,
                           stack_bytes=stack, spill_stores=writes, spill_loads=reads,
                           cubin_bytes=len(asm['cubin']))

    with patch.object(driver, '_active', object()), TemporaryDirectory() as tmp, \
            triton.knobs.cache.scope(), triton.knobs.nvidia.scope():
        triton.knobs.cache.dir = tmp
        triton.knobs.nvidia.dump_ptxas_log = True
        for descriptors in _scans():
            build(*descriptors)
        for i in sorted({64*((k+63)//64) for _, k, _ in DIRECT}):
            build(f'rotate_{i}', z._rotate, dict(I=i), 1, dict(X='*fp16', Signs='*i8', Out='*fp16'))
        for m, width, n in DIRECT:
            r, b, warps = z._tile(m)
            build(f'direct_M{m}_K{width}_N{n}', z._kernel,
                  dict(M=m, I=64*((width+63)//64), J=(n+7)//8, R=r, B=b, PACKED=True, DIRECT=True),
                  warps, dict(X='*fp16', W='*u8', S='*fp16', LUT='*fp16', Y='*fp16'))
    return dict(variants=len(sizes), resources=sizes)


def _scan_errors():
    high = 0.

    def compare(expected, actual):
        nonlocal high
        for a, b in zip(expected, actual, strict=True):
            delta = float((a.detach()-b.detach()).abs().max())
            require(delta <= 1.e-4, f'observer parity {delta}')
            high = max(high, delta)

    for n, probe, aux in ((17, False, False), (65, True, False),
                          (131, False, True), (259, True, True)):
        def draw(*s):
            return torch.randn(1, n, 1, *s)

        xs = [draw().sigmoid()*.8+.1, draw().sigmoid()+.2, draw().sigmoid()+.2,
              F.normalize(draw(4), dim=-1), draw(4)]
        if probe:
            xs.append(draw(4))
        for x in xs:
            x.requires_grad_()
        truth = k.kalman_ref(*xs)
        fused = k._Observer.apply(*xs, *([] if probe else [None]))
        dy = (draw(4)*.1, draw()*.1, draw()*.1)

        def grad(outputs):
            m = 3 if aux else 1
            return torch.autograd.grad(outputs[:m], xs, dy[:m])
        compare((*truth, *grad(truth)), (*fused, *grad(fused)))
        if probe:
            with torch.no_grad():
                compare((*truth, k.kalman_ref(*xs[:-1])[0]), scan._tiled(*xs))
    for report in (False, True):
        x = torch.randn(1, 1, 15*16)
        x[0, 0, :4] = 0.
        m, p = torch.randn(1, 16, 4), torch.rand(1, 16)

        def flatten(data):
            y, state, stats = data
            return (y, *state, *(stats.values() if report else ()))
        compare(flatten(scan._one_ref(x, m, p, report)), flatten(scan._one_fused(x, m, p, report)))
    for diagonal in (False, True):
        shape = (1, 131, 1) if diagonal else (1, 131, 1, 4)
        a, b, dy = torch.rand(shape)*.3, torch.randn(shape), torch.randn(shape)
        truth = (c.diag_scan_ref if diagonal else c.csp1_scan_ref)(a, b)
        _, actual = c._launch(a, b, diagonal)
        compare((truth, *c.adjoint_ref(a, truth, dy, diagonal)),
                (actual, *c._launch(a, dy, diagonal, actual)))
    return high


@torch.no_grad()
def _direct_errors():
    errors = {}
    for m, width, n in DIRECT:
        packed = PackedLinear.from_dense(torch.nn.Linear(width, n, bias=False))
        x = torch.randint(-16, 17, (m, width)).float()/16
        got = packed.fused(x)
        xr = packed.rotated_input(x)
        expected = F.linear(xr.double(), packed.expanded_rotated().double())[:, :n].half().float()
        delta = float((got-expected).abs().max())
        prefill = packed(x)
        rel = float((prefill-got).norm()/prefill.norm())
        require(delta <= .001 and rel <= .003, 'legacy Zorn direct discrepancy')
        errors[f'direct_M{m}_K{width}_N{n}'] = dict(rounded_max_abs=delta, prefill_relative_l2=rel)
    return errors


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(45030)
    if sys.argv[1:] == ['--offline-sm86'] and os.getenv('TRITON_INTERPRET') != '1':
        row = dict(mode='offline-sm86', **offline())
    elif not sys.argv[1:] and os.getenv('TRITON_INTERPRET') == '1':
        row = dict(mode='interpreter', scan_max_abs=_scan_errors(), direct=_direct_errors())
    else:
        raise ValueError('use TRITON_INTERPRET=1 or --offline-sm86 in separate CPU processes')
    require(not torch.cuda.is_initialized() and
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 2**21, 'CPU resource failure')
    print(json.dumps(dict(result='PASS', cuda_initialized=False, **row), indent=2,
                     sort_keys=True, allow_nan=False))
