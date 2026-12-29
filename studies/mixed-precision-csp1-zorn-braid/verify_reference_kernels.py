"""CPU-only SM86 cross-compilation and interpreter checks. No driver calls."""
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import triton
import triton_kalman_csp1_scan as k


def offline():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    variants = []
    for kind in (2, 4, 8):
        variants.append((k._spine, dict(K=kind, C=k.TILE)))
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
                    variants.append((fn, {**meta, **{x:None for x in nulls if x in fn.arg_names}}))
    scans = 0
    for fn, meta in variants:
        sig = {name:('constexpr' if name in meta else 'i32' if name == 'L' else '*fp32')
               for name in fn.arg_names}
        src = ASTSource(fn, sig, constexprs=meta)
        binary = triton.compile(src, target=GPUTarget('cuda', 86, 32),
                                options=dict(num_warps=4, enable_fp_fusion=False))
        scan = 'tt.scan' in binary.asm['ttir']
        if not binary.asm['cubin'] or scan != (meta.get('PHASE') != 2):
            raise ValueError('bad offline lowering')
        scans += int(scan)
    return dict(sm86_variants=len(variants), with_scan=scans)


def interpret():
    if os.getenv('TRITON_INTERPRET') != '1':
        raise ValueError('interpreter flag missing')
    torch.random.default_generator.manual_seed(30)
    high = 0.
    for n, probe, aux in ((17, False, False), (65, True, False),
                          (131, False, True), (259, True, True)):
        def draw(*s):
            return torch.randn(1, n, 1, *s)
        xs = [draw().sigmoid()*.8+.1, draw().sigmoid()+.2, draw().sigmoid()+.2,
              torch.nn.functional.normalize(draw(4), dim=-1), draw(4)]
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
        for a,b in zip((*truth, *grad(truth)), (*fused, *grad(fused)), strict=True):
            e = (a-b).abs().max().item()
            if not e < 1.e-4:
                raise ValueError((n, probe, e))
            high = max(high, e)
    return dict(interpreter_cases=4, max_abs=high)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(interpret() if os.getenv('TRITON_INTERPRET') == '1' else offline())
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA initialized')
