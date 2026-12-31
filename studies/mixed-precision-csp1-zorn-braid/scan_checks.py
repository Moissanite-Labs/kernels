"""Rational, numerical, cache, literal kernel and SM86 checks."""
import os
import torch
import triton

from data import require
import models as models
import triton_csp1_scan as c
import triton_kalman_csp1_scan as k
import scan as s
import verify_reference_cpu as old


def _diff(*pairs):
    return max(old.error(x, y) for x, y in pairs)


@torch.no_grad()
def cache_checks(device):
    gen = torch.Generator(device='cpu').manual_seed(4030)
    lengths = (1, 127, 128, 129, 256, 1024, 2048, 4096)
    results = {}
    for arm in (models.ROPE, models.DIAG, models.ADJ):
        model = models.fresh(arm, 2303, device).eval()
        top, stats_max = 0., 0.
        sizes = {}
        for n in lengths:
            b = 2 if n < 256 else 1
            ids = torch.randint(256, (b, n+3), generator=gen).to(device)
            ref = model(ids)[:, n-1:]
            if arm == models.ADJ:
                out, p, beta = s.byte_diagnostics(model, ids)
                top = max(top, old.error(ref, out[:, n-1:]))
            logits, cache, stats = s.prefill(model, ids[:, :n])
            sizes[str(n)] = cache.nbytes()//b
            for j in range(4):
                if j:
                    logits, cache, stats = s.step(model, ids[:, n+j-1:n+j], cache)
                top = max(top, old.error(ref[:, j], logits))
                require(cache.n == n+j, 'incorrect cache length')
                tensors = [t for group in (*cache.layers, cache.angles) for t in group]
                require(all(t.untyped_storage().nbytes() == t.nbytes for t in tensors),
                        'cache retains excess storage')
                if arm == models.ADJ:
                    require(cache.nbytes() == b*640, 'unexpected recurrent state size')
                    state_p = torch.stack([st[1] for st in cache.layers], 1)
                    _, _, repeated = s.prefill(model, ids[:, :n+j])
                    stats_max = max(stats_max, _diff(
                        (state_p, p[:, n+j-1]),
                        (stats['p'], p[:, n+j-1, -1].mean(-1)),
                        (stats['beta'], beta[:, n+j-1, -1].mean(-1)),
                        (stats['nis'], repeated['nis'])))
                else:
                    require(stats is None, 'unexpected observer in a control')
                    if arm == models.DIAG:
                        require(cache.nbytes() == b*512, 'unexpected diagonal state size')
        require(max(top, stats_max) < 2.e-4, f'cache discrepancy {arm} {top} {stats_max}')
        results[arm] = dict(logits_max_abs=top, stats_max_abs=stats_max,
                            batch_one_bytes={str(n): sizes[str(n)] for n in lengths if n >= 256})
    for group, words in [('2T', old.TetraWords()), ('S4', old.S4Words())]:
        x = words.atoms[torch.randint(24, (3, 1024), generator=gen)].to(device)
        model = models.fresh(models.ADJ, 811, device, group).eval()
        y, p, beta = s.word_diagnostics(model, x)
        delta = old.error(y, model(x))
        require(delta == 0. and bool(((p > 0) & (p <= 6) & (beta > 0) & (beta <= 1)).all()),
                'word diagnostics changed model')
        results[group] = dict(logits_max_abs=delta, p_min=float(p.min()), p_max=float(p.max()))
    return dict(cases=results, lengths=lengths, continuation_steps=3)


def cpu_checks():
    # Original rational oracle, independently expanded matrix recurrence,
    # analytic VJP, prefix/gradient leakage checks including a planted peek.
    return dict(inherited=old.verify(), cache=cache_checks('cpu'))


def live_checks():
    if os.getenv('CUDA_VISIBLE_DEVICES') == '' or os.getenv('TRITON_INTERPRET') == '1':
        raise RuntimeError('explicit live run required')
    return dict(parity=old.parity(gpu=True), cache=cache_checks('cuda'),
                sign=old.sign_checks('cuda'))


def _fused_step():
    gen = torch.Generator(device='cpu').manual_seed(4040)
    high = 0.
    for b in (1, 16):
        x = torch.randn(b, 1, 15*s.HEADS, generator=gen)
        x[0, 0, :4] = 0.  # zero-norm identity fallback
        m = torch.randn(b, s.HEADS, 4, generator=gen)
        p = torch.rand(b, s.HEADS, generator=gen)
        for report in (False, True):
            expected = s._one_ref(x, m, p, report)
            actual = s._one_fused(x, m, p, report)

            def flat(data):
                y, state, stats = data
                return (y, *state, *(stats.values() if report else ()))

            high = max(high, _diff(*zip(flat(expected), flat(actual), strict=True)))
    require(high < 1.e-4, f'fused step failure {high}')
    return high


def interpreter_checks():
    import verify_reference_kernels as kernels
    require(os.getenv('TRITON_INTERPRET') == '1', 'interpreter required')
    base = kernels.interpret()
    # Compare retained m in the actual prefill adapter, including tile carry.
    xs, _ = old.draw_inputs(131, 1, True)
    y, p, beta, m = s._tiled(*xs)
    ref = k.kalman_ref(*xs)
    high = _diff((y, ref[0]), (p, ref[1]), (beta, ref[2]), (m, k.kalman_ref(*xs[:-1])[0]))
    require(high < 1.e-4, f'prefill failure {high}')
    # Literal diagonal baseline, including the backward scan.
    g = torch.Generator(device='cpu').manual_seed(4060)
    a = torch.rand(1, 131, 1, generator=g)
    b = torch.randn(1, 131, 1, generator=g)
    dy = torch.randn(1, 131, 1, generator=g)
    y = c.diag_scan_ref(a, b)
    da, db = c.adjoint_ref(a, y, dy, diagonal=True)
    _, out = c._launch(a, b, True)
    ga, gb = c._launch(a, dy, True, out)
    diag = _diff((y, out), (da, ga), (db, gb))
    require(diag < 1.e-4, f'diag failure {diag}')
    return dict(inherited=base, prefill_max_abs=high, step_max_abs=_fused_step(),
                diag_max_abs=diag)


def offline_checks():
    import verify_reference_kernels as kernels
    from unittest.mock import patch
    from triton.runtime.driver import driver
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    require(os.getenv('TRITON_INTERPRET') != '1', 'cannot compile under interpreter')
    # Length L is a dynamic i32 in the inherited kernels. PHASE selects single tile,
    # tile summary, or carry application. Exercise every signed/adjoint and VJP mode.
    added = {}
    with patch.object(driver, '_active', object()):
        base = kernels.offline()
        for name, fn, meta, warps in [
            ('step_report', s._step, dict(H=s.HEADS, EPSILON=k.EPS), 1),
            ('step_hidden', s._step, dict(H=s.HEADS, EPSILON=k.EPS, BETA=None, NIS=None), 1),
            ('diag_forward', c._diag, dict(D=s.D, C=c.CHUNK, BACK=False, H=None, DA=None), 4),
            ('diag_backward', c._diag, dict(D=s.D, C=c.CHUNK, BACK=True), 4),
            ('open_forward', c._scan, dict(D=s.D, C=c.CHUNK, BACK=False, H=None, DA=None), 4),
            ('open_backward', c._scan, dict(D=s.D, C=c.CHUNK, BACK=True), 4)]:
            sig = {arg: 'constexpr' if arg in meta else 'i32' if arg == 'L' else '*fp32'
                   for arg in fn.arg_names}
            src = ASTSource(fn, sig, constexprs=meta)
            compiled = triton.compile(src, target=GPUTarget('cuda', 86, 32),
                                      options=dict(num_warps=warps, enable_fp_fusion=False))
            require(compiled.module is None and bool(compiled.asm['cubin'])
                    and 'tt.store' in compiled.asm['ttir'] and 'sm_86' in compiled.asm['ptx'],
                    f'invalid offline SM86 binary {name}')
            added[name] = dict(shared_bytes=compiled.metadata.shared,
                               with_scan='tt.scan' in compiled.asm['ttir'])
    return dict(inherited=base, more=added, total=base['sm86_variants']+len(added))
