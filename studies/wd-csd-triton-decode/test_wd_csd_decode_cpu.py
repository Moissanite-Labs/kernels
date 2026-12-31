#!/usr/bin/env python3
"""Deterministic CPU interpretation, same-storage FP64 oracle, fresh offline assembly."""
import math
import os
from pathlib import Path
import subprocess
import sys

if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("TRITON_INTERPRET") != "1":
    raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1")
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import torch
import triton

triton.runtime.driver.set_active(object())
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fused_wd_csd_decode as wd

F64, BF16 = torch.float64, torch.bfloat16
BUDGET = {15: 1.e-4, 20: 1.e-6}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def expect_reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise RuntimeError("fault accepted")


def strided(x):
    backing = x.new_empty((*x.shape[:-1], x.shape[-1] * 2 + 1))
    view = backing[..., 1::2]
    view.copy_(x)
    return view


def case(i):
    rng = torch.Generator(device="cpu").manual_seed(63100 + i)

    def normal(*shape):
        return torch.randn(*shape, generator=rng)

    d = (64, 128)[i % 2]
    bc = (32, 64)[(i // 2) % 2]
    b = 2 if i % 29 == 0 else 1
    hk = 8 if i in (5, 42, 103, 184) else 1
    group = 4 if hk == 8 else (2 if i % 11 == 0 else 1)
    h = hk * group
    split = (1, 1, 2, 4, 8, 16)[(i // 3) % 6]
    n = 2048 + (i * 113 % 173 if i % 4 else 0)
    special = {11: 8193, 21: 32768, 31: 65536, 41: 131072, 51: 131071}
    n = special.get(i, n)
    c = triton.cdiv(n, bc)
    scale = d ** -0.5
    kind = i % 10
    q = normal(b, h, d)
    k = normal(b, hk, n, d)
    v = normal(b, hk, n, d).tanh()
    lengths = None
    fmt = (i // 10) % 5
    if kind in (1, 2, 3, 4, 5):
        topics = normal(b, hk, c, d)
        topics[..., -1, :] = topics[..., 0, :]
        k.mul_(0.02 + 0.03 * kind).add_(topics.repeat_interleave(bc, 2)[:, :, :n])
        q = 6. * topics[:, :, 0].repeat_interleave(group, 1) + normal(b, h, d)
        if kind == 2:
            lengths = torch.randint(1, n, (b, h), generator=rng, dtype=torch.int32)
            lengths[0, 0] = 0
        if kind == 3:
            k[:, :, n // 2] = topics[:, :, 0] * 1.e6
        if kind == 4:
            # Sharp tie. True dots differ by 1/32 at score 33, lost in BF16.
            k.zero_()
            k[..., :bc, 0] = 1.
            k[..., -bc:, 0] = 1.
            k[..., -bc:, 1] = 1.
            q.zero_()
            q[..., 0], q[..., 1] = 33., 0.03125
            scale = 1.
    elif kind == 6:
        # Force nonzero omitted mass and a margin-dependent list.
        q.zero_()
        q[..., 0] = 1.
        k[..., 0] = -48.
        k[..., :bc, 0] = 0.
        k[..., bc:2*bc, 0] = -15.25
        k[..., 2*bc:3*bc, 0] = -20.25
        v[..., :bc, 0] = 1.
        v[..., bc:, 0] = -1.
        scale = 1.
    elif kind == 7:
        lengths = torch.zeros((b, h), dtype=torch.int32)
    elif kind == 8:
        # Large common terms with opposite signs, cancellation and small residuals.
        k[..., :2] = 2.**17
        q[..., 0], q[..., 1] = 1., -1.
        k[..., 2:] = 0.
        k[..., 2] = torch.randint(-4, 5, (b, hk, n), generator=rng).float()
        q[..., 2] = 0.5
    elif kind == 9:
        q.zero_()
        lengths = torch.randint(1, n + 1, (b, h), generator=rng, dtype=torch.int32)
    dtype = (BF16, torch.float16, BF16, torch.float32, BF16)[fmt]
    if kind in (3, 8) and dtype == torch.float16:
        dtype = BF16
    k, v = k.to(dtype), v.to(dtype)
    q = q.to(BF16 if fmt in (0, 2, 4) else torch.float32)
    ks = vs = None
    if fmt in (2, 4):
        k, v, ks, vs = wd.quantize_kv(k, v, cluster_size=bc, per_token=(fmt == 4))
    if i % 3 == 0:
        k, v, q = map(strided, (k, v, q))
    bias = normal(hk, d) * 100. if i % 7 == 0 else None
    idx = wd.build_index(k, v, cluster_size=bc, use_box=(kind == 6 or i % 3 != 1),
                         k_scale=ks, v_scale=vs, key_bias=bias)
    return q, idx, lengths, scale, split


def audit(i, q, idx, lengths, scale, split, margin):
    b, h, d = q.shape
    _, hk, n, _ = idx.k.shape
    g = h // hk
    bc, c = idx.cluster_size, idx.radius.shape[-1]
    cid = torch.arange(n) // bc
    if lengths is None:
        valid = torch.ones((b, h, n), dtype=torch.bool)
    else:
        valid = torch.arange(n) < lengths[..., None]
    out, sel = wd.decode(q, idx, lengths=lengths, scale=scale, split_k=split,
                         margin=margin, return_selection=True)
    label = f"case {i}, margin {margin}"
    check(out.dtype == torch.float32 and torch.isfinite(out).all(), label + " invalid output")
    check(sel.ub.dtype == sel.lb.dtype == torch.float32, label + " K8")
    check(sel.active_count.dtype == sel.active_ids.dtype == torch.int32, label + " int32")

    def stored(x, s):
        if s is None:
            return x.double()
        multiplier = s[..., cid] if idx.mode == 1 else s
        return (x.float() * multiplier[..., None]).double()

    k = stored(idx.k, idx.k_scale)
    v = stored(idx.v, idx.v_scale)
    grouped = q.double().view(b, hk, g, d)
    score = ((grouped @ k.mT) * scale).view(b, h, n)
    fp32 = ((grouped.float() @ k.float().mT) * scale).view(b, h, n)
    hi, lo = sel.ub[..., cid], sel.lb[..., cid]
    # Masking any subset of the final cluster cannot invalidate its enclosure.
    for x in (score, fp32):
        check(((lo <= x) & (x <= hi) | ~valid).all(), label + " interval violation")

    active = torch.zeros_like(sel.ub, dtype=torch.bool)
    for row in range(b * h):
        a, z = divmod(row, h)
        count = int(sel.active_count[a, z])
        ids = sel.active_ids[a, z, :count].long()
        check(0 <= count <= c and ((0 <= ids) & (ids < c)).all()
              and (ids[1:] > ids[:-1]).all(), label + " invalid compact list")
        active[a, z, ids] = True
    live = valid[..., ::bc]
    anchor = sel.lb.amax(-1, keepdim=True)
    check(torch.equal(torch.isfinite(sel.ub), live) and torch.equal(torch.isfinite(sel.lb), live),
          label + " partial cluster mask")
    check(torch.equal(active, live & (sel.ub >= anchor - margin)), label + " compaction")
    kept = active[..., cid] & valid
    deleted = valid & ~kept
    check(torch.equal(kept.any(-1), valid.any(-1)), label + " empty row")
    check((score[deleted] < (anchor.double() - margin).expand_as(score)[deleted]).all(),
          label + " pruned above threshold")
    if i % 10 == 6:
        check((active.sum(-1) == (1 if margin == 15 else 2)).all(), label + " budget transition")

    def attention(mask):
        # Explicitly define the empty distribution and output to be zero.
        s = score.masked_fill(~mask, -math.inf)
        p = s.masked_fill(~mask.any(-1, keepdim=True), 0.).softmax(-1).masked_fill(~mask, 0.)
        return p, (p.view(b, hk, g, n) @ v).view(b, h, d)

    p, dense = attention(valid)
    ps, sparse = attention(kept)
    mass = (p * deleted).sum(-1)
    check((mass <= deleted.sum(-1).double() * math.exp(-margin)).all(), label + " mass")
    check(((ps - p).abs().sum(-1) <= 2 * mass + 1.e-12).all(), label + " TV")
    diff = (dense - sparse).abs()
    for order in (1, math.inf):
        vmax = v.norm(p=order, dim=-1).amax(-1).repeat_interleave(g, 1)
        check((diff.norm(p=order, dim=-1) <= 2. * mass * vmax + 1.e-11).all(),
              label + " value bound")
    e64 = diff.max().item()
    e32 = (dense - out.double()).abs().max().item()
    ebf = (dense.bfloat16().float() - out.bfloat16().float()).abs().max().item()
    return (mass.max().item(), e64, e32, ebf, int(valid.sum()), int(deleted.sum()))


def bf16_cases():
    """200 independent BF16 queries with unit-L1 values, including partial runs.

    Compare actual BF16 outputs with an unpruned launch at identical precision.
    Also check unrounded Triton and rounded outputs against independent FP64.
    """
    rng = torch.Generator(device="cpu").manual_seed(8600128)
    peaks = {m: [0., 0., 0., 0.] for m in BUDGET}
    for i in range(25):
        b, hk, h = 2, 2, 4
        n, d, bc = 2048 + 3 * i, (64, 128)[i % 2], (32, 64)[i // 2 % 2]
        topics = torch.randn(b, hk, triton.cdiv(n, bc), d, generator=rng)
        k = topics.repeat_interleave(bc, 2)[:, :, :n] + .1 * torch.randn(b, hk, n, d, generator=rng)
        v = torch.nn.functional.normalize(torch.randn(b, hk, n, d, generator=rng), p=1, dim=-1)
        q = (topics[:, :, i:i+2].reshape(b, h, d) * (3. + i % 4)
             + torch.randn(b, h, d, generator=rng)).bfloat16()
        k, v = k.bfloat16(), v.bfloat16()
        idx = wd.build_index(k, v, cluster_size=bc)
        split = (1, 2, 4, 8)[i % 4]
        dense = wd.decode(q, idx, split_k=split, margin=math.inf)
        score = (q.double().view(b, hk, 2, d) @ k.double().mT) / math.sqrt(d)
        ref = (score.softmax(-1) @ v.double()).view_as(q)
        for margin in BUDGET:
            sparse, sel = wd.decode(q, idx, split_k=split, margin=margin, return_selection=True)
            errors = [(sparse - ref).abs().max().item(),
                      (sparse.bfloat16() - dense.bfloat16()).abs().max().item(),
                      (sparse.bfloat16() - ref.bfloat16()).abs().max().item(),
                      (dense.double() - ref).abs().max().item()]
            peaks[margin] = [max(x, y) for x, y in zip(peaks[margin], errors)]
            check((sel.active_count > 0).all(), "missing BF16 cluster")
    return peaks


def invariants():
    rng = torch.Generator(device="cpu").manual_seed(6325)
    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=F64)

    for interleaved in (False, True):
        gq, gk = normal(4, 64), normal(2, 64)
        r = 48
        gain = normal(2, r // 2).exp()
        gain = gain.repeat_interleave(2, -1) if interleaved else gain.repeat(1, 2)
        gain = torch.cat((gain, normal(2, 64 - r).exp()), -1)
        def fold(c):
            return wd.fold_rope_gains(gq, gk, c, interleaved=interleaved, rotary_dim=r)
        a, b = fold(gain)
        x, y = normal(4, 64), normal(2, 64)
        tq, tk = normal(4, r // 2), normal(2, r // 2)

        def rotate(z, angle):
            t = z[:, :r]
            u, v = (t[:, ::2], t[:, 1::2]) if interleaved else t.chunk(2, -1)
            pair = u * angle.cos() - v * angle.sin(), v * angle.cos() + u * angle.sin()
            rot = torch.stack(pair, -1).flatten(1) if interleaved else torch.cat(pair, 1)
            return torch.cat((rot, z[:, r:]), 1)

        def dots(qg, kg):
            return (rotate(x * qg, tq) * rotate(y * kg, tk).repeat_interleave(2, 0)).sum(-1)
        check((dots(gq, gk) - dots(a, b)).abs().max() < 1.e-12, "RoPE fold")
        gain[:, 0] *= 2.
        expect_reject(lambda: fold(gain))

    eye = torch.eye(64, dtype=F64)[None]
    mat = eye + .015 * normal(1, 64, 64)
    left, right = normal(4, 64, 23), normal(1, 64, 23)
    a, b = wd.fold_nope(left, right, mat, torch.linalg.inv(mat))
    check((left.mT @ right - a.mT @ b).abs().max() < 1.e-12, "non-symmetric NoPE fold")
    expect_reject(lambda: wd.fold_nope(left, right, mat, eye))
    k, v = normal(1, 67, 64).bfloat16(), normal(1, 67, 64).bfloat16()
    q = normal(1, 4, 64).float()
    bias = (100. * normal(1, 64)).float()
    idx = wd.build_index(k, v, key_bias=bias)
    out = wd.decode(q, idx, split_k=4)
    ref = ((q.double() @ (k.double() + bias.double()[:, None]).mT) / 8.).softmax(-1) @ v.double()
    check((ref - out).abs().max() < 1.e-6, "constant bias")
    check(torch.equal(out, wd.decode(q, wd.build_index(k, v), split_k=4)), "bias affected output")
    expect_reject(lambda: wd.decode(q.double(), idx))
    expect_reject(lambda: wd.decode(q * math.nan, idx))
    expect_reject(lambda: wd.decode(q, idx, margin=-1.))
    expect_reject(lambda: wd.decode(q, idx, split_k=3))
    expect_reject(lambda: wd.decode(q, idx, lengths=torch.full((1, 4), 68, dtype=torch.int32)))
    expect_reject(lambda: wd.build_index(k.to(torch.int8), v.to(torch.int8)))
    expect_reject(lambda: wd.build_index(k.half(), torch.full_like(v.half(), math.inf)))
    idx.radius.zero_()
    expect_reject(lambda: wd.decode(q, idx))
    peak = torch.full_like(k, 2.**50)
    ki, vi, ks, vs = wd.quantize_kv(peak, v)
    wd.build_index(ki, vi, k_scale=ks, v_scale=vs)
    expect_reject(lambda: wd.build_index(ki, vi, k_scale=-ks, v_scale=vs))
    check(wd.margin_for_mass(100, 0.) == math.inf, "zero mass")
    for m, tol in BUDGET.items():
        # A final singleton makes N exp(-margin) essentially tight. Verify the
        # limitation of fixed margins and recovery with an explicit mass budget.
        n = 2049
        k = torch.zeros((1, n, 64), dtype=BF16)
        k[0, -1, 0] = m + 0.25
        v = torch.full_like(k, -1.)
        v[0, -1] = 1.
        idx = wd.build_index(k, v)
        q = torch.zeros((1, 1, 64))
        q[..., 0] = 1.
        ref = 2. / (1. + (n-1) * math.exp(-m - .25)) - 1.
        fixed = wd.decode(q, idx, scale=1., margin=m)
        check((fixed.double() - ref).abs().max() > tol, "unexpected universal parity")
        gap = wd.margin_for_mass(n, tol / 2)
        check(n * math.exp(-gap) <= tol / 2, "unsafe margin")
        strict = wd.decode(q, idx, scale=1., margin=gap)
        check((strict.double() - ref).abs().max() <= tol, "budgeted singleton")


def trace_loads():
    """Trace actual unmasked interpreter addresses, including a tail and empty tile."""
    from unittest.mock import patch
    from triton.runtime.interpreter import interpreter_builder
    import numpy as np

    k = torch.zeros((1, 1, 65, 64), dtype=BF16)
    k[..., -1, 0] = 40.
    v = torch.ones_like(k)
    q = torch.zeros(1, 1, 64)
    q[..., 0] = 1.
    idx = wd.build_index(k, v)
    addresses = []
    load = interpreter_builder.create_masked_load

    def traced(ptrs, mask, *args, **kw):
        selected = ptrs.data[np.broadcast_to(mask.data, ptrs.data.shape)]
        for t in (k, v):
            start = t.data_ptr()
            inside = (selected >= start) & (selected < start + t.nbytes)
            addresses.extend(selected[inside].tolist())
        return load(ptrs, mask, *args, **kw)

    with patch.object(interpreter_builder, "create_masked_load", traced):
        out, sel = wd.decode(q, idx, scale=1., split_k=4, return_selection=True)
        expected = [t.data_ptr() + 2 * i for t in (k, v) for i in range(64 * 64, 65 * 64)]
        check(sorted(addresses) == sorted(expected) and (out == 1).all(), "pruned KV read")
        # Force a fully masked iteration even though a valid screen would emit no IDs.
        addresses.clear()
        zero = torch.zeros_like(sel.active_count)
        wd._wd_csd_sparse_flash_decode_kernel[(1, 1)](
            q, k, v, idx.radius, idx.radius, zero, sel.active_ids, sel.active_count,
            idx.mu, zero, out, sel.ub, sel.ub, 1., *k.stride(), *v.stride(),
            H=1, G=1, D=64, BC=32, N=65, C=3, MODE=0, MASKED=True, SPLITS=1, **wd._LAUNCH)
        check(not addresses and (out == 0).all(), "all -inf tile poisoned output")


def main():
    from real_dory_cpu import run

    invariants()
    trace_loads()
    print("CPU interpreter | NoPE, RoPE, bias, load trace, faults, fixed-margin counterexamples PASS")
    total = {m: [0, 0] for m in BUDGET}
    peak = {m: [0.] * 4 for m in BUDGET}
    for i in range(200):
        args = case(i)
        for margin, tol in BUDGET.items():
            mass, exact, actual, cast, valid, pruned = audit(i, *args, margin)
            check(max(exact, actual) <= tol, f"case {i} margin {margin} parity {exact} {actual}")
            peak[margin] = [max(x, y) for x, y in zip(peak[margin], (mass, exact, actual, cast))]
            total[margin][0] += valid
            total[margin][1] += pruned
        del args
    for m, (mass, exact, actual, cast) in peak.items():
        valid, pruned = total[m]
        print(f"mixed cases=200 margin={m} tokens={valid} omitted={pruned} violations=0 "
              f"mass_max={mass:.9e} FP64_linf={exact:.9e} Triton_linf={actual:.9e} "
              f"optional_BF16_cast_vs_rounded_FP64={cast:.9e}")
    for m, (actual, rounded, vs64, dense) in bf16_cases().items():
        check(max(actual, rounded, vs64, dense) <= BUDGET[m], f"BF16 parity at margin {m}")
        print(f"BF16 unit-L1 queries=200 margin={m} Triton_linf={actual:.9e} "
              f"rounded_vs_dense_BF16={rounded:.9e} rounded_vs_rounded_FP64={vs64:.9e}")
    print(run(), flush=True)

    # JIT decoration happens at import time. Keep the explicit-target compiler
    # isolated from interpreter decoration and preserve the current R4 flags.
    flags = ["-I", "-B"]
    if sys.flags.optimize:
        flags.append("-" + "O" * sys.flags.optimize)
    for warning in sys.warnoptions:
        flags.extend(["-W", warning])
    subprocess.run([sys.executable, *flags, str(HERE / "offline_sm86.py")], check=True)
    print("PASS CPU interpreter + FP64 reference + offline sm_86")


if __name__ == "__main__":
    main()
