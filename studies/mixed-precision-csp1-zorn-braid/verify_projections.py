"""CPU-only tests of training, dense lifting, the direct kernel and SM86 lowering."""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from torch import nn

from projections import (PackedLinear, RankLinear, _pad, _round, _scalar_coefficients,
                           _scalar_lift, dense_zorn, kernels, rotate_blocks, zorn)

# All byte, word and RoPE projection shapes before padding.
SHAPES = ((4,64), (64,24), (64,64), (64,112), (64,192), (64,240), (64,256),
          (64,350), (64,384), (64,678), (175,64), (192,64), (339,64))


def _need(ok, what):
    if not ok:
        raise ValueError(what)


def _rel(x, y, limit):
    _need(x.shape == y.shape, "shape mismatch")
    err = float((x.double()-y.double()).norm()/y.double().norm().clamp_min(1.e-20))
    _need(err <= limit, ("relative L2", err, limit))
    return err


def _independent_lut_weight(packed):
    """Decode codes, then apply the inverse rotation via an explicit Sylvester matrix."""
    q = packed.q
    codes = torch.stack((q % 16, q // 16), -1).flatten(-2).long()
    scales = packed.scales.repeat_interleave(64, 1)
    wr = (packed.lut[codes].double()*scales.double()).half().double()
    h = wr.new_ones((1, 1))
    for _ in range(6):
        h = torch.kron(h, h.new_tensor([[1, 1], [1, -1]]))
    w = (h @ wr.reshape(-1, 64, 8) / 8).reshape_as(wr)*packed.signs[:, None]
    if packed.scalar:
        dense = w.transpose(1, 2).flatten(0, 1)
    else:
        dense = dense_zorn(w)
    return dense[:packed.out_features, :packed.in_features]


def check_cpu():
    arithmetic = kernels.check_arithmetic()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4028)
        eye = torch.eye(8, dtype=torch.int64)
        basis = zorn(eye[:, None], eye[None]).flatten(1)
        _need(torch.equal(basis @ basis.T, 4*eye), "wrong left-action Gram")
        _need(torch.equal(zorn(eye, eye[0]+eye[1]), eye), "wrong right unit")
        # Exact integer test of all 8^3 tensor entries, including the training VJPs.
        integer = RankLinear(8, 64, dtype=torch.double)
        with torch.no_grad():
            integer.weight.copy_(eye[:, None])
        x = eye.double().requires_grad_()
        y = integer(x)
        target = F.linear(x, integer.dense_weight())
        _need(torch.equal(y, target), "rank tensor")
        cotangent = torch.randint(-9, 10, y.shape).double()
        def grads(out):
            return torch.autograd.grad(out, (x, integer.weight), cotangent)
        for got, ref in zip(grads(y), grads(target), strict=True):
            _need(torch.equal(got, ref), "rank VJP")
        rows = {}
        inverse_error = normal_error = 0.
        for k, n in SHAPES + ((512,32),):
            linear = nn.Linear(k, n, bias=True, dtype=torch.double)
            rank = RankLinear.from_dense(linear)
            sample = torch.randn(7, k, dtype=torch.double, requires_grad=True)
            expected = F.linear(sample, rank.dense_weight(), rank.bias)
            actual = rank(sample)
            cotangent = torch.randn_like(actual)
            def tupled(out):
                return (out.detach(), *torch.autograd.grad(out, (sample, rank.weight, rank.bias), cotangent))
            grad_rel = max(_rel(a,b,1.e-12) for a,b in zip(tupled(actual), tupled(expected), strict=True))
            with torch.no_grad():
                # Zero gradient of the least-squares residual, even on truncated blocks.
                linear.weight.sub_(rank.dense_weight())
                normal = RankLinear.from_dense(linear).weight.abs().max().item()
                normal_error = max(normal_error, normal)
                _need(normal < 1.e-14, "projected residual not orthogonal")
                linear.weight.add_(rank.dense_weight())
                coeff = _scalar_coefficients(linear.weight)
                test = torch.randint(-4, 5, (7, k)).double()
                lifted = F.linear(_scalar_lift(test), dense_zorn(coeff))[:, :n]
                _rel(lifted, F.linear(test, linear.weight), 1.e-13)
                cell = dict(pre_lut_fwd_vjp_max_rel=grad_rel)
                for name, source, builder in (("rank", rank.float(), PackedLinear.from_rank),
                                               ("scalar", linear.float(), PackedLinear.from_dense)):
                    packed = builder(source)
                    truth = _independent_lut_weight(packed)
                    inverse_error = max(inverse_error, _rel(packed.dense_weight(), truth, 1.e-6))
                    weight = source.weight if packed.scalar else source.dense_weight()
                    cell[name] = dict(wire_B=packed.wire_bytes(), rel_weight_l2=_rel(truth, weight, .16),
                                      rel_output_l2=_rel(packed(test.float()), source(test.float()), .27))
                rows[f"{k}x{n}"] = cell
    return dict(arithmetic=arithmetic, exact_rank_and_vjp=True, gram="4I",
                max_projection_normal_residual=normal_error, max_preload_vs_inverse_rel=inverse_error,
                fixtures=rows)


@torch.no_grad()
def check_interpreter():
    _need(isinstance(kernels._kernel, kernels.InterpretedFunction), "set TRITON_INTERPRET=1")
    errors = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4029)
        for m, k, n, scalar in ((1,4,15,True), (1,64,24,False), (16,175,17,False),
                                (16,129,23,True), (1,1536,9,False), (1,4096,8,False)):
            if scalar:
                packed = PackedLinear.from_dense(nn.Linear(k,n))
            else:
                packed = PackedLinear.from_rank(RankLinear(k,n,True))
            x = torch.randint(-16, 17, (m, k)).float()/16
            flat = _scalar_lift(x) if scalar else x
            xr = rotate_blocks(_pad(flat, packed.signs.numel()*8).half(), packed.signs)
            _need(torch.equal(xr, packed.rotated_input(x)), "signed rotation mismatch")
            ref = F.linear(xr.double(), packed.expanded_rotated().double())[:, :n].half().float()+packed.bias
            got = packed.fused(x)
            name = f"{'scalar' if scalar else 'rank'}_m{m}_k{k}_n{n}"
            errors[name] = dict(fused_vs_rotated_rel=_rel(got, ref, .003),
                                fused_vs_prefill_rel=_rel(got, packed(x), .003))
    return errors


def check_offline(extra=()):
    """Lower every direct packed specialization, including full-size timing cells."""
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.driver import driver

    cases = set(extra)
    for m in (1,16):
        cases.add((m,512,512))
        for k,n in SHAPES:
            for octets in (k, _round(k,8)//8):
                cases.add((m, _round(octets,64), _round(n,8)//8))
    sizes = {}
    def compile_one(name, fn, sig, constants, warps):
        sig.update(dict.fromkeys(constants, "constexpr"))
        attrs = {(idx,): [["tt.divisibility",16]] for idx,t in enumerate(sig.values())
                 if t.startswith("*")}
        src = ASTSource(fn, sig, constants, attrs)
        binary = triton.compile(src, target=GPUTarget("cuda",86,32),
                                options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=True))
        ir = binary.asm["ttir"]
        _need("tt.store" in ir and binary.module is None and binary.asm["cubin"], name)
        _need("_z21__" not in ir, "unexpected rank path in TTIR")
        sizes[name] = len(binary.asm["cubin"])
    with patch.object(driver, "_active", object()), TemporaryDirectory() as tmp, triton.knobs.cache.scope():
        triton.knobs.cache.dir = tmp
        for i in sorted({row[1] for row in cases}):
            compile_one(f"rotate_{i}", kernels._rotate, dict(X="*fp16", Signs="*i8", Out="*fp16"),
                        dict(I=i), 1)
        for m,i,j in sorted(cases):
            r,b,warps = kernels._tile(m)
            compile_one(f"direct_M{m}_I{i}_J{j}", kernels._kernel,
                        dict(X="*fp16", W="*u8", S="*fp16", LUT="*fp16", Y="*fp16"),
                        dict(M=m,I=i,J=j,R=r,B=b,PACKED=True,DIRECT=True), warps)
    return dict(variants=len(sizes), unloaded_cubin_bytes=sizes)


if __name__ == "__main__":
    import json
    torch.set_num_threads(1)
    receipt = (check_interpreter() if os.getenv("TRITON_INTERPRET") == "1" else
               check_offline() if "--offline" in sys.argv else check_cpu())
    _need(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
