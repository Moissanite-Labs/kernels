#!/usr/bin/env python3
"""Offline exact tensor, independent adjoint, packing and birth checks."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import copy
import hashlib
import itertools
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
from braided_stack import verify_stack
from z21_lm import verify_lm
from z21_octonion_linear import (FanoLinear, O24Linear, PackedZ21Linear,
                                 PIN, SchemeLinear, Z21Linear, pack_lut4,
                                 rotate_blocks, scheme, unpack_lut4)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return [a[j]*b[k]-a[k]*b[j] for j, k in ((1, 2), (2, 0), (0, 1))]


def oracle(name, left, right):
    """No scheme coefficients, multiplication code, or basis file in this oracle."""
    if name == "Z21":
        a, b = left[:2]
        c, d = right[:2]
        u, v, x, y = left[2::2], left[3::2], right[2::2], right[3::2]
        upper = [a*s + d*t - r for s, t, r in zip(x, u, cross(v, y))]
        lower = [b*s + c*t + r for s, t, r in zip(y, v, cross(u, x))]
        return [a*c + dot(u, y), b*d + dot(v, x), *itertools.chain(*zip(upper, lower))]
    # Positive triples in (i,j,k,l,il,jl,-kl), 1-based.
    compact = name.startswith("O")
    a, u = (left[0], left[1:]) if compact else (0, left)
    b, v = (right[0], right[1:]) if compact else (0, right)
    out = [a*t + b*s for s, t in zip(u, v)]
    for line in ("123", "145", "167", "246", "275", "374", "365"):
        p, q, r = (int(i)-1 for i in line)
        for i, j, k in ((p,q,r), (r,p,q), (q,r,p)):
            out[k] += u[i]*v[j] - u[j]*v[i]
    return [a*b-dot(u, v), *out] if compact else out


def evaluate(d, w, x):
    uw = map(lambda u: dot(w, u), zip(*d["U"]))
    vx = map(lambda v: dot(x, v), zip(*d["V"]))
    p = [Q(a*b, div) for a, b, div in zip(uw, vx, d["d"], strict=True)]
    return [dot(row, p) for row in d["W"]]


def cse(rows, moves):
    """Replay common-subexpression substitutions and expand each final wire."""
    rows = [list(row) for row in rows]
    n = len(rows[0])
    values = [list(row) for row in rows]
    wires = [[int(i == j) for j in range(n)] for i in range(n)]
    for i, j, sign in moves:
        need(0 <= i < j < len(wires) and sign in (-1, 1), "wire range")
        wires.append([a + sign*b for a, b in zip(wires[i], wires[j])])
        uses = 0
        for v in values:
            replace = bool(v[i] and v[j] == sign*v[i])
            v.append(v[i] if replace else 0)
            if replace:
                v[i] = v[j] = 0
                uses += 1
        need(uses >= 2, "not shared")
    for v, r in zip(values, rows):
        need([dot(v, col) for col in zip(*wires)] == r, "CSE expansion")
    return len(moves) + sum(sum(x != 0 for x in v)-1 for v in values)


def exact(name, d):
    n = 7 if name.startswith("F") else 8
    rank = int(name[1:3])
    need(d["r"] == rank and len(d["d"]) == rank and min(d["d"]) > 0, "rank/divisor")
    if name in ("Z21", "O28T", "F21T"):
        need(set(d["d"]) == {1} and all(abs(v) <= 1 for k in "UVW" for row in d[k]
                                        for v in row), "not ternary")
    forms = [list(zip(*d["U"])), list(zip(*d["V"])), d["W"]]
    counts = [cse(rows, pairs) for rows, pairs in zip(forms, d["signed_pairs"], strict=True)]
    need(counts == d["additions"]["cse"], "CSE costs")
    basis = [[int(i == j) for i in range(n)] for j in range(n)]
    table = [[oracle(name, u, v) for v in basis] for u in basis]
    residual = max(abs(a-b) for i, j in itertools.product(range(n), repeat=2)
                   for a, b in zip(evaluate(d, basis[i], basis[j]), table[i][j], strict=True))
    need(residual == 0, f"{name} basis mismatch")
    # Rectangular output. Exercise summation, noninteger inputs and both slots.
    def sample(i):
        return [Q((7*i + 3*k) % 23 - 11, 2 + (i + k) % 7) for k in range(n)]
    for j in range(2):
        pairs = [(sample(3*j+i), sample(10+i)) for i in range(3)]
        y = [sum(col) for col in zip(*(evaluate(d, *p) for p in pairs))]
        ref = [sum(col) for col in zip(*(oracle(name, *p) for p in pairs))]
        need(y == ref, "rational matrix mismatch")
    return dict(entries=n**3, residual=f"{residual.numerator}/{residual.denominator}",
                products=rank, cse=counts, direct_nonzeros=sum(abs(x) for a in table
                for b in a for x in b)), torch.tensor(table, dtype=torch.float64)


def adjoints(name, table):
    n = table.size(0)
    k, out = 3*n, 2*n
    factories = {"Z21": Z21Linear, "O24": O24Linear, "F20": FanoLinear}
    layer = (factories[name](k, out, dtype=torch.double) if name in factories else
             SchemeLinear(k, out, name, dtype=torch.double))
    x = torch.randn(2, 5, k, dtype=torch.double, requires_grad=True)
    y = layer(x)
    g = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, layer.weight), g)
    # Adjoint from the independent sparse tensor T[weight,input,output].
    # No use of dense_weight(), a second autograd graph or a normalized scalar loss.
    w = layer.weight.detach()
    xr, gr = x.detach().reshape(-1, 3, n), g.view(-1, 2, n)
    ref = torch.einsum("jia,mib,abc->mjc", w, xr, table).reshape_as(y)
    rx = torch.einsum("jia,mjc,abc->mib", w, gr, table).reshape_as(dx)
    rw = torch.einsum("mib,mjc,abc->jia", xr, gr, table)
    dense = torch.einsum("jia,abc->jcib", w, table).reshape(out, k)
    def err(a, b):
        value = (a.detach()-b).abs().max().item()
        need(value < 1e-12, f"{name} error {value}")
        return value
    params = sum(p.numel() for p in layer.parameters())
    need(params == k*out//n, "parameter count")
    return dict(forward=err(y, ref), dx=err(dx, rx), dw=err(dw, rw),
                expanded=err(layer.dense_weight(), dense), parameters=params,
                dense_parameters=k*out, compression=k*out//params)


@torch.no_grad()
def codec():
    # Verify the geometry independently with an explicit Walsh matrix.
    ix = torch.arange(64)
    h = torch.tensor([[(-1)**((int(i)&j).bit_count()) for j in range(64)]
                      for i in ix], dtype=torch.double)/8
    need(torch.equal(h @ h.T, torch.eye(64)), "H64")
    layer = Z21Linear(1024, 24, dtype=torch.double)
    w, x = layer.weight, torch.randn(17, 1024, dtype=torch.double)
    packed = PackedZ21Linear.from_linear(layer)
    q, s, lut, signs = packed.q, packed.scales, packed.lut, packed.signs
    xr = rotate_blocks(x, signs)
    expected = torch.einsum("ab,mgbc,gb->mgac", h, x.view(-1, 2, 64, 8),
                            signs.double().view(2, 64)).reshape_as(x)
    need((xr-expected).abs().max() < 1e-12, "wrong axis/sign")
    original = layer(x)
    rotated = Z21Linear(1024, 24, dtype=torch.double)
    rotated.weight.copy_(rotate_blocks(w.flatten(1), signs).view_as(w))
    identity = (rotated(xr) - original).abs().max().item()
    need(identity < 1e-12, "joint rotation changed bilinear map")
    decoded = unpack_lut4(q, s, lut)
    ramp = torch.arange(256, dtype=torch.uint8).view(1, 64, 4)
    decoded_ramp = unpack_lut4(ramp, torch.ones(1, 1, 8, dtype=torch.half), lut)
    for byte, pair in enumerate(decoded_ramp.reshape(256, 2)):
        need(pair[0] == lut[byte % 16] and pair[1] == lut[byte//16], "nibble coverage")
    for j, i, c in itertools.product(range(3), range(128), range(8)):
        code = int(q[j,i,c//2]) >> (4*(c%2)) & 15
        need(decoded[j,i,c] == (lut[code].float()*s[j,i//64,c].float()).half(),
             "nibble or scale mismatch")
    rotated.weight.copy_(decoded)
    roundref = rotated(rotate_blocks(x.half(), signs).double())
    before = packed(x)
    rel = float((before-roundref).norm()/roundref.norm())
    need(rel < 0.001, "codec fidelity to rounded weights")
    neg = pack_lut4(torch.zeros(1, 64, 8))
    need(unpack_lut4(*neg[:3]).count_nonzero() == 0, "zero decoding")
    base = [a.clone() for a in (q, s, lut, signs)]
    packed.refit_scales(x, original)
    after = packed(x)
    need(all(torch.equal(t, b) for t,b in zip((q,lut,signs), (base[0],base[2],base[3]))),
         "scale refit changed index payload")
    need(torch.isfinite(after).all() and not torch.equal(s, base[1]), "scale refit")
    size = sum(t.numel()*t.element_size() for t in base)
    need(size == 3*128*4 + 3*2*8*2 + 128 + 32, "metadata")
    return dict(joint_rotation_max=identity, rounded_reference_rel_l2=rel,
                bytes=size, raw_model_rel_l2=float((original-before).norm()/original.norm()),
                refit_training_rel_l2=float((original-after).norm()/original.norm()),
                refit_changed_scales=int((s!=base[1]).sum()), byte_values_checked=256)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(28)
    need(hashlib.sha256((HERE/"schemes.json").read_bytes()).hexdigest() == PIN,
         "portable witness drift")
    result = {}
    for name in ("Z21", "O24", "O28T", "F20", "F21T"):
        proof, tensor = exact(name, scheme(name))
        result[name] = dict(exact=proof, fp64_max_abs=adjoints(name, tensor))
    for kind in ("coefficient", "divisor", "wire"):
        bad = copy.deepcopy(scheme("Z21"))
        if kind == "coefficient":
            bad["U"][0][0] *= -1
        elif kind == "divisor":
            bad["d"][0] = 0
        else:
            bad["signed_pairs"][2][0][0] = 99
        try:
            exact("Z21", bad)
        except ValueError:
            continue
        raise ValueError(f"accepted corrupt {kind}")
    result.update(witness=PIN, corruption_rejections=3, lut4=codec(), stack=verify_stack(), lm=verify_lm())
    need(not torch.cuda.is_initialized(), "unexpected GPU context")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
