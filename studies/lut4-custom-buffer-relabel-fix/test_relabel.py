"""Run against patched runtime.py. Add --cuda only inside the guarded GPU wrapper."""
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime as rt


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nearest(x, precision, emin):
    if not x:
        return F(0)
    a = abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    e -= a < F(2) ** e
    unit = F(2) ** (max(emin, e) - precision + 1)
    return unit * round(x / unit)


def basis(level, scale):
    w = nearest(F(level) * F(scale), 11, -14)
    return nearest(8 * w, 8, -126) / 8


def ties():
    layer = rt.Packed(2, 64, 0, "cpu")
    layer.signs.fill_(1)
    weights = torch.ones(2, 64)
    weights[1].neg_()
    layer.quantize(weights)
    legacy = layer.rows(0, 2, torch.float64)
    odd = F((legacy[0] + legacy[1]).abs().max().item())
    first = layer.packed[:, 0].tolist()
    require(first == [127, 112] and odd == F(10647, 2048), "legacy ties")
    # Opt-in experiment. Complement the midpoint choice when the first
    # nonzero normalized coordinate changes sign. Zero blocks have zero scale.
    z = rt.fwht(weights)
    edges = (layer.lut[1:].float() + layer.lut[:-1].float()) / 2
    orientation = z.gather(1, (z != 0).long().argmax(1, keepdim=True)) < 0
    ix = torch.where(orientation, torch.bucketize(z, edges, right=True),
                     torch.bucketize(z, edges))
    require(torch.all(ix[0] + ix[1] == 15), "complement")
    layer.packed.copy_(ix[:, ::2] | (ix[:, 1::2] << 4))
    y = layer.rows(0, 2, torch.float64)
    require(torch.equal(y[0], -y[1]), "symmetric ties")
    return dict(first=first, odd=str(odd), symmetric_odd=0, scale=float(layer.scales[0, 0]))


def fixtures(cuda=False, broken=None):
    rng = random.Random(6017)
    ids = list(range(16))
    flip = ids.copy()
    flip[2], flip[13] = 13, 2
    perms = [ids, flip] + [rng.sample(ids, 16) for _ in range(24)]
    x = torch.zeros(1, 256, dtype=torch.bfloat16)
    x[0, 0] = 1 / 8
    layer = rt.Packed(16, 256, 0, "cpu")
    layer.signs.fill_(1)
    rows = []
    for j, perm in enumerate(perms + [flip]):
        lut = list(rt.GAUSSIAN)
        if j == len(perms):
            lut[2] = -0.75
            lut[8] = 2**-24
        layer.lut[perm] = torch.tensor(lut, dtype=torch.float16)
        for mode in ("all", "basis", "zero", "subnormal"):
            codes = [2] * 16 if mode == "basis" else ids
            scales = [0 if mode == "zero" else (i+1)*2**-24
                      if mode == "subnormal" else 1 for i in ids]
            layer.scales.copy_(torch.tensor(scales)[:, None])
            layer.packed.copy_(torch.tensor([17*perm[i] for i in codes])[:, None])
            oracle = [basis(lut[i], s) for i, s in zip(codes, scales)]
            cpu = layer(x)
            require([F(v) for v in cpu[0].tolist()] == oracle, "rational oracle")
            if cuda:
                device = rt.Packed(16, 256, 0, "cuda")
                for key in ("lut", "signs", "packed", "scales"):
                    getattr(device, key).copy_(getattr(layer, key))
                actual = device(x.cuda()).cpu()
                require(torch.equal(cpu.view(torch.int16), actual.view(torch.int16)),
                        (j, mode, cpu, actual))
            rows.append(dict(permutation=perm, mode=mode, expected=list(map(str, oracle)),
                             bits=cpu.view(torch.int16)[0].tolist(), error=0))
            if j == 1 and mode == "basis" and broken is not None:
                bad = broken.Packed(16, 256, 0, "cuda")
                for key in ("lut", "signs", "packed", "scales"):
                    getattr(bad, key).copy_(getattr(layer, key))
                old = bad(x.cuda()).cpu()
                require(torch.all(old == 207/128) and torch.all(cpu == -207/128), "witness")
    return dict(rows=rows, ties=ties(), gpu=cuda)


if __name__ == "__main__":
    data = fixtures("--cuda" in sys.argv)
    print("PASS", len(data["rows"]), data["ties"])
