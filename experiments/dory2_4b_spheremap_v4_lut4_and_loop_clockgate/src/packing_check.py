"""Compare the original packed rows with an explicit, ordered FP32 tree."""

import torch
from safetensors import safe_open

from common import Source, read, save, tmp
from quantize import had, rotate, signvec


def ordered_sum(x):
    a, b, c, d = x.reshape(-1, 16, 4).unbind(2)
    t = (a + b) + (c + d)
    for h in (8, 4, 2, 1):
        t = t[:, :h] + t[:, h:]
    return t


def run(s, mode):
    source = Source()
    h = had()
    checks = {}
    with safe_open(tmp / "pure_adaptive/model.safetensors", framework="pt") as ckpt:
        for path, row in read("fit.json").items():
            levels = torch.tensor(row["levels"], device="cuda").half().float()
            mids = (levels[1:] + levels[:-1]) / 2
            # Retain the full transform shape to preserve the original GEMM order.
            w = source[path + ".weight"].cuda().float()
            z = rotate(w * signvec(w.shape[1], row["seed"]), h)[[0, -1]].reshape(-1, 64)
            del w
            sf = (ordered_sum(z * z) / 64).sqrt().half().float()
            for t in range(4):
                codes = torch.bucketize(z / sf.clamp_min(1e-8), mids)
                if t < 3:
                    v = levels[codes]
                    sf = (ordered_sum(z * v) / ordered_sum(v * v)).half().float()
            b = (codes[:, ::2] | (codes[:, 1::2] << 4)).byte().flatten()
            qs = ckpt.get_tensor(path + ".qindices_u4")[[0, -1]].flatten()
            ss = ckpt.get_tensor(path + ".scales_f16")[[0, -1]].flatten()
            checks[path] = dict(
                bytes_different=(b.cpu() != qs).sum().item(),
                scales_different=(sf.flatten().cpu() != ss).sum().item(),
            )
    save("ordered_pack.json", checks)
    print({k: v for k, v in checks.items() if any(v.values())})
    del h, z, sf, b, codes, v, levels, mids
