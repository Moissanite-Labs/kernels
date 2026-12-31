"""CPU layout/rounding oracle for one actual Dory CTA. Does not load CUDA."""

import ctypes as ct
from fractions import Fraction
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workloads import RELEASE


def check(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def tile():
    prefix = "model.layers.0.mixer.k_proj"
    recipe = json.loads((RELEASE / "config.json").read_text())["lut4_config"]
    book = np.array(recipe["books"][prefix], dtype=np.float16)
    with (RELEASE / "model.safetensors").open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offset = f.tell()

        def fetch(name, dtype):
            entry = header[prefix + "." + name]
            f.seek(offset + entry["data_offsets"][0])
            return np.fromfile(f, dtype, count=4 * entry["shape"][1]).reshape(4, -1)

        code = fetch("qindices_u4", "u1")
        scale = fetch("scales_f16", "<f2")
    k = 3072
    dense = book[np.stack((code & 15, code >> 4), axis=-1).reshape(4, k)]
    dense = (dense.reshape(4, -1, 64) * scale[:, :, None]).reshape(4, k)
    packed = code.reshape(4, 3, 4, 128).transpose(1, 3, 2, 0).copy()
    pairs = np.array(
        [(book[i & 15], book[i >> 4]) for i in range(256)], dtype=np.float16
    )
    recovered = np.empty_like(dense)
    seen = set()
    for tile in range(3):
        for tid in range(128):
            for step in range(4):
                g = 16 * tile + 4 * step + tid // 32
                j = g * 64 + 2 * (tid % 32)
                seen.add(j)
                recovered[:, j : j + 2] = (
                    pairs[packed[tile, tid, step]] * scale[:, g, None]
                )
    check(len(seen) == k // 2 and dense.tobytes() == recovered.tobytes(), "packed LUT4")
    # Test inputs after rotation. C fmaf supplies one correctly rounded
    # FP32 multiply-add, with no contraction assumption about NumPy.
    fma = ct.CDLL("libm.so.6").fmaf
    fma.restype = ct.c_float
    fma.argtypes = [ct.c_float] * 3
    x = np.random.default_rng(71).standard_normal((16, k), dtype=np.float32)

    def scalar(row, vec):
        sums = np.zeros(128, dtype="f4")
        for i in range(k):
            idx = i // 2 % 128
            sums[idx] = fma(vec[i], row[i], sums[idx])
        stride = 16
        while stride:
            sums[:stride] += sums[stride : stride * 2]
            sums[32 : 32 + stride] += sums[32 + stride : 32 + 2 * stride]
            sums[64 : 64 + stride] += sums[64 + stride : 64 + 2 * stride]
            sums[96 : 96 + stride] += sums[96 + stride : 96 + 2 * stride]
            stride //= 2
        return (sums[0] + sums[64]) + (sums[32] + sums[96])

    reference = np.array([[scalar(row, v) for row in dense] for v in x])
    acc = np.zeros((16, 4, 4, 32), dtype="f4")
    for base in range(0, k, 256):
        for lane in range(128):
            for i in (base + 2 * lane, base + 2 * lane + 1):
                for r in range(4):
                    w = recovered[r, i]
                    a = acc[:, r, lane // 32, lane % 32]
                    for t in range(16):
                        a[t] = fma(x[t, i], w, a[t])
    for h in (16, 8, 4, 2, 1):
        acc = acc[..., :h] + acc[..., h:]
    a, b, c, d = acc[..., 0].transpose(2, 0, 1)
    actual = (a + c) + (b + d)
    for width in (1, 2, 4, 8, 12, 16):
        check(
            actual[:width].tobytes() == reference[:width].tobytes(), "FP32 projection"
        )
    return dict(
        source=prefix, weights=dense.size, fp32_values=actual.size, mismatches=0
    )


def intensity():
    n = k = 3072
    codes = n * k // 2
    scales = 2 * n * (k // 64)
    w = codes + scales
    check(w == n * k * 17 // 32, "bytes")
    out = []
    for t in [1, 2, 4, 8, 12, 16]:
        ops = 2 * n * k * t
        issued = w + 32 * (n // 4) + 4 * t * k * (n // 4) + 2 * n * t
        ideal = w + 32 + 4 * t * k + 2 * n * t
        check(Fraction(ops, w) == Fraction(64 * t, 17), "weight intensity")
        out.append(
            dict(
                width=t,
                dot_flops=ops,
                scalar_weight_bytes=t * w,
                tile_weight_bytes=w,
                saved=(t - 1) * w,
                weight_flop_byte=str(Fraction(ops, w)),
                unique_total=ideal,
                requested_total=issued,
            )
        )
    return out


if __name__ == "__main__":
    print(json.dumps(dict(oracle=tile(), square3072=intensity()), indent=2))
