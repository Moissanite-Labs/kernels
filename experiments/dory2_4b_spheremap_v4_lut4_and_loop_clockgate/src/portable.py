"""A device-independent check of nibble order, group scales and column signs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import torch

import dory_lut4_v4 as rt


def run():
    torch.set_num_threads(2)
    levels = torch.linspace(-2.1, 2.4, 16, dtype=torch.float16)
    q = torch.arange(256, dtype=torch.uint8).reshape(8, 32).repeat(2, 4)
    signs = rt.diagonal(256, 99, "cpu")
    scales = torch.linspace(0.01, 0.2, 64, dtype=torch.float16).reshape(16, 4)
    ix = torch.stack([q % 16, q // 16], -1).reshape(16, 4, 64).long()
    w = (levels[ix] * scales.unsqueeze(-1)).float()
    h = torch.ones(1, 1)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    dense = (w.double() @ h.double() / 8).reshape(16, 256) * signs
    layer = rt.PackedLinear(q, scales, signs, levels, torch.float32, accelerated=False)
    x = torch.randn(3, 256, generator=torch.Generator().manual_seed(77))
    torch.testing.assert_close(layer(x), (x.double() @ dense.T).float(), rtol=1e-5, atol=1e-5)
    signed = q.view(torch.int8).repeat(1, 2)
    weights = (
        (signed.float().view(16, 4, 64) * scales.unsqueeze(-1).float()).half().float().reshape(16, 256)
    )
    embedding = rt.PackedEmbedding(signed, scales, None, levels, torch.float32, accelerated=False)
    ids = torch.tensor([0, 5, 7, 15])
    torch.testing.assert_close(embedding(ids), weights[ids], rtol=0, atol=0)
    print("portable expansion, linear and embedding passed")


if __name__ == "__main__":
    run()
