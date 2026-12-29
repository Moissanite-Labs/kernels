"""Regression cases adapted from the inbound decode-fiber invariance audit."""

import os
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from lut4_decode import gemma4_lut4, runtime  # noqa: E402


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


@pytest.fixture(params=[runtime, gemma4_lut4], ids=["lfm3", "gemma4"])
def decoder(request):
    return request.param


def make_layer(decoder, packed, scales, signs, levels, monkeypatch, m):
    if decoder is runtime:
        layer = decoder.Packed(packed.size(0), packed.size(1) * 2, 17, packed.device)
        layer.packed.copy_(packed)
        layer.scales.copy_(scales)
        layer.signs.copy_(signs)
        layer.lut = levels
        packed_buffer = layer.packed
    else:
        layer = decoder.PackedLinear(
            packed.clone(), scales, signs, levels, torch.bfloat16, accelerated=True
        )
        packed_buffer = layer.data
    if packed.is_cuda and m <= 4:
        # All fixture shapes qualify for the real fused CUDA kernel.
        def unexpected_expand(*args, **kwargs):
            pytest.fail("small-batch CUDA case did not use fused decode")

        monkeypatch.setattr(layer, "rows", unexpected_expand)
    return layer, packed_buffer


def relabel(packed, lut, perm):
    low = perm[(packed & 15).long()]
    high = perm[(packed >> 4).long()]
    return (low | (high << 4)).to(torch.uint8), lut[perm.argsort()]


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16, 64])
@pytest.mark.parametrize("device", DEVICES)
def test_affine_relabel_basis_matches_all_16_centroids(decoder, monkeypatch, m, device):
    # A constant-code row has one nonzero Hadamard coordinate per group, 8 * centroid.
    # The input reads it at 1/8, so the BF16 reference is exactly the original centroid.
    codes = torch.arange(16, device=device)
    packed = (17 * codes[:, None].expand(16, 128)).to(torch.uint8)
    scales = torch.ones((16, 4), device=device, dtype=torch.float16)
    signs = torch.ones(256, device=device, dtype=torch.int8)
    x = torch.zeros((m, 256), device=device, dtype=torch.bfloat16)
    x[:, 0] = 0.125
    lut_buffer = torch.empty(16, device=device, dtype=torch.float16)
    layer, packed_buffer = make_layer(decoder, packed, scales, signs, lut_buffer, monkeypatch, m)
    for values in (decoder.GAUSSIAN, [i / 8 - 0.75 for i in range(16)]):
        lut = torch.tensor(values, device=device, dtype=torch.float16)
        expected = lut.bfloat16().expand(m, -1).contiguous()
        packed_buffer.copy_(packed)
        lut_buffer.copy_(lut)
        torch.testing.assert_close(
            layer(x).view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )
        renamed, new_lut = relabel(packed, lut, (5 * codes + 3) % 16)
        packed_buffer.copy_(renamed)
        lut_buffer.copy_(new_lut)
        torch.testing.assert_close(
            layer(x).view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16, 64])
@pytest.mark.parametrize("device", DEVICES)
def test_random_relabels_with_all_packed_bytes(decoder, monkeypatch, m, device):
    rng = torch.Generator().manual_seed(17)
    packed = torch.arange(256, dtype=torch.uint8).repeat(8).reshape(16, 128).to(device)
    scales = torch.rand((16, 4), generator=rng, dtype=torch.float16).to(device)
    signs = (torch.randint(2, (256,), generator=rng, dtype=torch.int8) * 2 - 1).to(device)
    x = torch.randn((m, 256), generator=rng, dtype=torch.bfloat16).to(device)
    luts = (
        torch.tensor(decoder.GAUSSIAN, dtype=torch.float16),
        torch.randn(16, generator=rng, dtype=torch.float16),
    )
    for lut in luts:
        lut = lut.to(device)
        # Read the logical LUT entries even when its storage has gaps.
        lut_buffer = torch.empty(32, device=device, dtype=torch.float16)[::2]
        lut_buffer.copy_(lut)
        layer, packed_buffer = make_layer(decoder, packed, scales, signs, lut_buffer, monkeypatch, m)
        reference = layer(x).view(torch.int16)
        for _ in range(3):
            perm = torch.randperm(16, generator=rng).to(device)
            renamed, new_lut = relabel(packed, lut, perm)
            packed_buffer.copy_(renamed)
            lut_buffer.copy_(new_lut)
            torch.testing.assert_close(layer(x).view(torch.int16), reference, rtol=0, atol=0)


def test_h64_cancellation_keeps_lower_bin_at_exact_zero():
    w = torch.zeros((1, 64))
    w[0, :2] = 8
    rotated = runtime.fwht(w)
    assert torch.equal(rotated, torch.tensor([[2.0, 0.0] * 32]))

    layer = runtime.Packed(2, 64, 17, "cpu")
    layer.signs.fill_(1)
    assert torch.equal(layer.lut, -layer.lut.flip(0)) and torch.all(layer.lut != 0)
    layer.quantize(torch.cat((w, -w)))
    # For both signs, the high nibble is the exact-zero coordinate in each pair.
    # Zero ties between codes 7 and 8, and the quantizer stores the lower code.
    assert torch.equal(layer.packed >> 4, torch.full_like(layer.packed, 7))
    assert torch.equal(
        (layer.packed[0] & 15) + (layer.packed[1] & 15), torch.full_like(layer.packed[0], 15)
    )
    assert layer.scales[0, 0] == layer.scales[1, 0] > 0


def test_sloane_had16_pair_cancellation_keeps_lower_bin_at_exact_zero(monkeypatch):
    # The verifier sets a CPU-only default at import. Scope its settings to this test.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    from had16_avx512_rht import had16_avx512_verify as sloane

    source = [0] * 16
    source[0] = source[9] = 4
    rotated = torch.tensor(sloane.apply_16_int(sloane.SLOANE_HAD_16_3_INT, source)) / 4
    assert sorted(rotated.tolist()) == [0.0] * 8 + [2.0] * 8

    levels = torch.tensor(runtime.GAUSSIAN)
    edges = (levels[:-1] + levels[1:]) / 2
    zeros = rotated == 0
    for signal in (rotated, -rotated):
        assert torch.equal(torch.bucketize(signal[zeros], edges), torch.full((8,), 7))
