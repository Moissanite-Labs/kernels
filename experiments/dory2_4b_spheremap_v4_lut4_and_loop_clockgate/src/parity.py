import ctypes as ct
import subprocess
from pathlib import Path

import torch

import dory_lut4_v4 as runtime
from common import check, load, save, tmp


def verify(lib, n, k, layer):
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda")
    gpu = runtime.fused(x, layer, raw=True)
    cast = runtime.fused(x, layer)
    q, scale = layer.data.cpu(), layer.scales.cpu()
    indices = torch.stack([q & 15, q >> 4], dim=-1).reshape(-1, 64)
    weights = (layer.levels.cpu()[indices.long()] * scale.reshape(-1, 1)).float()
    a, d = x.float().cpu(), layer.signs.cpu()
    cpu = torch.empty(n)
    exact = torch.empty(n, dtype=torch.float64)
    check(
        lib.ordered(
            a.data_ptr(), d.data_ptr(), weights.data_ptr(), n, k, cpu.data_ptr(), exact.data_ptr()
        )
        == 0,
        "reference",
    )
    raw = gpu.cpu()
    diff = (cpu.view(torch.int32) != raw.view(torch.int32)).sum().item()
    bf_diff = (cpu.bfloat16().view(torch.int16) != cast.cpu().view(torch.int16)).sum().item()
    error = float((raw.double() - exact).norm() / exact.norm())
    report = dict(rows=n, cols=k, fp32_bit_diffs=diff, bf16_bit_diffs=bf_diff, fp64_relative_l2=error)
    print(report)
    check(not diff and not bf_diff and error < 1e-5, "numerical gate")
    return report


def run(s, arm):
    dest = tmp / "ordered.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("ordered.cpp")),
            "-o",
            str(dest),
        ],
        check=True,
    )
    lib = ct.CDLL(str(dest))
    lib.ordered.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t] * 2 + [ct.c_void_p] * 2
    model = load("pure_adaptive")
    reports = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, runtime.PackedLinear) or layer.signs is None:
            continue
        n, k = layer.out_features, layer.in_features
        key = f"{n}x{k}"
        if key in reports:
            continue
        reports[key] = dict(path=name, **verify(lib, n, k, layer))
    for n, k in [(256, 3072), (3072, 256), (256, 256)]:
        q = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
        scale = torch.rand((n, k // 64), device="cuda", dtype=torch.float16)
        layer = runtime.PackedLinear(
            q,
            scale,
            runtime.diagonal(k, 8, "cuda"),
            torch.linspace(-2.4, 2.7, 16, device="cuda", dtype=torch.float16),
            torch.bfloat16,
        )
        reports[f"{n}x{k}"] = dict(path="synthetic adapter", **verify(lib, n, k, layer))
    if arm == "extended":
        del model, layer, q, scale
        from launch import release

        release()
        model = load("ranked_multistart")
        lib.ordered_direct.argtypes = [ct.c_void_p] * 2 + [ct.c_size_t] * 2 + [ct.c_void_p] * 2
        for name, layer in model.named_modules():
            if type(layer) is not runtime.PackedLinear or layer.signs is not None:
                continue
            n, k = layer.out_features, layer.in_features
            key = f"w8-{n}x{k}"
            if key not in reports:
                reports[key] = dict(path=name, **direct(lib, n, k, layer))
        save("extended.json", reports)
        del model, layer
        return
    save("parity.json", reports)
    del model, layer, q, scale


def direct(lib, n, k, layer):
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda")
    raw = runtime.fused(x, layer, raw=True).cpu()
    cast = runtime.fused(x, layer).cpu()
    a = x.float().cpu()
    cpu = torch.empty(n)
    exact = torch.empty(n, dtype=torch.float64)
    for j in range(0, n, 1024):
        q = layer.data[j : j + 1024].cpu().reshape(-1, 64)
        scales = layer.scales[j : j + 1024].cpu().reshape(-1, 1)
        weights = (q.float() * scales.float()).half().bfloat16().float()
        count = min(n - j, 1024)
        check(
            lib.ordered_direct(
                a.data_ptr(), weights.data_ptr(), count, k, cpu[j:].data_ptr(), exact[j:].data_ptr()
            )
            == 0,
            "reference",
        )
    diff = (cpu.view(torch.int32) != raw.view(torch.int32)).sum().item()
    bf_diff = (cpu.bfloat16().view(torch.int16) != cast.view(torch.int16)).sum().item()
    error = float((raw.double() - exact).norm() / exact.norm())
    report = dict(rows=n, cols=k, fp32_bit_diffs=diff, bf16_bit_diffs=bf_diff, fp64_relative_l2=error)
    print(report)
    check(not diff and not bf_diff and error < 1e-5, "direct numerical gate")
    return report
