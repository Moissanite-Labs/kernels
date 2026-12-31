"""Compare the original packer with a vector or tiled implementation on the same exported model."""
import ctypes as ct
import gc
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

import numpy as np
import torch

api = runpy.run_path(str(Path(__file__).with_name("benchmark.py")))
check = api["check"]
save = api["save"]
ptr = ct.c_void_p


def build(source, work, variant):
    src = work / "experiment.cu"
    so = work / "experiment.so"
    kernel = Path(__file__).with_name(variant + "_pack.cu").read_text()
    timer = Path(__file__).with_name("pack_timer.cuh").read_text()
    tiles, pixels = ("49", "uint4") if variant == "vector" else ("25", "uint32_t")
    timer = timer.replace("PACKER", "pack_" + variant).replace("TILES", tiles).replace("PIXELS", pixels)
    src.write_text(source + "\n" + kernel.rstrip() + "\n\n" + timer)
    log = subprocess.run([api["NVCC_BIN"], "-O3", "-arch=sm_86", "-std=c++17", "--shared",
                          "-Xcompiler", "-fPIC", "-Xptxas=-v", str(src), "-o", str(so), "-lcublas"],
                         text=True, capture_output=True, check=True).stderr
    stacks = re.findall(r"(\d+) bytes (?:stack frame|spill loads|spill stores)", log)
    check(len(stacks) == 39 and all(int(x) == 0 for x in stacks), "spills or missing records")
    sass = subprocess.check_output([api["CUOBJDUMP_BIN"], "--dump-sass", str(so)], text=True)
    check(not re.search(r"\b(?:LDL|STL)\b", sass), "local memory")
    regs = dict(zip(re.findall(r"Compiling entry function '([^']+)'", log),
                    map(int, re.findall(r"Used (\d+) registers", log))))
    check(len(regs) == 13, "kernel count")
    lib = ct.CDLL(str(so))
    for f in [lib.bench_pack_ballot_ms, lib.bench_vector_ms, lib.bench_pack_baseline_ms,
              lib.bench_cublas_mlp_ms, lib.bench_lop3_e2e_fused_sequence_ms]:
        f.restype = ct.c_float
    lib.cublas_mlp_create.restype = ptr
    return lib, dict(registers=regs, spill_bytes=0, local_ops=0,
                     cuda_sha256=hashlib.sha256(src.read_bytes()).hexdigest())


def mapping(source):
    # The full and compact first layers visit precisely the same input wires.
    def features(kernel):
        body = source.split("void lop3_infer_" + kernel + "(")[1].split('extern "C"')[0]
        return [int(i)//32 for i in re.findall(r"base\[(\d+)\]", body)]
    full, compact = features("full_u8"), features("compact_u8")
    unique = sorted(set(full))
    check(len(full) == len(compact) == 2880, "wire count")
    lut = np.full(2352, -1, dtype=np.int32)
    lut[unique] = np.arange(len(unique))
    check(np.array_equal(lut[full], compact), "compact mapping")
    return torch.from_numpy(lut).cuda(), len(unique)


def bench(lib, device_map, dim, mlp, images, n, variant):
    img = images.repeat((n+len(images)-1)//len(images), 1)[:n].contiguous()
    swar = torch.zeros(((n+1023)//1024, dim, 32), device="cuda", dtype=torch.int32)
    reference = torch.zeros_like(swar)
    out = torch.full((n,), 255, device="cuda", dtype=torch.uint8)
    expected = torch.full_like(out, 254)
    raw, compact, fmap, pred = [ptr(t.data_ptr()) for t in (img, swar, device_map, out)]
    thresholds = [ct.c_uint8(i) for i in (20, 89, 173)]

    def original(target, result, iters):
        return lib.bench_lop3_e2e_fused_sequence_ms(raw, target, fmap, result, 1, 1, 0,
                                                    n, 784, 3, dim, *thresholds, 5, iters)

    def candidate(mode, iters):
        return lib.bench_vector_ms(raw, compact, fmap, pred, n, dim, mode, iters)

    original(ptr(reference.data_ptr()), ptr(expected.data_ptr()), 1)
    for mode in (1, 2):
        out.fill_(255)
        candidate(mode, 1)
        check(torch.equal(swar, reference) and torch.equal(out, expected), f"{variant}_mismatch_{n}")
    if n < 65536:
        return
    baseline = torch.empty((n//1024, 2352, 32), dtype=torch.int32, device="cuda")
    fp = [img.half()/255, *(torch.empty((n, k), device="cuda", dtype=torch.float16)
                           for k in (64, 32, 10)), torch.empty_like(out)]
    args = [ptr(t.data_ptr()) for t in fp]
    methods = dict(
        baseline=lambda: lib.bench_pack_baseline_ms(raw, ptr(baseline.data_ptr()), n, 784, 3,
                                                   *thresholds, 5, 20),
        ballot=lambda: lib.bench_pack_ballot_ms(raw, compact, fmap, 1, n, 784, 3, dim,
                                               *thresholds, 5, 20),
        ballot_e2e=lambda: original(compact, pred, 20),
        fp16=lambda: lib.bench_cublas_mlp_ms(mlp, *args, n, 5, 20))
    # Preserve the original trial ordering before the per-trial shuffle.
    methods[variant] = lambda: candidate(0, 20)
    methods[variant + "_e2e"] = lambda: candidate(1, 20)
    methods[variant + "_cached_e2e"] = lambda: candidate(2, 20)
    order = ["baseline", "ballot", variant, "ballot_e2e", variant + "_e2e",
             variant + "_cached_e2e", "fp16"]
    trials = {k: [] for k in order}
    rng = np.random.default_rng(42)
    for _ in range(30):
        for key in rng.permutation(order):
            us = methods[key]()*1000
            check(0 < us < float("inf"), "invalid time")
            trials[key].append(us)
    pairs = [("baseline", variant), ("ballot", variant), ("fp16", "ballot_e2e"),
             ("fp16", variant + "_e2e"), ("fp16", variant + "_cached_e2e")]
    return dict(trials_us=trials, median_us={k: float(np.median(v)) for k, v in trials.items()},
                ratios={f"{a}_over_{b}": api["paired_bootstrap_ci"](np.divide(trials[a], trials[b]))
                        for a, b in pairs})


def experiment(root, variant):
    check(torch.cuda.get_device_capability() == (8, 6) and "3080" in torch.cuda.get_device_name(),
          "wrong GPU")
    src = (root / "compiled_sm86/lop3_foundry.cu").read_text()
    with tempfile.TemporaryDirectory() as td:
        lib, result = build(src, Path(td), variant)
    fmap, dim = mapping(src)
    fit, labels, _, _, test, targets = api["load_fashion_mnist"](root/"data/fashion_mnist", 42, False)
    model, stats = api["train_fp16_mlp"](fit.cuda(), labels.cuda(), test.cuda(), targets.cuda(),
                                         (64, 32), 35, 512, 42, torch.device("cuda"))
    result["fp16"] = stats
    params = [ptr(t.data_ptr()) for t in model.parameters()]
    mlp = ptr(lib.cublas_mlp_create(784, 64, 32, *params))
    result["checked_sizes"] = [1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 10000, 65536, 262144]
    try:
        for n in result["checked_sizes"]:
            times = bench(lib, fmap, dim, mlp, test.cuda(), n, variant)
            if times:
                result[str(n)] = times
                print(n, times["median_us"], times["ratios"], flush=True)
    finally:
        lib.cublas_mlp_destroy(mlp)
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    variant = sys.argv[2]
    check(variant in ("tiled", "vector"), "unknown packer")
    with api["NvidiaSmiPowerMonitor"]() as monitor:
        result = experiment(root, variant)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    result["telemetry"] = monitor.summary()
    result["telemetry"].update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               exit_vram_bytes=torch.cuda.memory_allocated())
    save(root / f"{variant}_trace.json", monitor.trace)
    save(root / f"{variant}.json", result)
