#!/usr/bin/env python3
"""SM_86 INT8 tensor-core benchmark for split algebraic orders.

Times torch._int_mm against FP32, FP64, and the naive real-expanded FP32
GEMM count. Every timing is UNCONTROLLED_LAPTOP_NOT_CLAIMED.

The GPU worker is a child process. After it exits, this process checks that
nvidia-smi memory.used is back to the pre-launch reading and that no compute
app remains. That is the 0 B teardown check.

Run the whole file under the host resource guard with --require-gpu-idle.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path


TIMING_CLASS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
ALGEBRAS = ("hurwitz", "cl30", "cl06", "cl13", "e8_zorn_mod256")
SIZES = (256, 512, 1024)
ENTRY_CAP = 120
E8_CAP = 128
ALG_N = 16
ALG_PRIME = 241
E8_ALG_N = 32
E8_MODULUS = 256
SEEDS = {"hurwitz": 0, "cl30": 17, "cl06": 41, "cl13": 53, "e8_zorn_mod256": 67}


class BenchError(RuntimeError):
    """Fail-closed benchmark or exactness error."""


def require(cond: bool, message: str) -> None:
    if not cond:
        raise BenchError(message)


def load_engine():
    path = Path(__file__).resolve().parent / "algebraic_order_rns_engine.py"
    spec = importlib.util.spec_from_file_location("algebraic_order_rns_engine", path)
    require(spec is not None and spec.loader is not None, "engine module is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nvidia_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    line = out.strip().splitlines()[0].strip()
    require(line.lstrip("-").isdigit(), "unexpected nvidia-smi memory reading")
    return int(line)


def nvidia_compute_apps() -> list[str]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
        text=True,
    )
    rows = []
    for raw in out.splitlines():
        text = raw.strip()
        if not text:
            continue
        if "No running" in text or text.startswith("["):
            continue
        rows.append(text)
    return rows


def clear_empty_cuda_visible() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "unset") == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]


def parent_main() -> int:
    clear_empty_cuda_visible()
    before = nvidia_used_mib()
    apps_before = nvidia_compute_apps()
    require(not apps_before, "GPU already has a compute process")
    script = str(Path(__file__).resolve())
    proc = subprocess.run(
        [sys.executable, "-I", "-B", script, "--worker"],
        check=False,
        text=True,
        capture_output=True,
        env=os.environ.copy(),
    )
    after = nvidia_used_mib()
    apps_after = nvidia_compute_apps()
    # The driver drops the context after the worker exits; poll briefly for that release.
    deadline = time.monotonic() + 3.0
    while (after != before or apps_after) and time.monotonic() < deadline:
        time.sleep(0.2)
        after = nvidia_used_mib()
        apps_after = nvidia_compute_apps()
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.stderr.write(proc.stdout)
        raise BenchError("worker exited %d" % proc.returncode)
    require(not apps_after, "compute process survived teardown")
    require(after == before, "VRAM did not return to the pre-launch reading")
    payload = json.loads(proc.stdout)
    payload["timing_class"] = TIMING_CLASS
    payload["vram_used_before_mib"] = before
    payload["vram_used_after_mib"] = after
    payload["vram_delta_mib"] = after - before
    payload["vram_teardown_bytes"] = (after - before) * 1024 * 1024
    payload["compute_apps_after"] = len(apps_after)
    require(payload["vram_teardown_bytes"] == 0, "teardown was not 0 B")
    require(payload["max_abs_integer_discrepancy"] == 0, "GPU integer discrepancy is not 0")
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    receipt = Path(__file__).resolve().parent / "RECEIPT_GPU.json"
    receipt.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return 0


def worker_main() -> int:
    clear_empty_cuda_visible()
    import gc

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except AttributeError:
        pass
    require(torch.cuda.is_available(), "CUDA is not available")
    cap = torch.cuda.get_device_capability()
    require(cap == (8, 6), "expected compute capability 8.6, got %s" % (cap,))
    device_name = torch.cuda.get_device_name(0)
    probe_int8_shapes(torch)
    engine = load_engine()
    report_cases = []
    algebraic = []
    max_diff = 0
    try:
        for algebra in ALGEBRAS:
            for n in SIZES:
                if algebra == "e8_zorn_mod256":
                    case = bench_e8(torch, engine, n)
                else:
                    case = bench_case(torch, engine, algebra, n)
                report_cases.append(case)
                if case["max_abs_integer_discrepancy"] > max_diff:
                    max_diff = case["max_abs_integer_discrepancy"]
            if algebra == "e8_zorn_mod256":
                algebraic.append(algebraic_e8(torch, engine, E8_ALG_N, E8_MODULUS))
            else:
                algebraic.append(algebraic_case(torch, engine, algebra, ALG_N, ALG_PRIME))
            if algebraic[-1]["max_abs_integer_discrepancy"] > max_diff:
                max_diff = algebraic[-1]["max_abs_integer_discrepancy"]
        payload = {
            "schema": "sm86.rns.int8_tc.receipt.v2",
            "timing_class": TIMING_CLASS,
            "device": device_name,
            "compute_capability": "%d.%d" % cap,
            "entry_cap": ENTRY_CAP,
            "exact_accumulator_proof": "K * cap^2 < 2^31 and < 2^53, so int32 and float64 both hold the integer product",
            "max_abs_integer_discrepancy": max_diff,
            "op_collapse": {name: engine.OP_COLLAPSE[collapse_key(name)] for name in ALGEBRAS},
            "cases": report_cases,
            "algebraic_gpu_checks": algebraic,
        }
    finally:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    sys.stdout.write(json.dumps(payload, sort_keys=True))
    return 0


def probe_int8_shapes(torch) -> None:
    """Fail before the timed suite if a new INT8 shape is rejected."""
    shapes = (
        ((65536, 16), (16, 16)),
        ((32, 32), (32, 32)),
        ((256, 1024), (1024, 256)),
        ((1024, 4096), (4096, 1024)),
    )
    made = []
    try:
        for left_shape, right_shape in shapes:
            left = torch.zeros(left_shape, dtype=torch.int8, device="cuda")
            right = torch.zeros(right_shape, dtype=torch.int8, device="cuda")
            made.append(left)
            made.append(right)
            torch._int_mm(left, right)
    finally:
        for tensor in made:
            del tensor
        torch.cuda.synchronize()


def collapse_key(algebra: str) -> str:
    if algebra == "e8_zorn_mod256":
        return "e8_zorn"
    return algebra


def gemm_shapes(algebra: str, n: int) -> list[int]:
    if algebra == "hurwitz":
        return [2 * n]
    if algebra == "cl30":
        return [2 * n, 2 * n]
    if algebra == "cl06":
        return [8 * n]
    if algebra == "cl13":
        return [4 * n]
    raise BenchError("unexpected algebra " + algebra)


def naive_count(engine, algebra: str) -> int:
    return int(engine.OP_COLLAPSE[collapse_key(algebra)]["naive_cubic"])


def make_int8(torch, rows: int, cols: int, generator) -> "torch.Tensor":
    cpu = torch.randint(-ENTRY_CAP, ENTRY_CAP + 1, (rows, cols), dtype=torch.int8, generator=generator)
    return cpu.cuda()


def exact_int_gemm(torch, a, b, cap: int = ENTRY_CAP) -> tuple[int, int]:
    """Return (max abs discrepancy vs float64 CPU, max abs discrepancy vs pure int spots)."""
    k = a.shape[1]
    cap_sq = cap * cap
    require(k * cap_sq < (1 << 31), "int32 accumulator bound failed")
    require(k * cap_sq < (1 << 53), "float64 exact-integer bound failed")
    gpu = torch._int_mm(a, b)
    ref = a.detach().cpu().to(torch.float64) @ b.detach().cpu().to(torch.float64)
    rounded = ref.round()
    frac = (ref - rounded).abs().max().item()
    require(frac == 0.0, "float64 reference was not an integer")
    gpu_cpu = gpu.detach().cpu().to(torch.int64)
    delta = (gpu_cpu - rounded.to(torch.int64)).abs().max().item()
    g = torch.Generator()
    g.manual_seed(int(a.shape[0]) * 1009 + int(b.shape[1]))
    spot = 0
    ah = a.detach().cpu()
    bh = b.detach().cpu()
    for _ in range(4):
        i = int(torch.randint(0, a.shape[0], (1,), generator=g).item())
        j = int(torch.randint(0, b.shape[1], (1,), generator=g).item())
        acc = 0
        ai = ah[i].to(torch.int64)
        bj = bh[:, j].to(torch.int64)
        acc = int(torch.dot(ai, bj).item())
        got = int(gpu_cpu[i, j].item())
        spot = max(spot, abs(got - acc))
    del gpu
    return int(delta), int(spot)


def time_cuda(torch, fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


def bench_case(torch, engine, algebra: str, n: int) -> dict:
    shapes = gemm_shapes(algebra, n)
    generator = torch.Generator()
    generator.manual_seed(0x5A860000 + n + SEEDS[algebra])
    pairs = []
    max_delta = 0
    max_spot = 0
    for side in shapes:
        a = make_int8(torch, side, side, generator)
        b = make_int8(torch, side, side, generator)
        delta, spot = exact_int_gemm(torch, a, b)
        max_delta = max(max_delta, delta)
        max_spot = max(max_spot, spot)
        pairs.append((a, b))
    require(max_delta == 0 and max_spot == 0, "integer discrepancy on %s N=%d" % (algebra, n))

    def run_int8():
        for a, b in pairs:
            torch._int_mm(a, b)

    def run_fp32():
        for a, b in pairs:
            torch.mm(a.float(), b.float())

    def run_fp64():
        for a, b in pairs:
            torch.mm(a.double(), b.double())

    int8_ms = time_cuda(torch, run_int8, warmup=3, iters=iters_for(shapes[0]))
    fp32_ms = time_cuda(torch, run_fp32, warmup=2, iters=iters_for(shapes[0]))
    fp64_iters = 1 if shapes[0] >= 4096 else 2
    fp64_ms = time_cuda(torch, run_fp64, warmup=1, iters=fp64_iters)

    naive_n = naive_count(engine, algebra)
    na = torch.randn(n, n, device="cuda", dtype=torch.float32)
    nb = torch.randn(n, n, device="cuda", dtype=torch.float32)

    def one_naive():
        torch.mm(na, nb)

    time_cuda(torch, one_naive, warmup=2, iters=1)

    def run_naive():
        for _ in range(naive_n):
            torch.mm(na, nb)

    naive_ms = time_cuda(torch, run_naive, warmup=0, iters=1)
    speedup = naive_ms / int8_ms if int8_ms > 0 else 0.0
    for a, b in pairs:
        del a, b
    del na, nb
    torch.cuda.synchronize()
    report = {
        "algebra": algebra,
        "N": n,
        "timing_class": TIMING_CLASS,
        "gemm_sides": shapes,
        "naive_gemm_count": naive_n,
        "naive_side": n,
        "int8_ms": round(int8_ms, 4),
        "fp32_reduced_ms": round(fp32_ms, 4),
        "fp64_reduced_ms": round(fp64_ms, 4),
        "naive_fp32_ms": round(naive_ms, 4),
        "measured_naive_fp32_over_int8": round(speedup, 4),
        "op_collapse_exact": engine.OP_COLLAPSE[algebra]["speedup"],
        "max_abs_integer_discrepancy": max_delta,
        "pure_int_spot_max_abs_discrepancy": max_spot,
        "K": shapes[0],
        "accumulator_product_bound": shapes[0] * ENTRY_CAP * ENTRY_CAP,
    }
    if algebra in ("cl13", "cl06"):
        encode_ms, decode_ms = time_basis_transform(torch, engine, algebra, n, ALG_PRIME)
        report["basis_encode_ms"] = round(encode_ms, 4)
        report["basis_decode_ms"] = round(decode_ms, 4)
        # One encode plus one decode only; not the transform cost of a product.
        report["basis_transform_ms"] = round(encode_ms + decode_ms, 4)
    return report


def time_basis_transform(torch, engine, algebra: str, n: int, prime: int) -> tuple[float, float]:
    """Time the change-of-basis GEMMs: coefficients to matrix blocks, and the inverse."""
    table = engine.prime_table(algebra, prime)
    rank = table.rank
    width = table.block_sizes[0] * table.block_sizes[0]
    require(width == rank, "basis width does not match the matrix size")
    # basis_mat[c, r] = row-major entry r of basis matrix c.
    # coef @ basis_mat sums coefficient c against that matrix.
    # decode uses inverse.T so the row is dotted with a row of the inverse.
    basis_rows = []
    for col in range(rank):
        flat = []
        for row in table.basis[col]:
            flat.extend(signed_residue(v, prime) for v in row)
        basis_rows.append(flat)
    basis_mat = torch.tensor(basis_rows, dtype=torch.int8, device="cuda")
    inverse_t = torch.tensor(
        [[signed_residue(v, prime) for v in row] for row in table.inverse],
        dtype=torch.int8,
        device="cuda",
    ).t().contiguous()
    generator = torch.Generator()
    generator.manual_seed(0xB4515000 + n + rank)
    coef = torch.randint(-12, 13, (n * n, rank), dtype=torch.int8, generator=generator).cuda()
    blocks = torch.randint(-12, 13, (n * n, rank), dtype=torch.int8, generator=generator).cuda()
    require(coef.shape[0] > 16 and basis_mat.shape[1] % 8 == 0, "basis encode shape is not legal")

    def run_encode():
        torch._int_mm(coef, basis_mat)

    def run_decode():
        torch._int_mm(blocks, inverse_t)

    encode_ms = time_cuda(torch, run_encode, warmup=2, iters=iters_for(min(n, 1024)))
    decode_ms = time_cuda(torch, run_decode, warmup=2, iters=iters_for(min(n, 1024)))
    probe = torch._int_mm(coef[:32], basis_mat)
    ref = coef[:32].detach().cpu().to(torch.float64) @ basis_mat.detach().cpu().to(torch.float64)
    gap = (probe.detach().cpu().to(torch.float64) - ref).abs().max().item()
    require(gap == 0.0, "basis encode GEMM was not the integer matvec")
    del coef, blocks, basis_mat, inverse_t, probe
    return encode_ms, decode_ms


def iters_for(side: int) -> int:
    if side >= 8192:
        return 3
    if side >= 4096:
        return 5
    if side >= 1024:
        return 10
    return 20


def signed_residue(value: int, prime: int) -> int:
    r = value % prime
    if r > prime // 2:
        r -= prime
    return r


def bench_e8(torch, engine, n: int) -> dict:
    """32 real int8 GEMMs, plus the two fused 4-wide scalar GEMMs, modulus 256."""
    generator = torch.Generator()
    generator.manual_seed(0xE8000000 + n)
    left = [torch.randint(-E8_CAP, E8_CAP, (n, n), dtype=torch.int8, generator=generator).cuda() for _ in range(8)]
    right = [torch.randint(-E8_CAP, E8_CAP, (n, n), dtype=torch.int8, generator=generator).cuda() for _ in range(8)]
    max_delta = 0
    max_spot = 0
    for _dest, _sign, i, j in engine.ZORN_TERMS:
        delta, spot = exact_int_gemm(torch, left[i], right[j], cap=E8_CAP)
        max_delta = max(max_delta, delta)
        max_spot = max(max_spot, spot)
    require(max_delta == 0 and max_spot == 0, "Zorn term GEMM discrepancy at N=%d" % n)
    fused_groups = (
        (0, (0, 1, 2, 3), (0, 4, 5, 6)),
        (7, (7, 4, 5, 6), (7, 1, 2, 3)),
    )
    for _dest, left_idx, right_idx in fused_groups:
        wide_l = torch.cat([left[i] for i in left_idx], dim=1)
        wide_r = torch.cat([right[j] for j in right_idx], dim=0)
        delta, spot = exact_int_gemm(torch, wide_l, wide_r, cap=E8_CAP)
        max_delta = max(max_delta, delta)
        max_spot = max(max_spot, spot)
        parts = [torch._int_mm(left[i], right[j]) for i, j in zip(left_idx, right_idx)]
        summed = parts[0] + parts[1] + parts[2] + parts[3]
        fused = torch._int_mm(wide_l, wide_r)
        gap = (fused - summed).abs().max().item()
        require(gap == 0, "fused Zorn GEMM disagreed with the four-term sum")
        del wide_l, wide_r, fused, summed, parts
    require(max_delta == 0 and max_spot == 0, "fused Zorn GEMM discrepancy at N=%d" % n)

    fused_ready = []
    fused_omit = set()
    for _dest, left_idx, right_idx in fused_groups:
        fused_ready.append((
            torch.cat([left[i] for i in left_idx], dim=1),
            torch.cat([right[j] for j in right_idx], dim=0),
        ))
        fused_omit.update(zip(left_idx, right_idx))
    plain_terms = [(i, j) for _dest, _sign, i, j in engine.ZORN_TERMS if (i, j) not in fused_omit]
    require(len(fused_ready) + len(plain_terms) == 26, "fused Zorn schedule is not 26 launches")

    def run_terms():
        for _dest, _sign, i, j in engine.ZORN_TERMS:
            torch._int_mm(left[i], right[j])

    def run_fused():
        for wide_l, wide_r in fused_ready:
            torch._int_mm(wide_l, wide_r)
        for i, j in plain_terms:
            torch._int_mm(left[i], right[j])

    def run_fp32():
        for _dest, _sign, i, j in engine.ZORN_TERMS:
            torch.mm(left[i].float(), right[j].float())

    def run_fp64():
        for _dest, _sign, i, j in engine.ZORN_TERMS:
            torch.mm(left[i].double(), right[j].double())

    int8_ms = time_cuda(torch, run_terms, warmup=2, iters=iters_for(n))
    fused_ms = time_cuda(torch, run_fused, warmup=2, iters=iters_for(n))
    fp32_ms = time_cuda(torch, run_fp32, warmup=1, iters=max(1, iters_for(n) // 2))
    fp64_ms = time_cuda(torch, run_fp64, warmup=1, iters=1)
    naive_n = 64
    na = torch.randn(n, n, device="cuda", dtype=torch.float32)
    nb = torch.randn(n, n, device="cuda", dtype=torch.float32)

    def run_naive():
        for _ in range(naive_n):
            torch.mm(na, nb)

    naive_ms = time_cuda(torch, run_naive, warmup=0, iters=1)
    # CPU-only low-byte spot: compare two CPU computations, not GPU outputs.
    spot_gap = 0
    g = torch.Generator()
    g.manual_seed(n + 17)
    for _ in range(4):
        row = int(torch.randint(0, n, (1,), generator=g).item())
        col = int(torch.randint(0, n, (1,), generator=g).item())
        acc = [0] * 8
        for dest, sign, i, j in engine.ZORN_TERMS:
            ai = left[i][row].detach().cpu().to(torch.int64)
            bj = right[j][:, col].detach().cpu().to(torch.int64)
            acc[dest] += sign * int(torch.dot(ai, bj).item())
        for dest, left_idx, right_idx in fused_groups:
            parts_l = [left[i][row].detach().cpu().to(torch.int64) for i in left_idx]
            parts_r = [right[j][:, col].detach().cpu().to(torch.int64) for j in right_idx]
            fused_dot = int(torch.dot(torch.cat(parts_l), torch.cat(parts_r)).item())
            spot_gap = max(spot_gap, abs((fused_dot & 255) - (acc[dest] & 255)))
    require(spot_gap == 0, "mod-256 Zorn spot disagreed with the fused dot")
    for tensor in left + right:
        del tensor
    del na, nb
    torch.cuda.synchronize()
    return {
        "algebra": "e8_zorn_mod256",
        "N": n,
        "timing_class": TIMING_CLASS,
        "modulus": E8_MODULUS,
        "reduction": "low 8 bits",
        "multiply_count": 32,
        "naive_gemm_count": naive_n,
        "fused_launches": 26,
        "int8_ms": round(int8_ms, 4),
        "fused_int8_ms": round(fused_ms, 4),
        "fp32_reduced_ms": round(fp32_ms, 4),
        "fp64_reduced_ms": round(fp64_ms, 4),
        "naive_fp32_ms": round(naive_ms, 4),
        "measured_naive_fp32_over_int8": round(naive_ms / int8_ms, 4),
        "measured_naive_fp32_over_fused_int8": round(naive_ms / fused_ms, 4),
        "op_collapse_exact": "2/1",
        "max_abs_integer_discrepancy": max_delta,
        "pure_int_spot_max_abs_discrepancy": max_spot,
        "mod256_spot_discrepancy": spot_gap,
        "K": n,
        "accumulator_product_bound": 4 * n * E8_CAP * E8_CAP,
    }


def algebraic_e8(torch, engine, n: int, modulus: int) -> dict:
    rng = engine.LCG(0xE8A10000 + n)
    left = []
    right = []
    for _i in range(n):
        left.append([tuple(rng.randint(0, modulus - 1) for _ in range(8)) for _ in range(n)])
        right.append([tuple(rng.randint(0, modulus - 1) for _ in range(8)) for _ in range(n)])
    ref = engine.reference_matmul("e8_zorn", left, right)
    ref_mod = [[engine.zorn_wrap(elem, modulus) for elem in row] for row in ref]
    slices_l = []
    slices_r = []
    for coord in range(8):
        slices_l.append(torch.tensor([[to_int8_bits(left[i][j][coord]) for j in range(n)] for i in range(n)], dtype=torch.int8, device="cuda"))
        slices_r.append(torch.tensor([[to_int8_bits(right[i][j][coord]) for j in range(n)] for i in range(n)], dtype=torch.int8, device="cuda"))
    acc = [torch.zeros((n, n), dtype=torch.int32, device="cuda") for _ in range(8)]
    max_delta = 0
    for dest, sign, i, j in engine.ZORN_TERMS:
        prod = torch._int_mm(slices_l[i], slices_r[j])
        ref_f = slices_l[i].detach().cpu().to(torch.float64) @ slices_r[j].detach().cpu().to(torch.float64)
        delta = (prod.detach().cpu().to(torch.float64) - ref_f).abs().max().item()
        require(delta == 0.0, "e8 term gemm disagreed with float64")
        max_delta = max(max_delta, int(delta))
        if sign == 1:
            acc[dest] = acc[dest] + prod
        else:
            acc[dest] = acc[dest] - prod
        del prod
    mismatches = 0
    host = [tensor.detach().cpu().tolist() for tensor in acc]
    for i in range(n):
        for j in range(n):
            got = tuple(int(host[c][i][j]) & (modulus - 1) for c in range(8))
            if got != ref_mod[i][j]:
                mismatches += 1
    require(mismatches == 0, "e8 algebraic GPU product mismatch")
    for tensor in slices_l + slices_r + acc:
        del tensor
    return {
        "algebra": "e8_zorn_mod256",
        "N": n,
        "prime": modulus,
        "timing_class": TIMING_CLASS,
        "max_abs_integer_discrepancy": max_delta,
        "mod_p_mismatches": mismatches,
        "entries": n * n,
        "reduction": "low 8 bits",
    }


def to_int8_bits(value: int) -> int:
    reduced = value & 255
    if reduced >= 128:
        reduced -= 256
    return reduced


def algebraic_case(torch, engine, algebra: str, n: int, prime: int) -> dict:
    rng = engine.LCG(0xA100000 + n + prime + engine.OP_COLLAPSE[algebra]["rank"])
    bound = min(12, prime // 2)
    left = []
    right = []
    for _i in range(n):
        left.append([engine.random_element(algebra, rng, bound) for _ in range(n)])
        right.append([engine.random_element(algebra, rng, bound) for _ in range(n)])
    if algebra == "hurwitz":
        for row in left + right:
            for elem in row:
                require(engine.parity_ok(elem), "Hurwitz GPU sample broke parity")
    ref = engine.reference_matmul(algebra, left, right)
    ref_mod = [[tuple(c % prime for c in elem) for elem in row] for row in ref]
    table = engine.prime_table(algebra, prime)
    left_f = engine.encode_matrix(algebra, left, table)
    right_f = engine.encode_matrix(algebra, right, table)
    gpu_factors = []
    max_delta = 0
    for lf, rf in zip(left_f, right_f):
        a = torch.tensor([[signed_residue(v, prime) for v in row] for row in lf], dtype=torch.int8, device="cuda")
        b = torch.tensor([[signed_residue(v, prime) for v in row] for row in rf], dtype=torch.int8, device="cuda")
        require(a.shape[0] % 32 == 0 and a.shape[0] > 16, "INT8 tensor-core shape is not legal")
        gpu = torch._int_mm(a, b)
        ref_f = a.detach().cpu().to(torch.float64) @ b.detach().cpu().to(torch.float64)
        delta = (gpu.detach().cpu().to(torch.float64) - ref_f).abs().max().item()
        require(delta == 0.0, "algebraic tile int8 gemm disagreed with float64")
        max_delta = max(max_delta, int(delta))
        reduced = [[int(v) % prime for v in row] for row in gpu.detach().cpu().tolist()]
        gpu_factors.append(reduced)
        del a, b, gpu
    got = engine.decode_matrix(algebra, gpu_factors, table, hurwitz_product=(algebra == "hurwitz"))
    mismatches = 0
    for i in range(n):
        for j in range(n):
            if got[i][j] != ref_mod[i][j]:
                mismatches += 1
    require(mismatches == 0, "algebraic GPU product mismatch for %s" % algebra)
    return {
        "algebra": algebra,
        "N": n,
        "prime": prime,
        "timing_class": TIMING_CLASS,
        "max_abs_integer_discrepancy": max_delta,
        "mod_p_mismatches": mismatches,
        "entries": n * n,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        if "--worker" in args:
            return worker_main()
        return parent_main()
    except BenchError as exc:
        sys.stderr.write("BENCH_FAILURE: " + str(exc) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
