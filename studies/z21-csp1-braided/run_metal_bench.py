#!/usr/bin/env python3
"""M1 Max forward projections. No Apple runtime is needed for --smoke."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from z21_octonion_linear import dense_zorn, pack_lut4, rotate_blocks, scheme, unpack_lut4

K = N = 4096
ARMS = ("mlx", "mps", "z21", "zorn", "mlx_q_core", "mps_q_core",
        "z21_q", "zorn_q", "z21_q_core", "rotate")
WARM, TRIALS = 5, 21


def assignments(rank21):
    """Emit scalar register assignments shared by host replay and the Metal source."""
    if not rank21:
        # Zorn product on interleaved coordinates, including -v cross y and +u cross x.
        return list(enumerate_names("y", [
            "w0*x0 + w2*x3 + w4*x5 + w6*x7",
            "w1*x1 + w3*x2 + w5*x4 + w7*x6",
            "w0*x2 + w2*x1 - w5*x7 + w7*x5",
            "w3*x0 + w1*x3 + w4*x6 - w6*x4",
            "w0*x4 + w4*x1 - w7*x3 + w3*x7",
            "w5*x0 + w1*x5 + w6*x2 - w2*x6",
            "w0*x6 + w6*x1 - w3*x5 + w5*x3",
            "w7*x0 + w1*x7 + w2*x4 - w4*x2",
        ]))
    record = scheme("Z21")
    if record["d"] != [1] * 21:
        raise ValueError("Expected unscaled Z21")
    lines = []

    def transform(src, dst, rows, stage):
        forms = [list(row) for row in rows]
        wires = [f"{src}{i}" for i in range(len(forms[0]))]
        moves = record["signed_pairs"][stage]
        for i, j, sign in moves:
            new = f"{src}{len(wires)}"
            lines.append((new, f"{wires[i]} {'+' if sign == 1 else '-'} {wires[j]}"))
            wires.append(new)
            for row in forms:
                if row[i] and row[j] == sign * row[i]:
                    row.append(row[i])
                    row[i] = row[j] = 0
                else:
                    row.append(0)
        cost = len(moves)
        for name, row in enumerate_names(dst, forms):
            terms = [("+" if z == 1 else "-") + wire
                     for wire, z in zip(wires, row, strict=True) if z]
            cost += len(terms) - 1
            lines.append((name, " ".join(terms).lstrip("+")))
        if cost != (20, 19, 32)[stage]:
            raise ValueError("Z21 CSE cost mismatch")

    transform("w", "u", zip(*record["U"]), 0)
    transform("x", "v", zip(*record["V"]), 1)
    lines += [(f"p{i}", f"u{i} * v{i}") for i in range(21)]
    transform("p", "y", record["W"], 2)
    return lines


def enumerate_names(prefix, values):
    return ((f"{prefix}{i}", v) for i, v in enumerate(values))


ROTATE = """
    const uint t = thread_position_in_grid.x;
    const uint lane = t % 32u;
    if (threads_per_simdgroup != 32u) {
        result[2u*t] = half(0);
        result[2u*t+1u] = half(0);
        return;
    }
    const uint task = t / 32u;
    const uint b = (task / 8u) * 64u + lane;
    const uint i = b * 8u + task % 8u;
    float a = float(inp[i]) * float(sgn[b % WIDTH]);
    float c = float(inp[i + 256u]) * float(sgn[(b + 32u) % WIDTH]);
    for (uint h = 1u; h < 32u; h <<= 1) {
        float a1 = metal::simd_shuffle(a, ushort(lane ^ h));
        float c1 = metal::simd_shuffle(c, ushort(lane ^ h));
        a = (lane & h) ? a1 - a : a1 + a;
        c = (lane & h) ? c1 - c : c1 + c;
    }
    result[i] = half((a + c) * 0.125f);
    result[i + 256u] = half((a - c) * 0.125f);
"""


def sources(k, n):
    if k <= 0 or k % 512 or n <= 0 or n % 8:
        raise ValueError("Need full H64 groups of 8-tuples")
    ni, nj = k // 8, n // 8
    shaders = {"rotate": (["inp", "sgn"], ROTATE.replace("WIDTH", f"{ni}u"))}
    for opname in ("z21", "zorn", "z21_q", "zorn_q"):
        quant = opname.endswith("_q")
        args = ["inp", "qbytes", "gains", "lut"] if quant else ["inp", "weights"]
        body = [
            "const uint t = thread_position_in_grid.x;",
            "const uint lane = t % 32u;",
            "const uint task = t / 32u;",
            "if (threads_per_simdgroup != 32u) {",
            "  if (lane < 8u) result[8u * task + lane] = half(0); return;",
            "}",
            f"const uint row = task / {nj}u, j = task % {nj}u;",
        ]
        if quant:
            body.append("const float level = float(lut[lane & 15u]);")
        body += [f"float acc{i} = 0.0f;" for i in range(8)]
        body += [f"for (uint i = lane; i < {ni}u; i += 32u) {{",
                 f"const uint b = j * {ni}u + i;"]
        if quant:
            body += [f"const uint byte{c} = uint(qbytes[4u*b + {c}u]);" for c in range(4)]
        for c in range(8):
            body.append(f"const float x{c} = float(inp[(row*{ni}u+i)*8u + {c}u]);")
            if quant:
                idx = f"ushort((byte{c//2} >> {4*(c%2)}u) & 15u)"
                val = f"metal::simd_shuffle(level, {idx}) * float(gains[(b/64u)*8u + {c}u])"
                body.append(f"const float w{c} = float(half({val}));")
            else:
                body.append(f"const float w{c} = float(weights[8u*b + {c}u]);")
        body += [f"const float {name} = {expr};" for name, expr in assignments(opname.startswith("z21"))]
        body += [f"acc{c} += y{c};" for c in range(8)]
        body += ["}"]
        for c in range(8):
            body += [f"float sum{c} = metal::simd_sum(acc{c});",
                     f"if (lane == 0u) result[8u*task + {c}u] = half(sum{c});"]
        shaders[opname] = (args, "\n".join(body))
    return shaders


def fingerprint():
    return {name: hashlib.sha256(src.encode()).hexdigest()
            for name, (_, src) in sources(K, N).items()}


def fixture(m, k, n, generator, x=None):
    if x is None:
        x = torch.randn(m, k, generator=generator).half()
    w = (torch.randn(n // 8, k // 8, 8, generator=generator) * (2 / k)**0.5).half()
    q, scale, lut, signs = pack_lut4(w)
    wr, xr = unpack_lut4(q, scale, lut).half(), rotate_blocks(x, signs)
    d, dr = dense_zorn(w.float()).half().contiguous(), dense_zorn(wr.float()).half().contiguous()
    return dict(x=x, xr=xr, w=w, q=q, scale=scale, lut=lut, signs=signs, d=d, dr=dr)


def relative(y, ref):
    if y.shape != ref.shape or not torch.isfinite(y).all() or not torch.isfinite(ref).all():
        raise ValueError("Nonfinite results or incorrect shape")
    return ((y.float() - ref).norm() / ref.float().norm().clamp_min(1e-20)).item()


def smoke():
    """Execute emitted scalar expressions, emulate the lane map, check H64 and all LUT nibbles."""
    m, k, n = 3, 1024, 24
    data = fixture(m, k, n, torch.Generator().manual_seed(28))
    signed = data["x"].float().view(m, -1, 8) * data["signs"][:, None]
    x = signed.view(-1, 64, 8)
    for h in (1, 2, 4, 8, 16, 32):
        idx = torch.arange(64)
        other = x[:, idx ^ h]
        x = torch.where((idx & h).bool()[None, :, None], other - x, other + x)
    torch.testing.assert_close((x / 8).half().view(m, k), data["xr"], rtol=0, atol=0)
    b = torch.arange(n*k // 64)
    cols = []
    for c in range(8):
        codes = (data["q"].flatten()[4*b+c//2].int() >> (4*(c%2))) & 15
        value = data["lut"].flatten()[codes].float() * data["scale"].flatten()[8*(b//64)+c].float()
        cols.append(value.half())
    wr = torch.stack(cols, -1).view(n//8, k//8, 8)
    torch.testing.assert_close(wr, unpack_lut4(data["q"], data["scale"], data["lut"]).half(), rtol=0, atol=0)
    for rank21 in (False, True):
        # Only fixed variable names, indices and operators are emitted. JSON text is never interpolated.
        program = compile("\n".join(f"{v} = {rhs}" for v, rhs in assignments(rank21)), "<registers>", "exec")
        for weights, inp, dense in ((data["w"], data["x"], data["d"]), (wr, data["xr"], data["dr"])):
            env = dict(enumerate_names("w", weights.double().unbind(-1)))
            env.update(enumerate_names("x", inp.double().view(m, 1, -1, 8).unbind(-1)))
            exec(program, {"__builtins__": {}}, env)
            y = torch.stack([env[f"y{i}"] for i in range(8)], -1)
            y = y.view(m, n//8, -1, 32, 8).sum((2, 3)).reshape(m, n)
            torch.testing.assert_close(y, inp.double() @ dense.double().T, rtol=0, atol=0)
    return dict(mode="cpu", shader_sha256=fingerprint(), exact_projection_tests=4,
                h64="pass", lut4="pass", metal_run=False)


def build_kernels(mx):
    return {key: mx.fast.metal_kernel(name="z21_" + key, input_names=args,
                                      output_names=["result"], source=source)
            for key, (args, source) in sources(K, N).items()}


def prepare(mx, kernels, m, data):
    arrays = {k: mx.array(t.contiguous().numpy()) for k, t in data.items()}
    mx.eval(*arrays.values())
    mx.synchronize()
    x, xr = arrays["x"], arrays["xr"]
    tx, txr, td, tdr = [data[k].to("mps") for k in ("x", "xr", "d", "dr")]
    torch.mps.synchronize()

    def launch(key, inputs):
        size, threads = (K, m*K//2) if key == "rotate" else (N, m*N*4)
        return kernels[key](inputs=inputs, grid=(threads, 1, 1), threadgroup=(32, 1, 1),
                            output_shapes=[(m, size)], output_dtypes=[mx.float16])[0]

    def rotate():
        return launch("rotate", [x, arrays["signs"]])

    qargs = [arrays[k] for k in ("q", "scale", "lut")]
    calls = {
        "mlx": lambda: x @ arrays["d"].T,
        "mps": lambda: torch.nn.functional.linear(tx, td),
        "z21": lambda: launch("z21", [x, arrays["w"]]),
        "zorn": lambda: launch("zorn", [x, arrays["w"]]),
        "mlx_q_core": lambda: xr @ arrays["dr"].T,
        "mps_q_core": lambda: torch.nn.functional.linear(txr, tdr),
        "z21_q": lambda: launch("z21_q", [rotate(), *qargs]),
        "zorn_q": lambda: launch("zorn_q", [rotate(), *qargs]),
        "z21_q_core": lambda: launch("z21_q", [xr, *qargs]),
        "rotate": rotate,
    }
    ref = data["x"].float() @ data["d"].float().T
    qref = data["xr"].float() @ data["dr"].float().T
    errors = {}
    for name, fn in calls.items():
        y = fn()
        if name.startswith("mps"):
            y = y.cpu()
        else:
            import numpy as np
            mx.eval(y)
            y = torch.from_numpy(np.array(y, copy=True))
        target = data["xr"] if name == "rotate" else (qref if "_q" in name else ref)
        errors[name] = relative(y, target)
        if y.dtype != torch.float16 or errors[name] > 0.003:
            raise ArithmeticError((name, m, y.dtype, errors[name]))
    return calls, errors, relative(qref, ref)


def compare(times, arm, controls):
    ratios = [min(times[name][i] for name in controls) / t for i, t in enumerate(times[arm])]
    wins = sum(r > 1.0 for r in ratios)
    ratio = statistics.median(ratios)
    return dict(controls=controls, wins=wins, median_paired_speedup=ratio,
                candidate=ratio > 1.10 and wins >= 16)


def run_case(mx, kernels, m, depth):
    gen = torch.Generator().manual_seed(28)
    x = torch.randn(m, K, generator=gen).half()
    layers, errors, quant = [], [], []
    for _ in range(depth):
        calls, err, drift = prepare(mx, kernels, m, fixture(m, K, N, gen, x))
        layers.append(calls)
        errors.append(err)
        quant.append(drift)
    samples = {name: [] for name in ARMS}
    for trial in range(-WARM, TRIALS):
        shift = trial % len(ARMS)
        for name in ARMS[shift:] + ARMS[:shift]:
            mps = name.startswith("mps")
            outputs = []
            start = perf_counter_ns()
            for layer in layers:
                y = layer[name]()
                if not mps:
                    mx.async_eval(y)
                outputs.append(y)
            if mps:
                torch.mps.synchronize()
            else:
                mx.synchronize()
            elapsed = perf_counter_ns() - start
            if trial >= 0:
                samples[name].append(elapsed / depth / 1000)
            del outputs, y
    tests = {"z21": ["mlx", "mps", "zorn"], "z21_q": ["mlx_q_core", "mps_q_core", "zorn_q"]}
    return dict(m=m, k=K, n=N, queued_independent_layers=depth, primary=depth > 1,
                max_relative_l2={key: max(row[key] for row in errors) for key in ARMS},
                quantization_relative_l2_vs_raw=quant, wall_us_per_projection=samples,
                timing_only_lut4_vs_raw_dense=statistics.median(
                    min(a, b) / q for a, b, q in zip(samples["mlx"], samples["mps"], samples["z21_q"])),
                median_us={key: statistics.median(ts) for key, ts in samples.items()},
                comparisons={name: compare(samples, name, base) for name, base in tests.items()})


def report(**data):
    print(json.dumps(data, sort_keys=True, allow_nan=False), flush=True)


def metal():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("Only native arm64 macOS on Apple M1 Max is allowed")
    chip = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    memory = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]))
    if chip != "Apple M1 Max" or memory != 64 * 2**30 or not torch.backends.mps.is_available():
        raise SystemExit("Requires Apple M1 Max, 64 GiB, PyTorch MPS")
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    info = mx.device_info()
    if info.get("device_name") != chip:
        raise SystemExit(f"Unexpected Metal device: {info}")
    prereg = Path(__file__).with_name("PREREG_SHA256SUMS")
    report(mode="metal", device=info, memory_bytes=memory, macOS=platform.mac_ver()[0],
           python=sys.version, pytorch=torch.__version__, mlx=version("mlx"), shader_sha256=fingerprint(),
           prereg_sha256=hashlib.sha256(prereg.read_bytes()).hexdigest(), warm=WARM, trials=TRIALS)
    kernels = build_kernels(mx)
    for m, depth in [(1, 1), (1, 64), (16, 1), (256, 1), (1024, 1)]:
        report(**run_case(mx, kernels, m, depth))
        torch.mps.empty_cache()
        mx.clear_cache()
    report(complete=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--smoke", action="store_true", help="CPU only, no MLX import")
    options.add_argument("--device", choices=["metal"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.smoke:
            report(**smoke())
        else:
            metal()
