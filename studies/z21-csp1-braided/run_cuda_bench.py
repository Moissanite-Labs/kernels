#!/usr/bin/env python3
"""Preregistered projection, training, scan and integrated block probes."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if __name__ == "__main__" and "--smoke" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
import triton
from z21_lm import Z21LM
from z21_octonion_linear import PackedZ21Linear
from braided_stack import BraidedBlock, SCAN_FILE, _scan
from triton_z21_block_gemm import z21, z21_lut4, rotate
from z21_octonion_linear import (dense_zorn, pack_lut4, rotate_blocks,
                                 scheme, unpack_lut4, zorn)

ALLOWED = {"NVIDIA GeForce RTX 3080 Laptop GPU"}
WARM, REPS = 5, 21
GIB = 2**30
now = time.perf_counter


def need(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def seal():
    manifest = (HERE / "PREREG_SHA256SUMS").read_bytes()
    checked = set()
    for line in manifest.decode().splitlines():
        digest, path = line.split("  ", 1)
        need(hashlib.sha256((HERE / path).read_bytes()).hexdigest() == digest, path)
        checked.add(path)
    need({Path(__file__).name, "PREREGISTRATION.md", "csp1_scan.py",
          "braided_stack.py", "triton_z21_block_gemm.py", "schemes.json",
          "z21_octonion_linear.py"} <= checked, "incomplete preregistration")
    need(SCAN_FILE.read_bytes() == (HERE / "csp1_scan.py").read_bytes(),
         "scan drift")
    return hashlib.sha256(manifest).hexdigest()


def error(y, ref, tol):
    need(y.shape == ref.shape and torch.isfinite(y).all(), "shape or nonfinite output")
    rel = float((y.detach().float()-ref.detach().float()).norm()/ref.detach().float().norm().clamp_min(1e-20))
    need(math.isfinite(rel) and rel <= tol, f"relative L2 {rel} exceeds {tol}")
    return rel


def comparison(times, arm, controls):
    need(all(len(times[key]) == REPS and all(math.isfinite(t) and t > 0 for t in times[key])
             for key in [arm, *controls]), "missing or invalid trials")
    ratios = [min(times[name][i] for name in controls)/t for i, t in enumerate(times[arm])]
    median = statistics.median(ratios)
    wins = sum(r > 1 for r in ratios)
    return dict(controls=controls, median_paired_speedup=median, wins=wins,
                candidate=median > 1.10 and wins >= 16)


def timing(calls, cuda, depth=1):
    """One sync per trial. Retain all paired data. Wall time includes Python dispatch."""
    if not cuda:
        return None
    names = list(calls)
    wall, events = ({k: [] for k in names} for _ in range(2))
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for trial in range(-WARM, REPS):
        offset = trial % len(names)
        for name in names[offset:] + names[:offset]:
            fns = calls[name] if isinstance(calls[name], list) else [calls[name]]
            need(len(fns) == depth, "unequal depth")
            torch.cuda.synchronize()
            t0 = now()
            start.record()
            outputs = [fn() for fn in fns]
            stop.record()
            torch.cuda.synchronize()
            dt = now() - t0
            if trial >= 0:
                wall[name].append(1e6*dt/depth)
                events[name].append(1e3*start.elapsed_time(stop)/depth)
            del outputs
    return dict(wall_us=wall, cuda_us=events,
                median_wall_us={k: statistics.median(v) for k, v in wall.items()})


def projection_arms(x, w, device):
    """Inputs are half on CPU. Pre-expand on host, exclude setup from every timing."""
    q, scales, lut, signs = pack_lut4(w)
    wr = unpack_lut4(q, scales, lut)
    xr = rotate_blocks(x, signs)
    d = dense_zorn(w.float()).half()
    dr = dense_zorn(wr.float()).half()
    ref = x.float() @ d.float().T
    qref = xr.float() @ dr.float().T
    bfref = x.bfloat16().float() @ d.bfloat16().float().T
    x, w, q, scales, lut, signs, xr, d, dr = [
        t.contiguous().to(device) for t in (x,w,q,scales,lut,signs,xr,d,dr)]
    xb, db = x.bfloat16(), d.bfloat16()
    arms = {
        "fp16": lambda: F.linear(x, d),
        "bf16": lambda: F.linear(xb, db),
        "z21": lambda: z21(x, w),
        "zorn": lambda: z21(x, w, direct=True),
        "dense_q_core": lambda: F.linear(xr, dr),
        "z21_q": lambda: z21_lut4(rotate(x, signs), q, scales, lut),
        "zorn_q": lambda: z21_lut4(rotate(x, signs), q, scales, lut, direct=True),
        "z21_q_core": lambda: z21_lut4(xr, q, scales, lut),
        "rotate": lambda: rotate(x, signs),
    }
    errors = {}
    for key, fn in arms.items():
        y = fn()
        need(y.dtype == (torch.bfloat16 if key == "bf16" else torch.half), "dtype")
        target = xr.cpu() if key == "rotate" else (bfref if key == "bf16" else
                                                  qref if "_q" in key else ref)
        errors[key] = error(y.cpu(), target, 0.01 if key == "bf16" else 0.003)
    return arms, errors, error(qref, ref, float("inf"))


def integrate(samples, t0, t1, count, unit="projections"):
    points = [(t, w) for t,w,*_ in samples if t0 <= t <= t1]
    need(len(points) >= 8 and count > 0 and t1 > t0, "insufficient energy coverage")
    series = [(t0, points[0][1]), *points, (t1, points[-1][1])]
    gap = max(b-a for (a,_), (b,_) in zip(series,series[1:]))
    joules = sum((b-a)*(w+v)/2 for (a,w), (b,v) in zip(series,series[1:]))
    need(0 < gap < 0.4 and 0 < joules < math.inf, "power gap or invalid integral")
    return dict(unit=unit, count=count, seconds=t1-t0, start=t0, end=t1,
                gross_board_j=joules, max_gap_s=gap, per_j=count/joules, per_s=count/(t1-t0))


def board_windows(calls, uuid, steps=1):
    """Later GPU job only. Poll outside primary timings. No idle power subtraction."""
    samples, failures = [], []
    done = threading.Event()
    def poll():
        while not done.is_set():
            try:
                line = subprocess.check_output([
                    "nvidia-smi", "-i", uuid,
                    "--query-gpu=power.draw,memory.used,clocks.sm,clocks.mem,temperature.gpu",
                    "--format=csv,noheader,nounits"], text=True, timeout=2)
                w, mib, sm, mem, temp = map(float, line.strip().split(","))
                need(all(map(math.isfinite, (w, mib, sm, mem, temp))) and
                     0 < w < 1000 and 0 < mib < 8192, "invalid telemetry")
                samples.append((now(), w, mib, sm, mem, temp))
            except Exception as exc:
                failures.append(str(exc))
                return
            done.wait(0.05)
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    out = {}
    try:
        keys = ("dense_q_core", "z21_q", "zorn_q", "fp16") if steps == 1 else ("packed", "dense")
        for key in keys:
            t = now()
            while now()-t < 0.5:
                for fn in calls[key]:
                    fn()
                torch.cuda.synchronize()
            count = 0
            start = now()
            while now()-start < 2:
                for fn in calls[key]:
                    fn()
                torch.cuda.synchronize()
                count += len(calls[key])
            end = now()
            if not failures:
                try:
                    out[key] = integrate(samples.copy(), start, end, count*steps,
                                         "projections" if steps == 1 else "byte_tokens")
                except RuntimeError as e:
                    failures.append(str(e))
            if failures:
                break
    finally:
        done.set()
        thread.join()
    return dict(valid=not failures and len(out) == len(keys), errors=failures, windows=out,
                fields=["monotonic_s","W","MiB","sm_MHz","mem_MHz","C"], samples=samples)


@torch.no_grad()
def projection_case(m, k, n, depth, device, uuid=None):
    gen = torch.Generator().manual_seed(28)
    x = torch.randn(m, k, generator=gen).half()
    calls, errors, drift = {}, [], []
    for _ in range(depth):
        w = (torch.randn(n//8, k//8, 8, generator=gen) * (2/k)**0.5).half()
        arms, er, delta = projection_arms(x, w, device)
        errors.append(er)
        drift.append(delta)
        for key, fn in arms.items():
            calls.setdefault(key, []).append(fn)
    timings = timing(calls, device == "cuda", depth)
    comparisons = {}
    if timings:
        wall = timings["wall_us"]
        for arm, controls in (("z21_q", ["dense_q_core", "zorn_q"]),
                              ("z21", ["fp16", "zorn"]), ("zorn_q", ["dense_q_core"])):
            comparisons[arm] = comparison(wall, arm, controls)
        comparisons["timing_only_q_vs_raw"] = comparison(wall, "z21_q", ["fp16","bf16"])
    return dict(m=m, k=k, n=n, depth=depth, timings=timings, comparisons=comparisons,
                quantization_relative_l2_vs_raw=drift, errors=errors,
                power=board_windows(calls, uuid) if uuid else None)


def training_case(m, k, n, device):
    """FP32 master parameters, half GEMMs. Include transformations and both VJPs."""
    gen = torch.Generator().manual_seed(285)
    x = torch.randn(m, k, generator=gen).to(device).requires_grad_()
    w = (torch.randn(n//8, k//8, 8, generator=gen)*(2/k)**0.5).to(device).requires_grad_()
    d = dense_zorn(w.detach()).requires_grad_()
    g = torch.randn(m, n, generator=gen).to(device)
    eye = torch.eye(8, device=device)
    table = zorn(eye[:, None], eye[None]).reshape(8, 64)
    u, v, out = [torch.tensor(scheme("Z21")[key], dtype=torch.float, device=device) for key in "UVW"]

    def rank():
        a = (w @ u).permute(2, 1, 0).half().contiguous()
        b = (x.view(m, -1, 8) @ v).permute(2, 0, 1).half().contiguous()
        p = torch.bmm(b, a).permute(1, 2, 0).float()
        return (p @ out.T).reshape(m, n)

    def expanded():
        matrix = (w @ table).view(n//8, k//8, 8, 8).permute(0, 3, 1, 2).reshape(n, k)
        return F.linear(x.half(), matrix.half()).float()

    def vjp(y, weight):
        return y.detach(), *torch.autograd.grad(y, (x, weight), g)

    calls = {"free": lambda: vjp(F.linear(x.half(), d.half()).float(), d),
             "tied_expand": lambda: vjp(expanded(), w),
             "rank_bmm": lambda: vjp(rank(), w)}
    target_free = vjp(F.linear(x, d), d)
    target_tied = vjp(F.linear(x, dense_zorn(w)), w)
    errs = {name: [error(y, ref, 0.01) for y, ref in zip(fn(),
             target_free if name == "free" else target_tied, strict=True)] for name, fn in calls.items()}
    return dict(m=m, k=k, n=n, y_dx_dw=errs, timings=timing(calls, device == "cuda"))


def scan_case(length, device):
    gen = torch.Generator().manual_seed(286)
    shape = (2, length, 32, 4)
    a = (0.97*F.normalize(torch.randn(shape, generator=gen), dim=-1)).to(device).requires_grad_()
    b = torch.randn(shape, generator=gen).to(device).requires_grad_()
    g = torch.randn(shape, generator=gen).to(device)
    def run(backend):
        h = _scan(a, b, backend)
        return h.detach(), *torch.autograd.grad(h, (a,b), g)
    calls = {"csp1": lambda: run("csp1"), "doubling": lambda: run("torch")}
    errs = [error(x, y, 1e-4) for x,y in zip(run("csp1"), run("torch"), strict=True)]
    return dict(shape=shape, y_da_db=errs, timings=timing(calls, device == "cuda"))


class ExpandedPacked(torch.nn.Module):
    """Same rounded activations and rotated weights. Dense FP16 product only."""
    def __init__(self, packed):
        super().__init__()
        w = unpack_lut4(packed.q, packed.scales, packed.lut)
        self.register_buffer("d", dense_zorn(w.float()).half())
        self.register_buffer("signs", packed.signs)

    def forward(self, x):
        xh = x.reshape(-1, x.shape[-1]).half().contiguous()
        xr = (rotate if x.is_cuda else rotate_blocks)(xh, self.signs)
        return F.linear(xr, self.d).reshape(*x.shape[:-1], -1).to(x.dtype)


@torch.no_grad()
def integrated(length, device):
    torch.random.default_generator.manual_seed(287)
    x = torch.randn(1, length, 512).to(device)
    block = BraidedBlock(512, 128, backend="csp1", device="cpu").eval()
    packed = block.pack()
    expanded = copy.deepcopy(packed)
    for bank in expanded.banks:
        for name in ("q", "v", "read", "out"):
            setattr(bank, name, ExpandedPacked(getattr(bank, name)))
    packed, expanded = packed.to(device), expanded.to(device)
    _, state = expanded.prefill(x[:, :-1])
    calls = {"packed": lambda: packed(x), "dense": lambda: expanded(x),
             "packed_step": lambda: packed.step(x[:, -1], state)[0],
             "dense_step": lambda: expanded.step(x[:, -1], state)[0]}
    return dict(length=length, prefill_rel=error(calls["packed"](), calls["dense"](), 0.003),
                step_rel=error(calls["packed_step"](), calls["dense_step"](), 0.003),
                timings=timing(calls, device == "cuda"))


@torch.no_grad()
def lm_case(device, uuid=None):
    """Two-layer cached inference. Time fixed byte streams, exclude prompt processing."""
    prefix, steps = (64,32) if device == "cuda" else (3,4)
    torch.random.default_generator.manual_seed(288)
    packed = Z21LM().eval().pack()
    dense = copy.deepcopy(packed)
    for path, sub in list(dense.named_modules()):
        if isinstance(sub, PackedZ21Linear):
            dense.set_submodule(path, ExpandedPacked(sub))
    packed, dense = packed.to(device), dense.to(device)
    ids = torch.randint(256, (1,prefix+steps)).to(device)
    pref, cache = dense.prefill(ids[:, :prefix])
    tokens = ids[:, prefix:].unbind(1)
    def decode(model):
        state = cache
        logits = []
        for token in tokens:
            y, state = model.step(token, state)
            logits.append(y)
        return torch.stack(logits, 1)
    calls = {"packed": lambda: decode(packed), "dense": lambda: decode(dense)}
    result = dict(prompt=prefix, byte_tokens=steps,
                  prefill_rel=error(packed(ids[:,:prefix]), pref, 0.01),
                  cached_rel=error(decode(packed), decode(dense), 0.01),
                  timings=timing(calls, device=="cuda"))
    result["power"] = (board_windows({k:[v] for k,v in calls.items()}, uuid, steps)
                       if uuid else None)
    return result


def smoke():
    torch.use_deterministic_algorithms(True)
    ratios = {"a": [1.0]*REPS, "b": [1.1]*REPS}
    need(not comparison(ratios, "a", ["b"])["candidate"], "strict threshold")
    ratios["b"] = [2.0]*16 + [0.8]*5
    need(comparison(ratios, "a", ["b"])["candidate"], "win count")
    ratios["b"][0] = 0.5
    need(not comparison(ratios, "a", ["b"])["candidate"], "win count")
    test = integrate([(i/10, 20) for i in range(11)], 0, 1, 10)
    need(abs(test["gross_board_j"]-20) < 1e-12, "integration")
    result = dict(verdict="CPU_SMOKE_ONLY", device="cpu", cuda_run=False, metal_run=False,
                  projections=[projection_case(m,1024,24,depth,"cpu") for m,depth in [(1,2),(5,1)]],
                  training=training_case(16,128,64,"cpu"), scan=scan_case(129, "cpu"),
                  block=integrated(9, "cpu"), lm=lm_case("cpu"), hardware_gate=None)
    need(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


def gpu():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""), "expose one assigned GPU")
    need(os.environ.get("TRITON_INTERPRET", "0") == "0", "unset TRITON_INTERPRET")
    need(os.environ.get("TRITON_DEFAULT_FP_FUSION", "1") == "1", "enable default FP fusion")
    need(os.environ.get("TRITON_FORCE_DISABLE_FP_FUSION","0") == "0", "forced fusion override")
    digest = seal()
    need(torch.cuda.device_count() == 1, "expected one GPU")
    props = torch.cuda.get_device_properties(0)
    need(props.name in ALLOWED and (props.major,props.minor) == (8,6) and
         7.5*GIB <= props.total_memory <= 8.1*GIB, "GPU allowlist")
    torch.cuda.set_per_process_memory_fraction(3.5*GIB/props.total_memory)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    uuid = str(props.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    dest = HERE / "gpu/VERDICT.json"
    dest.parent.mkdir(exist_ok=True)
    state = dict(verdict="INCOMPLETE", device=props.name, uuid=uuid, torch=torch.__version__,
                 triton=triton.__version__, cuda=torch.version.cuda, prereg_sha256=digest,
                 python=sys.version, memory=props.total_memory, projections=[])
    def record():
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, allow_nan=False, sort_keys=True, indent=2)+"\n")
        tmp.replace(dest)
    with dest.open("x") as f:
        json.dump(state, f)
    start = now()
    try:
        for m, depth in [(1,1),(1,8),(16,1),(256,1),(1024,1)]:
            state["projections"].append(projection_case(m,4096,4096,depth,"cuda",
                                                        uuid if depth == 8 else None))
            record()
        state["training"] = [training_case(m,4096,4096,"cuda") for m in (256,1024)]
        state["scan"] = [scan_case(length,"cuda") for length in (129,1024,2048)]
        state["block"] = integrated(1024, "cuda")
        state["lm"] = lm_case("cuda", uuid)
        torch.cuda.synchronize()
        state.update(seconds=now()-start, peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved())
        need(state["seconds"] < 510 and state["peak_reserved"] < 4*GIB, "resource gate")
        need(seal() == digest, "manifest changed")
        primary = state["projections"][1]
        candidate = primary["comparisons"]["z21_q"]["candidate"]
        state.update(verdict="CANDIDATE" if candidate else "KILL",
                     board_energy_valid=primary["power"]["valid"] and state["lm"]["power"]["valid"])
        record()
        print(json.dumps(dict(verdict=state["verdict"], path=str(dest))))
        return 0 if candidate else 1
    except Exception as exc:
        state.update(verdict="ERROR", reason=repr(exc))
        record()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke != (args.device == "cpu"):
        parser.error("choose --smoke (CPU) or --device cuda (later hardware job only)")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.smoke:
        smoke()
    else:
        sys.exit(gpu())
