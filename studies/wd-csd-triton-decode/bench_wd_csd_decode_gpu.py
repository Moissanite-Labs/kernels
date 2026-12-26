#!/usr/bin/env python3
r"""Single-token GQA benchmark. Run only after Stage 3 releases the GPU.

From the expedition repository root on the single-GPU 8 GiB sm_86 host:

    PY="$HOME/.venvs/aletheia-gpu/bin/python3"
    CUDA_VISIBLE_DEVICES=0 FLA_TILELANG=0 TRITON_INTERPRET=0 \
      "$PY" -I -B scripts/host_resource_guard.py --pool heavy \
      --require-gpu-idle --max-gpu-mib 50 --exec -- \
      "$PY" -I -B studies/wd-csd-triton-decode/bench_wd_csd_decode_gpu.py \
      --run-live-gpu --dory-l5

Use --dry-run on CPU (CUDA_VISIBLE_DEVICES="") to verify CLI parsing,
Dory L5 snapshot discovery, calibrator wiring and zero-GPU hygiene.
Timing covers screening, compaction, gather and split reduction. Archive
preparation, warm-up, validation and 100 Hz NVML power sampling are separate.
The parent holds the inherited guard lock until after CUDA process teardown.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
import math
import os
from pathlib import Path
import signal
import statistics
import struct
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
WD_CSD_ENGINE_DIR = HERE if (HERE / "wd_csd_calibrator.py").is_file() else (HERE.parent / "frontier_multiplier" / "wd_csd_engine")
HQ, HKV, D = 32, 8, 128
MIB = 1 << 20
LIMIT_MIB = 50
DORY_SNAPSHOT = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
DORY_MODEL_DIR = "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots"
DORY_SHARD = "model-00001-of-00002.safetensors"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_guard():
    """Require the actual heavy-pool parent, idle gate and inherited flock."""
    env = os.environ
    for key, expected in (
        ("CUDA_VISIBLE_DEVICES", "0"), ("FLA_TILELANG", "0"),
        ("ALETHEIA_RESOURCE_GUARD_ACTIVE", "1"), ("ALETHEIA_POOL_NAME", "heavy"),
    ):
        require(env.get(key) == expected, f"require {key}={expected} (see guarded command)")
    require(env.get("TRITON_INTERPRET", "0") == "0", "disable the interpreter for live timing")
    lock = Path(env["ALETHEIA_RESOURCE_GUARD_LOCK"])
    parent = os.getppid()
    argv = Path(f"/proc/{parent}/cmdline").read_bytes().decode().split("\0")
    guard = (HERE.parents[2] / "scripts/host_resource_guard.py").resolve()
    flags = argv[:argv.index("--")] if "--" in argv else []
    require("--exec" in flags and "--require-gpu-idle" in flags and
            any(Path(arg).resolve() == guard for arg in flags if arg.endswith("host_resource_guard.py")),
            "launch directly via host_resource_guard.py --require-gpu-idle --exec --")
    meta = json.loads(lock.read_text())
    require(meta["pid"] == parent and meta["pool"] == "heavy" and meta["max_slots"] == 1,
            "expected exclusive heavy lock owned by the guard")
    for fd in Path("/proc/self/fd").iterdir():
        if fd.is_symlink() and fd.resolve() == lock.resolve():
            info = Path("/proc/self/fdinfo", fd.name).read_text()
            if any("FLOCK" in line and "WRITE" in line for line in info.splitlines()):
                return
    raise RuntimeError("missing inherited exclusive guard lock")


class MemoryInfoV2(ct.Structure):
    _fields_ = [
        ("version", ct.c_uint),
        ("total", ct.c_ulonglong),
        ("reserved", ct.c_ulonglong),
        ("free", ct.c_ulonglong),
        ("used", ct.c_ulonglong),
    ]


NVML_MEMORY_V2 = ct.sizeof(MemoryInfoV2) | (2 << 24)


class NVML:
    """Driver ABI only. GPUs may support power, cumulative energy, both or neither."""

    def __init__(self):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.device = ct.c_void_p()

    def checked(self, symbol, *args):
        rc = getattr(self.lib, symbol)(*args)
        require(rc == 0, f"{symbol} failed (NVML status {rc})")

    def __enter__(self):
        self.checked("nvmlInit_v2")
        try:
            count = ct.c_uint()
            self.checked("nvmlDeviceGetCount_v2", ct.byref(count))
            require(count.value == 1, "single physical GPU required for unambiguous telemetry")
            self.checked("nvmlDeviceGetHandleByIndex_v2", ct.c_uint(0), ct.byref(self.device))
            return self
        except BaseException:
            self.checked("nvmlShutdown")
            raise

    def __exit__(self, *_):
        self.checked("nvmlShutdown")

    def used(self):
        info = MemoryInfoV2()
        info.version = NVML_MEMORY_V2
        self.checked("nvmlDeviceGetMemoryInfo_v2", self.device, ct.byref(info))
        return info.used / MIB

    def optional(self, symbol, value):
        fn = getattr(self.lib, symbol, None)
        if fn is None or fn(self.device, ct.byref(value)) != 0:
            return None
        return value.value

    def energy_mj(self):
        return self.optional("nvmlDeviceGetTotalEnergyConsumption", ct.c_ulonglong())

    def power_mw(self):
        return self.optional("nvmlDeviceGetPowerUsage", ct.c_uint())


def energy(torch, nvml, fn, latency_us):
    """Separate >=2.0s steady window with dedicated 100 Hz background NVML sampler."""
    torch.cuda.synchronize()
    e0 = nvml.energy_mj()
    p0 = nvml.power_mw()
    if p0 is None and e0 is None:
        return {"energy_source": "unavailable"}

    samples: list[tuple[float, int]] = []
    stop_evt = threading.Event()

    def sampler():
        while not stop_evt.is_set():
            pw = nvml.power_mw()
            if pw is not None:
                samples.append((time.monotonic(), int(pw)))
            stop_evt.wait(0.01)  # 100 Hz cadence

    t_sampler = threading.Thread(target=sampler, name="nvml_100hz", daemon=True)
    start = time.monotonic()
    if p0 is not None:
        samples.append((start, int(p0)))
    t_sampler.start()
    calls = 0
    batch = max(1, min(256, round(10_000 / max(latency_us, 1.0))))
    try:
        while time.monotonic() - start < 2.0:
            for _ in range(batch):
                fn()
            torch.cuda.synchronize()
            calls += batch
    finally:
        stop_evt.set()
        t_sampler.join(timeout=2.0)
    end = time.monotonic()
    p_end = nvml.power_mw()
    if p_end is not None:
        samples.append((end, int(p_end)))
    e1 = nvml.energy_mj()

    integrated = None
    if len(samples) >= 2:
        acc = 0.0
        for (t0, w0), (t1, w1) in zip(samples[:-1], samples[1:]):
            dt = max(0.0, t1 - t0)
            acc += 0.5 * (w0 + w1) * dt
        integrated = acc

    window_s = max(1e-9, end - start)
    sample_hz = len(samples) / window_s
    if e0 is not None and e1 is not None and e1 > e0:
        source, mj = "nvml_counter", float(e1 - e0)
    elif integrated is not None and integrated > 0:
        source, mj = "nvml_power_100hz", float(integrated)
    else:
        return {"energy_source": "unavailable", "nvml_samples": len(samples)}
    return {
        "energy_source": source,
        "mJ_per_decode": mj / calls,
        "mean_W": mj / (1000.0 * window_s),
        "energy_window_s": window_s,
        "energy_decodes": calls,
        "nvml_samples": len(samples),
        "nvml_sample_hz": round(sample_hz, 2),
    }


def measure(torch, nvml, fn):
    # Include enough steady work for mobile clocks to ramp up after JIT.
    deadline = time.monotonic() + 0.2
    while True:
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        if time.monotonic() >= deadline:
            break
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(11):
        begin.record()
        for _ in range(10):
            fn()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end) * 1000 / 10)
    median = statistics.median(times)
    require(math.isfinite(median) and median > 0, "invalid event duration")
    return {"median_us": median, "min_us": min(times), "max_us": max(times),
            **energy(torch, nvml, fn, median)}


def inputs_synthetic_passkey(torch, n, block, seed):
    """Synthetic correlated needle-in-a-haystack Q/K/V (H_q=32, H_kv=8, D=128)."""
    group = HQ // HKV
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def noise(rows):
        return torch.randn((rows, D), generator=gen, device="cuda")

    k = torch.empty((1, HKV, n, D), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    q = torch.empty((1, HQ, D), device="cuda", dtype=torch.bfloat16)
    c = (n + block - 1) // block
    gain = torch.linspace(1.2, 0.7, D, device="cuda")
    rho = torch.linspace(0.48, 0.72, group, device="cuda")[:, None]
    for head in range(HKV):
        z = noise(c)
        topics = 0.8 * z + 0.6 * z.roll(1, 0)
        chosen = torch.randint(c, (group,), device="cuda", generator=gen)
        queries = rho * topics[chosen] + (1 - rho.square()).sqrt() * noise(group)
        q[0, group * head:group * (head + 1)] = queries * gain
        keys = topics.repeat_interleave(block, dim=0)[:n].add_(noise(n), alpha=0.12).mul_(gain)
        k[0, head] = keys
        v[0, head] = noise(n).mul_(0.9).add_(keys, alpha=0.4).tanh_()
    return q, k, v


def find_dory_snapshot():
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hubs = (Path.home() / ".cache" / "huggingface" / "hub",
            Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))))
    for hub in dict.fromkeys(hubs):
        root = hub / DORY_MODEL_DIR
        for snapshot in (root / DORY_SNAPSHOT, *sorted(root.glob("*"))):
            if all(os.access(snapshot / f, os.R_OK) for f in ("config.json", DORY_SHARD)):
                return snapshot
    return None


def inputs_dory_l5(torch, api, n, block, seed):
    """Real Dory-2.0-4B-BF16 L5 W_q/W_k/W_v with Kubo-Ando congruence + inv_res audit."""
    from safetensors import safe_open
    sys.path.insert(0, str(WD_CSD_ENGINE_DIR))
    from wd_csd_calibrator import compute_kubo_ando_congruence

    snapshot = find_dory_snapshot()
    require(snapshot is not None, "Cached Dory-2.0-4B-BF16 L5 snapshot not found")
    cfg = json.loads((snapshot / "config.json").read_text())
    hq, hkv = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
    require(cfg["layer_types"][5] == "full_attention" and (hq, hkv, int(cfg["head_dim"])) == (24, 8, D),
            f"unexpected Dory checkpoint layout: {(hq, hkv, cfg['head_dim'])}")

    c = (n + block - 1) // block
    n_protos = max(64, c)
    with safe_open(str(snapshot / DORY_SHARD), framework="pt", device="cpu") as f:
        emb_pool = f.get_slice("model.embed_tokens.weight")[1024:1024 + n_protos + 256]
        norm = f.get_tensor("model.layers.5.norm.weight")
        wq = f.get_tensor("model.layers.5.mixer.q_proj.weight")
        wk = f.get_tensor("model.layers.5.mixer.k_proj.weight")
        wv = f.get_tensor("model.layers.5.mixer.v_proj.weight")

    # Build realistic clustered hidden states from real normalized Dory token embeddings:
    # each cluster centers on a real embedding prototype with small within-cluster residual!
    xf = emb_pool.float()
    x_normed = (xf * torch.rsqrt(xf.square().mean(-1, True) + cfg["rms_norm_eps"])).bfloat16().float() * norm.float()
    protos = x_normed[:c]                        # [C, 3072] real normalized embeddings
    gen = torch.Generator(device="cpu").manual_seed(seed)
    res_std = float(protos.std().item()) * 0.06
    x_seq = protos.repeat_interleave(block, dim=0)[:n] + torch.randn((n, protos.shape[1]), generator=gen) * res_std
    # Query hidden state targets one cluster prototype + realistic residual
    q_x = protos[c // 3] + torch.randn((protos.shape[1],), generator=gen) * res_std

    # Calibrate Kubo-Ando congruence per KV head on calibration slice (max_cond=16 Pareto knee)
    nc = min(n, max(256, block * 8))
    x_cal = x_seq[:nc]
    group = hq // hkv
    qc = (x_cal @ wq.float().T).view(nc, hkv, group, D).transpose(0, 1).reshape(hkv, nc * group, D).double()
    kc = (x_cal @ wk.float().T).view(nc, hkv, D).transpose(0, 1).reshape(hkv, nc // block, block, D)
    resid = (kc - kc.mean(2, keepdim=True)).reshape(hkv, nc, D).double()
    cong = compute_kubo_ando_congruence(
        torch.matmul(qc.mT, qc) / float(qc.size(1)),
        torch.matmul(resid.mT, resid) / float(nc),
        max_cond=16.0,
    )
    inv_res_max = float(cong.inv_res_op2_fp64.max().item())

    # Fold offline into W_q, W_k per GQA group and verify pre-fold parity within inv_res * ||q|| * ||k||!
    q_raw_cpu = (wq.float() @ q_x).view(hq, D)
    k_raw_cpu = (x_seq @ wk.float().T).view(n, hkv, D).transpose(0, 1)
    q_fold = torch.empty((1, hq, D), dtype=torch.bfloat16)
    k_fold = torch.empty((1, hkv, n, D), dtype=torch.bfloat16)
    max_prefold_err = 0.0
    max_prefold_cert = 0.0
    for h in range(hkv):
        rows = slice(h * group, (h + 1) * group)
        wq_h = wq.view(hq, D, -1)[rows]
        wk_h = wk.view(hkv, D, -1)[h:h + 1]
        fq, fk = api.fold_nope(wq_h, wk_h, cong.L_q[h:h + 1], cong.L_k_inv[h:h + 1])
        # Verify exact pre-fold dot parity against inv_res * ||q||_2 * max_k ||k||_2!
        q_chk = (fq.double() @ q_x.double())
        k_chk = (fk[0].double() @ x_seq[:32].double().T)
        raw_dots = (wq_h.double() @ q_x.double()) @ (wk_h[0].double() @ x_seq[:32].double().T)
        fold_dots = q_chk @ k_chk
        err = float((raw_dots - fold_dots).abs().max().item())
        q_n = float((wq_h.double() @ q_x.double()).norm(dim=-1).max().item())
        k_n = float((wk_h[0].double() @ x_seq[:32].double().T).norm(dim=0).max().item())
        inv_res_h = float(cong.inv_res_op2_fp64[h].item())
        # Certified bound covers inv_res + FP64 matmul rounding
        cert = inv_res_h * q_n * k_n + 1e-11 * (1.0 + q_n * k_n)
        require(err <= cert, f"Dory L5 pre-fold parity exceeded inv_res cert: {err:.3e} > {cert:.3e}")
        max_prefold_err = max(max_prefold_err, err)
        max_prefold_cert = max(max_prefold_cert, cert)
        q_fold[0, rows] = (fq.float() @ q_x).bfloat16()
        k_fold[0, h] = (x_seq @ fk[0].float().T).bfloat16()

    v_fold = (x_seq @ wv.float().T).view(n, hkv, D).transpose(0, 1).unsqueeze(0).bfloat16().contiguous()
    del emb_pool, norm, wq, wk, wv, xf, x_normed, protos, x_seq, x_cal, qc, kc, resid, q_raw_cpu, k_raw_cpu
    gc.collect()
    meta = {
        "dory_snapshot": snapshot.name,
        "dory_hq_hkv": [hq, hkv],
        "dory_inv_res_op2_max": inv_res_max,
        "dory_prefold_err_max": max_prefold_err,
        "dory_prefold_cert_max": max_prefold_cert,
        "dory_cond_L_max": round(float(cong.cond_L.max().item()), 3),
    }
    return q_fold.to("cuda"), k_fold.to("cuda"), v_fold.to("cuda"), meta


def audit(torch, q, k, v, ks, vs, out, selection, block, scale, margin):
    """Independently check compact ids, true mass and same-storage FP64 parity."""
    hq = int(q.shape[1])
    hkv = int(k.shape[1])
    group = hq // hkv
    n = int(k.shape[2])
    c = (n + block - 1) // block
    counts = selection.active_count.reshape(hq).cpu()
    ids = selection.active_ids.reshape(hq, c).long().cpu()
    require(bool(((counts >= 1) & (counts <= c)).all()), "invalid active_count")
    mask = torch.zeros((hq, c), dtype=torch.bool)
    for head, count in enumerate(counts.tolist()):
        row = ids[head, :count]
        require(bool(((row >= 0) & (row < c)).all()) and row.unique().numel() == count,
                f"invalid or duplicate active cluster for query head {head}")
        mask[head, row] = True
    cluster = torch.arange(n, device="cuda") // block
    token_mask = mask.to("cuda")[:, cluster]
    kept_ref = torch.empty_like(q, dtype=torch.float64)
    dense_ref = torch.empty_like(kept_ref)
    mass = torch.empty(hq, device="cuda", dtype=torch.float64)
    vmax = torch.zeros((), device="cuda", dtype=torch.float64)
    slack = torch.full_like(vmax, math.inf)
    for head in range(hkv):
        grp = slice(head * group, (head + 1) * group)
        keys, values = k[0, head], v[0, head]
        if ks is not None:
            scale_index = slice(None) if ks.shape[-1] == n else cluster
            keys = keys.float() * ks[0, head, scale_index, None]
            values = values.float() * vs[0, head, scale_index, None]
        keys, values = keys.double(), values.double()
        vmax = torch.maximum(vmax, values.abs().amax())
        logits = (q[0, grp].double() @ keys.T) * scale
        lower = selection.lb[0, grp][:, cluster]
        upper = selection.ub[0, grp][:, cluster]
        slack = torch.minimum(slack, torch.minimum(logits - lower, upper - logits).amin())
        probs = logits.softmax(-1)
        dense_ref[0, grp] = probs @ values
        kept = token_mask[grp]
        mass[grp] = probs.masked_fill(kept, 0).sum(-1)
        kept_ref[0, grp] = logits.masked_fill(~kept, -math.inf).softmax(-1) @ values
    worst_mass = mass.max().item()
    budget = n * math.exp(-margin)
    kept_err = (out - kept_ref).abs().max().item()
    dense_err = (out - dense_ref).abs().max().item()
    pruning_err = (kept_ref - dense_ref).abs().max().item()
    require(slack.item() >= 0, "score outside certified FP32 interval")
    require(pruning_err <= 2 * worst_mass * vmax.item() + 1e-11, "FP64 output bound failed")
    require(worst_mass <= budget + 1e-12, f"mass {worst_mass} exceeds {budget}")
    require(kept_err <= 1e-4 and math.isfinite(dense_err), f"invalid output, kept L_inf={kept_err}")
    return {"clusters_pruned_fraction": 1 - counts.sum().item() / (hq * c),
            "tokens_pruned_fraction": 1 - token_mask.sum().item() / (hq * n),
            "active_clusters_min": int(counts.min().item()),
            "active_clusters_median": float(counts.float().median().item()),
            "active_clusters_max": int(counts.max().item()),
            "total_clusters": int(c),
            "min_interval_slack": slack.item(),
            "max_pruned_mass": worst_mass, "mass_budget": budget,
            "pruning_only_linf_fp64": pruning_err,
            "linf_vs_stored_kept_fp64": kept_err, "linf_vs_stored_dense_fp64": dense_err}


def run_dense_baselines(torch, nvml, q, k, v, scale, n, label, emit_fn):
    """Benchmark sm_86-safe dense BF16 SDPA (FLASH GQA -> FLASH expanded + EFFICIENT/MATH)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    group = hq // hkv
    q4 = q.unsqueeze(2)

    best_timing = None
    best_baseline = None
    best_arm = None

    # 1. Try native FLASH_ATTENTION with enable_gqa=True
    try:
        def dense_flash_gqa():
            return torch.nn.functional.scaled_dot_product_attention(
                q4, k, v, enable_gqa=True, scale=scale).squeeze(2)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = dense_flash_gqa()
            require(bool(torch.isfinite(out).all()), "non-finite FLASH GQA output")
            timing = measure(torch, nvml, dense_flash_gqa)
        emit_fn(suite=label, n=n, arm="dense_bf16_flash_gqa", **timing)
        return out, timing, "dense_bf16_flash_gqa"
    except RuntimeError as exc:
        emit_fn(suite=label, n=n, arm="dense_bf16_flash_gqa_skipped", reason=str(exc)[:160])

    # 2. Try FLASH_ATTENTION with expanded KV (when memory permits on 8 GiB sm_86)
    if n <= 65536:
        try:
            ke = k.repeat_interleave(group, dim=1).contiguous()
            ve = v.repeat_interleave(group, dim=1).contiguous()

            def dense_flash_exp():
                return torch.nn.functional.scaled_dot_product_attention(
                    q4, ke, ve, scale=scale).squeeze(2)

            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = dense_flash_exp()
                require(bool(torch.isfinite(out).all()), "non-finite FLASH expanded output")
                timing = measure(torch, nvml, dense_flash_exp)
            emit_fn(suite=label, n=n, arm="dense_bf16_flash_expanded", **timing)
            best_timing, best_baseline, best_arm = timing, out, "dense_bf16_flash_expanded"
            del ke, ve
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            emit_fn(suite=label, n=n, arm="dense_bf16_flash_expanded_skipped", reason=str(exc)[:160])
            torch.cuda.empty_cache()

    # 3. Always try EFFICIENT_ATTENTION -> MATH GQA dense baseline so dense NEVER crashes!
    for backend, arm_name in (
        (SDPBackend.EFFICIENT_ATTENTION, "dense_bf16_efficient_gqa"),
        (SDPBackend.MATH, "dense_bf16_math_gqa"),
    ):
        try:
            def dense_fb():
                return torch.nn.functional.scaled_dot_product_attention(
                    q4, k, v, enable_gqa=True, scale=scale).squeeze(2)

            with sdpa_kernel(backend):
                out = dense_fb()
                require(bool(torch.isfinite(out).all()), f"non-finite {arm_name} output")
                timing = measure(torch, nvml, dense_fb)
            emit_fn(suite=label, n=n, arm=arm_name, **timing)
            if best_timing is None or timing["median_us"] < best_timing["median_us"]:
                best_timing, best_baseline, best_arm = timing, out, arm_name
            break
        except RuntimeError as exc:
            emit_fn(suite=label, n=n, arm=f"{arm_name}_skipped", reason=str(exc)[:160])

    require(best_timing is not None and best_baseline is not None, "All dense SDPA backends failed")
    return best_baseline, best_timing, best_arm


def measure_stage_breakdown(torch, api, engine, q, index, scale, margin, args, ws):
    """Capture median per-stage CUDA event durations (screen / compact / gather / reduce)."""
    ev_box: dict = {}
    s_t, c_t, g_t, r_t = [], [], [], []
    def _call():
        if engine == "v3":
            api.decode(q, index, scale=scale, margin=margin, max_splits=args.max_splits,
                       chunk_c=args.chunk_c, workspace=ws, stage_events=ev_box)
        else:
            api.decode(q, index, scale=scale, margin=margin, split_k=args.split_k,
                       workspace=ws, stage_events=ev_box)
    _call()
    torch.cuda.synchronize()
    for _ in range(11):
        _call()
        e0, e1, e2, e3, e4 = ev_box["events"]
        e4.synchronize()
        s_t.append(e0.elapsed_time(e1) * 1000.0)
        c_t.append(e1.elapsed_time(e2) * 1000.0)
        g_t.append(e2.elapsed_time(e3) * 1000.0)
        r_t.append(e3.elapsed_time(e4) * 1000.0)
    return {
        "screen_us": round(statistics.median(s_t), 3),
        "compact_us": round(statistics.median(c_t), 3),
        "gather_us": round(statistics.median(g_t), 3),
        "reduce_us": round(statistics.median(r_t), 3),
    }


def benchmark_case(torch, nvml, api, args, label, n, q, k, v, sigma_val, emit_fn, extra_meta=None):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    block = args.cluster_size
    scale = struct.unpack("f", struct.pack("f", sigma_val / math.sqrt(D)))[0]
    engine = args.engine
    use_box = bool(args.use_box) if engine in ("v2", "v3") else True

    baseline, timing, dense_arm = run_dense_baselines(torch, nvml, q, k, v, scale, n, label, emit_fn)
    for quantized in (False, True):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if quantized:
            sk, sv, ks, vs = api.quantize_kv(k, v, cluster_size=block, per_token=args.per_token)
            arm = "sparse_int8_token" if args.per_token else "sparse_int8_cluster"
        else:
            sk, sv, ks, vs = k, v, None, None
            arm = "sparse_bf16"
        index = api.build_index(sk, sv, cluster_size=block, k_scale=ks, v_scale=vs, use_box=use_box)
        if engine == "v3":
            ws = api.make_workspace(q, index, max_splits=args.max_splits)
        elif engine == "v2":
            ws = api.make_workspace(q, index, split_k=args.split_k)
        else:
            ws = None
        torch.cuda.synchronize()
        prep_ms = 1000 * (time.perf_counter() - start)

        def sparse(return_selection=False):
            if engine == "v3":
                return api.decode(q, index, scale=scale, margin=args.margin,
                                  max_splits=args.max_splits, chunk_c=args.chunk_c,
                                  return_selection=return_selection, workspace=ws)
            if engine == "v2":
                return api.decode(q, index, scale=scale, margin=args.margin,
                                  split_k=args.split_k, return_selection=return_selection,
                                  workspace=ws)
            return api.decode(q, index, scale=scale, margin=args.margin,
                              split_k=args.split_k, return_selection=return_selection)

        out, selection = sparse(True)
        metrics = audit(torch, q, sk, sv, ks, vs, out, selection, block, scale, args.margin)
        require(torch.equal(sparse(), out), "timed and audited sparse outputs differ")
        sparse_timing = measure(torch, nvml, sparse)
        stage_info = (measure_stage_breakdown(torch, api, engine, q, index, scale, args.margin, args, ws)
                      if engine in ("v2", "v3") else {})
        rec = {
            "suite": label,
            "engine": engine,
            "use_box": use_box,
            "n": n,
            "arm": arm,
            "dense_ref_arm": dense_arm,
            "build_including_quant_ms": prep_ms,
            **metrics,
            **sparse_timing,
            **stage_info,
            "linf_vs_bf16_sdpa": (out - baseline).abs().max().item(),
            "speedup_vs_bf16_sdpa": timing["median_us"] / sparse_timing["median_us"],
        }
        if extra_meta:
            rec.update(extra_meta)
        emit_fn(**rec)
        del index, ws, sk, sv, ks, vs, out, selection
    emit_fn(suite=label, engine=engine, n=n,
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB)
    del baseline


def flush_results_atomic(path_str: str, records: list[dict]):
    out_path = Path(path_str)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    payload = json.dumps({"records": records}, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)


def worker(args):
    records: list[dict] = []

    def emit(**fields):
        records.append(fields)
        print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)

    with NVML() as nvml:
        require(nvml.used() < LIMIT_MIB, "GPU memory already in use")
        import torch
        import triton
        from packaging.version import Version
        require(Version(triton.__version__) >= Version("3.7.1"), "need Triton >= 3.7.1")
        sys.path.insert(0, str(HERE))
        if args.engine == "v3":
            import fused_wd_csd_decode_v3 as api
        elif args.engine == "v2":
            import fused_wd_csd_decode_v2 as api
        else:
            import fused_wd_csd_decode as api

        # CUDA hygiene: explicitly initialize cuda:0 BEFORE reset_peak_memory_stats()!
        torch.cuda.set_device(0)
        _init = torch.empty((1,), device="cuda", dtype=torch.float32)
        del _init
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        prop = torch.cuda.get_device_properties(0)
        require((prop.major, prop.minor) == (8, 6) and "3080" in prop.name and
                7500 <= prop.total_memory / MIB <= 8300, f"unexpected target {prop}")
        args_public = {**vars(args), "results_json": Path(args.results_json).name}
        emit(device=prop.name, torch=torch.__version__, triton=triton.__version__,
             shape=[1, HQ, HKV, D], inputs="synthetic_correlated_plus_dory_l5" if args.dory_l5 else "synthetic_correlated",
             **args_public)

        with torch.inference_mode():
            for n in args.lengths:
                q, k, v = inputs_synthetic_passkey(torch, n, args.cluster_size, args.seed + n)
                benchmark_case(torch, nvml, api, args, "synthetic_passkey", n, q, k, v, args.sigma, emit)
                del q, k, v
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            if args.dory_l5:
                qd, kd, vd, dory_meta = inputs_dory_l5(torch, api, args.dory_n, args.cluster_size, args.seed + 777)
                benchmark_case(torch, nvml, api, args, "dory2_4b_l5_nope", args.dory_n,
                               qd, kd, vd, args.dory_sigma, emit, extra_meta=dory_meta)
                del qd, kd, vd
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        # Verify zero live PyTorch allocations & flush GPU_BENCH_RESULTS.json BEFORE teardown!
        alloc_end = int(torch.cuda.memory_allocated())
        emit(teardown_allocated_bytes=alloc_end)
        flush_results_atomic(args.results_json, records)
        require(alloc_end == 0, f"expected torch.cuda.memory_allocated() == 0, got {alloc_end}")
    return 0


def run_dry_run(args):
    """CPU-only zero-GPU validation of CLI flags, calibrator import, and Dory snapshot."""
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Set CUDA_VISIBLE_DEVICES='' for --dry-run")
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(WD_CSD_ENGINE_DIR))
    import fused_wd_csd_decode     # noqa: F401
    import fused_wd_csd_decode_v2  # noqa: F401
    import fused_wd_csd_decode_v3  # noqa: F401
    import wd_csd_calibrator       # noqa: F401
    dory_snap = find_dory_snapshot()
    summary = {
        "mode": "dry_run_cpu_only",
        "engine": args.engine,
        "use_box": bool(args.use_box) if args.engine in ("v2", "v3") else True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "lengths": args.lengths,
        "cluster_size": args.cluster_size,
        "split_k": args.split_k,
        "max_splits": args.max_splits,
        "chunk_c": args.chunk_c,
        "margin": args.margin,
        "sigma": args.sigma,
        "dory_l5_enabled": bool(args.dory_l5),
        "dory_n": args.dory_n,
        "dory_sigma": args.dory_sigma,
        "dory_snapshot_found": dory_snap is not None,
        "dory_snapshot_id": dory_snap.name if dory_snap is not None else None,
        "results_json_basename": Path(args.results_json).name,
        "nvml_cadence_hz": 100,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-live-gpu", action="store_true", help="execute guarded live RTX 3080 benchmark")
    mode.add_argument("--dry-run", action="store_true", help="CPU-only zero-GPU config & import validation")
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 32768, 65536, 131072])
    parser.add_argument("--cluster-size", type=int, choices=(32, 64), default=32)
    parser.add_argument("--split-k", type=int, choices=(1, 2, 4, 8, 16), default=8)
    parser.add_argument("--per-token", action="store_true", help="use per-token INT8 scales")
    parser.add_argument("--margin", type=float, default=20.0)
    parser.add_argument("--sigma", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=6324)
    parser.add_argument("--dory-l5", action="store_true", help="run real Dory-2.0-4B-BF16 L5 calibrated arm")
    parser.add_argument("--dory-n", type=int, default=8192, help="sequence length for --dory-l5 arm")
    parser.add_argument("--dory-sigma", type=float, default=33.0, help="logit scale sigma for --dory-l5 arm")
    parser.add_argument("--engine", choices=("v1", "v2", "v3"), default="v3",
                        help="decode kernel engine (default: v3 adaptive per-head split-K)")
    parser.add_argument("--max-splits", type=int, choices=(8, 16, 32, 64), default=64,
                        help="v3 maximum per-head adaptive splits")
    parser.add_argument("--chunk-c", type=int, choices=(4, 8, 16, 32, 64), default=16,
                        help="v3 target active clusters per split CTA")
    parser.add_argument("--use-box", action="store_true",
                        help="enable BF16 box bound in v2/v3 (default: ball-only, 15.8x less screen DRAM vs v1)")
    parser.add_argument("--results-json", type=str, default=str(HERE / "GPU_BENCH_RESULTS.json"),
                        help="path to flush structured benchmark JSON before CUDA teardown")
    args = parser.parse_args()
    require(all(2048 <= n <= 131072 for n in args.lengths), "N outside [2048, 131072]")
    require(2048 <= args.dory_n <= 131072, "dory_n outside [2048, 131072]")
    require(2**-20 * math.sqrt(D) <= args.sigma <= 64 and 0 < args.margin <= 100, "invalid sigma or margin")
    require(2**-20 * math.sqrt(D) <= args.dory_sigma <= 64, "invalid dory_sigma")

    if args.dry_run:
        return run_dry_run(args)

    check_guard()

    # Fork before loading CUDA, NVML or numerical libraries. An allocator flush
    # alone cannot demonstrate that the driver released the CUDA context.
    pid = os.fork()
    if pid == 0:
        return worker(args)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)  # the guard signals the whole process group
    _, status = os.waitpid(pid, 0)
    with NVML() as nvml:
        deadline = time.monotonic() + 10
        used = nvml.used()
        while used >= LIMIT_MIB and time.monotonic() < deadline:
            time.sleep(0.1)
            used = nvml.used()
        print(f"EXIT_VRAM_MIB={used:.6f}", flush=True)
        require(used < LIMIT_MIB, "post-teardown VRAM must be strictly below 50 MiB")
    rc = os.waitstatus_to_exitcode(status)
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    raise SystemExit(main())
