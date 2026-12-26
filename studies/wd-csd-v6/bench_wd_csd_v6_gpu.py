#!/usr/bin/env python3
r"""Staged RTX 3080 (sm_86) head-to-head benchmark for WD-CSD v6 (`264 B/cluster`
Hybrid Ball + Asymmetric INT8 DC-Box + ExactPivot) vs Dense BF16 Flash AND WD-CSD v5.1.

DO NOT RUN LIVE GPU WITHOUT AN EXCLUSIVE IDLE GPU SLOT.
CPU dry-run check:
    CUDA_VISIBLE_DEVICES="" python3 -I -B bench_wd_csd_v6_gpu.py --dry-run

Live command (single 8 GiB sm_86 GPU):
    CUDA_VISIBLE_DEVICES=0 FLA_TILELANG=0 TRITON_INTERPRET=0 TRITON_DEFAULT_FP_FUSION=0 \\
      python3 -I -B bench_wd_csd_v6_gpu.py --run-live-gpu

Enforces:
  - 6 head-to-head regimes: 8K/32K/128K isotropic, 128K anisotropic outlier, 128K one-sided
    skewed, and real cached Dory 2.0 4B L5 NoPE (8K), comparing Dense BF16 Flash, WD-CSD v5.1,
    and WD-CSD v6 (Mode A + Mode B, BF16 + INT8K/INT4V) on identical tensors in one session.
  - Fail-closed 0-violation FP64 exact audit on every arm (head-chunked to stay < 1.5 GiB @ 128K),
    CUDA Graph bit-exact parity vs eager vs audited output.
  - Reports BOTH per-stage standalone 1-kernel CUDA Graph timings (`screen_graph_us`,
    `compact_graph_us`, `gather_graph_us`, `reduce_graph_us`, `stage_graph_sum_us`) AND
    explicitly labeled eager-inclusive stage timings (`screen_eager_us`, ...,
    `eager_stage_sum_us`) alongside `end_to_end_graph_us`.
  - Strict nvmlDeviceGetMemoryInfo_v2 (< 50 MiB pre-check & forked EXIT_VRAM_MIB < 50),
    100 Hz deadline-anchored NVML power telemetry (>= 95 Hz periodic, >= 95% hit rate, 0 fails),
    symlink-safe tempfile.mkstemp atomic JSON publish confined to relative --results-json.

Zero bare asserts.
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
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
V5_1_DIR = HERE
WD_CSD_ENGINE_DIR = HERE
HQ, HKV, D = 32, 8, 128
MIB = 1 << 20
LIMIT_MIB = 50
TARGET_NVML_HZ = 100.0
MIN_NVML_HZ = 95.0
MIN_DEADLINE_HIT_RATE = 0.95
MIN_NVML_WINDOW_S = 1.9
DORY_SNAPSHOT = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
DORY_MODEL_DIR = "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots"
DORY_SHARD = "model-00001-of-00002.safetensors"


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"BENCH_V6_FAIL: {msg}")


def resolve_results_path(raw: str, *, base_dir: Path | None = None) -> Path:
    """Confine results JSON to a non-symlink relative path strictly inside base_dir."""
    root = HERE if base_dir is None else base_dir.resolve()
    p = Path(raw)
    require(not p.is_absolute(), f"--results-json must be relative (got absolute): {raw}")
    require(".." not in p.parts and len(p.parts) >= 1, f"invalid relative --results-json: {raw}")
    cur = root
    for part in p.parts:
        cur = cur / part
        require(not cur.is_symlink(), f"symlink not allowed in results path: {raw}")
    resolved = (root / p).resolve()
    require(resolved == root or root in resolved.parents, "results path escaped benchmark dir")
    return resolved


def check_guard() -> None:
    env = os.environ
    for key, expected in (
        ("CUDA_VISIBLE_DEVICES", "0"),
        ("FLA_TILELANG", "0"),
    ):
        require(env.get(key) == expected, f"require {key}={expected}")
    require(env.get("TRITON_INTERPRET", "0") == "0", "disable TRITON_INTERPRET for live timing")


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
    """Strict NVML v2 telemetry (excludes NVIDIA driver-reserved pool)."""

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
            require(count.value == 1, "single physical GPU required")
            self.checked("nvmlDeviceGetHandleByIndex_v2", ct.c_uint(0), ct.byref(self.device))
            return self
        except BaseException:
            self.checked("nvmlShutdown")
            raise

    def __exit__(self, *_):
        self.checked("nvmlShutdown")

    def used(self) -> float:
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


def energy(torch, nvml, fn, latency_us: float) -> dict:
    """Fail-closed deadline-anchored 100 Hz NVML power telemetry (periodic Hz excl. bookends)."""
    torch.cuda.synchronize()
    e0 = nvml.energy_mj()
    p0 = nvml.power_mw()
    require(p0 is not None, "NVML power telemetry unavailable (fail-closed)")

    samples: list[tuple[float, int]] = []
    failed_reads = [0]
    missed_deadlines = [0]
    stop_evt = threading.Event()
    period_s = 1.0 / TARGET_NVML_HZ
    start = time.monotonic()
    samples.append((start, int(p0)))

    def sampler():
        tick = 1
        while not stop_evt.is_set():
            sched_t = start + tick * period_s
            wait_s = sched_t - time.monotonic()
            if wait_s > 0.0:
                stop_evt.wait(wait_s)
            if stop_evt.is_set():
                break
            now = time.monotonic()
            if now - sched_t > period_s:
                missed_deadlines[0] += int((now - sched_t) // period_s)
            pw = nvml.power_mw()
            if pw is None:
                failed_reads[0] += 1
            else:
                samples.append((now, int(pw)))
            tick = max(tick + 1, int((now - start) // period_s) + 1)

    t_sampler = threading.Thread(target=sampler, name="nvml_100hz_anchored", daemon=True)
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
    require(p_end is not None, "NVML end power sample missing (fail-closed)")
    samples.append((end, int(p_end)))
    e1 = nvml.energy_mj()

    window_s = max(1e-9, end - start)
    periodic_samples = max(0, len(samples) - 2)
    measured_hz = periodic_samples / window_s
    expected_ticks = max(1, int(window_s * TARGET_NVML_HZ))
    hit_rate = max(0.0, 1.0 - (missed_deadlines[0] / float(expected_ticks)))
    require(failed_reads[0] == 0, f"NVML failed {failed_reads[0]} reads (fail-closed)")
    require(window_s >= MIN_NVML_WINDOW_S, f"NVML window too short: {window_s:.3f}s")
    require(measured_hz >= MIN_NVML_HZ and hit_rate >= MIN_DEADLINE_HIT_RATE,
            f"NVML 100 Hz cadence degraded: {measured_hz:.2f} Hz (hit_rate={hit_rate:.3f})")

    integrated = sum(0.5 * (w0 + w1) * max(0.0, t1 - t0)
                     for (t0, w0), (t1, w1) in zip(samples[:-1], samples[1:]))
    if e0 is not None and e1 is not None and e1 > e0:
        source, mj = "nvml_counter", float(e1 - e0)
    else:
        require(integrated > 0.0, "NVML integrated power energy non-positive")
        source, mj = "nvml_power_integrated", float(integrated)
    return {
        "energy_source": source,
        "mJ_per_decode": mj / calls,
        "mean_W": mj / (1000.0 * window_s),
        "energy_window_s": window_s,
        "energy_decodes": calls,
        "nvml_samples": len(samples),
        "nvml_periodic_samples": periodic_samples,
        "nvml_failed_reads": failed_reads[0],
        "nvml_missed_deadlines": missed_deadlines[0],
        "nvml_deadline_hit_rate": round(hit_rate, 4),
        "nvml_measured_hz": round(measured_hz, 2),
    }


def measure(torch, nvml, fn, *, with_energy: bool = True) -> dict:
    deadline = time.monotonic() + 0.18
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
        times.append(begin.elapsed_time(end) * 1000.0 / 10.0)
    median = statistics.median(times)
    require(math.isfinite(median) and median > 0.0, "invalid event duration")
    res = {"median_us": round(median, 3), "min_us": round(min(times), 3), "max_us": round(max(times), 3)}
    if with_energy:
        res.update(energy(torch, nvml, fn, median))
    return res


def find_dory_snapshot() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hubs = (
        Path.home() / ".cache" / "huggingface" / "hub",
        Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))),
    )
    for hub in dict.fromkeys(hubs):
        root = hub / DORY_MODEL_DIR
        for snapshot in (root / DORY_SNAPSHOT, *sorted(root.glob("*"))):
            if all(os.access(snapshot / f, os.R_OK) for f in ("config.json", DORY_SHARD)):
                return snapshot
    return None


def inputs_isotropic_passkey(torch, n: int, block: int, seed: int):
    """Exact match to bench_wd_csd_v5_1_gpu.py inputs_synthetic_passkey."""
    group = HQ // HKV
    gen = torch.Generator(device="cuda").manual_seed(seed)
    noise = lambda rows: torch.randn((rows, D), generator=gen, device="cuda")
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
        queries = rho * topics[chosen] + (1.0 - rho.square()).sqrt() * noise(group)
        q[0, group * head:group * (head + 1)] = queries * gain
        keys = topics.repeat_interleave(block, dim=0)[:n].add_(noise(n), alpha=0.12).mul_(gain)
        k[0, head] = keys
        v[0, head] = noise(n).mul_(0.9).add_(keys, alpha=0.4).tanh_()
    return q, k, v


def inputs_anisotropic_outlier(torch, n: int, block: int, seed: int):
    """4 high-variance outlier channels (22x residual) + 124 content channels."""
    group = HQ // HKV
    gen = torch.Generator(device="cuda").manual_seed(seed)
    noise = lambda rows: torch.randn((rows, D), generator=gen, device="cuda")
    k = torch.empty((1, HKV, n, D), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    q = torch.empty((1, HQ, D), device="cuda", dtype=torch.bfloat16)
    c = (n + block - 1) // block
    gain = torch.linspace(1.2, 0.7, D, device="cuda")
    q_mask = torch.ones((1, D), device="cuda")
    q_mask[:, :4] = 0.05
    rho = torch.linspace(0.55, 0.72, group, device="cuda")[:, None]
    for head in range(HKV):
        topics = noise(c)
        chosen = torch.randint(c, (group,), device="cuda", generator=gen)
        queries = (rho * topics[chosen] + (1.0 - rho.square()).sqrt() * noise(group)) * gain * q_mask
        q[0, group * head:group * (head + 1)] = queries
        n_res = noise(n) * 0.12
        n_res[:, :4] *= 22.0
        keys = (topics.repeat_interleave(block, dim=0)[:n] + n_res) * gain
        k[0, head] = keys
        v[0, head] = noise(n).mul_(0.9).add_(keys, alpha=0.2).tanh_()
    return q, k, v


def inputs_onesided_skewed(torch, n: int, block: int, seed: int):
    """One-sided positive outlier spike on 1 token/cluster across 8 channels; negative query on those channels."""
    group = HQ // HKV
    gen = torch.Generator(device="cuda").manual_seed(seed)
    noise = lambda rows: torch.randn((rows, D), generator=gen, device="cuda")
    k = torch.empty((1, HKV, n, D), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    q = torch.empty((1, HQ, D), device="cuda", dtype=torch.bfloat16)
    c = (n + block - 1) // block
    rho = torch.linspace(0.58, 0.75, group, device="cuda")[:, None]
    for head in range(HKV):
        topics = noise(c)
        chosen = torch.randint(c, (group,), device="cuda", generator=gen)
        queries = rho * topics[chosen] + (1.0 - rho.square()).sqrt() * noise(group)
        queries[:, :8] = -queries[:, :8].abs()
        q[0, group * head:group * (head + 1)] = queries
        keys = topics.repeat_interleave(block, dim=0)[:n] + noise(n) * 0.12
        spikes = torch.randn((c, 8), generator=gen, device="cuda").abs() * 3.2
        keys[0:c * block:block, :8] += spikes[: (n + block - 1) // block]
        k[0, head] = keys
        v[0, head] = noise(n).mul_(0.9).add_(keys, alpha=0.2).tanh_()
    return q, k, v


def inputs_dory_l5(torch, v5_1_api, n: int, block: int, seed: int):
    """Exact match to bench_wd_csd_v5_1_gpu.py inputs_dory_l5 (real cached Dory-2.0-4B L5 NoPE)."""
    from safetensors import safe_open
    sys.path.insert(0, str(WD_CSD_ENGINE_DIR))
    from wd_csd_calibrator import compute_kubo_ando_congruence

    snapshot = find_dory_snapshot()
    require(snapshot is not None, "Cached Dory-2.0-4B-BF16 L5 snapshot not found")
    cfg = json.loads((snapshot / "config.json").read_text())
    hq, hkv = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
    require(cfg["layer_types"][5] == "full_attention" and (hq, hkv, int(cfg["head_dim"])) == (24, 8, D),
            "unexpected Dory checkpoint layout")
    c = (n + block - 1) // block
    with safe_open(str(snapshot / DORY_SHARD), framework="pt", device="cpu") as f:
        emb_pool = f.get_slice("model.embed_tokens.weight")[1024:1024 + max(64, c) + 256]
        norm = f.get_tensor("model.layers.5.norm.weight")
        wq = f.get_tensor("model.layers.5.mixer.q_proj.weight")
        wk = f.get_tensor("model.layers.5.mixer.k_proj.weight")
        wv = f.get_tensor("model.layers.5.mixer.v_proj.weight")
    xf = emb_pool.float()
    x_normed = (xf * torch.rsqrt(xf.square().mean(-1, True) + cfg["rms_norm_eps"])).bfloat16().float() * norm.float()
    protos = x_normed[:c]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    res_std = float(protos.std().item()) * 0.06
    x_seq = protos.repeat_interleave(block, dim=0)[:n] + torch.randn((n, protos.shape[1]), generator=gen) * res_std
    q_x = protos[c // 3] + torch.randn((protos.shape[1],), generator=gen) * res_std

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
    q_fold = torch.empty((1, hq, D), dtype=torch.bfloat16)
    k_fold = torch.empty((1, hkv, n, D), dtype=torch.bfloat16)
    for h in range(hkv):
        rows = slice(h * group, (h + 1) * group)
        fq, fk = v5_1_api.fold_nope(
            wq.view(hq, D, -1)[rows], wk.view(hkv, D, -1)[h:h + 1],
            cong.L_q[h:h + 1], cong.L_k_inv[h:h + 1],
        )
        q_fold[0, rows] = (fq.float() @ q_x).bfloat16()
        k_fold[0, h] = (x_seq @ fk[0].float().T).bfloat16()
    v_fold = (x_seq @ wv.float().T).view(n, hkv, D).transpose(0, 1).unsqueeze(0).bfloat16().contiguous()
    del emb_pool, norm, wq, wk, wv, xf, x_normed, protos, x_seq, x_cal, qc, kc, resid
    gc.collect()
    return q_fold.to("cuda"), k_fold.to("cuda"), v_fold.to("cuda"), {
        "dory_snapshot": snapshot.name,
        "dory_inv_res_op2_max": float(cong.inv_res_op2_fp64.max().item()),
        "dory_cond_L_max": round(float(cong.cond_L.max().item()), 3),
    }


def _dequant_kv_head_generic(torch, k, v, ks, vs, vz, mode: int, n: int, bc: int, kv_h: int):
    if mode == 0:
        return k[0, kv_h].to(torch.float64), v[0, kv_h].to(torch.float64)
    ks_tok = ks[0, kv_h].repeat_interleave(bc)[:n, None].to(torch.float64)
    k_eff = k[0, kv_h].to(torch.float64) * ks_tok
    vs_tok = vs[0, kv_h].repeat_interleave(bc)[:n, None].to(torch.float64)
    if mode == 1:
        v_eff = v[0, kv_h].to(torch.float64) * vs_tok
    else:
        vz_tok = vz[0, kv_h].repeat_interleave(bc)[:n, None].to(torch.float64)
        vp = v[0, kv_h]
        lo = (vp & 15).to(torch.float64) * vs_tok + vz_tok
        hi = ((vp >> 4) & 15).to(torch.float64) * vs_tok + vz_tok
        v_eff = torch.cat([lo, hi], dim=-1)
    return k_eff, v_eff


def _audit_head_chunked_fp64(
    torch, q, k_orig, v_orig,
    k_st_all, v_st_all, ks_all, vs_all, vz_all, mode: int, bc: int,
    out, ub_t, lb_t, counts_t, ids_t,
    scale: float, margin: float, tag: str,
) -> dict:
    """Memory-safe head-chunked exact FP64 audit (< 1.5 GiB even at N=131,072), 0 mass slack."""
    _, hq, _ = q.shape
    hkv, n = int(k_orig.shape[1]), int(k_orig.shape[2])
    c = (n + bc - 1) // bc
    group = hq // hkv
    ub = ub_t.view(hq, c).to(torch.float64)
    lb = lb_t.view(hq, c).to(torch.float64)
    counts = counts_t.view(hq)
    ids = ids_t.view(hq, c)

    score_viol = 0
    mass_viol = 0
    kept_viol = 0
    orig_viol = 0
    max_pruned_mass = 0.0
    max_kept_err = 0.0
    max_orig_err = 0.0
    min_slack = float("inf")
    mass_budget = min(1.0, float(n) * math.exp(-float(margin)))
    union_total = 0

    for kv_h in range(hkv):
        k_st, v_st = _dequant_kv_head_generic(torch, k_st_all, v_st_all, ks_all, vs_all, vz_all, mode, n, bc, kv_h)
        k_or = k_orig[0, kv_h].to(torch.float64)
        v_or = v_orig[0, kv_h].to(torch.float64)
        kv_union_mask = torch.zeros((c,), dtype=torch.bool, device=q.device)
        v_st_max = float(v_st.abs().max().item())
        dk_max = float((k_st - k_or).abs().max().item())
        dv_max = float((v_st - v_or).abs().max().item())

        for g_i in range(group):
            h = kv_h * group + g_i
            qh = q[0, h].to(torch.float64)
            sc_st = (k_st @ qh) * float(scale)
            if n == c * bc:
                sc_blk = sc_st.view(c, bc)
                c_max = sc_blk.max(dim=1).values
                c_min = sc_blk.min(dim=1).values
            else:
                pad_n = c * bc - n
                sc_pad_hi = torch.cat([sc_st, torch.full((pad_n,), float("-inf"), dtype=torch.float64, device=q.device)]).view(c, bc)
                sc_pad_lo = torch.cat([sc_st, torch.full((pad_n,), float("inf"), dtype=torch.float64, device=q.device)]).view(c, bc)
                c_max = sc_pad_hi.max(dim=1).values
                c_min = sc_pad_lo.min(dim=1).values
            sl_hi = ub[h] - c_max
            sl_lo = c_min - lb[h]
            min_h = float(torch.minimum(sl_hi, sl_lo).min().item())
            min_slack = min(min_slack, min_h)
            if not (math.isfinite(min_h) and min_h >= 0.0):
                score_viol += 1

            cnt = int(counts[h].item())
            kept_c = ids[h, :cnt].to(torch.long)
            c_mask = torch.zeros((c,), dtype=torch.bool, device=q.device)
            if cnt > 0:
                c_mask[kept_c] = True
                kv_union_mask |= c_mask
            tok_mask = c_mask.repeat_interleave(bc)[:n]
            p_st = torch.softmax(sc_st, dim=0)
            pruned_mass = float(p_st[~tok_mask].sum().item())
            max_pruned_mass = max(max_pruned_mass, pruned_mass)
            if not (math.isfinite(pruned_mass) and pruned_mass <= mass_budget):
                mass_viol += 1

            sc_kept = sc_st.masked_fill(~tok_mask, float("-inf"))
            ref_kept = torch.softmax(sc_kept, dim=0) @ v_st
            k_err = float((out[0, h].to(torch.float64) - ref_kept).abs().max().item())
            max_kept_err = max(max_kept_err, k_err)
            kept_tol = 1.0e-3 * (1.0 + v_st_max)
            if not (math.isfinite(k_err) and k_err <= kept_tol):
                kept_viol += 1

            sc_or = (k_or @ qh) * float(scale)
            ref_or = torch.softmax(sc_or, dim=0) @ v_or
            o_err = float((out[0, h].to(torch.float64) - ref_or).abs().max().item())
            max_orig_err = max(max_orig_err, o_err)
            q_l1 = float(qh.abs().sum().item())
            score_q_pert = dk_max * q_l1 * float(scale)
            v_or_max = float(v_or.abs().max().item())
            prune_b = 2.0 * v_st_max * pruned_mass / max(1.0 - pruned_mass, 1e-9)
            quant_b = dv_max + min(2.0 * v_or_max, 2.0 * v_or_max * score_q_pert)
            orig_tol = prune_b + quant_b + kept_tol
            if not (math.isfinite(o_err) and o_err <= orig_tol):
                orig_viol += 1
        union_total += int(kv_union_mask.sum().item())

    total_viol = score_viol + mass_viol + kept_viol + orig_viol
    require(total_viol == 0,
            f"{tag} audit violations: score={score_viol} mass={mass_viol} kept={kept_viol} orig={orig_viol}")
    p_frac = float(counts.sum().item()) / float(hq * c)
    p_u_frac = float(union_total) / float(hkv * c)
    return {
        "clusters_pruned_fraction": round(1.0 - p_frac, 5),
        "active_clusters_total": int(counts.sum().item()),
        "union_clusters_total": int(union_total),
        "gp_active_fraction": round(group * p_frac, 5),
        "union_active_fraction": round(p_u_frac, 5),
        "total_clusters": int(c),
        "min_interval_slack": float(f"{min_slack:.4e}"),
        "max_pruned_mass": float(f"{max_pruned_mass:.4e}"),
        "mass_budget": float(f"{mass_budget:.4e}"),
        "linf_vs_stored_kept_fp64": float(f"{max_kept_err:.4e}"),
        "linf_vs_orig_dense_fp64": float(f"{max_orig_err:.4e}"),
        "score_interval_violations": score_viol,
        "mass_budget_violations": mass_viol,
        "stored_kept_violations": kept_viol,
        "end_to_end_bound_violations": orig_viol,
        "total_certificate_violations": total_viol,
    }


def audit_v6_head_chunked_fp64(torch, q, k_orig, v_orig, idx, out, info, scale: float, margin: float) -> dict:
    require(int(info["poison"].sum().item()) == 0, "unexpected poison flag in v6 audit")
    return _audit_head_chunked_fp64(
        torch, q, k_orig, v_orig,
        idx.k, idx.v, idx.ks, idx.vs, idx.vz, idx.mode, idx.block,
        out, info["ub"], info["lb"], info["counts"], info["ids"],
        scale, margin, "v6",
    )


def audit_v5_1_head_chunked_fp64(torch, q, k_orig, v_orig, idx5, out5, sel5, scale: float, margin: float) -> dict:
    return _audit_head_chunked_fp64(
        torch, q, k_orig, v_orig,
        idx5.k, idx5.v, idx5.k_scale, idx5.v_scale, idx5.v_zero, idx5.mode, idx5.cluster_size,
        out5, sel5.ub, sel5.lb, sel5.active_count, sel5.active_ids,
        scale, margin, "v5_1",
    )


def flush_results_atomic(out_path: Path, records: list[dict]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    require(not out_path.is_symlink(), f"refusing to replace symlink: {out_path.name}")
    payload = json.dumps({"records": records}, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".wd_csd_v6_", suffix=".json.tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        require(not out_path.is_symlink(), f"refusing to replace symlink: {out_path.name}")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def worker(args, write_fd: int) -> int:
    records: list[dict] = []

    def emit(**fields):
        records.append(fields)
        print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)

    with NVML() as nvml:
        require(nvml.used() < LIMIT_MIB, "GPU memory already in use")
        os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"
        import torch
        import triton
        from packaging.version import Version
        from torch.nn.attention import SDPBackend, sdpa_kernel
        require(Version(triton.__version__) >= Version("3.7.1"), "need Triton >= 3.7.1")
        sys.path.insert(0, str(HERE))
        sys.path.insert(0, str(V5_1_DIR))
        import wd_csd_v6_triton as v6
        import wd_csd_v5_1_triton as v5_1

        torch.cuda.set_device(0)
        _init = torch.empty((1,), device="cuda", dtype=torch.float32)
        del _init
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        prop = torch.cuda.get_device_properties(0)
        require((prop.major, prop.minor) == (8, 6) and "3080" in prop.name
                and 7500 <= prop.total_memory / MIB <= 8300, f"unexpected target {prop}")
        emit(
            device=prop.name, torch=torch.__version__, triton=triton.__version__,
            engine="v6_hybrid_ball_dcbox_exactpivot_264B_vs_v5_1",
            baseline_sdp_backend="FLASH_ATTENTION_ONLY",
            stage_timing_schema="per_stage_1kernel_cudagraph_AND_eager_inclusive",
            nvml_target_hz=TARGET_NVML_HZ,
            nvml_min_enforced_hz=MIN_NVML_HZ,
            nvml_min_deadline_hit_rate=MIN_DEADLINE_HIT_RATE,
            **vars(args),
        )

        def run_suite(label: str, n: int, q, k, v, sigma_val: float, extra_meta: dict | None = None):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            scale = struct.unpack("f", struct.pack("f", sigma_val / math.sqrt(D)))[0]
            q4 = q.unsqueeze(2)
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                def dense_fn():
                    return torch.nn.functional.scaled_dot_product_attention(
                        q4, k, v, enable_gqa=True, scale=scale
                    ).squeeze(2)
                base_out = dense_fn()
                require(bool(torch.isfinite(base_out).all()), "non-finite FlashAttention output")
                dense_t = measure(torch, nvml, dense_fn, with_energy=True)
            flash_bytes = float(k.numel() * k.element_size() + v.numel() * v.element_size())
            flash_eff_gbs = (flash_bytes / 1e9) / (dense_t["median_us"] / 1e6)
            emit(suite=label, n=n, arm="dense_bf16_flash_only",
                 end_to_end_graph_us=dense_t["median_us"],
                 flash_eff_gbs=round(flash_eff_gbs, 2), **dense_t)

            c_val = (n + args.cluster_size - 1) // args.cluster_size
            resolved_chunk = v6._default_chunk_c(c_val) if args.chunk_c == 0 else args.chunk_c
            v5_1_lat: dict[tuple[str, str], float] = {}

            # --- Part 1: WD-CSD v5.1 Head-to-Head Baseline (identical tensors!) ---
            for kv_kind in ("bf16", "int8k_int4v"):
                if kv_kind == "bf16":
                    idx5 = v5_1.build_index(k, v, cluster_size=args.cluster_size, use_box=False, k_orig=k, v_orig=v)
                    bpt = 4 * D
                else:
                    sk, sv, ks, vs, vz, qcert = v5_1.quantize_kv_int8k_int4v(k, v, cluster_size=args.cluster_size)
                    idx5 = v5_1.build_index(sk, sv, cluster_size=args.cluster_size, use_box=False,
                                            k_scale=ks, v_scale=vs, v_zero=vz, quant_cert=qcert)
                    bpt = int(1.5 * D)
                ws5 = v5_1.make_workspace(q, idx5, max_splits=args.max_splits)
                for mean_anc, mode_tag in ((False, "modeA"), (True, "modeB")):
                    arm = f"v5_1_{mode_tag}_{kv_kind}"
                    out5_aud, sel5 = v5_1.decode(
                        q, idx5, scale=scale, margin=args.margin,
                        max_splits=args.max_splits, chunk_c=resolved_chunk,
                        mean_anchor=mean_anc, return_selection=True, workspace=ws5,
                    )
                    require(bool(torch.isfinite(out5_aud).all()), f"non-finite output in {arm}")
                    metrics5 = audit_v5_1_head_chunked_fp64(torch, q, k, v, idx5, out5_aud, sel5, scale, args.margin)
                    b5 = v5_1.bind_decode(
                        q, idx5, scale=scale, margin=args.margin,
                        max_splits=args.max_splits, chunk_c=resolved_chunk,
                        mean_anchor=mean_anc, workspace=ws5,
                    )
                    out5_eg = b5.run().clone()
                    require(torch.equal(out5_eg, out5_aud), f"v5.1 eager mismatch in {arm}")
                    cg5 = b5.capture_cuda_graph(warmup=3)
                    out5_gr = cg5.replay().clone()
                    torch.cuda.synchronize()
                    require(torch.equal(out5_gr, out5_aud), f"v5.1 graph mismatch in {arm}")
                    g5_t = measure(torch, nvml, cg5.replay, with_energy=True)
                    v5_1_lat[(mode_tag, kv_kind)] = g5_t["median_us"]
                    rec5 = {
                        "suite": label, "n": n, "arm": arm, "engine": "v5_1",
                        "metadata_bytes_per_cluster": 260,
                        "anchor_mode": mode_tag, "kv_kind": kv_kind,
                        "end_to_end_graph_us": g5_t["median_us"],
                        **metrics5,
                        "speedup_vs_bf16_flash": round(dense_t["median_us"] / g5_t["median_us"], 3),
                        "cuda_graph_bit_exact": True,
                        **g5_t,
                    }
                    if extra_meta:
                        rec5.update(extra_meta)
                    emit(**rec5)
                    del cg5, b5, out5_aud, out5_eg, out5_gr, sel5
                del idx5, ws5

            # --- Part 2: WD-CSD v6 (`264 B/cluster` Hybrid Ball+DC-Box + ExactPivot) ---
            for kv_kind in ("bf16", "int8k_int4v"):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                idx6 = v6.build_v6_index(k, v, block=args.cluster_size, mode=kv_kind)
                ws6_aud = v6.make_v6_workspace(q, idx6, max_splits=args.max_splits, audit=True)
                ws6_run = v6.make_v6_workspace(q, idx6, max_splits=args.max_splits, audit=False)
                torch.cuda.synchronize()
                prep_ms = round(1000.0 * (time.perf_counter() - t0), 3)
                bpt = (4 * D) if kv_kind == "bf16" else int(1.5 * D)

                for ep, mode_tag in ((False, "modeA"), (True, "modeB")):
                    arm = f"v6_{mode_tag}_{kv_kind}"
                    out6_aud, info6 = v6.decode_v6(
                        q, idx6, scale=scale, margin=args.margin,
                        exact_pivot=ep, audit=True, max_splits=args.max_splits,
                        chunk_c=resolved_chunk, workspace=ws6_aud,
                    )
                    require(bool(torch.isfinite(out6_aud).all()), f"non-finite output in {arm}")
                    metrics6 = audit_v6_head_chunked_fp64(torch, q, k, v, idx6, out6_aud, info6, scale, args.margin)

                    b6 = v6.bind_v6_decode(
                        q, idx6, scale=scale, margin=args.margin,
                        exact_pivot=ep, audit=False, max_splits=args.max_splits,
                        chunk_c=resolved_chunk, workspace=ws6_run,
                    )
                    out6_eg = b6.run().clone()
                    require(torch.equal(out6_eg, out6_aud), f"v6 eager vs audit mismatch in {arm}")
                    cg6 = b6.capture_cuda_graph(warmup=3)
                    out6_gr = cg6.replay().clone()
                    torch.cuda.synchronize()
                    require(torch.equal(out6_gr, out6_aud), f"v6 CUDA Graph vs audit mismatch in {arm}")

                    g6_t = measure(torch, nvml, cg6.replay, with_energy=True)
                    e6_t = measure(torch, nvml, b6.run, with_energy=False)

                    # Measure BOTH per-stage 1-kernel CUDA Graphs (zero host launch gap)
                    # AND explicitly labeled eager-inclusive stage events.
                    sg6 = b6.capture_stage_graphs(warmup=2)
                    scr_g = measure(torch, nvml, sg6.g_screen.replay, with_energy=False)["median_us"]
                    cmp_g = measure(torch, nvml, sg6.g_compact.replay, with_energy=False)["median_us"]
                    gth_g = measure(torch, nvml, sg6.g_gather.replay, with_energy=False)["median_us"]
                    red_g = measure(torch, nvml, sg6.g_reduce.replay, with_energy=False)["median_us"]

                    ev_box: dict = {}
                    st_scr, st_cmp, st_gth, st_red = [], [], [], []
                    for _ in range(11):
                        b6.run(stage_events=ev_box)
                        evs = ev_box["events"]
                        evs[4].synchronize()
                        st_scr.append(evs[0].elapsed_time(evs[1]) * 1000.0)
                        st_cmp.append(evs[1].elapsed_time(evs[2]) * 1000.0)
                        st_gth.append(evs[2].elapsed_time(evs[3]) * 1000.0)
                        st_red.append(evs[3].elapsed_time(evs[4]) * 1000.0)
                    scr_e = round(statistics.median(st_scr), 3)
                    cmp_e = round(statistics.median(st_cmp), 3)
                    gth_e = round(statistics.median(st_gth), 3)
                    red_e = round(statistics.median(st_red), 3)

                    logical_bytes = float(metrics6["active_clusters_total"] * args.cluster_size * bpt)
                    gather_eff_gbs = (logical_bytes / 1e9) / max(1e-9, gth_g / 1e6)
                    v51_us = v5_1_lat[(mode_tag, kv_kind)]

                    rec6 = {
                        "suite": label, "n": n, "arm": arm, "engine": "v6",
                        "metadata_bytes_per_cluster": 264,
                        "anchor_mode": mode_tag, "exact_pivot": ep, "kv_kind": kv_kind,
                        "chunk_c_used": resolved_chunk, "build_ms": prep_ms,
                        **metrics6, **g6_t,
                        "end_to_end_graph_us": g6_t["median_us"],
                        "eager_median_us": e6_t["median_us"],
                        "stage_graph_us": {
                            "screen_graph_us": scr_g,
                            "compact_graph_us": cmp_g,
                            "gather_graph_us": gth_g,
                            "reduce_graph_us": red_g,
                            "stage_graph_sum_us": round(scr_g + cmp_g + gth_g + red_g, 3),
                        },
                        "eager_inclusive_us": {
                            "screen_eager_us": scr_e,
                            "compact_eager_us": cmp_e,
                            "gather_eager_us": gth_e,
                            "reduce_eager_us": red_e,
                            "eager_stage_sum_us": round(scr_e + cmp_e + gth_e + red_e, 3),
                        },
                        "gather_eff_gbs": round(gather_eff_gbs, 2),
                        "flash_eff_gbs": round(flash_eff_gbs, 2),
                        "speedup_vs_bf16_flash": round(dense_t["median_us"] / g6_t["median_us"], 3),
                        "speedup_vs_v5_1_same_arm": round(v51_us / g6_t["median_us"], 3),
                        "cuda_graph_bit_exact": True,
                    }
                    if extra_meta:
                        rec6.update(extra_meta)
                    emit(**rec6)
                    del sg6, cg6, b6, out6_aud, out6_eg, out6_gr, info6
                del idx6, ws6_aud, ws6_run

            emit(suite=label, n=n,
                 peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / MIB, 2),
                 peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / MIB, 2))
            del base_out

        with torch.no_grad():
            for n in args.lengths:
                q, k, v = inputs_isotropic_passkey(torch, n, args.cluster_size, args.seed + n)
                run_suite("isotropic_passkey", n, q, k, v, args.sigma)
                del q, k, v
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            if args.anisotropic_128k:
                q, k, v = inputs_anisotropic_outlier(torch, 131072, args.cluster_size, args.seed + 201)
                run_suite("anisotropic_outlier_128k", 131072, q, k, v, args.sigma)
                del q, k, v
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            if args.skewed_128k:
                q, k, v = inputs_onesided_skewed(torch, 131072, args.cluster_size, args.seed + 301)
                run_suite("onesided_skewed_128k", 131072, q, k, v, args.sigma)
                del q, k, v
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            if args.dory_l5:
                qd, kd, vd, d_meta = inputs_dory_l5(torch, v5_1, args.dory_n, args.cluster_size, args.seed + 777)
                run_suite("dory2_4b_l5_nope", args.dory_n, qd, kd, vd, args.dory_sigma, extra_meta=d_meta)
                del qd, kd, vd
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        alloc_end = int(torch.cuda.memory_allocated())
        emit(teardown_allocated_bytes=alloc_end)
        require(alloc_end == 0, f"expected torch.cuda.memory_allocated() == 0, got {alloc_end}")

    with os.fdopen(write_fd, "w", encoding="utf-8") as pipe_out:
        pipe_out.write(json.dumps(records, sort_keys=True, allow_nan=False))
    return 0


def run_dry_run(args) -> int:
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Set CUDA_VISIBLE_DEVICES='' for --dry-run")
    dory_snap = find_dory_snapshot()
    v5_1_present = (V5_1_DIR / "wd_csd_v5_1_triton.py").is_file()
    v6_present = (HERE / "wd_csd_v6_triton.py").is_file()
    require(v5_1_present and v6_present, "missing v5.1 or v6 triton module")
    regimes = [f"isotropic_passkey_{n}" for n in args.lengths]
    if args.anisotropic_128k:
        regimes.append("anisotropic_outlier_128k")
    if args.skewed_128k:
        regimes.append("onesided_skewed_128k")
    if args.dory_l5:
        regimes.append(f"dory2_4b_l5_nope_{args.dory_n}")
    summary = {
        "mode": "dry_run_cpu_only",
        "engine": "v6_hybrid_ball_dcbox_exactpivot_264B_vs_v5_1",
        "metadata_bytes_per_cluster_v6_vs_v5_1": [264, 260],
        "v5_1_module_present": v5_1_present,
        "v6_module_present": v6_present,
        "regimes": regimes,
        "arms_per_regime": [
            "dense_bf16_flash_only",
            "v5_1_modeA_bf16", "v5_1_modeB_bf16",
            "v5_1_modeA_int8k_int4v", "v5_1_modeB_int8k_int4v",
            "v6_modeA_bf16", "v6_modeB_bf16",
            "v6_modeA_int8k_int4v", "v6_modeB_int8k_int4v",
        ],
        "cluster_size": args.cluster_size,
        "max_splits": args.max_splits,
        "chunk_c": "auto(8@C<=512,16@C>512)" if args.chunk_c == 0 else args.chunk_c,
        "margin": args.margin,
        "sigma": args.sigma,
        "dory_n": args.dory_n,
        "dory_sigma": args.dory_sigma,
        "dory_snapshot_found": dory_snap is not None,
        "dory_snapshot_id": dory_snap.name if dory_snap is not None else None,
        "results_json": args.results_json,
        "stage_timing_schema_detail": "per_stage_1kernel_cudagraph_AND_explicit_eager_inclusive",
        "audit_mode": "head_chunked_fp64_zero_mass_slack",
        "atomic_publish_stage": "parent_post_exit_vram_lt_50_mib_mkstemp",
        "baseline_sdp_backend": "FLASH_ATTENTION_ONLY",
        "nvml_abi": "nvmlDeviceGetMemoryInfo_v2",
        "nvml_target_hz": TARGET_NVML_HZ,
        "nvml_min_enforced_hz": MIN_NVML_HZ,
        "nvml_min_deadline_hit_rate": MIN_DEADLINE_HIT_RATE,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-live-gpu", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 32768, 131072])
    parser.add_argument("--cluster-size", type=int, choices=(32, 64), default=32)
    parser.add_argument("--max-splits", type=int, choices=(8, 16, 32, 64), default=64)
    parser.add_argument("--chunk-c", type=int, choices=(0, 4, 8, 16, 32), default=0)
    parser.add_argument("--margin", type=float, default=20.0)
    parser.add_argument("--sigma", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=6324)
    parser.add_argument("--anisotropic-128k", dest="anisotropic_128k", action="store_true", default=True)
    parser.add_argument("--skip-anisotropic-128k", dest="anisotropic_128k", action="store_false")
    parser.add_argument("--skewed-128k", dest="skewed_128k", action="store_true", default=True)
    parser.add_argument("--skip-skewed-128k", dest="skewed_128k", action="store_false")
    parser.add_argument("--dory-l5", dest="dory_l5", action="store_true", default=True)
    parser.add_argument("--skip-dory-l5", dest="dory_l5", action="store_false")
    parser.add_argument("--dory-n", type=int, default=8192)
    parser.add_argument("--dory-sigma", type=float, default=33.0)
    parser.add_argument("--results-json", type=str, default="GPU_BENCH_RESULTS_V6.json")
    args = parser.parse_args()
    results_path = resolve_results_path(args.results_json)
    require(all(2048 <= n <= 131072 for n in args.lengths), "N outside [2048, 131072]")
    require(2048 <= args.dory_n <= 131072, "dory_n outside [2048, 131072]")
    if args.dry_run:
        return run_dry_run(args)
    check_guard()
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        return worker(args, w_fd)
    os.close(w_fd)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    with os.fdopen(r_fd, "r", encoding="utf-8") as pipe_in:
        raw_payload = pipe_in.read()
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
    exit_code = rc if rc >= 0 else 128 - rc
    require(exit_code == 0 and len(raw_payload) > 0, f"child GPU worker failed (rc={exit_code})")
    records = json.loads(raw_payload)
    records.append({"exit_vram_mib": used, "exit_vram_verified_lt_50_mib": True})
    flush_results_atomic(results_path, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
