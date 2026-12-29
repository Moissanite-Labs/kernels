#!/usr/bin/env python3
r"""Staged RTX 3080 (sm_86) benchmark for WD-CSD v5.1 (Zero-Dot Vectorized LDG.E.128/64 + Mode B + CUDA Graphs).

DO NOT RUN LIVE GPU WITHOUT GUARDED EXCLUSIVE SLOT.
CPU dry-run check:
    CUDA_VISIBLE_DEVICES="" python3 -I -B bench_wd_csd_v5_1_gpu.py --dry-run

Live RTX 3080 command (single 8 GiB sm_86 GPU; evaluates Mode A min-anc and Mode B lo_mean separately):
    CUDA_VISIBLE_DEVICES=0 FLA_TILELANG=0 TRITON_INTERPRET=0 \
      python3 -I -B studies/wd-csd-v5-1/bench_wd_csd_v5_1_gpu.py --run-live-gpu

Enforces:
  - nvmlDeviceGetMemoryInfo_v2 (< 50 MiB pre-check & forked EXIT_VRAM_MIB < 50),
  - Fail-closed 100 Hz deadline-anchored NVML power telemetry (>= 95 Hz periodic tick rate &
    >= 95% deadline hit rate, 0 failed NVML reads, labeled fallback "nvml_power_integrated"),
  - Strict FlashAttention-only GQA baseline (NO silent EFFICIENT/MATH fallback),
  - torch.no_grad() version-tracked tensors (NO inference_mode version bypass),
  - Separate Mode A (min-anc) and Mode B (lo_mean) reporting with bit-exact audit vs eager vs CUDA Graph
    parity, ZERO mass-budget slack, dedicated apriori_bound_violations, and effective DRAM BW + roofline
    telemetry (`gather_eff_gbs`, `gather_unique_gbs`, `flash_eff_gbs`, `gather_bw_ratio_vs_flash`),
  - Symlink-safe tempfile.mkstemp atomic JSON publish in parent ONLY AFTER child teardown and
    post-exit < 50 MiB VRAM verification (confined strictly to relative path inside this dir).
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
        raise RuntimeError(msg)


def resolve_results_path(raw: str, *, base_dir: Path | None = None) -> Path:
    """Confine results JSON to a non-symlink relative path strictly inside base_dir (default HERE)."""
    root = HERE if base_dir is None else base_dir.resolve()
    p = Path(raw)
    require(not p.is_absolute(), f"--results-json must be relative (got absolute path): {raw}")
    require(".." not in p.parts and len(p.parts) >= 1, f"invalid relative --results-json: {raw}")
    cur = root
    for part in p.parts:
        cur = cur / part
        require(not cur.is_symlink(), f"symlink not allowed in results destination: {raw}")
    resolved = (root / p).resolve()
    require(resolved == root or root in resolved.parents, "results path escaped benchmark directory")
    return resolved


def check_guard() -> None:
    env = os.environ
    for key, expected in (("CUDA_VISIBLE_DEVICES", "0"), ("FLA_TILELANG", "0")):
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
    """Fail-closed deadline-anchored 100 Hz NVML power telemetry (periodic tick Hz excl. bookends)."""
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
    require(failed_reads[0] == 0, f"NVML failed {failed_reads[0]} power reads (fail-closed)")
    require(window_s >= MIN_NVML_WINDOW_S, f"NVML window too short: {window_s:.3f}s < {MIN_NVML_WINDOW_S}s")
    require(measured_hz >= MIN_NVML_HZ and hit_rate >= MIN_DEADLINE_HIT_RATE,
            f"NVML 100 Hz cadence degraded: {measured_hz:.2f} Hz (hit_rate={hit_rate:.3f}, missed={missed_deadlines[0]})")

    integrated = sum(0.5 * (w0 + w1) * max(0.0, t1 - t0)
                     for (t0, w0), (t1, w1) in zip(samples[:-1], samples[1:]))
    if e0 is not None and e1 is not None and e1 > e0:
        source, mj = "nvml_counter", float(e1 - e0)
    else:
        require(integrated > 0.0, "NVML integrated power energy non-positive (fail-closed)")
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
        "nvml_target_hz": TARGET_NVML_HZ,
        "nvml_min_enforced_hz": MIN_NVML_HZ,
    }


def measure(torch, nvml, fn, *, with_energy: bool = True) -> dict:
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
        times.append(begin.elapsed_time(end) * 1000.0 / 10.0)
    median = statistics.median(times)
    require(math.isfinite(median) and median > 0, "invalid event duration")
    res = {"median_us": median, "min_us": min(times), "max_us": max(times)}
    if with_energy:
        res.update(energy(torch, nvml, fn, median))
    return res


def find_dory_snapshot() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hubs = (Path.home() / ".cache" / "huggingface" / "hub",
            Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))))
    for hub in dict.fromkeys(hubs):
        root = hub / DORY_MODEL_DIR
        for snapshot in (root / DORY_SNAPSHOT, *sorted(root.glob("*"))):
            if all(os.access(snapshot / f, os.R_OK) for f in ("config.json", DORY_SHARD)):
                return snapshot
    return None


def inputs_synthetic_passkey(torch, n: int, block: int, seed: int):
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


def inputs_dory_l5(torch, v5_1_api, n: int, block: int, seed: int):
    from safetensors import safe_open
    sys.path.insert(0, str(HERE))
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
        fq, fk = v5_1_api.fold_nope(wq.view(hq, D, -1)[rows], wk.view(hkv, D, -1)[h:h + 1],
                                    cong.L_q[h:h + 1], cong.L_k_inv[h:h + 1])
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


def audit_gpu_v5_1(torch, v5_1_api, q, k_orig, v_orig, base_out, idx, out, sel,
                   scale, margin, max_splits, chunk_c):
    """Exact FP64 end-to-end original_kv audit with ZERO mass slack & 5 isfinite counters."""
    require(bool(torch.isfinite(out).all()), "non-finite sparse output")
    require(bool(torch.isfinite(base_out).all()), "non-finite Flash baseline output")
    k_s, v_s = idx.k, idx.v
    ks, vs, vz = idx.k_scale, idx.v_scale, idx.v_zero
    block = idx.cluster_size
    hq, hkv = int(q.shape[1]), int(k_s.shape[1])
    group = hq // hkv
    n = int(k_s.shape[2])
    c = (n + block - 1) // block

    counts = sel.active_count.reshape(hq).cpu()
    ids_cpu = sel.active_ids.reshape(hq, c).long().cpu()
    require(bool(((counts >= 1) & (counts <= c)).all()), "invalid active_count")

    mask = torch.zeros((hq, c), dtype=torch.bool)
    for row in range(hq):
        cnt = int(counts[row].item())
        cids = ids_cpu[row, :cnt]
        require(bool(((cids >= 0) & (cids < c)).all()) and cids.unique().numel() == cnt, "invalid active_ids")
        mask[row, cids] = True

    union_mask = mask.view(hkv, group, c).any(dim=1)
    u_counts = union_mask.sum(dim=1)

    cluster = torch.arange(n, device="cuda") // block
    token_mask = mask.to("cuda")[:, cluster]
    is_int4v = (v_s.dtype == torch.uint8)
    v_deq_all = v5_1_api.dequantize_int4v(v_s, vs, vz, block) if is_int4v else None

    kept_ref = torch.empty_like(q, dtype=torch.float64)
    dense_stored_ref = torch.empty_like(kept_ref)
    dense_orig_ref = torch.empty_like(kept_ref)
    mass = torch.empty((1, hq), device="cuda", dtype=torch.float64)
    slack_per_head = torch.empty((1, hq), device="cuda", dtype=torch.float64)

    for head in range(hkv):
        grp = slice(head * group, (head + 1) * group)
        keys = k_s[0, head]
        if ks is not None:
            keys = torch.mul(keys.float(), ks[0, head, cluster, None])
        if is_int4v:
            vals = v_deq_all[0, head]
        else:
            vals = v_s[0, head]
            if vs is not None:
                vals = torch.mul(vals.float(), vs[0, head, cluster, None])
        keys_st64, vals_st64 = keys.double(), vals.double()
        keys_or64, vals_or64 = k_orig[0, head].double(), v_orig[0, head].double()

        logits_st = (q[0, grp].double() @ keys_st64.T) * scale
        lower = sel.lb[0, grp][:, cluster]
        upper = sel.ub[0, grp][:, cluster]
        slack_per_head[0, grp] = torch.minimum(logits_st - lower, upper - logits_st).amin(-1)
        probs_st = logits_st.softmax(-1)
        dense_stored_ref[0, grp] = probs_st @ vals_st64
        kept = token_mask[grp]
        mass[0, grp] = probs_st.masked_fill(kept, 0).sum(-1)
        kept_ref[0, grp] = logits_st.masked_fill(~kept, -math.inf).softmax(-1) @ vals_st64

        logits_or = (q[0, grp].double() @ keys_or64.T) * scale
        dense_orig_ref[0, grp] = logits_or.softmax(-1) @ vals_or64

    budget = n * math.exp(-margin)
    cert_post = v5_1_api.certify_output_bound(
        q, idx, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
        pruned_mass=mass, target="original_kv",
    )
    cert_apriori = v5_1_api.certify_output_bound(
        q, idx, scale=scale, margin=margin, max_splits=max_splits, chunk_c=chunk_c,
        target="original_kv",
    )

    row_kept_err = (out.double() - kept_ref).abs().amax(-1)
    row_orig_err = (out.double() - dense_orig_ref).abs().amax(-1)
    flash_orig_err = float((base_out.double() - dense_orig_ref).abs().max().item())
    pruning_err = float((kept_ref - dense_stored_ref).abs().max().item())
    require(math.isfinite(flash_orig_err) and math.isfinite(pruning_err), "non-finite parity error")

    score_viol = int((~(torch.isfinite(slack_per_head) & (slack_per_head >= 0.0))).sum().item())
    mass_viol = int((~(torch.isfinite(mass) & (mass <= budget))).sum().item())
    kept_viol = int((~(torch.isfinite(row_kept_err) & torch.isfinite(cert_post["stored_kept_bound"])
                       & (row_kept_err <= cert_post["stored_kept_bound"]))).sum().item())
    orig_viol = int((~(torch.isfinite(row_orig_err) & torch.isfinite(cert_post["total_bound"])
                       & (row_orig_err <= cert_post["total_bound"]))).sum().item())
    apriori_viol = int((~(torch.isfinite(row_orig_err) & torch.isfinite(cert_apriori["total_bound"])
                          & (row_orig_err <= cert_apriori["total_bound"]))).sum().item())
    total_viol = score_viol + mass_viol + kept_viol + orig_viol + apriori_viol

    require(
        total_viol == 0,
        f"Certificate violations: score={score_viol} mass={mass_viol} kept={kept_viol} "
        f"orig={orig_viol} apriori={apriori_viol}",
    )
    p_frac = counts.sum().item() / float(hq * c)
    p_u_frac = u_counts.sum().item() / float(hkv * c)
    gp_frac = group * p_frac
    return {
        "cert_scope": cert_post["cert_scope"],
        "clusters_pruned_fraction": 1.0 - p_frac,
        "gp_active_fraction": gp_frac,
        "union_active_fraction": p_u_frac,
        "union_reuse_factor": gp_frac / max(1e-12, p_u_frac),
        "active_clusters_total": int(counts.sum().item()),
        "active_clusters_min": int(counts.min().item()),
        "active_clusters_median": float(counts.float().median().item()),
        "active_clusters_max": int(counts.max().item()),
        "union_clusters_total": int(u_counts.sum().item()),
        "union_clusters_min": int(u_counts.min().item()),
        "union_clusters_median": float(u_counts.float().median().item()),
        "union_clusters_max": int(u_counts.max().item()),
        "total_clusters": int(c),
        "min_interval_slack": float(slack_per_head.min().item()),
        "max_pruned_mass": float(mass.max().item()),
        "mass_budget": budget,
        "pruning_only_linf_fp64": pruning_err,
        "linf_vs_stored_kept_fp64": float(row_kept_err.max().item()),
        "stored_kept_certified_bound": float(cert_post["stored_kept_bound"].max().item()),
        "linf_vs_orig_dense_fp64": float(row_orig_err.max().item()),
        "certified_end_to_end_bound": float(cert_post["total_bound"].max().item()),
        "certified_apriori_bound": float(cert_apriori["total_bound"].max().item()),
        "baseline_flash_linf_vs_orig_dense_fp64": flash_orig_err,
        "score_interval_violations": score_viol,
        "mass_budget_violations": mass_viol,
        "stored_kept_violations": kept_viol,
        "end_to_end_bound_violations": orig_viol,
        "apriori_bound_violations": apriori_viol,
        "total_certificate_violations": total_viol,
    }


def flush_results_atomic(out_path: Path, records: list[dict]) -> None:
    """Symlink-safe atomic JSON publish via tempfile.mkstemp(O_CREAT|O_EXCL) in target directory."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    require(not out_path.is_symlink(), f"refusing to replace symlink: {out_path.name}")
    payload = json.dumps({"records": records}, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".wd_csd_v5_1_", suffix=".json.tmp", dir=str(out_path.parent))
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
        import torch
        import triton
        from packaging.version import Version
        from torch.nn.attention import SDPBackend, sdpa_kernel
        require(Version(triton.__version__) >= Version("3.7.1"), "need Triton >= 3.7.1")
        sys.path.insert(0, str(HERE))
        import wd_csd_v5_1_triton as v5_1

        torch.cuda.set_device(0)
        _init = torch.empty((1,), device="cuda", dtype=torch.float32)
        del _init
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        prop = torch.cuda.get_device_properties(0)
        require((prop.major, prop.minor) == (8, 6) and "3080" in prop.name and
                7500 <= prop.total_memory / MIB <= 8300, f"unexpected target {prop}")
        args_public = {**vars(args), "results_json": args.results_json}
        emit(
            device=prop.name, torch=torch.__version__, triton=triton.__version__,
            engine="v5_1_zero_dot_ldg128_cudagraph",
            baseline_sdp_backend="FLASH_ATTENTION_ONLY",
            nvml_target_hz=TARGET_NVML_HZ,
            nvml_min_enforced_hz=MIN_NVML_HZ,
            nvml_min_deadline_hit_rate=MIN_DEADLINE_HIT_RATE,
            **args_public,
        )

        def run_suite(label, n, q, k, v, sigma_val, extra_meta=None):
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
                require(bool(torch.isfinite(base_out).all()), "non-finite FlashAttention baseline output")
                dense_t = measure(torch, nvml, dense_fn)
            flash_bytes = float(k.numel() * k.element_size() + v.numel() * v.element_size())
            flash_eff_gbs = (flash_bytes / 1e9) / (dense_t["median_us"] / 1e6)
            emit(suite=label, n=n, arm="dense_bf16_flash_only",
                 flash_eff_gbs=round(flash_eff_gbs, 2), **dense_t)

            c_val = (n + args.cluster_size - 1) // args.cluster_size
            resolved_chunk = v5_1._default_chunk_c(c_val) if args.chunk_c == 0 else args.chunk_c

            for kv_kind in ("bf16", "int8_kv", "int8k_int4v"):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                vz = None
                qcert = None
                if kv_kind == "bf16":
                    sk, sv, ks, vs = k, v, None, None
                    idx = v5_1.build_index(sk, sv, cluster_size=args.cluster_size, use_box=False, k_orig=k, v_orig=v)
                    bpt = 4 * D
                elif kv_kind == "int8_kv":
                    sk, sv, ks, vs, qcert = v5_1.quantize_kv(k, v, cluster_size=args.cluster_size, per_token=False)
                    idx = v5_1.build_index(sk, sv, cluster_size=args.cluster_size, use_box=False,
                                           k_scale=ks, v_scale=vs, quant_cert=qcert)
                    bpt = 2 * D
                else:
                    sk, sv, ks, vs, vz, qcert = v5_1.quantize_kv_int8k_int4v(k, v, cluster_size=args.cluster_size)
                    idx = v5_1.build_index(sk, sv, cluster_size=args.cluster_size, use_box=False,
                                           k_scale=ks, v_scale=vs, v_zero=vz, quant_cert=qcert)
                    bpt = int(1.5 * D)
                ws = v5_1.make_workspace(q, idx, max_splits=args.max_splits)
                torch.cuda.synchronize()
                prep_ms = 1000.0 * (time.perf_counter() - t0)

                for mean_anchor, mode_tag in ((False, "modeA_min_anc"), (True, "modeB_lo_mean")):
                    arm_name = f"v5_1_{mode_tag}_{kv_kind}"
                    out_aud, sel = v5_1.decode(
                        q, idx, scale=scale, margin=args.margin,
                        max_splits=args.max_splits, chunk_c=resolved_chunk,
                        mean_anchor=mean_anchor, return_selection=True, workspace=ws,
                    )
                    require(bool(torch.isfinite(out_aud).all()), f"non-finite output in {arm_name}")
                    metrics = audit_gpu_v5_1(
                        torch, v5_1, q, k, v, base_out, idx, out_aud, sel,
                        scale, args.margin, args.max_splits, resolved_chunk,
                    )
                    bound = v5_1.bind_decode(
                        q, idx, scale=scale, margin=args.margin,
                        max_splits=args.max_splits, chunk_c=resolved_chunk,
                        mean_anchor=mean_anchor, workspace=ws,
                    )
                    out_eager = bound.run().clone()
                    require(torch.equal(out_eager, out_aud), f"eager vs audited mismatch in {arm_name}")
                    cgraph = bound.capture_cuda_graph(warmup=3)
                    out_graph = cgraph.replay().clone()
                    torch.cuda.synchronize()
                    require(torch.equal(out_graph, out_aud), f"CUDA Graph vs audited mismatch in {arm_name}")

                    graph_t = measure(torch, nvml, cgraph.replay, with_energy=True)
                    eager_t = measure(torch, nvml, bound.run, with_energy=False)

                    ev_box: dict = {}
                    st_scr, st_cmp, st_gth, st_red = [], [], [], []
                    for _ in range(11):
                        bound.run(stage_events=ev_box)
                        evs = ev_box["events"]
                        evs[4].synchronize()
                        st_scr.append(evs[0].elapsed_time(evs[1]) * 1000.0)
                        st_cmp.append(evs[1].elapsed_time(evs[2]) * 1000.0)
                        st_gth.append(evs[2].elapsed_time(evs[3]) * 1000.0)
                        st_red.append(evs[3].elapsed_time(evs[4]) * 1000.0)

                    gth_med = statistics.median(st_gth)
                    logical_bytes = float(metrics["active_clusters_total"] * args.cluster_size * bpt)
                    unique_bytes = float(metrics["union_clusters_total"] * args.cluster_size * bpt)
                    gather_eff_gbs = (logical_bytes / 1e9) / max(1e-9, gth_med / 1e6)
                    gather_uniq_gbs = (unique_bytes / 1e9) / max(1e-9, gth_med / 1e6)
                    bw_ratio = gather_eff_gbs / max(1e-9, flash_eff_gbs)

                    rec = {
                        "suite": label, "n": n, "arm": arm_name,
                        "anchor_mode": mode_tag, "kv_kind": kv_kind,
                        "chunk_c_used": resolved_chunk,
                        "build_ms": prep_ms,
                        **metrics, **graph_t,
                        "eager_median_us": eager_t["median_us"],
                        "screen_us": round(statistics.median(st_scr), 3),
                        "compact_us": round(statistics.median(st_cmp), 3),
                        "gather_us": round(gth_med, 3),
                        "reduce_us": round(statistics.median(st_red), 3),
                        "gather_eff_gbs": round(gather_eff_gbs, 2),
                        "gather_unique_gbs": round(gather_uniq_gbs, 2),
                        "flash_eff_gbs": round(flash_eff_gbs, 2),
                        "gather_bw_ratio_vs_flash": round(bw_ratio, 3),
                        "bw_roofline_healthy": bool(bw_ratio >= 0.5 or (logical_bytes < 16e6)),
                        "speedup_vs_bf16_flash": dense_t["median_us"] / graph_t["median_us"],
                        "eager_speedup_vs_bf16_flash": dense_t["median_us"] / eager_t["median_us"],
                        "cuda_graph_bit_exact": True,
                    }
                    if extra_meta:
                        rec.update(extra_meta)
                    emit(**rec)
                    del cgraph, bound, out_aud, out_eager, out_graph, sel
                del idx, ws, sk, sv, ks, vs, vz, qcert
            emit(suite=label, n=n,
                 peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
                 peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB)
            del base_out

        with torch.no_grad():
            for n in args.lengths:
                q, k, v = inputs_synthetic_passkey(torch, n, args.cluster_size, args.seed + n)
                run_suite("synthetic_passkey", n, q, k, v, args.sigma)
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
    summary = {
        "mode": "dry_run_cpu_only",
        "engine": "v5_1_zero_dot_ldg128_cudagraph",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "lengths": args.lengths,
        "cluster_size": args.cluster_size,
        "max_splits": args.max_splits,
        "chunk_c": "auto(8@C<=512,16@C>512)" if args.chunk_c == 0 else args.chunk_c,
        "anchor_modes": ["modeA_min_anc", "modeB_lo_mean"],
        "cuda_graph_capture": True,
        "roofline_bw_telemetry": True,
        "margin": args.margin,
        "sigma": args.sigma,
        "dory_l5_enabled": bool(args.dory_l5),
        "dory_n": args.dory_n,
        "dory_sigma": args.dory_sigma,
        "dory_snapshot_found": dory_snap is not None,
        "dory_snapshot_id": dory_snap.name if dory_snap is not None else None,
        "results_json": args.results_json,
        "atomic_publish_stage": "parent_post_exit_vram_lt_50_mib_mkstemp",
        "baseline_sdp_backend": "FLASH_ATTENTION_ONLY",
        "mass_budget_slack": 0.0,
        "tensor_version_tracking": "torch.no_grad",
        "nvml_abi": "nvmlDeviceGetMemoryInfo_v2",
        "nvml_target_hz": TARGET_NVML_HZ,
        "nvml_min_enforced_hz": MIN_NVML_HZ,
        "nvml_min_deadline_hit_rate": MIN_DEADLINE_HIT_RATE,
        "nvml_hz_excludes_bookends": True,
        "nvml_fallback_label": "nvml_power_integrated",
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-live-gpu", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 16384, 32768, 65536, 131072])
    parser.add_argument("--cluster-size", type=int, choices=(32, 64), default=32)
    parser.add_argument("--max-splits", type=int, choices=(8, 16, 32, 64), default=64)
    parser.add_argument("--chunk-c", type=int, choices=(0, 4, 8, 16, 32), default=0)
    parser.add_argument("--margin", type=float, default=20.0)
    parser.add_argument("--sigma", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=6324)
    parser.add_argument("--dory-l5", dest="dory_l5", action="store_true", default=True)
    parser.add_argument("--skip-dory-l5", dest="dory_l5", action="store_false")
    parser.add_argument("--dory-n", type=int, default=8192)
    parser.add_argument("--dory-sigma", type=float, default=33.0)
    parser.add_argument("--results-json", type=str, default="GPU_BENCH_RESULTS_V5_1.json")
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
