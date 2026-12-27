"""Benchmark all layers of a dense trajectory's final query, including refresh."""

import sys
import json
import gc
from pathlib import Path
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_run import run
from triton_aabb_csd_attn import Plan
from verify_aabb_bounds import audit, check
from meter import measure

ROOT = Path("../replays")


def case(size, t, order):
    replay = torch.load(ROOT / f"Qwen2.5-{size}-{t}.pt", map_location="cuda", weights_only=True)
    q, k, v = replay[0]
    name = torch.nn.attention.SDPBackend(torch._fused_sdp_choice(q, k, v, enable_gqa=True)).name
    check(name == "FLASH_ATTENTION", name)
    row = dict(
        model=size,
        t=t,
        backend=name,
        layers=len(replay),
        heads=q.size(1),
        kv=k.size(1),
        dim=q.size(-1),
        eps=0.01,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
    )
    modes = ["flash", "dense", "mass", "value", "box", "quota"]
    arms = {}
    for mode in modes[order % len(modes) :] + modes[: order % len(modes)]:
        graph = [
            Plan(k, v, q.size(1), mode=mode if mode not in ("dense", "flash") else "mass")
            for q, k, v in replay
        ]

        def call(graph=graph, mode=mode):
            if mode == "flash":
                return [F.scaled_dot_product_attention(q, k, v, enable_gqa=True) for q, k, v in replay]
            return [p.decode(q, dense=mode == "dense") for p, (q, k, v) in zip(graph, replay)]

        actual = call()
        audits = (
            [] if mode in ("flash", "dense") else [audit(p, q) for p, (q, k, v) in zip(graph, replay)]
        )
        timing = measure(call, len(replay), warm=0.65, seconds=1.3)
        drops = sum(a["drops"] for a in audits)
        total = len(replay) * q.size(1) * (t // 16)
        print(
            size,
            t,
            mode,
            round(100 * drops / total, 3),
            round(timing["energy_ms_per_step"], 6),
            round(timing["nvml_avg_power_w"], 2),
        )
        arms[mode] = dict(
            drops=drops, blocks=total, pruned_pct=100 * drops / total, audit=audits, **timing
        )
        del actual, call, graph
    row["arms"] = arms
    return row


def main():
    from tomography_real_kv import main as tomography

    tomography()
    torch.cuda.empty_cache()
    for i, size in enumerate(["0.5B", "1.5B", "3B"]):
        for j, t in enumerate([4096, 8192, 16384, 32768]):
            dest = ROOT / f"time-{size}-{t}.json"
            if not dest.exists():
                dest.write_text(json.dumps(case(size, t, 4 * i + j)))
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    run(main)
