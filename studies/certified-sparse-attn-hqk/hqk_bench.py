"""Run all-layer replay comparisons under hqk_gpu.sh."""
import csv
import gc
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hqk import HD
from hqk_triton import HQK
from meter import measure
from safe_run import run
from triton_aabb_csd_attn import Plan
from verify_aabb_bounds import check


def audit(p, q):
    h, g, t = p.h, p.g, p.t
    scores = (q.double().reshape(2, g, 128) @ p.k[0].double().mT).reshape(h, t)/128**.5
    score = scores.reshape(h, -1, 16)
    drop = p.drop
    slack = p.upper.double() - score.amax(2)
    cost_slack = p.cost.double() - score.logsumexp(2)
    check((slack >= 0).all() and (cost_slack >= 0).all(), "packed upper")
    check(not drop[:, 0].any() and not drop[:, -8:].any(), "protected")
    witness = torch.cat((scores[:, :16], scores[:, -128:]), 1).logsumexp(1)
    if p.sorted_mode:
        idx = p.anchor.long()
        check(((idx > 0) & (idx < t//16-8)).all() and not drop.gather(1, idx).any()
              and (idx%32 == torch.arange(32, device=q.device)).all(), "anchors")
        selected = score.gather(1, idx[..., None].expand(-1, -1, 16))
        witness = torch.logaddexp(witness, selected.flatten(1).logsumexp(1))
        positions = torch.arange(t//16, device=q.device)[None, :]
        ids = torch.where(positions < p.count[:, None], p.index, t//16).long()
        kept = torch.zeros((h, t//16+1), dtype=torch.bool, device=q.device).scatter_(1, ids, True)
        check((kept[:, :-1] == ~drop).all() and ((~drop).sum(1) == p.count).all(), "compaction")
    margin = witness - p.lb.double()
    check((margin >= 0).all(), "witness")
    cert = (p.cost.double().masked_fill(~drop, -torch.inf).logsumexp(1) - p.lb.double()).exp()
    keep_s = scores.masked_fill(drop.repeat_interleave(16, 1), -torch.inf)
    removed_s = scores.masked_fill(~drop.repeat_interleave(16, 1), -torch.inf)
    ratio = (removed_s.logsumexp(1) - keep_s.logsumexp(1)).exp()
    check(((ratio <= cert) & (cert <= .01)).all(), "tail")
    v = p.v[0].double()
    sparse = keep_s.softmax(1).reshape(2, g, t) @ v
    dense = scores.softmax(1).reshape(2, g, t) @ v
    err = (p.out.double().reshape_as(sparse)-sparse).norm(dim=2)
    trunc = (dense-sparse).norm(dim=2)
    vmax = v.norm(dim=2).amax(1, keepdim=True)
    check((trunc <= 2*vmax*cert.view(2, g) + 1e-10*(1+vmax)).all(), "truncation")
    check((err <= .0002*(1+vmax)).all(), "output")
    return dict(blocks=drop.numel(), drops=int(drop.sum()),
                shared_drops=int(drop.reshape(2, g, -1).all(1).sum()),
                min_upper=float(slack.min()), min_cost=float(cost_slack.min()),
                min_witness=float(margin.min()), mean_slack=float(slack.mean()),
                max_ratio=float(ratio.max()), max_certificate=float(cert.max()),
                max_roundoff=float(err.max()), max_truncation=float(trunc.max()), violations=0)


def case(size, t, order):
    replay = torch.load(f"../replays/Qwen2.5-{size}-{t}.pt", weights_only=True, map_location="cuda")
    q, k, v = replay[0]
    backend = torch.nn.attention.SDPBackend(torch._fused_sdp_choice(q, k, v, enable_gqa=True)).name
    check(backend == "FLASH_ATTENTION", backend)
    h = q.size(1)
    hd = torch.as_tensor(HD, dtype=torch.float32, device="cuda")
    modes = ["sorted", "flash", "dense", "hqk"]
    arms = {}
    for mode in modes[order:] + modes[:order]:
        if mode in ("hqk", "sorted"):
            plans = [HQK(k, v, h, hd, mode == "sorted") for q, k, v in replay]
        elif mode == "dense":
            plans = [Plan(k, v, h) for q, k, v in replay]
        else:
            plans = []

        def call():
            if mode == "flash":
                return [F.scaled_dot_product_attention(q, k, v, enable_gqa=True) for q, k, v in replay]
            if mode == "dense":
                return [p.decode(q, dense=True) for p, (q, _, _) in zip(plans, replay)]
            return [p.decode(q) for p, (q, _, _) in zip(plans, replay)]

        call()
        checks = [audit(p, q) for p, (q, _, _) in zip(plans, replay)] if mode in ("hqk", "sorted") else []
        timing = measure(call, len(replay), warm=.65, seconds=1.5)
        count = len(replay)*h*(t//16)
        arms[mode] = dict(audit=checks, pruned_pct=100*sum(a["drops"] for a in checks)/count,
                          shared_pct=100*(h//2)*sum(a["shared_drops"] for a in checks)/count, **timing)
        print(size, t, mode, arms[mode]["pruned_pct"], timing["energy_ms_per_step"],
              timing["nvml_avg_power_w"], flush=True)
        del plans, call
        gc.collect()
        torch.cuda.empty_cache()
    return dict(model=size, T=t, heads=h, layers=len(replay), gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                backend=backend, arms=arms)


def main():
    with open("hqk.csv") as f:
        check(any(r["model"] == "3B" and r["T"] == "32768" and r["case"] == "real"
                  and r["hd"] == "1" and r["bits"] == "4" and float(r["pruned_pct"]) >= 30
                  for r in csv.DictReader(f)), "gate")
    rows = []
    for i, (model, length) in enumerate([("3B", 32768), ("1.5B", 16384), ("3B", 16384), ("1.5B", 32768)]):
        dest = Path(f"../replays/hqk-both-{model}-{length}.json")
        if not dest.exists():
            entry = case(model, length, i%4)
            dest.write_text(json.dumps(entry, allow_nan=False))
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(json.loads(dest.read_text()))
    Path("hqk_timing.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    summary = []
    for row in rows:
        arms = row["arms"]
        for mode, r in arms.items():
            ms = r["energy_ms_per_step"]
            summary.append(dict(model=row["model"], T=row["T"], mode=mode, pruned_pct=r["pruned_pct"],
                                shared_pct=r["shared_pct"], ms=ms, watts=r["nvml_avg_power_w"],
                                mJ=1000*r["energy_j_per_step"],
                                speedup_flash=arms["flash"]["energy_ms_per_step"]/ms,
                                speedup_dense=arms["dense"]["energy_ms_per_step"]/ms))
    with open("hqk_timing.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    run(main)
