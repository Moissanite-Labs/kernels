"""Single-token end-to-end trajectories and replay generation."""

import sys
import json
import hashlib
import time
import gc
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import load, sdpa, qkv, finish, EPS, ROOT
from safe_run import run
from triton_aabb_csd_attn import Plan

N = 32


def prefill(net, tokens, t):
    start = t - N
    x = net.embed_tokens(tokens[:, :start])
    rope = net.rotary_emb(x, torch.arange(start, device="cuda")[None, :])
    prefix = []
    for l in net.layers:
        q, k, v = qkv(l, x, rope)
        prefix.append([a.contiguous().cpu() for a in (k, v)])
        x = finish(l, x, sdpa(q, k, v, True))
        del q, k, v
    return prefix


def gap18(p, q, t):
    # Counterfactual oracle with guarded FP32 logits, diagnostic only.
    g, d = p.g, p.d
    k = p.k[0, :, :t].float()
    query = q.view(p.hk, g, d).float()
    a = (query @ k.mT) / d**0.5
    m = (t + 15) // 16
    peak = F.pad(a, (0, m * 16 - t), value=-torch.inf).reshape(p.hk, g, m, 16).amax(-1)
    guard = 0.00005 * (
        1 + query.norm(dim=-1, keepdim=True) * k.norm(dim=-1).amax(1)[:, None, None] / d**0.5
    )
    j = torch.arange(m, device=q.device)
    drop = (peak + 2 * guard < peak.amax(-1, keepdim=True) - 18) & (j > 0) & ((j + 1) * 16 <= t - 128)
    p.count.copy_((~drop).sum(-1).flatten())
    w = a.masked_fill(drop.repeat_interleave(16, -1)[:, :, :t], -torch.inf).softmax(-1)
    return (w @ p.v[0, :, :t].float()).reshape_as(q).to(q.dtype)


def branch(model, ids, t, prefix, path, mode, eps):
    net = model.model
    start = t - N
    heads = net.config.num_attention_heads
    plans = [
        Plan(
            *(F.pad(a, (0, 0, 0, N)).cuda() for a in pair),
            heads,
            length=start,
            mode=mode if mode not in ("sdpa", "tau18") else "mass",
            eps=eps,
        )
        for pair in prefix
    ]
    stats = []
    logits = []
    pos = torch.arange(t, device="cuda")[None, :]
    for i in range(start, t):
        x = net.embed_tokens(ids[:, i : i + 1])
        rope = net.rotary_emb(x, pos[:, i : i + 1])
        for l, p in zip(net.layers, plans):
            q, k, v = qkv(l, x, rope)
            p.k[:, :, i : i + 1].copy_(k)
            p.v[:, :, i : i + 1].copy_(v)
            ref = sdpa(q, p.k[:, :, : i + 1], p.v[:, :, : i + 1])
            if mode == "sdpa":
                out = ref
            else:
                out = gap18(p, q, i + 1) if mode == "tau18" else p.decode(q, length=i + 1).to(q.dtype)
                a, b = ref.flatten().float(), out.flatten().float()
                stats.append(
                    torch.stack(
                        [(a - b).norm() / a.norm(), F.cosine_similarity(a, b, dim=0), p.count.sum()]
                    )
                )
            x = finish(l, x, out)
            if mode == "sdpa" and i == t - 1:
                p.query = q.cpu()
        logits.append(model.lm_head(net.norm(x))[0, 0].float())
    if mode == "sdpa":
        torch.save([(p.query, p.k.cpu(), p.v.cpu()) for p in plans], path)
    return torch.stack(logits).double(), torch.stack(stats).double() if stats else None


def evaluate(size, model, ids, t, generate_only=False):
    path = ROOT / f"Qwen2.5-{size}-{t}.pt"
    prefix = prefill(model.model, ids, t)
    base, _ = branch(model, ids, t, prefix, path, "sdpa", 0.0)
    print("saved", path, torch.cuda.max_memory_allocated() // 2**20)
    if generate_only:
        return
    target = ids[0, t - N + 1 : t + 1]
    b = base.log_softmax(-1)
    dense_ppl = float(F.nll_loss(b, target).exp())
    rows = []
    for mode, eps in [("mass", e) for e in [0.0] + EPS] + [
        ("value", 0.01),
        ("quota", 0.01),
        ("tau18", None),
    ]:
        test, stats = branch(model, ids, t, prefix, path, mode, eps)
        r = test.log_softmax(-1)
        total = (
            sum((i + 16) // 16 for i in range(t - N, t))
            * len(prefix)
            * model.config.num_attention_heads
        )
        row = dict(
            model=size,
            t=t,
            mode=mode,
            eps=eps,
            targets=N,
            blocks=total,
            drops=total - int(stats[:, 2].sum()),
            rel_l2=float(stats[:, 0].mean()),
            cosine=float(stats[:, 1].mean()),
            max_logit_delta=float((base - test).abs().max()),
            kl=float((b.exp() * (b - r)).sum(-1).mean()),
            top1_pct=float((base.argmax(-1) == test.argmax(-1)).double().mean() * 100),
            dense_ppl=dense_ppl,
            ppl=float(F.nll_loss(r, target).exp()),
            token_sha256=hashlib.sha256(ids[:, : t + 1].cpu().numpy().tobytes()).hexdigest(),
        )
        print(size, t, mode, eps, row["kl"], row["top1_pct"], 100 * row["drops"] / total)
        rows.append(row)
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2))


def main():
    size = sys.argv[1]
    model, ids = load(size)
    for t in [4096, 8192, 16384, 32768]:
        if "--generate" in sys.argv and t == 32768:
            continue
        if (ROOT / f"Qwen2.5-{size}-{t}.json").exists():
            continue
        print(size, t, time.monotonic())
        evaluate(size, model, ids, t, "--generate" in sys.argv)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(main)
