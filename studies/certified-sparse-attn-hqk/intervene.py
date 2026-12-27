"""Single-head counterfactual at one final position per dense replay."""

import csv
import math
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import load, finish, qkv
from safe_run import run


def perturb(q, k, v, cache, layer, groups=None):
    _, h, r, d = q.shape
    k0, v0 = [z[0, :, :-1].cuda().float() for z in cache]
    n, t1, _ = k0.shape
    t = t1 + 1
    m = t // 16
    g = h // n
    a = q.view(n, g, r, d).float()
    # All rows share the cached prefix, each branch has its own current KV.
    logits = (a.flatten(1, 2) @ k0.mT).view(n, g, r, t1)
    self_logit = (a * k[0, :, None].float()).sum(-1, keepdim=True)
    probs = (torch.cat((logits, self_logit), -1) / math.sqrt(d)).softmax(-1)
    del logits
    flat = probs.view(h, r, t)
    j = torch.arange(h, device=q.device)
    ix = layer * h + j + 1

    def remove(heads, rows):
        x = flat[heads, rows]
        mass = x.view(-1, m, 16).sum(-1)
        mass[:, 0] = torch.inf
        mass[:, -8:] = torch.inf
        sorted_mass, idx = mass.sort(dim=-1, stable=True)
        budget = (sorted_mass.cumsum(-1) <= 0.01 / 1.01).sum(-1)
        drop = torch.zeros_like(mass, dtype=torch.bool).scatter_(1, idx[:, : int(0.8 * m)], True)
        x.masked_fill_(drop.repeat_interleave(16, -1), 0.0)
        flat[heads, rows] = x / x.sum(-1, keepdim=True)
        return budget

    budget = remove(j, ix)
    if groups is not None:
        for i, heads in enumerate(groups):
            if heads:
                remove(heads, r - 2 + i)
    attn = probs[:, :, :, :-1].flatten(1, 2) @ v0
    out = attn.view(n, g, r, d) + probs[:, :, :, -1:] * v[0, :, None].float()
    return out.reshape_as(q).to(q.dtype), budget


def solve(size, model, ids, t, src, writer, joint):
    net = model.model
    replay = torch.load(src / f"Qwen2.5-{size}-{t}.pt", map_location="cpu", weights_only=True)
    h = model.config.num_attention_heads
    # Row zero is the control. FP32 appends two equal-cardinality joint tests.
    groups = None
    if joint is not None:
        with open("roles.csv") as f:
            rows = [z for z in csv.DictReader(f) if z["model"] == size and int(z["T"]) == t]
        rows.sort(key=lambda z: int(float(z["oracle1_drops"])))
        count = len(rows) // 10
        groups = [rows[:count], rows[-count:]]
    x = net.embed_tokens(ids[:, t - 1 : t].expand(1, h * len(replay) + (3 if groups else 1)))
    rope = net.rotary_emb(x, torch.tensor([[t - 1]], device="cuda"))
    counts = []
    for l, (layer, (_, k, v)) in enumerate(zip(net.layers, replay)):
        selected = (
            [[int(z["head"]) for z in group if int(z["layer"]) == l] for group in groups]
            if groups
            else None
        )
        out, budget = perturb(*qkv(layer, x, rope), (k, v), l, selected)
        x = finish(layer, x, out)
        counts.append(budget)
    losses, hits = [], []
    for i, batch in enumerate(net.norm(x).split(32, dim=1)):
        z = model.lm_head(batch)[0].double().log_softmax(-1)
        if i == 0:
            ref = z[0].clone()
            z = z[1:]
        losses.append((ref.exp() * (ref - z)).sum(-1))
        hits.append(z.argmax(-1) != ref.argmax(-1))
    kl, flipped = torch.cat(losses), torch.cat(hits)
    if groups:
        for j, label in enumerate(["lowest", "highest"]):
            joint.writerow([size, t, label, count, float(kl[-2 + j]), int(flipped[-2 + j])])
        kl, flipped = kl[:-2], flipped[:-2]
    for i, (cnt, loss, flip) in enumerate(
        zip(torch.cat(counts).tolist(), kl.tolist(), flipped.tolist())
    ):
        writer.writerow([size, t, i // h, i % h, cnt, loss, int(flip)])
    print(size, t, float(kl.mean()), int(flipped.sum()))


def main(use_float):
    src = Path("../replays")
    from contextlib import ExitStack

    with ExitStack() as st:
        joint = None
        if use_float:
            joint = csv.writer(st.enter_context(open("joint.csv", "w")))
            joint.writerow(["model", "T", "prunability", "n", "kl", "top1_flip"])
        f = st.enter_context(open("interventions_fp32.csv" if use_float else "interventions.csv", "w"))
        writer = csv.writer(f)
        writer.writerow(
            ["model", "T", "layer", "head"]
            + (
                ["fp32_branch_drops", "fp32_kl", "fp32_top1_flip"]
                if use_float
                else ["oracle1_fp32", "forced80_kl", "forced80_top1_flip"]
            )
        )
        for size in ["0.5B", "1.5B"]:
            model, ids = load(size)
            if use_float:
                model.float()
            for t in [4096, 8192, 16384]:
                solve(size, model, ids, t, src, writer, joint)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run(lambda: main(False))
    run(lambda: main(True))
