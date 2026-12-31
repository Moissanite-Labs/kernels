import math
from bridge import load, corpus, path
from safetensors.torch import save_file
from data import save, check
import torch
from torch import nn
import torch.nn.functional as F


@torch.no_grad()
def collect(s, ids):
    model = load()
    seam = model.model.loop_seam
    original = seam.exit
    states = []

    def hook(*args):
        z = original(*args)
        if args[-1] in (1, 2):
            states.append(z.squeeze(0).cpu())
        return z

    seam.exit = hook
    targets = []
    try:
        for j, y in enumerate(ids.split(512)):
            x = F.pad(y[:-1], (1, 0), value=1)[None].cuda()
            h = model.model(input_ids=x, num_loops=4)[0]
            for block in h[0].split(32):
                v, i = model.lm_head(block).float().topk(32, dim=-1)
                targets.append((v.cpu(), i.cpu()))
            s.tokens += len(y)
            if j % 8 == 0:
                print("teacher", s.tokens)
    finally:
        del seam.exit
    return [torch.cat(states[i::2]) for i in (0, 1)], tuple(
        torch.cat(z) for z in zip(*targets)
    )


def run(s, mode):
    import gc

    s.tokens = 0
    ids, report = corpus("validation", 33792)
    features, (v, i) = collect(s, ids)
    gc.collect()
    torch.cuda.empty_cache()
    n = 32768
    vocab = i[:n, 0].bincount(minlength=131072).topk(4096).indices
    reverse = torch.full((131072,), 4096, dtype=torch.long)
    reverse[vocab] = torch.arange(4096)
    labels = reverse[i]
    prob = (v / 1.2).softmax(-1)
    prob *= 0.65
    prob[:, 0] += 0.35
    for depth, raw in enumerate(features, 2):
        m = nn.Sequential(
            nn.Linear(3072, 1024), nn.GELU(), nn.Linear(1024, 4096)
        ).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=0.001, fused=True)
        x = F.layer_norm(raw.cuda(), (3072,))
        index = labels.cuda()
        target = prob.cuda()
        trace = []
        best = -1
        for epoch in range(12):
            m.train()
            for rows in torch.randperm(n, device="cuda").split(512):
                opt.param_groups[0]["lr"] = 0.0008 * (
                    0.55 + 0.45 * math.cos(math.pi * epoch / 12)
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = m(F.dropout(x[rows], 0.15))
                    logp = F.pad(z.float().log_softmax(-1), (0, 1))
                    loss = -(target[rows] * logp.gather(1, index[rows])).sum(1).mean()
                loss.backward()
                opt.step()
                s.tokens += len(rows)
            m.train(False)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                score = (m(x[n:]).argmax(-1) == index[n:, 0]).float().mean().item()
            trace.append(score)
            print(depth, epoch, score)
            if score > best:
                best = score
                state = {
                    k: t.detach().bfloat16().cpu() for k, t in m.state_dict().items()
                }
                state["vocab"] = vocab
                size = sum(t.nbytes for t in state.values())
                check(size < 15 * 2**20, "head budget")
                save_file(state, path(depth))
        report[str(depth)] = dict(bytes=size, trace=trace, fit=n, dev=len(ids) - n)
    save("distill-" + mode + ".json", report)
