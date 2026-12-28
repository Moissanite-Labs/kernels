"""Conditional next-symbol prediction on random four-instruction programs."""

import math
import torch
import torch.nn.functional as F
from torch import nn


V, OPS, D = 16, 8, 1536
STEPS, BATCH, N = 640, 64, 2048
THRESHOLD = 0.12


def examples():
    g = torch.Generator().manual_seed(938912)
    tables = torch.stack([torch.randperm(V, generator=g) for _ in range(OPS)])
    # Partition entire programs, including all possible starting symbols.
    pool = torch.randperm(OPS**4, generator=g)

    def make(ids, n):
        code = ids[torch.randint(len(ids), (n,), generator=g)]
        ops = (code[:, None] // (OPS ** torch.arange(4))) % OPS
        start = torch.randint(V, (n,), generator=g)
        hard = torch.arange(n) % 2 == 1
        parent = torch.arange(4)[None, :] * hard[:, None]
        labels = []
        for t in range(4):
            v = start if t == 0 else torch.where(hard, labels[-1], start)
            labels.append(tables[ops[:, t], v])
        return torch.cat(
            (start[:, None], ops, parent, torch.stack(labels, 1)), 1
        ).cuda()

    return make(pool[512:], STEPS * BATCH), make(pool[:512], N), tables.tolist()


class Query(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.root = nn.Embedding(V, D)
        self.operation = nn.Embedding(OPS, D)
        self.mix = nn.Sequential(
            nn.Linear(D, 4 * D, bias=False), nn.GELU(), nn.Linear(4 * D, D, bias=False)
        )
        self.read = nn.Linear(D, V, bias=False)
        self.residual = 0.05 if arm == "B" else 1.0

    def encode(self, x):
        return (
            self.root(x[:, :1]),
            self.operation(x[:, 1:5]),
            x[:, 5:9, None].expand(-1, -1, D),
        )

    def step(self, h, root, op, ptr):
        parent = torch.cat((root, h), 1).gather(1, ptr)
        z = self.mix(parent + op)
        return F.layer_norm(z + self.residual * h, (D,))

    def answer(self, h):
        return self.read(h[:, -1]).argmax(-1)

    def path(self, x, k):
        u = self.encode(x)
        h = torch.zeros_like(u[1])
        out = []
        for _ in range(k):
            h = self.step(h, *u)
            out.append(h)
        return out


def train(arm, seed, train):
    torch.manual_seed(seed)
    model = Query(arm).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025, fused=True)
    k = 2 if arm == "S" else 4
    for i, x in enumerate(train.split(BATCH)):
        opt.param_groups[0]["lr"] = (
            0.00025
            * min(1.0, (i + 1) / 30)
            * (0.55 + 0.45 * math.cos(i * math.pi / STEPS))
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.path(x, k)
            logits = model.read(h[-1])
            loss = F.cross_entropy(logits.reshape(-1, V), x[:, 9:].reshape(-1))
            if arm == "B":
                # Penalize motion only on states whose parents have settled.
                loss = loss + 0.1 * (
                    (h[1][::2] - h[0][::2]).square().mean()
                    + (h[3][:, :3] - h[2][:, :3]).square().mean()
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i % 200 == 0:
            print(arm, seed, i, float(loss.detach()), flush=True)
    return model.eval().requires_grad_(False).bfloat16()


def stats(z, y):
    loss = F.cross_entropy(z.float(), y, reduction="none")
    return dict(
        nll=loss.tolist(),
        pred=z.argmax(-1).tolist(),
        ppl=math.exp(loss.double().mean().item()),
        hard=int((z[1::2].argmax(-1) == y[1::2]).sum()),
    )


def change(h, prev):
    return (h.float() - prev.float()).square().mean((1, 2))


def evaluate(m, test, arm):
    preds = {}
    for x in test.split(64):
        layers = m.path(x, 2 if arm == "S" else 8)
        for i in [2] if arm == "S" else [2, 4, 8]:
            preds.setdefault(str(i), []).append(m.read(layers[i - 1][:, -1]))
            if i > 2 and arm == "B":
                take = change(layers[1], layers[0]) < THRESHOLD**2
                z = torch.where(take[:, None], layers[1][:, -1], layers[i - 1][:, -1])
                preds.setdefault("exit" + str(i), []).append(m.read(z))
    return {k: stats(torch.cat(v), test[:, -1]) for k, v in preds.items()}
