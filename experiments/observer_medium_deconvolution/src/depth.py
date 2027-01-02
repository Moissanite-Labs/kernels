"""Next-symbol prediction on causal pointer chains with a fixed attention mask."""

import torch
from torch import nn
from torch.nn import functional as F
from data import check, digest, save
from dispatch import Runner

D, V, N, BATCH, STEPS = 256, 32, 128, 64, 400


def samples(seed, n):
    rng = torch.Generator().manual_seed(seed)

    def draw(low, high, *shape):
        return torch.randint(low, high, shape, generator=rng)

    # Each token is either a literal or a backward offset. Offset zero
    # denotes a literal, whose value the model embeds at that position.
    pos = torch.arange(N).expand(n, N)
    back = torch.minimum(pos, draw(0, 25, n, N))
    values = draw(1, V + 1, n, N)
    hops = 1 + draw(0, 2, n) + 2 * (draw(0, 100, n) < 35).long()
    idx = torch.arange(n)
    target = pos[:, -1].clone()
    for step in range(4):
        active = step < hops
        delta = draw(1, 25, n)
        back[idx[active], target[active]] = delta[active]
        target -= active * delta
    back[idx, target] = 0
    y = values[idx, target] - 1
    x = torch.stack((values.masked_fill(back != 0, 0), pos - back), -1).contiguous()
    return x.cuda(), y.cuda(), hops.cuda(), digest(x.numpy().tobytes())


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V + 1, D, padding_idx=0)
        self.alpha = nn.Parameter(torch.tensor(0.05))
        self.norm = nn.RMSNorm(D, eps=1e-5)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(
            nn.RMSNorm(D, eps=1e-5),
            nn.Linear(D, 3 * D, bias=False),
            nn.SiLU(),
            nn.Linear(3 * D, D, bias=False),
        )
        self.head = nn.Linear(D, V, bias=False)

    def step(self, h, inputs):
        # Exact sparse softmax over the parent and an all-zero sink.
        index = inputs[:, :, 1, None].expand(-1, -1, D)
        q, k, v = self.qkv(self.norm(h)).chunk(3, -1)
        shape = (*h.shape[:2], D // 64, 64)
        score = (q * k.gather(1, index)).view(shape).sum(-1, keepdim=True) / 8
        z = (score.sigmoid() * v.gather(1, index).view(shape)).reshape_as(h)
        a = self.proj(z)
        return h + self.alpha.tanh() * (a + self.ff(a))

    def path(self, inputs, depth):
        h = self.embed(inputs[:, :, 0])
        out = []
        for _ in range(depth):
            h = self.step(h, inputs)
            out.append(h)
        return out

    def read(self, h):
        return 6 * F.linear(
            F.normalize(h.float(), dim=-1),
            F.normalize(self.head.weight.float(), dim=-1),
        )

    def confidence(self, z):
        a, b = z.topk(2).values.unbind(-1)
        return a - b


def train(key, seed, data, s):
    torch.manual_seed(seed)
    model = Model().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    trace = []
    for j, (x, y) in enumerate(
        zip(data[0].split(BATCH), data[1].split(BATCH), strict=True)
    ):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            path = model.path(x, 2 if key == "A" else 4)

        def loss(t, y=y):
            return F.cross_entropy(model.read(t[:, -1]), y)

        cost = loss(path[-1])
        if key == "C":
            cost = 0.65 * cost + 0.35 * loss(path[1])
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        s.tokens += len(x)
        if j % 50 == 49:
            trace.append([j + 1, cost.item(), model.alpha.item()])
    print("trained", key, trace[-1])
    return model.eval(), trace
