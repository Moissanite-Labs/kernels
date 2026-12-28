"""Recurrent query refinement with causal memory independent of exit depth."""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from torch import nn

from data import check, digest, save, wiki

D, V, T, B, Q = 384, 8192, 128, 8, 0.10
SEED = 79231


def corpus():
    text, sha = wiki("train")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=V,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(text.splitlines(keepends=True), trainer=trainer)
    check(tok.get_vocab_size() == V, "vocabulary")
    samples = {}
    meta = {}
    for split in ("train", "validation", "test"):
        if split != "train":
            text, sha = wiki(split)
        # Tokenise by line for bounded host memory.
        ids = [
            i for line in text.splitlines(keepends=True) for i in tok.encode(line).ids
        ]
        x = torch.tensor(ids)
        samples[split] = x.cuda()
        meta[split] = dict(sha=sha, tokens=len(x), ids_sha=digest(x.numpy().tobytes()))
    return samples, meta


def linear(a, b):
    return nn.Linear(a, b, bias=False)


def heads(z):
    return z.view(*z.shape[:2], 6, 64).transpose(1, 2)


class SphericalHead(nn.Linear):
    def forward(self, h):
        return F.linear(h * math.sqrt(D), self.weight)


class LM(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.word = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.read = SphericalHead(D, V, bias=False) if arm == "C" else linear(D, V)
        self.mem = linear(D, 2 * D)
        self.query = nn.Sequential(nn.RMSNorm(D, eps=1e-5), linear(D, D))
        self.out = linear(D, D)
        self.ff = nn.Sequential(
            nn.RMSNorm(D, eps=1e-5), linear(D, 4 * D), nn.GELU(), linear(4 * D, D)
        )
        self.post = nn.RMSNorm(D, eps=1e-5, elementwise_affine=False)
        nn.init.normal_(self.word.weight, std=0.1)
        nn.init.normal_(self.pos.weight, std=0.015)
        nn.init.normal_(self.read.weight, std=0.02)

    def start(self, x, pos):
        h = self.post(self.word(x) + self.pos(pos))
        kv = tuple(map(heads, self.mem(h).chunk(2, -1)))
        return (F.normalize(h, dim=-1) if self.arm == "C" else h), kv

    def update(self, h, kv, prev, mask=None):
        unit = h
        if self.arm == "C":
            h = h * math.sqrt(D)
        att = F.scaled_dot_product_attention(
            heads(self.query(h)), *kv, attn_mask=mask, is_causal=mask is None
        )
        a = h + self.out(att.transpose(1, 2).reshape_as(h))
        proposed = self.post(a + self.ff(a))
        if self.arm == "C":
            if prev is None:
                return F.normalize(proposed, dim=-1)
            diff = proposed / math.sqrt(D) - unit
            tangent = diff - (diff * unit).sum(-1, keepdim=True) * unit
            change = tangent * (
                Q * prev / tangent.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
            ).clamp_max(1.0)
            return F.normalize(unit + change, dim=-1)
        if self.arm == "A" or prev is None:
            return proposed
        diff = proposed - h
        limit = Q * prev
        return h + diff * (
            limit / diff.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        ).clamp_max(1.0)

    def forward(self, x, depth):
        h, kv = self.start(x, torch.arange(x.shape[1], device=x.device))
        states = [h]
        prev = None
        for _ in range(depth):
            z = self.update(h, kv, prev)
            prev = (z - h).norm(dim=-1, keepdim=True)
            h = z
            states.append(h)
        return states


def train(s, m, train_ids):
    opt = torch.optim.AdamW(m.parameters(), lr=0.0006, fused=True)
    control = Path("loops-A.json")
    steps = 31200 if m.arm == "A" else json.loads(control.read_text())["steps"]
    gen = torch.Generator().manual_seed(SEED)
    offsets = torch.randint(len(train_ids) - T - 1, (50000, B, 1), generator=gen).cuda()
    indices = torch.arange(T + 1, device="cuda")
    trace = []

    def step(i):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = min(1.0, (i + 1) / 150) * 0.0006
        batch = train_ids[offsets[i] + indices]
        y = batch[:, 1:].flatten()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = m(batch[:, :-1], 4)

            def ce(h):
                return F.cross_entropy(m.read(h.flatten(0, 1)), y)

            loss = ce(hs[-1])
            obj = loss
            if m.arm != "A":
                diffs = torch.diff(torch.stack(hs), dim=0).square().mean(-1)
                if m.arm == "C":
                    diffs = diffs * D
                eq = diffs[1:].mean() + F.relu(diffs[1:] - 0.0064 * diffs[:-1]).mean()
                obj = loss + 0.1 * sum(ce(h) for h in hs[1:4]) + 2 * eq
        obj.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        return loss.detach()

    torch.cuda.synchronize()
    start = time.monotonic()
    i = 0
    while i < steps:
        loss = step(i)
        i += 1
        if i % 100 == 0:
            value = loss.item()
            elapsed = time.monotonic() - start
            check(math.isfinite(value), "training diverged")
            trace.append([i, value, elapsed])
            if i % 500 == 0 or i == 100:
                print(
                    m.arm, i, value, elapsed, torch.cuda.max_memory_allocated() / 2**20
                )
    torch.cuda.synchronize()
    end = time.monotonic()
    s.through(end)
    s.tokens = i * B * T
    from telemetry import energy

    return dict(
        steps=i,
        train_tokens=s.tokens,
        trace=trace,
        seconds=end - start,
        batches_sha=digest(offsets[:i].cpu().numpy().tobytes()),
        training=dict(
            start=start, end=end, **energy(s.samples, start, end, s.tokens, s.source)
        ),
    )


def run(s, arm):
    check(arm in ("A", "B", "C"), "arm")
    torch.manual_seed(SEED)
    data, meta = corpus()
    m = LM(arm).cuda()
    print("model ready", meta)
    stats = train(s, m, data["train"])
    stats.update(
        arm=arm, corpus=meta, params=sum(p.numel() for p in m.parameters()), seed=SEED
    )
    save(f"loops-{arm}.json", stats)
    torch.cuda.empty_cache()
    from loop_eval import evaluate

    with torch.inference_mode():
        evaluate(s, m.eval(), data, stats)
    save(f"loops-{arm}.json", stats)
