"""Causal language modelling and batch-one rolling next-token inference."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from data import check, digest, save, wiki
from dispatch import Runner
from losses import compact

WIDTH, VOCAB, CONTEXT = 1024, 4096, 128
BATCH, TEST_SIZE = 16, 2048


def samples():
    text, train_hash = wiki("train")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        text.splitlines(keepends=True),
        trainer=trainers.BpeTrainer(
            vocab_size=VOCAB,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    check(tok.get_vocab_size() == VOCAB, "vocabulary")

    def stream(text):
        ids = []
        for line in text.splitlines(keepends=True):
            ids.extend(tok.encode(line).ids)
        return torch.tensor(ids, dtype=torch.long)

    ids = stream(text)
    splits = {}

    def record(part, sha, data):
        splits[part] = dict(
            sha=sha, ids=digest(data.numpy().tobytes()), tokens=len(data)
        )
        return data.cuda()

    train = record("train", train_hash, ids)

    def other(part):
        text, sha = wiki(part)
        return record(part, sha, stream(text))

    return train, other("validation"), other("test"), splits


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        nn.init.normal_(self.embed.weight, std=0.015)
        self.pos = nn.Parameter(torch.randn(1, CONTEXT, WIDTH) * 0.01)
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 4 * WIDTH, bias=False),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH, bias=False),
        )
        self.norm = nn.LayerNorm(WIDTH)

    def step(self, h):
        b, n, d = h.shape
        q, k, v = (
            self.qkv(self.attn_norm(h))
            .reshape(b, n, 3, d // 64, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + 0.25 * self.out(a.transpose(1, 2).reshape(b, n, d))
        return h + 0.25 * self.ff(h)

    def path(self, x, k):
        h = self.embed(x) + self.pos
        states = []
        for _ in range(k):
            h = self.step(h)
            states.append(h)
        return states

    def read(self, h):
        return F.linear(self.norm(h), self.embed.weight)

    def confidence(self, z):
        first, second = z.float().topk(2).values.unbind(-1)
        return first - second


def windows(ids):
    return ids.unfold(0, CONTEXT + 1, CONTEXT)


def train(key, seed, ids, s):
    torch.manual_seed(seed)
    m = Model().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0004, fused=True)
    data = windows(ids)
    batches = data[torch.randperm(len(data), device="cuda")].split(BATCH)
    trace = []
    for i, b in enumerate(batches):
        opt.param_groups[0]["lr"] = (
            0.0004
            * min(1.0, (i + 1) / 60)
            * (0.55 + 0.45 * math.cos(math.pi * i / len(batches)))
        )
        opt.zero_grad(set_to_none=True)
        y = b[:, 1:].reshape(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.path(b[:, :-1], 2 if key == "A" else 4)
            loss = F.cross_entropy(m.read(h[-1]).reshape(-1, VOCAB), y)
            if key == "C":
                early = F.cross_entropy(m.read(h[1]).reshape(-1, VOCAB), y)
                # Penalize the squared residual of the final fixed-point update.
                eq = (h[3] - h[2]).square().mean()
                loss = 0.35 * early + 0.65 * loss + 0.1 * eq
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        s.tokens += len(y)
        if i % 100 == 0 or i == len(batches) - 1:
            point = [i, loss.detach().item()]
            trace.append(point)
            print(key, seed, point, flush=True)
    return m.train(False).requires_grad_(False).bfloat16(), trace


def score(s, model, ids, key):
    losses = []
    for b in windows(ids).split(BATCH):
        states = model.path(b[:, :-1], 2 if key == "A" else 4)
        y = b[:, 1:].reshape(-1)

        def nll(z):
            return F.cross_entropy(z.float(), y, reduction="none")

        last = nll(model.read(states[-1]).flatten(0, 1))
        row = [last]
        if key == "C":
            z = model.read(states[1]).flatten(0, 1)
            row.extend((nll(z), model.confidence(z)))
        losses.append(torch.stack(row).cpu())
        s.tokens += len(y)
    return torch.cat(losses, 1)


def policies(stats, limits):
    late, early, margins = stats
    return {
        k: dict(
            ppl=math.exp(torch.where(margins >= v, early, late).double().mean().item()),
            exits=int((margins >= v).sum()),
        )
        for k, v in limits.items()
    }


def run(s, mode):
    seed = int(mode)
    trainset, val, test, splits = samples()
    report = dict(seed=seed, splits=splits, trace={}, full={}, runs=[], rolling={})
    s.tokens = 0
    arms = {}
    for key in "ABC":
        arms[key], report["trace"][key] = train(key, seed, trainset, s)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        report["params"] = {
            k: sum(p.numel() for p in m.parameters()) for k, m in arms.items()
        }
        dev = score(s, arms["C"], val, "C")
        limits = {
            "C" + str(q): torch.quantile(dev[2], 1 - q / 100).item()
            for q in (25, 50, 65, 80)
        }
        report["limits"] = limits
        report["dev"] = policies(dev, limits)
        # Pick the greatest coverage within 1.5 percent of the deep control.
        base = math.exp(score(s, arms["B"], val, "B")[0].double().mean().item())
        report["dev_base"] = base
        good = [k for k, v in report["dev"].items() if v["ppl"] <= 1.015 * base]
        report["selected"] = (
            good[-1] if good else min(limits, key=lambda k: report["dev"][k]["ppl"])
        )
        raw = {"validation": dev.tolist()}
        for key, model in arms.items():
            scores = score(s, model, test, key)
            raw[key] = scores.tolist()
            if key == "C":
                report["full"].update(policies(scores, limits))
            else:
                report["full"][key] = dict(
                    ppl=math.exp(scores[0].double().mean().item())
                )
        report["losses"] = compact(raw)
        del raw
        print(report["full"])
        rolling = test[131072:].unfold(0, CONTEXT + 1, 1)[:TEST_SIZE]
        inputs = rolling[:, :-1].contiguous()
        targets = rolling[:, -1]
        check(len(inputs) == TEST_SIZE, "test length")
        report["targets"] = targets.tolist()
        runners = {
            name: Runner(
                arms[name[0]], inputs, 4 if name == "B" else 2, limits.get(name), stream
            )
            for name in ["A", "B", *limits]
        }
        report["warm_parity"] = {}
        for policy, runner in runners.items():
            _, observed, flags = runner.measure(s, inputs[:512], 1)
            model = arms[policy[0]]
            for slot in range(16):
                path = model.path(inputs[slot : slot + 1], 2 if policy == "A" else 4)
                if flags is not None:
                    z = model.read(path[1][:, -1])
                    deep = model.confidence(z).item() < limits[policy]
                    check(flags[slot].item() == int(deep), "flag mismatch")
                    if not deep:
                        path = path[:2]
                expected = model.read(path[-1][:, -1])
                check(
                    torch.equal(observed[slot : slot + 1], expected),
                    "dispatch mismatch",
                )
            report["warm_parity"][policy] = 16
        for j in range(5):
            names = list(runners)
            for name in names[j:] + names[:j]:
                row, z, flags = runners[name].measure(s, inputs, 1)
                nll = F.cross_entropy(z.float(), targets, reduction="none")
                q = dict(nll=nll.tolist(), pred=z.argmax(-1).tolist())
                if flags is not None:
                    q["depth"] = (2 + 2 * flags).tolist()
                check(report["rolling"].setdefault(name, q) == q, "dispatch repeat")
                row.update(name=name, round=j)
                report["runs"].append(row)
                print(
                    j,
                    name,
                    math.exp(nll.double().mean().item()),
                    row["tps"],
                    row["energy_tok_per_j"],
                )
            save("language-" + mode + ".json", report)
    stream.synchronize()
