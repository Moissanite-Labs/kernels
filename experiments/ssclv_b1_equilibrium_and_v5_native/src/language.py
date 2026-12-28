"""Next-subword prediction with an eight-token context and a shared update."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from data import check, digest, save, wiki
from dispatch import Runner

WIDTH, VOCAB, CONTEXT = 512, 4096, 8
STEPS, BATCH, EVAL = 2048, 128, 4096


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
    step_ids = torch.randperm(
        len(ids) - CONTEXT, generator=torch.Generator().manual_seed(29511)
    )[: STEPS * BATCH]
    train = ids.unfold(0, CONTEXT + 1, 1)[step_ids].contiguous()
    splits = {"train": dict(sha=train_hash, examples=digest(train.numpy().tobytes()))}

    def sample(split, offset):
        text, sha = wiki(split)
        ids = stream(text)[offset : offset + EVAL + CONTEXT]
        splits[split] = dict(sha=sha, offset=offset, ids=digest(ids.numpy().tobytes()))
        data = ids.unfold(0, CONTEXT + 1, 1).contiguous()
        check(len(data) == EVAL, "targets")
        return data.cuda()

    return train.cuda(), sample("validation", 16384), sample("test", 131072), splits


class TextModel(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH // CONTEXT)
        self.mix = nn.Sequential(
            nn.Linear(WIDTH, WIDTH * 4, bias=False),
            nn.GELU(),
            nn.Linear(WIDTH * 4, WIDTH, bias=False),
        )
        self.read = nn.Linear(WIDTH, VOCAB, bias=False)
        self.residual = 0.05 if key == "B" else 1.0

    def encode(self, x):
        z = self.embed(x).reshape(-1, WIDTH)
        return z, z

    def step(self, h, z, unused):
        return F.layer_norm(self.mix(z + 0.4 * h) + self.residual * h, (WIDTH,))

    def answer(self, h):
        return self.read(h)

    def path(self, x, depth):
        args = self.encode(x)
        h = torch.zeros_like(args[1])
        result = []
        for _ in range(depth):
            h = self.step(h, *args)
            result.append(h)
        return result


def train(key, seed, data):
    torch.manual_seed(seed)
    m = TextModel(key).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, fused=True)
    for i, b in enumerate(data.split(BATCH)):
        opt.param_groups[0]["lr"] = (
            0.001
            * min(1.0, (i + 1) / 64)
            * (0.55 + 0.45 * math.cos(math.pi * i / STEPS))
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.path(b[:, :-1], 2 if key == "S" else 4)
            loss = F.cross_entropy(m.answer(h[-1]), b[:, -1])
            if key == "B":
                loss = loss + 0.1 * (h[-1] - h[-2]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if i % 512 == 0:
            print(seed, key, i, loss.detach().item())
    return m.eval().requires_grad_(False).bfloat16()


def run(s, mode):
    seed = int(mode)
    trainset, val, test, splits = samples()
    result = dict(
        seed=seed,
        splits=splits,
        train=len(trainset),
        targets=test[:, -1].tolist(),
        quality={},
        runs=[],
    )
    s.tokens = 0
    models = {}
    for key in ("S", "A", "B"):
        models[key] = train(key, seed, trainset)
        s.tokens += len(trainset)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        a, h = models["B"].path(val[:, :-1], 2)
        change = (a.float() - h.float()).square().mean(-1)
        limit = change.median().item()
        result.update(
            limit=limit,
            params=sum(p.numel() for p in models["B"].parameters()),
            motion=change.tolist(),
        )
        s.tokens += len(val)
        inputs = test[:, :-1].contiguous()
        options = dict(
            S2="shallow",
            A4="fixed",
            A8="eight",
            B2="shallow",
            B4="fixed",
            B8="eight",
            Bexit="adaptive",
        )
        runners = {
            name: Runner(models[name[0]], inputs, 1, key, limit, stream, True)
            for name, key in options.items()
        }
        for j in range(3):
            for name in list(options)[j:] + list(options)[:j]:
                row, z, f = runners[name].measure(s, inputs, 1)
                nll = F.cross_entropy(z.float(), test[:, -1], reduction="none")
                q = dict(nll=nll.tolist(), pred=z.argmax(-1).tolist())
                if f is not None:
                    q["depth"] = (2 + 2 * f).tolist()
                check(result["quality"].setdefault(name, q) == q, "repeat drift")
                row.update(name=name, round=j)
                result["runs"].append(row)
                print(
                    seed,
                    j,
                    name,
                    math.exp(nll.double().mean().item()),
                    row["tps"],
                    row["energy_tok_per_j"],
                )
        save("language-" + mode + ".json", result)
    stream.synchronize()
