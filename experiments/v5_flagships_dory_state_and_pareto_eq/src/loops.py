"""Conditional next-symbol prediction on random four-instruction programs."""

import math
import torch
import torch.nn.functional as F
from torch import nn
from data import save, timed, digest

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


def benchmark(s, m, test, arm, report, pipelined=False):
    # A single query goes through the network at a time, including the gate sync.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = test[:1].clone()
        out = torch.empty((), device="cuda", dtype=torch.long)
        stage = torch.empty((1, 4, D), device="cuda", dtype=torch.bfloat16)
        score = torch.empty((), device="cuda")
        inputs = tuple(a.contiguous().clone() for a in m.encode(x))

        def fixed(k):
            out.copy_(m.read(m.path(x, k)[-1][:, -1]).argmax())

        def begin():
            for buf, val in zip(inputs, m.encode(x)):
                buf.copy_(val)
            h = m.step(torch.zeros_like(stage), *inputs)
            z = m.step(h, *inputs)
            stage.copy_(z)
            score.copy_(change(z, h)[0])

        def finish(k):
            z = stage
            for _ in range(k):
                z = m.step(z, *inputs)
            out.copy_(m.read(z[:, -1]).argmax())

        def graph(fn):
            for _ in range(3):
                fn()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn()
            return graph

        k = 2 if arm == "S" else 4
        full = graph(lambda: fixed(k))
        if arm == "B":
            gate = graph(begin)
            yes = graph(lambda: finish(0))
            no = graph(lambda: finish(2))
        if pipelined:
            # Keep both sets of captured addresses alive up to the last replay.
            slots = []
            for slot in range(2):
                if slot:
                    inputs = tuple(a.clone() for a in inputs)
                    stage = stage.clone()
                    score = score.clone()
                    gate = graph(begin)
                    yes = graph(lambda: finish(0))
                    no = graph(lambda: finish(2))
                host = torch.empty((), pin_memory=True)
                event = torch.cuda.Event()
                slots.append((gate, yes, no, score, host, event, inputs, stage))

            def start(i):
                gate, _, _, device, host, event, _, _ = slots[i % 2]
                x.copy_(pairs[i][0])
                gate.replay()
                host.copy_(device, non_blocking=True)
                event.record(stream)

            def drain(i):
                _, yes, no, _, host, event, _, _ = slots[i % 2]
                event.synchronize()
                take = host.item() < THRESHOLD**2
                (yes if take else no).replay()
                pairs[i][1].copy_(out)
                return 2 if take else 4

        dest = torch.empty(N, dtype=torch.long, device="cuda")
        pairs = list(zip(test.split(1), dest.unbind()))
        names = ["fixed", "adaptive"] if arm == "B" else ["fixed"]
        report["runs"] = []
        for j in range(5):
            for name in names[:: 1 if j % 2 == 0 else -1]:
                passes = []

                def generate():
                    if pipelined and name == "adaptive":
                        start(0)
                        for i in range(1, N):
                            start(i)
                            passes.append(drain(i - 1))
                        passes.append(drain(N - 1))
                        return
                    for item, y in pairs:
                        x.copy_(item)
                        if name == "fixed":
                            full.replay()
                            passes.append(k)
                        else:
                            gate.replay()
                            take = score.item() < THRESHOLD**2
                            (yes if take else no).replay()
                            passes.append(2 if take else 4)
                        y.copy_(out)

                row = timed(s, N, generate)
                row.update(name=name, passes=passes, pred=dest.tolist())
                report["runs"].append(row)
                print(
                    arm,
                    j,
                    name,
                    round(row["tps"], 2),
                    round(row["energy_tok_per_j"], 3),
                    sum(passes) / N,
                )
    stream.synchronize()


def run(s, mode):
    seed = int(mode)
    dataset, test, tables = examples()
    s.tokens = 0
    result = dict(
        seed=seed,
        tables=tables,
        test=test.tolist(),
        training_hash=digest(dataset.cpu().numpy().tobytes()),
        train_rows=len(dataset),
        threshold=THRESHOLD,
        arms={},
    )
    for arm in ("S", "A", "B"):
        m = train(arm, seed, dataset)
        s.tokens += len(dataset) * 4
        with torch.inference_mode():
            r = result["arms"][arm] = dict(
                params=sum(p.numel() for p in m.parameters()),
                quality=evaluate(m, test, arm),
            )
            s.tokens += N
            print({k: (v["ppl"], v["hard"]) for k, v in r["quality"].items()})
            benchmark(s, m, test, arm, r)
        save("tasks-" + mode + ".json", result)
        del m
