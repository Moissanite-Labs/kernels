import gc
import torch
from data import save, digest
from loops import train, examples, evaluate, THRESHOLD
from dispatch import Runner


def benchmark(s, models, test, batch, seed, single=False, warm=False):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Randomize within balanced blocks without using target values.
        g = torch.Generator().manual_seed(seed + 4000)
        perm = torch.cat(
            [
                torch.randperm(len(x), generator=g) + int(x[0])
                for x in torch.arange(len(test)).split(max(batch, 64))
            ]
        ).cuda()
        inputs = test[perm, :9].contiguous()
        restore = perm.argsort()
        names = ["shallow", "fixed", "adaptive"]
        runners = {
            k: Runner(
                models["S" if k == "shallow" else "B"],
                inputs,
                batch,
                k,
                THRESHOLD**2,
                stream,
                single,
            )
            for k in names
        }
        data = dict(order=perm.tolist(), runs=[])
        if warm:
            data["warmup"] = []
            for name in ("fixed", "adaptive"):
                row, _, _ = runners[name].measure(s, inputs, 2)
                row["name"] = name
                data["warmup"].append(row)
        for j in range(5):
            for name in names[:: 1 if j % 2 == 0 else -1]:
                row, y, f = runners[name].measure(s, inputs, 1 if batch == 1 else 16)
                row.update(name=name, round=j, pred=y[restore].tolist())
                if f is not None:
                    row.update(depth=(2 + 2 * f[restore]).tolist())
                print(seed, batch, j, name, row["tps"], row["energy_tok_per_j"])
                data["runs"].append(row)
    stream.synchronize()
    return data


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
        batches={},
    )
    models = {}
    for key in ("S", "A", "B"):
        m = train(key, seed, dataset)
        s.tokens += len(dataset) * 4
        with torch.inference_mode():
            q = evaluate(m, test, key)
            s.tokens += len(test)
            result["arms"][key] = dict(
                params=sum(p.numel() for p in m.parameters()), quality=q
            )
            print(key, {k: (z["ppl"], z["hard"]) for k, z in q.items()})
        models[key] = m
    with torch.inference_mode():
        for batch in (1, 64, 2048):
            result["batches"][str(batch)] = benchmark(s, models, test, batch, seed)
            save("equilibrium-" + mode + ".json", result)
            gc.collect()
            torch.cuda.empty_cache()
