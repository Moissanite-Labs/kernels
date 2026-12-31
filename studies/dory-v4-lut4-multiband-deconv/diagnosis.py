"""Follow all four visits at physical layer 38. Evaluate only after CV selection."""

import torch
from experiment import ids, SPLITS, check, read, release, HERE
from scoring import head_weight, metrics, gaps
from lens import extract, predict
from traces import get, greedy


def compute_refs(src, data):
    weight = src.base["lm_head.weight"].cuda()
    return {
        k: torch.cat(
            [
                torch.nn.functional.linear(t.cuda(), weight).cpu()
                for t in get("hidden" + k, 8).flatten(0, 1).split(32)
            ]
        )
        for k in SPLITS
    }


def cavity(model, y, k):
    totals = torch.zeros(4, 2, dtype=torch.double, device="cuda")
    refs = [get("test" + k + str(p), 8) for p in range(4)]

    def capture(layer, args, kw, h):
        p = kw["loop_idx"]
        t = refs[p][start : start + 8].cuda().double()
        totals[p, 0] += (h.double() - t).square().sum()
        totals[p, 1] += t.square().sum()

    with model.model.layers[37].register_forward_hook(capture, with_kwargs=True):
        for start in range(0, len(y), 8):
            model.model(input_ids=ids(y[start : start + 8]), num_loops=4)
    return dict(
        relative=(totals[:, 0] / totals[:, 1]).sqrt().tolist(),
        absolute=(totals[:, 0] / refs[0].numel()).sqrt().tolist(),
    )


def score(model, data, refs, arm, report, teacher_seq, parent=None):
    info = report.setdefault("rmse", {})
    if parent is None:
        info[arm] = {k: cavity(model, data[k], k) for k in SPLITS}
    else:
        info[arm] = info[parent]
    hidden, _ = extract(model, {k: data[k] for k in SPLITS}, False)
    weight = head_weight(model)
    for k in SPLITS:
        q = report["quality"][k]
        if arm in ("p2", "m2"):
            q["A"] = read(HERE / "prior.json")["quality"][k]["raw"]
        m = metrics(predict(hidden[k], (), weight), refs[k], data[k])
        gaps(m, q["teacher"])
        if arm == "A":
            old = read(HERE / "prior.json")["quality"][k]["raw"]
            for field in ("ppl", "kl", "nll", "top1_pct"):
                check(
                    m[field] == old[field],
                    f"{arm} {k} {field}: {m[field]} vs {old[field]}",
                )
        q[arm] = m
        m["wins"] = sum(a[1] < b[1] for a, b in zip(m["windows"], q["A"]["windows"]))
        print(arm, k, m["ppl"], m["kl"], m["top1_pct"], m["wins"])
    del weight
    seq = greedy(model, data)
    for k, v in seq.items():
        eq = torch.tensor(v) == torch.tensor(teacher_seq[k])
        report.setdefault("greedy", {}).setdefault(arm, {})[k] = dict(
            tokens=v,
            exact=int(eq.all(1).sum()),
            matched=int(eq.sum()),
            total=eq.numel(),
        )
