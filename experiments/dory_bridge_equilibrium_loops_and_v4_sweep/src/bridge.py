"""Fit three maps per early seam. The Dory model stays frozen throughout."""

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data import check, digest, save, wiki
from gates import analyse, choose, features, measure, summary, unpack

ROOT = Path.home() / "hf-releases/dory-2.0-4b-spheremap-v4-lut4"
sys.path.append(str(ROOT))
import dory_lut4_v4 as runtime


def tail(net, x):
    c = net.loop_conditions(4)[4]
    check(len(net.layers[38:]) == 14, "output depth")
    for layer in net.layers[38:]:
        x = layer(x, cond=c, slot=layer.layer_idx)
    return net.norm_f(x)


def capture(net, y):
    states = []
    seam = net.loop_seam
    original = seam.exit

    def hook(x, *args):
        if not states:
            states.append(x.cpu())
        z = original(x, *args)
        states.append(z.cpu())
        return z

    seam.exit = hook
    try:
        h = net(input_ids=F.pad(y[:-1], (1, 0), value=1)[None].cuda(), num_loops=4)[0]
    finally:
        del seam.exit
    check(
        len(states) == 5 and torch.equal(tail(net, states[-1].cuda()), h), "tail replay"
    )
    return torch.cat(states, dim=0).float(), h[0].cpu()


def fit(x, y, query):
    # Row vectors. The null-space completion follows the full CPU SVD.
    a, b = x.mean(0), y.mean(0)
    X, Y = x - a, y - b
    Z = query - a
    u, d, vt = torch.linalg.svd(X.T @ Y, full_matrices=True)
    scale = d.sum() / X.square().sum()
    mapped = dict(identity=query, orthogonal=b + scale * ((Z @ u) @ vt))
    del u, d, vt
    # Whiten the residual target by the ridge hat matrix, then retain the
    # leading output directions of the augmented least squares fit.
    u, d, vt = torch.linalg.svd(X, full_matrices=False)
    lam = 0.01 * d.square().mean()
    projected = u.T @ (Y - X)
    _, _, basis = torch.linalg.svd(
        projected * (d / (d.square() + lam).sqrt())[:, None], full_matrices=False
    )
    correction = (Z @ vt.T) * (d / (d.square() + lam))
    for r in (64, 256):
        v = basis[:r]
        mapped[f"ridge{r}"] = Z + b + (correction @ (projected @ v.T)) @ v
    return mapped, dict(scale=float(scale), ridge=float(lam))


def compare(m, x, ref, y):
    parts = []
    for i in range(0, 512, 32):
        sl = slice(i, i + 32)
        z = m.lm_head(x[sl].cuda()).float()
        p = m.lm_head(ref[sl].cuda()).float().log_softmax(-1)
        q = z.log_softmax(-1)
        top = z.topk(2).values
        parts.append(
            torch.stack(
                (
                    z.argmax(-1),
                    top[:, 0] - top[:, 1],
                    (p.exp() * (p - q)).sum(-1, dtype=torch.double),
                    -q.gather(1, y[sl, None].cuda()).flatten(),
                )
            ).cpu()
        )
        del z, p, q
    return dict(zip(("top", "margin", "kl", "nll"), torch.cat(parts, dim=1).numpy()))


def run(s, mode):
    check(mode == "dory", "mode")
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with (ROOT / "model.safetensors").open("rb") as fp:
        weights_sha = hashlib.file_digest(fp, "sha256").hexdigest()
    check(
        weights_sha
        == "58042494b1ed744d2aa2bf0e50cb095127e6d30e18afe3cb06068e13ecdfccee",
        "frozen model",
    )
    m = runtime.load_packed(ROOT, "cuda")
    all_states = []
    refs = []
    labels = []
    report = {"splits": {}, "fit": [], "probes": {}}
    for split, n in (("validation", 2560), ("test", 512)):
        text, sha = wiki(split)
        ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids[:n])
        report["splits"][split] = dict(
            sha=sha, ids_sha=digest(ids.numpy().tobytes()), count=n
        )
        for y in ids.split(512):
            states, h = capture(m.model, y)
            all_states.append(states)
            refs.append(h)
            labels.append(y)
    report["weights_sha"] = weights_sha
    report["seam_hashes"] = [
        [digest(x.bfloat16().view(torch.int16).numpy().tobytes()) for x in window]
        for window in all_states
    ]
    s.tokens = 3072
    train = torch.cat(all_states[:4], dim=1).double()
    query = torch.cat(all_states[4:], dim=1).double()
    check(train.shape == (5, 2048, 3072), "fit dimensions")
    delta = torch.diff(query, dim=0).norm(dim=-1).numpy()
    rows = {}
    for k in range(1, 4):
        mapped, meta = fit(train[k], train[4], query[k])
        report["fit"].append(meta)
        for name, z in mapped.items():
            for j, block in enumerate(z.split(512)):
                h = tail(m.model, block.bfloat16()[None].cuda())[0].cpu()
                rows.setdefault(name, [[], []])[j].append(
                    compare(m, h, refs[4 + j], labels[4 + j])
                )
        print(k, meta, torch.cuda.max_memory_allocated() / 2**20)
    final = [compare(m, x, x, y) for x, y in zip(refs[4:], labels[4:])]
    for name, pair in rows.items():
        cal, test = [
            features(part + [final[j]], delta[:, j * 512 : (j + 1) * 512])
            for j, part in enumerate(pair)
        ]
        save(f"positions-{name}.json", dict(validation=unpack(cal), test=unpack(test)))
        report["probes"][name] = dict(
            exits=summary(test),
            gates=analyse(cal, test),
            oracle=measure(test, choose(1 - test["flip"], 0)),
        )
        print(name, summary(test))
    save("dory.json", report)
