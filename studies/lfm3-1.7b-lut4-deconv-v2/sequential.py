"""Causal sweeps over the live student, with explicit commit boundaries."""

import sys
from pathlib import Path
from contextlib import ExitStack

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import ridge
from common import (
    HERE,
    RES,
    calibration,
    install,
    path,
    ref,
    run,
    slots,
    store,
    student,
    teacher,
    val,
    read,
    fingerprint,
    sha,
)
from lut4 import check, fold_pair, groups, NORM

LAM = (0.05, 0.25)
GAMMA = (0.85, 0.92, 1.0)


def solve(gram, cross, lam):
    g = gram.size(-1)
    matrix = gram.clone()
    tau = gram.sum((-1, -2)).clamp_min(1e-20)
    matrix.diagonal(dim1=-2, dim2=-1).add_((lam / g) * tau[..., None])
    chol, info = torch.linalg.cholesky_ex(matrix)
    check(not info.any().item(), "ridge factorisation")
    v = torch.linalg.solve_triangular(chol, cross.unsqueeze(-1), upper=False)
    return torch.linalg.solve_triangular(chol.mT, v, upper=True).squeeze(-1)


def fit(mod, x, target, penalties, gamma):
    rows, g = mod.scales.shape
    tile = min(512, 32768 // g, max(8, 4194304 // (g * g)))
    cv = len(penalties) > 1
    losses = x.new_zeros(len(penalties), dtype=torch.float64)
    chunks = []
    for start in range(0, rows, tile):
        w = mod.rows(start, start + tile, x.dtype)
        c = len(w)
        # Each statistic uses one 12-window tile. CV excludes the held tile.
        gg, r, _ = map(
            torch.stack,
            zip(
                *(
                    ridge.stats(
                        x[f : f + 12], w, target[f : f + 12, :, start : start + c]
                    )
                    for f in range(0, 48, 12)
                )
            ),
        )
        gram, rhs = (ridge.folds(gg), ridge.folds(r)) if cv else (gg.sum(0), r.sum(0))
        proposals = []
        for j, lam in enumerate(penalties):
            d = solve(gram, rhs, lam).clamp(-0.25, 0.25) * gamma
            if cv:
                held = d[:-c].unsqueeze(-1)
                loss = held * (
                    gg.flatten(0, 1) @ held - 2 * r.flatten(0, 1).unsqueeze(-1)
                )
                losses[j] += loss.sum(dtype=torch.float64)
            proposals.append(d[-c:].clone())
        chunks.append(torch.stack(proposals, -1))
    return torch.cat(chunks), losses


def commit(base, current, delta):
    proposal = current.double() * (1 + delta.double())
    gain = (proposal - base.double()) / base.double().clamp_min(1e-30)
    return fold_pair(base, gain)[0]


def sweep(t, m, ids, schedule, gamma, mode="layer"):
    """Layer mode probes with old scales then replays. Block mode commits in pre-hooks."""
    base = slots("A")
    outputs = {NORM: base[NORM]}
    trace = []

    def process(i, layer, args, kw):
        check(i == len(trace) and kw.get("cache") is None, "causal order")
        names = groups(m.config.layer_types[i])
        penalties = LAM if schedule is None else [schedule[i]]
        pending = {}
        loss = torch.zeros(len(penalties), device=ids.device, dtype=torch.float64)
        seen = []

        def write(k, p, delta):
            key = k + ".scales_f16"
            new = commit(base[key].to(ids.device), p.scales, delta)
            outputs[key] = new.cpu()
            if mode != "jacobi":
                p.scales.copy_(new)

        def capture(group, x):
            check(group == names[len(seen)], "projection order")
            seen.append(group)
            x = x[:48]
            batch = []
            for n in group:
                k = f"model.layers.{i}.{n}"
                mod = m.get_submodule(k)
                w = t.get_submodule(k).weight.to(x.device)
                y = torch.nn.functional.linear(x, w)
                if mode == "jacobi":
                    d, scores, _ = ridge.fit(mod, x, y)
                    batch.append((k, mod, d, scores))
                else:
                    d, scores = fit(mod, x, y, penalties, gamma)
                    loss.add_(scores)
                    if mode == "block":
                        check(len(penalties) == 1, "schedule")
                        write(k, mod, d[..., 0])
                    else:
                        pending[k] = (mod, d)
                del w, y
            if mode == "jacobi":
                j = int(sum(row[3] for row in batch).sum(0).argmin())
                for k, mod, d, _ in batch:
                    write(k, mod, d[:, :, j].double().clamp(-0.25, 0.25))

        with ExitStack() as hooks:
            for group in names:
                mod = layer.get_submodule(group[0])
                hooks.enter_context(
                    mod.register_forward_pre_hook(
                        lambda p, a, g=group: capture(g, a[0])
                    )
                )
            # Direct forward avoids recursively invoking this layer pre-hook.
            result = layer.forward(*args, **kw)
        check(seen == names and torch.isfinite(loss).all(), "group coverage")
        j = int(loss.argmin())
        for k, (mod, delta) in pending.items():
            write(k, mod, delta[..., j])
        trace.append(
            dict(
                layer=i,
                penalty=penalties[j],
                cv_delta=loss.tolist(),
                groups=len(seen),
                committed=len(outputs) - 1,
            )
        )
        print(mode, i, penalties[j], len(outputs) - 1, flush=True)
        return result

    with ExitStack() as hooks:
        for i, layer in enumerate(m.model.layers):
            if mode == "layer":

                def probe(layer, args, kw, i=i):
                    process(i, layer, args, kw)

                hooks.enter_context(
                    layer.register_forward_pre_hook(probe, with_kwargs=True)
                )
            else:
                # A block sweep executes once, so each next group sees the new inputs.
                from unittest.mock import patch

                original = layer.forward

                def forward(*args, i=i, layer=layer, original=original, **kw):
                    with patch.object(layer, "forward", original):
                        return process(i, layer, args, kw)

                hooks.enter_context(patch.object(layer, "forward", forward))
        m.model(ids, use_cache=False)
    check(len(trace) == 24 and len(outputs) == 154, "coverage")
    return outputs, trace


def jacobi(t, m, ids):
    return sweep(t, m, ids, [LAM[0]] * 24, 1, "jacobi")[0]


def rank(records):
    return min(records, key=lambda k: records[k]["kl"])


def previous(stage):
    r = read(RES / (stage + ".json"))
    check(r["protocol_sha256"] == sha(HERE / "PROTOCOL.md"), stage)
    return r["result"]


def grid(stage):
    _, ids = calibration()
    h = ref()
    t, m = teacher(), student()
    records = {}

    def attempt(name, source, schedule, gamma, mode="layer"):
        print(name, source, gamma, flush=True)
        install(m, slots(source))
        d, trace = sweep(t, m, ids, schedule, gamma, mode)
        store(name, d)
        install(m, d)
        score = val(m, ids, h, 48)
        records[name] = dict(
            kl=score,
            source=source,
            gamma=gamma,
            mode=mode,
            penalties=[r["penalty"] for r in trace],
            trace=trace,
            sha256=sha(path(name)),
        )
        print(name, score, flush=True)

    if stage == "scalar":
        fingerprint(path("A"), previous("start")["pins"]["controls"]["A"])
        for i, lam in enumerate(LAM):
            for j, gamma in enumerate(GAMMA):
                attempt(f"s{i}{j}", "A", [lam] * 24, gamma)
    elif stage == "adaptive":
        first = previous("scalar")
        best = rank(first)
        attempt("layer_cv", "A", None, first[best]["gamma"])
        best = rank(first | records)
        chosen = (first | records)[best]
        fingerprint(path(best), chosen["sha256"])
        store("GS1", slots(best))
        records["GS1"] = dict(chosen, selected=best, sha256=sha(path("GS1")))
    else:
        first = previous("adaptive")["GS1"]
        fingerprint(path("GS1"), first["sha256"])
        for j, gamma in enumerate(GAMMA):
            attempt("GS2" if j == 2 else f"d{j}", "GS1", first["penalties"], gamma)
        best = rank({k: records[k] for k in ("d0", "d1")})
        store("GS2_damp", slots(best))
        records["GS2_damp"] = dict(
            records[best], selected=best, sha256=sha(path("GS2_damp"))
        )
        attempt("GS_block", "A", first["penalties"], first["gamma"], "block")
    return records


if __name__ == "__main__":
    stage = sys.argv[1]
    check(stage in ("scalar", "adaptive", "second"), "stage")
    run(stage, lambda: grid(stage))
