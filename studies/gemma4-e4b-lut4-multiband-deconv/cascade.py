from engine import *
from contextlib import ExitStack
import ridge, time


def run(data, arm):
    check(arm in ["B1", "B2"], "arm")
    ids, _ = batch(data["cal"])
    t, q = teacher().model, packed().model
    tx, tp = embed(t, ids)
    x, p = embed(q, ids)
    pos, pe = rope(t, tx)
    tk, sk = KVSharingDict(), KVSharingDict()
    deltas = {}
    audit = {}
    targets = {}

    def chunk(names, inp):
        fit = [ridge.fit(q.get_submodule(n), inp[:48], targets.pop(n)) for n in names]
        joint = int(sum(s for _, s, _ in fit).sum(0).argmin())
        for n, (d, s, b) in zip(names, fit):
            ind = int(s.sum(0).argmin())
            j = joint if arm == "B1" else ind
            scale = q.get_submodule(n).scales
            g = scale.size(1)
            gain = (1 + d[:, :, j]).clamp(0.75, 1.25)
            new = (scale.float() * gain).half()
            check(torch.isfinite(new).all() and torch.isfinite(s).all(), n)
            audit[n] = dict(
                chunk=names,
                independent=ind,
                pooled=joint,
                index=j,
                pair=ridge.grid(g)[j],
                grid=ridge.grid(g),
                sse_by_fold=(s + b[:, None]).tolist(),
                changed=int((new != scale).sum()),
                clipped=float((d[:, :, j].abs() > 0.25).float().mean()),
            )
            scale.copy_(new)
            deltas[n + ".scales_f16"] = new.cpu()

    for core in (q, t):
        push(core.per_layer_model_projection)
        push(core.per_layer_projection_norm)
    path = "per_layer_model_projection"
    targets[path] = t.per_layer_model_projection(tx[:48]).cpu()
    chunk([path], x)
    tp = t.project_per_layer_inputs(tx, tp)
    p = q.project_per_layer_inputs(x, p)
    start = time.monotonic()
    for i, (tl, ql) in enumerate(zip(t.layers, q.layers, strict=True)):
        prefix = f"layers.{i}."
        groups = [
            ["self_attn.q_proj"]
            + (["self_attn.k_proj", "self_attn.v_proj"] if i < 24 else []),
            ["self_attn.o_proj"],
            ["mlp.gate_proj", "mlp.up_proj"],
            ["mlp.down_proj"],
            ["per_layer_input_gate"],
            ["per_layer_projection"],
        ]
        push(tl)

        def capture(mod, args, out, key):
            targets[key] = out[:48].cpu()

        with ExitStack() as ctx:
            for group in groups:
                for name in group:
                    ctx.enter_context(
                        tl.get_submodule(name).register_forward_hook(
                            lambda m, a, y, key=prefix + name: capture(m, a, y, key)
                        )
                    )
            tx = step(tl, i, tx, tp, tk, pos, pe)
        pop(tl)
        push(ql)
        with ExitStack() as ctx:
            for group in groups:
                keys = [prefix + n for n in group]
                ctx.enter_context(
                    ql.get_submodule(group[0]).register_forward_pre_hook(
                        lambda m, a, keys=keys: chunk(keys, a[0])
                    )
                )
            x = step(ql, i, x, p, sk, pos, pe)
        pop(ql)
        check(not targets and torch.isfinite(x).all(), "cascade")
        print(
            arm,
            i,
            len(audit),
            round(time.monotonic() - start, 2),
            torch.cuda.max_memory_allocated() / 2**20,
        )
        save(RES / (arm + "_ridge.json"), audit)
    push(t.norm)
    check(
        set("model." + k for k in audit) == set(inventory()["projections"]),
        "active projections",
    )
    save_file(
        {"model." + k: v for k, v in deltas.items()}, str(TMP / (arm + ".safetensors"))
    )
    save_file(
        {"teacher": t.norm(tx).cpu().contiguous(), "tail": x.cpu().contiguous()},
        str(TMP / (arm + "_activations.safetensors")),
    )
    return dict(
        projections=len(audit),
        shared_kv=reference["sharing"]["reuse"],
        teacher_sha256=hash_tensor(t.norm(tx)),
        tail_sha256=hash_tensor(x),
        scales_sha256=sha(TMP / (arm + ".safetensors")),
        different_choices=sum(v["pooled"] != v["independent"] for v in audit.values()),
    )
