"""Compare projection outputs on the unchanged checkpoint and the first four contexts."""

import sys, pathlib, torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from experiment import Source, inputs, ids, release
from contextlib import ExitStack


@torch.no_grad()
def run():
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(20261226)
    src = Source("hybrid")
    data = inputs(src, {})
    x = ids(data["eval_in"][:4])

    def compute(m):
        rows = {}
        with ExitStack() as stack:

            def save(k):
                def hook(layer, args, out):
                    if k not in rows and isinstance(out, torch.Tensor):
                        rows[k] = out.detach().cpu()

                return hook

            for name, mod in m.named_modules():
                if (
                    name.startswith("model.layers.0.")
                    or name == "model.embed_tokens"
                    or name.count(".") == 2
                    and "layers" in name
                ):
                    stack.enter_context(mod.register_forward_hook(save(name)))
            rows["output"] = m.model(input_ids=x, num_loops=4)[0].cpu()
        return rows

    ref = compute(src.load("v4", True)[0])
    del x
    release()
    x = ids(data["eval_in"][:4])
    m = src.rt.load_packed(src.root, device="cuda")

    def compare(label):
        values = compute(m)
        for key, t in ref.items():
            d = values[key]
            if not torch.equal(t, d):
                print(
                    label,
                    "first",
                    key,
                    d.shape,
                    (t != d).sum().item(),
                    (t.float() - d.float()).abs().max().item(),
                )
                break
        a, b = values["output"], ref["output"]
        print(
            label,
            "output",
            torch.equal(a, b),
            (a != b).sum().item(),
            (a.float() - b.float()).abs().max().item(),
        )

    compare("original")
    import inspect

    cls = src.rt.PackedLinear
    from textwrap import dedent

    s = dedent(inspect.getsource(cls.forward))
    if s.count("8192 if self.data.dtype == torch.int8 else self.out_features") != 1:
        raise ValueError("unexpected loader")
    ns = vars(src.rt).copy()
    exec(
        s.replace(
            "8192 if self.data.dtype == torch.int8 else self.out_features", "8192"
        ),
        ns,
    )
    cls.forward = ns["forward"]
    compare("tile8192")
    for l in m.modules():
        if isinstance(l, cls) and l.signs is not None:
            l.signs = l.signs.half()
    compare("tile8192+half")


run()
release()
