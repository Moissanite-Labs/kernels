import torch
from data import check, save, timed
import turbo, gemv
from models import Source
from torch.nn.functional import linear


def run(s, mode):
    src = Source("hybrid")
    net, _ = src.load("v4", True)
    lut = [net.get_submodule(key) for key in sorted(src.seeds)]
    bf = [
        layer
        for name, layer in net.named_modules()
        if name.endswith(
            (
                "loop_conditioning.down_proj",
                "loop_conditioning.up_proj",
                "state_update.proj",
            )
        )
    ]
    check(len(bf) == 77, "adapters")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        report = dict(runs=[], checks=[])
        fixtures = [
            torch.randn(8, mod.k, device="cuda", dtype=torch.bfloat16) for mod in lut
        ]
        ref = [torch.cat([mod(u) for u in x.split(1)]) for mod, x in zip(lut, fixtures)]
        turbo.install(net)
        for kind, items, reps in [("lut", lut, 12), ("bf16", bf, 128)]:
            inputs = (
                fixtures
                if kind == "lut"
                else [
                    torch.randn(
                        8, mod.weight.size(1), device="cuda", dtype=torch.bfloat16
                    )
                    for mod in items
                ]
            )
            if kind == "bf16":
                ref = [
                    torch.cat(
                        [linear(u[None], mod.weight, mod.bias) for u in x.split(1)]
                    ).flatten(0, 1)
                    for mod, x in zip(items, inputs)
                ]
            for width in (4, 6, 8):

                def project(method, items=items, inputs=inputs, width=width, kind=kind):
                    out = []
                    for mod, x in zip(items, inputs, strict=True):
                        if method == "serial":
                            out.extend([mod(u[None]) for u in x[:width].split(1)])
                        else:
                            out.append(
                                mod(x[:width])
                                if kind == "lut"
                                else gemv.linear(x[:width], mod.weight, mod.bias)
                            )
                    return out

                graphs = {}
                gold = torch.cat([y[:width].flatten() for y in ref]).view(torch.int16)
                for method in ("serial", "chunk"):
                    project(method)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        outputs = project(method)
                    for _ in range(4):
                        graph.replay()
                    obs = torch.cat([y.flatten() for y in outputs]).view(torch.int16)
                    diff = (obs != gold).sum().item()
                    print(kind, width, method, "diff", diff, gold.numel())
                    report["checks"].append(
                        dict(
                            kind=kind,
                            width=width,
                            method=method,
                            diff=diff,
                            n=gold.numel(),
                        )
                    )
                    check(diff == 0, "projection parity")
                    graphs[method] = (graph, outputs)
                for j in range(3):
                    for method in (
                        ("serial", "chunk") if j % 2 == 0 else ("chunk", "serial")
                    ):

                        def replay(reps=reps, graphs=graphs, method=method):
                            for _ in range(reps):
                                graphs[method][0].replay()

                        row = timed(s, width * reps, replay)
                        row.update(kind=kind, width=width, method=method, round=j)
                        report["runs"].append(row)
                        print(kind, width, j, method, row["tps"])
                save("micro-" + mode + ".json", report)
    stream.synchronize()
