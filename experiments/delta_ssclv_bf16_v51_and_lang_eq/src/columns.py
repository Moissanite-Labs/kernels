"""Check the floating point adapters before replacing their reference GEMV calls."""

from pathlib import Path
import os
import collections
from gemv import linear
import struct
import json
import torch
from torch.nn import functional as F
from safetensors import safe_open
from data import check, save


def inventory(root):
    with (root / "model.safetensors").open("rb") as fp:
        header = json.loads(fp.read(struct.unpack("<Q", fp.read(8))[0]))
    result = {}
    for tag, lo, hi in (("input", 0, 14), ("pass", 14, 38), ("tail", 38, 52)):
        totals = collections.Counter()
        for key, info in header.items():
            if key.startswith("model.layers."):
                if not lo <= int(key.split(".")[2]) < hi:
                    continue
            elif tag == "input" or not key.startswith(
                ("model.loop_seam.", "model.state_update.")
                if tag == "pass"
                else "lm_head."
            ):
                continue
            kind = "other"
            if key.endswith((".qindices_u4", ".qweight_i8", ".scales_f16")):
                kind = "packed"
            elif len(info["shape"]) == 2:
                kind = (
                    "serial"
                    if any(
                        t in key
                        for t in (
                            "state_update",
                            "conditioning.down",
                            "conditioning.up",
                        )
                    )
                    else "condition"
                )
            a, b = info["data_offsets"]
            totals[kind] += b - a
        result[tag] = dict(totals)
    return result


def run(s, mode):
    root = Path(os.environ["HYBRID_ROOT"])
    s.tokens = 0
    rows = []
    with safe_open(root / "model.safetensors", framework="pt") as f:
        keys = [
            k
            for k in f.keys()
            if k.endswith(
                (
                    "loop_conditioning.down_proj.weight",
                    "loop_conditioning.up_proj.weight",
                    "state_update.proj.weight",
                )
            )
        ]
        check(len(keys) == 77, "adapter inventory")
        if mode == "timing":
            return measure(s, f, keys)
        for name in sorted(keys):
            w = f.get_tensor(name).cuda()
            bias = (
                f.get_tensor(name[:-6] + "bias").cuda()
                if name[:-6] + "bias" in f.keys()
                else None
            )
            for size in (4, 6, 8):
                x = torch.randn(16, size, w.shape[1], device="cuda", dtype=w.dtype)
                lhs = torch.stack([linear(t, w, bias) for t in x])
                rhs = torch.cat(
                    [F.linear(t.view(1, 1, -1), w, bias) for t in x.flatten(0, 1)]
                ).reshape_as(lhs)
                native = rhs
                rhs = torch.cat(
                    [linear(t[None], w, bias) for t in x.flatten(0, 1)]
                ).reshape_as(lhs)
                s.tokens += 3 * 16 * size
                rows.append(
                    dict(
                        name=name,
                        width=size,
                        values=rhs.numel(),
                        diff=(lhs.view(torch.int16) != rhs.view(torch.int16))
                        .sum()
                        .item(),
                        native_diff=(lhs.view(torch.int16) != native.view(torch.int16))
                        .sum()
                        .item(),
                        native_ulp=(
                            lhs.view(torch.int16).int() - native.view(torch.int16).int()
                        )
                        .abs()
                        .max()
                        .item(),
                        max_ulp=(
                            lhs.view(torch.int16).int() - rhs.view(torch.int16).int()
                        )
                        .abs()
                        .max()
                        .item(),
                        maxabs=(lhs.float() - rhs.float()).abs().max().item(),
                    )
                )
    print("vs library", sum(t["native_diff"] for t in rows), flush=True)
    save("columns-" + mode + ".json", dict(rows=rows, inventory=inventory(root)))
    print("mismatches", sum(t["diff"] for t in rows), flush=True)


def measure(s, handle, keys):
    """Time the complete adapter inventory in captured graphs on identical inputs."""
    from data import timed

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    weights = []
    with torch.cuda.stream(stream):
        for name in sorted(keys):
            weight = handle.get_tensor(name).cuda()
            key = name[:-6] + "bias"
            bias = handle.get_tensor(key).cuda() if key in handle.keys() else None
            weights.append((weight, bias))
        report = dict(
            maps=len(weights),
            weight_bytes=sum(w.nbytes for w, _ in weights),
            repeats=256,
            warmups=16,
            runs=[],
            parity={},
        )
        for width in (4, 6, 8):
            inputs = [
                torch.randn(1, width, w.shape[1], device="cuda", dtype=w.dtype)
                for w, _ in weights
            ]

            def project(method):
                values = []
                for x, (w, bias) in zip(inputs, weights, strict=True):
                    if method == "chunk":
                        values.append(linear(x, w, bias))
                    else:
                        for vector in x.split(1, dim=1):
                            values.append(F.linear(vector, w, bias))
                return values

            graphs = {}
            observed = {}
            for method in ("scalar", "chunk"):
                project(method)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = project(method)
                for _ in range(report["warmups"]):
                    graph.replay()
                observed[method] = torch.cat([x.reshape(-1) for x in outputs]).view(
                    torch.int16
                )
                graphs[method] = (graph, outputs)
            diff = (observed["scalar"] != observed["chunk"]).sum().item()
            report["parity"][str(width)] = dict(
                diff=diff, values=observed["scalar"].numel()
            )
            check(diff == 0, "adapter parity")
            for iteration in range(5):
                order = (
                    ("scalar", "chunk") if iteration % 2 == 0 else ("chunk", "scalar")
                )
                for method in order:
                    active = graphs[method][0]

                    def replay_graph():
                        for _ in range(report["repeats"]):
                            active.replay()

                    row = timed(s, width * report["repeats"], replay_graph)
                    row.update(name=method, width=width, round=iteration)
                    report["runs"].append(row)
                    print(
                        width,
                        iteration,
                        method,
                        1000 * (row["end"] - row["start"]) / report["repeats"],
                    )
            save("columns-timing.json", report)
    stream.synchronize()
