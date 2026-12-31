"""Check the floating point adapters before replacing their reference GEMV calls."""

from pathlib import Path
import os
import collections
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
    for tag, lo, hi in (("pass", 14, 38), ("tail", 38, 52)):
        totals = collections.Counter()
        for key, info in header.items():
            if key.startswith("model.layers."):
                if not lo <= int(key.split(".")[2]) < hi:
                    continue
            elif not key.startswith(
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
        for name in sorted(keys):
            w = f.get_tensor(name).cuda()
            bias = (
                f.get_tensor(name[:-6] + "bias").cuda()
                if name[:-6] + "bias" in f.keys()
                else None
            )
            for size in (4, 5, 7, 9):
                x = torch.randn(16, size, w.shape[1], device="cuda", dtype=w.dtype)
                lhs = torch.stack([F.linear(t[None], w, bias)[0] for t in x])
                rhs = torch.cat(
                    [F.linear(t.view(1, 1, -1), w, bias) for t in x.flatten(0, 1)]
                ).reshape_as(lhs)
                s.tokens += 2 * 16 * size
                rows.append(
                    dict(
                        name=name,
                        width=size,
                        values=rhs.numel(),
                        diff=(lhs != rhs).sum().item(),
                        maxabs=(lhs.float() - rhs.float()).abs().max().item(),
                    )
                )
    save("columns-" + mode + ".json", dict(rows=rows, inventory=inventory(root)))
    print("mismatches", sum(t["diff"] for t in rows), flush=True)
