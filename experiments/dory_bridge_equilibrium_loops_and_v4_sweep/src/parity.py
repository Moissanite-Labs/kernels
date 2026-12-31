"""Independent double precision check on actual inputs to every Qwen projection."""

import json
from pathlib import Path

import torch
from books import H
from common import Args
from data import check, save, snapshot
from qwen import Decoder, corpus, pin


class Checked(Decoder):
    def proj(self, x, key):
        parts = self.w[key + ".weight"]
        q, s = parts[:2]
        n, k = s.shape[0], x.shape[-1]
        src = x.reshape(-1, k).contiguous()[:16]
        stream = torch.cuda.current_stream().cuda_stream
        small = q.dtype == torch.int8
        if small:
            dense = (
                (q.float().reshape(-1, 64) * s.float().reshape(-1, 1))
                .half()
                .double()
                .reshape(n, k)
            )
        else:
            signs, lut = parts[2:]
            idx = torch.stack([q & 15, q >> 4], dim=-1).reshape(-1, 64).long()
            levels = (lut[idx] * s.float().reshape(-1, 1)).half().double()
            dense = (levels @ torch.as_tensor(H.copy(), device="cuda")).reshape(
                n, k
            ) * signs
            del idx, levels
        reference = src.double() @ dense.T
        record = {"w8": small}
        for b in (1, 16):
            out = torch.empty(b, n, device="cuda")
            if small:
                rc = self.direct(
                    *(a.data_ptr() for a in (src, q, s, out)), b, n, k, stream
                )
            else:
                args = Args(
                    *(a.data_ptr() for a in (q, s, src, signs, lut, self.work, out)),
                    n,
                    k,
                )
                rc = self.launch(args, b, 7, stream)
            check(rc == 0, "launch")
            delta = out.double() - reference[:b]
            rel = (delta.norm() / reference[:b].norm()).item()
            record[str(b)] = rel
            check(rel < 1e-5, "projection mismatch")
        self.records[key] = record
        return super().proj(x, key)


def run(s, mode):
    check(mode == "qwen", "model")
    root = snapshot("Qwen--Qwen2.5-1.5B-Instruct")
    ids = corpus(root)[:512][None]
    net = Checked(root, "v4")
    rows = {}
    for arm in ("v4", "protected"):
        if arm == "protected":
            pin(net, root, json.loads(Path("qwen.json").read_text())["ranking"]["pins"])
        net.records = {}
        h = net.hidden(ids)
        check(h.isfinite().all().item() and len(net.records) == 196, "full window")
        rows[arm] = net.records
        print(arm, max(v[str(b)] for v in net.records.values() for b in (1, 16)))
        s.tokens = getattr(s, "tokens", 0) + ids.numel()
    save("parity.json", rows)
