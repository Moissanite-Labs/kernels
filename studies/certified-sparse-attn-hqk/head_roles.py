"""Replay-specific token matching statistics. Never assign causal head roles by sparsity."""

import sys
import csv
import json
import hashlib
import math
from pathlib import Path
import torch
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../replays")
    hub = Path.home() / ".cache/huggingface/hub"
    data = next(hub.glob("datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test*.parquet"))
    text = "\n".join(pq.read_table(data)["text"].to_pylist())
    geom = json.loads(Path("geometry.json").read_text())
    with open("roles.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "T",
                "layer",
                "head",
                "matched",
                "successors",
                "max_remote",
                "max_position",
                "token_count",
                "successor_count",
                "forced80_tail",
                "forced80_relative",
                "oracle1_relative",
                "oracle1_drops",
            ]
        )
        for size in ("0.5B", "1.5B"):
            snap = next((hub / f"models--Qwen--Qwen2.5-{size}" / "snapshots").iterdir())
            tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
            ids = torch.tensor(
                [json.loads((snap / "config.json").read_text())["bos_token_id"]]
                + tok.encode(text, add_special_tokens=False).ids
            )
            for t in (4096, 8192, 16384):
                stem = f"Qwen2.5-{size}-{t}"
                replay = torch.load(src / f"{stem}.pt", map_location="cpu", weights_only=True)
                digest = hashlib.sha256()
                remote = (torch.arange(t) >= 16) & (torch.arange(t) < t - 128)
                same = (ids[:t] == ids[t - 1]) & remote
                follower = (ids[:t].roll(1) == ids[t - 1]) & remote
                m = t // 16
                for l, triple in enumerate(replay):
                    for z in triple:
                        digest.update(z.contiguous().view(torch.uint8).numpy().tobytes())
                    q, k, v = [x[0].double() for x in triple]
                    h = len(q)
                    n, _, d = k.shape
                    p = (q.reshape(n, -1, d) @ k.mT / d**0.5).softmax(-1)
                    ref = p @ v
                    mass = p.reshape(n, -1, m, 16).sum(-1)
                    values, idx = mass.masked_fill(~remote[::16], torch.inf).sort(stable=True, dim=-1)
                    cnt = (values.cumsum(-1) <= 0.01 / 1.01).sum(-1)

                    def force(count):
                        z = torch.arange(m) < count[..., None]
                        rm = torch.zeros_like(z).scatter_(-1, idx, z)
                        weights = p.masked_fill(rm.repeat_interleave(16, -1), 0.0)
                        alt = (weights / weights.sum(-1, keepdim=True)) @ v
                        return (mass * rm).sum(-1), (alt - ref).norm(dim=-1) / ref.norm(dim=-1)

                    tail, err = force(torch.full_like(cnt, math.floor(m * 0.8)))
                    _, oracle = force(cnt)
                    peak, j = p.masked_fill(~remote, 0.0).max(-1)
                    rows = torch.stack(
                        [
                            p[:, :, same].sum(-1),
                            p[:, :, follower].sum(-1),
                            peak,
                            j,
                            torch.full_like(cnt, int(same.sum())),
                            torch.full_like(cnt, int(follower.sum())),
                            tail,
                            err,
                            oracle,
                            cnt,
                        ],
                        -1,
                    )
                    for i, row in enumerate(rows.view(h, -1).tolist()):
                        writer.writerow([size, t, l, i] + row)
                if digest.hexdigest() != geom["qkv_sha256"][stem]:
                    raise ArithmeticError("different replay")
                print(stem)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
