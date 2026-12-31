import hashlib
import json
import time
from pathlib import Path

import torch

from telemetry import energy

hub = Path.home() / ".cache/huggingface/hub"


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(name):
    root = hub / ("models--" + name)
    if not (root / "refs/main").exists():
        (only,) = (root / "snapshots").iterdir()
        return only
    return root / "snapshots" / (root / "refs/main").read_text().strip()


def wiki(split):
    import pyarrow.parquet as pq

    p = next(
        (
            hub
            / "datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1"
        ).glob(split + "-*.parquet")
    )
    data = "\n\n".join(pq.read_table(p, columns=["text"])["text"].to_pylist())
    return data, digest(p.read_bytes())


def timed(s, n, call):
    torch.cuda.synchronize()
    a = time.monotonic()
    call()
    torch.cuda.synchronize()
    b = time.monotonic()
    s.through(b)
    s.tokens = getattr(s, "tokens", 0) + n
    return dict(
        start=a,
        end=b,
        tokens=n,
        tps=n / (b - a),
        **energy(s.samples, a, b, n, s.source),
    )
