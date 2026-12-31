import hashlib
import json
import os
from pathlib import Path


hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))


def save(path, obj):
    Path(path).write_text(
        json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
    )


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wiki(split):
    import pyarrow.parquet as pq

    (p,) = hub.glob(
        "datasets--*--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
        + split
        + "-*.parquet"
    )
    data = "\n\n".join(pq.read_table(p, columns=["text"])["text"].to_pylist())
    return data, digest(p.read_bytes())


def verify_record(actual, saved, label):
    """Compare the exact JSON representation used by data.save, including floats."""

    def encode(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    check(actual.keys() == saved.keys(), label + " keys")
    for key, row in actual.items():
        check(row.keys() == saved[key].keys(), f"{label} fields: {key}")
        for field, value in row.items():
            check(
                encode(value) == encode(saved[key][field]),
                f"{label} drift: {key}.{field}",
            )
