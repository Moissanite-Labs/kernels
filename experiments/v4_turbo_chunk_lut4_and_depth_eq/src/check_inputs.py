"""Fingerprint the local inputs before starting a fresh run. CPU only."""

import hashlib
import json
import os
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    wanted = json.loads(
        (Path(__file__).resolve().parents[1] / "results" / "inputs.json").read_text()
    )
    root = Path(os.environ["HYBRID_ROOT"])
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    (source,) = hub.glob("models--*/snapshots/" + wanted["revision"])
    for path, field in (
        (root / "config.json", "config_sha256"),
        (root / "tokenizer.json", "tokenizer_sha256"),
        (root / (os.environ["HYBRID_RUNTIME"] + ".py"), "loader_sha256"),
    ):
        if sha(path) != wanted[field]:
            raise ValueError(field)
    for path, digest in wanted["runtime_files"].items():
        if sha(root / path) != digest:
            raise ValueError(path)
    for parent, key in ((source, "source"), (root, "release")):
        paths = sorted(parent.glob("*.safetensors"))
        if [sha(p) for p in paths] != wanted[key + "_shards"] or sum(
            p.stat().st_size for p in paths
        ) != wanted[key + "_bytes"]:
            raise ValueError(key)
    for part, digest in wanted["corpus"].items():
        (dataset,) = hub.glob(
            "datasets--*--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
            + part
            + "-*.parquet"
        )
        if sha(dataset) != digest:
            raise ValueError(part)
    print("Offline input digests verified")


if __name__ == "__main__":
    main()
