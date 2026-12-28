"""Offline checkpoint layout and integrity test."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    rec = json.loads((ROOT / "verification.json").read_text())
    for name, expected in rec["sha256"].items():
        check(sha(ROOT / name) == expected, name)
    path = ROOT / "model.safetensors"
    with path.open("rb") as f:
        prefix = f.read(8)
        header = f.read(int.from_bytes(prefix, "little"))
        check(
            hashlib.sha256(prefix + header).hexdigest() == rec["header_sha256"],
            "header",
        )
        tensors = json.loads(header)
        check(len(tensors) == 439 and path.stat().st_size == 1304068752, "size")
        check(tensors["model.embedding_norm.weight"]["dtype"] == "BF16", "norm")
        packed = {k: v for k, v in tensors.items() if k.endswith(".packed")}
        check(len(packed) == 153, "projections")
        total = 0
        for k, v in packed.items():
            scales = tensors[k.removesuffix(".packed") + ".scales_f16"]
            rows, groups = scales["shape"]
            check(scales["dtype"] == "F16" and v["dtype"] == "U8", k)
            check(v["shape"] == [rows, groups * 32], k)
            total += rows * groups
        check(total == 22910464, "scale count")
    print("Verified 439 tensors, 153 packed matrices and 22910464 scales")


if __name__ == "__main__":
    main()
