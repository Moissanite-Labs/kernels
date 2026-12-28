"""Check upstream files and verify byte equality of all unmodified tensors."""

import hashlib, json, os, struct
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from select_candidate import check, digest, read, save


def header(f):
    (size,) = struct.unpack("<Q", f.read(8))
    return json.loads(f.read(size)), 8 + size


def checksum(f, offset, tensor):
    start, end = tensor["data_offsets"]
    f.seek(start + offset)
    h = hashlib.sha256()
    while start < end:
        chunk = f.read(min(1 << 22, end - start))
        check(chunk, "short read")
        h.update(chunk)
        start += len(chunk)
    return h.digest()


def verify():
    base = Path(os.environ["PREVIOUS"])
    stage = Path(os.environ["STAGE"])
    src = Path(os.environ["SOURCE"])
    checkpoint = stage / ".work/protected_6down/model.safetensors"
    stats = {}
    with (base / "model.safetensors").open("rb") as a, checkpoint.open("rb") as b:
        old, x = header(a)
        new, y = header(b)
        check(
            (base / "model.safetensors").stat().st_size == checkpoint.stat().st_size,
            "six-down byte budget",
        )
        check(set(old) - {"lut4.levels"} == set(new) - {"lut4.digest"}, "tensor inventory")
        same = total = 0
        for name in old:
            if name in ("__metadata__", "lut4.levels"):
                continue
            for key in ["shape", "dtype"]:
                check(old[name][key] == new[name][key], name)
            if (
                ".mixer." in name
                and name.endswith((".qindices_u4", ".scales_f16"))
                and name.rsplit(".", 1)[0] + ".qweight_i8" not in old
            ):
                continue
            check(checksum(a, x, old[name]) == checksum(b, y, new[name]), name)
            same += 1
            start, end = old[name]["data_offsets"]
            total += end - start
    stats.update(identical_tensors=same, identical_bytes=total)
    hashes = [digest(p) for p in sorted(src.glob("model-*.safetensors"))]
    check(hashes == read(base / "quant_manifest.json")["source_shard_sha256"], "source shards")
    stats.update(source_shards=hashes)
    print(stats)
    save("inventory.json", stats)


if __name__ == "__main__":
    verify()
