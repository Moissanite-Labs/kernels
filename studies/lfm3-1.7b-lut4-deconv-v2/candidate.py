"""Serialise a temporary candidate for a separate cold process, for the selected arm."""

import os, sys, hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from safetensors.torch import save_file, load_file
from common import (
    BASE,
    TMP,
    RES,
    sha,
    check,
    read,
    save,
    slots,
    path,
    fingerprint,
    NORM,
)

WIN = TMP / "candidate.safetensors"


def header(p):
    with p.open("rb") as f:
        prefix = f.read(8)
        return prefix + f.read(int.from_bytes(prefix, "little"))


def prepare():
    torch.set_num_threads(2)
    audit = read(RES / "audit.json")
    check(
        audit["winner"] == "BEST"
        and audit["best"] == read(RES / "selection.json")["result"]["best"],
        "quality or unsupported layout",
    )
    sel = read(RES / "selection.json")["result"]
    fingerprint(path("BEST"), sel["arms"]["BEST"]["sha256"])
    fingerprint(BASE, read(RES / "start.json")["result"]["pins"]["base"])
    a = load_file(str(BASE))
    d = slots("BEST")
    check(d.keys() <= a.keys() and torch.equal(d[NORM], a[NORM]), "format")
    save_file(a | d, str(WIN))
    b = load_file(str(WIN))
    check(
        header(BASE) == header(WIN) and WIN.stat().st_size == BASE.stat().st_size,
        "header",
    )
    changed = []
    for k, v in a.items():
        check(torch.equal(b[k], d.get(k, v)), k)
        if not torch.equal(b[k], v):
            check(k.endswith(".scales_f16"), k)
            changed.append(k)
        if v.is_floating_point():
            for part in b[k].flatten().split(2**22):
                check(torch.isfinite(part).all(), k)
    r = dict(
        nonfinite=0,
        bytes=WIN.stat().st_size,
        delta_bytes=0,
        extra_flops=0,
        packed=sum(k.endswith(".packed") for k in a),
        scales_changed=len(changed),
        base_sha256=sha(BASE),
        winner_sha256=sha(WIN),
        header_sha256=hashlib.sha256(header(WIN)).hexdigest(),
    )
    check(
        r["bytes"] == 1304068752 and r["scales_changed"] == r["packed"] == 153, "layout"
    )
    print(r)
    save(RES / "storage.json", r)


if __name__ == "__main__":
    prepare()
