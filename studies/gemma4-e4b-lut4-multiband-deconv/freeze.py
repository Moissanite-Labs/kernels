"""Freeze selection on calibration only. Preserve the raw header and every unchanged byte."""

from pathlib import Path
import sys, shutil, os

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

ARMS = ("B1", "B2", "B3", "B2+B3")


def delta(label):
    def load(k):
        return load_file(str(TMP / (k + ".safetensors")))

    if label == "N":
        return load("N")
    parent = "B1" if label in ("B1", "B3") else "B2"
    return load(parent) | load(label + "_norm")


def reflect(old, new):
    # Keep the winner's perturbation only where the reflection isn't representable.
    v = old.double()
    d = new.double() - v
    flip = (v - d).half()
    ok = (
        (v - flip.double() == d)
        & (flip >= (v * 0.75).half())
        & (flip <= (v * 1.25).half())
    )
    null = torch.where(ok, flip, new)
    check(torch.equal((null.double() - v).abs(), d.abs()), "matched perturbation")
    return null, dict(
        changed=int((d != 0).sum()),
        flipped=int(((d != 0) & ok).sum()),
        squared_l2=d.square().sum().item(),
    )


def choose():
    arms = {}
    for arm in ("B1", "B2"):
        fit = read(RES / ("cascade_" + arm + ".json"))
        norm = read(RES / ("readout_" + arm + ".json"))
        check(fit["cleanup_bytes"] == norm["cleanup_bytes"] == 0, "unclean fit")
        check(
            sha(TMP / (arm + ".safetensors")) == fit["result"]["scales_sha256"],
            "scales",
        )
        arms.update(norm["result"]["arms"])
    for k in ARMS:
        check(sha(TMP / (k + "_norm.safetensors")) == arms[k]["sha256"], "norm")
    winner = min(ARMS, key=lambda k: arms[k]["validation"]["kl"])
    decision = dict(
        winner=winner,
        arms=arms,
        criterion="mean validation KL on calibration windows 56-63",
        protocol_sha256=sha(HERE / "protocol.md"),
        data_sha256=sha(TMP / "data.json"),
    )
    save(RES / "selection.json", decision)
    print("frozen", winner)
    return winner


def freeze():
    torch.set_num_threads(4)
    winner = choose()
    update = delta(winner)
    check(
        set(update) == {NORM} | {x["key"] for x in inventory()["projections"].values()},
        "update set",
    )
    base = A / FILE
    check(sha(base) == manifest["model_sha256"], "baseline digest")
    offset, h = header(base)
    out = TMP / "winner"
    out.mkdir(exist_ok=True)
    shutil.copyfile(A / "config.json", out / "config.json")
    dest = out / FILE
    null = {}
    info = {}
    with (
        safe_open(base, framework="pt") as f,
        base.open("rb") as src,
        dest.open("wb") as dst,
    ):
        dst.write(src.read(offset))
        for k in sorted(f.keys(), key=lambda k: h[k]["data_offsets"][0]):
            start, end = h[k]["data_offsets"]
            check(dst.tell() == start + offset, "offset")
            if k in update:
                old = f.get_tensor(k)
                v = update[k]
                check(
                    old.dtype == v.dtype
                    and old.shape == v.shape
                    and torch.isfinite(v).all(),
                    k,
                )
                if k == NORM:
                    null[k] = v
                else:
                    check(
                        (v >= (old.float() * 0.75).half()).all()
                        and (v <= (old.float() * 1.25).half()).all(),
                        k,
                    )
                    null[k], info[k] = reflect(old, v)
                dst.write(v.contiguous().view(torch.uint8).numpy().tobytes())
                src.seek(end + offset)
            else:
                if h[k]["dtype"] in ("BF16", "F16"):
                    check(torch.isfinite(f.get_tensor(k)).all(), k)
                while src.tell() < end + offset:
                    block = src.read(min(8 << 20, end + offset - src.tell()))
                    check(block, "truncated source")
                    dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    check(
        header(dest) == (offset, h) and dest.stat().st_size == base.stat().st_size,
        "schema",
    )
    save_file(null, str(TMP / "N.safetensors"))
    with safe_open(dest, framework="pt") as ck:
        for k, v in update.items():
            check(torch.equal(ck.get_tensor(k), v), k)
    save(
        RES / "storage.json",
        dict(
            winner=winner,
            model_sha256=sha(dest),
            bytes=dest.stat().st_size,
            delta_bytes=dest.stat().st_size - base.stat().st_size,
            raw_header_identical=True,
            nonfinite=0,
            extra_inference_flops=0,
            null=info,
            null_sha256=sha(TMP / "N.safetensors"),
        ),
    )


if __name__ == "__main__":
    freeze()
