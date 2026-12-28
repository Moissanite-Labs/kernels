"""Check every tensor against the local manifest without importing a CUDA runtime."""

from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parent


def check(v, label):
    if not v:
        raise ValueError(label)


def read(name):
    return json.loads((ROOT / name).read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    m = read("quant_manifest.json")
    model = ROOT / "model.safetensors"
    check(model.stat().st_size == m["model_bytes"] == 6476741268, "length")
    for key, path in [
        ("config_sha256", ROOT / "config.json"),
        ("loader_sha256", ROOT / "gemma4_lut4.py"),
        ("model_sha256", model),
    ]:
        check(sha(path) == m[key], key)
    with model.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(size))
    check(h.pop("__metadata__") == {"format": "pt"}, "metadata")
    check(
        {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in h.items()}
        == m["tensors"]
        and len(h) == 1011,
        "layout",
    )
    check(
        h["model.norm.weight"]["shape"] == [2560]
        and h["model.norm.weight"]["dtype"] == "BF16",
        "norm",
    )
    groups = {
        k[:-11]: v["shape"]
        for k, v in h.items()
        if k.endswith(".scales_f16") and len(v["shape"]) == 2
    }
    check(len(groups) == 343, "groups")
    recipe = read("config.json")["lut4_config"]
    check(
        recipe["group_size"] == 64
        and set(recipe["diagonal_seeds"]) | set(recipe["w8"]) == set(groups),
        "paths",
    )
    for name, (r, g) in groups.items():
        w8 = name in recipe["w8"]
        check(
            h[name + (".qweight_i8" if w8 else ".qindices_u4")]["shape"]
            == [r, g * (64 if w8 else 32)],
            name,
        )
    check(read("verification.json")["model_sha256"] == m["model_sha256"], "fixtures")
    print("PASS 1011 tensors, 343 projections, SHA-256", m["model_sha256"])


if __name__ == "__main__":
    main()
