from pathlib import Path
import hashlib, json, sys

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
H = Path.home()
HUB = H / ".cache/huggingface/hub"
A = H / "hf-releases/gemma-4-e4b-it-spheremap-v3-lut4"
TMP = H / ".cache/gemma4-e4b-lut4-deconv"
FILE = "model.safetensors"
NORM = "model.norm.weight"


def check(v, msg):
    if not v:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return n + 8, json.loads(f.read(n))


manifest = read(A / "quant_manifest.json")
T = HUB / "models--google--gemma-4-E4B-it/snapshots" / manifest["revision"]
reference = read(A / "eval_nvml_receipt.json")


def inventory():
    offset, h = header(A / FILE)
    meta = h.pop("__metadata__")
    _, t = header(T / FILE)
    check(
        {k: dict(shape=v["shape"], dtype=v["dtype"]) for k, v in h.items()}
        == manifest["tensors"],
        "manifest",
    )
    recipe = manifest["recipe"]
    check(
        recipe["group_size"] == 64 and (A / FILE).stat().st_size == 6476741268,
        "storage",
    )
    check(
        sha(A / "gemma4_lut4.py") == manifest["loader_sha256"]
        and sha(A / "config.json") == manifest["config_sha256"],
        "runtime",
    )
    p = {}
    rows = {}
    for k, v in sorted(h.items()):
        if not k.endswith(".scales_f16"):
            continue
        name = k.removesuffix(".scales_f16")
        shape = v["shape"]
        row = len(shape) == 1
        eight = row or name in recipe["w8"]
        q = name + (".qweight_i8" if eight else ".qindices_u4")
        a, b = t[name.replace("model.", "model.language_model.", 1) + ".weight"][
            "shape"
        ]
        check(v["dtype"] == "F16" and shape == ([a] if row else [a, b // 64]), k)
        check(
            h[q]["shape"] == [a, b if eight else b // 2]
            and h[q]["dtype"] == ("I8" if eight else "U8"),
            q,
        )
        check((name in recipe["diagonal_seeds"]) == (not eight), name)
        (rows if row else p)[name] = dict(
            key=k,
            storage=q,
            shape=shape,
            scale_dtype="F16",
            width=b if row else 64,
            codec="W8" if eight else "LUT4",
        )
    check(
        len(p) == 343
        and len(rows) == 2
        and h[NORM]["shape"] == [2560]
        and h[NORM]["dtype"] == "BF16",
        "coverage",
    )
    for i in range(42):
        for q in "kv":
            check(
                (f"model.layers.{i}.self_attn.{q}_proj" in p) == (i < 24), "shared kv"
            )
    return dict(
        projections=p,
        embeddings=rows,
        norm={NORM: h[NORM]},
        metadata=meta,
        keys=len(h),
        payload_start=offset,
        sharing=reference["sharing"]["reuse"],
        W8=len(recipe["w8"]),
        LUT4=343 - len(recipe["w8"]),
    )


if __name__ == "__main__":
    result = inventory()
    for file, key in [(A / FILE, "model_sha256"), (T / FILE, "source_sha256")]:
        result[key] = sha(file)
        check(result[key] == manifest[key], key)
    save(RES / "inventory.json", result)
    print({k: v for k, v in result.items() if k not in ("projections", "embeddings")})
