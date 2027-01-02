import hashlib
import json
import math
import os
import shutil
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summarise(rows):
    totals = [math.fsum(col) for col in zip(*rows)]
    n, loss, kl, match = totals
    return dict(tokens=int(n), ppl=math.exp(loss / n), kl=kl / n, top1_pct=match * 100 / n)


def windows(data):
    return [w for b in data for w in b["windows"]]


def select(base, root):
    tmp = root / ".work"
    arms = ["pure_adaptive", "protected_6down", "recurrent_protected", "ranked_multistart"]
    previous = read(base / "eval_windows.json")["models"]
    control = {}
    for key in ["bf16", "v3"] + arms:
        rows = windows(read(f"eval-{key}.json")["batches"])[:32]
        if key in ["bf16", "v3"]:
            ref = windows(previous["bf16" if key == "bf16" else "protected"])[:32]
            check(rows == ref, "control mismatch " + key)
        control[key] = summarise(rows)
        check(control[key]["tokens"] == 16384, "size")
    best = min(
        arms, key=lambda key: (control[key]["kl"], control[key]["ppl"], -control[key]["top1_pct"])
    )
    print(best, control)
    info = read("build-" + best + ".json")
    folder = tmp / best
    check(
        info["model_bytes"] <= 2950000000
        and digest(folder / "model.safetensors") == info["model_sha256"],
        "integrity",
    )
    save("selection.json", dict(control=control, winner=best))
    for name in ("config.json", "model.safetensors"):
        check(not (root / name).exists(), "refuse overwrite")
        os.link(folder / name, root / name)
    for name in ["configuration_dory2.py", "modeling_dory2.py", "dory_lut4_v4.py", "project.cu"]:
        shutil.copyfile(Path(__file__).with_name(name), root / name)
    for name in [
        "chat_template.jinja",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "LICENSE",
        "LICENSE-APACHE-2.0.txt",
        "NOTICE_UPSTREAM_LICENSE.txt",
    ]:
        shutil.copyfile(base / name, root / name)
    with (root / "NOTICE_UPSTREAM_LICENSE.txt").open("a") as f:
        f.write(
            "Changes include empirical codebooks, packed decode, static cache replay and evaluation.\n"
        )
    save(
        root / "quant_manifest.json",
        dict(
            **info,
            recipe=read(root / "config.json")["lut4_config"],
            revision=read(base / "quant_manifest.json")["revision"],
            source_shard_sha256=read(base / "quant_manifest.json")["source_shard_sha256"],
            predecessor_sha256=digest(base / "model.safetensors"),
        ),
    )


if __name__ == "__main__":
    import subprocess

    script = Path(__file__).resolve().parents[1] / "stage.sh"
    subprocess.run([script, "quantize", "ranked_multistart"], check=True)
    subprocess.run([script, "evaluate", "ranked_multistart", "16384"], check=True)
    subprocess.run([script, "parity", "extended"], check=True)
    select(Path(os.environ["PREVIOUS"]), Path(os.environ["STAGE"]))
