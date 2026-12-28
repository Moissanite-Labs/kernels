"""Local staging only. Refuse to replace an existing release or stage failed gates."""

import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from experiment import RES, TMP, HERE, SOURCE, WIN, KEYS, BOS, check, save, read, sha
from audit import audit

OUT = Path.home() / "hf-releases/LFM3-1.7B-SphereMap-LUT4-Deconv"


def main():
    run = audit()
    check(not run["failed"], "promotion gates")
    check(not OUT.exists(), "release already exists")
    source = read(RES / "preflight.json")
    store = read(RES / "storage.json")
    check(sha(WIN) == store["winner_sha256"], "winner")
    data = read(TMP / "data.json")
    check(
        sha(TMP / "data.json") == read(RES / "selection.json")["data_sha256"], "input"
    )
    fixtures = {}
    for k in KEYS:
        w = data["eval"][k][0]
        # Verify an eight-position prefix against original in-memory arm logits.
        with (TMP / (k + ".logits")).open("rb") as f:
            block = f.read(128 * 128000 * 2)
        check(
            hashlib.sha256(block).hexdigest()
            == read(RES / "reload.json")["result"][k]["blocks"][0],
            "reference",
        )
        buf = bytearray(block[: 8 * 128000 * 2])
        values = (
            torch.frombuffer(buf, dtype=torch.bfloat16)
            .reshape(8, -1)[:, :32]
            .float()
            .tolist()
        )
        fixtures[k] = dict(
            ids=[BOS] + w[:7],
            width=len(w),
            sha256=hashlib.sha256(buf).hexdigest(),
            values=values,
        )
    OUT.mkdir()
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "LICENSE",
    ):
        check(sha(SOURCE / name) == source["files"][name]["sha256"], name)
        shutil.copyfile(SOURCE / name, OUT / name)
    shutil.copyfile(SOURCE / "LICENSE", OUT / "NOTICE_UPSTREAM_LICENSE.txt")
    for src, dest in (
        (WIN, "model.safetensors"),
        (HERE / "lut4.py", "lut4.py"),
        (HERE / "package_cpu.py", "test_cpu.py"),
        (HERE / "package_gpu.py", "verify_gpu.py"),
    ):
        shutil.copyfile(src, OUT / dest)
    check(sha(OUT / "model.safetensors") == store["winner_sha256"], "copy")
    trials = []
    for i in range(1, 4):
        for a in ("A", run["winner"]):
            rec = read(RES / f"decode_{i}_{a}.json")["result"]
            trials.append(
                {
                    k: v
                    for k, v in rec.items()
                    if k not in ("trace", "trace_columns", "token_ids", "start", "end")
                }
            )
    save(
        OUT / "measurements.json",
        dict(
            arms=run["arms"],
            effects=run["effects"],
            speed=run["speed"],
            paired_pct=run["paired_pct"],
            cold_reload=read(RES / "reload.json")["result"],
            trials=trials,
        ),
    )
    save(
        OUT / "verification.json",
        dict(
            base_model=source["repo"],
            revision=source["revision"],
            upstream_sha256=source["files"]["model.safetensors"]["sha256"],
            modifications="Converted linear projections to SphereMap LUT4. Refit group scales and final normalisation.",
            header_sha256=store["header_sha256"],
            fixtures=fixtures,
            sha256={f.name: sha(f) for f in sorted(OUT.iterdir())},
        ),
    )
    print(OUT)


if __name__ == "__main__":
    main()
