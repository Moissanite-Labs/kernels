"""Local staging only. Refuse to replace an existing release or stage failed gates."""

import hashlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from common import RES, OLD, TMP, HERE, SOURCE, KEYS, BOS, check, save, read, sha
from candidate import WIN
from parity import parity
from audit import audit

OUT = Path(os.environ["RELEASE_DIR"])


def main():
    run = audit()
    bench = parity()
    check(bench["quality_and_runtime_pass"], "promotion gates")
    check(
        OUT.is_absolute() and not OUT.resolve().is_relative_to(HERE),
        "external directory",
    )
    check(not OUT.exists(), "release already exists")
    source = read(HERE / "pins.json")["source"]
    store = read(RES / "storage.json")
    check(sha(WIN) == store["winner_sha256"], "winner")
    data = read(OLD / "data.json")
    check(
        sha(OLD / "data.json") == read(RES / "selection.json")["result"]["data_sha256"],
        "input",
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
        check(sha(SOURCE / name) == source[name], name)
        shutil.copyfile(SOURCE / name, OUT / name)
    notice = SOURCE / "NOTICE"
    shutil.copyfile(notice if notice.is_file() else SOURCE / "LICENSE", OUT / "NOTICE")
    for src, dest in (
        (WIN, "model.safetensors"),
        (HERE / "runtime.py", "lut4.py"),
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
            speed=bench["speed"],
            retention_pct=100 * bench["retention"],
            selected=run["best"],
            reflection=run["reflection"],
            gains_pp=run["gains_pp"],
            energy_power_status=bench["energy_power_status"],
            cold_reload=read(RES / "reload.json")["result"],
            trials=trials,
        ),
    )
    save(
        OUT / "verification.json",
        dict(
            revision=read(RES / "start.json")["result"]["revision"],
            upstream_sha256=source["model.safetensors"],
            modifications="Converted linear projections to SphereMap LUT4. Refit group scales. Kept original final normalisation.",
            header_sha256=store["header_sha256"],
            fixtures=fixtures,
            sha256={f.name: sha(f) for f in sorted(OUT.iterdir())},
        ),
    )
    print("Staged", run["best"])


if __name__ == "__main__":
    main()
