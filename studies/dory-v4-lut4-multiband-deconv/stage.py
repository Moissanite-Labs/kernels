"""Reproduce the locked arm, validate the full byte stream, then verify a local release."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import torch
from safetensors import safe_open
from experiment import SPLITS, release
from data import check, verify_record
from models import read
from cascade import layout, snapshot, restore
from scoring import head_weight
from lens import extract, predict
from fingerprint import sha

DEST = Path(os.environ.get("DORY_STAGE_DIR", "staged/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv"))
WEIGHT = "model.safetensors"
FILES = """LICENSE LICENSE-APACHE-2.0.txt NOTICE_UPSTREAM_LICENSE.txt chat_template.jinja
config.json configuration_dory2.py modeling_dory2.py dory_lut4_v4.py generate_v4_turbo.py
generation_config.json project.cu requirements.txt special_tokens_map.json test_cpu.py
tokenizer.json tokenizer_config.json verify_gpu.py""".split()


def refit(src, out, fit):
    from corpus import build
    from sweep import sweep
    from readout import fit_norm
    from traces import get

    from rules import select
    from ridge import fold
    from cascade import projectors

    y, manifest = build()
    check(manifest == read(out / "corpus.json"), "corpus")
    locked = read(out / "selection.json")
    check(all(fit[k] == v for k, v in locked.items()), "selection drift")
    check(fit["best"] == select(fit["cv"])["best"] == "M+N", "release arm")
    check(fit["calibration"] == manifest["sha256"], "calibration drift")
    arm = fit["best"][0]
    ix = manifest["indices"][arm]
    model, _ = src.load("v4", True)
    details, delta, tail = sweep(src, model, y[ix], ix)
    mods = projectors(model)
    check(
        len(mods) == 231 and mods.keys() == details.keys() == delta.keys(),
        "projections",
    )
    check({int(k.split(".")[2]) for k in mods} == set(range(52)), "layer inventory")
    verify_record(details, read(out / f"fit_{arm}.json"), "fit")
    for key, mod in mods.items():
        original = src.release[key + ".scales_f16"]
        check(torch.equal(fold(original, 1 + delta[key]), mod.parts[1].cpu()), key)
    print("exact JSON fit and scale reconstruction", len(mods))
    if fit["best"].endswith("+N"):
        record = {}
        gains, _ = fit_norm(model, src, tail, get("teacher")[ix], y[ix], record)
        verify_record(record, fit["norm"][arm], "norm")
        print("exact JSON norm", record["readout"]["diagonal"])
        model.model.norm_f.weight.copy_(gains["3"])
    return snapshot(model)


def raw(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def logits(model, data, packed=False):
    hidden, _ = extract(model, {k: data[k] for k in SPLITS}, False)
    if packed:
        head = model.lm_head
        weight = torch.cat(
            [
                head.rows(i, i + 8192, torch.bfloat16)
                for i in range(0, head.out_features, 8192)
            ]
        )
    else:
        weight = head_weight(model)
    return {k: predict(hidden[k], (), weight) for k in SPLITS}


def baseline(src, state, data, fit):
    model, _ = src.load("v4", True)
    restore(model, state)
    ref = logits(model, data)
    for k, v in ref.items():
        check(
            hashlib.sha256(raw(v)).hexdigest()
            == fit["memory_roundtrip"]["logit_sha256"][k],
            "original logit hash " + k,
        )
    return ref


def patch_stream(src, stream, state):
    origin = src.root / WEIGHT
    with origin.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        f.seek(0)
        shutil.copyfileobj(f, stream, 8 * 1024**2)
    updates = {k + ".scales_f16": v for k, v in state[0].items()}
    if not torch.equal(state[1], src.release["model.norm_f.weight"]):
        updates["model.norm_f.weight"] = state[1]
    for key, val in updates.items():
        a, b = header[key]["data_offsets"]
        check(val.nbytes == b - a, "tensor size")
        stream.seek(8 + n + a)
        stream.write(raw(val))
    stream.flush()
    check(os.fstat(stream.fileno()).st_size == origin.stat().st_size, "shard length")
    return updates


def validate(src, path, updates):
    with (
        safe_open(src.root / WEIGHT, framework="pt") as a,
        safe_open(path, framework="pt") as b,
    ):
        check(a.keys() == b.keys() and a.metadata() == b.metadata(), "inventory")
        changed = []
        for k in a.keys():
            left, right = a.get_tensor(k), b.get_tensor(k)
            check(left.shape == right.shape and left.dtype == right.dtype, k)
            target = updates.get(k, left)
            check(
                torch.equal(
                    target.reshape(-1).view(torch.uint8),
                    right.reshape(-1).view(torch.uint8),
                ),
                "payload " + k,
            )
            if k in updates and not torch.equal(
                left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)
            ):
                changed.append(k)
    return changed


def compare(ref, model, data):
    result = {}
    actual = logits(model, data, True)
    for k, v in actual.items():
        result[k] = max(
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(v.split(32), ref[k].split(32), strict=True)
        )
        print("logit difference", k, result[k])
        check(result[k] == 0.0 and torch.equal(v.view(torch.uint8), ref[k].view(torch.uint8)),
              "bit mismatch " + k)
    return result


def run(src, data, report, out, sampler):
    from unittest.mock import patch
    from runtime_files import runtime_files

    audit = read(out / "audit.json")
    fit = read(out / "fit.json")
    check(
        all(
            audit[x] is True
            for x in ("K1", "K2", "speed_ok", "K4", "eligible_for_disk_check")
        ),
        "prerequisites",
    )
    check(not DEST.exists() and not DEST.is_symlink(), "destination already exists")
    check(src.root == DEST.with_name(DEST.name.removesuffix("-Deconv")), "source path")
    state = refit(src, out, fit)
    release()
    check(layout(src, state) == fit["layout_check"], "layout")
    expected = baseline(src, state, data, fit)
    release()
    # Exercise the complete shard in anonymous RAM before writing weights.
    with os.fdopen(os.memfd_create("folded"), "w+b") as stream:
        updates = patch_stream(src, stream, state)
        anon = Path("/proc/self/fd") / str(stream.fileno())
        changed = validate(src, anon, updates)
        expected_sha = sha(anon)

        DEST.mkdir()
        try:
            for name in FILES:
                shutil.copy2(src.root / name, DEST / name)
            shutil.copytree(
                src.root / "v4_turbo",
                DEST / "v4_turbo",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            for p in DEST.rglob("*"):
                if p.is_file():
                    check(sha(p) == sha(src.root / p.relative_to(DEST)), "runtime copy")
            for name, payload in runtime_files(
                src.root, read(out / "pre.json"), expected_sha
            ).items():
                (DEST / name).write_bytes(payload)
            spec = importlib.util.spec_from_file_location(
                "folded_runtime", DEST / "dory_lut4_v4.py"
            )
            runtime = importlib.util.module_from_spec(spec)
            import sys

            sys.modules[spec.name] = runtime
            spec.loader.exec_module(runtime)

            def memory_open(path, *args, **kwargs):
                check(Path(path) == DEST / WEIGHT, "shard")
                return safe_open(anon, *args, **kwargs)

            with patch.object(runtime, "safe_open", memory_open):
                test_model = runtime.load_packed(DEST, device="cuda")
            report["full_ram_diff"] = compare(expected, test_model, data)
            del test_model
            release()
            print("verified full shard in memory", expected_sha, len(changed))
            stream.seek(0)
            with (DEST / WEIGHT).open("xb") as f:
                shutil.copyfileobj(stream, f, 8 * 1024**2)
                f.flush()
                os.fsync(f.fileno())
            check(
                sha(DEST / WEIGHT) == expected_sha
                and validate(src, DEST / WEIGHT, updates) == changed,
                "disk bytes",
            )
            loaded = runtime.load_packed(DEST, device="cuda")
            diff = compare(expected, loaded, data)
            del loaded
            release()
            receipt = dict(
                path=str(DEST),
                sha256=expected_sha,
                bytes=(DEST / WEIGHT).stat().st_size,
                max_logit_diff=diff,
                changed=changed,
                logit_sha256=fit["memory_roundtrip"]["logit_sha256"],
            )
            receipt["extra_bytes"] = (
                receipt["bytes"] - (src.root / WEIGHT).stat().st_size
            )
            check(receipt["extra_bytes"] == 0, "extra bytes")
            report["disk_reload"] = receipt
            print("verified staged reload", diff)
        except BaseException:
            # Only remove the new directory owned by this transaction.
            shutil.rmtree(DEST)
            raise
