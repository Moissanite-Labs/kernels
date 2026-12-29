import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from lut4 import GAUSSIAN, NORM, Packed, check
from preflight import SOURCE, sha

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OLD = Path(os.environ.get("CORPUS_CACHE_DIR", "."))
TMP = Path(os.environ.get("WORK_CACHE_DIR", "."))
BASE = OLD / "A.safetensors"
BOS = 124894
KEYS = ("wiki", "long", "math", "arc")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fingerprint(path, expected):
    check(sha(path) == expected, str(path))


def teacher():
    return (
        AutoModelForCausalLM.from_pretrained(
            SOURCE, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False
        )
        .eval()
        .requires_grad_(False)
    )


def student():
    fingerprint(BASE, read(HERE / "pins.json")["base"])
    from lut4 import replace

    m = replace(teacher(), False)
    state = load_file(str(BASE))
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    m.load_state_dict(state, strict=True, assign=True)
    m.tie_weights()
    return m.cuda().eval().requires_grad_(False)


def inputs(labels):
    x = labels.roll(1, 1)
    x[:, 0] = BOS
    return x


def calibration():
    fingerprint(OLD / "cal.json", read(RES / "overlap.json")["cal_sha256"])
    y = torch.tensor(read(OLD / "cal.json"), device="cuda")
    check(y.shape == (64, 256), "windows")
    return y, inputs(y)


def projections(m):
    return {k: v for k, v in m.named_modules() if isinstance(v, Packed)}


controls = {"A": "A", "S1": "S", "N_S1": "N_scale", "v1": "S+R"}


def path(name):
    return (
        OLD / (controls[name] + ".slots.safetensors")
        if name in controls
        else TMP / (name + ".safetensors")
    )


def slots(name):
    return load_file(str(path(name)))


def store(name, d):
    check(name not in controls, "readonly")
    save_file({k: v.cpu().contiguous() for k, v in d.items()}, str(path(name)))


def install(m, d):
    mods = projections(m)
    check(
        len(mods) == 153
        and set(d)
        == {NORM}
        | {k + ".scales_f16" for k in mods}
        | {k for k in d if k.endswith(".lut") and k[:-4] in mods},
        "slots",
    )
    for k, p in mods.items():
        p.scales.copy_(d[k + ".scales_f16"])
        p.lut.copy_(d.get(k + ".lut", torch.tensor(GAUSSIAN, dtype=torch.half)))
    m.model.embedding_norm.weight.copy_(d[NORM])


def ref():
    fingerprint(
        TMP / "cal_hidden.safetensors",
        read(RES / "start.json")["result"]["hidden_sha256"],
    )
    return load_file(str(TMP / "cal_hidden.safetensors"))["hidden"].cuda()


def val(m, ids, th, start):
    sl = slice(start, start + 8)
    x = m.model(ids, use_cache=False).last_hidden_state[sl]
    parts = []
    for a, b in zip(x.flatten(0, 1).split(64), th[sl].flatten(0, 1).split(64)):
        lp = m.lm_head(b).float().log_softmax(1)
        lq = m.lm_head(a).float().log_softmax(1)
        parts.append((lp.exp() * (lp - lq)).sum(dtype=torch.float64) / 2048)
    return float(sum(parts))


def run(stage, fn):
    check(
        all(
            os.environ.get(k)
            for k in ("LFM3_BASE_MODEL", "WORK_CACHE_DIR", "CORPUS_CACHE_DIR")
        )
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and sys.flags.isolated,
        "offline environment",
    )
    check(not TMP.resolve().is_relative_to(HERE), "external work directory")
    TMP.mkdir(mode=0o700, parents=True, exist_ok=True)
    torch.manual_seed(18)
    start = time.monotonic()
    print(stage, torch.cuda.get_device_name())
    try:
        with torch.no_grad():
            result = fn()
    finally:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print("cleanup_bytes", torch.cuda.memory_allocated())
        check(torch.cuda.memory_allocated() == 0, "live allocations")
    meta = dict(
        stage=stage,
        seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        cleanup_bytes=torch.cuda.memory_allocated(),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        protocol_sha256=sha(HERE / "PROTOCOL.md"),
    )
    check(meta["cleanup_bytes"] == 0, "live allocations")
    print(meta)
    save(RES / (stage + ".json"), dict(**meta, result=result))
